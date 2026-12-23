"""Selective PhysioNet streaming loader and pure-Python `.vital` parser for Barcelona SICU.

Streams only metadata, compressed track-header prefixes (`Range: bytes=0-8191`, expanding to 64 KB if needed), and the
subset of `.vital` recordings containing paired airway-pressure (`AWP_WAV`) and flow
(`FLOW_WAV`) waveforms from `barcelona-sicu-signals/1.0.0`, extracting respiratory
waveforms and all 1-Hz numeric tracks into compact `.npz` files under
`validation/barcelona/.barcelona_cache/` without downloading the 80 GB archive.
"""

from __future__ import annotations

import base64
import csv
import http.client
import json
import math
import os
import ssl
import struct
import time
import urllib.parse
import zlib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
CACHE_DIR = PACKAGE_DIR / ".barcelona_cache"
META_DIR = CACHE_DIR / "meta"
SESSIONS_DIR = CACHE_DIR / "sessions"
RESULTS_DIR = PACKAGE_DIR / "results"
DEFAULT_WORKERS = min(8, max(1, os.cpu_count() or 4))

PHYSIONET_HOST = "physionet.org"
PHYSIONET_BASE_PATH = "/files/barcelona-sicu-signals/1.0.0"
SOURCE_URL = "https://physionet.org/content/barcelona-sicu-signals/1.0.0/"

ROOT_META_FILES = (
    "CALIBRATION",
    "README.md",
    "RECORDS",
    "k_anonymity_results.json",
    "metadata.csv",
    "metadata.json",
)

# Vital binary format constants
PKT_TRKINFO = 0
PKT_REC = 1
PKT_CMD = 6
PKT_DEVINFO = 9

RECTYPE_WAV = 1
RECTYPE_NUM = 2
RECTYPE_STR = 5

# Map Vital `fmt` code -> (numpy dtype, itemsize, integer missing sentinel or None)
_FMT_SPEC: dict[int, tuple[str, int, int | None]] = {
    1: ("<f4", 4, None),
    2: ("<f8", 8, None),
    3: ("<i1", 1, -128),
    4: ("<u1", 1, None),
    5: ("<i2", 2, -32768),
    6: ("<u2", 2, None),
    7: ("<i4", 4, -2147483648),
    8: ("<u4", 4, None),
}

# Respiratory waveform substrings to retain (case-insensitive on track bare name)
_RESP_WAV_TOKENS = ("AWP", "FLOW", "PAW", "CO2", "CAPNO", "VOL", "VENT", "AIRWAY")


@dataclass(slots=True)
class VitalDevice:
    """Device definition from a `.vital` `SAVE_DEVINFO` (type 9) packet."""

    devid: int
    typename: str
    devname: str = ""
    port: str = ""


@dataclass(slots=True)
class VitalTrackInfo:
    """Track metadata from a `.vital` `SAVE_TRKINFO` (type 0) packet."""

    trkid: int
    rectype: int
    fmt: int
    name: str
    unit: str
    mindisp: float
    maxdisp: float
    col: int
    srate: float
    gain: float
    offset: float
    montype: int = 0
    devid: int = 0
    devname: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.devname}/{self.name}" if self.devname else self.name


@dataclass
class _TrackAccumulator:
    info: VitalTrackInfo
    block_dts: list[float] = field(default_factory=list)
    block_lens: list[int] = field(default_factory=list)
    wav_chunks: list[np.ndarray] = field(default_factory=list)
    num_dts: list[float] = field(default_factory=list)
    num_vals: list[float] = field(default_factory=list)
    str_dts: list[float] = field(default_factory=list)
    str_vals: list[str] = field(default_factory=list)


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def load_physionet_credentials(env_path: Path | None = None) -> tuple[str, str]:
    """Load `PHYSIONET_USERNAME` and `PHYSIONET_PASSWORD` from env or `~/.env` without printing them."""
    user = os.environ.get("PHYSIONET_USERNAME", "").strip()
    pw = os.environ.get("PHYSIONET_PASSWORD", "").strip()
    if user and pw:
        return user, pw

    dotenv = (Path.home() / ".env") if env_path is None else env_path
    parsed: dict[str, str] = {}
    if dotenv.is_file():
        for raw_line in dotenv.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            parsed[k.strip()] = _strip_quotes(v)
    user = user or parsed.get("PHYSIONET_USERNAME", "")
    pw = pw or parsed.get("PHYSIONET_PASSWORD", "")
    if not user or not pw:
        raise RuntimeError(
            "Missing PHYSIONET_USERNAME or PHYSIONET_PASSWORD in environment or ~/.env."
        )
    return user, pw


def _basic_auth_header(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return f"Basic {token}"


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass

    ctx = ssl.create_default_context()
    loaded = False
    for ca in ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):
        if Path(ca).is_file():
            try:
                ctx.load_verify_locations(cafile=ca)
                loaded = True
            except ssl.SSLError:
                pass
    if Path("/usr/bin/security").is_file():
        import subprocess

        for kc in (
            "/System/Library/Keychains/SystemRootCertificates.keychain",
            "/Library/Keychains/System.keychain",
        ):
            if Path(kc).is_file():
                try:
                    pem = subprocess.check_output(
                        ["/usr/bin/security", "find-certificate", "-a", "-p", kc],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    if "BEGIN CERTIFICATE" in pem:
                        ctx.load_verify_locations(cadata=pem)
                        loaded = True
                except Exception:
                    pass
    return ctx if loaded else ssl.create_default_context()


class PhysioNetClient:
    """Thread-local keep-alive HTTPS client for selective PhysioNet downloads."""

    def __init__(self, username: str, password: str, *, host: str = PHYSIONET_HOST) -> None:
        self._host = host
        self._auth = _basic_auth_header(username, password)
        self._ssl_ctx = _ssl_context()
        self._local_conns: dict[int, tuple[str, http.client.HTTPSConnection]] = {}

    def _get_conn(self, host: str) -> http.client.HTTPSConnection:
        import threading

        tid = threading.get_ident()
        existing = self._local_conns.get(tid)
        if existing is not None and existing[0] == host:
            return existing[1]
        if existing is not None:
            try:
                existing[1].close()
            except Exception:
                pass
        conn = http.client.HTTPSConnection(host, timeout=120, context=self._ssl_ctx)
        self._local_conns[tid] = (host, conn)
        return conn

    def _reset_conn(self) -> None:
        import threading

        tid = threading.get_ident()
        existing = self._local_conns.pop(tid, None)
        if existing is not None:
            try:
                existing[1].close()
            except Exception:
                pass

    def request_bytes(
        self,
        rel_path: str,
        *,
        byte_range: tuple[int, int] | None = None,
        retries: int = 3,
    ) -> bytes:
        """Fetch an entire file or a specific inclusive `Range: bytes=lo-hi` slice."""
        chunks: list[bytes] = []
        self.stream_file(rel_path, chunks.append, byte_range=byte_range, retries=retries)
        return b"".join(chunks)

    def stream_file(
        self,
        rel_path: str,
        on_chunk: Callable[[bytes], bool | None],
        *,
        byte_range: tuple[int, int] | None = None,
        chunk_size: int = 65536,
        retries: int = 3,
    ) -> None:
        """Stream a file (following HTTPS redirects) into `on_chunk`; return False from `on_chunk` to abort early."""
        clean_rel = rel_path.lstrip("/")
        url_host = self._host
        url_path = f"{PHYSIONET_BASE_PATH}/{urllib.parse.quote(clean_rel, safe='/')}"
        last_exc: Exception | None = None

        for attempt in range(retries):
            cur_host = url_host
            cur_path = url_path
            try:
                for _hop in range(5):
                    conn = self._get_conn(cur_host)
                    headers = {
                        "User-Agent": "AnaSim-Validation/1.0",
                        "Connection": "keep-alive",
                    }
                    # Send PhysioNet Basic Auth only to physionet.org, never to third-party redirect hosts
                    if cur_host == self._host or cur_host.endswith(".physionet.org"):
                        headers["Authorization"] = self._auth
                    if byte_range is not None:
                        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
                    conn.request("GET", cur_path, headers=headers)
                    resp = conn.getresponse()
                    status = resp.status

                    if status in (301, 302, 303, 307, 308):
                        loc = resp.getheader("Location")
                        resp.read()
                        if not loc:
                            raise RuntimeError(f"HTTP {status} without Location for {clean_rel}")
                        parsed = urllib.parse.urlsplit(loc)
                        if parsed.hostname:
                            cur_host = parsed.hostname
                        cur_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
                        continue

                    if status in (401, 403):
                        resp.read()
                        raise PermissionError(
                            f"PhysioNet returned HTTP {status} for {clean_rel}. "
                            "Verify PhysioNet credentialed access and DUA signature for barcelona-sicu-signals/1.0.0."
                        )
                    if status not in (200, 206):
                        resp.read()
                        raise RuntimeError(f"HTTP {status} fetching {clean_rel}")

                    # Note: if byte_range was requested and server ignored Range (200 instead of 206),
                    # cap read bytes and reset the connection so we do not download the entire file.
                    max_bytes = (
                        (byte_range[1] - byte_range[0] + 1)
                        if (byte_range is not None and status == 200)
                        else None
                    )
                    received = 0
                    aborted = False
                    while True:
                        to_read = chunk_size if max_bytes is None else min(chunk_size, max_bytes - received)
                        if to_read <= 0:
                            aborted = True
                            break
                        data = resp.read(to_read)
                        if not data:
                            break
                        received += len(data)
                        cont = on_chunk(data)
                        if cont is False:
                            aborted = True
                            break
                    if aborted:
                        self._reset_conn()
                    return
                raise RuntimeError(f"Too many redirects fetching {clean_rel}")
            except PermissionError:
                raise
            except ssl.SSLCertVerificationError:
                self._reset_conn()
                self._stream_via_curl(clean_rel, on_chunk, byte_range=byte_range, chunk_size=chunk_size)
                return
            except Exception as exc:
                last_exc = exc
                self._reset_conn()
                if attempt + 1 < retries:
                    time.sleep(0.8 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def _stream_via_curl(
        self,
        clean_rel: str,
        on_chunk: Callable[[bytes], bool | None],
        *,
        byte_range: tuple[int, int] | None = None,
        chunk_size: int = 65536,
    ) -> None:
        """Fallback streamer using system `curl --config -` so credentials never appear in argv."""
        import subprocess

        url = f"https://{self._host}{PHYSIONET_BASE_PATH}/{urllib.parse.quote(clean_rel, safe='/')}"
        cfg_lines = [
            f'url = "{url}"',
            'header = "User-Agent: AnaSim-Validation/1.0"',
            f'header = "Authorization: {self._auth}"',
        ]
        if byte_range is not None:
            cfg_lines.append(f'range = "{byte_range[0]}-{byte_range[1]}"')
        cfg_bytes = ("\n".join(cfg_lines) + "\n").encode("utf-8")
        # Note: omit --location-trusted so Authorization header is NOT forwarded to non-origin redirects
        proc = subprocess.Popen(
            ["/usr/bin/curl", "-sS", "-L", "--fail", "--max-time", "180", "--config", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        proc.stdin.write(cfg_bytes)
        proc.stdin.close()
        aborted = False
        try:
            while True:
                data = proc.stdout.read(chunk_size)
                if not data:
                    break
                if on_chunk(data) is False:
                    aborted = True
                    proc.terminate()
                    break
            stderr_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
            rc = proc.wait(timeout=10)
            if not aborted and rc != 0:
                raise RuntimeError(f"curl failed (exit {rc}) for {clean_rel}: {stderr_txt}")
        finally:
            proc.stdout.close()
            proc.stderr.close()


# --- Pure-Python `.vital` binary stream parser -------------------------------


def _unpack_str(buf: bytes | memoryview, offset: int) -> tuple[str, int]:
    if offset + 4 > len(buf):
        raise ValueError("Truncated STR length in .vital packet")
    (slen,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    if offset + slen > len(buf):
        raise ValueError("Truncated STR payload in .vital packet")
    raw = bytes(buf[offset : offset + slen])
    return raw.decode("utf-8", errors="replace"), offset + slen


def _parse_devinfo_payload(payload: bytes | memoryview) -> VitalDevice | None:
    if len(payload) < 4:
        return None
    (devid,) = struct.unpack_from("<I", payload, 0)
    off = 4
    typename, off = _unpack_str(payload, off) if off + 4 <= len(payload) else ("", off)
    devname, off = _unpack_str(payload, off) if off + 4 <= len(payload) else ("", off)
    port, off = _unpack_str(payload, off) if off + 4 <= len(payload) else ("", off)
    return VitalDevice(devid=devid, typename=typename, devname=devname or typename, port=port)


def _parse_trkinfo_payload(
    payload: bytes | memoryview,
    devices: dict[int, VitalDevice],
) -> VitalTrackInfo | None:
    if len(payload) < 12:
        return None
    trkid, rectype, fmt = struct.unpack_from("<HBB", payload, 0)
    off = 4
    name, off = _unpack_str(payload, off)
    unit, off = _unpack_str(payload, off)
    if off + 32 > len(payload):
        return None
    mindisp, maxdisp, col, srate, gain, offset = struct.unpack_from("<ffIfdd", payload, off)
    off += 32
    montype = 0
    devid = 0
    if off + 1 <= len(payload):
        (montype,) = struct.unpack_from("<B", payload, off)
        off += 1
    if off + 4 <= len(payload):
        (devid,) = struct.unpack_from("<I", payload, off)
        off += 4
    dev = devices.get(devid)
    devname = dev.devname if dev is not None else ""
    return VitalTrackInfo(
        trkid=trkid,
        rectype=rectype,
        fmt=fmt,
        name=name,
        unit=unit,
        mindisp=float(mindisp),
        maxdisp=float(maxdisp),
        col=int(col),
        srate=float(srate),
        gain=float(gain),
        offset=float(offset),
        montype=int(montype),
        devid=int(devid),
        devname=devname,
    )


def _decode_numeric_array(raw_bytes: bytes | memoryview, info: VitalTrackInfo, count: int) -> np.ndarray:
    spec = _FMT_SPEC.get(info.fmt)
    if spec is None:
        return np.full(count, np.nan, dtype=np.float32)
    dtype_str, itemsize, missing_sentinel = spec
    if len(raw_bytes) < count * itemsize:
        count = len(raw_bytes) // itemsize
    if count <= 0:
        return np.empty(0, dtype=np.float32)
    arr = np.frombuffer(raw_bytes, dtype=dtype_str, count=count)
    out = arr.astype(np.float64, copy=True)
    if missing_sentinel is not None:
        out[arr == missing_sentinel] = np.nan
    # Integer ADC formats scale by gain and offset; float formats store physical units directly.
    if info.fmt >= 3:
        gain = info.gain if (math.isfinite(info.gain) and info.gain != 0.0) else 1.0
        offset = info.offset if math.isfinite(info.offset) else 0.0
        out = out * gain + offset
    return out.astype(np.float32, copy=False)


def is_respiratory_waveform(info: VitalTrackInfo) -> bool:
    """Return True if a waveform track should be retained in the respiratory cache."""
    if info.rectype != RECTYPE_WAV:
        return False
    upper = info.name.upper()
    return any(tok in upper for tok in _RESP_WAV_TOKENS)


class VitalStreamParser:
    """Incremental streaming `.vital` gzip decompressor and packet parser."""

    def __init__(
        self,
        *,
        header_only: bool = False,
        wave_filter: Callable[[VitalTrackInfo], bool] | None = is_respiratory_waveform,
    ) -> None:
        self._header_only = header_only
        self._wave_filter = wave_filter
        self._decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self._buf = bytearray()
        self._header_parsed = False
        self.tzbias_min: int = 0
        self.devices: dict[int, VitalDevice] = {}
        self.tracks: dict[int, VitalTrackInfo] = {}
        self._acc: dict[int, _TrackAccumulator] = {}
        self.saw_rec: bool = False

    def feed(self, compressed_chunk: bytes) -> bool:
        """Feed compressed `.vital` bytes; return False when `header_only` has reached `SAVE_REC`."""
        if not compressed_chunk:
            return True
        data = compressed_chunk
        while data:
            raw = self._decomp.decompress(data)
            if raw:
                self._buf.extend(raw)
                if not self._drain():
                    return False
            if self._decomp.eof:
                data = self._decomp.unused_data
                self._decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            else:
                break
        return True

    def _drain(self) -> bool:
        pos = 0
        n = len(self._buf)

        if not self._header_parsed:
            if n < 10:
                return True
            if bytes(self._buf[0:4]) != b"VITA":
                raise ValueError(f"Invalid .vital magic signature: {bytes(self._buf[0:4])!r}")
            (headerlen,) = struct.unpack_from("<H", self._buf, 8)
            if n < 10 + headerlen:
                return True
            if headerlen >= 2:
                (self.tzbias_min,) = struct.unpack_from("<h", self._buf, 10)
            pos = 10 + headerlen
            self._header_parsed = True

        stop = False
        while pos + 5 <= n:
            pkt_type = self._buf[pos]
            (datalen,) = struct.unpack_from("<I", self._buf, pos + 1)
            end = pos + 5 + datalen
            if end > n:
                break
            if pkt_type == PKT_DEVINFO:
                dev = _parse_devinfo_payload(bytes(self._buf[pos + 5 : end]))
                if dev is not None:
                    self.devices[dev.devid] = dev
                    for trk in self.tracks.values():
                        if trk.devid == dev.devid and not trk.devname:
                            trk.devname = dev.devname
            elif pkt_type == PKT_TRKINFO:
                trk_info = _parse_trkinfo_payload(bytes(self._buf[pos + 5 : end]), self.devices)
                if trk_info is not None:
                    self.tracks[trk_info.trkid] = trk_info
                    if not self._header_only and trk_info.trkid not in self._acc:
                        keep = (
                            trk_info.rectype in (RECTYPE_NUM, RECTYPE_STR)
                            or self._wave_filter is None
                            or self._wave_filter(trk_info)
                        )
                        if keep:
                            self._acc[trk_info.trkid] = _TrackAccumulator(info=trk_info)
            elif pkt_type == PKT_REC:
                self.saw_rec = True
                if self._header_only:
                    pos = end
                    stop = True
                    break
                # Skip allocating payload bytes for untracked high-rate waveforms (e.g. 500 Hz ECG)
                if datalen >= 12:
                    infolen, _dt, trkid = struct.unpack_from("<HdH", self._buf, pos + 5)
                    if infolen >= 10 and trkid in self._acc:
                        self._handle_rec(bytes(self._buf[pos + 5 : end]))
            elif pkt_type == PKT_CMD:
                pass
            pos = end

        if pos > 0:
            del self._buf[:pos]
        return not stop

    def _handle_rec(self, payload: bytes) -> None:
        if len(payload) < 12:
            return
        (infolen,) = struct.unpack_from("<H", payload, 0)
        if infolen < 10 or 2 + infolen > len(payload):
            return
        dt, trkid = struct.unpack_from("<dH", payload, 2)
        acc = self._acc.get(trkid)
        if acc is None or not math.isfinite(dt):
            return
        data_off = 2 + infolen
        info = acc.info
        if info.rectype == RECTYPE_WAV:
            if data_off + 4 > len(payload):
                return
            (nsamp,) = struct.unpack_from("<I", payload, data_off)
            vals = _decode_numeric_array(payload[data_off + 4 :], info, nsamp)
            if len(vals) > 0:
                acc.block_dts.append(float(dt))
                acc.block_lens.append(len(vals))
                acc.wav_chunks.append(vals)
        elif info.rectype == RECTYPE_NUM:
            vals = _decode_numeric_array(payload[data_off:], info, 1)
            if len(vals) == 1 and np.isfinite(vals[0]):
                acc.num_dts.append(float(dt))
                acc.num_vals.append(float(vals[0]))
        elif info.rectype == RECTYPE_STR:
            if data_off + 8 <= len(payload):
                # SAVE_REC for STR stores (DWORD unused/0, STR text) or direct STR depending on version
                try:
                    # In Vital spec, STR record payload has a 4-byte reserved field then STR(len + utf8)
                    (first_u32,) = struct.unpack_from("<I", payload, data_off)
                    if data_off + 4 + first_u32 == len(payload):
                        text, _ = _unpack_str(payload, data_off)
                    else:
                        text, _ = _unpack_str(payload, data_off + 4)
                    acc.str_dts.append(float(dt))
                    acc.str_vals.append(text)
                except ValueError:
                    pass

    def finalize_session(self) -> dict[str, Any]:
        """Convert accumulated tracks into a serializable dictionary normalized to relative seconds `t >= 0`."""
        all_t0: list[float] = []
        for acc in self._acc.values():
            if acc.block_dts:
                all_t0.append(min(acc.block_dts))
            if acc.num_dts:
                all_t0.append(min(acc.num_dts))
            if acc.str_dts:
                all_t0.append(min(acc.str_dts))
        t_origin = min(all_t0) if all_t0 else 0.0

        waveforms: dict[str, dict[str, Any]] = {}
        numerics: dict[str, dict[str, Any]] = {}
        strings: dict[str, dict[str, Any]] = {}

        for acc in self._acc.values():
            info = acc.info
            key = info.name
            if key in waveforms or key in numerics or key in strings:
                key = info.full_name
            if info.rectype == RECTYPE_WAV and acc.wav_chunks:
                order = np.argsort(np.asarray(acc.block_dts, dtype=np.float64), kind="stable")
                dts = np.asarray([acc.block_dts[i] - t_origin for i in order], dtype=np.float64)
                lens = np.asarray([acc.block_lens[i] for i in order], dtype=np.int32)
                vals = np.concatenate([acc.wav_chunks[i] for i in order]).astype(np.float32, copy=False)
                waveforms[key] = {
                    "name": info.name,
                    "full_name": info.full_name,
                    "unit": info.unit,
                    "srate": float(info.srate),
                    "block_dt": dts,
                    "block_len": lens,
                    "values": vals,
                }
            elif info.rectype == RECTYPE_NUM and acc.num_dts:
                t_arr = np.asarray(acc.num_dts, dtype=np.float64) - t_origin
                v_arr = np.asarray(acc.num_vals, dtype=np.float32)
                order = np.argsort(t_arr, kind="stable")
                numerics[key] = {
                    "name": info.name,
                    "full_name": info.full_name,
                    "unit": info.unit,
                    "t": t_arr[order],
                    "v": v_arr[order],
                }
            elif info.rectype == RECTYPE_STR and acc.str_dts:
                order = np.argsort(np.asarray(acc.str_dts, dtype=np.float64), kind="stable")
                strings[key] = {
                    "name": info.name,
                    "full_name": info.full_name,
                    "t": [float(acc.str_dts[i] - t_origin) for i in order],
                    "v": [acc.str_vals[i] for i in order],
                }

        return {
            "t_origin_unix": float(t_origin),
            "tzbias_min": int(self.tzbias_min),
            "all_tracks": [
                {
                    "trkid": t.trkid,
                    "name": t.name,
                    "full_name": t.full_name,
                    "rectype": t.rectype,
                    "fmt": t.fmt,
                    "unit": t.unit,
                    "srate": t.srate,
                }
                for t in sorted(self.tracks.values(), key=lambda x: x.trkid)
            ],
            "waveforms": waveforms,
            "numerics": numerics,
            "strings": strings,
        }


def reconstruct_waveform_times(block_dt: np.ndarray, block_len: np.ndarray, srate: float) -> np.ndarray:
    """Expand `(block_dt, block_len, srate)` into per-sample timestamps in seconds."""
    if len(block_dt) == 0 or srate <= 0:
        return np.empty(0, dtype=np.float64)
    dts = np.asarray(block_dt, dtype=np.float64)
    lens = np.asarray(block_len, dtype=np.int64)
    if len(dts) != len(lens):
        raise ValueError("block_dt and block_len must have the same length")
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, dtype=np.float64)
    starts = np.cumsum(lens) - lens
    offsets = (np.arange(total, dtype=np.int64) - np.repeat(starts, lens)).astype(np.float64)
    return np.repeat(dts, lens) + offsets * (1.0 / float(srate))


# --- Session `.npz` serialization -------------------------------------------


def _session_stem(rel_path: str) -> str:
    return Path(rel_path).stem.replace("/", "_")


def save_cached_session(rel_path: str, session: dict[str, Any], *, cache_dir: Path = CACHE_DIR) -> Path:
    """Persist extracted respiratory waveforms and numerics for one `.vital` session."""
    out_dir = cache_dir / "sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _session_stem(rel_path)
    out_path = out_dir / f"{stem}.npz"
    tmp_path = out_dir / f".{stem}.{os.getpid()}.tmp.npz"

    arrays: dict[str, Any] = {}
    manifest: dict[str, Any] = {
        "rel_path": rel_path,
        "t_origin_unix": session["t_origin_unix"],
        "tzbias_min": session["tzbias_min"],
        "all_tracks": session["all_tracks"],
        "waveforms": {},
        "numerics": {},
        "strings": session["strings"],
    }
    for i, (k, w) in enumerate(session["waveforms"].items()):
        p = f"w{i}"
        manifest["waveforms"][k] = {
            "prefix": p,
            "name": w["name"],
            "full_name": w["full_name"],
            "unit": w["unit"],
            "srate": w["srate"],
        }
        arrays[f"{p}_dt"] = w["block_dt"]
        arrays[f"{p}_len"] = w["block_len"]
        arrays[f"{p}_val"] = w["values"]

    for i, (k, num) in enumerate(session["numerics"].items()):
        p = f"n{i}"
        manifest["numerics"][k] = {
            "prefix": p,
            "name": num["name"],
            "full_name": num["full_name"],
            "unit": num["unit"],
        }
        arrays[f"{p}_t"] = num["t"]
        arrays[f"{p}_v"] = num["v"]

    arrays["manifest_json"] = np.array(json.dumps(manifest), dtype=np.str_)
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, out_path)
    return out_path


def load_cached_session(path: Path) -> dict[str, Any]:
    """Load a cached respiratory `.npz` session produced by `save_cached_session`."""
    with np.load(path, allow_pickle=False) as z:
        manifest = json.loads(str(z["manifest_json"].item()))
        waveforms: dict[str, dict[str, Any]] = {}
        for k, meta in manifest["waveforms"].items():
            p = meta["prefix"]
            waveforms[k] = {
                "name": meta["name"],
                "full_name": meta["full_name"],
                "unit": meta["unit"],
                "srate": float(meta["srate"]),
                "block_dt": z[f"{p}_dt"],
                "block_len": z[f"{p}_len"],
                "values": z[f"{p}_val"],
            }
        numerics: dict[str, dict[str, Any]] = {}
        for k, meta in manifest["numerics"].items():
            p = meta["prefix"]
            numerics[k] = {
                "name": meta["name"],
                "full_name": meta["full_name"],
                "unit": meta["unit"],
                "t": z[f"{p}_t"],
                "v": z[f"{p}_v"],
            }
    return {
        "rel_path": manifest["rel_path"],
        "t_origin_unix": manifest["t_origin_unix"],
        "tzbias_min": manifest["tzbias_min"],
        "all_tracks": manifest["all_tracks"],
        "waveforms": waveforms,
        "numerics": numerics,
        "strings": manifest.get("strings", {}),
    }


# --- Metadata & selective discovery -----------------------------------------


def fetch_root_metadata(client: PhysioNetClient, *, cache_dir: Path = CACHE_DIR) -> dict[str, Path]:
    """Download root metadata files (<1.5 MB total) into `.barcelona_cache/meta/`."""
    meta_dir = cache_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname in ROOT_META_FILES:
        dst = meta_dir / fname
        if not dst.is_file():
            raw = client.request_bytes(fname)
            tmp = meta_dir / f".{fname}.{os.getpid()}.tmp"
            tmp.write_bytes(raw)
            os.replace(tmp, dst)
        paths[fname] = dst
    return paths


def load_records_metadata(cache_dir: Path = CACHE_DIR) -> list[dict[str, Any]]:
    """Parse `metadata.csv` / `metadata.json` / `RECORDS` into a unified list of file records."""
    meta_dir = cache_dir / "meta"
    records_txt = (meta_dir / "RECORDS").read_text(encoding="utf-8").splitlines()
    vital_paths = [ln.strip() for ln in records_txt if ln.strip().endswith(".vital")]

    csv_by_key: dict[str, dict[str, Any]] = {}
    csv_path = meta_dir / "metadata.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                # Match by filename, rel_path, or session id
                for col in ("file", "filename", "file_name", "path", "rel_path", "record", "session_id"):
                    val = (row.get(col) or "").strip()
                    if val:
                        csv_by_key[val] = row
                        csv_by_key[Path(val).name] = row
                        csv_by_key[Path(val).stem] = row

    json_by_key: dict[str, dict[str, Any]] = {}
    json_path = meta_dir / "metadata.json"
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        entries: Iterable[Any] = ()
        if isinstance(data, list):
            entries = data
        elif isinstance(data, dict):
            for list_key in ("files", "records", "sessions", "recordings", "data"):
                if isinstance(data.get(list_key), list):
                    entries = data[list_key]
                    break
            else:
                # Possibly keyed by file path / record name
                entries = [
                    ({"_key": k, **v} if isinstance(v, dict) else {"_key": k})
                    for k, v in data.items()
                    if isinstance(v, dict)
                ]
        for item in entries:
            if not isinstance(item, dict):
                continue
            for col in ("_key", "file", "filename", "file_name", "path", "rel_path", "record", "session_id"):
                val = str(item.get(col) or "").strip()
                if val:
                    json_by_key[val] = item
                    json_by_key[Path(val).name] = item
                    json_by_key[Path(val).stem] = item

    merged: list[dict[str, Any]] = []
    for rel in vital_paths:
        name = Path(rel).name
        stem = Path(rel).stem
        entry: dict[str, Any] = {"rel_path": rel, "filename": name, "stem": stem}
        if rel in csv_by_key or name in csv_by_key or stem in csv_by_key:
            entry.update(csv_by_key.get(rel) or csv_by_key.get(name) or csv_by_key.get(stem) or {})
        if rel in json_by_key or name in json_by_key or stem in json_by_key:
            entry.update(json_by_key.get(rel) or json_by_key.get(name) or json_by_key.get(stem) or {})
        entry["rel_path"] = rel
        merged.append(entry)
    return merged


def _has_paired_paw_flow(track_names: Iterable[str]) -> bool:
    names = {n.split("/")[-1].upper() for n in track_names}
    has_paw = "AWP_WAV" in names or any("AWP" in n or "PAW" in n for n in names if "WAV" in n)
    has_flow = "FLOW_WAV" in names or any("FLOW" in n for n in names if "WAV" in n)
    return has_paw and has_flow


def _extract_metadata_tracks(entry: dict[str, Any]) -> list[str] | None:
    for key in ("tracks", "track_names", "waveform_tracks", "signals", "channels"):
        val = entry.get(key)
        if isinstance(val, list) and val and all(isinstance(x, str) for x in val):
            return list(val)
        if isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
            names = [str(x.get("name") or x.get("track") or "") for x in val]
            if any(names):
                return [n for n in names if n]
    return None


def _int_field(entry: dict[str, Any], *keys: str, default: int = -1) -> int:
    for k in keys:
        v = entry.get(k)
        if v is None or v == "":
            continue
        try:
            return int(float(v))
        except (TypeError, ValueError):
            continue
    return default


def probe_vital_tracks(
    client: PhysioNetClient,
    rel_path: str,
    *,
    prefix_bytes: int = 8192,
    full_scan_if_needed: bool = False,
) -> list[dict[str, Any]]:
    """Read `.vital` `TRKINFO` headers from the first `prefix_bytes` (expanding to 64 KB if `SAVE_REC` not reached)."""
    parser = VitalStreamParser(header_only=not full_scan_if_needed, wave_filter=lambda _t: False)
    if full_scan_if_needed:
        client.stream_file(rel_path, parser.feed, byte_range=None)
    else:
        client.stream_file(rel_path, parser.feed, byte_range=(0, prefix_bytes - 1))
        if not parser.saw_rec and prefix_bytes < 65536:
            client.stream_file(rel_path, parser.feed, byte_range=(prefix_bytes, 65535))
    return [
        {
            "name": t.name,
            "full_name": t.full_name,
            "rectype": t.rectype,
            "unit": t.unit,
            "srate": t.srate,
        }
        for t in sorted(parser.tracks.values(), key=lambda x: x.trkid)
    ]


def discover_paired_ventilator_records(
    client: PhysioNetClient,
    *,
    cache_dir: Path = CACHE_DIR,
    expected_paired: int = 145,
    workers: int = DEFAULT_WORKERS,
) -> list[dict[str, Any]]:
    """Identify all `.vital` files containing paired `AWP_WAV` and `FLOW_WAV` tracks."""
    fetch_root_metadata(client, cache_dir=cache_dir)
    records = load_records_metadata(cache_dir)

    index_path = cache_dir / "meta" / "track_index.json"
    track_index: dict[str, list[dict[str, Any]]] = {}
    if index_path.is_file():
        track_index = json.loads(index_path.read_text(encoding="utf-8"))

    # Check if metadata.json already lists track names directly
    direct_matches: list[dict[str, Any]] = []
    any_direct_tracks = False
    for entry in records:
        m_tracks = _extract_metadata_tracks(entry)
        if m_tracks is not None:
            any_direct_tracks = True
            if _has_paired_paw_flow(m_tracks):
                direct_matches.append({**entry, "probed_tracks": m_tracks})
    if any_direct_tracks and len(direct_matches) >= expected_paired:
        return direct_matches

    # Otherwise probe compressed 8 KB prefixes (expanding to 64 KB if needed) for candidates with >= 2 waveform tracks
    candidates = [
        r
        for r in records
        if _int_field(r, "n_waveform_tracks", "waveform_tracks_count", default=99) >= 2
    ]
    # Sort descending by total waveform tracks / total tracks so ventilator-rich sessions come first
    candidates.sort(
        key=lambda r: (
            _int_field(r, "n_waveform_tracks", default=0),
            _int_field(r, "n_tracks", default=0),
        ),
        reverse=True,
    )

    to_probe = [r["rel_path"] for r in candidates if r["rel_path"] not in track_index]
    if to_probe:
        print(f"Probing 8 KB .vital headers for {len(to_probe)} candidate recordings...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(probe_vital_tracks, client, rel, prefix_bytes=8192): rel
                for rel in to_probe
            }
            for fut in as_completed(futs):
                rel = futs[fut]
                track_index[rel] = fut.result()
                done += 1
                if done % 250 == 0 or done == len(to_probe):
                    tmp = index_path.with_suffix(".tmp.json")
                    tmp.write_text(json.dumps(track_index), encoding="utf-8")
                    os.replace(tmp, index_path)
                    matched_so_far = sum(
                        1
                        for trks in track_index.values()
                        if _has_paired_paw_flow(t["name"] for t in trks if t.get("rectype") == RECTYPE_WAV)
                    )
                    print(f"  probed {done}/{len(to_probe)} headers ({matched_so_far} paired found)", flush=True)

    def _matched_entries() -> list[dict[str, Any]]:
        out = []
        for r in records:
            trks = track_index.get(r["rel_path"], [])
            wav_names = [t["name"] for t in trks if t.get("rectype") == RECTYPE_WAV]
            if _has_paired_paw_flow(wav_names):
                out.append({**r, "probed_tracks": trks})
        return out

    matched = _matched_entries()

    # Fallback: if a ventilator was connected mid-session so TRKINFO appeared after 64 KB,
    # scan remaining high-track-count files where len(probed_tracks) < metadata n_tracks.
    if len(matched) < expected_paired:
        matched_set = {m["rel_path"] for m in matched}
        fallback = [
            r["rel_path"]
            for r in candidates
            if r["rel_path"] not in matched_set
            and (
                _int_field(r, "n_tracks", default=-1) > len(track_index.get(r["rel_path"], []))
                or _int_field(r, "n_waveform_tracks", default=0) >= 5
            )
        ]
        if fallback:
            print(
                f"Prefix probe found {len(matched)}/{expected_paired}; "
                f"full-stream scanning {len(fallback)} mid-session candidates...",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(probe_vital_tracks, client, rel, full_scan_if_needed=True): rel
                    for rel in fallback
                }
                for fut in as_completed(futs):
                    rel = futs[fut]
                    track_index[rel] = fut.result()
            tmp = index_path.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(track_index), encoding="utf-8")
            os.replace(tmp, index_path)
            matched = _matched_entries()

    matched.sort(key=lambda r: r["rel_path"])
    return matched


def stream_and_cache_ventilator_sessions(
    client: PhysioNetClient,
    matched_records: list[dict[str, Any]],
    *,
    cache_dir: Path = CACHE_DIR,
    workers: int = DEFAULT_WORKERS,
    limit: int = 0,
) -> list[Path]:
    """Stream each matched `.vital` session, keeping only respiratory waveforms and numerics."""
    targets = matched_records[:limit] if limit > 0 else matched_records
    sessions_dir = cache_dir / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    def _download_one(rec: dict[str, Any]) -> Path:
        rel = rec["rel_path"]
        out_path = sessions_dir / f"{_session_stem(rel)}.npz"
        if out_path.is_file():
            return out_path
        parser = VitalStreamParser(header_only=False, wave_filter=is_respiratory_waveform)
        client.stream_file(rel, parser.feed)
        session = parser.finalize_session()
        return save_cached_session(rel, session, cache_dir=cache_dir)

    missing = [
        r for r in targets if not (sessions_dir / f"{_session_stem(r['rel_path'])}.npz").is_file()
    ]
    if missing:
        print(f"Streaming and extracting {len(missing)} respiratory .vital recordings...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_download_one, rec): rec["rel_path"] for rec in missing}
            for fut in as_completed(futs):
                _ = fut.result()
                done += 1
                if done % 10 == 0 or done == len(missing):
                    print(f"  cached {done}/{len(missing)} respiratory sessions", flush=True)

    return [sessions_dir / f"{_session_stem(r['rel_path'])}.npz" for r in targets]
