"""Shared VitalDB track loading, cohort filtering, preop-lab mapping, and patient-grouped CV."""

from __future__ import annotations

import csv
import functools
import gzip
import importlib
import io
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.patient.domain import (  # noqa: E402
    CREATININE_CLEARANCE_RANGE_ML_MIN,
    HEMOGLOBIN_RANGE_G_DL,
)
from anasim.patient.patient import Patient  # noqa: E402
from validation.stats import demographics_in_domain as _demographics_in_domain  # noqa: E402

_DUCKDB_LOCAL = threading.local()
_ZIP_LOCAL = threading.local()

CACHE = ROOT / ".vitaldb_cache"
TRACK_ARCHIVE_NAME = "tracks.zip"
DEFAULT_WORKERS = os.cpu_count() or 8
API = "https://api.vitaldb.net"
SOURCE = "https://doi.org/10.1038/s41597-022-01411-5"
WAVE_DT = 1.0 / 62.5  # Dräger Primus waveform interval (s)
CM_PER_MBAR = 1.0197
REMI_RATES = ("Orchestra/RFTN20_RATE", "Orchestra/RFTN50_RATE")
REMI_UG_PER_ML = {"Orchestra/RFTN20_RATE": 20.0, "Orchestra/RFTN50_RATE": 50.0}
VASOACTIVE = ("NEPI", "PHEN", "EPI", "DOPA", "DOBU", "VASO", "NTG", "NPS", "MRN", "DTZ", "AMD", "PGE1")

_PLAUSIBLE_CREATININE_MG_DL = (0.2, 20.0)


class Excluded(ValueError):
    """A recording fails a prespecified input or measurement quality rule."""


def _track_zip(cache_dir: Path) -> tuple[zipfile.ZipFile, frozenset[str]] | None:
    """Return a fork- and thread-safe read-only handle to `<cache_dir>/tracks.zip` if present."""
    zip_path = cache_dir / TRACK_ARCHIVE_NAME
    try:
        st = zip_path.stat()
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    resolved = zip_path.resolve()
    pid = os.getpid()
    if getattr(_ZIP_LOCAL, "pid", None) != pid:
        _ZIP_LOCAL.pid = pid
        _ZIP_LOCAL.handles = {}
    handles: dict[Path, tuple[tuple[int, int], zipfile.ZipFile, frozenset[str]]] = _ZIP_LOCAL.handles
    cached = handles.get(resolved)
    if cached is not None and cached[0] == stamp:
        return cached[1], cached[2]
    if cached is not None:
        try:
            cached[1].close()
        except OSError:
            pass
    zf = zipfile.ZipFile(resolved, "r")
    names = frozenset(zf.namelist())
    handles[resolved] = (stamp, zf, names)
    return zf, names


def _zip_has_member(cache_dir: Path, name: str) -> bool:
    entry = _track_zip(cache_dir)
    return entry is not None and name in entry[1]


def _zip_read_member(cache_dir: Path, name: str) -> bytes | None:
    entry = _track_zip(cache_dir)
    if entry is None or name not in entry[1]:
        return None
    return entry[0].read(name)


_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


@functools.lru_cache(maxsize=1)
def _zstd_backend() -> tuple[str, Any]:
    try:
        return "stdlib", importlib.import_module("compression.zstd")
    except ImportError:
        try:
            return "zstandard", importlib.import_module("zstandard")
        except ImportError as exc:
            raise RuntimeError(
                "zstd-compressed VitalDB tracks.zip requires Python 3.14+ or the 'zstandard' package."
            ) from exc


def _zstd_compress(raw: bytes, level: int) -> bytes:
    kind, mod = _zstd_backend()
    if kind == "stdlib":
        return bytes(mod.compress(raw, level=level))
    return bytes(mod.ZstdCompressor(level=level).compress(raw))


def _zstd_decompress(raw: bytes) -> bytes:
    kind, mod = _zstd_backend()
    if kind == "stdlib":
        return bytes(mod.decompress(raw))
    return bytes(mod.ZstdDecompressor().decompress(raw))


def _decompress_raw(raw: bytes) -> bytes:
    if raw.startswith(b"\x1f\x8b"):
        return gzip.decompress(raw)
    if raw.startswith(_ZSTD_MAGIC):
        return _zstd_decompress(raw)
    return raw


def _recompress_track_for_zip(args: tuple[Path, int]) -> tuple[str, bytes]:
    path, level = args
    raw = _decompress_raw(path.read_bytes())
    return path.name, _zstd_compress(raw, level)


def pack_track_cache(
    cache: Path | None = None,
    *,
    output: Path | None = None,
    remove_csvs: bool = False,
    zstd_level: int | None = None,
    workers: int = DEFAULT_WORKERS,
) -> Path:
    """Pack all 40-char hex VitalDB track CSVs in ``cache`` into a single ZIP_STORED ``tracks.zip``.

    When ``zstd_level`` is None, stores each existing gzipped CSV verbatim (~0.8% overhead).
    When ``zstd_level`` is set (e.g. 15), recompresses each track with zstd in parallel (~24% smaller
    than gzip with faster decompression and identical O(1) random access).
    """
    cache_dir = CACHE if cache is None else cache
    out_path = (cache_dir / TRACK_ARCHIVE_NAME) if output is None else output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csvs = sorted(
        p for p in cache_dir.iterdir()
        if p.is_file() and p.suffix == ".csv" and len(p.stem) == 40
    )
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            if zstd_level is None:
                for p in csvs:
                    zf.write(p, arcname=p.name)
            elif workers > 1 and len(csvs) > 32:
                tasks = [(p, zstd_level) for p in csvs]
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for name, payload in pool.map(_recompress_track_for_zip, tasks, chunksize=64):
                        zf.writestr(name, payload)
            else:
                for p in csvs:
                    name, payload = _recompress_track_for_zip((p, zstd_level))
                    zf.writestr(name, payload)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    if remove_csvs:
        for p in csvs:
            p.unlink(missing_ok=True)
    return out_path


def fetch(name: str, url: str, *, cache: Path | None = None) -> str:
    """Read a VitalDB CSV from the local cache (or tracks.zip), downloading atomically on first access."""
    cache_dir = CACHE if cache is None else cache
    path = cache_dir / name
    if path.exists():
        raw = path.read_bytes()
    else:
        archived = _zip_read_member(cache_dir, name)
        if archived is not None:
            raw = archived
        else:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{name}.{os.getpid()}.{threading.get_ident()}.tmp")
            last_error: Exception | None = None
            for attempt in range(3):
                try:
                    try:
                        with urllib.request.urlopen(url, timeout=180) as response:
                            tmp.write_bytes(response.read())
                    except urllib.error.URLError:
                        # Some Python installs lack CA certificates; curl uses the system store.
                        subprocess.run(["curl", "-sf", "-m", "180", "-o", str(tmp), url], check=True)
                    os.replace(tmp, path)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    tmp.unlink(missing_ok=True)
                    if attempt < 2:
                        time.sleep(1.0 + attempt)
            if last_error is not None:
                raise last_error
            raw = path.read_bytes()
    return _decompress_raw(raw).decode("utf-8-sig")


def is_cached_file(name: str, *, cache: Path | None = None) -> bool:
    """Return True if a VitalDB cache file (catalog or track CSV) exists on disk or inside tracks.zip."""
    cache_dir = CACHE if cache is None else cache
    return (cache_dir / name).exists() or _zip_has_member(cache_dir, name)


def is_track_cached(tid: str, *, cache: Path | None = None) -> bool:
    """Return True if a VitalDB track CSV is already present on disk or inside tracks.zip."""
    return is_cached_file(f"{tid}.csv", cache=cache)


def prefetch_tracks(tids: Iterable[str], *, workers: int = 16, cache: Path | None = None) -> int:
    """Download any missing VitalDB track CSVs in parallel; returns count fetched."""
    cache_dir = CACHE if cache is None else cache
    missing = sorted({tid for tid in tids if not is_track_cached(tid, cache=cache_dir)})
    if not missing:
        return 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda tid: fetch(f"{tid}.csv", f"{API}/{tid}", cache=cache_dir), missing))
    return len(missing)


_ORIG_FETCH = fetch


def _duckdb_conn():
    pid = os.getpid()
    if getattr(_DUCKDB_LOCAL, "pid", None) == pid:
        con = getattr(_DUCKDB_LOCAL, "con", None)
        if con is not None:
            return con
    try:
        import duckdb
    except ImportError:
        _DUCKDB_LOCAL.pid = pid
        _DUCKDB_LOCAL.con = False
        return False
    con = duckdb.connect()
    con.execute("SET threads = 1")
    _DUCKDB_LOCAL.pid = pid
    _DUCKDB_LOCAL.con = con
    return con


def _load_track_duckdb(path: Path, wave: bool) -> tuple[np.ndarray, np.ndarray] | None:
    con = _duckdb_conn()
    if con is False or not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            comp = "gzip" if fh.read(2) == b"\x1f\x8b" else "none"
        sql_path = str(path).replace("'", "''")
        res = con.execute(
            f"SELECT t, v FROM read_csv('{sql_path}', delim=',', header=true, auto_detect=false, "
            f"compression='{comp}', columns={{'t':'DOUBLE','v':'DOUBLE'}}, null_padding=true, nullstr='')"
        ).fetchnumpy()
    except Exception:
        return None
    t_raw = res["t"]
    v_raw = res["v"]
    t_missing = np.ma.getmaskarray(t_raw)
    v_missing = np.ma.getmaskarray(v_raw)
    t_arr = np.ma.filled(t_raw, np.nan).astype(float, copy=False)
    v_arr = np.ma.filled(v_raw, np.nan).astype(float, copy=False)
    if not wave:
        ok = (~t_missing) & (~v_missing)
        return t_arr[ok], v_arr[ok]
    has_t = ~t_missing
    if not np.any(has_t):
        return np.array([], dtype=float), np.array([], dtype=float)
    first = int(np.argmax(has_t))
    t_sub = t_arr[first:]
    v_sub = v_arr[first:]
    has_sub = has_t[first:]
    v_ok = ~v_missing[first:]
    idx = np.arange(len(t_sub))
    seg_start = np.maximum.accumulate(np.where(has_sub, idx, 0))
    t_filled = t_sub[seg_start] + (idx - seg_start) * WAVE_DT
    return t_filled[v_ok], v_sub[v_ok]


def _parse_track_text(text: str, wave: bool) -> tuple[np.ndarray, np.ndarray]:
    """Parse VitalDB track CSV text with exact segment-offset timestamps matching DuckDB."""
    lines = iter(text.splitlines())
    next(lines, None)
    times: list[float] = []
    values: list[float] = []
    if not wave:
        for line in lines:
            stamp, _, value = line.partition(",")
            if stamp and value:
                times.append(float(stamp))
                values.append(float(value))
        return np.array(times, dtype=float), np.array(values, dtype=float)
    seg_t: float | None = None
    step = 0
    for line in lines:
        stamp, _, value = line.partition(",")
        if stamp:
            seg_t = float(stamp)
            step = 0
        elif seg_t is not None:
            step += 1
        else:
            continue
        if value:
            times.append(seg_t + step * WAVE_DT)
            values.append(float(value))
    return np.array(times, dtype=float), np.array(values, dtype=float)


def load_track(tid: str, wave: bool = False, *, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Waveform rows carry a time only at segment starts; numeric rows always do."""
    cache_dir = CACHE if cache is None else cache
    name = f"{tid}.csv"
    path = cache_dir / name
    if fetch is _ORIG_FETCH:
        if path.is_file():
            fast = _load_track_duckdb(path, wave)
            if fast is not None:
                return fast
        else:
            archived = _zip_read_member(cache_dir, name)
            if archived is not None:
                return _parse_track_text(_decompress_raw(archived).decode("utf-8-sig"), wave)
    return _parse_track_text(fetch(name, f"{API}/{tid}", cache=cache), wave)


def numeric_track(tid: str, *, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load a finite, time-ordered, deduplicated numeric track."""
    time, values = load_track(tid, cache=cache)
    finite = np.isfinite(time) & np.isfinite(values)
    time, values = time[finite], values[finite]
    order = np.argsort(time, kind="stable")
    time, values = time[order], values[order]
    # Keep the last packet at an identical timestamp.
    unique = np.r_[np.diff(time) > 0, True] if len(time) else np.array([], dtype=bool)
    time, values = time[unique], values[unique]
    if len(time) < 2:
        raise Excluded("insufficient finite track data")
    return time, values


def held(series: tuple[np.ndarray, np.ndarray], grid: np.ndarray, max_age: float) -> np.ndarray:
    """Use the last recorded value; never bridge a gap beyond max_age seconds."""
    time, values = series
    index = np.searchsorted(time, grid, side="right") - 1
    clipped = np.maximum(index, 0)
    valid = (index >= 0) & (grid <= time[-1]) & (grid - time[clipped] <= max_age)
    return np.where(valid, values[clipped], np.nan)


def covered(series: tuple[np.ndarray, np.ndarray], start: float, end: float, max_gap: float) -> None:
    """Require dense track coverage across [start, end] with no gap exceeding max_gap."""
    time, _ = series
    inside = time[(time >= start) & (time <= end)]
    if (
        len(inside) < 2
        or inside[0] - start > max_gap
        or end - inside[-1] > max_gap
        or np.max(np.diff(inside)) > max_gap
    ):
        raise Excluded("incomplete input history")


def time_grid(start: float, end: float, dt: float) -> np.ndarray:
    if dt <= 0:
        raise ValueError("dt must be positive")
    start_f, end_f, dt_f = float(start), float(end), float(dt)
    if end_f <= start_f:
        return np.array([end_f], dtype=float)
    n = math.floor((end_f - start_f) / dt_f)
    base = start_f + np.arange(n + 1, dtype=float) * dt_f
    base = base[base < end_f - 1e-9 * dt_f]
    if len(base) == 0:
        return np.array([start_f, end_f], dtype=float)
    return np.r_[base, end_f]


def delivered_volume(rate: tuple[np.ndarray, np.ndarray], grid: np.ndarray) -> np.ndarray:
    """Integrate recorded mL/h exactly between packets, then sample cumulative mL."""
    time, values = rate
    cumulative = np.r_[0.0, np.cumsum(values[:-1] * np.diff(time) / 3600.0)]
    if grid[0] < time[0] or grid[-1] > time[-1]:
        raise Excluded("delivery replay outside recorded interval")
    return np.interp(grid, time, cumulative)


def optional_float(case: dict[str, Any], key: str) -> float | None:
    raw = case.get(key)
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def amount(case: dict[str, Any], key: str) -> float:
    value = optional_float(case, key)
    return value if value is not None else 0.0


def cockcroft_gault_crcl(age: float, weight: float, height: float, sex: str, scr_mg_dl: float) -> float:
    """Cockcroft-Gault CrCl (mL/min) using adjusted body weight whenever actual weight exceeds IBW."""
    height_in = height / 2.54
    ibw = (50.0 if sex == "male" else 45.5) + 2.3 * (height_in - 60.0)
    ibw = max(40.0, ibw)
    cg_weight = ibw + 0.4 * (weight - ibw) if weight > ibw else weight
    crcl = ((140.0 - age) * cg_weight) / (72.0 * scr_mg_dl)
    if sex == "female":
        crcl *= 0.85
    lo, hi = CREATININE_CLEARANCE_RANGE_ML_MIN
    return float(min(hi, max(lo, crcl)))


def has_plausible_creatinine(case: dict[str, Any]) -> bool:
    """True when recorded preop creatinine lies inside the plausible mg/dL bounds."""
    scr = optional_float(case, "preop_cr")
    return scr is not None and _PLAUSIBLE_CREATININE_MG_DL[0] <= scr <= _PLAUSIBLE_CREATININE_MG_DL[1]


def in_anasim_domain(case: dict[str, Any]) -> bool:
    """True if demographics (and recorded preop Hb, if present) lie inside AnaSim's domain."""
    if case.get("sex") not in ("M", "F"):
        return False
    age = optional_float(case, "age")
    weight = optional_float(case, "weight")
    height = optional_float(case, "height")
    if age is None or weight is None or height is None or height <= 0:
        return False
    if not _demographics_in_domain(age, weight, height):
        return False
    hb = optional_float(case, "preop_hb")
    if hb is not None and not (HEMOGLOBIN_RANGE_G_DL[0] <= hb <= HEMOGLOBIN_RANGE_G_DL[1]):
        return False
    return True


def patient_from_case(
    case: dict[str, Any],
    *,
    baseline_map: float = 90.0,
    baseline_hr: float = 70.0,
    use_preop_labs: bool = True,
) -> Patient:
    """Construct an AnaSim Patient from a VitalDB case row, wiring preop Hb, CrCl, and type 2 diabetes when recorded."""
    if case.get("sex") not in ("M", "F"):
        raise Excluded("missing patient sex")
    age = optional_float(case, "age")
    weight = optional_float(case, "weight")
    height = optional_float(case, "height")
    if age is None or weight is None or height is None or height <= 0:
        raise Excluded("missing patient demographics")
    if not _demographics_in_domain(age, weight, height):
        raise Excluded("outside simulator patient domain")
    sex = "male" if case["sex"] == "M" else "female"
    kwargs: dict[str, Any] = {
        "age": age,
        "weight": weight,
        "height": height,
        "sex": sex,
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
    }
    if use_preop_labs:
        hb = optional_float(case, "preop_hb")
        if hb is not None:
            if not (HEMOGLOBIN_RANGE_G_DL[0] <= hb <= HEMOGLOBIN_RANGE_G_DL[1]):
                raise Excluded("preop hemoglobin outside simulator domain")
            kwargs["baseline_hb"] = hb
        if has_plausible_creatinine(case):
            scr = optional_float(case, "preop_cr")
            assert scr is not None
            kwargs["creatinine_clearance_ml_min"] = cockcroft_gault_crcl(age, weight, height, sex, scr)
        if str(case.get("preop_dm") or "").strip() == "1":
            kwargs["type2_diabetes"] = True
    return Patient(**kwargs)


def pft_group(case: dict[str, Any]) -> str:
    """Classify VitalDB preop_pft text into Normal, Obstructive, Restrictive, or Unknown."""
    label = (case.get("preop_pft") or "").strip().lower()
    if not label:
        return "Unknown"
    if label == "normal":
        return "Normal"
    if "obstructive" in label:
        return "Obstructive"
    if "restrictive" in label:
        return "Restrictive"
    return "Unknown"


def is_legacy_core(case: dict[str, Any]) -> bool:
    """Legacy-core narrow reference subset: age <= 70, weight <= 100, BMI <= 32, open supine."""
    age = optional_float(case, "age")
    weight = optional_float(case, "weight")
    height = optional_float(case, "height")
    if age is None or weight is None or height is None or height <= 0:
        return False
    bmi = weight / (height / 100.0) ** 2
    return (
        18.0 <= age <= 70.0
        and 50.0 <= weight <= 100.0
        and 150.0 <= height <= 200.0
        and 18.0 <= bmi <= 32.0
        and case.get("approach") == "Open"
        and case.get("position") == "Supine"
    )


def is_legacy_hemo_core(case: dict[str, Any]) -> bool:
    """Legacy-core TIVA hemodynamic reference subset: GenSurg, ASA 1-2, normotensive, weight <= 100, BMI <= 32."""
    weight = optional_float(case, "weight")
    height = optional_float(case, "height")
    if weight is None or height is None or height <= 0:
        return False
    bmi = weight / (height / 100.0) ** 2
    return (
        weight <= 100.0
        and bmi <= 32.0
        and case.get("department") == "General surgery"
        and case.get("asa") in ("1", "2")
        and case.get("preop_htn") == "0"
    )


@functools.lru_cache(maxsize=4)
def _load_catalog(
    cache_dir: Path, trks_mtime: int, cases_mtime: int,
) -> tuple[dict[int, dict[str, str]], tuple[dict[str, str], ...]]:
    del trks_mtime, cases_mtime
    tracks: dict[int, dict[str, str]] = {}
    reader = csv.reader(io.StringIO(fetch("trks.csv", f"{API}/trks", cache=cache_dir)))
    header = next(reader, None)
    if header:
        case_i, name_i, tid_i = header.index("caseid"), header.index("tname"), header.index("tid")
        for row in reader:
            tracks.setdefault(int(row[case_i]), {})[row[name_i]] = row[tid_i]
    all_cases = tuple(sorted(
        csv.DictReader(io.StringIO(fetch("cases.csv", f"{API}/cases", cache=cache_dir))),
        key=lambda row: int(row["caseid"]),
    ))
    return tracks, all_cases


def domain_cases(
    required: Sequence[str],
    *,
    typical_only: bool = True,
    open_supine_only: bool | None = None,
    supine_only: bool = False,
    exclude_tracks: Sequence[str] = (),
    deduplicate_subjects: bool = True,
    eligible_fn: Callable[[dict[str, str], dict[str, str]], bool] | None = None,
    cache: Path | None = None,
) -> list[tuple[dict[str, str], dict[str, str]]]:
    """Adults in AnaSim's domain under general anesthesia with a single-lumen oral tube.

    When ``open_supine_only`` is explicitly given it controls approach/position filtering;
    otherwise ``typical_only=True`` restricts to open supine cases and ``typical_only=False``
    retains all oral single-lumen general anesthetics inside AnaSim's patient domain.
    When ``eligible_fn`` is provided, it is applied before subject deduplication so an
    ineligible earlier case for the same subject does not shadow an eligible later case.
    """
    restrict_open_supine = typical_only if open_supine_only is None else open_supine_only
    cache_dir = (CACHE if cache is None else cache).resolve()
    trks_path = cache_dir / "trks.csv"
    cases_path = cache_dir / "cases.csv"
    if not trks_path.exists():
        fetch("trks.csv", f"{API}/trks", cache=cache_dir)
    if not cases_path.exists():
        fetch("cases.csv", f"{API}/cases", cache=cache_dir)
    tracks, all_cases = _load_catalog(cache_dir, trks_path.stat().st_mtime_ns, cases_path.stat().st_mtime_ns)
    out: list[tuple[dict[str, str], dict[str, str]]] = []
    seen_subjects: set[str] = set()
    for case in all_cases:
        if (
            case["ane_type"] != "General"
            or case["dltubesize"]
            or case.get("lmasize")
            or case["airway"] != "Oral"
        ):
            continue
        if not in_anasim_domain(case):
            continue
        if restrict_open_supine and (case["approach"] != "Open" or case["position"] != "Supine"):
            continue
        if supine_only and case["position"] != "Supine":
            continue
        trk = tracks.get(int(case["caseid"]), {})
        if not all(name in trk for name in required):
            continue
        if any(name in trk for name in exclude_tracks):
            continue
        if eligible_fn is not None and not eligible_fn(case, trk):
            continue
        subject = case.get("subjectid", "")
        if deduplicate_subjects and subject:
            if subject in seen_subjects:
                continue
            seen_subjects.add(subject)
        out.append((case, trk))
    return out


def kfold_splits(
    items: Sequence[Any],
    *,
    n_folds: int = 5,
    seed: int = 20261024,
    group_key: Callable[[Any], Any] | None = None,
    strata: Callable[[Any], Any] | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Deterministic patient-grouped, optionally stratified k-fold index splits.

    All items sharing ``group_key(item)`` stay in the same fold. Stratification assigns
    groups within each stratum round-robin across folds after seeded shuffling.
    """
    n = len(items)
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    groups: dict[Any, list[int]] = {}
    for idx, item in enumerate(items):
        key = idx if group_key is None else group_key(item)
        groups.setdefault(key, []).append(idx)
    if len(groups) < n_folds:
        raise ValueError(f"cannot build {n_folds} folds from {len(groups)} groups")

    rng = np.random.default_rng(seed)
    by_stratum: dict[Any, list[list[int]]] = {}
    for member_indices in groups.values():
        stratum = None if strata is None else strata(items[member_indices[0]])
        by_stratum.setdefault(stratum, []).append(member_indices)

    fold_val: list[list[int]] = [[] for _ in range(n_folds)]
    cursor = 0
    for stratum in sorted(by_stratum, key=str):
        stratum_groups = by_stratum[stratum]
        order = rng.permutation(len(stratum_groups))
        for pos in order:
            fold_val[cursor % n_folds].extend(stratum_groups[int(pos)])
            cursor += 1

    all_indices = set(range(n))
    splits: list[tuple[list[int], list[int]]] = []
    for val in fold_val:
        val_sorted = sorted(val)
        train_sorted = sorted(all_indices.difference(val_sorted))
        splits.append((train_sorted, val_sorted))
    return splits
