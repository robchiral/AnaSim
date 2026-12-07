"""Shared DOSE-I (Database of Sedation in Endoscopy) loader, Parquet cache builder, and helpers.

Dataset: Garbe et al., "DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for
Endoscopy" (Zenodo DOI 10.5281/zenodo.18483292; technical report arXiv:2607.02570; AIME 2026).
"""

from __future__ import annotations

import ast
import concurrent.futures
import csv
import io
import json
import math
import os
import shutil
import zipfile
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from anasim.patient.domain import (
    AGE_RANGE_YEARS,
    BMI_RANGE_KG_M2,
    HEIGHT_RANGE_CM,
    WEIGHT_RANGE_KG,
)
from anasim.patient.patient import Patient

PACKAGE_DIR = Path(__file__).resolve().parent
CACHE_DIR = PACKAGE_DIR / ".dose_i_cache"
RESULTS_DIR = PACKAGE_DIR / "results"
DEFAULT_RAW_DIR = Path(os.environ.get("DOSE_I_RAW_DIR", str(PACKAGE_DIR.parent / "dose-i")))
DEFAULT_WORKERS = max(1, os.cpu_count() or 1)
SOURCE = (
    "Source: Garbe et al., DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for "
    "Endoscopy ([Zenodo DOI 10.5281/zenodo.18483292](https://doi.org/10.5281/zenodo.18483292); "
    "technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570); AIME 2026)."
)

_NUMERIC_COLS: tuple[tuple[str, str], ...] = (
    ("Intellivue/ECG_HR", "ecg_hr"),
    ("Intellivue/PLETH_HR", "pleth_hr"),
    ("Intellivue/RR", "rr"),
    ("Intellivue/PLETH_SAT_O2", "spo2"),
    ("Intellivue/PLETH_PERF_REL", "pleth_perf"),
    ("Intellivue/NIBP_SYS", "nibp_sys"),
    ("Intellivue/NIBP_DIA", "nibp_dia"),
    ("Intellivue/NIBP_MEAN", "nibp_mean"),
)


def _duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "duckdb is required to read/build DOSE-I Parquet files (pip install duckdb)."
        ) from exc
    return duckdb


def _parse_iso_ts(raw: str) -> float:
    return datetime.fromisoformat(raw).timestamp()


def _parse_bool(val: str | None) -> bool:
    return str(val or "").strip().lower() == "true"


def _parse_float(val: str | None) -> float | None:
    s = (val or "").strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _parse_int(val: str | None) -> int | None:
    v = _parse_float(val)
    return round(v) if v is not None else None


def demographics_in_domain(age: float, weight_kg: float, height_cm: float) -> bool:
    """Check AnaSim adult patient domain bounds."""
    if not (AGE_RANGE_YEARS[0] <= age <= AGE_RANGE_YEARS[1]):
        return False
    if not (WEIGHT_RANGE_KG[0] <= weight_kg <= WEIGHT_RANGE_KG[1]):
        return False
    if not (HEIGHT_RANGE_CM[0] <= height_cm <= HEIGHT_RANGE_CM[1]):
        return False
    bmi = weight_kg / (height_cm / 100.0) ** 2
    return BMI_RANGE_KG_M2[0] <= bmi <= BMI_RANGE_KG_M2[1]


def patient_from_dose_i(
    subject: dict[str, Any],
    *,
    baseline_map: float = 90.0,
    baseline_hr: float = 70.0,
    baseline_rr: float = 12.0,
    position: str = "supine",
) -> Patient:
    """Construct an AnaSim Patient from a DOSE-I subject record."""
    return Patient(
        age=float(subject["age"]),
        weight=float(subject["weight_kg"]),
        height=float(subject["height_cm"]),
        sex=str(subject["sex"]).strip().lower(),
        baseline_map=float(baseline_map),
        baseline_hr=float(baseline_hr),
        baseline_rr=float(baseline_rr),
        position=position,
    )


def _extract_data_member(args: tuple[str, str]) -> tuple[str, float, list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Worker: extract all non-waveform numeric and event rows from one DOSE-I `data/*.csv` member."""
    zip_path_str, member_name = args
    sid = Path(member_name).stem
    numerics: list[tuple[Any, ...]] = []
    events: list[tuple[Any, ...]] = []

    with zipfile.ZipFile(zip_path_str) as zf, zf.open(member_name) as f:
        hdr = f.readline().decode("utf-8").strip().split(",")
        idx = {c: i for i, c in enumerate(hdr)}
        n_cols = len(hdr)
        # First 6 columns are Time + 5 high-rate waveform channels; skip pure-waveform rows fast.
        empty_tail = b"," * (n_cols - 6)

        num_indices = [idx.get(col) for col, _ in _NUMERIC_COLS]
        i_ev = idx.get("EVENT")
        i_mi = idx.get("Misc")
        i_sc = idx.get("SOC")
        i_mo = idx.get("MOAAS")
        i_pr = idx.get("Propofol")
        i_md = idx.get("Midazolam")
        i_en = idx.get("Endoscopy")

        t0: float | None = None
        for raw in f:
            if t0 is None:
                t0 = _parse_iso_ts(raw[:23].decode("ascii"))
            raw_s = raw.rstrip(b"\r\n")
            if raw_s.endswith(empty_tail):
                continue
            parts = raw_s.decode("utf-8").split(",")
            if len(parts) < n_cols:
                continue
            ts = round(_parse_iso_ts(parts[0]) - t0, 4)

            num_vals: list[float | None] = []
            has_num = False
            for col_i in num_indices:
                if col_i is not None and parts[col_i]:
                    v = _parse_float(parts[col_i])
                    num_vals.append(v)
                    if v is not None:
                        has_num = True
                else:
                    num_vals.append(None)
            if has_num:
                numerics.append((sid, ts, *num_vals))

            if i_pr is not None and parts[i_pr]:
                v = _parse_float(parts[i_pr])
                if v is not None:
                    events.append((sid, ts, "propofol", v, ""))
            if i_md is not None and parts[i_md]:
                v = _parse_float(parts[i_md])
                if v is not None:
                    events.append((sid, ts, "midazolam", v, ""))
            if i_mo is not None and parts[i_mo]:
                v = _parse_float(parts[i_mo])
                if v is not None:
                    events.append((sid, ts, "moaas", v, ""))
            if i_sc is not None and parts[i_sc]:
                v = _parse_float(parts[i_sc])
                if v is not None:
                    events.append((sid, ts, "soc", v, ""))
            if i_en is not None and parts[i_en]:
                v = _parse_float(parts[i_en])
                if v is not None:
                    events.append((sid, ts, "endoscopy", v, ""))
            if i_ev is not None and parts[i_ev]:
                events.append((sid, ts, "event", None, parts[i_ev].strip()))
            if i_mi is not None and parts[i_mi]:
                events.append((sid, ts, "misc", None, parts[i_mi].strip()))

    return sid, float(t0 or 0.0), numerics, events


def _extract_peeg_member(args: tuple[str, str, float]) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Worker: extract 1-Hz precomputed pEEG rows aligned to recording `t0`."""
    zip_path_str, member_name, t0 = args
    sid = Path(member_name).stem.replace("_pEEG", "")
    rows: list[tuple[Any, ...]] = []
    with zipfile.ZipFile(zip_path_str) as zf, zf.open(member_name) as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
        hdr = next(reader)
        # Keep Time + the 40 pEEG feature columns (columns 1..40, before duplicated Intellivue/Propofol/MOAAS cols).
        feat_cols = [c for c in hdr[1:] if not c.startswith("Intellivue/") and c not in ("Propofol", "MOAAS", "SOC", "Endoscopy")]
        feat_idx = [hdr.index(c) for c in feat_cols]
        for parts in reader:
            if not parts:
                continue
            ts = round(_parse_iso_ts(parts[0]) - t0, 4)
            vals = [_parse_float(parts[i]) if i < len(parts) else None for i in feat_idx]
            rows.append((sid, ts, *vals))
    return feat_cols, rows


def _extract_artifact_member(args: tuple[str, str, float]) -> list[tuple[Any, ...]]:
    """Worker: extract EEG artifact interval rows aligned to recording `t0`."""
    zip_path_str, member_name, t0 = args
    sid = Path(member_name).stem.replace("_artifacts", "")
    rows: list[tuple[Any, ...]] = []
    with zipfile.ZipFile(zip_path_str) as zf, zf.open(member_name) as f:
        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
        for r in reader:
            b_ts = round(_parse_iso_ts(r["begin_idx"]) - t0, 4)
            e_ts = round(_parse_iso_ts(r["end_idx"]) - t0, 4)
            rows.append((sid, b_ts, e_ts, _parse_bool(r["is_artifact"]), _parse_int(r["reason"]) or 0))
    return rows


def ensure_cache(
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_dir: Path = CACHE_DIR,
    *,
    rebuild: bool = False,
    include_peeg: bool = True,
    workers: int = DEFAULT_WORKERS,
) -> dict[str, Path]:
    """Build compact ZSTD Parquet cache files from raw DOSE-I zip archives if absent."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "subjects": cache_dir / "subjects.parquet",
        "numerics": cache_dir / "numerics.parquet",
        "events": cache_dir / "events.parquet",
        "peeg": cache_dir / "peeg.parquet",
        "artifacts": cache_dir / "artifacts.parquet",
    }
    core_ready = all(paths[k].exists() for k in ("subjects", "numerics", "events"))
    if not rebuild and core_ready:
        return paths

    for req in ("static.zip", "metadata.zip", "data.zip"):
        if not (raw_dir / req).exists():
            raise FileNotFoundError(
                f"DOSE-I archive not found: {raw_dir / req}. "
                f"Cache files are absent in {cache_dir}; pass --raw-dir pointing to downloaded DOSE-I zips."
            )

    docs_dir = cache_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for doc_name in ("DOSE-I_ReleaseNotes.md", "Data_Use_Agreement.txt"):
        src = raw_dir / doc_name
        if src.exists():
            shutil.copy2(src, docs_dir / doc_name)

    with zipfile.ZipFile(raw_dir / "static.zip") as zf:
        static_csv = zf.read("static/DOSE-I_static_data.csv").decode("utf-8")
        static_rows = {int(r["ID"]): r for r in csv.DictReader(io.StringIO(static_csv))}
        for member in zf.namelist():
            if member.endswith(".md"):
                (docs_dir / Path(member).name).write_bytes(zf.read(member))

    with zipfile.ZipFile(raw_dir / "metadata.zip") as zf:
        meta_csv = zf.read("metadata/DOSE-I_metadata.csv").decode("utf-8")
        meta_rows = {int(r[""]): r for r in csv.DictReader(io.StringIO(meta_csv))}
        for member in zf.namelist():
            if member.endswith(".md"):
                (docs_dir / Path(member).name).write_bytes(zf.read(member))

    # 1. Extract non-waveform numerics and events from data.zip in parallel.
    data_zip = raw_dir / "data.zip"
    with zipfile.ZipFile(data_zip) as zf:
        data_members = sorted(n for n in zf.namelist() if n.endswith(".csv"))

    t0_by_sid: dict[str, float] = {}
    all_numerics: list[tuple[Any, ...]] = []
    all_events: list[tuple[Any, ...]] = []
    pool_workers = max(1, min(workers, len(data_members)))
    if pool_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=pool_workers) as pool:
            for sid, t0, nums, evs in pool.map(
                _extract_data_member,
                [(str(data_zip), m) for m in data_members],
                chunksize=2,
            ):
                t0_by_sid[sid] = t0
                all_numerics.extend(nums)
                all_events.extend(evs)
    else:
        for m in data_members:
            sid, t0, nums, evs = _extract_data_member((str(data_zip), m))
            t0_by_sid[sid] = t0
            all_numerics.extend(nums)
            all_events.extend(evs)

    # 2. Build subjects table joining static + metadata + recording anchor t0.
    subj_rows: list[tuple[Any, ...]] = []
    for num_id in sorted(static_rows):
        st = static_rows[num_id]
        mt = meta_rows[num_id]
        sid = f"10-{num_id:03d}"
        endo_raw = st.get("endoscopy_type", "[]")
        try:
            endo_list = ast.literal_eval(endo_raw) if endo_raw else []
        except (ValueError, SyntaxError):
            endo_list = [endo_raw]
        endo_str = ", ".join(str(x) for x in endo_list)
        is_bronch = any(tok in ("BSK", "EBUS") for tok in endo_list)
        other_raw = mt.get("other_events", "[]") or "[]"
        has_para = "PARA" in other_raw
        subj_rows.append(
            (
                sid,
                num_id,
                _parse_float(st.get("age")),
                str(st.get("sex", "")).strip().lower(),
                _parse_float(st.get("height")),
                _parse_float(st.get("weight")),
                _parse_float(st.get("bmi")),
                _parse_int(st.get("ASA")),
                _parse_bool(st.get("drugs_bblocker")),
                _parse_bool(st.get("drugs_opioids")),
                _parse_bool(st.get("drugs_neuroleptics")),
                _parse_bool(st.get("drugs_benzodiazepines")),
                _parse_bool(st.get("drugs_antiepileptics")),
                _parse_bool(st.get("conditions_OHS")),
                _parse_bool(st.get("conditions_SAS")),
                _parse_bool(st.get("conditions_oHE")),
                _parse_bool(st.get("conditions_CHF")),
                str(st.get("handedness", "")).strip().lower(),
                str(st.get("care_type", "")).strip().lower(),
                endo_str,
                is_bronch,
                _parse_float(mt.get("length")),
                _parse_float(mt.get("length_vital")),
                _parse_int(mt.get("endoscopies")),
                _parse_int(mt.get("SOC_trans")),
                _parse_int(mt.get("MOAAS_sum")),
                _parse_float(mt.get("dur_SOC0")),
                _parse_float(mt.get("PROP_sum")),
                _parse_int(mt.get("NIBP_sum")) or 0,
                has_para,
                other_raw,
                mt.get("residual_errors", "") or "",
                t0_by_sid.get(sid, 0.0),
            )
        )

    duckdb = _duckdb()
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE subjects (
            subject_id VARCHAR, numeric_id INT, age DOUBLE, sex VARCHAR,
            height_cm DOUBLE, weight_kg DOUBLE, bmi DOUBLE, asa INT,
            drugs_bblocker BOOLEAN, drugs_opioids BOOLEAN, drugs_neuroleptics BOOLEAN,
            drugs_benzodiazepines BOOLEAN, drugs_antiepileptics BOOLEAN,
            conditions_ohs BOOLEAN, conditions_sas BOOLEAN, conditions_ohe BOOLEAN,
            conditions_chf BOOLEAN, handedness VARCHAR, care_type VARCHAR,
            endoscopy_type VARCHAR, is_bronchoscopy BOOLEAN,
            record_length_s DOUBLE, vital_length_s DOUBLE, n_endoscopies INT,
            soc_transitions INT, moaas_count INT, dur_soc0_s DOUBLE,
            prop_sum_mg DOUBLE, nibp_sum INT, has_para BOOLEAN,
            other_events VARCHAR, residual_errors VARCHAR, t0_epoch_s DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO subjects VALUES (" + ",".join(["?"] * 33) + ")",
        subj_rows,
    )
    con.execute(
        f"COPY (SELECT * FROM subjects ORDER BY numeric_id) "
        f"TO '{str(paths['subjects']).replace(chr(39), chr(39) * 2)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    con.execute(
        """
        CREATE TABLE numerics (
            subject_id VARCHAR, t_s DOUBLE,
            ecg_hr DOUBLE, pleth_hr DOUBLE, rr DOUBLE, spo2 DOUBLE,
            pleth_perf DOUBLE, nibp_sys DOUBLE, nibp_dia DOUBLE, nibp_mean DOUBLE
        )
        """
    )
    con.executemany("INSERT INTO numerics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", all_numerics)
    con.execute(
        f"COPY (SELECT * FROM numerics ORDER BY subject_id, t_s) "
        f"TO '{str(paths['numerics']).replace(chr(39), chr(39) * 2)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    con.execute(
        """
        CREATE TABLE events (
            subject_id VARCHAR, t_s DOUBLE, kind VARCHAR, value_num DOUBLE, value_str VARCHAR
        )
        """
    )
    con.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?)", all_events)
    con.execute(
        f"COPY (SELECT * FROM events ORDER BY subject_id, t_s, kind) "
        f"TO '{str(paths['events']).replace(chr(39), chr(39) * 2)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # 3. Optional pEEG and artifact archives.
    peeg_zip = raw_dir / "pEEG.zip"
    if include_peeg and peeg_zip.exists():
        with zipfile.ZipFile(peeg_zip) as zf:
            peeg_members = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        peeg_tasks = [
            (str(peeg_zip), m, t0_by_sid.get(Path(m).stem.replace("_pEEG", ""), 0.0))
            for m in peeg_members
        ]
        feat_cols: list[str] = []
        peeg_rows: list[tuple[Any, ...]] = []
        if pool_workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=pool_workers) as pool:
                for cols, rows in pool.map(_extract_peeg_member, peeg_tasks, chunksize=4):
                    if not feat_cols:
                        feat_cols = cols
                    peeg_rows.extend(rows)
        else:
            for t in peeg_tasks:
                cols, rows = _extract_peeg_member(t)
                if not feat_cols:
                    feat_cols = cols
                peeg_rows.extend(rows)
        if feat_cols and peeg_rows:
            col_defs = ", ".join(f'"{c}" DOUBLE' for c in feat_cols)
            con.execute(f"CREATE TABLE peeg (subject_id VARCHAR, t_s DOUBLE, {col_defs})")
            placeholders = ",".join(["?"] * (2 + len(feat_cols)))
            con.executemany(f"INSERT INTO peeg VALUES ({placeholders})", peeg_rows)
            con.execute(
                f"COPY (SELECT * FROM peeg ORDER BY subject_id, t_s) "
                f"TO '{str(paths['peeg']).replace(chr(39), chr(39) * 2)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

    art_zip = raw_dir / "artifacts.zip"
    if include_peeg and art_zip.exists():
        with zipfile.ZipFile(art_zip) as zf:
            art_members = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        art_tasks = [
            (str(art_zip), m, t0_by_sid.get(Path(m).stem.replace("_artifacts", ""), 0.0))
            for m in art_members
        ]
        art_rows: list[tuple[Any, ...]] = []
        if pool_workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=pool_workers) as pool:
                for rows in pool.map(_extract_artifact_member, art_tasks, chunksize=4):
                    art_rows.extend(rows)
        else:
            for t in art_tasks:
                art_rows.extend(_extract_artifact_member(t))
        if art_rows:
            con.execute(
                """
                CREATE TABLE artifacts (
                    subject_id VARCHAR, begin_s DOUBLE, end_s DOUBLE,
                    is_artifact BOOLEAN, reason INT
                )
                """
            )
            con.executemany("INSERT INTO artifacts VALUES (?, ?, ?, ?, ?)", art_rows)
            con.execute(
                f"COPY (SELECT * FROM artifacts ORDER BY subject_id, begin_s) "
                f"TO '{str(paths['artifacts']).replace(chr(39), chr(39) * 2)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

    return paths


def load_subjects(
    cache_dir: Path = CACHE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    where: str = "1=1",
) -> list[dict[str, Any]]:
    """Load DOSE-I subject records from `subjects.parquet`."""
    paths = ensure_cache(raw_dir=raw_dir, cache_dir=cache_dir)
    con = _duckdb().connect()
    cur = con.execute(
        f"SELECT * FROM read_parquet('{paths['subjects']!s}') WHERE {where} ORDER BY numeric_id"
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def load_numerics(
    subject_ids: Sequence[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, dict[str, np.ndarray]]:
    """Load per-subject non-waveform monitor arrays from `numerics.parquet`."""
    paths = ensure_cache(raw_dir=raw_dir, cache_dir=cache_dir)
    con = _duckdb().connect()
    if subject_ids is not None:
        if not subject_ids:
            return {}
        con.execute("CREATE TEMP TABLE ids (subject_id VARCHAR)")
        con.executemany("INSERT INTO ids VALUES (?)", [(sid,) for sid in subject_ids])
        sql = (
            f"SELECT n.* FROM read_parquet('{paths['numerics']!s}') n "
            f"SEMI JOIN ids USING (subject_id) ORDER BY n.subject_id, n.t_s"
        )
    else:
        sql = f"SELECT * FROM read_parquet('{paths['numerics']!s}') ORDER BY subject_id, t_s"

    rows = con.execute(sql).fetchall()
    buckets: dict[str, list[tuple[Any, ...]]] = {}
    for r in rows:
        buckets.setdefault(r[0], []).append(r[1:])

    field_names = ("t_s", "ecg_hr", "pleth_hr", "rr", "spo2", "pleth_perf", "nibp_sys", "nibp_dia", "nibp_mean")
    out: dict[str, dict[str, np.ndarray]] = {}
    for sid, items in buckets.items():
        arr = np.array([[np.nan if v is None else float(v) for v in row] for row in items], dtype=float)
        out[sid] = {name: arr[:, col_i] for col_i, name in enumerate(field_names)}
    if subject_ids is not None:
        for sid in subject_ids:
            out.setdefault(sid, {name: np.array([], dtype=float) for name in field_names})
    return out


def load_events(
    subject_ids: Sequence[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, list[dict[str, Any]]]:
    """Load per-subject dosing and clinical annotation events from `events.parquet`."""
    paths = ensure_cache(raw_dir=raw_dir, cache_dir=cache_dir)
    con = _duckdb().connect()
    if subject_ids is not None:
        if not subject_ids:
            return {}
        con.execute("CREATE TEMP TABLE ids (subject_id VARCHAR)")
        con.executemany("INSERT INTO ids VALUES (?)", [(sid,) for sid in subject_ids])
        sql = (
            f"SELECT e.subject_id, e.t_s, e.kind, e.value_num, e.value_str "
            f"FROM read_parquet('{paths['events']!s}') e "
            f"SEMI JOIN ids USING (subject_id) ORDER BY e.subject_id, e.t_s, e.kind"
        )
    else:
        sql = f"SELECT subject_id, t_s, kind, value_num, value_str FROM read_parquet('{paths['events']!s}') ORDER BY subject_id, t_s, kind"

    grouped: dict[str, list[dict[str, Any]]] = {sid: [] for sid in (subject_ids or ())}
    for sid, t_s, kind, val_num, val_str in con.execute(sql).fetchall():
        grouped.setdefault(sid, []).append(
            {
                "t_s": float(t_s),
                "kind": kind,
                "value_num": None if val_num is None else float(val_num),
                "value_str": val_str or "",
            }
        )
    return grouped


def mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap 95% CI."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (math.nan, math.nan, math.nan)
    mean = float(arr.mean())
    if len(arr) == 1:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (mean, float(lo), float(hi))


def median_iqr(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Median and interquartile range (25th, 75th percentiles)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (math.nan, math.nan, math.nan)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return (float(q50), float(q25), float(q75))


def fmt_mean_ci(triple: tuple[float, float, float], digits: int = 1) -> str:
    m, lo, hi = triple
    if not math.isfinite(m):
        return "-"
    return f"{m:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def fmt_med_iqr(triple: tuple[float, float, float], digits: int = 1, suffix: str = "") -> str:
    m, q25, q75 = triple
    if not math.isfinite(m):
        return "-"
    return f"{m:.{digits}f}{suffix} ({q25:.{digits}f} to {q75:.{digits}f})"


def write_results(
    stem: str,
    lines: Iterable[str],
    payload: dict[str, Any],
    *,
    output_dir: Path = RESULTS_DIR,
) -> tuple[Path, Path]:
    """Write Markdown report and JSON summary under `validation/dose_i/results/`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{stem}.md"
    json_path = output_dir / f"{stem}.json"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return md_path, json_path


def utc_date() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build compact DOSE-I Parquet cache for AnaSim validation.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--no-peeg", action="store_true", help="Skip extracting pEEG and artifacts archives.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    paths = ensure_cache(
        raw_dir=args.raw_dir,
        cache_dir=args.cache,
        rebuild=args.rebuild,
        include_peeg=not args.no_peeg,
        workers=args.workers,
    )
    con = _duckdb().connect()
    for key in ("subjects", "numerics", "events", "peeg", "artifacts"):
        p = paths[key]
        if p.exists():
            n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{p}')").fetchone()[0]
            mb = p.stat().st_size / (1024 * 1024)
            print(f"Cached {key:10s}: {n:8d} rows ({mb:.2f} MB) -> {p}")
