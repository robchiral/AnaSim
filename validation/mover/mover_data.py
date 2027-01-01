"""Shared MOVER (UCI EPIC) dataset loader, Parquet cache, parsers, and helpers."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from anasim.patient.domain import AGE_RANGE_YEARS, HEMOGLOBIN_RANGE_G_DL
from anasim.patient.patient import Patient
from validation.stats import (
    demographics_in_domain as demographics_in_domain,
)
from validation.stats import (
    fmt_mean_ci as fmt_mean_ci,
)
from validation.stats import (
    fmt_med_iqr as fmt_med_iqr,
)
from validation.stats import (
    mean_ci as mean_ci,
)
from validation.stats import (
    median_iqr as median_iqr,
)
from validation.stats import (
    utc_date as utc_date,
)
from validation.stats import write_results as _write_results
from validation.vitaldb.vitaldb_data import cockcroft_gault_crcl

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_MOVER_DIR = Path(os.environ.get("MOVER_DATA_DIR", str(PACKAGE_DIR.parent / "MOVER")))
CACHE_DIR = PACKAGE_DIR / ".mover_cache"
CACHE_VERSION = 3
RESULTS_DIR = PACKAGE_DIR / "results"
DEFAULT_WORKERS = max(1, os.cpu_count() or 1)
SOURCE = (
    "Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) "
    "(MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084)."
)

OZ_TO_KG = 0.028349523125

_HEIGHT_FT_IN_RE = re.compile(r"^\s*(\d+)\s*'\s*(\d*(?:\.\d+)?)\s*\"?\s*$")
_BP_PAIR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
_LAP_RE = re.compile(
    r"LAPAROSCOP|ROBOT(?:IC|\s*-?\s*ASSIST)|GASTRECTOMY.*SLEEVE|SLEEVE\s+GASTRECTOMY|"
    r"CHOLECYSTECTOMY.*LAP|COLECTOMY.*LAP|PROSTATECTOMY.*ROBOT|NEPHRECTOMY.*ROBOT",
    re.IGNORECASE,
)
_NON_ABD_ROBOT_RE = re.compile(
    r"CRANI|STEREOTACT|DEEP\s+BRAIN|DBS|BRAIN|NEURO|SEEG|SHUNT|"
    r"THORAC|LUNG|LOBECTOMY|WEDGE\s+RESECTION|THYMECTOMY|VATS|ESOPHAGECTOMY|MEDIASTIN|"
    r"TRANSORAL|TORS|THYROID|PARATHYROID|TONSIL|BASE\s+OF\s+TONGUE|NECK\s+DISSECTION|"
    r"SPINE|SPINAL|LAMINECTOMY|VERTEBR|LUMBAR|CERVICAL\s+FUSION|PEDICLE\s+SCREW|"
    r"KNEE|HIP|ARTHROPLASTY|JOINT\s+REPLACEMENT|MAKO|TKA|THA|ORTHOPED",
    re.IGNORECASE,
)
_NON_PNEUMO_SCOPE_RE = re.compile(
    r"ARTHROSCOP|CYSTOSCOP|URETEROSCOP|HYSTEROSCOP|COLONOSCOP|BRONCHOSCOP|"
    r"ESOPHAGOGASTRO|EGD|LARYNGOSCOP|ENDOSCOPIC\s+SINUS",
    re.IGNORECASE,
)

# Vasoactive / autonomic drugs tracked for strict pressor-free filtering and bolus validation.
VASOACTIVE_DRUGS = frozenset(
    {
        "phenylephrine",
        "ephedrine",
        "norepinephrine",
        "epinephrine",
        "vasopressin",
        "esmolol",
        "labetalol",
        "metoprolol",
        "propranolol",
        "diltiazem",
        "verapamil",
        "amiodarone",
        "adenosine",
        "enalaprilat",
        "nitroprusside",
        "atropine",
        "glycopyrrolate",
        "nitroglycerin",
        "nicardipine",
        "clevidipine",
        "hydralazine",
        "milrinone",
        "dobutamine",
        "dopamine",
        "dexmedetomidine",
    }
)


_DUCKDB_LOCAL = threading.local()


def _duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "duckdb is required to query MOVER CSV/Parquet files (pip install duckdb)."
        ) from exc
    return duckdb


def _duckdb_conn() -> Any:
    pid = os.getpid()
    if getattr(_DUCKDB_LOCAL, "pid", None) == pid:
        con = getattr(_DUCKDB_LOCAL, "con", None)
        if con is not None:
            return con
    con = _duckdb().connect()
    raw_threads = os.environ.get("DUCKDB_THREADS") or os.environ.get("LSB_DJOB_NUMPROC")
    if raw_threads:
        try:
            n_threads = max(1, min(8, int(raw_threads)))
            con.execute(f"SET threads = {n_threads}")
        except ValueError:
            pass
    _DUCKDB_LOCAL.pid = pid
    _DUCKDB_LOCAL.con = con
    _DUCKDB_LOCAL.raw_flow_con = None
    _DUCKDB_LOCAL.raw_flow_key = None
    _DUCKDB_LOCAL.raw_flow_names = None
    return con


def _emr_csv(mover_dir: Path, filename: str) -> Path:
    """Locate an EMR CSV under `<mover_dir>/EMR/` or flat in `<mover_dir>/`."""
    for candidate in (mover_dir / "EMR" / filename, mover_dir / filename):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"MOVER EMR file not found: {mover_dir / 'EMR' / filename}")


def _raw_flowsheet_files(mover_dir: Path) -> list[Path]:
    """Locate raw UCI MOVER `flowsheet_part*.csv` files if present."""
    for base in (mover_dir / "Flowsheets", mover_dir):
        found = sorted(p for p in base.glob("flowsheet_part*.csv") if p.is_file())
        if found:
            return found
    return []


def _flowsheet_subset_source(mover_dir: Path, folder: str, split: str) -> tuple[Path, str] | None:
    """Resolve `<mover_dir>/Flowsheets/Subset/<folder>/<split>.parquet` (or `.csv`) if present."""
    base = mover_dir / "Flowsheets" / "Subset" / folder
    pq = base / f"{split}.parquet"
    if pq.exists():
        pq_sql = str(pq).replace("'", "''")
        return pq, f"read_parquet('{pq_sql}')"
    csv = base / f"{split}.csv"
    if csv.exists():
        csv_sql = str(csv).replace("'", "''")
        return csv, (
            f"read_csv('{csv_sql}', header=true, all_varchar=true, ignore_errors=true, strict_mode=false)"
        )
    return None


def oz_to_kg(ounces: float | None) -> float | None:
    """Convert MOVER patient weight in ounces to kilograms."""
    if ounces is None or not math.isfinite(ounces) or ounces <= 0:
        return None
    kg = float(ounces) * OZ_TO_KG
    return kg if 20.0 <= kg <= 300.0 else None


def parse_height_cm(text: str | None) -> float | None:
    """Parse MOVER height strings such as `5' 6`, `5' .5`, or `5' 10\"` into centimeters."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    m = _HEIGHT_FT_IN_RE.match(s)
    if m:
        feet = int(m.group(1))
        inch_str = m.group(2)
        inches = float(inch_str) if inch_str else 0.0
        cm = (feet * 12.0 + inches) * 2.54
        return cm if 100.0 <= cm <= 230.0 else None
    try:
        val = float(s)
    except ValueError:
        return None
    if 100.0 <= val <= 230.0:
        return val
    if 40.0 <= val <= 90.0:
        return val * 2.54
    return None


def f_to_c(temp: float | None) -> float | None:
    """Convert MOVER temperature (°F when >= 50, °C when < 50) to plausible °C."""
    if temp is None or not math.isfinite(temp):
        return None
    c = (temp - 32.0) * 5.0 / 9.0 if temp >= 50.0 else float(temp)
    return c if 30.0 <= c <= 42.0 else None


def parse_bp_pair(text: str | None) -> tuple[float, float] | None:
    """Parse `'SBP/DBP'` string into `(sbp, dbp)` in mmHg."""
    if text is None:
        return None
    m = _BP_PAIR_RE.match(str(text))
    if not m:
        return None
    sbp, dbp = float(m.group(1)), float(m.group(2))
    if not (40.0 <= sbp <= 260.0 and 20.0 <= dbp <= 160.0 and sbp >= dbp + 5.0):
        return None
    return sbp, dbp


# Flat or overdamped transducer traces (e.g., "51/51" for minutes) are not arterial pressure readings.
ARTERIAL_MIN_PULSE_PRESSURE = 12.0


def nonpulsatile_arterial_times(rows: Sequence[tuple[datetime, str, str]]) -> set[datetime]:
    """Timestamps whose arterial-line SBP/DBP pair is unparsable or has pulse pressure below the minimum."""
    out: set[datetime] = set()
    for ts, name, val in rows:
        if ("ART" in name or "A-line" in name) and "MAP" not in name:
            pair = parse_bp_pair(val)
            if pair is None or pair[0] - pair[1] < ARTERIAL_MIN_PULSE_PRESSURE:
                out.add(ts)
    return out


def classify_approach(proc_name: str | None) -> str:
    """Classify surgical procedure text into Laparoscopic/robotic, Open, or Endoscopic/other."""
    name = (proc_name or "").strip()
    if not name:
        return "Other"
    if _LAP_RE.search(name):
        if "LAPAROSCOP" not in name.upper() and _NON_ABD_ROBOT_RE.search(name):
            return "Other"
        return "Laparoscopic or robotic"
    if _NON_PNEUMO_SCOPE_RE.search(name):
        return "Endoscopic/other"
    return "Open"


def classify_medication(
    med_nm: str | None,
    dose_unit: str | None,
    mar_action: str | None,
    raw_value: float | None,
) -> tuple[str, str, float, str] | None:
    """Normalize an IV MOVER medication row into `(drug, kind, value, unit)`.

    `kind` is `'bolus'` or `'infusion'`.
    Bolus units match AnaSim's `give_drug_bolus` for replayed bolus drugs (all drugs
    outside the `mcg` and `units` sets below normalize to `mg`, including exclusion-only
    or infusion-only drugs such as dexmedetomidine, nitroglycerin, nicardipine,
    clevidipine, hydralazine, dobutamine, dopamine, and milrinone):
      - fentanyl, remifentanil, phenylephrine, norepinephrine, epinephrine: `mcg`
      - vasopressin: `units`
      - all other tracked drugs: `mg`
    Infusion rates convert `/hr` to `/min` and `mg/min` to `mcg/min` while preserving
    weight-indexed vs flat dosing (`mcg/kg/min`, `mcg/min`, or `units/min`; `"Stopped"`
    rows emit `0.0`).
    """
    if not med_nm or not mar_action:
        return None
    name = med_nm.lower()
    action = mar_action.strip()
    unit = (dose_unit or "").strip().lower()

    is_bolus = action in ("Given", "Bolus", "Bolus From Bag")
    is_inf = action in ("New Bag", "Rate Change", "Restarted", "Stopped", "Paused")
    if not (is_bolus or is_inf):
        return None

    # Exclude local-anesthetic/epinephrine mixtures and topical/irrigant/regional solutions.
    if "lidocaine-epinephrine" in name or "bupivacaine" in name or "ropivacaine" in name:
        return None

    drug: str | None = None
    for key, token in (
        ("propofol", "propofol"),
        ("remifentanil", "remifentanil"),
        ("fentanyl", "fentanyl"),
        ("hydromorphone", "hydromorphone"),
        ("morphine", "morphine"),
        ("midazolam", "midazolam"),
        ("etomidate", "etomidate"),
        ("ketamine", "ketamine"),
        ("lidocaine", "lidocaine"),
        ("rocuronium", "rocuronium"),
        ("succinylcholine", "succinylcholine"),
        ("sugammadex", "sugammadex"),
        ("neostigmine", "neostigmine"),
        ("glycopyrrolate", "glycopyrrolate"),
        ("atropine", "atropine"),
        ("phenylephrine", "phenylephrine"),
        ("ephedrine", "ephedrine"),
        ("norepinephrine", "norepinephrine"),
        ("epinephrine", "epinephrine"),
        ("vasopressin", "vasopressin"),
        ("esmolol", "esmolol"),
        ("labetalol", "labetalol"),
        ("metoprolol", "metoprolol"),
        ("propranolol", "propranolol"),
        ("diltiazem", "diltiazem"),
        ("verapamil", "verapamil"),
        ("amiodarone", "amiodarone"),
        ("adenosine", "adenosine"),
        ("enalaprilat", "enalaprilat"),
        ("nitroprusside", "nitroprusside"),
        ("dexmedetomidine", "dexmedetomidine"),
        ("nitroglycerin", "nitroglycerin"),
        ("nicardipine", "nicardipine"),
        ("clevidipine", "clevidipine"),
        ("hydralazine", "hydralazine"),
        ("milrinone", "milrinone"),
        ("dobutamine", "dobutamine"),
        ("dopamine", "dopamine"),
    ):
        if token in name:
            drug = key
            break
    if drug is None:
        return None

    if action in ("Stopped", "Paused"):
        return (drug, "infusion", 0.0, unit or "stopped")

    if raw_value is None or not math.isfinite(raw_value) or raw_value < 0:
        return None

    if is_inf or "/min" in unit or "/hr" in unit:
        if "/hr" in unit:
            if unit.startswith("mg/kg/hr"):
                return (drug, "infusion", raw_value * 1000.0 / 60.0, "mcg/kg/min")
            if unit.startswith("mcg/kg/hr"):
                return (drug, "infusion", raw_value / 60.0, "mcg/kg/min")
            if unit.startswith("mg/hr"):
                return (drug, "infusion", raw_value * 1000.0 / 60.0, "mcg/min")
            if unit.startswith("mcg/hr"):
                return (drug, "infusion", raw_value / 60.0, "mcg/min")
            if unit.startswith("unit"):
                return (drug, "infusion", raw_value / 60.0, "units/min")
        if unit in ("mcg/kg/min", "ug/kg/min"):
            return (drug, "infusion", raw_value, "mcg/kg/min")
        if unit == "mg/kg/min":
            return (drug, "infusion", raw_value * 1000.0, "mcg/kg/min")
        if unit in ("mcg/min", "ug/min"):
            return (drug, "infusion", raw_value, "mcg/min")
        if unit in ("units/min", "unit/min"):
            return (drug, "infusion", raw_value, "units/min")
        if unit == "mg/min":
            return (drug, "infusion", raw_value * 1000.0, "mcg/min")
        # Infusion rows without rate units (e.g. New Bag with NULL or mL) are skipped unless Stopped/Paused.
        return None

    # Bolus dose normalization
    if raw_value <= 0:
        return None
    mcg_drugs = {"fentanyl", "remifentanil", "phenylephrine", "norepinephrine", "epinephrine"}
    if drug == "vasopressin":
        if "unit" in unit:
            return (drug, "bolus", raw_value, "units")
        return None
    if drug in mcg_drugs:
        if unit in ("mcg", "ug"):
            return (drug, "bolus", raw_value, "mcg")
        if unit == "mg":
            return (drug, "bolus", raw_value * 1000.0, "mcg")
        return None
    # mg-based drugs
    if unit == "mg":
        return (drug, "bolus", raw_value, "mg")
    if unit in ("mcg", "ug"):
        return (drug, "bolus", raw_value / 1000.0, "mg")
    return None


def patient_from_mover(
    row: dict[str, Any],
    *,
    baseline_map: float = 90.0,
    baseline_hr: float = 70.0,
    baseline_temp: float = 37.0,
    use_preop_labs: bool = True,
) -> Patient:
    """Construct an AnaSim Patient from a screened MOVER cohort row."""
    age = float(row["age"])
    weight = float(row["weight_kg"])
    height = float(row["height_cm"])
    sex = str(row["sex"]).strip().lower()
    kwargs: dict[str, Any] = {
        "age": age,
        "weight": weight,
        "height": height,
        "sex": sex,
        "baseline_map": float(baseline_map),
        "baseline_hr": float(baseline_hr),
        "baseline_temp": float(baseline_temp),
        "type2_diabetes": bool(row.get("dm")),
    }
    if use_preop_labs:
        hb = row.get("preop_hb")
        if hb is not None and math.isfinite(float(hb)):
            hb_f = float(hb)
            if HEMOGLOBIN_RANGE_G_DL[0] <= hb_f <= HEMOGLOBIN_RANGE_G_DL[1]:
                kwargs["baseline_hb"] = hb_f
        cr = row.get("preop_cr")
        if cr is not None and math.isfinite(float(cr)) and 0.2 <= float(cr) <= 15.0:
            kwargs["creatinine_clearance_ml_min"] = cockcroft_gault_crcl(
                age, weight, height, sex, float(cr)
            )
        glu = row.get("preop_glucose")
        if glu is not None and math.isfinite(float(glu)) and 50.0 <= float(glu) <= 400.0:
            kwargs["baseline_glucose"] = float(glu)
    return Patient(**kwargs)


def _file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _cache_manifest(mover_dir: Path) -> tuple[dict[str, Any], dict[str, Path], tuple[Path, str] | None, list[Path]]:
    """Validate MOVER inputs and build a source manifest binding the Parquet cache to its inputs."""
    if not mover_dir.exists():
        raise FileNotFoundError(f"MOVER directory not found: {mover_dir}")
    emr_files = {
        "info": _emr_csv(mover_dir, "patient_information.csv"),
        "events": _emr_csv(mover_dir, "patient_procedure events.csv"),
        "history": _emr_csv(mover_dir, "patient_history.csv"),
        "labs": _emr_csv(mover_dir, "patient_labs.csv"),
        "meds": _emr_csv(mover_dir, "patient_medications.csv"),
    }
    bp_resolved = _flowsheet_subset_source(mover_dir, "BP", "intraop")
    raw_parts: list[Path] = []
    if bp_resolved is not None:
        bp_manifest: dict[str, Any] = {"kind": "subset", "file": _file_fingerprint(bp_resolved[0])}
    else:
        raw_parts = _raw_flowsheet_files(mover_dir)
        if not raw_parts:
            bp_expected = mover_dir / "Flowsheets" / "Subset" / "BP" / "intraop.parquet"
            raise FileNotFoundError(
                f"Neither {bp_expected} nor raw flowsheet_part*.csv found under {mover_dir}. "
                "Run `python -m validation.mover.prepare_flowsheets --mover-dir <path>` to build Flowsheets/Subset/."
            )
        bp_manifest = {"kind": "raw", "files": [_file_fingerprint(p) for p in raw_parts]}
    manifest = {
        "cache_version": CACHE_VERSION,
        "mover_dir": str(mover_dir.resolve()),
        "emr": {k: _file_fingerprint(v) for k, v in emr_files.items()},
        "bp_source": bp_manifest,
    }
    return manifest, emr_files, bp_resolved, raw_parts


def _ensure_raw_flowsheet_table(
    con: Any,
    mover_dir: Path,
    raw_parts: list[Path],
    extra_names: Sequence[str] | None = None,
) -> str:
    """Materialize raw flowsheet rows with surgery split classification once per DuckDB connection."""
    from validation.mover.prepare_flowsheets import (
        CATEGORIES,
        flowsheet_split_case_sql,
        patient_timings_sql,
    )

    info_path = _emr_csv(mover_dir, "patient_information.csv")
    known_names = {nm for names in CATEGORIES.values() for nm in names}
    requested = set(extra_names or ())
    needed_names = sorted(known_names | requested)
    source_key = (
        str(mover_dir.resolve()),
        tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in raw_parts),
        (str(info_path.resolve()), info_path.stat().st_size, info_path.stat().st_mtime_ns),
    )
    cached_con = getattr(_DUCKDB_LOCAL, "raw_flow_con", None)
    cached_key = getattr(_DUCKDB_LOCAL, "raw_flow_key", None)
    cached_names = getattr(_DUCKDB_LOCAL, "raw_flow_names", None)
    if (
        cached_con is con
        and cached_key == source_key
        and isinstance(cached_names, set)
        and requested.issubset(cached_names)
    ):
        return "_mover_raw_flows"

    files_sql = "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in raw_parts) + "]"
    names_sql = ",".join("'" + n.replace("'", "''") + "'" for n in needed_names)
    con.execute(f"CREATE OR REPLACE TEMP TABLE _mover_timings AS {patient_timings_sql(info_path)}")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _mover_raw_flows AS
        SELECT DISTINCT trim(f.LOG_ID) AS LOG_ID,
               trim(f.MRN) AS MRN,
               f.FLO_DISPLAY_NAME,
               f.RECORDED_TIME,
               TRY_CAST(f.RECORDED_TIME AS TIMESTAMP) AS ts,
               f.MEAS_VALUE,
               {flowsheet_split_case_sql("f.RECORDED_TIME", "t")} AS split_name
        FROM read_csv({files_sql}, header=true, all_varchar=true, ignore_errors=true, strict_mode=false, union_by_name=true) f
        LEFT JOIN _mover_timings t
          ON trim(f.LOG_ID) = t.LOG_ID AND trim(f.MRN) = t.MRN
        WHERE f.FLO_DISPLAY_NAME IN ({names_sql})
          AND f.MEAS_VALUE IS NOT NULL
          AND trim(f.MEAS_VALUE) <> ''
        """
    )
    _DUCKDB_LOCAL.raw_flow_con = con
    _DUCKDB_LOCAL.raw_flow_key = source_key
    _DUCKDB_LOCAL.raw_flow_names = set(needed_names)
    return "_mover_raw_flows"


def ensure_cache(
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    *,
    rebuild: bool = False,
) -> tuple[Path, Path]:
    """Build compact Parquet cache files (`cohort.parquet` and `meds.parquet`) when missing or stale."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = cache_dir / "cohort.parquet"
    meds_path = cache_dir / "meds.parquet"
    meta_path = cache_dir / "cache_meta.json"
    # When raw EMR CSVs are absent (e.g., offline compute nodes), reuse an existing pre-built
    # Parquet cache alongside prepared flowsheet subsets, but fail loudly if cache_meta.json
    # is missing or does not match the current CACHE_VERSION so stale caches are never used silently.
    if (
        not rebuild
        and mover_dir.exists()
        and cohort_path.exists()
        and meds_path.exists()
        and not (mover_dir / "EMR").exists()
        and not (mover_dir / "patient_information.csv").exists()
        and _flowsheet_subset_source(mover_dir, "BP", "intraop") is not None
    ):
        existing_ver = None
        if meta_path.exists():
            try:
                existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                existing_ver = existing_meta.get("cache_version") if isinstance(existing_meta, dict) else None
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                existing_ver = None
        if existing_ver != CACHE_VERSION:
            raise RuntimeError(
                f"Stale or unversioned MOVER cache at {cache_dir} (cache_version={existing_ver!r}, "
                f"expected {CACHE_VERSION}) while raw EMR CSVs are absent. Rebuild .mover_cache "
                f"locally with raw EMR present and sync cache_meta.json + parquet files before running."
            )
        return cohort_path, meds_path

    if (
        not rebuild
        and mover_dir.exists()
        and cohort_path.exists()
        and meds_path.exists()
        and not (mover_dir / "EMR").exists()
        and (mover_dir / "patient_information.csv").exists()
        and not (mover_dir / "patient_procedure events.csv").exists()
    ):
        raise FileNotFoundError(
            f"Found standalone patient_information.csv inside offline MOVER directory {mover_dir} without the "
            "remaining EMR CSVs (patient_procedure events.csv, patient_history.csv, patient_labs.csv, "
            "patient_medications.csv). Placing patient_information.csv inside an offline validation directory "
            "disables the v3 cache-only path; keep raw flowsheets and patient_information.csv in a separate "
            "extraction directory (or pass --patient-info and --output-dir to prepare_flowsheets.py)."
        )

    manifest, emr_files, bp_resolved, raw_parts = _cache_manifest(mover_dir)
    if not rebuild and cohort_path.exists() and meds_path.exists() and meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing_meta = None
        if existing_meta == manifest:
            return cohort_path, meds_path

    con = _duckdb().connect()
    info_sql = str(emr_files["info"]).replace("'", "''")
    events_sql = str(emr_files["events"]).replace("'", "''")
    history_sql = str(emr_files["history"]).replace("'", "''")
    labs_sql = str(emr_files["labs"]).replace("'", "''")
    meds_csv_sql = str(emr_files["meds"]).replace("'", "''")

    if bp_resolved is not None:
        _, bp_source_sql = bp_resolved
        bp_split_filter = ""
    else:
        from validation.mover.prepare_flowsheets import (
            flowsheet_split_case_sql,
            patient_timings_sql,
        )

        con.execute(f"CREATE TEMP TABLE _cache_timings AS {patient_timings_sql(emr_files['info'])}")
        parts_sql = "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in raw_parts) + "]"
        bp_source_sql = (
            "(SELECT trim(f.LOG_ID) AS LOG_ID, f.FLO_DISPLAY_NAME, f.MEAS_VALUE, "
            f"{flowsheet_split_case_sql('f.RECORDED_TIME', 't')} AS split_name "
            f"FROM read_csv({parts_sql}, header=true, all_varchar=true, ignore_errors=true, strict_mode=false, union_by_name=true) f "
            "LEFT JOIN _cache_timings t ON trim(f.LOG_ID) = t.LOG_ID AND trim(f.MRN) = t.MRN)"
        )
        bp_split_filter = "AND split_name = 'intraop'"

    # 1. Extract deduplicated, unique-MRN General Anesthesia adult-domain cohort with events,
    #    comorbidities, preop labs, and arterial-line presence.
    raw_rows = con.execute(
        f"""
        WITH info_dedup AS (
            SELECT *,
                   COALESCE(TRY_STRPTIME(CAST(AN_START_DATETIME AS VARCHAR), '%m/%d/%y %H:%M'),
                            TRY_CAST(AN_START_DATETIME AS TIMESTAMP)) AS t_an_start,
                   COALESCE(TRY_STRPTIME(CAST(AN_STOP_DATETIME AS VARCHAR), '%m/%d/%y %H:%M'),
                            TRY_CAST(AN_STOP_DATETIME AS TIMESTAMP)) AS t_an_stop,
                   COALESCE(TRY_STRPTIME(CAST(IN_OR_DTTM AS VARCHAR), '%m/%d/%y %H:%M'),
                            TRY_CAST(IN_OR_DTTM AS TIMESTAMP)) AS t_in_or,
                   COALESCE(TRY_STRPTIME(CAST(OUT_OR_DTTM AS VARCHAR), '%m/%d/%y %H:%M'),
                            TRY_CAST(OUT_OR_DTTM AS TIMESTAMP)) AS t_out_or,
                   ROW_NUMBER() OVER (
                       PARTITION BY LOG_ID
                       ORDER BY AN_START_DATETIME NULLS LAST,
                                IN_OR_DTTM NULLS LAST,
                                PRIMARY_PROCEDURE_NM NULLS LAST
                   ) AS log_rn
            FROM read_csv_auto('{info_sql}', ignore_errors=true)
            WHERE PRIMARY_ANES_TYPE_NM = 'General'
              AND ASA_RATING_C IN (1.0, 2.0, 3.0, 4.0)
              AND SEX IN ('Male', 'Female')
              AND HEIGHT IS NOT NULL AND WEIGHT IS NOT NULL
        ),
        ga_unique_mrn AS (
            SELECT *,
                   ROW_NUMBER() OVER (PARTITION BY MRN ORDER BY t_an_start NULLS LAST, LOG_ID) AS mrn_rn
            FROM info_dedup
            WHERE log_rn = 1 AND t_an_start IS NOT NULL AND t_an_stop IS NOT NULL
              AND t_an_stop > t_an_start
        ),
        base AS (
            SELECT LOG_ID, MRN,
                   TRY_CAST(BIRTH_DATE AS DOUBLE) AS age,
                   HEIGHT AS height_raw,
                   TRY_CAST(WEIGHT AS DOUBLE) AS weight_oz,
                   lower(SEX) AS sex,
                   CAST(ASA_RATING_C AS INT) AS asa,
                   PRIMARY_PROCEDURE_NM AS procedure_name,
                   t_an_start, t_an_stop, t_in_or, t_out_or
            FROM ga_unique_mrn
            WHERE mrn_rn = 1
              AND TRY_CAST(BIRTH_DATE AS DOUBLE) BETWEEN {AGE_RANGE_YEARS[0]} AND {AGE_RANGE_YEARS[1]}
        ),
        ev AS (
            SELECT LOG_ID,
                   MIN(CASE WHEN EVENT_DISPLAY_NAME = 'Induction' THEN ts END) AS t_induction,
                   MIN(CASE WHEN EVENT_DISPLAY_NAME = 'Intubation' THEN ts END) AS t_intubation,
                   MIN(CASE WHEN EVENT_DISPLAY_NAME = 'Anesthesia Ready' THEN ts END) AS t_ready,
                   MIN(CASE WHEN EVENT_DISPLAY_NAME = 'Emergence' THEN ts END) AS t_emergence,
                   MIN(CASE WHEN EVENT_DISPLAY_NAME = 'Extubation' THEN ts END) AS t_extubation,
                   MAX(CASE WHEN EVENT_DISPLAY_NAME IN ('CV Bypass Initiated', 'Aortic Clamp On') THEN 1 ELSE 0 END) AS has_cpb,
                   MAX(CASE WHEN EVENT_DISPLAY_NAME = 'One-Lung Ventilation' THEN 1 ELSE 0 END) AS has_olv,
                   MAX(CASE WHEN EVENT_DISPLAY_NAME LIKE 'LMA%' THEN 1 ELSE 0 END) AS has_lma
            FROM (
                SELECT LOG_ID, EVENT_DISPLAY_NAME,
                       COALESCE(TRY_STRPTIME(CAST(EVENT_TIME AS VARCHAR), '%m/%d/%y %H:%M'),
                                TRY_CAST(EVENT_TIME AS TIMESTAMP)) AS ts
                FROM read_csv_auto('{events_sql}', ignore_errors=true)
            )
            GROUP BY 1
        ),
        hist AS (
            SELECT mrn AS MRN,
                   MAX(CASE WHEN (diagnosis_code LIKE '401%' OR diagnosis_code LIKE '402%' OR lower(dx_name) LIKE '%hypertension%')
                            AND lower(dx_name) NOT LIKE '%pulmonary%' THEN 1 ELSE 0 END) AS htn,
                   MAX(CASE WHEN (diagnosis_code LIKE '250%' OR lower(dx_name) LIKE '%diabetes%')
                            AND lower(dx_name) NOT LIKE '%prediab%' AND lower(dx_name) NOT LIKE '%pre-diab%' THEN 1 ELSE 0 END) AS dm,
                   MAX(CASE WHEN diagnosis_code LIKE '491%' OR diagnosis_code LIKE '492%' OR diagnosis_code LIKE '496%'
                            OR lower(dx_name) LIKE '%copd%' OR lower(dx_name) LIKE '%chronic obstructive%' THEN 1 ELSE 0 END) AS copd,
                   MAX(CASE WHEN diagnosis_code LIKE '428%' OR lower(dx_name) LIKE '%heart failure%' THEN 1 ELSE 0 END) AS hf,
                   MAX(CASE WHEN diagnosis_code LIKE '571.2%' OR diagnosis_code LIKE '571.5%' OR lower(dx_name) LIKE '%cirrhosis%' THEN 1 ELSE 0 END) AS cirrhosis
            FROM read_csv_auto('{history_sql}', ignore_errors=true)
            GROUP BY 1
        ),
        aline AS (
            SELECT DISTINCT trim(LOG_ID) AS LOG_ID, 1 AS has_aline
            FROM {bp_source_sql}
            WHERE FLO_DISPLAY_NAME IN ('MAP-ART A-line', 'BP-ART A-line', 'Arterial Line MAP (ART)', 'Arterial Line BP (ART)')
              AND MEAS_VALUE IS NOT NULL AND trim(MEAS_VALUE) <> '' {bp_split_filter}
        ),
        prelabs AS (
            SELECT l.LOG_ID,
                   ARG_MAX(
                       CASE WHEN l."Lab Code" IN ('30350-3', '718-7') AND val BETWEEN 4 AND 22 THEN val END,
                       struct_pack(ts := ts, val := val)
                   ) AS preop_hb,
                   ARG_MAX(
                       CASE WHEN l."Lab Code" = '2160-0' AND val BETWEEN 0.2 AND 15 THEN val END,
                       struct_pack(ts := ts, val := val)
                   ) AS preop_cr,
                   ARG_MAX(
                       CASE WHEN l."Lab Code" IN ('2345-7', '2339-0') AND val BETWEEN 40 AND 600 THEN val END,
                       struct_pack(ts := ts, val := val)
                   ) AS preop_glucose
            FROM (
                SELECT LOG_ID, "Lab Code",
                       TRY_CAST("Observation Value" AS DOUBLE) AS val,
                       TRY_CAST("Collection Datetime" AS TIMESTAMP) AS ts
                FROM read_csv('{labs_sql}', header=true, all_varchar=true, ignore_errors=true, strict_mode=false)
                WHERE "Lab Code" IN ('30350-3', '718-7', '2160-0', '2345-7', '2339-0')
            ) l
            JOIN base b USING (LOG_ID)
            WHERE l.ts IS NOT NULL
              AND l.ts < b.t_an_start
              AND l.ts >= b.t_an_start - INTERVAL 30 DAY
            GROUP BY 1
        )
        SELECT b.LOG_ID, b.MRN, b.age, b.height_raw, b.weight_oz, b.sex, b.asa, b.procedure_name,
               b.t_an_start, b.t_an_stop, b.t_in_or, b.t_out_or,
               e.t_induction, e.t_intubation, e.t_ready, e.t_emergence, e.t_extubation,
               COALESCE(e.has_cpb, 0) AS has_cpb,
               COALESCE(e.has_olv, 0) AS has_olv,
               COALESCE(e.has_lma, 0) AS has_lma,
               COALESCE(h.htn, 0) AS htn,
               COALESCE(h.dm, 0) AS dm,
               COALESCE(h.copd, 0) AS copd,
               COALESCE(h.hf, 0) AS hf,
               COALESCE(h.cirrhosis, 0) AS cirrhosis,
               COALESCE(a.has_aline, 0) AS has_aline,
               pl.preop_hb, pl.preop_cr, pl.preop_glucose
        FROM base b
        LEFT JOIN ev e USING (LOG_ID)
        LEFT JOIN hist h USING (MRN)
        LEFT JOIN aline a USING (LOG_ID)
        LEFT JOIN prelabs pl USING (LOG_ID)
        """
    ).fetchall()

    # Screen strictly to AnaSim's adult patient domain in Python with exact height/weight parsing.
    screened: list[tuple[Any, ...]] = []
    for r in raw_rows:
        age = float(r[2])
        height_cm = parse_height_cm(r[3])
        weight_kg = oz_to_kg(r[4])
        if height_cm is None or weight_kg is None:
            continue
        if not demographics_in_domain(age, weight_kg, height_cm):
            continue
        bmi = weight_kg / (height_cm / 100.0) ** 2
        approach = classify_approach(r[7])
        screened.append(
            (
                r[0],
                r[1],
                age,
                round(weight_kg, 2),
                round(height_cm, 2),
                round(bmi, 2),
                r[5],
                int(r[6]),
                r[7] or "",
                approach,
                r[8],
                r[9],
                r[10],
                r[11],
                r[12],
                r[13],
                r[14],
                r[15],
                r[16],
                int(r[17]),
                int(r[18]),
                int(r[19]),
                int(r[20]),
                int(r[21]),
                int(r[22]),
                int(r[23]),
                int(r[24]),
                int(r[25]),
                r[26],
                r[27],
                r[28],
            )
        )

    con.execute(
        """
        CREATE TABLE cohort (
            log_id VARCHAR, mrn VARCHAR, age DOUBLE, weight_kg DOUBLE, height_cm DOUBLE,
            bmi DOUBLE, sex VARCHAR, asa INT, procedure_name VARCHAR, approach VARCHAR,
            t_an_start TIMESTAMP, t_an_stop TIMESTAMP, t_in_or TIMESTAMP, t_out_or TIMESTAMP,
            t_induction TIMESTAMP, t_intubation TIMESTAMP, t_ready TIMESTAMP,
            t_emergence TIMESTAMP, t_extubation TIMESTAMP,
            has_cpb INT, has_olv INT, has_lma INT,
            htn INT, dm INT, copd INT, hf INT, cirrhosis INT, has_aline INT,
            preop_hb DOUBLE, preop_cr DOUBLE, preop_glucose DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO cohort VALUES (" + ",".join(["?"] * 31) + ")",
        screened,
    )
    cohort_tmp = cache_dir / f".cohort.{os.getpid()}.tmp.parquet"
    meds_tmp = cache_dir / f".meds.{os.getpid()}.tmp.parquet"
    meta_tmp = cache_dir / f".cache_meta.{os.getpid()}.tmp.json"
    try:
        cohort_sql_path = str(cohort_tmp).replace("'", "''")
        con.execute(f"COPY cohort TO '{cohort_sql_path}' (FORMAT PARQUET, COMPRESSION ZSTD)")

        # 2. Extract and normalize IV perioperative medications within [t_an_start - 90m, t_an_stop + 15m]
        med_raw = con.execute(
            f"""
            SELECT m.LOG_ID,
                   TRY_CAST(m.MED_ACTION_TIME AS TIMESTAMP) AS ts,
                   m.MEDICATION_NM,
                   m.MAR_ACTION_NM,
                   TRY_CAST(m.ADMIN_SIG AS DOUBLE) AS val,
                   m.DOSE_UNIT_NM
            FROM read_csv('{meds_csv_sql}', header=true, all_varchar=true, ignore_errors=true, strict_mode=false) m
            JOIN cohort c ON m.LOG_ID = c.log_id
            WHERE m.MED_ROUTE_NM = 'IntraVENOUS'
              AND m.MAR_ACTION_NM IN ('Given', 'Bolus', 'Bolus From Bag', 'New Bag', 'Rate Change', 'Restarted', 'Stopped', 'Paused')
              AND TRY_CAST(m.MED_ACTION_TIME AS TIMESTAMP) BETWEEN
                  c.t_an_start - INTERVAL 90 MINUTE AND c.t_an_stop + INTERVAL 15 MINUTE
            """
        ).fetchall()

        seen: set[tuple[Any, ...]] = set()
        med_norm: list[tuple[Any, ...]] = []
        for log_id, ts, med_nm, action, val, unit in med_raw:
            if ts is None:
                continue
            parsed = classify_medication(med_nm, unit, action, val)
            if parsed is None:
                continue
            drug, kind, norm_val, norm_unit = parsed
            # Deduplicate duplicate MAR rows (e.g. identical IV SOSY + IJ SOLN entries at the same minute).
            dedup_key = (log_id, ts, drug, kind, round(norm_val, 4), norm_unit)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            med_norm.append((log_id, ts, drug, kind, float(norm_val), norm_unit, action))

        con.execute(
            """
            CREATE TABLE meds (
                log_id VARCHAR, ts TIMESTAMP, drug VARCHAR, kind VARCHAR,
                val DOUBLE, unit VARCHAR, action VARCHAR
            )
            """
        )
        con.executemany("INSERT INTO meds VALUES (?, ?, ?, ?, ?, ?, ?)", med_norm)
        meds_sql_path = str(meds_tmp).replace("'", "''")
        con.execute(
            f"COPY (SELECT * FROM meds ORDER BY log_id, ts, drug) TO '{meds_sql_path}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        meta_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        cohort_tmp.replace(cohort_path)
        meds_tmp.replace(meds_path)
        meta_tmp.replace(meta_path)
    finally:
        for tmp_file in (cohort_tmp, meds_tmp, meta_tmp):
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)
    return cohort_path, meds_path


def load_cohort(
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    where: str = "1=1",
) -> list[dict[str, Any]]:
    """Query rows from `cohort.parquet` as a list of dicts."""
    cohort_path, _ = ensure_cache(mover_dir, cache_dir)
    con = _duckdb_conn()
    cohort_sql = str(cohort_path).replace("'", "''")
    cur = con.execute(f"SELECT * FROM read_parquet('{cohort_sql}') WHERE {where} ORDER BY log_id")
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def load_meds_for_logs(
    log_ids: Sequence[str],
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, list[dict[str, Any]]]:
    """Load normalized perioperative IV medication events grouped by `log_id`."""
    if not log_ids:
        return {}
    _, meds_path = ensure_cache(mover_dir, cache_dir)
    con = _duckdb_conn()
    con.execute("CREATE OR REPLACE TEMP TABLE ids AS SELECT unnest(?::VARCHAR[]) AS log_id", [list(log_ids)])
    meds_sql = str(meds_path).replace("'", "''")
    cur = con.execute(
        f"""
        SELECT m.log_id, m.ts, m.drug, m.kind, m.val, m.unit, m.action
        FROM read_parquet('{meds_sql}') m
        SEMI JOIN ids USING (log_id)
        ORDER BY m.log_id, m.ts, m.drug
        """
    )
    grouped: dict[str, list[dict[str, Any]]] = {lid: [] for lid in log_ids}
    for log_id, ts, drug, kind, val, unit, action in cur.fetchall():
        grouped[log_id].append(
            {
                "ts": ts,
                "drug": drug,
                "kind": kind,
                "val": float(val),
                "unit": unit,
                "action": action,
            }
        )
    return grouped


def _resolve_flowsheet_query_source(
    con: Any,
    folder: str,
    mover_dir: Path,
    split: str,
    display_names: Sequence[str] | None,
    *,
    require_source: bool,
) -> tuple[str, str, Sequence[str] | None] | None:
    """Resolve either pre-split Parquet/CSV or connection-cached split raw flowsheet table."""
    from validation.mover.prepare_flowsheets import CATEGORIES, VALID_SPLITS

    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported MOVER flowsheet split {split!r}; choose from {VALID_SPLITS}")
    resolved = _flowsheet_subset_source(mover_dir, folder, split)
    if resolved is not None:
        _, source_sql = resolved
        return source_sql, "", display_names
    raw_parts = _raw_flowsheet_files(mover_dir)
    if not raw_parts:
        if require_source:
            fn = mover_dir / "Flowsheets" / "Subset" / folder / f"{split}.parquet"
            raise FileNotFoundError(
                f"MOVER flowsheet subset not found: {fn}. "
                "Generate subsets from raw MOVER `flowsheet_part*.csv` with "
                "`python -m validation.mover.prepare_flowsheets --mover-dir <path>`."
            )
        return None
    effective_names = display_names if display_names is not None else CATEGORIES.get(folder)
    table_name = _ensure_raw_flowsheet_table(con, mover_dir, raw_parts, extra_names=effective_names)
    return table_name, f"AND f.split_name = '{split}'", effective_names


def load_flowsheet_subset(
    folder: str,
    log_ids: Sequence[str],
    display_names: Sequence[str] | None = None,
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    split: str = "intraop",
) -> dict[str, list[tuple[datetime, str, str]]]:
    """Read `(ts, display_name, meas_value)` rows from pre-subsetted Parquet or raw MOVER flowsheets.

    Reads `<mover_dir>/Flowsheets/Subset/<folder>/<split>.parquet` when present; otherwise
    falls back to a connection-cached raw `flowsheet_part*.csv` table classified with the
    same surgery-window split rules.
    """
    if not log_ids:
        return {}
    con = _duckdb_conn()
    resolved = _resolve_flowsheet_query_source(
        con, folder, mover_dir, split, display_names, require_source=True,
    )
    assert resolved is not None
    source_sql, split_filter, effective_names = resolved
    con.execute("CREATE OR REPLACE TEMP TABLE ids AS SELECT unnest(?::VARCHAR[]) AS LOG_ID", [list(log_ids)])
    name_filter = ""
    if effective_names:
        quoted = ",".join("'" + n.replace("'", "''") + "'" for n in effective_names)
        name_filter = f"AND f.FLO_DISPLAY_NAME IN ({quoted})"
    rows = con.execute(
        f"""
        SELECT DISTINCT trim(f.LOG_ID) AS LOG_ID, TRY_CAST(f.RECORDED_TIME AS TIMESTAMP) AS ts,
               f.FLO_DISPLAY_NAME, f.MEAS_VALUE
        FROM {source_sql} f
        SEMI JOIN ids ON trim(f.LOG_ID) = ids.LOG_ID
        WHERE f.MEAS_VALUE IS NOT NULL AND trim(f.MEAS_VALUE) <> '' {split_filter} {name_filter}
        ORDER BY 1, ts, f.FLO_DISPLAY_NAME, f.MEAS_VALUE
        """
    ).fetchall()
    out: dict[str, list[tuple[datetime, str, str]]] = {lid: [] for lid in log_ids}
    for lid, ts, name, val in rows:
        if ts is not None and lid in out:
            out[lid].append((ts, name, val))
    return out


def find_log_ids_with_display_names(
    folder: str,
    log_ids: Sequence[str],
    display_names: Sequence[str],
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    split: str = "intraop",
) -> set[str]:
    """Return the subset of `log_ids` that have at least one non-null row for any of `display_names`."""
    if not log_ids or not display_names:
        return set()
    con = _duckdb_conn()
    resolved = _resolve_flowsheet_query_source(
        con, folder, mover_dir, split, display_names, require_source=False,
    )
    if resolved is None:
        return set()
    source_sql, split_filter, effective_names = resolved
    assert effective_names is not None
    con.execute("CREATE OR REPLACE TEMP TABLE ids AS SELECT unnest(?::VARCHAR[]) AS LOG_ID", [list(log_ids)])
    quoted = ",".join("'" + n.replace("'", "''") + "'" for n in effective_names)
    rows = con.execute(
        f"""
        SELECT DISTINCT trim(f.LOG_ID) AS LOG_ID
        FROM {source_sql} f
        SEMI JOIN ids ON trim(f.LOG_ID) = ids.LOG_ID
        WHERE f.MEAS_VALUE IS NOT NULL AND trim(f.MEAS_VALUE) <> ''
          {split_filter}
          AND f.FLO_DISPLAY_NAME IN ({quoted})
        """
    ).fetchall()
    return {str(r[0]) for r in rows}


def load_flowsheet_values_all_splits(
    folder: str,
    log_ids: Sequence[str],
    display_names: Sequence[str],
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    splits: Sequence[str] = ("preop", "intraop", "postop", "unknown"),
    an_windows: dict[str, tuple[datetime, datetime]] | None = None,
) -> dict[str, list[tuple[str, str]]]:
    """Read `(display_name, meas_value)` pairs across multiple Parquet splits for checklist-style fields.

    Useful for EPIC Anesthesia Checklist fields (e.g., `Active warming device`, `Fluid Warmer`)
    whose rows are frequently date-stamped at midnight (`00:00:00`) and therefore fall into
    `preop`, `postop`, or `unknown` splits rather than `intraop`. When `an_windows` is
    provided (`log_id -> (t_an_start, t_an_stop)`), `preop`/`unknown` rows are restricted to
    `[t_an_start - 24 h, t_an_stop + 4 h]` (retaining same-day midnight checklist rows) and
    `postop` rows to `<= t_an_stop + 4 h`, preventing cross-stay leakage from other encounters.
    """
    if not log_ids or not display_names:
        return {}
    from validation.mover.prepare_flowsheets import VALID_SPLITS

    for s in splits:
        if s not in VALID_SPLITS:
            raise ValueError(f"Unsupported MOVER flowsheet split {s!r}; choose from {VALID_SPLITS}")

    base = mover_dir / "Flowsheets" / "Subset" / folder
    quoted = ",".join("'" + n.replace("'", "''") + "'" for n in display_names)
    con = _duckdb_conn()

    if an_windows is None:
        pq_files = [base / f"{s}.parquet" for s in splits if (base / f"{s}.parquet").exists()]
        csv_files = [base / f"{s}.csv" for s in splits if (base / f"{s}.csv").exists()]
        if pq_files:
            files_sql = "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in pq_files) + "]"
            source_sql = f"read_parquet({files_sql})"
        elif csv_files:
            files_sql = "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in csv_files) + "]"
            source_sql = (
                f"read_csv({files_sql}, header=true, all_varchar=true, ignore_errors=true, "
                f"strict_mode=false, union_by_name=true)"
            )
        else:
            raw_parts = _raw_flowsheet_files(mover_dir)
            if not raw_parts:
                return {lid: [] for lid in log_ids}
            parts_sql = "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in raw_parts) + "]"
            source_sql = (
                f"read_csv({parts_sql}, header=true, all_varchar=true, ignore_errors=true, "
                f"strict_mode=false, union_by_name=true)"
            )
        con.execute("CREATE OR REPLACE TEMP TABLE ids AS SELECT unnest(?::VARCHAR[]) AS LOG_ID", [list(log_ids)])
        rows = con.execute(
            f"""
            SELECT DISTINCT trim(f.LOG_ID) AS LOG_ID, f.FLO_DISPLAY_NAME, trim(f.MEAS_VALUE) AS val
            FROM {source_sql} f
            SEMI JOIN ids ON trim(f.LOG_ID) = ids.LOG_ID
            WHERE f.MEAS_VALUE IS NOT NULL AND trim(f.MEAS_VALUE) <> ''
              AND f.FLO_DISPLAY_NAME IN ({quoted})
            ORDER BY 1, f.FLO_DISPLAY_NAME, val
            """
        ).fetchall()
    else:
        split_sources: list[tuple[str, str]] = []
        for s in splits:
            pq = base / f"{s}.parquet"
            csv_p = base / f"{s}.csv"
            if pq.exists():
                p_sql = str(pq).replace("'", "''")
                split_sources.append((s, f"read_parquet('{p_sql}')"))
            elif csv_p.exists():
                p_sql = str(csv_p).replace("'", "''")
                split_sources.append(
                    (
                        s,
                        f"read_csv('{p_sql}', header=true, all_varchar=true, ignore_errors=true, strict_mode=false)",
                    )
                )
        if split_sources:
            union_sql = " UNION ALL ".join(
                f"SELECT trim(LOG_ID) AS LOG_ID, FLO_DISPLAY_NAME, trim(MEAS_VALUE) AS val, "
                f"TRY_CAST(RECORDED_TIME AS TIMESTAMP) AS ts, '{s}' AS split_name "
                f"FROM {src} "
                f"WHERE MEAS_VALUE IS NOT NULL AND trim(MEAS_VALUE) <> '' AND FLO_DISPLAY_NAME IN ({quoted})"
                for s, src in split_sources
            )
        else:
            raw_parts = _raw_flowsheet_files(mover_dir)
            if not raw_parts:
                return {lid: [] for lid in log_ids}
            parts_sql = "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in raw_parts) + "]"
            union_sql = (
                f"SELECT trim(LOG_ID) AS LOG_ID, FLO_DISPLAY_NAME, trim(MEAS_VALUE) AS val, "
                f"TRY_CAST(RECORDED_TIME AS TIMESTAMP) AS ts, 'unknown' AS split_name "
                f"FROM read_csv({parts_sql}, header=true, all_varchar=true, ignore_errors=true, "
                f"strict_mode=false, union_by_name=true) "
                f"WHERE MEAS_VALUE IS NOT NULL AND trim(MEAS_VALUE) <> '' AND FLO_DISPLAY_NAME IN ({quoted})"
            )

        win_lids = list(log_ids)
        win_starts = [an_windows[lid][0] if lid in an_windows else None for lid in win_lids]
        win_stops = [an_windows[lid][1] if lid in an_windows else None for lid in win_lids]
        con.execute(
            "CREATE OR REPLACE TEMP TABLE win_ids AS SELECT "
            "unnest(?::VARCHAR[]) AS LOG_ID, "
            "unnest(?::TIMESTAMP[]) AS t_an_start, "
            "unnest(?::TIMESTAMP[]) AS t_an_stop",
            [win_lids, win_starts, win_stops],
        )
        rows = con.execute(
            f"""
            SELECT DISTINCT f.LOG_ID, f.FLO_DISPLAY_NAME, f.val
            FROM ({union_sql}) f
            JOIN win_ids w USING (LOG_ID)
            WHERE w.t_an_start IS NULL OR w.t_an_stop IS NULL
               OR f.split_name = 'intraop'
               OR (
                   f.split_name IN ('preop', 'unknown')
                   AND f.ts IS NOT NULL
                   AND f.ts >= w.t_an_start - INTERVAL 24 HOUR
                   AND f.ts <= w.t_an_stop + INTERVAL 4 HOUR
               )
               OR (
                   f.split_name = 'postop'
                   AND f.ts IS NOT NULL
                   AND f.ts <= w.t_an_stop + INTERVAL 4 HOUR
               )
            ORDER BY 1, f.FLO_DISPLAY_NAME, f.val
            """
        ).fetchall()

    out: dict[str, list[tuple[str, str]]] = {lid: [] for lid in log_ids}
    for lid, name, val in rows:
        if lid in out:
            out[lid].append((name, val))
    return out


VENT_DISPLAY_NAMES: tuple[str, ...] = (
    "Set PEEP",
    "SET TV",
    "Exhaled TV (ml)",
    "Set Resp Rate",
    "Expired Min Volume (MV)",
    "PIP Observed",
    "ETCO2 (mmHg)",
    "Air",
)

WARMING_DISPLAY_NAMES: tuple[str, ...] = (
    "Active warming device",
    "Fluid Warmer",
    "Warming Device",
)

TEMP_SOURCE_NAMES: tuple[str, ...] = ("Temp Source", "Temp source", "Temp src")

CORE_TEMP_SOURCES: frozenset[str] = frozenset(
    {"Esophageal", "Nasal", "Bladder", "Core", "Rectal"}
)
_CORE_TEMP_SOURCES_LOWER: frozenset[str] = frozenset(s.lower() for s in CORE_TEMP_SOURCES)
_NEGATIVE_DEVICE_VALUES: frozenset[str] = frozenset(
    {"off", "none", "no", "n/a", "na", "not used", "not applicable", "0", "false"}
)


def extract_vent_series(
    extra_rows: Sequence[tuple[datetime, str, str]],
    o2_rows: Sequence[tuple[datetime, str, str]],
    t_ref: datetime,
    *,
    t_min_s: float = -300.0,
    t_max_s: float = 900.0,
) -> dict[str, list[float]]:
    """Extract sorted 1-min recorded ventilation, capnography, and fresh gas tracks relative to `t_ref`."""
    by_t: dict[float, dict[str, list[float]]] = {}

    def _put(ts: datetime, key: str, val: float) -> None:
        t_s = sec_from(ts, t_ref)
        if not (t_min_s <= t_s <= t_max_s):
            return
        by_t.setdefault(t_s, {}).setdefault(key, []).append(val)

    for ts, name, raw in extra_rows:
        try:
            v = float(raw)
        except (ValueError, TypeError):
            continue
        if not math.isfinite(v) or v < 0.0:
            continue
        if name == "Exhaled TV (ml)" and v <= 1500.0:
            _put(ts, "exh_tv_l", v / 1000.0)
        elif name == "SET TV" and 150.0 <= v <= 1500.0:
            _put(ts, "set_tv_l", v / 1000.0)
        elif name == "Set Resp Rate" and 4.0 <= v <= 40.0:
            _put(ts, "set_rr", v)
        elif name == "Expired Min Volume (MV)" and v <= 25.0:
            _put(ts, "mv_l_min", v)
        elif name == "Set PEEP" and v <= 20.0:
            _put(ts, "peep", v)
        elif name == "PIP Observed" and v <= 60.0:
            _put(ts, "pip", v)
        elif name == "ETCO2 (mmHg)" and v <= 90.0:
            _put(ts, "etco2", v)
        elif name == "Air" and v <= 15.0:
            _put(ts, "air_fgf", v)

    for ts, name, raw in o2_rows:
        if name != "O2 Flow Rate (L/min)":
            continue
        try:
            v = float(raw)
        except (ValueError, TypeError):
            continue
        if math.isfinite(v) and 0.0 <= v <= 15.0:
            _put(ts, "o2_fgf", v)

    times = sorted(by_t)
    fields = ("exh_tv_l", "set_tv_l", "set_rr", "mv_l_min", "peep", "pip", "etco2", "o2_fgf", "air_fgf")
    out: dict[str, list[float]] = {"t_s": times}
    for fld in fields:
        out[fld] = [
            float(np.median(by_t[t][fld])) if fld in by_t[t] else float("nan")
            for t in times
        ]
    return out


def summarize_steady_vent(
    extra_rows: Sequence[tuple[datetime, str, str]],
    t_ref: datetime,
    *,
    t_min_s: float = -900.0,
    t_max_s: float = 60.0,
    default_vt_l: float,
    default_rr: float = 12.0,
    default_peep: float = 5.0,
) -> tuple[float, float, float, float | None, bool]:
    """Summarize steady intraoperative ventilation `(vt_l, rr, peep, etco2, has_recorded)` over `[t_min_s, t_max_s]`."""
    exh_tvs: list[float] = []
    set_tvs: list[float] = []
    set_rrs: list[float] = []
    mvs: list[float] = []
    peeps: list[float] = []
    etco2s: list[float] = []

    for ts, name, raw in extra_rows:
        t_s = sec_from(ts, t_ref)
        if not (t_min_s <= t_s <= t_max_s):
            continue
        try:
            v = float(raw)
        except (ValueError, TypeError):
            continue
        if not math.isfinite(v) or v < 0.0:
            continue
        if name == "Exhaled TV (ml)" and 180.0 <= v <= 1200.0:
            exh_tvs.append(v / 1000.0)
        elif name == "SET TV" and 180.0 <= v <= 1200.0:
            set_tvs.append(v / 1000.0)
        elif name == "Set Resp Rate" and 4.0 <= v <= 35.0:
            set_rrs.append(v)
        elif name == "Expired Min Volume (MV)" and 1.5 <= v <= 20.0:
            mvs.append(v)
        elif name == "Set PEEP" and 0.0 <= v <= 20.0:
            peeps.append(v)
        elif name == "ETCO2 (mmHg)" and 15.0 <= v <= 80.0:
            etco2s.append(v)

    has_rec = bool(exh_tvs or set_tvs or mvs or set_rrs or peeps)
    if exh_tvs:
        vt_l = float(np.clip(np.median(exh_tvs), 0.20, 1.0))
    elif set_tvs:
        vt_l = float(np.clip(np.median(set_tvs), 0.20, 1.0))
    else:
        vt_l = float(default_vt_l)

    if mvs and (exh_tvs or set_tvs):
        rr = float(np.clip(np.median(mvs) / vt_l, 4.0, 30.0))
    elif set_rrs:
        rr = float(np.clip(np.median(set_rrs), 4.0, 30.0))
    else:
        rr = float(default_rr)

    peep = float(np.clip(np.median(peeps), 0.0, 18.0)) if peeps else float(default_peep)
    etco2 = float(np.median(etco2s)) if etco2s else None
    return vt_l, rr, peep, etco2, has_rec


def build_induction_vent_schedule(
    vent: dict[str, list[float]] | None,
    grid: np.ndarray,
    t_intub_s: float,
    *,
    default_vt_l: float,
    default_rr: float = 12.0,
    default_peep: float = 5.0,
) -> dict[str, np.ndarray]:
    """Build per-step bag-mask, post-intubation ventilator, and FGF schedules on `grid`."""
    n = len(grid)
    bag_active = np.zeros(n, dtype=bool)
    bag_vt = np.full(n, float(np.clip(default_vt_l * 0.8, 0.20, 0.80)), dtype=float)
    bag_rr = np.full(n, 10.0, dtype=float)
    vent_vt = np.full(n, float(default_vt_l), dtype=float)
    vent_rr = np.full(n, float(default_rr), dtype=float)
    vent_peep = np.full(n, float(default_peep), dtype=float)
    fgf_o2 = np.full(n, 1.0, dtype=float)
    fgf_air = np.full(n, 1.0, dtype=float)

    if not vent or not vent.get("t_s"):
        return {
            "bag_active": bag_active,
            "bag_vt": bag_vt,
            "bag_rr": bag_rr,
            "vent_vt": vent_vt,
            "vent_rr": vent_rr,
            "vent_peep": vent_peep,
            "fgf_o2": fgf_o2,
            "fgf_air": fgf_air,
        }

    t_v = np.asarray(vent["t_s"], dtype=float)
    exh_tv = np.asarray(vent["exh_tv_l"], dtype=float)
    set_tv = np.asarray(vent["set_tv_l"], dtype=float)
    set_rr = np.asarray(vent["set_rr"], dtype=float)
    mv = np.asarray(vent["mv_l_min"], dtype=float)
    peep = np.asarray(vent["peep"], dtype=float)
    pip = np.asarray(vent["pip"], dtype=float) if "pip" in vent else np.full(len(t_v), float("nan"))
    etco2 = np.asarray(vent["etco2"], dtype=float)
    o2 = np.asarray(vent["o2_fgf"], dtype=float)
    air = np.asarray(vent["air_fgf"], dtype=float)

    # 1. Pre-intubation positive-pressure manual bag-mask ventilation in [0, t_intub_s).
    # When PIP Observed is recorded, require PIP >= 8 cmH2O (bimodal: 2-3 cmH2O = spontaneous
    # pre-oxygenation, 12-23 cmH2O = manual bag-mask ventilation) alongside measurable exhaled
    # flow. Many MOVER rooms omit PIP Observed before ETT placement; after post-induction apnea
    # (t0 >= 60 s), allow recorded exhaled flow when PIP is absent while still rejecting low finite PIP.
    pre_idx = np.flatnonzero((t_v >= 0.0) & (t_v < t_intub_s))
    for k_pos, idx in enumerate(pre_idx):
        t0 = float(t_v[idx])
        t1 = float(t_v[pre_idx[k_pos + 1]]) if k_pos + 1 < len(pre_idx) else t_intub_s
        t1 = min(t1, t0 + 90.0, t_intub_s)
        mv_i = float(mv[idx])
        tv_i = float(exh_tv[idx])
        pip_i = float(pip[idx])
        co2_i = float(etco2[idx])
        has_ppv = (pip_i >= 8.0) if math.isfinite(pip_i) else (t0 >= 60.0)
        has_flow = (math.isfinite(mv_i) and mv_i >= 0.8) or (
            math.isfinite(tv_i) and tv_i >= 0.15 and math.isfinite(co2_i) and co2_i >= 10.0
        )
        if not (has_ppv and has_flow):
            continue
        vt_use = float(np.clip(tv_i if (math.isfinite(tv_i) and tv_i >= 0.12) else default_vt_l * 0.75, 0.15, 0.90))
        rr_use = float(np.clip(mv_i / vt_use if (math.isfinite(mv_i) and mv_i >= 0.5) else 10.0, 4.0, 24.0))
        mask = (grid >= t0) & (grid < t1)
        bag_active[mask] = True
        bag_vt[mask] = vt_use
        bag_rr[mask] = rr_use

    # 2. Post-intubation mechanical ventilation and FGF from t_intub_s onward (strictly causal: no lookahead).
    post_idx = np.flatnonzero(t_v >= t_intub_s)
    if len(post_idx):
        cur_vt = float(default_vt_l)
        cur_rr = float(default_rr)
        cur_o2 = 1.0
        cur_air = 1.0

        # Seed pre-first-sample PEEP strictly causally: use last recorded pre-intubation Set PEEP
        # if available, else default_peep (independent of future samples), then apply later samples
        # at their timestamps.
        pre_peep_idx = np.flatnonzero((t_v <= t_intub_s) & np.isfinite(peep) & (peep >= 0.0) & (peep <= 18.0))
        if len(pre_peep_idx):
            cur_peep = float(peep[pre_peep_idx[-1]])
        else:
            cur_peep = float(default_peep)

        post_mask_all = grid >= t_intub_s
        vent_vt[post_mask_all] = cur_vt
        vent_rr[post_mask_all] = cur_rr
        vent_peep[post_mask_all] = cur_peep

        for k_pos, idx in enumerate(post_idx):
            t0 = float(t_v[idx])
            t1 = float(t_v[post_idx[k_pos + 1]]) if k_pos + 1 < len(post_idx) else float("inf")
            if math.isfinite(exh_tv[idx]) and 0.20 <= exh_tv[idx] <= 1.0:
                cur_vt = float(exh_tv[idx])
            elif math.isfinite(set_tv[idx]) and 0.20 <= set_tv[idx] <= 1.0:
                cur_vt = float(set_tv[idx])
            if math.isfinite(mv[idx]) and mv[idx] >= 1.5 and math.isfinite(exh_tv[idx]) and 0.20 <= exh_tv[idx] <= 1.0:
                cur_rr = float(np.clip(mv[idx] / exh_tv[idx], 4.0, 30.0))
            elif math.isfinite(set_rr[idx]) and 4.0 <= set_rr[idx] <= 30.0:
                cur_rr = float(set_rr[idx])
            if math.isfinite(peep[idx]) and 0.0 <= peep[idx] <= 18.0:
                cur_peep = float(peep[idx])

            o2_i = float(o2[idx]) if math.isfinite(o2[idx]) else float("nan")
            air_i = float(air[idx]) if math.isfinite(air[idx]) else float("nan")
            if math.isfinite(o2_i) or math.isfinite(air_i):
                o2_cand = o2_i if math.isfinite(o2_i) else cur_o2
                air_cand = air_i if math.isfinite(air_i) else cur_air
                if o2_cand + air_cand >= 0.4:
                    cur_o2 = float(np.clip(o2_cand, 0.2, 15.0))
                    cur_air = float(np.clip(air_cand, 0.0, 15.0))

            m = (grid >= t0) & (grid < t1)
            vent_vt[m] = cur_vt
            vent_rr[m] = cur_rr
            vent_peep[m] = cur_peep
            fgf_o2[m] = cur_o2
            fgf_air[m] = cur_air

    return {
        "bag_active": bag_active,
        "bag_vt": bag_vt,
        "bag_rr": bag_rr,
        "vent_vt": vent_vt,
        "vent_rr": vent_rr,
        "vent_peep": vent_peep,
        "fgf_o2": fgf_o2,
        "fgf_air": fgf_air,
    }


def infer_telemetry_intubation_s(
    vent: dict[str, list[float]] | None,
    charted_t_intub_s: float,
    *,
    t_max_s: float = 600.0,
) -> float | None:
    """First time in [max(60, charted - 60), t_max_s] when machine telemetry shows mechanical ventilation onset."""
    if not vent or not vent.get("t_s"):
        return None
    t_v = np.asarray(vent["t_s"], dtype=float)
    peep = np.asarray(vent["peep"], dtype=float)
    pip = np.asarray(vent["pip"], dtype=float) if "pip" in vent else np.full(len(t_v), float("nan"))
    exh_tv = np.asarray(vent["exh_tv_l"], dtype=float)
    set_rr = np.asarray(vent["set_rr"], dtype=float)
    t_lo = max(60.0, charted_t_intub_s - 60.0)
    in_win = (t_v >= t_lo) & (t_v <= t_max_s)
    has_ppv = np.isfinite(pip) & (pip >= 8.0)
    no_pip = ~np.isfinite(pip)
    mech_peep = (
        in_win
        & np.isfinite(peep) & (peep >= 1.0)
        & (has_ppv | (no_pip & np.isfinite(exh_tv) & (exh_tv >= 0.30)))
    )
    mech_vcv = (
        in_win
        & has_ppv
        & np.isfinite(exh_tv) & (exh_tv >= 0.30)
        & np.isfinite(set_rr) & (set_rr >= 6.0)
    )
    hits = np.flatnonzero(mech_peep | mech_vcv)
    return float(t_v[int(hits[0])]) if len(hits) else None


def classify_warming_and_temp_site(
    warm_pairs: Sequence[tuple[str, str]],
    tsrc_rows: Sequence[tuple[datetime, str, str] | tuple[str, str]],
) -> dict[str, Any]:
    """Classify documented active warming, fluid warming, warmed room, and temperature probe site."""
    has_forced_air = False
    has_fluid_warmer = False
    has_warmed_room = False
    for name, val in warm_pairs:
        v = (val or "").strip().lower()
        if not v or v in _NEGATIVE_DEVICE_VALUES:
            continue
        if name == "Fluid Warmer":
            has_fluid_warmer = True
        elif name == "Active warming device":
            if "warmed room" in v:
                has_warmed_room = True
            else:
                has_forced_air = True
        elif name == "Warming Device":
            has_forced_air = True

    srcs = sorted({(row[-1] or "").strip() for row in tsrc_rows if (row[-1] or "").strip()})
    if any(s.lower() in _CORE_TEMP_SOURCES_LOWER for s in srcs):
        site_group = "Core"
    elif srcs:
        site_group = "Peripheral"
    else:
        site_group = "Uncharted"

    return {
        "has_forced_air": has_forced_air,
        "has_fluid_warmer": has_fluid_warmer,
        "has_warmed_room": has_warmed_room,
        "has_warming_charted": bool(warm_pairs),
        "temp_site_group": site_group,
        "temp_sources": srcs,
    }


def write_results(
    stem: str,
    lines: Iterable[str],
    payload: dict[str, Any],
    *,
    output_dir: Path = RESULTS_DIR,
) -> tuple[Path, Path]:
    """Write Markdown report and JSON summary under `validation/mover/results/`."""
    return _write_results(stem, lines, payload, output_dir=output_dir)


def causal_hold(
    times: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    *,
    default: float = 0.0,
) -> np.ndarray:
    """Strictly causal zero-order hold of `values` onto `grid` (no pre-sample interpolation)."""
    if len(times) == 0:
        return np.full(len(grid), default, dtype=float)
    idx = np.searchsorted(times, grid, side="right") - 1
    clipped = np.maximum(idx, 0)
    return np.where(idx >= 0, values[clipped], default).astype(float)


def sec_from(ts: datetime, ref: datetime) -> float:
    return (ts - ref).total_seconds()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build MOVER Parquet cache for AnaSim validation.")
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    c_path, m_path = ensure_cache(args.mover_dir, args.cache, rebuild=args.rebuild)
    con = _duckdb_conn()
    c_sql = str(c_path).replace("'", "''")
    m_sql = str(m_path).replace("'", "''")
    n_c = con.execute(f"SELECT COUNT(*) FROM read_parquet('{c_sql}')").fetchone()[0]
    n_m = con.execute(f"SELECT COUNT(*) FROM read_parquet('{m_sql}')").fetchone()[0]
    print(f"Cached {n_c} screened unique-MRN GA patients -> {c_path}")
    print(f"Cached {n_m} normalized IV medication events -> {m_path}")
