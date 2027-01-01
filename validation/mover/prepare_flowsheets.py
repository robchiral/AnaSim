"""Regenerate per-category MOVER flowsheet Parquet subsets from raw UCI EPIC `flowsheet_part*.csv` files.

Raw MOVER EPIC downloads provide patient measurements across 19 large `flowsheet_part*.csv`
files alongside `EMR/patient_information.csv`. This script builds `patient_timings.csv`
(`START_TIME = min(IN_OR_DTTM, AN_START_DATETIME)`, `END_TIME = max(OUT_OR_DTTM, AN_STOP_DATETIME)`)
and splits the required measurement categories into sorted ZSTD Parquet files under
`Flowsheets/Subset/<Category>/intraop.parquet` (and optionally `preop.parquet`,
`postop.parquet`, and `unknown.parquet`) using DuckDB.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from validation.mover.mover_data import CACHE_DIR, DEFAULT_MOVER_DIR, _duckdb

# Categories used by AnaSim's MOVER validation scripts plus standard perioperative groups.
CATEGORIES: dict[str, tuple[str, ...]] = {
    "BP": (
        "BP",
        "MAP (mmHg)",
        "NIBP",
        "NIBP - MAP",
        "Arterial Line BP (ART)",
        "Arterial Line MAP (ART)",
        "BP-ART A-line",
        "MAP-ART A-line",
    ),
    "HR": ("Pulse", "Heart Rate"),
    "Gas": (
        "DES ET",
        "DES In",
        "ISO ET",
        "ISO In",
        "Nitrous Oxide",
        "SEV ET",
        "SEV In",
        "FIN20 (%)",
        "ETN2O",
    ),
    "O2": ("O2 Device", "O2 Flow Rate (L/min)", "FiO2 (%)"),
    "SpO2": ("SpO2",),
    "Temp": ("Temp",),
    "Blood": ("PRBC", "QBL"),
    "Volume": ("QBL", "Volume", "Additional Intake"),
    "Urine": ("Urine Output",),
    "Vent": ("Vent Mode",),
    "Airway": ("Airway Device",),
    "Body": ("Weight", "Height", "BMI kg/m2", "BMI (Calculated)"),
    "Rhythm": ("Cardiac Rhythm",),
    "HRSource": ("Heart Rate Source",),
    "RR": ("Resp",),
    "Extra": (
        "Set PEEP",
        "SET TV",
        "Exhaled TV (ml)",
        "Set Resp Rate",
        "Expired Min Volume (MV)",
        "PIP Observed",
        "ETCO2 (mmHg)",
        "ETCO2",
        "ETCO2RR",
        "FICO2",
        "ETO2",
        "Air",
        "Active warming device",
        "Fluid Warmer",
        "Warming Device",
        "Temp source",
        "Temp Source",
        "Temp src",
        "BIS",
        "TOF (x / 4)",
        "CI (l/min/m2)",
        "CO (l/min) - thermodilution",
        "SV (ml)",
        "SI",
        "SVR (dyne*sec)/cm5",
        "SVRI (dyne*sec)/cm5",
        "PAWP",
        "Flo trac monitor",
        "Ease of Ventilation",
        "Laryngoscopy Technique",
        "Laryngoscopy View Grade",
        "Patient Position",
        "Table Position",
        "POC Glucose (mg/dL)",
    ),
}

VALIDATION_CATEGORIES: tuple[str, ...] = ("BP", "HR", "Gas", "O2", "Temp", "Blood", "Volume", "Vent", "Extra")


def _find_patient_info(mover_dir: Path) -> Path:
    for candidate in (
        mover_dir / "EMR" / "patient_information.csv",
        mover_dir / "patient_information.csv",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find patient_information.csv under {mover_dir} or {mover_dir / 'EMR'}"
    )


def _find_raw_flowsheets(mover_dir: Path, glob_pattern: str) -> list[Path]:
    for base in (mover_dir / "Flowsheets", mover_dir):
        matches = sorted(p for p in base.glob(glob_pattern) if p.is_file())
        if matches:
            return matches
    raise FileNotFoundError(
        f"No raw flowsheet files matching {glob_pattern!r} found under {mover_dir} or {mover_dir / 'Flowsheets'}"
    )


VALID_SPLITS: tuple[str, ...] = ("intraop", "preop", "postop", "unknown")


def patient_timings_sql(patient_info_csv: Path) -> str:
    """SQL query yielding distinct `(LOG_ID, MRN, start_ts, end_ts)` surgery bounds."""
    in_sql = str(patient_info_csv).replace("'", "''")
    return f"""
        WITH parsed AS (
            SELECT trim(LOG_ID) AS LOG_ID,
                   trim(MRN) AS MRN,
                   COALESCE(TRY_STRPTIME(IN_OR_DTTM, '%m/%d/%y %H:%M'), TRY_CAST(IN_OR_DTTM AS TIMESTAMP)) AS t_in,
                   COALESCE(TRY_STRPTIME(OUT_OR_DTTM, '%m/%d/%y %H:%M'), TRY_CAST(OUT_OR_DTTM AS TIMESTAMP)) AS t_out,
                   COALESCE(TRY_STRPTIME(AN_START_DATETIME, '%m/%d/%y %H:%M'), TRY_CAST(AN_START_DATETIME AS TIMESTAMP)) AS t_as,
                   COALESCE(TRY_STRPTIME(AN_STOP_DATETIME, '%m/%d/%y %H:%M'), TRY_CAST(AN_STOP_DATETIME AS TIMESTAMP)) AS t_ae
            FROM read_csv('{in_sql}', header=true, all_varchar=true, ignore_errors=true, strict_mode=false)
        ),
        bounds AS (
            SELECT LOG_ID,
                   MRN,
                   MIN(LEAST(t_in, t_as)) AS start_ts,
                   MAX(GREATEST(t_out, t_ae)) AS end_ts
            FROM parsed
            WHERE LOG_ID IS NOT NULL AND MRN IS NOT NULL
            GROUP BY LOG_ID, MRN
        )
        SELECT LOG_ID, MRN, start_ts, end_ts
        FROM bounds
        WHERE start_ts IS NOT NULL AND end_ts IS NOT NULL
          AND end_ts > start_ts
    """


def flowsheet_split_case_sql(recorded_col: str = "f.RECORDED_TIME", timing_alias: str = "t") -> str:
    """SQL CASE expression mapping a flowsheet timestamp onto preop/intraop/postop/unknown."""
    ts_expr = f"TRY_CAST({recorded_col} AS TIMESTAMP)"
    return (
        "CASE "
        f"WHEN {timing_alias}.start_ts IS NULL OR {ts_expr} IS NULL THEN 'unknown' "
        f"WHEN {ts_expr} < {timing_alias}.start_ts THEN 'preop' "
        f"WHEN {ts_expr} > {timing_alias}.end_ts THEN 'postop' "
        "ELSE 'intraop' "
        "END"
    )


def generate_patient_timings(
    patient_info_csv: Path,
    output_csv: Path,
) -> int:
    """Build `patient_timings.csv` (`LOG_ID, MRN, START_TIME, END_TIME`) from `patient_information.csv`."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    con = _duckdb().connect()
    out_sql = str(output_csv).replace("'", "''")

    con.execute(
        f"""
        CREATE TEMP TABLE timings AS
        SELECT LOG_ID, MRN,
               strftime(start_ts, '%Y-%m-%d %H:%M:%S') AS START_TIME,
               strftime(end_ts, '%Y-%m-%d %H:%M:%S') AS END_TIME
        FROM ({patient_timings_sql(patient_info_csv)})
        """
    )
    n_rows = int(con.execute("SELECT COUNT(*) FROM timings").fetchone()[0])
    con.execute(f"COPY timings TO '{out_sql}' (HEADER, DELIMITER ',')")
    return n_rows


def extract_flowsheet_subsets(
    mover_dir: Path,
    *,
    output_base: Path | None = None,
    patient_info: Path | None = None,
    categories: Sequence[str] = VALIDATION_CATEGORIES,
    glob_pattern: str = "flowsheet_part*.csv",
    all_splits: bool = False,
    require_nonempty_intraop: bool = False,
) -> dict[str, dict[str, int]]:
    """Extract deduplicated category Parquet files into `Flowsheets/Subset/<Category>/<split>.parquet`."""
    for cat in categories:
        if cat not in CATEGORIES:
            raise ValueError(f"Unknown category {cat!r}; choose from {sorted(CATEGORIES)}")

    out_root = output_base or (mover_dir / "Flowsheets" / "Subset")
    out_root.mkdir(parents=True, exist_ok=True)
    patient_info_path = patient_info if patient_info is not None else _find_patient_info(mover_dir)
    if not patient_info_path.exists():
        raise FileNotFoundError(f"patient_information.csv not found: {patient_info_path}")
    timings_csv = out_root / "patient_timings.csv"
    generate_patient_timings(patient_info_path, timings_csv)

    raw_files = _find_raw_flowsheets(mover_dir, glob_pattern)
    con = _duckdb().connect()
    timings_sql = str(timings_csv).replace("'", "''")
    con.execute(
        f"""
        CREATE TEMP TABLE timings AS
        SELECT LOG_ID, MRN,
               TRY_CAST(START_TIME AS TIMESTAMP) AS start_ts,
               TRY_CAST(END_TIME AS TIMESTAMP) AS end_ts
        FROM read_csv('{timings_sql}', header=true, all_varchar=true)
        """
    )

    # Read raw flowsheet parts once into a filtered temp table containing only requested display names.
    needed_names = sorted({nm for cat in categories for nm in CATEGORIES[cat]})
    names_sql = ",".join("'" + n.replace("'", "''") + "'" for n in needed_names)
    files_sql = "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in raw_files) + "]"

    con.execute(
        f"""
        CREATE TEMP TABLE filtered_flows AS
        SELECT DISTINCT trim(f.LOG_ID) AS LOG_ID,
               trim(f.MRN) AS MRN,
               f.FLO_NAME,
               f.FLO_DISPLAY_NAME,
               f.RECORD_TYPE,
               f.RECORDED_TIME,
               f.MEAS_VALUE,
               f.UNITS,
               {flowsheet_split_case_sql("f.RECORDED_TIME", "t")} AS split_name
        FROM read_csv({files_sql}, header=true, all_varchar=true, ignore_errors=true, strict_mode=false, union_by_name=true) f
        LEFT JOIN timings t
          ON trim(f.LOG_ID) = t.LOG_ID AND trim(f.MRN) = t.MRN
        WHERE f.FLO_DISPLAY_NAME IN ({names_sql})
          AND f.MEAS_VALUE IS NOT NULL
          AND trim(f.MEAS_VALUE) <> ''
        """
    )

    splits = ("intraop", "preop", "postop", "unknown") if all_splits else ("intraop",)
    counts: dict[str, dict[str, int]] = {}
    for cat in categories:
        cat_dir = out_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        cat_names_sql = ",".join("'" + n.replace("'", "''") + "'" for n in CATEGORIES[cat])
        counts[cat] = {}
        for split in splits:
            out_pq = cat_dir / f"{split}.parquet"
            tmp_pq = cat_dir / f".{split}.tmp.parquet"
            tmp_sql = str(tmp_pq).replace("'", "''")
            query = (
                f"SELECT LOG_ID, MRN, FLO_NAME, FLO_DISPLAY_NAME, RECORD_TYPE, RECORDED_TIME, MEAS_VALUE, UNITS "
                f"FROM filtered_flows "
                f"WHERE FLO_DISPLAY_NAME IN ({cat_names_sql}) AND split_name = '{split}' "
                f"ORDER BY LOG_ID, FLO_DISPLAY_NAME, RECORDED_TIME"
            )
            try:
                con.execute(f"COPY ({query}) TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)")
                tmp_pq.replace(out_pq)
            finally:
                tmp_pq.unlink(missing_ok=True)
            out_sql = str(out_pq).replace("'", "''")
            n = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_sql}')").fetchone()[0])
            counts[cat][split] = n
            if require_nonempty_intraop and split == "intraop" and n == 0:
                raise RuntimeError(f"Extracted empty intraop subset for requested category {cat!r}: {out_pq}")
    return counts


def deduplicate_flowsheet_subsets(
    src_subset_dir: Path,
    output_base: Path,
    *,
    categories: Sequence[str] = VALIDATION_CATEGORIES,
    all_splits: bool = False,
) -> dict[str, dict[str, tuple[int, int]]]:
    """Deduplicate existing `<src_subset_dir>/<Category>/<split>.parquet` files into an isolated directory."""
    if src_subset_dir.resolve() == output_base.resolve():
        raise ValueError("output_base must be a distinct directory from src_subset_dir for safe isolated deduplication")
    for cat in categories:
        if cat not in CATEGORIES:
            raise ValueError(f"Unknown category {cat!r}; choose from {sorted(CATEGORIES)}")
        if not (src_subset_dir / cat / "intraop.parquet").is_file():
            raise FileNotFoundError(
                f"Requested MOVER subset category {cat!r} is missing intraop.parquet under {src_subset_dir}"
            )
    output_base.mkdir(parents=True, exist_ok=True)
    con = _duckdb().connect()
    splits = VALID_SPLITS if all_splits else ("intraop",)
    stats: dict[str, dict[str, tuple[int, int]]] = {}
    for cat in categories:
        stats[cat] = {}
        for split in splits:
            src_pq = src_subset_dir / cat / f"{split}.parquet"
            if not src_pq.exists():
                continue
            cat_dir = output_base / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            out_pq = cat_dir / f"{split}.parquet"
            tmp_pq = cat_dir / f".{split}.tmp.parquet"
            src_sql = str(src_pq).replace("'", "''")
            tmp_sql = str(tmp_pq).replace("'", "''")
            n_before = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{src_sql}')").fetchone()[0])
            query = (
                f"SELECT DISTINCT trim(LOG_ID) AS LOG_ID, trim(MRN) AS MRN, "
                f"FLO_NAME, FLO_DISPLAY_NAME, RECORD_TYPE, RECORDED_TIME, MEAS_VALUE, UNITS "
                f"FROM read_parquet('{src_sql}') "
                f"WHERE MEAS_VALUE IS NOT NULL AND trim(MEAS_VALUE) <> '' "
                f"ORDER BY LOG_ID, FLO_DISPLAY_NAME, RECORDED_TIME"
            )
            try:
                con.execute(f"COPY ({query}) TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)")
                tmp_pq.replace(out_pq)
            finally:
                tmp_pq.unlink(missing_ok=True)
            out_sql = str(out_pq).replace("'", "''")
            n_after = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_sql}')").fetchone()[0])
            if split == "intraop" and n_after == 0:
                raise RuntimeError(f"Deduplicated intraop subset for category {cat!r} is empty: {out_pq}")
            stats[cat][split] = (n_before, n_after)
    return stats


# Canonical non-empty display-name probes verified per category during subset completeness checks.
CATEGORY_PROBE_NAMES: dict[str, tuple[str, ...]] = {
    "BP": ("BP", "MAP (mmHg)", "NIBP", "NIBP - MAP", "Arterial Line BP (ART)", "Arterial Line MAP (ART)", "BP-ART A-line", "MAP-ART A-line"),
    "HR": ("Heart Rate", "Pulse"),
    "Gas": ("SEV In", "SEV ET"),
    "O2": ("O2 Flow Rate (L/min)", "FiO2 (%)"),
    "Extra": ("PIP Observed", "ETCO2 (mmHg)", "Exhaled TV (ml)", "Set PEEP"),
}


def verify_subsets_complete(
    subset_dir: Path,
    categories: Sequence[str] = ("BP", "HR", "Gas", "O2", "Extra"),
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify every requested category exists, contains non-empty clinical measurements, and matches cached has_aline."""
    con = _duckdb().connect()
    cat_counts: dict[str, dict[str, int]] = {}
    for cat in categories:
        if cat not in CATEGORIES:
            raise ValueError(f"Unknown category {cat!r}; choose from {sorted(CATEGORIES)}")
        pq = subset_dir / cat / "intraop.parquet"
        if not pq.is_file():
            raise FileNotFoundError(f"Required MOVER subset missing: {pq}")
        pq_sql = str(pq).replace("'", "''")
        n_total = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_sql}')").fetchone()[0])
        if n_total <= 0:
            raise RuntimeError(f"Required MOVER subset is empty: {pq}")
        probes = CATEGORY_PROBE_NAMES.get(cat, CATEGORIES[cat])
        quoted = ",".join("'" + n.replace("'", "''") + "'" for n in probes)
        n_probe = int(
            con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{pq_sql}') "
                f"WHERE FLO_DISPLAY_NAME IN ({quoted}) AND MEAS_VALUE IS NOT NULL AND trim(MEAS_VALUE) <> ''"
            ).fetchone()[0]
        )
        if n_probe <= 0:
            raise RuntimeError(f"Required MOVER subset {pq} has 0 rows matching expected measurements {probes}")
        cat_counts[cat] = {"total_rows": n_total, "probe_rows": n_probe}
    result: dict[str, Any] = {"categories": cat_counts}
    if cache_dir is not None and "BP" in categories:
        result["has_aline_parity"] = verify_subset_has_aline_parity(subset_dir, cache_dir)
    return result


def verify_subset_has_aline_parity(
    subset_dir: Path,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, int]:
    """Verify regenerated `BP/intraop.parquet` arterial-line membership matches cached `cohort.parquet`."""
    bp_pq = subset_dir / "BP" / "intraop.parquet"
    cohort_pq = cache_dir / "cohort.parquet"
    if not bp_pq.exists():
        raise FileNotFoundError(f"BP intraop subset not found: {bp_pq}")
    if not cohort_pq.exists():
        raise FileNotFoundError(f"Cached MOVER cohort.parquet not found: {cohort_pq}")
    con = _duckdb().connect()
    bp_sql = str(bp_pq).replace("'", "''")
    cohort_sql = str(cohort_pq).replace("'", "''")
    row = con.execute(
        f"""
        WITH art AS (
            SELECT DISTINCT trim(LOG_ID) AS log_id
            FROM read_parquet('{bp_sql}')
            WHERE FLO_DISPLAY_NAME IN (
                'Arterial Line BP (ART)', 'Arterial Line MAP (ART)',
                'BP-ART A-line', 'MAP-ART A-line'
            )
            AND MEAS_VALUE IS NOT NULL AND trim(MEAS_VALUE) <> ''
        )
        SELECT
            COUNT(*) AS n_cohort,
            SUM(CASE WHEN c.has_aline = 1 THEN 1 ELSE 0 END) AS cached_aline,
            SUM(CASE WHEN a.log_id IS NOT NULL THEN 1 ELSE 0 END) AS subset_aline,
            SUM(CASE WHEN (c.has_aline = 1) <> (a.log_id IS NOT NULL) THEN 1 ELSE 0 END) AS mismatches
        FROM read_parquet('{cohort_sql}') c
        LEFT JOIN art a ON c.log_id = a.log_id
        """
    ).fetchone()
    result = {
        "n_cohort": int(row[0]),
        "cached_aline": int(row[1]),
        "subset_aline": int(row[2]),
        "mismatches": int(row[3]),
    }
    if result["mismatches"] != 0:
        raise RuntimeError(
            f"Regenerated BP/intraop.parquet arterial-line membership disagrees with cached cohort.parquet: {result}"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate deduplicated Flowsheets/Subset category Parquet files from raw MOVER flowsheet_part*.csv files."
    )
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument(
        "--patient-info",
        type=Path,
        default=None,
        help="Explicit path to patient_information.csv (keeps offline MOVER validation directories free of EMR CSVs).",
    )
    parser.add_argument(
        "--deduplicate-subset-dir",
        type=Path,
        default=None,
        help="Instead of reading raw flowsheet_part*.csv, deduplicate existing Parquet subsets from this directory into --output-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination subset directory (defaults to <mover-dir>/Flowsheets/Subset; required with --deduplicate-subset-dir).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(VALIDATION_CATEGORIES),
        help=f"Categories to extract (default: {' '.join(VALIDATION_CATEGORIES)}; pass 'all' for all).",
    )
    parser.add_argument(
        "--glob",
        default="flowsheet_part*.csv",
        help="Filename glob for raw flowsheet parts inside Flowsheets/ or mover-dir.",
    )
    parser.add_argument(
        "--all-splits",
        action="store_true",
        help="Also write preop.parquet, postop.parquet, and unknown.parquet (default writes intraop.parquet only).",
    )
    parser.add_argument(
        "--verify-cache",
        type=Path,
        default=None,
        help="Verify all requested categories exist/non-empty and BP/intraop.parquet has_aline matches cohort.parquet.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip extraction/deduplication and only run completeness + optional --verify-cache checks on --output-dir.",
    )
    args = parser.parse_args()
    cats = list(CATEGORIES) if args.categories == ["all"] else args.categories
    out_root = args.output_dir or (args.mover_dir / "Flowsheets" / "Subset")
    if args.verify_only:
        info = verify_subsets_complete(out_root, cats, cache_dir=args.verify_cache)
        for cat, cnt in info["categories"].items():
            print(f"Verified {cat}: total={cnt['total_rows']:,}, probe={cnt['probe_rows']:,}")
        if "has_aline_parity" in info:
            parity = info["has_aline_parity"]
            print(
                f"Verified has_aline parity: n_cohort={parity['n_cohort']}, "
                f"cached_aline={parity['cached_aline']}, subset_aline={parity['subset_aline']}, "
                f"mismatches={parity['mismatches']}"
            )
        return
    if args.deduplicate_subset_dir is not None:
        if args.output_dir is None:
            raise SystemExit("--output-dir is required when using --deduplicate-subset-dir")
        stats = deduplicate_flowsheet_subsets(
            args.deduplicate_subset_dir,
            args.output_dir,
            categories=cats,
            all_splits=args.all_splits,
        )
        for cat, split_stats in stats.items():
            summary = ", ".join(f"{k}={after:,} (removed {before - after:,})" for k, (before, after) in split_stats.items())
            print(f"{cat}: {summary}")
    else:
        counts = extract_flowsheet_subsets(
            args.mover_dir,
            output_base=args.output_dir,
            patient_info=args.patient_info,
            categories=cats,
            glob_pattern=args.glob,
            all_splits=args.all_splits,
            require_nonempty_intraop=True,
        )
        for cat, split_counts in counts.items():
            summary = ", ".join(f"{k}={v}" for k, v in split_counts.items())
            print(f"{cat}: {summary}")
    if args.verify_cache is not None:
        info = verify_subsets_complete(out_root, cats, cache_dir=args.verify_cache)
        parity = info.get("has_aline_parity")
        if parity is not None:
            print(
                f"Verified {len(cats)} subsets and has_aline parity against {args.verify_cache / 'cohort.parquet'}: "
                f"n_cohort={parity['n_cohort']}, cached_aline={parity['cached_aline']}, "
                f"subset_aline={parity['subset_aline']}, mismatches={parity['mismatches']}"
            )


if __name__ == "__main__":
    main()
