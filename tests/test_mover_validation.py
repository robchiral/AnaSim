"""Unit tests for MOVER validation helpers, caches, vasopressors, mechanics/NMB, labs, temperature, and ablations."""

from __future__ import annotations

import json
import math
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.physiology.hemo_drugs import compute_anesthetic_factors
from validation.mover import (
    mover_data,
    mover_mechanics_nmb,
    mover_pulse_pressure_labs,
    mover_temperature,
    mover_vasopressors,
    prepare_flowsheets,
)
from validation.mover.mover_data import (
    CACHE_VERSION,
    build_induction_vent_schedule,
    causal_hold,
    classify_approach,
    classify_medication,
    classify_warming_and_temp_site,
    ensure_cache,
    extract_vent_series,
    f_to_c,
    infer_telemetry_intubation_s,
    load_flowsheet_values_all_splits,
    oz_to_kg,
    parse_bp_pair,
    parse_height_cm,
    patient_from_mover,
)
from validation.mover.mover_data import (
    demographics_in_domain as mover_demographics_in_domain,
)
from validation.mover.mover_induction import (
    _extract_bp_series,
    _extract_et_sevo_series,
    _extract_gas_series,
    _extract_hr_series,
    apply_induction_vent_step,
    inspired_sevo_grid,
)
from validation.mover.mover_sevo_uptake import _simulate_sevo_case

# Shared mock builders ---------------------------------------------------------


def _make_mover_vaso_case(t0: datetime, **overrides: Any) -> dict[str, Any]:
    """Return a minimal adult MOVER cohort row centered around vasoactive event timestamp `t0`."""
    row: dict[str, Any] = {
        "log_id": "L1",
        "age": 56.0,
        "weight_kg": 76.0,
        "height_cm": 172.0,
        "sex": "male",
        "dm": 0,
        "has_aline": 1,
        "t_induction": t0 - timedelta(minutes=30),
        "t_emergence": t0 + timedelta(minutes=30),
        "t_extubation": t0 + timedelta(minutes=35),
        "t_an_stop": t0 + timedelta(minutes=40),
    }
    row.update(overrides)
    return row


def _empty_vaso_arms() -> dict[str, list[dict[str, Any]]]:
    """Return empty candidate buckets for all 7 MOVER vasopressor/reversal arms."""
    return {
        k: []
        for k in (
            "phenylephrine",
            "ephedrine",
            "norepi_inf",
            "esmolol",
            "labetalol",
            "neo_glyco",
            "glyco_alone",
        )
    }


# MOVER parsers, classification, and patient construction ----------------------


def test_mover_unit_and_bp_parsers() -> None:
    assert oz_to_kg(2564.39) == pytest.approx(72.70, abs=0.05)
    assert oz_to_kg(-10.0) is None
    assert oz_to_kg(None) is None

    assert parse_height_cm("5' 6") == pytest.approx(167.64, abs=0.05)
    assert parse_height_cm('5\' 10"') == pytest.approx(177.80, abs=0.05)
    assert parse_height_cm("5' .5") == pytest.approx(153.67, abs=0.05)
    assert parse_height_cm("6' .05") == pytest.approx(183.01, abs=0.05)
    assert parse_height_cm("170") == pytest.approx(170.0, abs=0.01)
    assert parse_height_cm("") is None

    assert f_to_c(98.6) == pytest.approx(37.0, abs=0.01)
    assert f_to_c(97.0) == pytest.approx(36.11, abs=0.02)
    assert f_to_c(36.5) == pytest.approx(36.5, abs=0.01)
    assert f_to_c(705.2) is None

    assert parse_bp_pair("112/64") == (112.0, 64.0)
    assert parse_bp_pair("60/62") is None
    assert parse_bp_pair("invalid") is None


def test_mover_medication_and_approach_classification() -> None:
    """Medication normalization, non-abdominal robotic exclusions, and warming/site flags parse cleanly."""
    assert classify_medication("PROPOFOL 200 MG/20ML IV EMUL", "mg", "Given", 150.0) == (
        "propofol",
        "bolus",
        150.0,
        "mg",
    )
    assert classify_medication("PROPOFOL 1000 MG/100 ML INFUSION (UCI)", "mcg/kg/min", "Rate Change", 100.0) == (
        "propofol",
        "infusion",
        100.0,
        "mcg/kg/min",
    )
    assert classify_medication("REMIFENTANIL INFUSION IN 100ML (ANESTHESIA) (UCI)", "mcg/kg/min", "Stopped", 0.0) == (
        "remifentanil",
        "infusion",
        0.0,
        "mcg/kg/min",
    )
    assert classify_medication("EPINEPHRINE PF 1 MG/10ML IJ SOSY", "mg", "Given", 0.01) == (
        "epinephrine",
        "bolus",
        10.0,
        "mcg",
    )
    assert classify_medication("PHENYLEPHRINE DILUTION 100 MCG/ML IJ SOLN", "mcg", "Given", 100.0) == (
        "phenylephrine",
        "bolus",
        100.0,
        "mcg",
    )
    assert classify_medication("NEOSTIGMINE METHYLSULFATE 5 MG/5ML IV SOSY", "mg", "Given", 3.5) == (
        "neostigmine",
        "bolus",
        3.5,
        "mg",
    )
    assert classify_medication("GLYCOPYRROLATE 1 MG/5ML IV SOSY", "mg", "Given", 0.7) == (
        "glycopyrrolate",
        "bolus",
        0.7,
        "mg",
    )
    # Local anesthetic + epinephrine infiltration mixtures and canceled entries are excluded.
    assert classify_medication("LIDOCAINE-EPINEPHRINE 1 %-1:100000 IJ SOLN", "mL", "Given", 10.0) is None
    assert classify_medication("PROPOFOL 200 MG/20ML IV EMUL", "mg", "Canceled Entry", 150.0) is None

    # Unit-conversion, Paused, and Bolus edge cases.
    assert classify_medication("REMIFENTANIL IV", "mg/kg/min", "Rate Change", 0.0001) == (
        "remifentanil",
        "infusion",
        pytest.approx(0.1),
        "mcg/kg/min",
    )
    assert classify_medication("PROPOFOL IV", "mcg/kg/min", "Paused", 100.0) == (
        "propofol",
        "infusion",
        0.0,
        "mcg/kg/min",
    )
    assert classify_medication("METOPROLOL IV", "mg", "Bolus", 5.0) == ("metoprolol", "bolus", 5.0, "mg")

    # Abdominal robotic/laparoscopic procedures stay laparoscopic; non-abdominal robotics are excluded.
    assert classify_approach("NEPHRECTOMY, PARTIAL, ROBOT-ASSISTED, LAPAROSCOPIC") == "Laparoscopic or robotic"
    assert classify_approach("GASTRECTOMY, SLEEVE, LAPAROSCOPIC") == "Laparoscopic or robotic"
    assert classify_approach("ROBOTIC PROSTATECTOMY") == "Laparoscopic or robotic"
    assert classify_approach("ROBOTIC ASSISTED KNEE ARTHROPLASTY MAKO") == "Other"
    assert classify_approach("ROBOTIC THORACIC LOBECTOMY") == "Other"
    assert classify_approach("ROBOTIC STEREOTACTIC CRANIAL BIOPSY") == "Other"
    assert classify_approach("EGD (ESOPHAGOGASTRODUODENOSCOPY)") == "Endoscopic/other"
    assert classify_approach("ORIF, FRACTURE, RADIUS") == "Open"

    assert classify_warming_and_temp_site([], [])["has_warming_charted"] is False
    assert classify_warming_and_temp_site([("Active warming device", "None")], [])["has_warming_charted"] is True


def test_mover_patient_construction_and_domain() -> None:
    assert mover_demographics_in_domain(54.0, 75.0, 170.0)
    assert not mover_demographics_in_domain(15.0, 75.0, 170.0)
    assert not mover_demographics_in_domain(54.0, 220.0, 170.0)

    p = patient_from_mover(
        {
            "age": 62.0,
            "weight_kg": 92.0,
            "height_cm": 175.0,
            "sex": "male",
            "dm": 1,
            "preop_hb": 12.8,
            "preop_cr": 1.1,
            "preop_glucose": 165.0,
        },
        baseline_map=96.0,
        baseline_hr=74.0,
    )
    assert p.age == 62.0
    assert p.weight == 92.0
    assert p.type2_diabetes is True
    assert p.baseline_hb == pytest.approx(12.8)
    assert p.baseline_glucose == pytest.approx(165.0)
    assert p.creatinine_clearance_ml_min is not None and 60.0 < p.creatinine_clearance_ml_min < 100.0


# MOVER induction, sevoflurane uptake, and cache/dedup guards ------------------


def test_mover_sevo_timing_sensitivity_preserves_gaps_and_sample_times() -> None:
    times = np.array([60.0, 120.0, 240.0, 300.0])
    values = np.array([0.0, 4.0, 3.0, 1.0])
    grid = np.arange(0.0, 361.0, 30.0)
    held = inspired_sevo_grid(times, values, grid, interpolate=False)
    np.testing.assert_array_equal(held, causal_hold(times, values, grid))
    linear = inspired_sevo_grid(times, values, grid, interpolate=True)
    np.testing.assert_array_equal(linear, [0, 0, 0, 2, 4, 4, 4, 4, 3, 2, 1, 1, 1])
    single = inspired_sevo_grid(times[1:2], values[1:2], grid, interpolate=True)
    np.testing.assert_array_equal(single, (grid >= 120) * 4)


@pytest.mark.invariant
def test_mover_causal_sevo_hold_and_vent_schedule() -> None:
    # Causal SEV In hold stays 0 before the first sample and steps without pre-sample ramping.
    grid = np.arange(0.0, 301.0, 1.0)
    held_sevo = causal_hold(np.array([120.0, 180.0]), np.array([2.0, 4.0]), grid, default=0.0)
    assert held_sevo[60] == 0.0
    assert held_sevo[119] == 0.0
    assert held_sevo[120] == pytest.approx(2.0)
    assert held_sevo[179] == pytest.approx(2.0)
    assert held_sevo[180] == pytest.approx(4.0)

    # Post-intubation schedule must be strictly causal: future Set PEEP must not alter earlier PEEP.
    vent_no_peep = {
        "t_s": [180.0, 240.0, 300.0],
        "exh_tv_l": [float("nan"), float("nan"), 0.52],
        "set_tv_l": [float("nan"), float("nan"), 0.50],
        "set_rr": [float("nan"), float("nan"), 12.0],
        "mv_l_min": [float("nan"), float("nan"), 6.2],
        "peep": [float("nan"), float("nan"), float("nan")],
        "pip": [3.0, 4.0, 18.0],
        "etco2": [float("nan"), float("nan"), 36.0],
        "o2_fgf": [6.0, 6.0, 1.0],
        "air_fgf": [0.0, 0.0, 1.0],
    }
    vent_future_peep = {**vent_no_peep, "peep": [float("nan"), float("nan"), 0.0]}
    sched_no = build_induction_vent_schedule(vent_no_peep, grid, t_intub_s=180.0, default_vt_l=0.45)
    sched_fut = build_induction_vent_schedule(vent_future_peep, grid, t_intub_s=180.0, default_vt_l=0.45)
    assert sched_no["vent_peep"][210] == pytest.approx(5.0)
    assert sched_fut["vent_peep"][210] == pytest.approx(sched_no["vent_peep"][210])
    assert sched_fut["vent_vt"][210] == pytest.approx(0.45)
    assert sched_fut["vent_peep"][300] == pytest.approx(0.0)
    assert sched_fut["vent_vt"][300] == pytest.approx(0.52)
    assert infer_telemetry_intubation_s(vent_future_peep, charted_t_intub_s=180.0) == pytest.approx(300.0)

    # Idle pre-intubation Set PEEP=5 with low PIP=3 must not trigger mechanical ventilation onset.
    vent_idle_peep = {**vent_no_peep, "peep": [5.0, 5.0, 5.0]}
    assert infer_telemetry_intubation_s(vent_idle_peep, charted_t_intub_s=180.0) == pytest.approx(300.0)

    # Pre-intubation bagging with missing PIP Observed is inferred after induction apnea (t >= 60 s),
    # whereas early spontaneous breaths (t < 60 s) and low finite PIP (< 8 cmH2O) are not treated as bagging.
    vent_missing_pip = {
        "t_s": [0.0, 60.0, 120.0, 180.0],
        "exh_tv_l": [0.48, 0.45, 0.46, 0.50],
        "set_tv_l": [float("nan"), float("nan"), float("nan"), 0.50],
        "set_rr": [float("nan"), float("nan"), float("nan"), 12.0],
        "mv_l_min": [5.8, 4.5, 5.0, 6.0],
        "peep": [float("nan"), float("nan"), float("nan"), 5.0],
        "pip": [float("nan"), float("nan"), 3.0, 17.0],
        "etco2": [36.0, 34.0, 35.0, 36.0],
        "o2_fgf": [6.0, 6.0, 6.0, 1.0],
        "air_fgf": [0.0, 0.0, 0.0, 1.0],
    }
    sched_pip = build_induction_vent_schedule(vent_missing_pip, grid, t_intub_s=180.0, default_vt_l=0.45)
    assert not sched_pip["bag_active"][30]
    assert sched_pip["bag_active"][90]
    assert not sched_pip["bag_active"][150]


def test_mover_bag_mask_pause_opens_apl_valve(engine_factory: Any) -> None:
    """Manual bag-mask ventilation uses a two-hand mask seal and opens the APL valve when pausing."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    eng.set_airway_mode("Mask")
    eng.set_fgf(6.0, 0.0)
    sched = {
        "bag_active": np.array([True, False]),
        "bag_vt": np.array([0.45, 0.45]),
        "bag_rr": np.array([12.0, 12.0]),
        "vent_vt": np.array([0.45, 0.45]),
        "vent_rr": np.array([12.0, 12.0]),
        "vent_peep": np.array([5.0, 5.0]),
        "fgf_o2": np.array([1.0, 1.0]),
        "fgf_air": np.array([1.0, 1.0]),
    }
    state: dict[str, Any] = {"intubated": False, "bag_key": (False, 0.0, 0.0), "vent_key": None, "fgf_key": None}
    apply_induction_vent_step(eng, sched, 0, 60.0, 180.0, state)
    assert eng.bag_mask_active and eng.airway_crisis.two_hand_mask and eng.apl_cmh2o == pytest.approx(20.0)
    apply_induction_vent_step(eng, sched, 1, 120.0, 180.0, state)
    assert not eng.bag_mask_active
    assert not eng.airway_crisis.two_hand_mask
    assert eng.apl_cmh2o == pytest.approx(0.0)


def test_mover_sevo_uptake_integrates_pre_onset_ramp() -> None:
    """Replaying a 1-min MOVER sevoflurane case integrates the adjacent pre-t_on ramp and rejects mid-anesthetic starts."""
    t_s = np.arange(0.0, 2401.0, 60.0)
    fi_pct = np.where(t_s == 0.0, 0.0, 2.0)
    et_pct = np.where(t_s == 0.0, 0.0, np.where(t_s == 60.0, 0.8, 1.6))
    payload = {
        "row": {
            "log_id": "synthetic_ramp",
            "age": 45.0,
            "weight_kg": 75.0,
            "height_cm": 175.0,
            "sex": "male",
            "bmi": 24.5,
        },
        "t_s": t_s.tolist(),
        "fi_pct": fi_pct.tolist(),
        "et_pct": et_pct.tolist(),
        "vent": None,
    }
    res_with_prev = _simulate_sevo_case(payload)
    # Mid-anesthetic start (first sample already Fi=2.0%, Et=0.8% without zero baseline) is rejected.
    res_mid_anesthetic = _simulate_sevo_case(
        {**payload, "t_s": t_s[1:].tolist(), "fi_pct": fi_pct[1:].tolist(), "et_pct": et_pct[1:].tolist()}
    )
    assert res_with_prev is not None and res_mid_anesthetic is None
    # With EtSevo < 0.2% at t_on=60 s (no prior sample to ramp from), both score identical timestamps
    # and the truncated replay sits lower during uptake because it misses the 0->60 s inspired ramp.
    et_low_start = np.where(t_s == 60.0, 0.15, et_pct)
    res_prev_low = _simulate_sevo_case({**payload, "et_pct": et_low_start.tolist()})
    res_no_ramp = _simulate_sevo_case(
        {**payload, "t_s": t_s[1:].tolist(), "fi_pct": fi_pct[1:].tolist(), "et_pct": et_low_start[1:].tolist()}
    )
    assert res_prev_low is not None and res_no_ramp is not None
    assert res_prev_low["uptake_bias"] > res_no_ramp["uptake_bias"] + 0.03


def test_mover_ensure_cache_rejects_stale_version_without_emr(tmp_path: Path) -> None:
    """When raw EMR CSVs are absent (prebuilt-cache mode), ensure_cache must fail loudly on stale cache_version."""
    mover_dir = tmp_path / "MOVER"
    bp_dir = mover_dir / "Flowsheets" / "Subset" / "BP"
    bp_dir.mkdir(parents=True)
    (bp_dir / "intraop.parquet").write_bytes(b"stub")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "cohort.parquet").write_bytes(b"stub")
    (cache_dir / "meds.parquet").write_bytes(b"stub")

    # Missing cache_meta.json -> RuntimeError
    with pytest.raises(RuntimeError, match="Stale or unversioned MOVER cache"):
        ensure_cache(mover_dir, cache_dir)

    # Outdated cache_version -> RuntimeError
    (cache_dir / "cache_meta.json").write_text(json.dumps({"cache_version": CACHE_VERSION - 1}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Stale or unversioned MOVER cache"):
        ensure_cache(mover_dir, cache_dir)

    # Matching cache_version -> reuses cache cleanly
    (cache_dir / "cache_meta.json").write_text(json.dumps({"cache_version": CACHE_VERSION}), encoding="utf-8")
    c_path, m_path = ensure_cache(mover_dir, cache_dir)
    assert c_path == cache_dir / "cohort.parquet"
    assert m_path == cache_dir / "meds.parquet"


@pytest.mark.invariant
def test_mover_cache_source_binding_and_raw_split_parity(tmp_path: Path) -> None:
    """MOVER cache validates source inputs, and raw flowsheet reads match prepared surgery-window splits."""
    pytest.importorskip("duckdb")

    def _write_mover_dir(root: Path, *, preop_aline_only: bool, weight_oz: str = "2469.18") -> None:
        emr = root / "EMR"
        flows = root / "Flowsheets"
        emr.mkdir(parents=True, exist_ok=True)
        flows.mkdir(parents=True, exist_ok=True)
        (emr / "patient_information.csv").write_text(
            "LOG_ID,MRN,BIRTH_DATE,HEIGHT,WEIGHT,SEX,ASA_RATING_C,PRIMARY_ANES_TYPE_NM,"
            "PRIMARY_PROCEDURE_NM,AN_START_DATETIME,AN_STOP_DATETIME,IN_OR_DTTM,OUT_OR_DTTM\n"
            f"L1,M1,50,5' 8\",{weight_oz},Male,2.0,General,HERNIA REPAIR,"
            "2021-01-01 08:00:00,2021-01-01 10:00:00,2021-01-01 08:00:00,2021-01-01 10:00:00\n",
            encoding="utf-8",
        )
        (emr / "patient_procedure events.csv").write_text(
            "LOG_ID,EVENT_DISPLAY_NAME,EVENT_TIME\n"
            "L1,Induction,2021-01-01 08:05:00\n",
            encoding="utf-8",
        )
        (emr / "patient_history.csv").write_text("mrn,diagnosis_code,dx_name\n", encoding="utf-8")
        (emr / "patient_labs.csv").write_text(
            'LOG_ID,"Lab Code","Observation Value","Collection Datetime"\n', encoding="utf-8",
        )
        (emr / "patient_medications.csv").write_text(
            "LOG_ID,MED_ACTION_TIME,MEDICATION_NM,MAR_ACTION_NM,ADMIN_SIG,DOSE_UNIT_NM,MED_ROUTE_NM\n"
            "L1,2021-01-01 08:30:00,PHENYLEPHRINE,Given,100,mcg,IntraVENOUS\n",
            encoding="utf-8",
        )
        flow_lines = [
            "LOG_ID,MRN,FLO_NAME,FLO_DISPLAY_NAME,RECORD_TYPE,RECORDED_TIME,MEAS_VALUE,UNITS",
            "L1,M1,BP,MAP-ART A-line,POST,2021-01-01 07:30:00,82,mmHg",
        ]
        if not preop_aline_only:
            flow_lines.append("L1,M1,BP,MAP-ART A-line,POST,2021-01-01 08:30:00,76,mmHg")
        (flows / "flowsheet_part1.csv").write_text("\n".join(flow_lines) + "\n", encoding="utf-8")

    mover_raw = tmp_path / "mover_raw"
    cache_dir = tmp_path / "cache"
    _write_mover_dir(mover_raw, preop_aline_only=True)

    # Preoperative arterial reading alone must not count as intraoperative on either raw or prepared paths.
    assert mover_data.find_log_ids_with_display_names(
        "BP", ["L1"], ["MAP-ART A-line"], mover_dir=mover_raw, split="intraop",
    ) == set()
    assert mover_data.find_log_ids_with_display_names(
        "BP", ["L1"], ["MAP-ART A-line"], mover_dir=mover_raw, split="preop",
    ) == {"L1"}
    assert mover_data.load_flowsheet_subset(
        "BP", ["L1"], ["MAP-ART A-line"], mover_dir=mover_raw, split="intraop",
    ) == {"L1": []}
    cohort = mover_data.load_cohort(mover_raw, cache_dir)
    assert len(cohort) == 1 and cohort[0]["has_aline"] == 0

    # Prepared Parquet subsets match raw CSV split semantics.
    prepare_flowsheets.extract_flowsheet_subsets(mover_raw, categories=("BP",), all_splits=True)
    assert mover_data.find_log_ids_with_display_names(
        "BP", ["L1"], ["MAP-ART A-line"], mover_dir=mover_raw, split="intraop",
    ) == set()
    assert mover_data.find_log_ids_with_display_names(
        "BP", ["L1"], ["MAP-ART A-line"], mover_dir=mover_raw, split="preop",
    ) == {"L1"}

    # Cache must reject a nonexistent source path even when cache files exist.
    with pytest.raises(FileNotFoundError):
        mover_data.ensure_cache(tmp_path / "does_not_exist", cache_dir)

    # Updating source data triggers cache rebuild of both cohort and meds.
    mover_v2 = tmp_path / "mover_v2"
    _write_mover_dir(mover_v2, preop_aline_only=False, weight_oz="2821.92")
    cohort_v2 = mover_data.load_cohort(mover_v2, cache_dir)
    assert cohort_v2[0]["has_aline"] == 1
    assert cohort_v2[0]["weight_kg"] > cohort[0]["weight_kg"] + 5.0

    # Subset-only layout (no raw EMR CSVs, pre-built cohort/meds Parquet + BP/intraop.parquet) reuses cache cleanly.
    mover_subset_only = tmp_path / "mover_subset_only"
    (mover_subset_only / "Flowsheets" / "Subset" / "BP").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        mover_raw / "Flowsheets" / "Subset" / "BP" / "intraop.parquet",
        mover_subset_only / "Flowsheets" / "Subset" / "BP" / "intraop.parquet",
    )
    cohort_subset = mover_data.load_cohort(mover_subset_only, cache_dir)
    assert len(cohort_subset) == 1 and cohort_subset[0]["weight_kg"] == pytest.approx(cohort_v2[0]["weight_kg"])


@pytest.mark.invariant
def test_mover_flowsheet_deduplication_and_offline_guard(tmp_path: Path) -> None:
    """load_flowsheet_subset deduplicates rows, prepare_flowsheets supports --patient-info + deduplication,
    and offline MOVER directories reject stray patient_information.csv with an actionable error."""
    duckdb = pytest.importorskip("duckdb")

    src_sub = tmp_path / "src_subset"
    (src_sub / "BP").mkdir(parents=True)
    con = duckdb.connect()
    pq_src = src_sub / "BP" / "intraop.parquet"
    con.execute(
        f"""
        COPY (
            SELECT 'L1' AS LOG_ID, 'M1' AS MRN, 'Vital Signs' AS FLO_NAME,
                   'MAP-ART A-line' AS FLO_DISPLAY_NAME, 'INTRA-OP' AS RECORD_TYPE,
                   '2021-01-01 08:30:00' AS RECORDED_TIME, '76' AS MEAS_VALUE, 'mmHg' AS UNITS
            UNION ALL
            SELECT 'L1', 'M1', 'Vital Signs', 'MAP-ART A-line', 'INTRA-OP', '2021-01-01 08:30:00', '76', 'mmHg'
            UNION ALL
            SELECT 'L1', 'M1', 'Vital Signs', 'MAP-ART A-line', 'INTRA-OP', '2021-01-01 08:30:00', '76', 'mmHg'
        ) TO '{pq_src}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    val_dir = tmp_path / "offline_mover"
    out_sub = val_dir / "Flowsheets" / "Subset"
    stats = prepare_flowsheets.deduplicate_flowsheet_subsets(src_sub, out_sub, categories=("BP",))
    assert stats["BP"]["intraop"] == (3, 1)

    raw_mover = tmp_path / "raw_dup_mover"
    (raw_mover / "Flowsheets" / "Subset" / "BP").mkdir(parents=True)
    (raw_mover / "Flowsheets" / "Subset" / "BP" / "intraop.parquet").write_bytes(pq_src.read_bytes())
    loaded = mover_data.load_flowsheet_subset("BP", ["L1"], ["MAP-ART A-line"], mover_dir=raw_mover)
    assert len(loaded["L1"]) == 1

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    con.execute(f"COPY (SELECT 'L1' AS log_id, 1 AS has_aline) TO '{cache_dir / 'cohort.parquet'}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT 'L1' AS log_id) TO '{cache_dir / 'meds.parquet'}' (FORMAT PARQUET)")
    (cache_dir / "cache_meta.json").write_text(json.dumps({"cache_version": CACHE_VERSION}), encoding="utf-8")

    parity = prepare_flowsheets.verify_subset_has_aline_parity(out_sub, cache_dir)
    assert parity == {"n_cohort": 1, "cached_aline": 1, "subset_aline": 1, "mismatches": 0}
    assert ensure_cache(val_dir, cache_dir) == (cache_dir / "cohort.parquet", cache_dir / "meds.parquet")

    (val_dir / "patient_information.csv").write_text("LOG_ID,MRN\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=r"standalone patient_information\.csv"):
        ensure_cache(val_dir, cache_dir)

    with pytest.raises(FileNotFoundError, match="Gas"):
        prepare_flowsheets.deduplicate_flowsheet_subsets(src_sub, tmp_path / "out_missing", categories=("BP", "Gas"))
    with pytest.raises(FileNotFoundError, match="Gas"):
        prepare_flowsheets.verify_subsets_complete(out_sub, categories=("BP", "Gas"), cache_dir=cache_dir)
    ok_info = prepare_flowsheets.verify_subsets_complete(out_sub, categories=("BP",), cache_dir=cache_dir)
    assert ok_info["categories"]["BP"]["probe_rows"] == 1
    assert ok_info["has_aline_parity"]["mismatches"] == 0


@pytest.mark.invariant
def test_mover_flowsheet_conflict_resolution_order_invariant() -> None:
    """Conflicting same-timestamp gas, BP, HR, and ventilation rows resolve deterministically via median."""
    t0 = datetime(2021, 1, 1, 8, 0, 0)
    t1 = t0 + timedelta(seconds=60)
    t2 = t0 + timedelta(seconds=120)

    gas_rows = [
        (t1, "SEV In", "0.0"),
        (t1, "SEV In", "2.4"),
        (t2, "SEV In", "2.0"),
        (t1, "SEV ET", "0.0"),
        (t1, "SEV ET", "1.0"),
        (t2, "SEV ET", "1.6"),
    ]
    t_f, fi_f, o_f, n_f = _extract_gas_series(gas_rows, t0)
    t_r, fi_r, o_r, n_r = _extract_gas_series(list(reversed(gas_rows)), t0)
    np.testing.assert_array_equal(t_f, t_r)
    np.testing.assert_array_equal(fi_f, fi_r)
    assert fi_f[0] == pytest.approx(1.2)
    assert (o_f, n_f) == (o_r, n_r)

    et_tf, et_vf = _extract_et_sevo_series(gas_rows, t0)
    et_tr, et_vr = _extract_et_sevo_series(list(reversed(gas_rows)), t0)
    np.testing.assert_array_equal(et_tf, et_tr)
    np.testing.assert_array_equal(et_vf, et_vr)
    assert et_vf[0] == pytest.approx(0.5)

    bp_rows = [
        (t1, "NIBP - MAP", "76"),
        (t1, "NIBP - MAP", "80"),
        (t1, "NIBP", "110/60"),
        (t2, "NIBP", "120/60"),
        (t2, "NIBP", "130/70"),
    ]
    bt_f, bm_f, bs_f, al_f = _extract_bp_series(bp_rows, t0)
    bt_r, bm_r, bs_r, al_r = _extract_bp_series(list(reversed(bp_rows)), t0)
    np.testing.assert_array_equal(bt_f, bt_r)
    np.testing.assert_array_equal(bm_f, bm_r)
    np.testing.assert_array_equal(bs_f, bs_r)
    assert al_f == al_r is False
    assert bm_f[0] == pytest.approx(78.0)  # direct MAP median preferred over SBP/DBP-derived MAP
    assert bm_f[1] == pytest.approx(85.0)  # median of 80.0 and 90.0

    hr_rows = [
        (t1, "Pulse", "60"),
        (t1, "Heart Rate", "72"),
        (t1, "Heart Rate", "76"),
        (t2, "Pulse", "68"),
        (t2, "Pulse", "70"),
    ]
    ht_f, hv_f = _extract_hr_series(hr_rows, t0)
    ht_r, hv_r = _extract_hr_series(list(reversed(hr_rows)), t0)
    np.testing.assert_array_equal(ht_f, ht_r)
    np.testing.assert_array_equal(hv_f, hv_r)
    assert hv_f[0] == pytest.approx(74.0)  # Heart Rate preferred over Pulse
    assert hv_f[1] == pytest.approx(69.0)

    m_f = mover_vasopressors._extract_minute_series(hr_rows, t0, lo=35.0, hi=170.0, prefer_name="Heart Rate")
    m_r = mover_vasopressors._extract_minute_series(
        list(reversed(hr_rows)), t0, lo=35.0, hi=170.0, prefer_name="Heart Rate"
    )
    assert m_f == m_r
    assert m_f[1] == pytest.approx(74.0)
    assert m_f[2] == pytest.approx(69.0)

    # extract_vent_series median conflict resolution is order-invariant across Extra and O2 rows.
    extra_rows = [
        (t1, "Exhaled TV (ml)", "440"),
        (t1, "Exhaled TV (ml)", "520"),
        (t1, "Set PEEP", "5"),
        (t1, "Set PEEP", "7"),
        (t2, "PIP Observed", "16"),
        (t2, "PIP Observed", "20"),
    ]
    o2_rows = [
        (t1, "O2 Flow Rate (L/min)", "1.0"),
        (t1, "O2 Flow Rate (L/min)", "3.0"),
    ]
    vs_f = extract_vent_series(extra_rows, o2_rows, t0)
    vs_r = extract_vent_series(list(reversed(extra_rows)), list(reversed(o2_rows)), t0)
    assert vs_f["t_s"] == vs_r["t_s"] == [60.0, 120.0]
    for key in ("exh_tv_l", "peep", "pip", "o2_fgf"):
        np.testing.assert_allclose(vs_f[key], vs_r[key], equal_nan=True)
    assert vs_f["exh_tv_l"][0] == pytest.approx(0.48)
    assert vs_f["peep"][0] == pytest.approx(6.0)
    assert vs_f["pip"][1] == pytest.approx(18.0)
    assert vs_f["o2_fgf"][0] == pytest.approx(2.0)


# MOVER vasopressors -----------------------------------------------------------


def test_mover_vasopressor_screening_paired_mask_and_background_regimens() -> None:
    """MOVER vasoactive screening enforces exact boundary inclusivity, repeat/duplicate-bolus exclusion,
    prior ephedrine exposure, paired finite observation-window masking, and explicit backgrounds."""
    t0 = datetime(2022, 1, 1, 10, 0, 0)
    base_row = _make_mover_vaso_case(t0)

    # 1. Duplicate identical bolus at the same timestamp AND repeat phenylephrine 60 s apart both fail isolation.
    dup_meds = [
        {"ts": t0, "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
        {"ts": t0, "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
    ]
    assert mover_vasopressors._PatientMedIndex(dup_meds).is_isolated(t0, [(t0, "phenylephrine", 100.0)]) is False

    repeat_pe_meds = [
        {"ts": t0, "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
        {"ts": t0 + timedelta(seconds=60), "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
    ]
    assert mover_vasopressors._PatientMedIndex(repeat_pe_meds).is_isolated(t0, [(t0, "phenylephrine", 100.0)]) is False
    cands_rep = _empty_vaso_arms()
    mover_vasopressors._screen_patient_candidates(base_row, repeat_pe_meds, cands_rep, arm_overfetch=10)
    assert cands_rep["phenylephrine"] == []

    # 2. Exact ±300 s isolation boundary, pressor infusion [-900, +480] s window, and propofol active rate.
    boundary_meds = [
        {"ts": t0 - timedelta(seconds=900), "drug": "norepinephrine", "kind": "infusion", "val": 0.0, "unit": "mcg/min"},
        {"ts": t0 - timedelta(seconds=301), "drug": "fentanyl", "kind": "bolus", "val": 50.0, "unit": "mcg"},
        {"ts": t0 - timedelta(seconds=600), "drug": "propofol", "kind": "infusion", "val": 100.0, "unit": "mcg/kg/min"},
        {"ts": t0 - timedelta(seconds=120), "drug": "propofol", "kind": "infusion", "val": 0.0, "unit": "mcg/kg/min"},
        {"ts": t0, "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
    ]
    idx_b = mover_vasopressors._PatientMedIndex(boundary_meds)
    assert idx_b.is_isolated(t0, [(t0, "phenylephrine", 100.0)]) is True
    assert idx_b.has_active_pressor_infusion(t0) is False
    assert idx_b.has_active_propofol_infusion(t0) is False

    # Pressor infusion turning on at exactly +480 s or competing bolus at exactly -300 s disqualifies.
    boundary_in = [
        *boundary_meds,
        {"ts": t0 + timedelta(seconds=480), "drug": "norepinephrine", "kind": "infusion", "val": 2.0, "unit": "mcg/min"},
        {"ts": t0 - timedelta(seconds=300), "drug": "fentanyl", "kind": "bolus", "val": 25.0, "unit": "mcg"},
    ]
    idx_in = mover_vasopressors._PatientMedIndex(boundary_in)
    assert idx_in.has_active_pressor_infusion(t0) is True
    assert idx_in.is_isolated(t0, [(t0, "phenylephrine", 100.0)]) is False

    # 3. Prior ephedrine exposure window (60 s < dt <= 10800 s) and sliding-window neo+glyco pairing (30 s & 60 s).
    eph_meds = [
        {"ts": t0 - timedelta(seconds=10800), "drug": "ephedrine", "kind": "bolus", "val": 5.0, "unit": "mg"},
        {"ts": t0 - timedelta(seconds=60), "drug": "ephedrine", "kind": "bolus", "val": 5.0, "unit": "mg"},
        {"ts": t0, "drug": "ephedrine", "kind": "bolus", "val": 10.0, "unit": "mg"},
    ]
    had_prior, prior_list = mover_vasopressors._PatientMedIndex(eph_meds).prior_ephedrine_info(t0)
    assert had_prior is True and prior_list == [(10800.0, 5.0)]

    cands = _empty_vaso_arms()
    rev_meds = [
        {"ts": t0 - timedelta(minutes=10), "drug": "propofol", "kind": "infusion", "val": 90.0, "unit": "mcg/kg/min"},
        {"ts": t0 + timedelta(seconds=30), "drug": "glycopyrrolate", "kind": "bolus", "val": 0.6, "unit": "mg"},
        {"ts": t0, "drug": "neostigmine", "kind": "bolus", "val": 3.0, "unit": "mg"},
    ]
    mover_vasopressors._screen_patient_candidates(base_row, rev_meds, cands, arm_overfetch=10)
    assert len(cands["neo_glyco"]) == 1
    assert cands["neo_glyco"][0]["active_propofol_infusion"] is True

    # 4. Paired observation-window masking ignores simulated peaks at missing measured minutes.
    rec = np.array([5.0, float("nan"), 8.0, 6.0, 4.0, 3.0, float("nan"), 2.0])
    mod = np.array([4.0, 25.0, 9.0, 7.0, 5.0, 4.0, 18.0, 2.0])
    r_pk, m_pk = mover_vasopressors._paired_window_summary(rec, mod, slice(0, 4), "max")
    assert r_pk == pytest.approx(8.0) and m_pk == pytest.approx(9.0)
    r_mean, m_mean = mover_vasopressors._paired_window_summary(rec, mod, slice(5, 8), "mean")
    assert r_mean == pytest.approx(2.5) and m_mean == pytest.approx(3.0)
    r_nan, m_nan = mover_vasopressors._paired_window_summary(np.full(8, float("nan")), mod, slice(0, 5), "mean")
    assert math.isnan(r_nan) and math.isnan(m_nan)

    # 5. Explicit background anesthesia regimens: balanced_sevo retains fentanyl, tiva runs propofol+remi with vaporizer off.
    eng_bal = mover_vasopressors._settle_anesthetized_engine(
        base_row, target_map=72.0, target_hr=72.0, et_sevo_pct=1.6, background_regimen="balanced_sevo",
    )
    assert eng_bal.state.remi_ce == 0.0 and eng_bal.state.fentanyl_ce > 0.3
    eng_tiva = mover_vasopressors._settle_anesthetized_engine(
        base_row, target_map=72.0, target_hr=72.0, et_sevo_pct=None, background_regimen="tiva",
    )
    assert eng_tiva.vaporizer.state.setting == 0.0 and eng_tiva.state.propofol_ce > 1.5

    # 6. Flush-spike filter removes isolated >45 mmHg arterial spikes while retaining genuine pressor plateaus.
    flushed = {0: 72.0, 1: 135.0, 2: 74.0, 3: 88.0, 4: 90.0}
    cleaned = mover_vasopressors._clean_aline_flush_spikes(flushed)
    assert 1 not in cleaned and cleaned[0] == 72.0 and cleaned[3] == 88.0


@pytest.mark.invariant
def test_mover_vasopressors_missing_reversal_baseline_and_independent_arm_screening() -> None:
    """Missing reversal MAP baselines do not fabricate delta-MAP or include post-dose minute-0 points,
    and per-arm bolus screening does not depend on whether unrelated drug arms are full."""
    t0 = datetime(2024, 1, 1, 10, 0, 0)
    bp_missing = [
        (t0 + timedelta(seconds=15), "NIBP - MAP", "92.0"),
        (t0 + timedelta(seconds=30), "NIBP - MAP", "91.0"),
        (t0 + timedelta(minutes=1), "NIBP - MAP", "92.0"),
        (t0 + timedelta(minutes=2), "NIBP - MAP", "94.0"),
    ]
    sim_base, meas_base, rec_dmap = mover_vasopressors._extract_reversal_map_baseline_and_changes(bp_missing, t0)
    assert sim_base == pytest.approx(80.0)
    assert np.isnan(meas_base)
    assert all(np.isnan(v) for v in rec_dmap)

    bp_valid = [(t0 - timedelta(seconds=15), "NIBP - MAP", "84.0"), *bp_missing]
    sim_base_ok, meas_base_ok, rec_dmap_ok = mover_vasopressors._extract_reversal_map_baseline_and_changes(bp_valid, t0)
    assert sim_base_ok == pytest.approx(84.0)
    assert meas_base_ok == pytest.approx(84.0)
    assert rec_dmap_ok[0] == pytest.approx(8.0)
    assert rec_dmap_ok[1] == pytest.approx(10.0)

    row = _make_mover_vaso_case(
        t0,
        log_id="synthetic_multi_arm",
        t_emergence=t0 + timedelta(minutes=60),
        t_extubation=t0 + timedelta(minutes=70),
        t_an_stop=t0 + timedelta(minutes=75),
        weight_kg=75.0,
    )
    meds = [
        {"ts": t0, "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
        {"ts": t0 + timedelta(minutes=20), "drug": "esmolol", "kind": "bolus", "val": 30.0, "unit": "mg"},
    ]
    open_arms = _empty_vaso_arms()
    mover_vasopressors._screen_patient_candidates(row, meds, open_arms, arm_overfetch=5)
    assert len(open_arms["phenylephrine"]) == 1
    assert len(open_arms["esmolol"]) == 1

    full_pe_arms = _empty_vaso_arms()
    full_pe_arms["phenylephrine"] = [{"dummy": i} for i in range(5)]
    mover_vasopressors._screen_patient_candidates(row, meds, full_pe_arms, arm_overfetch=5)
    assert len(full_pe_arms["phenylephrine"]) == 5
    assert len(full_pe_arms["esmolol"]) == 1


@pytest.mark.invariant
def test_mover_vasopressor_norepi_units_competing_infusion_and_neo_glyco_offset() -> None:
    """Norepi checks normalize units, reject competing non-vasoactive infusion rate changes within ±300 s,
    screen ongoing dopamine infusions, and neo_glyco replays glycopyrrolate at its recorded dt_g offset."""
    t0 = datetime(2024, 1, 1, 10, 0, 0)
    row = _make_mover_vaso_case(t0, weight_kg=70.0)

    # 1. Norepinephrine unit normalization: 0.07 mcg/kg/min -> 0.07 mcg/min fails; -> 4.9 mcg/min passes.
    idx_drop = mover_vasopressors._PatientMedIndex(
        [
            {"ts": t0, "drug": "norepinephrine", "kind": "infusion", "val": 0.07, "unit": "mcg/kg/min"},
            {"ts": t0 + timedelta(minutes=2), "drug": "norepinephrine", "kind": "infusion", "val": 0.07, "unit": "mcg/min"},
        ],
        weight_kg=70.0,
    )
    assert not idx_drop.norepi_inf_is_constant_during_eval(t0, 4.9)

    idx_equiv = mover_vasopressors._PatientMedIndex(
        [
            {"ts": t0, "drug": "norepinephrine", "kind": "infusion", "val": 0.07, "unit": "mcg/kg/min"},
            {"ts": t0 + timedelta(minutes=2), "drug": "norepinephrine", "kind": "infusion", "val": 4.9, "unit": "mcg/min"},
        ],
        weight_kg=70.0,
    )
    assert idx_equiv.norepi_inf_is_constant_during_eval(t0, 4.9)

    # 2. Ongoing dopamine infusion started 20 min before t0 is caught as an active vasoactive infusion.
    idx_dopa = mover_vasopressors._PatientMedIndex(
        [{"ts": t0 - timedelta(minutes=20), "drug": "dopamine", "kind": "infusion", "val": 5.0, "unit": "mcg/kg/min"}],
        weight_kg=70.0,
    )
    assert idx_dopa.has_active_pressor_infusion(t0) is True

    # 3. norepi_inf rejects competing non-vasoactive (propofol/remi) infusion rate changes within ±300 s.
    clean_norepi = [{"ts": t0, "drug": "norepinephrine", "kind": "infusion", "val": 4.0, "unit": "mcg/min"}]
    arms_clean = _empty_vaso_arms()
    mover_vasopressors._screen_patient_candidates(row, clean_norepi, arms_clean, arm_overfetch=5)
    assert len(arms_clean["norepi_inf"]) == 1

    competing_prop_inf = [
        *clean_norepi,
        {"ts": t0 + timedelta(seconds=120), "drug": "propofol", "kind": "infusion", "val": 120.0, "unit": "mcg/kg/min"},
    ]
    arms_comp = _empty_vaso_arms()
    mover_vasopressors._screen_patient_candidates(row, competing_prop_inf, arms_comp, arm_overfetch=5)
    assert arms_comp["norepi_inf"] == []

    # 4. neo_glyco records actual dt_g offset and _simulate_bolus_event replays glycopyrrolate at dt_g.
    rev_offset_meds = [
        {"ts": t0, "drug": "neostigmine", "kind": "bolus", "val": 3.0, "unit": "mg"},
        {"ts": t0 - timedelta(seconds=45), "drug": "glycopyrrolate", "kind": "bolus", "val": 0.6, "unit": "mg"},
    ]
    arms_ng = _empty_vaso_arms()
    mover_vasopressors._screen_patient_candidates(row, rev_offset_meds, arms_ng, arm_overfetch=5)
    assert len(arms_ng["neo_glyco"]) == 1
    assert arms_ng["neo_glyco"][0]["boluses"] == [("Neostigmine", 3.0, 0.0), ("Glycopyrrolate", 0.6, -45.0)]

    base_payload = {
        "row": row,
        "arm": "neo_glyco",
        "base_map": 80.0,
        "base_hr": 70.0,
        "et_sevo": 1.6,
        "background_regimen": "balanced_sevo",
        "dose_label": "neo 3.0 + glyco 0.6 mg",
        "dose_val": 3.0,
        "rec_dmap": [0.0] * 8,
        "rec_dhr": [0.0] * 8,
    }
    res_pre = mover_vasopressors._simulate_bolus_event(
        {**base_payload, "boluses": [("Neostigmine", 3.0, 0.0), ("Glycopyrrolate", 0.6, -60.0)]}
    )
    res_post = mover_vasopressors._simulate_bolus_event(
        {**base_payload, "boluses": [("Neostigmine", 3.0, 0.0), ("Glycopyrrolate", 0.6, 60.0)]}
    )
    assert res_pre is not None and res_post is not None
    # Pre-dosing glycopyrrolate 60 s early raises early (+1..3 min) HR above delaying glyco by +60 s.
    assert res_pre["mod_peak_dhr"] > res_post["mod_peak_dhr"] + 0.5


# MOVER mechanics/NMB, pulse pressure/labs, and temperature --------------------


@pytest.mark.invariant
def test_mover_mechanics_nmb_position_vent_mode_and_tof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """mover_mechanics_nmb handles UCI Trendelenberg spelling, causal Vent Mode carry-forward,
    _parse_tof_count edge cases, sugammadex reversal, [0, 60 s] redose filtering, and equal-patient weighting."""

    class _SyncExecutor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _SyncExecutor:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def map(self, fn: Any, iterable: Any, chunksize: int = 1) -> list[Any]:
            return [fn(x) for x in iterable]

    # 1. _parse_tof_count edge cases
    assert mover_mechanics_nmb._parse_tof_count("3 / 4") == 3
    assert mover_mechanics_nmb._parse_tof_count("0/4") == 0
    assert mover_mechanics_nmb._parse_tof_count("4") == 4
    assert mover_mechanics_nmb._parse_tof_count("2.0") == 2
    assert mover_mechanics_nmb._parse_tof_count("5/4") is None
    assert mover_mechanics_nmb._parse_tof_count("2.5") is None
    assert mover_mechanics_nmb._parse_tof_count("-1") is None
    assert mover_mechanics_nmb._parse_tof_count(None) is None

    # 2. Trendelenberg / Reverse trendelenberg & causal pre-mid-case Vent Mode carry-forward
    t_ind = datetime(2023, 1, 1, 8, 0, 0)
    t_stop = t_ind + timedelta(seconds=3600)  # mid-case [900, 2700] s

    def _pip_row(lid: str, approach: str) -> dict[str, Any]:
        return {
            "log_id": lid,
            "age": 50.0,
            "weight_kg": 75.0,
            "height_cm": 172.0,
            "sex": "male",
            "approach": approach,
            "has_cpb": 0,
            "has_olv": 0,
            "has_lma": 0,
            "copd": 0,
            "t_intubation": t_ind,
            "t_induction": t_ind,
            "t_emergence": t_stop,
            "t_an_stop": t_stop,
        }

    cohort = [
        _pip_row("L_TREND_PC", "Laparoscopic or robotic"),
        _pip_row("L_REV_TREND", "Laparoscopic or robotic"),
        _pip_row("L_SPONT", "Laparoscopic or robotic"),
        _pip_row("L_PSP", "Open"),
    ]
    mid_ts = [t_ind + timedelta(seconds=1000 + 120 * i) for i in range(6)]

    def _mid_vent_rows(pos_name: str, table_name: str) -> list[tuple[datetime, str, str]]:
        rows: list[tuple[datetime, str, str]] = [
            (mid_ts[0], "Patient Position", pos_name),
            (mid_ts[0], "Table Position", table_name),
        ]
        for ts in mid_ts:
            rows.extend([
                (ts, "Exhaled TV (ml)", "480"),
                (ts, "Set Resp Rate", "12"),
                (ts, "Set PEEP", "5"),
                (ts, "PIP Observed", "22"),
            ])
        return rows

    extra_by_lid = {
        "L_TREND_PC": _mid_vent_rows("Supine", "Trendelenberg"),
        "L_REV_TREND": _mid_vent_rows("Supine", "Reverse trendelenberg"),
        "L_SPONT": _mid_vent_rows("Supine", "Level"),
        "L_PSP": _mid_vent_rows("Supine", "Level"),
    }
    # All Vent Mode entries are charted BEFORE lo_s=900 s (at +300 s) to test causal carry-forward.
    mode_by_lid = {
        "L_TREND_PC": [(t_ind + timedelta(seconds=300), "Vent Mode", "PC")],
        "L_REV_TREND": [(t_ind + timedelta(seconds=300), "Vent Mode", "VCV")],
        "L_SPONT": [(t_ind + timedelta(seconds=300), "Vent Mode", "Spont")],
        "L_PSP": [(t_ind + timedelta(seconds=300), "Vent Mode", "PSP")],
    }
    captured_jobs: list[dict[str, Any]] = []

    def _fake_eval_pip(job: dict[str, Any]) -> dict[str, Any]:
        captured_jobs.append(job)
        return {
            "log_id": job["log_id"],
            "bmi": 25.0,
            "vt_ml": job["vt_ml"],
            "rr": job["rr"],
            "peep": job["peep"],
            "vent_mode": job["vent_mode"],
            "rec_vent_mode": job["rec_vent_mode"],
            "position_group": job["position_group"],
            "pip_obs": job["pip_obs"],
            "pip_open": 18.0,
            "pplat_open": 15.0,
            "pip_pneumo": 23.0,
            "pip_open_pcvvg_sens": 17.0,
            "pip_pneumo_pcvvg_sens": 22.0,
            "is_lap": job["is_lap"],
            "is_supine": job["is_supine"],
        }

    monkeypatch.setattr(mover_mechanics_nmb, "ProcessPoolExecutor", _SyncExecutor)
    monkeypatch.setattr(mover_mechanics_nmb, "_eval_pip_case", _fake_eval_pip)
    monkeypatch.setattr(
        mover_mechanics_nmb,
        "load_flowsheet_subset",
        lambda folder, *a, **kw: extra_by_lid if folder == "Extra" else mode_by_lid,
    )
    pip_res = mover_mechanics_nmb._run_pip_validation(cohort, mover_dir=tmp_path, max_open=5, max_lap=5, workers=1)
    by_lid = {j["log_id"]: j for j in captured_jobs}
    assert set(by_lid) == {"L_TREND_PC", "L_REV_TREND"}  # Spont and PSP carried into mid-case were excluded
    assert by_lid["L_TREND_PC"]["position_group"] == "Trendelenburg"
    assert by_lid["L_TREND_PC"]["rec_vent_mode"] == "PC"
    assert by_lid["L_TREND_PC"]["vent_mode"] == "PCV-VG"
    assert by_lid["L_REV_TREND"]["position_group"] == "Reverse Trendelenburg"
    assert by_lid["L_REV_TREND"]["vent_mode"] == "VCV"
    assert pip_res["n_laparoscopic"] == 2 and pip_res["n_open_supine"] == 0

    # 3. Synthetic _eval_tof_case: rocuronium deep block + rapid sugammadex reversal back to 4/4.
    tof_payload = {
        "log_id": "T1",
        "row": {"age": 45.0, "weight_kg": 70.0, "height_cm": 172.0, "sex": "male", "dm": 0},
        "nmb_events": [(0.0, "rocuronium", 50.0), (900.0, "sugammadex", 200.0)],
        "tof_obs": [(300.0, 0), (840.0, 0), (1080.0, 4)],
        "g_sec": [0.0, 1200.0],
        "g_val": [1.8, 1.8],
        "roc_secs": [0.0],
        "first_sug_s": 900.0,
        "first_neo_s": math.inf,
        "first_roc_mg_kg": 50.0 / 70.0,
    }
    tof_out = mover_mechanics_nmb._eval_tof_case(tof_payload)
    preds = [rec["pred"] for rec in tof_out["records"]]
    assert preds[0] == 0 and preds[1] <= 1 and preds[2] == 4

    # 4. [0, 60 s] redose artifact exclusion in _run_tof_validation
    t0 = datetime(2023, 1, 1, 9, 0, 0)
    tof_cohort = [{"log_id": "R1", "age": 45.0, "weight_kg": 70.0, "height_cm": 172.0, "sex": "male", "dm": 0, "has_cpb": 0}]
    tof_extra = {
        "R1": [
            (t0 + timedelta(seconds=300), "TOF (x / 4)", "0 / 4"),
            (t0 + timedelta(seconds=1800), "TOF (x / 4)", "2 / 4"),  # exactly 0 s after redose -> excluded
            (t0 + timedelta(seconds=1845), "TOF (x / 4)", "2 / 4"),  # +45 s after redose -> excluded
            (t0 + timedelta(seconds=1861), "TOF (x / 4)", "0 / 4"),  # +61 s after redose -> retained
            (t0 + timedelta(seconds=2400), "TOF (x / 4)", "1 / 4"),
        ]
    }
    tof_meds = {
        "R1": [
            {"ts": t0, "drug": "rocuronium", "kind": "bolus", "val": 50.0, "unit": "mg"},
            {"ts": t0 + timedelta(seconds=1800), "drug": "rocuronium", "kind": "bolus", "val": 20.0, "unit": "mg"},
        ]
    }
    monkeypatch.setattr(mover_mechanics_nmb, "_other_nmba_log_ids", lambda *a, **kw: set())
    monkeypatch.setattr(mover_mechanics_nmb, "load_meds_for_logs", lambda *a, **kw: tof_meds)
    monkeypatch.setattr(
        mover_mechanics_nmb,
        "load_flowsheet_subset",
        lambda folder, *a, **kw: tof_extra if folder == "Extra" else {"R1": []},
    )
    tof_res = mover_mechanics_nmb._run_tof_validation(tof_cohort, mover_dir=tmp_path, max_cases=5, workers=1)
    assert tof_res["n_excluded_redose_trigger"] == 2
    assert tof_res["n_obs"] == 3

    # 5. Equal-patient-weighted _summarize_tof_bucket (1 obs for P1 + 9 obs for P2 -> 50/50 patient weight).
    bucket = [{"log_id": "P1", "obs": 4, "pred": 4}] + [{"log_id": "P2", "obs": 0, "pred": 0} for _ in range(9)]
    bs = mover_mechanics_nmb._summarize_tof_bucket(bucket)
    assert bs["n_cases"] == 2 and bs["n_obs"] == 10
    assert bs["obs_mean"] == pytest.approx(2.0)
    assert bs["pred_mean"] == pytest.approx(2.0)
    assert bs["obs_tof4_pct"] == pytest.approx(50.0)
    assert bs["obs_tof0_pct"] == pytest.approx(50.0)


@pytest.mark.invariant
def test_mover_pre_abg_fluid_rate_avoids_post_abg_lookahead() -> None:
    """MOVER pre-ABG fluid reconstruction ignores post-ABG entries and separates missing vs zero."""
    t_abg = datetime(2021, 1, 1, 9, 0, 0)
    assert mover_pulse_pressure_labs._summarize_pre_abg_fluid_rate([], t_abg, 3600.0) == (400.0, False)
    post_only = [(t_abg + timedelta(minutes=15), "Crystalloid", "500")]
    assert mover_pulse_pressure_labs._summarize_pre_abg_fluid_rate(post_only, t_abg, 3600.0) == (400.0, False)
    zero_before = [(t_abg - timedelta(minutes=10), "Crystalloid", "0")]
    assert mover_pulse_pressure_labs._summarize_pre_abg_fluid_rate(zero_before, t_abg, 3600.0) == (0.0, True)
    mixed = [
        (t_abg - timedelta(minutes=20), "Crystalloid", "600"),
        (t_abg + timedelta(minutes=20), "Crystalloid", "1000"),
    ]
    assert mover_pulse_pressure_labs._summarize_pre_abg_fluid_rate(mixed, t_abg, 3600.0) == (600.0, True)


@pytest.mark.invariant
def test_mover_pulse_pressure_labs_hb_matching_aline_and_pneumo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ±5 min nearest-Hb matching (preferring 718-7), 'Arterial Line BP (ART)' inclusion,
    and consistent laparoscopic use_pneumo=True even when PIP <= 20 cmH2O."""
    pytest.importorskip("duckdb")

    t_ind = datetime(2023, 2, 1, 8, 0, 0)
    t_abg = t_ind + timedelta(minutes=40)
    t_stop = t_ind + timedelta(minutes=120)
    row = {
        "log_id": "LAB1",
        "age": 55.0,
        "weight_kg": 75.0,
        "height_cm": 172.0,
        "bmi": 25.35,
        "sex": "male",
        "asa": 2,
        "htn": 0,
        "dm": 0,
        "has_aline": 1,
        "has_lma": 0,
        "copd": 0,
        "approach": "Laparoscopic or robotic",
        "procedure_name": "LAPAROSCOPIC COLECTOMY",
        "t_an_start": t_ind - timedelta(minutes=5),
        "t_an_stop": t_stop,
        "t_induction": t_ind,
        "t_ready": t_ind + timedelta(minutes=10),
        "t_emergence": t_stop - timedelta(minutes=10),
        "t_extubation": t_stop - timedelta(minutes=5),
        "preop_hb": 13.0,
        "preop_cr": 0.9,
        "preop_glucose": 100.0,
    }

    # 1. 'Arterial Line BP (ART)' + 'Arterial Line MAP (ART)' inclusion in _evaluate_pulse_pressure.
    art_bp_rows = [
        (t_ind - timedelta(minutes=2), "NIBP", "124/76"),
        *[
            (t_ind + timedelta(minutes=22 + i), "Arterial Line BP (ART)", "112/64")
            for i in range(12)
        ],
        *[
            (t_ind + timedelta(minutes=22 + i), "Arterial Line MAP (ART)", "80")
            for i in range(12)
        ],
    ]
    hr_rows = [(t_ind - timedelta(minutes=2), "Heart Rate", "72"), (t_ind + timedelta(minutes=25), "Heart Rate", "68")]
    monkeypatch.setattr(
        mover_pulse_pressure_labs,
        "load_flowsheet_subset",
        lambda folder, *a, **kw: {"LAB1": art_bp_rows if folder == "BP" else hr_rows},
    )
    monkeypatch.setattr(mover_pulse_pressure_labs, "load_meds_for_logs", lambda *a, **kw: {"LAB1": []})
    awake_res, aline_res = mover_pulse_pressure_labs._evaluate_pulse_pressure(
        [row], mover_dir=tmp_path, cache_dir=tmp_path, max_nibp=5, max_aline=5, seed=1, workers=1,
    )
    assert len(awake_res) == 1
    assert len(aline_res) == 1 and aline_res[0]["obs_pp"] == pytest.approx(48.0)

    # 2. ±5 min nearest-Hb matching (preferring 718-7 at equal |dt|) and laparoscopic use_pneumo with PIP=16 <= 20.
    emr = tmp_path / "EMR"
    emr.mkdir()
    t_abg_str = t_abg.strftime("%Y-%m-%d %H:%M:%S")
    t_hb_2m = (t_abg - timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M:%S")
    t_hb_far = (t_abg - timedelta(minutes=7)).strftime("%Y-%m-%d %H:%M:%S")
    (emr / "patient_labs.csv").write_text(
        'LOG_ID,"Lab Code","Observation Value","Collection Datetime"\n'
        f'LAB1,2703-7,210,{t_abg_str}\n'
        f'LAB1,2019-8,39,{t_abg_str}\n'
        f'LAB1,2744-1,7.39,{t_abg_str}\n'
        # Equal |dt| = 2 min: 718-7 (11.4) must beat 30350-3 (12.6); far -7 min 718-7 (9.1) ignored.
        f'LAB1,30350-3,12.6,{t_hb_2m}\n'
        f'LAB1,718-7,11.4,{t_hb_2m}\n'
        f'LAB1,718-7,9.1,{t_hb_far}\n',
        encoding="utf-8",
    )

    o2_map = {"LAB1": [(t_abg - timedelta(minutes=4), "FiO2 (%)", "50"), (t_abg - timedelta(minutes=1), "FiO2 (%)", "50")]}
    extra_map = {
        "LAB1": [
            (t_abg - timedelta(minutes=3), "PIP Observed", "16"),  # <= 20 cmH2O, still ventilated (>= 10)
            (t_abg - timedelta(minutes=1), "PIP Observed", "16"),
            (t_abg - timedelta(minutes=2), "Exhaled TV (ml)", "500"),
            (t_abg - timedelta(minutes=2), "Set Resp Rate", "12"),
            (t_abg - timedelta(minutes=2), "Set PEEP", "5"),
        ]
    }
    captured_abg_tasks: list[dict[str, Any]] = []

    def _fake_eval_abg(task: dict[str, Any]) -> dict[str, Any]:
        captured_abg_tasks.append(task)
        return {
            "log_id": "LAB1", "age": 55.0, "bmi": 25.35, "approach": "Laparoscopic or robotic",
            "fio2": 50.0, "elapsed_min": 40.0, "sim_min": 40.0, "time_clipped": False,
            "qbl_ml": 0.0, "qbl_recorded": False, "sim_blood_out_ml": 0.0,
            "has_rec_vent": True, "vt_l": 0.5, "rr": 12.0, "peep": 5.0,
            "obs_po2": 210.0, "mod_po2": 205.0, "po2_err": -5.0,
            "obs_pco2": 39.0, "mod_pco2": 39.0, "obs_etco2": float("nan"), "mod_etco2": 35.0,
            "obs_ph": 7.39, "mod_ph": 7.39, "obs_hco3": float("nan"), "mod_hco3": 24.0,
            "obs_dhb": -1.6, "mod_dhb": -1.5, "obs_dglu": float("nan"), "mod_dglu": 5.0,
        }

    def _fake_fs(folder: str, *a: Any, **kw: Any) -> dict[str, list[Any]]:
        if folder == "O2":
            return o2_map
        if folder == "Extra":
            return extra_map
        return {"LAB1": []}

    monkeypatch.setattr(mover_pulse_pressure_labs, "load_cohort", lambda *a, **kw: [row])
    monkeypatch.setattr(mover_pulse_pressure_labs, "_evaluate_pulse_pressure", lambda *a, **kw: ([], []))
    monkeypatch.setattr(mover_pulse_pressure_labs, "load_flowsheet_subset", _fake_fs)
    monkeypatch.setattr(mover_pulse_pressure_labs, "load_flowsheet_values_all_splits", lambda *a, **kw: {"LAB1": []})
    monkeypatch.setattr(mover_pulse_pressure_labs, "_eval_abg_case", _fake_eval_abg)
    monkeypatch.setattr(mover_pulse_pressure_labs, "write_results", lambda *a, **kw: (tmp_path / "a.md", tmp_path / "a.json"))

    mover_pulse_pressure_labs.run(mover_dir=tmp_path, cache_dir=tmp_path, output_dir=tmp_path, workers=1, seed=1)
    assert len(captured_abg_tasks) == 1
    assert captured_abg_tasks[0]["obs"]["hb"] == pytest.approx(11.4)
    assert captured_abg_tasks[0]["use_pneumo"] is True


@pytest.mark.invariant
def test_mover_temperature_cross_stay_pruning_and_uncharted_warming(tmp_path: Path) -> None:
    """load_flowsheet_values_all_splits prunes cross-stay rows outside [t_an_start - 24 h, t_an_stop + 4 h],
    and _evaluate_case sets mat_d60=NaN for uncharted warming while preserving finite [unw_d60, wrm_d60]."""
    duckdb = pytest.importorskip("duckdb")

    t_start = datetime(2023, 5, 10, 8, 0, 0)
    t_stop = datetime(2023, 5, 10, 11, 0, 0)
    sub_dir = tmp_path / "Flowsheets" / "Subset" / "Extra"
    sub_dir.mkdir(parents=True)
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT 'T1' AS LOG_ID, 'Active warming device' AS FLO_DISPLAY_NAME, 'Upper body' AS MEAS_VALUE,
                   '2023-05-10 00:00:00' AS RECORDED_TIME
            UNION ALL
            SELECT 'T1', 'Active warming device', 'Cross-stay old', '2023-05-07 08:00:00'
        ) TO '{sub_dir / 'preop.parquet'}' (FORMAT PARQUET)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT 'T1' AS LOG_ID, 'Fluid Warmer' AS FLO_DISPLAY_NAME, 'Yes' AS MEAS_VALUE,
                   '2023-05-10 12:30:00' AS RECORDED_TIME
            UNION ALL
            SELECT 'T1', 'Fluid Warmer', 'Cross-stay late', '2023-05-13 12:00:00'
        ) TO '{sub_dir / 'postop.parquet'}' (FORMAT PARQUET)
        """
    )

    pruned = load_flowsheet_values_all_splits(
        "Extra",
        ["T1"],
        ["Active warming device", "Fluid Warmer"],
        mover_dir=tmp_path,
        an_windows={"T1": (t_start, t_stop)},
    )
    assert set(pruned["T1"]) == {("Active warming device", "Upper body"), ("Fluid Warmer", "Yes")}

    # _evaluate_case with uncharted warming sets matched deltas to NaN while preserving unwarmed/warmed bounds.
    t_s = np.arange(0.0, 5400.0, 60.0)
    temp_c = 36.6 - 0.0001 * t_s
    res = mover_temperature._evaluate_case(
        {
            "row": {
                "log_id": "T1",
                "age": 52.0,
                "weight_kg": 75.0,
                "height_cm": 172.0,
                "bmi": 25.35,
                "sex": "male",
                "approach": "Open",
                "dm": 0,
            },
            "t_s": t_s.tolist(),
            "temp_c": temp_c.tolist(),
            "fluid_ml_hr": 500.0,
            "has_forced_air": False,
            "has_fluid_warmer": False,
            "has_warmed_room": False,
            "has_warming_charted": False,
            "temp_site_group": "Core",
        }
    )
    assert res is not None
    assert math.isnan(res["mat_d30"]) and math.isnan(res["mat_d60"]) and math.isnan(res["mat_d120"])
    assert math.isfinite(res["unw_d60"]) and math.isfinite(res["wrm_d60"])
    assert res["unw_d60"] < res["wrm_d60"]


# Manuscript MOVER scripts -----------------------------------------------------


@pytest.mark.invariant
def test_sevo_ablation_tpr_invariance_and_midazolam_subgroups() -> None:
    """no_sevo_hemo and no_three_major remove sevo-opioid TPR overlap, and ablation summaries stratify midazolam."""
    suite = pytest.importorskip("manuscript.scripts.run_mover_induction_suite")

    for mode in ("no_sevo_hemo", "no_three_major"):
        eng = SimulationEngine(
            Patient(age=55, weight=75, height=172, sex="male"), SimulationConfig(mode="awake", rng_seed=1)
        )
        suite.configure_ablation(eng, mode)
        cfg = eng.hemo.config
        assert cfg.sevo_opioid_tpr_overlap == 0.0
        base_tpr, base_sv, base_hr = compute_anesthetic_factors(
            cfg,
            ce_prop=3.0,
            ce_prop_auton=3.0,
            ce_opioid=4.0,
            ce_sevo=0.0,
            ce_remi_vagal=0.0,
            adjunct_midaz=0.0,
            adjunct_etom=0.0,
            eff_etom_tpr=0.0,
            eff_etom_sv=0.0,
            brainstem_viability=1.0,
            cardiac_symp_keep=1.0,
            vagal=0.0,
            age_vagal_tone=1.0,
            sympathetic_gain=1.0,
            emax_prop_sv_age=cfg.emax_prop_sv_typ,
        )
        for ce_sevo in (0.5, 1.5, 3.0):
            tpr, sv, hr = compute_anesthetic_factors(
                cfg,
                ce_prop=3.0,
                ce_prop_auton=3.0,
                ce_opioid=4.0,
                ce_sevo=ce_sevo,
                ce_remi_vagal=0.0,
                adjunct_midaz=0.0,
                adjunct_etom=0.0,
                eff_etom_tpr=0.0,
                eff_etom_sv=0.0,
                brainstem_viability=1.0,
                cardiac_symp_keep=1.0,
                vagal=0.0,
                age_vagal_tone=1.0,
                sympathetic_gain=1.0,
                emax_prop_sv_age=cfg.emax_prop_sv_typ,
            )
            assert tpr == pytest.approx(base_tpr, abs=1e-12)
            assert sv == pytest.approx(base_sv, abs=1e-12)
            assert hr == pytest.approx(base_hr, abs=1e-12)

    def _mk_mode(err: float) -> dict[str, Any]:
        return {
            "mean_map_err": err,
            "mean_map_mae": abs(err),
            "mean_map_err_stopped": err,
            "mean_map_mae_stopped": abs(err),
            "nadir_mod_pct": -20.0,
            "nadir_rec_pct": -20.0,
            "win_err": {"1-2 min": err, "2-5 min": err, "5-10 min": err},
            "win_err_unstopped": {"1-2 min": err, "2-5 min": err, "5-10 min": err},
            "min_obs_pct": {1: -10.0},
            "min_mod_pct": {1: -10.0},
            "min_err_mmhg": {1: err},
            "cont_mod_pct": {1: -10.0},
            "cont_et": {1: 1.0},
            "cont_co_pct": {1: -15.0},
            "shift_map_mmhg": {1.0: 70.0 + err},
        }

    rows = [
        {
            "log_id": "L1", "arm": "sevo", "pressor_free": True, "has_midaz": False,
            "t_intub_s": 180.0, "t_ready_s": 600.0, "baseline_map": 90.0,
            "modes": {m: _mk_mode(3.0 if m == "no_venous_pooling" else 0.0) for m in suite.ABLATION_MODES},
        },
        {
            "log_id": "L2", "arm": "sevo", "pressor_free": True, "has_midaz": True,
            "t_intub_s": 180.0, "t_ready_s": 600.0, "baseline_map": 90.0,
            "modes": {m: _mk_mode(5.0 if m == "no_venous_pooling" else 0.0) for m in suite.ABLATION_MODES},
        },
    ]
    summ = suite.summarize_ablation(rows)
    assert summ["arm_summaries"]["sevo_no_midaz"]["n"] == 1
    assert summ["arm_summaries"]["sevo_with_midaz"]["n"] == 1
    sg = summ["sevo_coupling_ablation_subgroups"]
    assert sg["no_midazolam"]["no_venous_pooling"]["delta_vs_coupled_stopped"][0] == pytest.approx(3.0)
    assert sg["with_midazolam"]["no_venous_pooling"]["delta_vs_coupled_stopped"][0] == pytest.approx(5.0)


@pytest.mark.invariant
def test_mover_eval_matched_pressor_sensitivity() -> None:
    """run_mover_eval reports matched-patient pressor sensitivity alongside expanded pressor sensitivity."""
    run_mover_eval = pytest.importorskip("manuscript.scripts.run_mover_eval")

    r1 = {
        "t": [120.0, 420.0],
        "rec_map": [80.0, 75.0],
        "pred": {"primary": [78.0, 70.0], "pressors": [78.0, 71.0]},
        "primary_mask": [True, True],
        "nostop_mask": [True, True],
        "ext_ok": True,
        "baseline_map": 90.0,
        "t_intub_s": 180.0,
        "t_eval_end": 600.0,
        "first_pressor_s": None,
        "hr_t": [120.0],
        "hr_rec": [70.0],
        "hr_pred": [70.0],
    }
    r2 = {
        "t": [120.0, 420.0],
        "rec_map": [80.0, 70.0],
        "pred": {"primary": [78.0, 66.0], "pressors": [78.0, 80.0]},
        "primary_mask": [True, False],
        "nostop_mask": [True, False],
        "ext_ok": True,
        "baseline_map": 90.0,
        "t_intub_s": 180.0,
        "t_eval_end": 600.0,
        "first_pressor_s": 300.0,
        "hr_t": [120.0],
        "hr_rec": [70.0],
        "hr_pred": [70.0],
    }
    gs = run_mover_eval.group_summary([r1, r2])
    assert gs["primary_mae_n"] == 2
    assert gs["primary"]["late"]["n"] == 1
    assert gs["pressors_no_censor_to_10min"]["late"]["n"] == 2
    mat_late = gs["pressors_matched_to_primary"]["late"]
    assert mat_late["n"] == 1
    assert mat_late["primary_n"] == 1
    assert mat_late["pressors_all_n"] == 2
    assert mat_late["added_only_n"] == 1
    assert mat_late["primary_bias"][0] == pytest.approx(-5.0)
    assert mat_late["pressors_bias"][0] == pytest.approx(-4.0)
    assert mat_late["paired_pressors_minus_primary"][0] == pytest.approx(1.0)
    assert mat_late["added_only_pressors_bias"][0] == pytest.approx(10.0)


@pytest.mark.invariant
def test_mover_eval_branched_pressors_matches_independent_replay() -> None:
    """Branched pressors replay in run_mover_eval matches unbranched independent replay to < 1e-12."""
    run_mover_eval = pytest.importorskip("manuscript.scripts.run_mover_eval")

    base_row = {
        "log_id": "SYN_BRANCH",
        "t_induction": datetime(2022, 1, 1, 8, 0, 0),
        "age": 58.0,
        "weight_kg": 78.0,
        "height_cm": 174.0,
        "bmi": 78.0 / (1.74 ** 2),
        "sex": "male",
        "asa": 2,
        "htn": 0,
        "dm": 0,
        "preop_hb": 13.5,
        "preop_cr": 0.9,
        "preop_glucose": 100.0,
    }
    vent = {
        "t_s": [60.0, 120.0, 180.0, 240.0, 360.0, 480.0],
        "exh_tv_l": [float("nan"), 0.46, 0.50, 0.50, 0.50, 0.50],
        "set_tv_l": [float("nan"), float("nan"), 0.50, 0.50, 0.50, 0.50],
        "set_rr": [float("nan"), float("nan"), 12.0, 12.0, 12.0, 12.0],
        "mv_l_min": [float("nan"), 5.5, 6.0, 6.0, 6.0, 6.0],
        "peep": [float("nan"), float("nan"), 5.0, 5.0, 5.0, 5.0],
        "pip": [float("nan"), 14.0, 18.0, 18.0, 18.0, 18.0],
        "etco2": [36.0, 35.0, 36.0, 36.0, 36.0, 36.0],
        "o2_fgf": [6.0, 6.0, 1.0, 1.0, 1.0, 1.0],
        "air_fgf": [0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    }
    bp_t = [60.0, 120.0, 180.0, 240.0, 300.0, 360.0, 480.0, 540.0]
    bp_map = [88.0, 76.0, 72.0, 75.0, 79.0, 82.0, 84.0, 83.0]
    bp_sbp = [120.0, 108.0, 102.0, 106.0, 112.0, 116.0, 118.0, 117.0]
    hr_t = [60.0, 180.0, 300.0, 420.0, 540.0]
    hr_v = [74.0, 70.0, 76.0, 72.0, 71.0]

    cases = [
        # Sevo arm: co-timed non-vaso + vaso bolus at t=180 s plus delayed norepi infusion at t=240 s.
        {
            "row": base_row,
            "arm": "sevo",
            "is_aline": False,
            "t_eval_end": 600.0,
            "first_pressor_s": 180.0,
            "baseline_map": 92.0,
            "baseline_hr": 74.0,
            "t_intub_s": 180.0,
            "t_pre_bp_s": -60.0,
            "vent": vent,
            "sev_t": [120.0, 180.0, 300.0, 480.0],
            "sev_in": [2.0, 2.5, 2.0, 2.0],
            "et_t": [180.0, 360.0, 480.0],
            "et_obs": [1.1, 1.6, 1.7],
            "bp_t": bp_t,
            "bp_map": bp_map,
            "bp_sbp": bp_sbp,
            "hr_t": hr_t,
            "hr_v": hr_v,
            "meds": [
                {"t_s": -120.0, "drug": "fentanyl", "kind": "bolus", "val": 100.0, "unit": "mcg"},
                {"t_s": 0.0, "drug": "propofol", "kind": "bolus", "val": 160.0, "unit": "mg"},
                {"t_s": 180.0, "drug": "propofol", "kind": "bolus", "val": 30.0, "unit": "mg"},
                {"t_s": 180.0, "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
                {"t_s": 240.0, "drug": "norepinephrine", "kind": "infusion", "val": 4.0, "unit": "mcg/min"},
            ],
        },
        # TIVA arm: mid-induction ephedrine bolus (no RecordedSevo wrapper).
        {
            "row": {**base_row, "log_id": "SYN_BRANCH_TIVA"},
            "arm": "tiva",
            "is_aline": True,
            "t_eval_end": 600.0,
            "first_pressor_s": 150.0,
            "baseline_map": 92.0,
            "baseline_hr": 74.0,
            "t_intub_s": 180.0,
            "t_pre_bp_s": -60.0,
            "vent": vent,
            "sev_t": [],
            "sev_in": [],
            "et_t": [],
            "et_obs": [],
            "bp_t": bp_t,
            "bp_map": bp_map,
            "bp_sbp": bp_sbp,
            "hr_t": hr_t,
            "hr_v": hr_v,
            "meds": [
                {"t_s": 0.0, "drug": "propofol", "kind": "bolus", "val": 150.0, "unit": "mg"},
                {"t_s": 0.0, "drug": "propofol", "kind": "infusion", "val": 100.0, "unit": "mcg/kg/min"},
                {"t_s": 0.0, "drug": "remifentanil", "kind": "infusion", "val": 0.15, "unit": "mcg/kg/min"},
                {"t_s": 150.0, "drug": "ephedrine", "kind": "bolus", "val": 10.0, "unit": "mg"},
            ],
        },
        # Step-0 branch boundary: vasoactive bolus at grid[0] (-60 s).
        {
            "row": {**base_row, "log_id": "SYN_BRANCH_K0"},
            "arm": "sevo",
            "is_aline": False,
            "t_eval_end": 600.0,
            "first_pressor_s": -60.0,
            "baseline_map": 92.0,
            "baseline_hr": 74.0,
            "t_intub_s": 180.0,
            "t_pre_bp_s": -60.0,
            "vent": vent,
            "sev_t": [120.0, 240.0],
            "sev_in": [2.0, 2.0],
            "et_t": [360.0],
            "et_obs": [1.5],
            "bp_t": bp_t,
            "bp_map": bp_map,
            "bp_sbp": bp_sbp,
            "hr_t": hr_t,
            "hr_v": hr_v,
            "meds": [
                {"t_s": -60.0, "drug": "phenylephrine", "kind": "bolus", "val": 100.0, "unit": "mcg"},
                {"t_s": 0.0, "drug": "propofol", "kind": "bolus", "val": 150.0, "unit": "mg"},
            ],
        },
    ]

    for payload in cases:
        branched = run_mover_eval._evaluate_case(payload, use_branching=True)
        unbranched = run_mover_eval._evaluate_case(payload, use_branching=False)
        assert branched is not None and unbranched is not None
        assert "pressors" in branched["pred"] and "pressors" in unbranched["pred"]
        np.testing.assert_allclose(branched["pred"]["primary"], unbranched["pred"]["primary"], atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(branched["pred"]["pressors"], unbranched["pred"]["pressors"], atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(branched["hr_pred"], unbranched["hr_pred"], atol=1e-12, rtol=0.0)
        assert np.max(np.abs(np.asarray(branched["pred"]["pressors"]) - np.asarray(branched["pred"]["primary"]))) > 1.0


@pytest.mark.invariant
def test_propofol_timing_sensitivity_shift_window_and_counts() -> None:
    """Propofol timing sensitivity shifts the initial induction bolus cluster in [-120, 120] s and tracks counts."""
    suite = pytest.importorskip("manuscript.scripts.run_mover_induction_suite")

    bols_late = [(-60.0, "Fentanyl", 100.0), (60.0, "Propofol", 150.0), (240.0, "Propofol", 30.0)]
    w_late = suite._induction_propofol_shift_window(bols_late)
    assert w_late == (60.0, 120.0)
    shifted_late = suite._shift_induction_propofol(bols_late, w_late, 30.0)
    assert shifted_late == [(-60.0, "Fentanyl", 100.0), (90.0, "Propofol", 150.0), (240.0, "Propofol", 30.0)]

    bols_split = [(0.0, "Propofol", 100.0), (60.0, "Propofol", 80.0), (120.0, "Propofol", 40.0)]
    w_split = suite._induction_propofol_shift_window(bols_split)
    assert w_split == (0.0, 60.0)
    shifted_split = suite._shift_induction_propofol(bols_split, w_split, 30.0)
    assert shifted_split == [(30.0, "Propofol", 100.0), (90.0, "Propofol", 80.0), (120.0, "Propofol", 40.0)]

    def _mk_var(err: float) -> dict[str, Any]:
        return {
            "err_stopped": err,
            "mae_stopped": abs(err),
            "win_err": {"1-2 min": err, "2-5 min": err, "5-10 min": err},
            "min_obs_d": {1: -10.0},
            "min_mod_d": {1: -10.0 + err},
            "min_err": {1: err},
        }

    t_rows = [
        {"is_aline": False, "shifted_propofol": True, "baseline": _mk_var(-2.0), "prop_plus_30s": _mk_var(-0.5), "cuff_minus_30s": _mk_var(-1.0)},
        {"is_aline": True, "shifted_propofol": False, "baseline": _mk_var(-1.0), "prop_plus_30s": _mk_var(-1.0), "cuff_minus_30s": _mk_var(-1.0)},
    ]
    tsum = suite.summarize_timing(t_rows)
    assert tsum["n_shifted_propofol"] == 1
    assert tsum["pct_shifted_propofol"] == 50.0
    assert tsum["variants"]["prop_plus_30s"]["n_shifted_propofol"] == 1
    assert tsum["variants"]["prop_plus_30s"]["windows"]["1-2 min"]["n_shifted_propofol"] == 1


@pytest.mark.invariant
def test_mover_error_decomposition_includes_sevo_and_sevo_aline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_mover_error_decomposition pools both 'sevo' and 'sevo_aline' when arm == 'sevo'."""
    med = pytest.importorskip("manuscript.scripts.run_mover_error_decomposition")

    rows = [
        {"arm": "sevo", "primary_mask": [True, True], "pred": {"primary": [82.0, 78.0]}, "rec_map": [80.0, 76.0]},
        {"arm": "sevo_aline", "primary_mask": [True, False], "pred": {"primary": [74.0, 70.0]}, "rec_map": [70.0, 68.0]},
        {"arm": "tiva", "primary_mask": [True], "pred": {"primary": [85.0]}, "rec_map": [80.0]},
    ]
    (tmp_path / "mover_pooled_cases.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(med, "DATA", tmp_path)

    sevo_errs = med.patient_errors("sevo")
    assert len(sevo_errs) == 2
    np.testing.assert_allclose(sevo_errs[0], [2.0, 2.0])
    np.testing.assert_allclose(sevo_errs[1], [4.0])

    tiva_errs = med.patient_errors("tiva")
    assert len(tiva_errs) == 1
    np.testing.assert_allclose(tiva_errs[0], [5.0])


@pytest.mark.invariant
def test_mover_induction_suite_defer_and_merge_external_cohorts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--defer-external-cohorts runs without external JSONs, and --merge-external-cohorts populates them cleanly."""
    suite = pytest.importorskip("manuscript.scripts.run_mover_induction_suite")

    fake_repo = tmp_path / "repo"
    (fake_repo / "validation" / "mover" / "results").mkdir(parents=True)
    (fake_repo / "validation" / "vitaldb" / "results").mkdir(parents=True)
    monkeypatch.setattr(suite, "REPO_ROOT", fake_repo)

    sevo_meta = {
        "log_id": "S1",
        "arm": "sevo",
        "pressor_free": True,
        "age": 52.0,
        "bmi": 26.5,
        "sex": "female",
        "asa": 2,
        "baseline_map": 94.0,
        "baseline_hr": 72.0,
        "is_aline": False,
        "t_intub_s": 180.0,
        "t_ready_s": 540.0,
        "has_midaz": False,
    }
    tiva_meta = {**sevo_meta, "log_id": "T1", "arm": "tiva", "sex": "male", "asa": 3}
    et_mode = {
        "n_samples": 4,
        "windows": {
            wk: {"obs_mean": 1.0, "mod_mean": 0.9, "bias": -0.1, "mae": 0.1}
            for wk in suite.ETSEVO_WINDOWS
        },
        "min_obs": {1: 0.4, 5: 1.1},
        "min_mod": {1: 0.3, 5: 1.0},
        "min_err": {1: -0.1, 5: -0.1},
        "min_mae": {1: 0.1, 5: 0.1},
    }
    fake_tasks = [
        {"arm": "sevo", "t_eval_end": 600.0, "first_pressor_s": None, "meds": []},
        {"arm": "tiva", "t_eval_end": 600.0, "first_pressor_s": None, "meds": []},
    ]

    def _fake_collect(**_kw: Any) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
        return fake_tasks, {}, {}, {}

    def _fake_eval(payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if payload["arm"] == "sevo":
            return {
                "meta": sevo_meta,
                "etsevo": {
                    **sevo_meta,
                    "et_modes": {"coupled": et_mode, "coupled_interp": et_mode},
                    "etco2": {"bias": 0.5, "mae": 1.5, "minutes": {3: {"obs": 38.0, "mod": 38.5}}},
                },
            }
        return {"meta": tiva_meta}

    monkeypatch.setattr(suite, "collect_induction_tasks", _fake_collect)
    monkeypatch.setattr(suite, "evaluate_case", _fake_eval)

    et_out = tmp_path / "induction_etsevo_and_cohorts.json"

    # 1. --defer-external-cohorts succeeds with neither mover_sevo_uptake.json nor vitaldb_tiva.json present.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_mover_induction_suite.py",
            "--analyses",
            "etsevo",
            "--workers",
            "1",
            "--etsevo-output",
            str(et_out),
            "--defer-external-cohorts",
        ],
    )
    suite.main()
    deferred = json.loads(et_out.read_text(encoding="utf-8"))
    assert deferred["external_cohorts_pending"] is True
    assert deferred["cohorts"]["mover_sevo_combined"]["n"] == 1
    assert deferred["cohorts"]["mover_tiva"]["n"] == 1
    assert "mover_sevo_uptake" not in deferred["cohorts"]
    assert "vitaldb_tiva_induction" not in deferred["cohorts"]
    assert "vitaldb_tiva_open_supine" not in deferred["cohorts"]

    # 2. Populate external result JSONs, then run --merge-external-cohorts without re-simulating.
    (fake_repo / "validation" / "mover" / "results" / "mover_sevo_uptake.json").write_text(
        json.dumps(
            {
                "cohort_summary": {
                    "n": 140,
                    "age_med_iqr": [56.0, 42.0, 67.2],
                    "female_pct": 50.7,
                    "bmi_med_iqr": [30.0, 25.1, 33.6],
                    "asa_1_2_n": 63,
                    "asa_3_plus_n": 77,
                },
                "groups": {"All patients": {"n": 140}},
            }
        ),
        encoding="utf-8",
    )
    (fake_repo / "validation" / "vitaldb" / "results" / "vitaldb_tiva.json").write_text(
        json.dumps(
            {
                "cohort_summary": {
                    "vitaldb_tiva_induction": {"n": 945, "age_med_iqr": [58.0, 47.0, 66.0]},
                    "vitaldb_tiva_open_supine": {"n": 167, "age_med_iqr": [55.0, 44.0, 61.5]},
                },
                "rows": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_mover_induction_suite.py",
            "--merge-external-cohorts",
            "--etsevo-output",
            str(et_out),
        ],
    )
    suite.main()
    merged = json.loads(et_out.read_text(encoding="utf-8"))
    assert "external_cohorts_pending" not in merged
    assert merged["cohorts"]["mover_sevo_combined"]["n"] == 1
    assert merged["cohorts"]["mover_tiva"]["n"] == 1
    assert merged["cohorts"]["mover_sevo_uptake"]["n"] == 140
    assert merged["cohorts"]["mover_sevo_uptake"]["expected_n"] == 140
    assert merged["cohorts"]["vitaldb_tiva_induction"]["n"] == 945
    assert merged["cohorts"]["vitaldb_tiva_open_supine"]["n"] == 167

    # 3. Mutually exclusive CLI flags fail cleanly.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_mover_induction_suite.py",
            "--defer-external-cohorts",
            "--merge-external-cohorts",
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        suite.main()
    assert excinfo.value.code == 2
