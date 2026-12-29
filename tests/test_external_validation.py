"""Unit tests for external validation parsers, cross-simulator adapters, VitalDB/MOVER helpers, and calibration sensitivity/GN tooling."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np
import pytest

from anasim.core.state import SimulationConfig
from validation.comparison.adapters import (
    ARES_SRC,
    PAS_SRC,
    SU_2023_HEMO_OVERRIDES,
    PatientSpec,
    replay_bis_anasim,
    replay_bis_ares,
    replay_bis_pas,
    replay_hemo_anasim,
    replay_hemo_ares,
    replay_hemo_pas,
    varvel_case_metrics,
)
from validation.dose_i.dose_i_data import (
    _parse_bool,
    _parse_float,
    _parse_int,
    mean_ci,
    median_iqr,
    patient_from_dose_i,
)
from validation.dose_i.dose_i_data import (
    demographics_in_domain as dose_i_demographics_in_domain,
)
from validation.dose_i.dose_i_sedation import (
    _binary_auroc,
    _extract_endoscopy_intervals,
    _in_intervals,
)
from validation.mover.mover_data import (
    build_induction_vent_schedule,
    causal_hold,
    classify_approach,
    classify_medication,
    f_to_c,
    infer_telemetry_intubation_s,
    oz_to_kg,
    parse_bp_pair,
    parse_height_cm,
    patient_from_mover,
)
from validation.mover.mover_data import (
    demographics_in_domain as mover_demographics_in_domain,
)
from validation.mover.mover_induction import (
    apply_induction_vent_step,
    inspired_sevo_grid,
)
from validation.mover.mover_sevo_uptake import _simulate_sevo_case

_HAS_EXTERNAL_SIMULATORS = (
    (PAS_SRC / "python_anesthesia_simulator").is_dir()
    and (ARES_SRC / "AReS").is_dir()
    and importlib.util.find_spec("casadi") is not None
    and importlib.util.find_spec("control") is not None
    and importlib.util.find_spec("scipy") is not None
)

requires_external_simulators = pytest.mark.skipif(
    not _HAS_EXTERNAL_SIMULATORS,
    reason="Requires cloned PAS/AReS sources and validation/comparison/.venv dependencies",
)


# DOSE-I validation helpers ----------------------------------------------------


def test_dose_i_scalar_parsers_and_domain_bounds():
    assert _parse_bool("True") is True
    assert _parse_bool(" true ") is True
    assert _parse_bool("False") is False
    assert _parse_bool(None) is False

    assert _parse_float("42.5") == pytest.approx(42.5)
    assert _parse_float("  ") is None
    assert _parse_float("nan") is None
    assert _parse_float("inf") is None
    assert _parse_float("abc") is None

    assert _parse_int("3.6") == 4
    assert _parse_int(None) is None

    assert dose_i_demographics_in_domain(55.0, 75.0, 175.0)
    assert not dose_i_demographics_in_domain(17.0, 70.0, 170.0)
    assert not dose_i_demographics_in_domain(86.0, 70.0, 170.0)
    assert not dose_i_demographics_in_domain(50.0, 45.0, 170.0)
    assert not dose_i_demographics_in_domain(50.0, 50.0, 190.0)  # BMI < 18


def test_dose_i_patient_constructor_and_summary_stats():
    pat = patient_from_dose_i(
        {"age": 64.0, "weight_kg": 78.0, "height_cm": 172.0, "sex": "Female"},
        baseline_map=96.0,
        baseline_hr=74.0,
        baseline_rr=15.0,
        position="left_lateral",
    )
    assert pat.age == pytest.approx(64.0)
    assert pat.sex == "female"
    assert pat.baseline_map == pytest.approx(96.0)
    assert pat.baseline_hr == pytest.approx(74.0)
    assert pat.baseline_rr == pytest.approx(15.0)
    assert pat.position == "left_lateral"

    m, lo, hi = mean_ci([1.0, 2.0, 3.0, float("nan")], n_boot=200, seed=1)
    assert m == pytest.approx(2.0)
    assert lo < m < hi
    assert math.isnan(mean_ci([])[0])

    med, q25, q75 = median_iqr([10.0, 20.0, 30.0, 40.0])
    assert med == pytest.approx(25.0)
    assert q25 == pytest.approx(17.5)
    assert q75 == pytest.approx(32.5)


def test_dose_i_endoscopy_intervals_and_binary_auroc():
    # Out-of-order events, repeated start, and an unclosed trailing interval clipped to t_end.
    events = [(300.0, 0.0), (120.0, 1.0), (150.0, 1.0), (500.0, 1.0)]
    intervals = _extract_endoscopy_intervals(events, t_end=700.0)
    assert intervals == [(120.0, 300.0), (500.0, 700.0)]

    times = np.array([60.0, 120.0, 200.0, 400.0, 550.0, 701.0])
    assert _in_intervals(times, intervals).tolist() == [False, True, True, False, True, False]

    # Exact rank-based AUROC including ties and single-class guard.
    assert _binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert _binary_auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert _binary_auroc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert math.isnan(_binary_auroc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.8])))


# MOVER validation helpers -----------------------------------------------------


def test_mover_unit_and_bp_parsers():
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


def test_mover_medication_and_approach_classification():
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
    # Local anesthetic + epinephrine infiltration mixtures must be excluded.
    assert classify_medication("LIDOCAINE-EPINEPHRINE 1 %-1:100000 IJ SOLN", "mL", "Given", 10.0) is None
    assert classify_medication("PROPOFOL 200 MG/20ML IV EMUL", "mg", "Canceled Entry", 150.0) is None

    assert classify_approach("NEPHRECTOMY, PARTIAL, ROBOT-ASSISTED, LAPAROSCOPIC") == "Laparoscopic or robotic"
    assert classify_approach("GASTRECTOMY, SLEEVE, LAPAROSCOPIC") == "Laparoscopic or robotic"
    assert classify_approach("EGD (ESOPHAGOGASTRODUODENOSCOPY)") == "Endoscopic/other"
    assert classify_approach("ORIF, FRACTURE, RADIUS") == "Open"


def test_mover_patient_construction_and_domain():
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


def test_mover_sevo_timing_sensitivity_preserves_gaps_and_sample_times():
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
def test_mover_causal_sevo_hold_and_vent_schedule():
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


def test_mover_bag_mask_pause_opens_apl_valve(engine_factory):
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
    state = {"intubated": False, "bag_key": (False, 0.0, 0.0), "vent_key": None, "fgf_key": None}
    apply_induction_vent_step(eng, sched, 0, 60.0, 180.0, state)
    assert eng.bag_mask_active and eng.airway_crisis.two_hand_mask and eng.apl_cmh2o == pytest.approx(20.0)
    apply_induction_vent_step(eng, sched, 1, 120.0, 180.0, state)
    assert not eng.bag_mask_active
    assert not eng.airway_crisis.two_hand_mask
    assert eng.apl_cmh2o == pytest.approx(0.0)


def test_mover_sevo_uptake_integrates_pre_onset_ramp():
    """Replaying a 1-min MOVER sevoflurane case integrates the adjacent pre-t_on ramp rather than starting at zero."""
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
    # Without the pre-onset 0% sample at t=0, prediction starts at 0% at t_on=60 s and sits lower during uptake.
    res_truncated = _simulate_sevo_case({**payload, "t_s": t_s[1:].tolist(), "fi_pct": fi_pct[1:].tolist(), "et_pct": et_pct[1:].tolist()})
    assert res_with_prev is not None and res_truncated is not None
    assert res_with_prev["uptake_bias"] > res_truncated["uptake_bias"] + 0.03


# Cross-simulator comparison adapters ------------------------------------------


@requires_external_simulators
def test_sex_encoding_female_has_higher_eleveld_propofol_clearance_in_all_simulators():
    """Verify sex encoding is consistent across AnaSim, PAS (1=M,0=F), and AReS (0=M,1=F).

    In Eleveld 2018 propofol PK, CL_ref is 2.10 L/min for females vs 1.79 L/min for males,
    so an identical infusion gives a higher BIS (lower concentration) in females than males.
    """
    male = PatientSpec(age=40.0, height_cm=170.0, weight_kg=70.0, sex="male")
    female = PatientSpec(age=40.0, height_cm=170.0, weight_kg=70.0, sex="female")
    u_prop = np.full(1800, 0.15)  # 9 mg/min -> 0.15 mg/s

    bis_ana_m = replay_bis_anasim(male, 1.0, u_prop)[-1]
    bis_ana_f = replay_bis_anasim(female, 1.0, u_prop)[-1]
    assert bis_ana_f > bis_ana_m + 1.5

    bis_pas_m = replay_bis_pas(male, 1.0, u_prop, model_bis="Eleveld")[-1]
    bis_pas_f = replay_bis_pas(female, 1.0, u_prop, model_bis="Eleveld")[-1]
    assert bis_pas_f > bis_pas_m + 1.5

    bis_ares_m = replay_bis_ares(male, 1.0, u_prop, interaction_name="NO_INTERACTION", mode="exact_1s")[-1]
    bis_ares_f = replay_bis_ares(female, 1.0, u_prop, interaction_name="NO_INTERACTION", mode="exact_1s")[-1]
    assert bis_ares_f > bis_ares_m + 1.5

    # All three Eleveld BIS predictions at steady state (30 min) should agree closely (< 4 BIS).
    assert abs(bis_ana_m - bis_pas_m) < 2.0
    assert abs(bis_ana_m - bis_ares_m) < 4.0
    assert abs(bis_pas_m - bis_ares_m) < 4.0


@requires_external_simulators
def test_zero_drug_baseline_stability_and_ares_drift_check():
    """AnaSim, AnaSim(Su), PAS(Su), PAS(VitalDB), and AReS(corrected) hold baseline MAP/HR flat."""
    spec = PatientSpec(age=50.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=110.0, baseline_hr=80.0)
    z = np.zeros(180, dtype=float)

    ana_cal = replay_hemo_anasim(spec, z, z, vent_start_s=None, maintenance_fluid_ml_hr=0.0)
    ana_su = replay_hemo_anasim(
        spec, z, z, hemo_overrides=SU_2023_HEMO_OVERRIDES, vent_start_s=None, maintenance_fluid_ml_hr=0.0,
    )
    pas_su = replay_hemo_pas(spec, z, z, hemo_model="Su")
    pas_vdb = replay_hemo_pas(spec, z, z, hemo_model="VitalDB")
    ares_corr = replay_hemo_ares(spec, z, z, mode="corrected")

    for name, res in (
        ("AnaSim", ana_cal),
        ("AnaSim-Su", ana_su),
        ("PAS-Su", pas_su),
        ("PAS-VitalDB", pas_vdb),
        ("AReS-corrected", ares_corr),
    ):
        assert abs(res["map"][-1] - 110.0) < 1.5, f"{name} MAP drifted to {res['map'][-1]}"
        assert abs(res["hr"][-1] - 80.0) < 1.5, f"{name} HR drifted to {res['hr'][-1]}"


@requires_external_simulators
def test_propofol_remifentanil_induction_direction_across_all_simulators():
    """A ventilated TIVA induction lowers MAP while keeping HR plausible in all simulators."""
    spec = PatientSpec(age=45.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    u_p = np.zeros(300)
    u_p[:20] = 2.0 * 75.0 / 20.0
    u_p[20:] = 6.0 * 75.0 / 3600.0
    u_r = np.full(300, 0.15 * 75.0 / 60.0)

    ana = replay_hemo_anasim(spec, u_p, u_r, vent_start_s=60.0)
    ana_su = replay_hemo_anasim(spec, u_p, u_r, hemo_overrides=SU_2023_HEMO_OVERRIDES, vent_start_s=60.0)
    pas_su = replay_hemo_pas(spec, u_p, u_r, hemo_model="Su")
    pas_vdb = replay_hemo_pas(spec, u_p, u_r, hemo_model="VitalDB")
    ares_ship = replay_hemo_ares(spec, u_p, u_r, mode="as_shipped")
    ares_corr = replay_hemo_ares(spec, u_p, u_r, mode="corrected")

    for name, res in (
        ("AnaSim", ana),
        ("AnaSim-Su", ana_su),
        ("PAS-Su", pas_su),
        ("PAS-VitalDB", pas_vdb),
        ("AReS-shipped", ares_ship),
        ("AReS-corrected", ares_corr),
    ):
        assert 45.0 < res["map"][-1] < 85.0, f"{name} unexpected MAP@300s={res['map'][-1]}"
        assert 40.0 < res["hr"][-1] < 85.0, f"{name} unexpected HR@300s={res['hr'][-1]}"


def test_varvel_metrics_known_values():
    """Verify Varvel MDPE, MDAPE, Wobble, and Divergence against exact analytical values."""
    t = np.array([0.0, 1800.0, 3600.0])  # 0, 0.5, 1.0 hr
    pred = np.array([50.0, 50.0, 50.0])
    # PE = 100*(meas - pred)/pred = [+10%, +20%, +30%] -> MDPE=20, MDAPE=20, Wobble=10, Div=+20%/h
    meas = np.array([55.0, 60.0, 65.0])
    m = varvel_case_metrics(t, pred, meas)
    assert m["bias"] == pytest.approx(-10.0)
    assert m["mae"] == pytest.approx(10.0)
    assert m["mdpe"] == pytest.approx(20.0)
    assert m["mdape"] == pytest.approx(20.0)
    assert m["wobble"] == pytest.approx(10.0)
    assert m["divergence"] == pytest.approx(20.0)


@requires_external_simulators
def test_ares_intubation_and_incision_stimuli_modes():
    """Verify AReS intubation + incision disturbance scheduling raises MAP/HR above unstimulated baseline."""
    spec = PatientSpec(age=50.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    u_p = np.full(1200, 0.12)
    u_r = np.full(1200, 0.10)
    for mode in ("as_shipped", "corrected"):
        base = replay_hemo_ares(spec, u_p, u_r, mode=mode, t_s=5)
        res = replay_hemo_ares(spec, u_p, u_r, intub_s=240.0, surgery_start_s=600.0, mode=mode, t_s=5)
        assert len(res["map"]) == 1200
        assert np.all(np.isfinite(res["map"]))
        assert np.all(np.isfinite(res["hr"]))
        assert float(np.max(res["map"][240:360] - base["map"][240:360])) > 1.0
        assert float(np.max(res["map"][600:720] - base["map"][600:720])) > 1.0
        assert 40.0 < res["map"][-1] < 130.0


# Barcelona ICU validation helpers ---------------------------------------------


def test_barcelona_vital_stream_parser_and_cache(tmp_path):
    """Multi-member gzip .vital parsing extracts respiratory tracks and round-trips through .npz cache."""
    import gzip
    import struct

    from validation.barcelona.barcelona_data import (
        PKT_REC,
        PKT_TRKINFO,
        RECTYPE_NUM,
        RECTYPE_WAV,
        VitalStreamParser,
        load_cached_session,
        save_cached_session,
    )

    fmt_float = 1
    fmt_short = 5

    def _cstr(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<I", len(raw)) + raw

    def _pkt(ptype: int, payload: bytes) -> bytes:
        return struct.pack("<BI", ptype, len(payload)) + payload

    def _trkinfo(
        tid: int, rectype: int, fmt: int, name: str, unit: str, srate: float, gain: float = 1.0, offset: float = 0.0,
    ) -> bytes:
        body = (
            struct.pack("<HBB", tid, rectype, fmt)
            + _cstr(name)
            + _cstr(unit)
            + struct.pack("<ffIfddBI", 0.0, 100.0, 0, srate, float(gain), float(offset), 0, 0)
        )
        return _pkt(PKT_TRKINFO, body)

    def _wav_rec(tid: int, dt_start: float, fmt: int, vals) -> bytes:
        arr_b = np.asarray(vals, dtype="<f4" if fmt == fmt_float else "<i2").tobytes()
        body = struct.pack("<HdHI", 10, dt_start, tid, len(vals)) + arr_b
        return _pkt(PKT_REC, body)

    def _num_rec(tid: int, dt_t: float, val: float) -> bytes:
        body = struct.pack("<HdHf", 10, dt_t, tid, val)
        return _pkt(PKT_REC, body)

    file_hdr = b"VITA" + struct.pack("<IH", 3, 10) + (b"\x00" * 10)
    p1 = (
        file_hdr
        + _trkinfo(1, RECTYPE_WAV, fmt_float, "AWP_WAV", "cmH2O", 125.0)
        + _trkinfo(2, RECTYPE_WAV, fmt_short, "FLOW_WAV", "L/min", 125.0, gain=0.1, offset=-5.0)
        + _trkinfo(3, RECTYPE_WAV, fmt_float, "ECG_II", "mV", 500.0)  # Ignored non-target high-rate track
        + _trkinfo(4, RECTYPE_NUM, fmt_float, "PEEP_CMH2O", "cmH2O", 0.0)
        + _wav_rec(1, 1000.0, fmt_float, [5.0, 12.5, 18.0, 5.2])
    )
    p2 = (
        _wav_rec(2, 1000.0, fmt_short, [50, 350, -250, 50])  # -> [0.0, 30.0, -30.0, 0.0] L/min
        + _wav_rec(3, 1000.0, fmt_float, np.zeros(200, dtype=np.float32))
        + _num_rec(4, 1000.0, 5.0)
    )
    gz_stream = gzip.compress(p1) + gzip.compress(p2)

    parser = VitalStreamParser()
    for off in range(0, len(gz_stream), 37):
        assert parser.feed(gz_stream[off : off + 37])
    parsed = parser.finalize_session()
    assert set(parsed["waveforms"]) == {"AWP_WAV", "FLOW_WAV"}
    np.testing.assert_allclose(parsed["waveforms"]["AWP_WAV"]["values"], [5.0, 12.5, 18.0, 5.2], atol=1e-5)
    np.testing.assert_allclose(parsed["waveforms"]["FLOW_WAV"]["values"], [0.0, 30.0, -30.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(parsed["numerics"]["PEEP_CMH2O"]["v"], [5.0], atol=1e-5)

    npz_file = save_cached_session("vitals/00/sess.vital", parsed, cache_dir=tmp_path)
    reloaded = load_cached_session(npz_file)
    assert reloaded["rel_path"] == "vitals/00/sess.vital"
    np.testing.assert_allclose(reloaded["waveforms"]["FLOW_WAV"]["values"], [0.0, 30.0, -30.0, 0.0], atol=1e-5)


def test_barcelona_five_slice_expiratory_time_constants():
    """Guttmann 1995 5-slice tauE recovers linear RC, Rohrer nonlinearity, and ignores trailing pauses."""
    from validation.barcelona.barcelona_ventilation import (
        compute_expiratory_time_constants,
    )

    dt = 1.0 / 125.0
    t = np.arange(0.0, 3.0, dt)
    tau_true = 0.50
    q_exp_lin = -(1.0 * np.exp(-t / tau_true))  # L/s (negative = expiration)
    m_lin = compute_expiratory_time_constants(q_exp_lin, dt)
    for k in range(1, 6):
        assert m_lin[f"tau_e_s{k}_ms"] == pytest.approx(500.0, rel=0.02)
    assert m_lin["tau_e_s5_s1_ratio"] == pytest.approx(1.0, abs=0.02)

    # Nonlinear Rohrer quadratic resistance slows early high-flow Slice 1 relative to late low-flow Slice 5.
    v = 0.55
    c_l, r_l, k2_l = 0.05, 8.0, 4.0
    q_rohrer = []
    for _ in t:
        recoil = v / c_l
        q = 2.0 * recoil / (r_l + math.sqrt(r_l * r_l + 4.0 * k2_l * recoil)) if recoil > 0.0 else 0.0
        q_rohrer.append(-q)
        v = max(0.0, v - q * dt)
    m_nl = compute_expiratory_time_constants(np.asarray(q_rohrer), dt)
    assert m_nl["tau_e_s1_ms"] > m_nl["tau_e_s5_ms"] + 40.0
    assert m_nl["tau_e_s5_s1_ratio"] < 0.90

    # Trailing zero-flow pause samples must not distort Slice 5 tauE or inflate R^2.
    q_with_pause = np.concatenate([q_exp_lin, np.zeros(80)])
    m_pause = compute_expiratory_time_constants(q_with_pause, dt)
    for k in range(1, 6):
        assert m_pause[f"tau_e_s{k}_ms"] == pytest.approx(500.0, rel=0.02)


def test_barcelona_capnogram_metrics_and_screen_session_guard(tmp_path):
    """_capnogram_metrics recovers analytical slope/rise/fall across phase shifts, and screen_session handles unequal lengths."""
    from validation.barcelona.barcelona_data import save_cached_session
    from validation.barcelona.barcelona_ventilation import (
        _capnogram_metrics,
        screen_session,
    )

    dt = 1.0 / 125.0
    n_b = 375  # 3.0 s breath at 125 Hz
    tb = np.arange(n_b) * dt
    co2_b = np.full(n_b, 12.0)
    # 0.20 s linear rise, 1.80 s linear Phase III (+4%/s of 40-unit amplitude = +1.6/s), 0.10 s fall
    rise_m = (tb >= 0.50) & (tb < 0.70)
    plat_m = (tb >= 0.70) & (tb < 2.50)
    fall_m = (tb >= 2.50) & (tb < 2.60)
    co2_b[rise_m] = 12.0 + 38.0 * (tb[rise_m] - 0.50) / 0.20
    co2_b[plat_m] = 50.0 + 1.6 * (tb[plat_m] - 0.70)
    co2_b[fall_m] = (50.0 + 1.6 * 1.80) * (1.0 - (tb[fall_m] - 2.50) / 0.10) + 12.0 * ((tb[fall_m] - 2.50) / 0.10)
    base_m = _capnogram_metrics(co2_b, dt)
    assert base_m is not None
    assert base_m["slope_pct_s"] == pytest.approx(4.0, abs=0.2)
    assert base_m["rise_s"] == pytest.approx(0.17, abs=0.04)
    assert base_m["fall_s"] == pytest.approx(0.08, abs=0.03)
    for shift in (0, 60, 175, 290):
        rot_m = _capnogram_metrics(np.roll(co2_b, shift), dt)
        assert rot_m is not None
        assert rot_m["slope_pct_s"] == pytest.approx(base_m["slope_pct_s"], abs=0.05)
        assert rot_m["rise_s"] == pytest.approx(base_m["rise_s"], abs=0.01)
        assert rot_m["fall_s"] == pytest.approx(base_m["fall_s"], abs=0.01)

    # screen_session must not crash if AWP_WAV and FLOW_WAV have unequal lengths.
    unequal_parsed = {
        "t_origin_unix": 0.0,
        "tzbias_min": 0,
        "all_tracks": [],
        "numerics": {},
        "strings": {},
        "waveforms": {
            "AWP_WAV": {
                "name": "AWP_WAV", "full_name": "AWP_WAV", "unit": "cmH2O", "srate": 125.0,
                "block_dt": np.array([1000.0]), "block_len": np.array([200], dtype=np.int64),
                "values": np.full(200, 10.0, dtype=np.float32),
            },
            "FLOW_WAV": {
                "name": "FLOW_WAV", "full_name": "FLOW_WAV", "unit": "L/min", "srate": 125.0,
                "block_dt": np.array([1000.0]), "block_len": np.array([150], dtype=np.int64),
                "values": np.full(150, 0.0, dtype=np.float32),
            },
        },
    }
    unequal_npz = save_cached_session("vitals/00/unequal.vital", unequal_parsed, cache_dir=tmp_path)
    screened = screen_session(unequal_npz)
    assert screened["category"] == "disconnected_or_short"


def test_iiv_vpc_replicate_sharding_exact_equivalence():
    """Sharded IIV VPC execution matches single-case execution bit-for-bit across seeds and residual noise."""
    from validation.comparison import iiv_vpc

    assert iiv_vpc._shard_batch_size(600, 1) == 1
    assert iiv_vpc._shard_batch_size(600, 20) == 20
    assert iiv_vpc._shard_batch_size(600, 40, target_steps=12_000, max_batch=25) == 20
    assert iiv_vpc._shard_batch_size(100, 40, target_steps=12_000, max_batch=25) == 25
    assert iiv_vpc._shard_batch_size(20_000, 10, target_steps=12_000) == 1

    grid = np.arange(0.0, 100.0, 1.0)
    assert iiv_vpc._trim_grid_len(grid, 60.0) == 61
    assert iiv_vpc._trim_grid_len(grid, 60.4) == 62
    assert iiv_vpc._trim_grid_len(grid, 500.0) == 100

    payload = {
        "row": {
            "log_id": "synthetic_tiva_1",
            "age": 52.0,
            "weight_kg": 76.0,
            "height_cm": 173.0,
            "sex": "female",
            "dm": 0,
            "preop_hb": 13.0,
            "preop_cr": 0.85,
            "preop_glucose": 98.0,
        },
        "meds": [
            {"t_s": 0.0, "drug": "propofol", "kind": "bolus", "val": 140.0, "unit": "mg"},
            {"t_s": 0.0, "drug": "propofol", "kind": "infusion", "val": 100.0, "unit": "mcg/kg/min"},
            {"t_s": 0.0, "drug": "remifentanil", "kind": "infusion", "val": 0.15, "unit": "mcg/kg/min"},
        ],
        "bp_t": [60.0, 125.0],
        "bp_map": [88.0, 79.0],
        "is_aline": False,
        "t_intub_s": 90.0,
        "t_eval_end": 130.0,
        "first_pressor_s": None,
        "baseline_map": 95.0,
        "baseline_hr": 72.0,
    }

    prev_sd = iiv_vpc.RESIDUAL_SD
    try:
        iiv_vpc._set_residual_sd(8.5)
        n_reps = 2
        unsharded = iiv_vpc._eval_mover_vpc_case((payload, n_reps, True))
        assert unsharded is not None

        prep = iiv_vpc._prepare_mover_vpc_case(payload)
        assert prep is not None
        reps: list[dict[str, float]] = [{} for _ in range(n_reps)]
        reps_nn: list[dict[str, float]] = [{} for _ in range(n_reps)]
        for rep_start, rep_end in ((0, 1), (1, 2)):
            _, got_start, chunk, chunk_nn = iiv_vpc._run_mover_rep_shard((0, prep, rep_start, rep_end, True))
            assert got_start == rep_start
            reps[rep_start:rep_end] = chunk
            reps_nn[rep_start:rep_end] = chunk_nn

        assert prep["obs"] == unsharded["obs"]
        assert prep["typ"] == unsharded["typ"]
        assert reps == unsharded["reps"]
        assert reps_nn == unsharded["reps_no_noise"]
        assert reps != reps_nn
    finally:
        iiv_vpc._set_residual_sd(prev_sd)


@pytest.mark.invariant
def test_override_context_prevents_worker_contamination():
    """Unconditional override reset prevents stale worker overrides from leaking into default replays."""
    import numpy as np

    from validation.comparison.adapters import PatientSpec, replay_hemo_anasim
    from validation.vitaldb.vitaldb_replay import apply_hemo_override

    spec = PatientSpec(age=40.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=75.0)
    u_prop = np.zeros(181, dtype=float)
    u_prop[:30] = 2.0 * 75.0 / 30.0
    u_remi = np.zeros(181, dtype=float)

    clean = replay_hemo_anasim(spec, u_prop, u_remi, hemo_overrides=None, concomitant_opioids=False)
    # Simulate a dirty worker left with a strong override before a default (None) replay.
    apply_hemo_override({"prop_symp_hr_emax": -0.15})
    try:
        overridden = replay_hemo_anasim(spec, u_prop, u_remi, hemo_overrides={"prop_symp_hr_emax": -0.15}, concomitant_opioids=False)
        assert float(overridden["hr"][-1]) < float(clean["hr"][-1]) - 3.0
        apply_hemo_override({"prop_symp_hr_emax": -0.15})
        after_dirty = replay_hemo_anasim(spec, u_prop, u_remi, hemo_overrides=None, concomitant_opioids=False)
        assert float(after_dirty["hr"][-1]) == pytest.approx(float(clean["hr"][-1]), abs=1e-9)
        # Invalid override mid-context must not leak partial module globals or stale init hooks.
        from anasim.patient.pd import anesthesia as anesthesia_pd
        from validation.vitaldb.vitaldb_replay import hemo_override_context
        orig_c50 = float(anesthesia_pd.CV_OPIOID_HR_C50)
        with pytest.raises(ValueError, match="Unknown hemodynamic override key"):
            with hemo_override_context({"_cv_opioid_hr_c50": 99.0, "nonexistent_override_key": 1.0}):
                pass
        assert float(anesthesia_pd.CV_OPIOID_HR_C50) == pytest.approx(orig_c50)
        # Nested hemo_override_context restores outer override rather than wiping to defaults.
        with hemo_override_context({"_cv_opioid_hr_c50": 3.5}):
            with hemo_override_context(None):
                assert float(anesthesia_pd.CV_OPIOID_HR_C50) == pytest.approx(orig_c50)
            assert float(anesthesia_pd.CV_OPIOID_HR_C50) == pytest.approx(3.5)
        assert float(anesthesia_pd.CV_OPIOID_HR_C50) == pytest.approx(orig_c50)
    finally:
        apply_hemo_override(None)
    from validation.vitaldb import vitaldb_replay as vr_mod
    assert vr_mod._ACTIVE_HEMO_OVERRIDE is None
    # Entering/exiting a default context after reset must NOT resurrect any prior override.
    with hemo_override_context(None):
        pass
    assert vr_mod._ACTIVE_HEMO_OVERRIDE is None
    after_reset = replay_hemo_anasim(spec, u_prop, u_remi, hemo_overrides=None, concomitant_opioids=False)
    assert float(after_reset["hr"][-1]) == pytest.approx(float(clean["hr"][-1]), abs=1e-9)


@pytest.mark.invariant
def test_shared_guardrails_fail_closed_and_objective_residuals_match(monkeypatch):
    """Shared guardrail evaluators reject NaN/incomplete HR panels, fingerprints catch protocol edits, and residuals match J."""
    from dataclasses import replace as dc_replace

    import numpy as np

    from validation.calibration import sensitivity as sens
    from validation.calibration.literature_runner import (
        PROP_ONLY_HR_BENCHMARKS,
        build_tiva_arms,
        summarize_prop_only_hr,
    )
    from validation.calibration.target_suite import (
        TAU_V,
        evaluate_sevo_guardrails,
        evaluate_tiva_guardrails,
    )

    good_tiva: dict[str, Any] = {
        "overall_map": [0.5, 0.4],
        "untreated_map": [-1.2, 0.5],
        "subgroups": {"age_ge_70": [0.8, 0.6], "hypertensive": [-1.0, 0.6]},
        "period_map": {"1-2 min": [0.4, 0.5], "2-5 min": [-0.5, 0.5], "5-10 min": [0.6, 0.5], "from 10 min": [-0.3, 0.5]},
        "open_supine_maint_map": [0.8, 0.7],
        "open_supine_surg_rise_err": [-0.9, 0.8],
        "hr_3_10m_median": [-0.5, 0.4],
        "hr_3_10m_peak30s": [-7.5, 0.7],
        "hr_pre_intub": [0.9, 0.6],
    }
    good_sevo: dict[str, Any] = {
        "induction_map": [-0.8, 0.6],
        "untreated_induction_map": [-1.5, 0.7],
        "ext_maint_all_map": [0.9, 0.8],
        "hr_pre_intub": [1.2, 0.8],
    }
    full_hr_rows = [
        {"arm_id": aid, "study": aid.split("_")[0], "hr_delta_bpm": obs + 0.4}
        for aid, (obs, _) in PROP_ONLY_HR_BENCHMARKS.items()
    ]
    good_hr = summarize_prop_only_hr(full_hr_rows)
    assert good_hr["complete"] is True

    ok_t, _ = evaluate_tiva_guardrails(
        good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=good_hr, sevo_ind_m=good_sevo, baseline_peak_30s_hr=-7.7,
    )
    assert ok_t
    ok_s, _ = evaluate_sevo_guardrails(good_sevo, lit_max_abs_z=1.9)
    assert ok_s

    # NaN in any subgroup, missing/incomplete HR panel, or non-finite HR MAE fails closed.
    bad_nan = {**good_tiva, "subgroups": {"age_ge_70": [0.8, 0.6], "hypertensive": [float("nan"), 0.6]}}
    assert not evaluate_tiva_guardrails(bad_nan, lit_max_abs_z=2.4, prop_only_hr_summary=good_hr)[0]
    assert not evaluate_tiva_guardrails(good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=None)[0]
    partial_hr = summarize_prop_only_hr(full_hr_rows[:-1])
    assert partial_hr["complete"] is False
    assert not evaluate_tiva_guardrails(good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=partial_hr)[0]
    nan_mae_hr = {**good_hr, "weighted_hr_mae_bpm": float("nan")}
    assert not evaluate_tiva_guardrails(good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=nan_mae_hr)[0]

    # Sensitivity fingerprint detects delivery-trace or eval-window mutations in any TIVA arm.
    fp_orig = sens.compute_sensitivity_fingerprint(None, [], [])
    orig_arms = build_tiva_arms()
    mut_arms = list(orig_arms)
    idx_sj = next(i for i, a in enumerate(mut_arms) if a.arm_id == "sjoen_2023_high")
    mut_arms[idx_sj] = dc_replace(mut_arms[idx_sj], u_remi=np.zeros_like(mut_arms[idx_sj].u_remi))
    monkeypatch.setattr(sens, "build_tiva_arms", lambda *a, **kw: mut_arms)
    fp_mut = sens.compute_sensitivity_fingerprint(None, [], [])
    assert fp_mut != fp_orig
    monkeypatch.undo()
    # Hard symmetric untreated MAP bounds, sevo NaN fail-closed, & peak-30s HR non-regression.
    assert not evaluate_tiva_guardrails({**good_tiva, "untreated_map": [-2.05, 0.5]}, lit_max_abs_z=2.4, prop_only_hr_summary=good_hr)[0]
    assert not evaluate_tiva_guardrails({**good_tiva, "hr_3_10m_peak30s": [-8.3, 0.7]}, lit_max_abs_z=2.4, prop_only_hr_summary=good_hr, baseline_peak_30s_hr=-7.7)[0]
    assert not evaluate_sevo_guardrails({**good_sevo, "untreated_induction_map": [-2.6, 0.7]}, lit_max_abs_z=1.9)[0]
    assert not evaluate_sevo_guardrails({**good_sevo, "induction_map": [float("nan"), 0.6]}, lit_max_abs_z=1.9)[0]

    # Objective residuals reproduce J_TIVA and J_sevo = J_lit + J_vdb exactly.
    lit_rows = {
        "a1": {"model_pct": -15.0, "obs_pct": -20.0, "se_pct": 2.0, "weight": 0.5},
        "a2": {"model_pct": -22.0, "obs_pct": -20.0, "se_pct": 4.0, "weight": 1.0},
    }
    res_t = {"lit_rows": lit_rows, "tiva_vdb": good_tiva}
    r_vec = sens._tiva_objective_residuals(res_t)
    expected_j_lit = sum(
        v["weight"] * ((v["model_pct"] - v["obs_pct"]) ** 2) / (v["se_pct"] ** 2 + 3.0**2)
        for v in lit_rows.values()
    )
    expected_j_vdb = sum(
        (val**2) / (se**2 + TAU_V**2)
        for val, se in [
            *good_tiva["period_map"].values(),
            good_tiva["hr_3_10m_median"],
            good_tiva["open_supine_maint_map"],
            good_tiva["open_supine_surg_rise_err"],
        ]
    )
    assert sum(v**2 for v in r_vec.values()) == pytest.approx(expected_j_lit + expected_j_vdb, abs=1e-10)

    r_sevo = sens._sevo_objective_residuals({"lit_rows": lit_rows, "sevo_vdb": good_sevo})
    expected_j_sevo_vdb = sum(
        (val**2) / (se**2 + TAU_V**2)
        for val, se in (good_sevo["induction_map"], good_sevo["ext_maint_all_map"])
    )
    assert sum(v**2 for v in r_sevo.values()) == pytest.approx(expected_j_lit + expected_j_sevo_vdb, abs=1e-10)


@pytest.mark.invariant
def test_mover_cache_source_binding_and_raw_split_parity(tmp_path):
    """MOVER cache validates source inputs, and raw flowsheet reads match prepared surgery-window splits."""
    pytest.importorskip("duckdb")

    from validation.mover import mover_data, prepare_flowsheets

    def _write_mover_dir(root, *, preop_aline_only: bool, weight_oz: str = "2469.18"):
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
    import shutil
    shutil.copy2(mover_raw / "Flowsheets" / "Subset" / "BP" / "intraop.parquet", mover_subset_only / "Flowsheets" / "Subset" / "BP" / "intraop.parquet")
    cohort_subset = mover_data.load_cohort(mover_subset_only, cache_dir)
    assert len(cohort_subset) == 1 and cohort_subset[0]["weight_kg"] == pytest.approx(cohort_v2[0]["weight_kg"])


def test_mover_vasopressor_bolus_isolation(tmp_path, monkeypatch):
    """MOVER bolus isolation rejects repeat phenylephrine boluses 60 s apart while keeping neo+glyco pairs."""
    from datetime import datetime, timedelta

    from validation.mover import mover_vasopressors

    t0 = datetime(2021, 1, 1, 8, 30, 0)
    # Inspect candidate filtering through the same exact-item isolation check on repeat vs paired boluses.
    competing_repeat = [
        (t0, "phenylephrine", "bolus", 100.0),
        (t0 + timedelta(seconds=60), "phenylephrine", "bolus", 100.0),
    ]
    competing_pair = [
        (t0, "neostigmine", "bolus", 3.0),
        (t0 + timedelta(seconds=30), "glycopyrrolate", "bolus", 0.6),
    ]
    # Verify via module source execution on a minimal synthetic run stub.
    row_base = {
        "log_id": "L1", "has_aline": 1, "weight_kg": 70.0,
        "t_induction": t0 - timedelta(minutes=30),
        "t_emergence": t0 + timedelta(minutes=30),
        "t_extubation": t0 + timedelta(minutes=35),
        "t_an_stop": t0 + timedelta(minutes=40),
    }

    def _capture_cands(meds_list):
        captured: dict[str, list] = {}

        class _Stop(Exception):
            pass

        def _fake_fs(folder, cand_ids, *args, **kwargs):
            captured["ids"] = list(cand_ids)
            raise _Stop()

        monkeypatch.setattr(mover_vasopressors, "load_cohort", lambda *a, **kw: [row_base])
        monkeypatch.setattr(mover_vasopressors, "load_meds_for_logs", lambda *a, **kw: {"L1": meds_list})
        monkeypatch.setattr(mover_vasopressors, "load_flowsheet_subset", _fake_fs)
        try:
            mover_vasopressors.run(mover_dir=tmp_path, cache_dir=tmp_path, output_dir=tmp_path)
        except _Stop:
            pass
        assert "ids" in captured
        return captured["ids"]

    repeat_meds = [
        {"ts": ts, "drug": d, "kind": k, "val": v, "unit": "mcg", "action": "Given"}
        for ts, d, k, v in competing_repeat
    ]
    pair_meds = [
        {"ts": ts, "drug": d, "kind": k, "val": v, "unit": "mg", "action": "Given"}
        for ts, d, k, v in competing_pair
    ]
    assert _capture_cands(repeat_meds) == []
    assert _capture_cands(pair_meds) == ["L1"]


@pytest.mark.invariant
def test_mover_pre_abg_fluid_rate_avoids_post_abg_lookahead():
    """MOVER pre-ABG fluid reconstruction ignores post-ABG entries and separates missing vs zero."""
    from datetime import datetime, timedelta

    from validation.mover.mover_pulse_pressure_labs import _summarize_pre_abg_fluid_rate

    t_abg = datetime(2021, 1, 1, 9, 0, 0)
    # 1. No fluid records anywhere -> fallback 400 mL/h, has_vol_before=False
    assert _summarize_pre_abg_fluid_rate([], t_abg, 3600.0) == (400.0, False)
    # 2. Fluid records ONLY after ABG -> must NOT look ahead (still 400 mL/h, False)
    post_only = [(t_abg + timedelta(minutes=15), "Crystalloid", "500")]
    assert _summarize_pre_abg_fluid_rate(post_only, t_abg, 3600.0) == (400.0, False)
    # 3. Explicitly recorded 0 mL before ABG -> 0 mL/h, True
    zero_before = [(t_abg - timedelta(minutes=10), "Crystalloid", "0")]
    assert _summarize_pre_abg_fluid_rate(zero_before, t_abg, 3600.0) == (0.0, True)
    # 4. Pre-ABG 600 mL over 1 h + post-ABG 1000 mL -> 600 mL/h (post-ABG excluded)
    mixed = [
        (t_abg - timedelta(minutes=20), "Crystalloid", "600"),
        (t_abg + timedelta(minutes=20), "Crystalloid", "1000"),
    ]
    assert _summarize_pre_abg_fluid_rate(mixed, t_abg, 3600.0) == (600.0, True)


@pytest.mark.invariant
def test_calibrate_gn_jacobian_mode_check_and_solver_diag(tmp_path):
    """calibrate_gn enforces mode/schema checks, relative violation improvement, and resumable checkpoints."""
    import json

    from validation.calibration import calibrate_gn as cgn

    with pytest.raises(ValueError, match="base_eval mode"):
        cgn._compute_local_jacobian(
            ["ec50_prop_sv"],
            np.array([0.56]),
            {"mode": "quick"},
            {},
            np.array([0.15]),
            np.array([2.50]),
            np.array([0.25]),
            tiva_pool=[],
            sevo_ind_pool=[],
            sevo_ext_pool=[],
            tiva_maint_ids=set(),
            sevo_maint_ids=set(),
            workers=1,
            executor=None,  # type: ignore[arg-type]
            frozen_peak_hr=-7.72,
            eval_mode="final",
        )

    # Verify prior-standardized + objective-scaled solver converges cleanly even with 1000x parameter scale disparity
    x0 = np.array([1.0, 0.01])
    sigma_bad = np.array([1.0, 0.001])
    r0 = np.array([2.0, -3.0])
    J_r = np.array([[1.0, 1000.0], [0.5, -500.0]])
    c0 = np.zeros(len(cgn._linear_constraint_names(has_maint=False)))
    J_c = np.zeros((len(c0), 2))
    J_c[0] = np.array([1.0, 500.0])
    x_sol, diag = cgn._solve_gn_subproblem(
        x0, r0, J_r, c0, J_c, x0, sigma_bad, np.array([0.0, 0.0]), np.array([3.0, 0.05]),
        reg_lambda=0.5, damping_mu=0.5, frozen_peak_hr=-7.72, margin_scale=1.0,
    )
    assert diag["success"] is True
    assert diag["slack"] <= 1e-4
    assert diag["max_lin_violation"] <= 1e-4
    assert np.all(np.isfinite(x_sol))

    # Relative infeasible violation reduction (e.g., 0.000412 -> 0.000025) counts as strict improvement
    assert cgn._is_step_improvement(False, 0.000412, 75.0, False, 0.000025, 76.0) is True
    assert cgn._is_step_improvement(False, 0.000412, 75.0, False, 0.000412, 74.0) is False
    assert cgn._is_step_improvement(False, 0.000412, 75.0, True, 0.0, 78.0) is True
    assert cgn._is_step_improvement(True, 0.0, 75.0, True, 0.0, 74.90) is True
    assert cgn._is_step_improvement(True, 0.0, 75.0, True, 0.0, 74.98) is False

    # Checkpoint resume supports current_params and enforces fingerprint + param_keys validation
    ckpt = tmp_path / "fit.checkpoint.json"
    cgn._write_json_atomic(
        ckpt,
        {
            "status": "in_progress",
            "fingerprint": "fp_match",
            "param_keys": ["ec50_prop_sv", "int_hr"],
            "current_params": {"ec50_prop_sv": 1.05, "int_hr": -0.02},
        },
    )
    loaded = cgn._load_init_vector(ckpt, ["ec50_prop_sv", "int_hr"], expected_fingerprint="fp_match")
    assert loaded.tolist() == pytest.approx([1.05, -0.02])
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        cgn._load_init_vector(ckpt, ["ec50_prop_sv", "int_hr"], expected_fingerprint="fp_other")
    with pytest.raises(ValueError, match="missing requested parameters"):
        cgn._load_init_vector(ckpt, ["ec50_prop_sv", "ke0_sevo"], expected_fingerprint="fp_match")
    ckpt_no_fp = tmp_path / "fit_no_fp.checkpoint.json"
    cgn._write_json_atomic(
        ckpt_no_fp,
        {"status": "in_progress", "param_keys": ["ec50_prop_sv"], "current_params": {"ec50_prop_sv": 1.0}},
    )
    with pytest.raises(ValueError, match="missing required fingerprint"):
        cgn._load_init_vector(ckpt_no_fp, ["ec50_prop_sv"], expected_fingerprint="fp_match")
    assert json.loads(ckpt.read_text(encoding="utf-8"))["status"] == "in_progress"

    # CV fit artifact validation rejects infeasible null-Jacobian and fingerprint mismatches cleanly
    with pytest.raises(ValueError, match="feasible fit winner"):
        cgn._validate_cv_fit_artifact(
            {"feasible": False, "winner_params": None, "winner_jacobian": None},
            expected_fingerprint="fp_a",
            refresh_at_defaults=False,
        )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        cgn._validate_cv_fit_artifact(
            {"feasible": True, "winner_params": {"x": 1.0}, "winner_jacobian": {"mode": "final"}, "fingerprint": "fp_old"},
            expected_fingerprint="fp_new",
            refresh_at_defaults=False,
        )
    assert cgn._validate_cv_fit_artifact(
        {"feasible": False, "winner_params": None, "winner_jacobian": None, "eval_mode": "final"},
        expected_fingerprint="fp_new",
        refresh_at_defaults=True,
    ) == "final"

    # Group refit summary excludes non-converged folds from rankings and nulls dispersion when incomplete
    disp_bad, valid_f, failed_f = cgn._summarize_group_refits(
        [
            {"group": "g1", "converged_feasible": True, "l2_sigma_shift_vs_full_refit": 0.1},
            {"group": "g2", "converged_feasible": False, "l2_sigma_shift_vs_full_refit": 9.9},
        ],
        [np.array([0.05]), np.array([5.0])],
        np.array([1.0]),
        np.array([1.0]),
        ["p1"],
    )
    assert disp_bad is None and len(valid_f) == 1 and [f["group"] for f in failed_f] == ["g2"]
    disp_ok, valid_ok, failed_ok = cgn._summarize_group_refits(
        [
            {"group": "g1", "converged_feasible": True},
            {"group": "g2", "converged_feasible": True},
        ],
        [np.array([0.1]), np.array([-0.1])],
        np.array([1.0]),
        np.array([1.0]),
        ["p1"],
    )
    assert disp_ok is not None and len(valid_ok) == 2 and failed_ok == []

    # Verify explicit winner feasibility separation & constraint_names schema validation
    x_inf, _, feas_inf = cgn._select_fit_winner(None, (1.2, 80.0, np.array([0.5]), {"all_ok": False}))
    assert feas_inf is False and x_inf[0] == pytest.approx(0.5)
    x_ok, _, feas_ok = cgn._select_fit_winner((72.0, np.array([0.8]), {"all_ok": True}), (0.0, 72.0, np.array([0.8]), {"all_ok": True}))
    assert feas_ok is True and x_ok[0] == pytest.approx(0.8)

    old_schema_jac = {
        "c_win": [0.0] * 31,
        "J_c": [[0.0] for _ in range(31)],
    }
    with pytest.raises(ValueError, match="constraint_names"):
        cgn._validate_jacobian_schema(old_schema_jac, has_maint=False)
    valid_names = cgn._linear_constraint_names(has_maint=True)
    assert cgn._validate_jacobian_schema(
        {"constraint_names": valid_names, "c_win": [0.0] * len(valid_names), "J_c": [[0.0] for _ in valid_names]},
        has_maint=True,
    ) == valid_names


@pytest.mark.invariant
def test_calibrate_gn_lolo_removes_all_omitted_study_constraints():
    """Omitting a study/lab drops its BP rows, tracked |z| constraints, and opioid-free HR contribution."""
    from validation.calibration import calibrate_gn as cgn

    row_keys = [
        "TIVA/lit:ebert_1992",
        "TIVA/lit:sjoen_2023_high",
        "TIVA/lit:sjoen_2023_low",
        "TIVA/lit:fairfield_1991",
        "SEVO/lit:0.41_mac",
        "SEVO/lit:0.83_mac",
        "TIVA/vdb:1-2m",
    ]
    row_to_cluster = {
        "TIVA/lit:ebert_1992": "milwaukee",
        "SEVO/lit:0.41_mac": "milwaukee",
        "SEVO/lit:0.83_mac": "milwaukee",
        "TIVA/lit:sjoen_2023_high": "haugesund",
        "TIVA/lit:sjoen_2023_low": "haugesund",
        "TIVA/lit:fairfield_1991": "london",
    }
    arm_to_cluster = {
        "ebert_1992": "milwaukee",
        "0.41_mac": "milwaukee",
        "0.83_mac": "milwaukee",
        "sjoen_2023_high": "haugesund",
        "sjoen_2023_low": "haugesund",
        "fairfield_1991": "london",
    }
    r_win = np.arange(1.0, len(row_keys) + 1.0)
    J_r = np.ones((len(row_keys), 2))
    n_c = cgn._C_BASE_LEN + len(cgn._SUBGROUP_KEYS) + len(cgn._PERIOD_KEYS) + len(cgn._TRACKED_Z_ARMS) + 3
    c_win = np.zeros(n_c)
    J_c = np.zeros((n_c, 2))
    hr_arm_ids = ["ebert_1992", "fairfield_1991"]
    hr_err_win = np.array([-6.0, 2.0])
    hr_weights = np.array([1.0, 1.0])
    J_prop_hr = np.array([[10.0, 20.0], [2.0, 4.0]])
    c_win[5] = -2.0
    J_c[5] = np.array([6.0, 12.0])

    # Omitting Milwaukee drops both TIVA Ebert 1992 and Sevo 0.41/0.83 MAC rows AND recomputes c[5]/J_c[5] from Fairfield alone.
    _, drop_m, r_m, _, c_m, J_c_m, mask_m = cgn._build_group_omission_system(
        "milwaukee", row_keys, r_win, J_r, c_win, J_c, hr_arm_ids, hr_err_win, hr_weights, J_prop_hr,
        row_to_cluster, arm_to_cluster, has_maint=True,
    )
    assert int(np.sum(drop_m)) == 3
    assert len(r_m) == len(row_keys) - 3
    assert c_m[5] == pytest.approx(2.0)
    assert J_c_m[5].tolist() == pytest.approx([2.0, 4.0])
    assert bool(mask_m.all()) is True

    # Omitting Haugesund masks out both sjoen_2023_high and sjoen_2023_low tracked |z| constraints (even with has_maint=True).
    _, drop_h, _, _, _, _, mask_h = cgn._build_group_omission_system(
        "haugesund", row_keys, r_win, J_r, c_win, J_c, hr_arm_ids, hr_err_win, hr_weights, J_prop_hr,
        row_to_cluster, arm_to_cluster, has_maint=True,
    )
    assert int(np.sum(drop_h)) == 2
    z_offset = n_c - len(cgn._TRACKED_Z_ARMS) - 3
    assert bool(mask_h[z_offset + 0]) is False  # sjoen_2023_high
    assert bool(mask_h[z_offset + 1]) is False  # sjoen_2023_low
    assert bool(mask_h[z_offset + 4]) is True   # fairfield_1991 retained
    assert bool(mask_h[-3:].all()) is True      # VitalDB maintenance constraints unaffected


@pytest.mark.invariant
def test_calibrate_gn_5fold_stability_excludes_heldout_maintenance_from_train_system():
    """When has_maint=True, training-fold updates overwrite VitalDB maintenance residuals and constraints."""
    import math

    from validation.calibration import calibrate_gn as cgn
    from validation.calibration.target_suite import TAU_V

    row_keys = [
        "TIVA/vdb:1-2m",
        "TIVA/vdb:2-5m",
        "TIVA/vdb:5-10m",
        "TIVA/vdb:>=10m",
        "TIVA/vdb:hr_3-10m",
        "TIVA/vdb:maint_open",
        "TIVA/vdb:surg_rise",
        "SEVO/vdb:sevo_ind",
        "SEVO/vdb:sevo_ext_maint",
    ]
    r_win = np.zeros(len(row_keys))
    n_c = cgn._C_BASE_LEN + len(cgn._SUBGROUP_KEYS) + len(cgn._PERIOD_KEYS) + len(cgn._TRACKED_Z_ARMS) + 3
    c_win = np.zeros(n_c)
    tr_tm = {
        "overall_map": [0.4, 0.5],
        "untreated_map": [-1.1, 0.6],
        "hr_3_10m_median": [-0.8, 0.5],
        "hr_3_10m_peak30s": [-7.4, 0.7],
        "hr_pre_intub": [0.6, 0.6],
        "subgroups": {
            "age_lt_45": [0.2, 0.7],
            "age_ge_70": [0.9, 0.8],
            "hypertensive": [-0.7, 0.7],
            "normotensive": [0.3, 0.6],
        },
        "period_map": {
            "1-2 min": [0.5, 0.4],
            "2-5 min": [-0.3, 0.4],
            "5-10 min": [0.7, 0.5],
            "from 10 min": [-0.2, 0.5],
        },
        "open_supine_maint_map": [1.8, 0.9],
        "open_supine_surg_rise_err": [-1.4, 1.1],
    }
    tr_sm = {
        "induction_map": [-0.6, 0.7],
        "untreated_induction_map": [-1.7, 0.8],
        "hr_pre_intub": [1.2, 0.9],
        "ext_maint_all_map": [2.1, 0.8],
    }

    r_fold, c_fold = cgn._build_training_fold_system(row_keys, r_win, c_win, tr_tm, tr_sm, has_maint=True)
    assert r_fold[5] == pytest.approx(1.8 / math.hypot(0.9, TAU_V))
    assert r_fold[6] == pytest.approx(-1.4 / math.hypot(1.1, TAU_V))
    assert r_fold[8] == pytest.approx(2.1 / math.hypot(0.8, TAU_V))
    assert c_fold[-3] == pytest.approx(1.8)
    assert c_fold[-2] == pytest.approx(-1.4)
    assert c_fold[-1] == pytest.approx(2.1)
    assert c_fold[1] == pytest.approx(-1.1)
    assert c_fold[7] == pytest.approx(-1.7)
