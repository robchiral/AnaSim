"""Unit tests for external validation parsers, helpers, and cross-simulator comparison adapters."""

from __future__ import annotations

import importlib.util
import math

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
        "bp_t": [60.0, 120.0, 180.0, 240.0],
        "bp_map": [88.0, 80.0, 76.0, 74.0],
        "is_aline": False,
        "t_intub_s": 120.0,
        "t_eval_end": 240.0,
        "first_pressor_s": None,
        "baseline_map": 95.0,
        "baseline_hr": 72.0,
    }

    prev_sd = iiv_vpc.RESIDUAL_SD
    try:
        iiv_vpc._set_residual_sd(8.5)
        n_reps = 3
        unsharded = iiv_vpc._eval_mover_vpc_case((payload, n_reps, True))
        assert unsharded is not None

        prep = iiv_vpc._prepare_mover_vpc_case(payload)
        assert prep is not None
        reps: list[dict[str, float]] = [{} for _ in range(n_reps)]
        reps_nn: list[dict[str, float]] = [{} for _ in range(n_reps)]
        for rep_start, rep_end in ((0, 2), (2, 3)):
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


def test_sensitivity_shard_slice_and_merge_round_trip():
    """Sharding and merging calibration sensitivity payloads preserves canonical order and local optimality."""
    from validation.calibration import sensitivity as sens

    assert sens.parse_shard_spec("1/2") == (1, 2)
    assert sens.parse_shard_spec("3/3") == (3, 3)
    with pytest.raises(ValueError):
        sens.parse_shard_spec("0/2")
    with pytest.raises(ValueError):
        sens.parse_shard_spec("3/2")

    specs = sens.build_param_specs()
    tiva_specs = [s for s in specs if s.domain == "tiva"]
    sevo_specs = [s for s in specs if s.domain == "sevo"]

    t1 = sens.slice_specs(tiva_specs, 1, 2)
    t2 = sens.slice_specs(tiva_specs, 2, 2)
    assert len(t1) + len(t2) == len(tiva_specs)
    assert [s.key for s in t1 + t2] == [s.key for s in tiva_specs]

    def _fake_entry(spec, d_j: float, ok: bool) -> dict[str, object]:
        return {
            "key": spec.key,
            "label": spec.label,
            "base": spec.base_desc,
            "low": {"delta_J": d_j, "rel_delta_J": d_j / 50.0, "guardrails_ok": ok},
            "high": None,
        }

    t1_params = [_fake_entry(s, 1.0, True) for s in t1]
    t2_params = [
        _fake_entry(s, -0.5 if i == 0 else 0.2, True)
        for i, s in enumerate(t2)
    ]
    sevo_params = [
        _fake_entry(s, -0.2 if i == 1 else 0.5, i == 1)
        for i, s in enumerate(sevo_specs)
    ]

    shard_t1: dict[str, object] = {
        "mode": "final",
        "tiva": {"baseline": {"J_TIVA": 50.0}, "parameters": t1_params},
    }
    shard_t2: dict[str, object] = {
        "mode": "final",
        "tiva": {"baseline": {"J_TIVA": 50.0}, "parameters": t2_params},
    }
    shard_sevo: dict[str, object] = {
        "mode": "final",
        "sevo": {"baseline": {"J_sevo": 10.0}, "parameters": sevo_params},
    }

    # Merge out of order to ensure canonical ordering and global local_optimality are restored.
    merged = sens.merge_shard_payloads([shard_sevo, shard_t2, shard_t1])
    assert merged["mode"] == "final"
    assert [p["key"] for p in merged["tiva"]["parameters"]] == [s.key for s in tiva_specs]
    assert [p["key"] for p in merged["sevo"]["parameters"]] == [s.key for s in sevo_specs]
    assert merged["tiva"]["local_optimality"]["best_move"]["key"] == t2[0].key
    assert merged["tiva"]["local_optimality"]["max_guardrail_safe_abs_reduction"] == 0.5
    assert merged["sevo"]["local_optimality"]["best_move"]["key"] == sevo_specs[1].key
    assert merged["sevo"]["local_optimality"]["max_guardrail_safe_abs_reduction"] == 0.2

    with pytest.raises(ValueError, match="Duplicate parameter"):
        sens.merge_shard_payloads([shard_t1, shard_t1, shard_t2])
    with pytest.raises(ValueError, match="Missing tiva parameters"):
        sens.merge_shard_payloads([shard_t1])
    with pytest.raises(ValueError, match="baseline mismatch"):
        sens.merge_shard_payloads([
            shard_t1,
            {"mode": "final", "tiva": {"baseline": {"J_TIVA": 51.0}, "parameters": t2_params}},
        ])


def test_mover_cache_source_binding_raw_split_parity_and_bolus_isolation(tmp_path, monkeypatch):
    """MOVER cache validates source inputs and version, raw flowsheet reads apply surgery-window splits,
    and vasopressor isolation rejects repeat boluses while keeping reversal pairs."""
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
