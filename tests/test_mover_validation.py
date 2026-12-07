"""Unit tests for MOVER external validation parsers, medication normalization, and helpers."""

from __future__ import annotations

import math

import pytest

from validation.mover.mover_data import (
    classify_approach,
    classify_medication,
    demographics_in_domain,
    f_to_c,
    oz_to_kg,
    parse_bp_pair,
    parse_height_cm,
    patient_from_mover,
)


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
    assert demographics_in_domain(54.0, 75.0, 170.0)
    assert not demographics_in_domain(15.0, 75.0, 170.0)
    assert not demographics_in_domain(54.0, 220.0, 170.0)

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
    assert p.creatinine_clearance_ml_min is not None and math.isfinite(p.creatinine_clearance_ml_min)


def test_mover_causal_sevo_hold_and_vent_schedule():
    import numpy as np

    from validation.mover.mover_data import (
        build_induction_vent_schedule,
        causal_hold,
        infer_telemetry_intubation_s,
    )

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


def test_mover_bag_mask_pause_opens_apl_valve(engine_factory):
    """Stopping manual bag-mask ventilation before intubation opens the APL valve."""
    import numpy as np

    from anasim.core.state import SimulationConfig
    from validation.mover.mover_induction import apply_induction_vent_step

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
    assert eng.bag_mask_active and eng.apl_cmh2o == pytest.approx(20.0)
    apply_induction_vent_step(eng, sched, 1, 120.0, 180.0, state)
    assert not eng.bag_mask_active
    assert eng.apl_cmh2o == pytest.approx(0.0)
