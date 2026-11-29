"""Unit tests verifying PAS 2.0, AReS, and AnaSim comparison adapters and metrics."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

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
    ana_su = replay_hemo_anasim(spec, z, z, hemo_overrides=SU_2023_HEMO_OVERRIDES, vent_start_s=None, maintenance_fluid_ml_hr=0.0)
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
    """Verify AReS intubation + incision disturbance scheduling runs cleanly in both modes."""
    spec = PatientSpec(age=50.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    u_p = np.full(1200, 0.12)
    u_r = np.full(1200, 0.10)
    for mode in ("as_shipped", "corrected"):
        res = replay_hemo_ares(spec, u_p, u_r, intub_s=240.0, surgery_start_s=600.0, mode=mode, t_s=5)
        assert len(res["map"]) == 1200
        assert np.all(np.isfinite(res["map"]))
        assert np.all(np.isfinite(res["hr"]))
        assert 40.0 < res["map"][-1] < 130.0
