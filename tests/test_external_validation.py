"""Unit tests for external DOSE-I, Barcelona ICU, cross-simulator adapters, IIV VPC, and override isolation."""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import math
import struct
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from validation.barcelona.barcelona_data import (
    PKT_REC,
    PKT_TRKINFO,
    RECTYPE_NUM,
    RECTYPE_WAV,
    VitalStreamParser,
    load_cached_session,
    save_cached_session,
)
from validation.barcelona.barcelona_ventilation import (
    _align_uniform_pair,
    _capnogram_metrics,
    compute_expiratory_time_constants,
    screen_session,
)
from validation.calibration.literature_runner import TivaArmSpec
from validation.comparison import compare_trials_and_perf, compare_vitaldb_tiva, iiv_vpc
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
    _clustered_auroc_ci,
    _extract_endoscopy_intervals,
    _in_intervals,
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


# DOSE-I validation helpers ----------------------------------------------------


def test_dose_i_scalar_parsers_and_domain_bounds() -> None:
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


def test_dose_i_patient_constructor_and_summary_stats() -> None:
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


def test_dose_i_endoscopy_intervals_and_binary_auroc() -> None:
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


def test_dose_i_clustered_auroc_ci() -> None:
    """Subject-clustered bootstrap AUROC returns finite point estimate and ordered (lo, hi) 95% CI."""
    subject_pairs = [
        [(0, 0.15), (0, 0.35), (1, 0.72), (1, 0.90)],
        [(0, 0.22), (0, 0.65), (1, 0.55), (1, 0.85)],
        [(0, 0.10), (0, 0.40), (1, 0.68), (1, 0.92)],
        [(0, 0.30), (0, 0.50), (1, 0.45), (1, 0.80)],
        [(0, 0.18), (0, 0.28), (1, 0.78), (1, 0.95)],
        [(0, 0.25), (0, 0.48), (1, 0.62), (1, 0.88)],
    ]
    pt, lo, hi = _clustered_auroc_ci(subject_pairs, n_boot=300, seed=7)
    assert math.isfinite(pt) and math.isfinite(lo) and math.isfinite(hi)
    assert 0.0 <= lo <= pt <= hi <= 1.0
    assert lo < hi

    # Single-cluster and empty edge cases behave predictably.
    pt1, lo1, hi1 = _clustered_auroc_ci([subject_pairs[0]], n_boot=50, seed=1)
    assert pt1 == pytest.approx(1.0) and lo1 == pytest.approx(1.0) and hi1 == pytest.approx(1.0)
    assert all(math.isnan(v) for v in _clustered_auroc_ci([], n_boot=50, seed=1))


# Cross-simulator comparison adapters & trials ---------------------------------


@requires_external_simulators
def test_sex_encoding_female_has_higher_eleveld_propofol_clearance_in_all_simulators() -> None:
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
def test_zero_drug_baseline_stability_and_ares_drift_check() -> None:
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
def test_propofol_remifentanil_induction_direction_across_all_simulators() -> None:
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


def test_varvel_metrics_known_values() -> None:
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
def test_ares_intubation_and_incision_stimuli_modes() -> None:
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


def test_ares_adapters_reject_invalid_mode() -> None:
    """Invalid mode strings fail fast with ValueError in replay_bis_ares and replay_hemo_ares."""
    spec = PatientSpec(age=45.0, height_cm=175.0, weight_kg=75.0, sex="male")
    z = np.zeros(30, dtype=float)
    with pytest.raises(ValueError, match="mode"):
        replay_bis_ares(spec, 1.0, z, mode="bogus")
    with pytest.raises(ValueError, match="mode"):
        replay_hemo_ares(spec, z, z, mode="bogus")


@requires_external_simulators
@pytest.mark.invariant
def test_ares_5s_boundary_disturbance_no_double_application_and_pas_negative_guard() -> None:
    """AReS corrected mode applies stimuli once on 5-s boundaries,
    and PAS VitalDB disturbance rejects negative intubation/surgery times."""
    spec = PatientSpec(age=50.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    z = np.zeros(600, dtype=float)

    base_none = replay_hemo_ares(spec, z, z, mode="corrected")
    intub_240 = replay_hemo_ares(spec, z, z, intub_s=240.0, mode="corrected")
    intub_241 = replay_hemo_ares(spec, z, z, intub_s=241.0, mode="corrected")

    dmap_240 = float(np.max(intub_240["map"][240:380] - base_none["map"][240:380]))
    dmap_241 = float(np.max(intub_241["map"][240:380] - base_none["map"][240:380]))
    dhr_240 = float(np.max(intub_240["hr"][240:380] - base_none["hr"][240:380]))
    dhr_241 = float(np.max(intub_241["hr"][240:380] - base_none["hr"][240:380]))
    assert dmap_240 == pytest.approx(20.0, abs=2.0)
    assert dmap_241 == pytest.approx(20.0, abs=2.0)
    assert abs(dmap_240 - dmap_241) < 1.0
    assert dhr_240 == pytest.approx(10.0, abs=1.5)
    assert dhr_241 == pytest.approx(10.0, abs=1.5)
    assert abs(dhr_240 - dhr_241) < 0.5

    # Incision disturbance (requires prior intubation at t=60 s ending at t=180 s): 240 s vs 241 s must match.
    base_intub = replay_hemo_ares(spec, z, z, intub_s=60.0, mode="corrected")
    surg_240 = replay_hemo_ares(spec, z, z, intub_s=60.0, surgery_start_s=240.0, mode="corrected")
    surg_241 = replay_hemo_ares(spec, z, z, intub_s=60.0, surgery_start_s=241.0, mode="corrected")

    sdmap_240 = float(np.max(surg_240["map"][240:380] - base_intub["map"][240:380]))
    sdmap_241 = float(np.max(surg_241["map"][240:380] - base_intub["map"][240:380]))
    sdhr_240 = float(np.max(surg_240["hr"][240:380] - base_intub["hr"][240:380]))
    sdhr_241 = float(np.max(surg_241["hr"][240:380] - base_intub["hr"][240:380]))
    assert sdmap_240 == pytest.approx(20.0, abs=2.0)
    assert sdmap_241 == pytest.approx(20.0, abs=2.0)
    assert abs(sdmap_240 - sdmap_241) < 1.0
    assert sdhr_240 == pytest.approx(10.0, abs=1.5)
    assert sdhr_241 == pytest.approx(10.0, abs=1.5)
    assert abs(sdhr_240 - sdhr_241) < 0.5

    # Negative intubation or surgery start times must fail closed in PAS VitalDB disturbance mode.
    z_short = np.zeros(60, dtype=float)
    with pytest.raises(ValueError, match="negative intub_s"):
        replay_hemo_pas(spec, z_short, z_short, dist_profile="VitalDB", intub_s=-5.0)
    with pytest.raises(ValueError, match="negative surgery_start_s"):
        replay_hemo_pas(spec, z_short, z_short, dist_profile="VitalDB", surgery_start_s=-5.0)


@pytest.mark.invariant
def test_compare_trials_sbp_only_arm_stores_none_for_non_anasim_models() -> None:
    """SBP-only arms score AnaSim models on SBP and store None for MAP-only PAS/AReS models."""
    arm = TivaArmSpec(
        arm_id="synthetic_sbp_only",
        name="Synthetic SBP-only study",
        study="Synthetic",
        group="prop_only",
        cluster="synthetic",
        n=20,
        weight=1.0,
        endpoint_label="SBP steady state",
        observed_str="-10.0% (SE 2.0%)",
        observed_pct=-10.0,
        se_pct=2.0,
        metric_channel="sbp",
        operator="window_mean",
        spec=PatientSpec(age=45.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=70.0),
        u_prop=np.full(60, 0.25),
        u_remi=np.zeros(60),
        concomitant_opioids=False,
        vent_start_s=None,
        eval_slice=slice(40, 60),
    )
    out = compare_trials_and_perf._run_six_simulators_arm((arm, {}))
    results = out["results"]
    assert results["AnaSim (default)"] is not None
    assert results["AnaSim (Su 2023)"] is not None
    assert math.isfinite(results["AnaSim (default)"]["z_tau3"])
    assert math.isfinite(results["AnaSim (Su 2023)"]["z_tau3"])
    for non_anasim in ("PAS (Su)", "PAS (VitalDB)", "AReS (shipped)", "AReS (corrected)"):
        assert results[non_anasim] is None


# Barcelona ICU validation helpers ---------------------------------------------


def test_barcelona_vital_stream_parser_and_cache(tmp_path: Path) -> None:
    """Multi-member gzip .vital parsing extracts respiratory tracks and round-trips through .npz cache."""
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

    def _wav_rec(tid: int, dt_start: float, fmt: int, vals: Any) -> bytes:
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


def test_barcelona_five_slice_expiratory_time_constants() -> None:
    """Guttmann 1995 5-slice tauE recovers linear RC, Rohrer nonlinearity, and ignores trailing pauses."""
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


def test_barcelona_capnogram_metrics_and_screen_session_guard(tmp_path: Path) -> None:
    """_capnogram_metrics recovers analytical slope/rise/fall across phase shifts, and screen_session handles unequal lengths."""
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


def test_barcelona_align_uniform_pair_masks_rail_sentinels() -> None:
    """_align_uniform_pair masks 1-2 sample -10 cmH2O rail sentinels and linearly interpolates them cleanly."""
    srate = 125.0
    n = 125 * 130  # 130 s > 120 s minimum window
    paw = np.full(n, 12.0, dtype=np.float64)
    flow = np.full(n, 15.0, dtype=np.float64)  # L/min -> 0.25 L/s

    # Inject 1-sample and 2-sample -10 cmH2O rail sentinels on a linear ramp in Paw.
    paw[1000:1010] = np.linspace(10.0, 19.0, 10)
    paw[1004] = -10.0  # 1-sample sentinel (true value 14.0)
    paw[2000:2010] = np.linspace(10.0, 19.0, 10)
    paw[2004:2006] = -10.0  # 2-sample sentinel (true values 14.0, 15.0)

    w_paw = {"srate": srate, "block_dt": np.array([0.0]), "block_len": np.array([n], dtype=np.int64), "values": paw}
    w_flow = {"srate": srate, "block_dt": np.array([0.0]), "block_len": np.array([n], dtype=np.int64), "values": flow}
    segs = _align_uniform_pair(w_paw, w_flow)
    assert len(segs) == 1
    _, _, p_seg, f_seg, _ = segs[0]
    assert np.all(np.isfinite(p_seg)) and np.all(np.isfinite(f_seg))
    assert float(np.min(p_seg)) > 0.0
    assert p_seg[1004] == pytest.approx(14.0, abs=1e-6)
    assert p_seg[2004] == pytest.approx(14.0, abs=1e-6)
    assert p_seg[2005] == pytest.approx(15.0, abs=1e-6)

    # A 3-sample -10 cmH2O sentinel streak in the middle splits the segment (< 120 s each -> empty).
    paw_break = paw.copy()
    paw_break[n // 2 : n // 2 + 3] = -10.0
    w_paw_break = {**w_paw, "values": paw_break}
    assert _align_uniform_pair(w_paw_break, w_flow) == []


# IIV VPC & override context isolation -----------------------------------------


def _synthetic_mover_vpc_payload(
    *,
    log_id: str = "synthetic_tiva_1",
    age: float = 52.0,
    sex: str = "female",
    meds: list[dict[str, Any]] | None = None,
    bp_t: list[float] | None = None,
    bp_map: list[float] | None = None,
    t_intub_s: float = 120.0,
    t_eval_end: float = 390.0,
    baseline_map: float = 94.0,
    baseline_hr: float = 72.0,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a minimal valid synthetic MOVER TIVA payload for IIV VPC tests."""
    default_meds = [
        {"t_s": 0.0, "drug": "propofol", "kind": "bolus", "val": 140.0, "unit": "mg"},
        {"t_s": 0.0, "drug": "propofol", "kind": "infusion", "val": 100.0, "unit": "mcg/kg/min"},
        {"t_s": 0.0, "drug": "remifentanil", "kind": "infusion", "val": 0.15, "unit": "mcg/kg/min"},
    ]
    payload: dict[str, Any] = {
        "row": {
            "log_id": log_id,
            "age": age,
            "weight_kg": 76.0,
            "height_cm": 173.0,
            "bmi": 25.4,
            "asa": 2,
            "htn": 0,
            "sex": sex,
            "dm": 0,
            "preop_hb": 13.0,
            "preop_cr": 0.85,
            "preop_glucose": 98.0,
        },
        "arm": "tiva",
        "meds": list(default_meds) if meds is None else meds,
        "bp_t": [90.0, 180.0, 360.0] if bp_t is None else bp_t,
        "bp_map": [84.0, 74.0, 78.0] if bp_map is None else bp_map,
        "bp_sbp": [118.0, 106.0, 110.0],
        "hr_t": [90.0, 180.0, 360.0],
        "hr_v": [70.0, 68.0, 66.0],
        "sev_t": [],
        "sev_in": [],
        "et_t": [],
        "et_obs": [],
        "vent": None,
        "is_aline": False,
        "t_intub_s": t_intub_s,
        "t_pre_bp_s": -60.0,
        "t_eval_end": t_eval_end,
        "first_pressor_s": None,
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
    }
    payload.update(overrides)
    return payload


@pytest.mark.invariant
def test_iiv_vpc_replicate_sharding_exact_equivalence() -> None:
    """Sharded IIV VPC execution matches single-case execution bit-for-bit across seeds and residual noise."""
    assert iiv_vpc._shard_batch_size(600, 1) == 1
    assert iiv_vpc._shard_batch_size(600, 20) == 20
    assert iiv_vpc._shard_batch_size(600, 40, target_steps=12_000, max_batch=25) == 20
    assert iiv_vpc._shard_batch_size(100, 40, target_steps=12_000, max_batch=25) == 25
    assert iiv_vpc._shard_batch_size(20_000, 10, target_steps=12_000) == 1

    grid = np.arange(0.0, 100.0, 1.0)
    assert iiv_vpc._trim_grid_len(grid, 60.0) == 61
    assert iiv_vpc._trim_grid_len(grid, 60.4) == 62
    assert iiv_vpc._trim_grid_len(grid, 500.0) == 100

    payload = _synthetic_mover_vpc_payload(
        bp_t=[60.0, 125.0],
        bp_map=[88.0, 79.0],
        t_intub_s=90.0,
        t_eval_end=130.0,
        baseline_map=95.0,
    )

    prev_sd = iiv_vpc.RESIDUAL_SD
    try:
        iiv_vpc._set_residual_sd(8.5)
        n_reps = 2
        unsharded = iiv_vpc._eval_mover_vpc_case((payload, n_reps, True))
        assert unsharded is not None

        prep = iiv_vpc._prepare_mover_vpc_case(payload)
        assert prep is not None
        orig_var = prep["patient"].variability
        orig_var_snap = copy.copy(orig_var)
        rep_readings: list[list[float]] = [[] for _ in range(n_reps)]
        for rep_start, rep_end in ((0, 1), (1, 2)):
            _, got_start, chunk = iiv_vpc._run_mover_rep_shard((0, prep, rep_start, rep_end))
            assert got_start == rep_start
            rep_readings[rep_start:rep_end] = chunk
        assert prep["patient"].variability is orig_var
        assert prep["patient"].variability == orig_var_snap

        raw_row = {
            "log_id": prep["log_id"],
            "obs": prep["obs"],
            "typ": prep["typ"],
            "t_eval": prep["t_eval"].tolist(),
            "baseline_map": float(prep["baseline_map"]),
            "rep_readings": rep_readings,
        }
        sharded = iiv_vpc._mover_row_windows_from_readings(
            raw_row, residual_sd=8.5, expected_reps=n_reps, include_no_noise=True
        )

        assert sharded["obs"] == unsharded["obs"]
        assert sharded["typ"] == unsharded["typ"]
        assert sharded["reps"] == unsharded["reps"]
        assert sharded["reps_no_noise"] == unsharded["reps_no_noise"]
        assert sharded["reps"] != sharded["reps_no_noise"]
    finally:
        iiv_vpc._set_residual_sd(prev_sd)


@pytest.mark.invariant
def test_iiv_vpc_mover_full_recorded_inputs_match_mover_induction() -> None:
    """MOVER IIV replay uses full recorded adjuncts, ventilator schedule, and premedication baseline anchoring."""
    from validation.mover import mover_induction

    base_meds = [
        {"t_s": 0.0, "drug": "propofol", "kind": "bolus", "val": 120.0, "unit": "mg"},
        {"t_s": 0.0, "drug": "propofol", "kind": "infusion", "val": 100.0, "unit": "mcg/kg/min"},
        {"t_s": 0.0, "drug": "remifentanil", "kind": "infusion", "val": 0.12, "unit": "mcg/kg/min"},
    ]
    base_payload = _synthetic_mover_vpc_payload(
        log_id="synthetic_full_1",
        age=55.0,
        meds=base_meds,
        baseline_map=94.0,
        baseline_hr=74.0,
    )

    prep_base = iiv_vpc._prepare_mover_vpc_case(base_payload)
    assert prep_base is not None
    assert prep_base["b_map_use"] == pytest.approx(94.0)

    # 1. Adding fentanyl + midazolam adjuncts changes typical MAP predictions.
    adjunct_payload = {
        **base_payload,
        "meds": [
            *base_meds,
            {"t_s": -30.0, "drug": "fentanyl", "kind": "bolus", "val": 150.0, "unit": "mcg"},
            {"t_s": -30.0, "drug": "midazolam", "kind": "bolus", "val": 4.0, "unit": "mg"},
        ],
    }
    prep_adj = iiv_vpc._prepare_mover_vpc_case(adjunct_payload)
    assert prep_adj is not None
    assert prep_adj["typ"]["2-5 min"] != pytest.approx(prep_base["typ"]["2-5 min"], abs=1e-2)

    # 2. Recorded ventilator schedule (bag-mask + elevated PEEP) changes typical MAP predictions.
    vent_payload = {
        **base_payload,
        "vent": {
            "t_s": [30.0, 120.0, 240.0],
            "exh_tv_l": [0.55, 0.55, 0.55],
            "set_tv_l": [float("nan"), 0.55, 0.55],
            "set_rr": [float("nan"), 14.0, 14.0],
            "mv_l_min": [6.5, 7.7, 7.7],
            "peep": [5.0, 12.0, 12.0],
            "pip": [18.0, 26.0, 26.0],
            "etco2": [34.0, 35.0, 35.0],
            "o2_fgf": [6.0, 1.0, 1.0],
            "air_fgf": [0.0, 1.0, 1.0],
        },
    }
    prep_vent = iiv_vpc._prepare_mover_vpc_case(vent_payload)
    assert prep_vent is not None
    assert prep_vent["typ"]["5-10 min"] < prep_base["typ"]["5-10 min"] - 0.5

    # 3. Holding-area premedication before t_pre_bp_s adjusts baseline anchor AND matches mover_induction._simulate_case.
    premed_payload = {
        **vent_payload,
        "meds": [
            {"t_s": -600.0, "drug": "midazolam", "kind": "bolus", "val": 4.0, "unit": "mg"},
            {"t_s": -420.0, "drug": "fentanyl", "kind": "bolus", "val": 100.0, "unit": "mcg"},
            *base_meds,
        ],
    }
    prep_premed = iiv_vpc._prepare_mover_vpc_case(premed_payload)
    ref_sim = mover_induction._simulate_case(premed_payload)
    assert prep_premed is not None and ref_sim is not None
    assert prep_premed["b_map_use"] != pytest.approx(base_payload["baseline_map"], abs=0.1)
    assert prep_premed["b_hr_use"] != pytest.approx(base_payload["baseline_hr"], abs=1.0)
    assert prep_premed["patient"].baseline_map == pytest.approx(prep_premed["b_map_use"])
    assert prep_premed["patient"].baseline_hr == pytest.approx(prep_premed["b_hr_use"])
    for win in iiv_vpc.MOVER_VPC_WINDOWS:
        assert prep_premed["obs"][win] == pytest.approx(ref_sim["course"][win][0], abs=1e-9)
        assert prep_premed["typ"][win] == pytest.approx(ref_sim["course"][win][1], abs=1e-9)


@pytest.mark.invariant
def test_iiv_vpc_checkpoint_isolation_and_resume_validation(tmp_path: Path) -> None:
    """IIV VPC discards stale checkpoints on --cohort both and validates provenance on single-cohort resume."""
    out_path = tmp_path / "iiv_vpc.json"
    stale_payload = {
        "status": "complete",
        "source_fingerprint": "old_fp",
        "phase8_execution_fingerprint": "old_exec_fp",
        "residual_sd": 12.19,
        "vitaldb_tiva": {"n_patients": 511, "source_fingerprint": "old_fp", "residual_sd": 12.19},
        "mover_tiva": {"n_patients": 52, "source_fingerprint": "old_fp", "residual_sd": 12.19},
    }
    out_path.write_text(json.dumps(stale_payload), encoding="utf-8")

    # --cohort both must start empty, discarding stale mover_tiva before VitalDB checkpoint.
    assert iiv_vpc._prepare_result_state(
        out_path,
        cohort="both",
        residual_sd=12.32,
        source_fingerprint="new_fp",
        execution_fingerprint="new_exec_fp",
    ) == {}

    # Single-cohort resume rejects mismatched residual_sd, source_fingerprint, execution_fingerprint, or mover_protocol.
    partial_vdb = {
        "status": "partial",
        "source_fingerprint": "new_fp",
        "phase8_execution_fingerprint": "new_exec_fp",
        "residual_sd": 12.32,
        "vitaldb_tiva": {
            "n_patients": 945,
            "source_fingerprint": "new_fp",
            "phase8_execution_fingerprint": "new_exec_fp",
            "residual_sd": 12.32,
        },
    }
    out_path.write_text(json.dumps(partial_vdb), encoding="utf-8")
    with pytest.raises(ValueError, match="residual_sd"):
        iiv_vpc._prepare_result_state(
            out_path, cohort="mover", residual_sd=12.19, source_fingerprint="new_fp", execution_fingerprint="new_exec_fp"
        )
    with pytest.raises(ValueError, match="source_fingerprint"):
        iiv_vpc._prepare_result_state(
            out_path, cohort="mover", residual_sd=12.32, source_fingerprint="other_fp", execution_fingerprint="new_exec_fp"
        )
    with pytest.raises(ValueError, match="phase8_execution_fingerprint"):
        iiv_vpc._prepare_result_state(
            out_path, cohort="mover", residual_sd=12.32, source_fingerprint="new_fp", execution_fingerprint="other_exec_fp"
        )

    # Matching provenance resumes cleanly and retains vitaldb_tiva.
    resumed = iiv_vpc._prepare_result_state(
        out_path, cohort="mover", residual_sd=12.32, source_fingerprint="new_fp", execution_fingerprint="new_exec_fp"
    )
    assert resumed["vitaldb_tiva"]["n_patients"] == 945

    # Resuming vitaldb against a cached mover_tiva block rejects legacy or missing mover_protocol.
    for proto_patch in ({"mover_protocol": "propofol_remi_only"}, {}):
        bad_mover_ckpt = {
            "status": "partial",
            "source_fingerprint": "new_fp",
            "phase8_execution_fingerprint": "new_exec_fp",
            "residual_sd": 12.32,
            "mover_tiva": {
                "n_patients": 49,
                "source_fingerprint": "new_fp",
                "phase8_execution_fingerprint": "new_exec_fp",
                "residual_sd": 12.32,
                **proto_patch,
            },
        }
        out_path.write_text(json.dumps(bad_mover_ckpt), encoding="utf-8")
        with pytest.raises(ValueError, match="mover_protocol"):
            iiv_vpc._prepare_result_state(
                out_path, cohort="vitaldb", residual_sd=12.32, source_fingerprint="new_fp", execution_fingerprint="new_exec_fp"
            )


@pytest.mark.invariant
def test_iiv_vpc_seed_collision_freedom_and_nan_sanitization(tmp_path: Path) -> None:
    """_derive_seed has zero collisions across reps >= 1000 and write_json_atomic sanitizes 1-patient NaNs."""
    seeds = [
        iiv_vpc._derive_seed(tag, case_key, rep)
        for tag in (iiv_vpc._SEED_TAG_VITALDB_SIM, iiv_vpc._SEED_TAG_VITALDB_RES)
        for case_key in (1, 2, 1000, 1001)
        for rep in range(1200)
    ]
    assert len(seeds) == len(set(seeds))
    assert iiv_vpc._derive_seed(1, 2, 0) != iiv_vpc._derive_seed(1, 1, 1000)
    assert iiv_vpc._derive_seed(1, 42, 1050) == iiv_vpc._derive_seed(1, 42, 1050)

    # A 1-patient VPC window yields NaN observed/typical SD (ddof=1) and NaN coverage (<5 reps).
    one_row = [{"obs": {"1-2 min": -12.0}, "typ": {"1-2 min": -10.5}, "reps": [{"1-2 min": -11.0}, {"1-2 min": -9.0}]}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summ = iiv_vpc._summarize_vpc(one_row, ("1-2 min",))
    win = summ["windows"]["1-2 min"]
    assert math.isnan(win["observed"]["sd"])
    assert math.isnan(win["patient_90pi_coverage_pct"])

    out_path = tmp_path / "vpc_1pt.json"
    iiv_vpc.write_json_atomic(out_path, summ)
    raw = out_path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    loaded = json.loads(raw)
    assert loaded["windows"]["1-2 min"]["observed"]["sd"] is None
    assert loaded["windows"]["1-2 min"]["patient_90pi_coverage_pct"] is None


@pytest.mark.invariant
def test_iiv_vpc_multi_job_sharding_and_merge_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manifest + greedy balance + raw-reading shards + deferred noise match unsharded runs bit-for-bit."""
    t = np.arange(0.0, 2501.0, 1.0)
    rate = np.where((t >= 60.0) & (t < 150.0), 400.0, np.where((t >= 150.0) & (t < 2450.0), 14.0, 0.0))
    vol = np.r_[0.0, np.cumsum(rate[:-1] / 3600.0)]
    remi = np.where(t >= 60.0, 12.0, 0.0)
    hr_t = np.arange(0.0, 2501.0, 2.0)

    track_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    v_cands: list[tuple[dict[str, str], dict[str, str]]] = []
    # Include 4 non-empty cases with varied durations plus 1 legitimate empty-observation case (105: reading only at 1000 s
    # with opstart=2400 s -> seconds=940 s lies outside <600 s and >=1740 s).
    case_specs: list[tuple[int, int, float, np.ndarray, np.ndarray]] = [
        (101, 1100, 92.0, np.array([30.0, 140.0, 240.0, 420.0, 960.0]), np.array([92.0, 82.0, 74.0, 78.0, 80.0])),
        (102, 720, 88.0, np.array([30.0, 140.0, 240.0, 420.0, 660.0]), np.array([88.0, 78.0, 70.0, 74.0, 76.0])),
        (103, 1000, 96.0, np.array([30.0, 140.0, 240.0, 420.0, 860.0]), np.array([96.0, 86.0, 78.0, 82.0, 84.0])),
        (104, 680, 85.0, np.array([30.0, 140.0, 240.0, 420.0, 600.0]), np.array([85.0, 75.0, 67.0, 71.0, 73.0])),
        (105, 2400, 90.0, np.array([30.0, 1000.0]), np.array([90.0, 78.0])),
    ]
    for idx, (cid, opstart, _base_map, ct_arr, mbp_arr) in enumerate(case_specs):
        prefix = f"c{cid}_"
        track_store[prefix + "ppf_rate"] = (t, rate)
        track_store[prefix + "ppf_vol"] = (t, vol)
        track_store[prefix + "remi"] = (t, remi)
        track_store[prefix + "mac"] = (t, np.zeros_like(t))
        track_store[prefix + "n2o"] = (t, np.zeros_like(t))
        track_store[prefix + "mbp"] = (ct_arr, mbp_arr)
        track_store[prefix + "sbp"] = (ct_arr, mbp_arr + 34.0)
        track_store[prefix + "hr"] = (hr_t, np.full_like(hr_t, 72.0 + idx))
        case = {
            "caseid": str(cid),
            "subjectid": str(cid),
            "age": str(45 + 5 * idx),
            "sex": "M" if idx % 2 == 0 else "F",
            "height": "172",
            "weight": str(70 + 3 * idx),
            "asa": "2",
            "preop_htn": "0",
            "department": "General surgery",
            "approach": "Open",
            "position": "Supine",
            "anestart": "0",
            "aneend": "3000",
            "opstart": str(opstart),
            "opend": "2800",
            "intraop_ppf": "0",
            "intraop_ftn": "0",
            "intraop_mdz": "0",
            "intraop_epi": "0",
            "intraop_phe": "0",
            "intraop_eph": "0",
            "intraop_rbc": "0",
            "intraop_ffp": "0",
            "intraop_ebl": "0",
            "intraop_crystalloid": "500",
            "intraop_colloid": "0",
        }
        tracks = {
            "Orchestra/PPF20_RATE": prefix + "ppf_rate",
            "Orchestra/PPF20_VOL": prefix + "ppf_vol",
            "Orchestra/RFTN20_RATE": prefix + "remi",
            "Primus/MAC": prefix + "mac",
            "Primus/FIN2O": prefix + "n2o",
            "Solar8000/NIBP_MBP": prefix + "mbp",
            "Solar8000/NIBP_SBP": prefix + "sbp",
            "Solar8000/HR": prefix + "hr",
        }
        v_cands.append((case, tracks))

    m_tasks = [
        _synthetic_mover_vpc_payload(
            log_id=f"M_{lid}",
            age=50.0 + 4.0 * lid,
            sex="female" if lid == 0 else "male",
            bp_map=[84.0 - lid, 76.0 - lid, 78.0 - lid],
        )
        for lid in (0, 1, 2)
    ]

    fp = "deadbeef0123456789ab"
    load_vent_calls: list[bool] = []

    def _fake_collect_induction_tasks(**kw: Any) -> tuple[list[dict[str, Any]], None, None, None]:
        load_vent_calls.append(bool(kw.get("load_vent")))
        return list(m_tasks), None, None, None

    monkeypatch.setattr(iiv_vpc, "compute_source_fingerprint", lambda: fp)
    monkeypatch.setattr(iiv_vpc, "domain_cases", lambda *a, **kw: list(v_cands))
    monkeypatch.setattr(iiv_vpc, "numeric_track", track_store.__getitem__)
    monkeypatch.setattr(iiv_vpc, "collect_induction_tasks", _fake_collect_induction_tasks)

    # Verify prep["patient"] reuse never mutates prep["patient"].variability across replicates.
    prep_v = iiv_vpc._prepare_vitaldb_vpc_case(v_cands[0])
    assert prep_v is not None and not prep_v["empty"]
    orig_var = prep_v["patient"].variability
    orig_var_snap = copy.copy(orig_var)
    iiv_vpc._run_vitaldb_rep_shard((0, prep_v, 0, 2))
    assert prep_v["patient"].variability is orig_var
    assert prep_v["patient"].variability == orig_var_snap

    # Verify legitimate empty-observation VitalDB case screens as empty with 0 sim steps.
    scr_empty = iiv_vpc._screen_vitaldb_vpc_case(v_cands[4])
    assert scr_empty == {"caseid": 105, "empty": True, "n_steps": 0, "obs_windows": []}

    # 1. Build greedy load-balanced manifest.
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "iiv_vpc.py",
            "--build-manifest", str(manifest_path),
            "--num-shards", "2",
            "--workers", "1",
            "--cohort", "both",
        ],
    )
    iiv_vpc.main()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_fingerprint"] == fp
    assert manifest["num_shards"] == 2
    assert manifest["vitaldb"]["n_patients"] == 5
    assert manifest["vitaldb"]["expected_window_counts"] == {
        "1-2 min": 4,
        "2-5 min": 4,
        "lowest in 10 min": 4,
        "10 min before incision": 4,
    }
    assert sorted(cid for bucket in manifest["vitaldb"]["shards"] for cid in bucket) == [101, 102, 103, 104, 105]
    # Greedy LPT pairs largest+smallest non-empty cases ([101, 104] vs [103, 102, 105]) for tighter step balance.
    assert manifest["vitaldb"]["shards"] == [[101, 104], [103, 102, 105]]
    assert abs(manifest["vitaldb"]["shard_steps"][0] - manifest["vitaldb"]["shard_steps"][1]) == 40
    assert manifest["mover"]["n_patients"] == 3
    assert manifest["mover"]["log_ids"] == ["M_0", "M_1", "M_2"]
    assert manifest["mover"]["mover_protocol"] == iiv_vpc.MOVER_PROTOCOL

    # 2. Unsharded baseline with residual_sd=12.25.
    unsharded_out = tmp_path / "unsharded.json"
    unsharded_nn = tmp_path / "unsharded_nn.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "iiv_vpc.py",
            "--cohort", "both",
            "--vitaldb-reps", "2",
            "--mover-reps", "2",
            "--residual-sd", "12.25",
            "--workers", "1",
            "--output", str(unsharded_out),
            "--mover-no-noise-output", str(unsharded_nn),
        ],
    )
    iiv_vpc.main()

    # 3. Raw-reading shards without --residual-sd (zero dependency on READ_SD during simulation).
    s0 = tmp_path / "vitaldb_s0.json"
    s1 = tmp_path / "vitaldb_s1.json"
    m_shard = tmp_path / "mover.json"
    for k, spath in ((0, s0), (1, s1)):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "iiv_vpc.py",
                "--cohort", "vitaldb",
                "--vitaldb-reps", "2",
                "--workers", "1",
                "--shard-index", str(k),
                "--num-shards", "2",
                "--manifest", str(manifest_path),
                "--shard-output", str(spath),
            ],
        )
        iiv_vpc.main()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "iiv_vpc.py",
            "--cohort", "mover",
            "--mover-reps", "2",
            "--workers", "1",
            "--manifest", str(manifest_path),
            "--shard-output", str(m_shard),
        ],
    )
    iiv_vpc.main()

    # Confirm all MOVER collections used load_vent=True and shards use raw_readings_v1.
    assert load_vent_calls and all(load_vent_calls)
    d0 = json.loads(s0.read_text(encoding="utf-8"))
    dm = json.loads(m_shard.read_text(encoding="utf-8"))
    assert d0["format"] == iiv_vpc.SHARD_FORMAT_VERSION
    assert dm["format"] == iiv_vpc.SHARD_FORMAT_VERSION
    assert d0["phase8_execution_fingerprint"] == manifest["phase8_execution_fingerprint"]
    assert dm["phase8_execution_fingerprint"] == manifest["phase8_execution_fingerprint"]
    assert dm["mover_protocol"] == iiv_vpc.MOVER_PROTOCOL
    assert "residual_sd" not in d0 and "residual_sd" not in dm

    # 4. Deferred-noise merge with --residual-sd 12.25 + --manifest matches unsharded bit-for-bit.
    merged_out = tmp_path / "merged.json"
    merged_nn = tmp_path / "merged_nn.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "iiv_vpc.py",
            "--merge-shards", str(s1), str(s0),
            "--mover-shard", str(m_shard),
            "--manifest", str(manifest_path),
            "--residual-sd", "12.25",
            "--output", str(merged_out),
            "--mover-no-noise-output", str(merged_nn),
        ],
    )
    iiv_vpc.main()

    merged_data = json.loads(merged_out.read_text(encoding="utf-8"))
    unsharded_data = json.loads(unsharded_out.read_text(encoding="utf-8"))
    assert merged_data == unsharded_data
    assert json.loads(merged_nn.read_text(encoding="utf-8")) == json.loads(unsharded_nn.read_text(encoding="utf-8"))
    assert merged_data["vitaldb_tiva"]["n_patients"] == 5
    assert all(w["n"] == 4 for w in merged_data["vitaldb_tiva"]["windows"].values())
    assert merged_data["mover_tiva"]["mover_protocol"] == "full_recorded_inputs"


@pytest.mark.invariant
def test_iiv_vpc_merge_and_summary_reject_invalid_inputs(tmp_path: Path) -> None:
    """merge_shards and _summarize_vpc fail closed on bad rep counts, window keys, non-finite values, and stale provenance."""
    fp = "deadbeef0123456789ab"
    efp = "cafebabe0123456789ab"

    def _v_row(cid: int) -> dict[str, Any]:
        return {
            "caseid": cid,
            "empty": False,
            "obs": {w: -10.0 for w in iiv_vpc.VITALDB_VPC_WINDOWS},
            "typ": {w: -9.5 for w in iiv_vpc.VITALDB_VPC_WINDOWS},
            "used_seconds": [90.0, 240.0, 420.0, 960.0],
            "used_mask": [True, True, True, True],
            "n_all_times": 4,
            "incision_rel": 1000.0,
            "baseline_map": 92.0,
            "rep_readings": [[82.0, 74.0, 78.0, 80.0], [83.0, 75.0, 79.0, 81.0]],
        }

    def _m_row(lid: str) -> dict[str, Any]:
        return {
            "log_id": lid,
            "obs": {w: -10.0 for w in iiv_vpc.MOVER_VPC_WINDOWS},
            "typ": {w: -9.5 for w in iiv_vpc.MOVER_VPC_WINDOWS},
            "t_eval": [90.0, 180.0, 360.0],
            "baseline_map": 94.0,
            "rep_readings": [[84.0, 76.0, 78.0], [85.0, 77.0, 79.0]],
        }

    d0: dict[str, Any] = {
        "format": iiv_vpc.SHARD_FORMAT_VERSION,
        "cohort": "vitaldb",
        "shard_index": 0,
        "num_shards": 2,
        "source_fingerprint": fp,
        "phase8_execution_fingerprint": efp,
        "vitaldb_reps": 2,
        "rows": [_v_row(101), _v_row(104)],
    }
    d1: dict[str, Any] = {
        **d0,
        "shard_index": 1,
        "rows": [_v_row(102), _v_row(103)],
    }
    dm: dict[str, Any] = {
        "format": iiv_vpc.SHARD_FORMAT_VERSION,
        "cohort": "mover",
        "source_fingerprint": fp,
        "phase8_execution_fingerprint": efp,
        "mover_reps": 2,
        "mover_protocol": iiv_vpc.MOVER_PROTOCOL,
        "rows": [_m_row("M_0"), _m_row("M_1"), _m_row("M_2")],
    }
    manifest: dict[str, Any] = {
        "source_fingerprint": fp,
        "phase8_execution_fingerprint": efp,
        "num_shards": 2,
        "vitaldb": {
            "n_patients": 4,
            "cohort_caseids_sha256": iiv_vpc.cohort_caseids_sha256([101, 102, 103, 104]),
            "shards": [[101, 104], [102, 103]],
            "expected_window_counts": {w: 4 for w in iiv_vpc.VITALDB_VPC_WINDOWS},
        },
        "mover": {
            "n_patients": 3,
            "cohort_logids_sha256": iiv_vpc._logids_sha256(["M_0", "M_1", "M_2"]),
            "mover_protocol": iiv_vpc.MOVER_PROTOCOL,
            "log_ids": ["M_0", "M_1", "M_2"],
            "expected_window_counts": {w: 3 for w in iiv_vpc.MOVER_VPC_WINDOWS},
        },
    }

    def _dump(name: str, obj: dict[str, Any], *, allow_nan: bool = False) -> Path:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(obj, allow_nan=allow_nan), encoding="utf-8")
        return p

    s0 = _dump("s0", d0)
    s1 = _dump("s1", d1)
    m_shard = _dump("mover", dm)
    manifest_path = _dump("manifest", manifest)

    # Sanity check: uncorrupted synthetic shards merge cleanly.
    ok_out = tmp_path / "ok_merged.json"
    ok = iiv_vpc.merge_shards(
        [s0, s1], mover_shard_path=m_shard, manifest_path=manifest_path, output_path=ok_out, residual_sd=12.25
    )
    assert ok["status"] == "complete"

    # 1. Replicate count mismatch in shards and _summarize_vpc.
    with pytest.raises(ValueError, match="replicates != expected 100"):
        iiv_vpc.merge_shards(
            [_dump("reps_v0", {**d0, "vitaldb_reps": 100}), _dump("reps_v1", {**d1, "vitaldb_reps": 100})],
            output_path=tmp_path / "err_reps_v.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="replicates != expected 200"):
        iiv_vpc.merge_shards(
            [s0, s1],
            mover_shard_path=_dump("reps_m", {**dm, "mover_reps": 200}),
            output_path=tmp_path / "err_reps_m.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="5 replicates != expected 100"):
        iiv_vpc._summarize_vpc(
            [{"obs": {"1-2 min": -10.0}, "typ": {"1-2 min": -9.0}, "reps": [{"1-2 min": -8.0}] * 5}],
            iiv_vpc.VITALDB_VPC_WINDOWS,
            expected_reps=100,
        )

    # 2. Missing or extra replicate window keys in _summarize_vpc.
    for bad_rows in (
        [{"obs": {"1-2 min": -10.0, "2-5 min": -15.0}, "typ": {"1-2 min": -9.0, "2-5 min": -14.0},
          "reps": [{"1-2 min": -8.0, "2-5 min": -13.0}, {"1-2 min": -7.5}]}],
        [{"obs": {"1-2 min": -10.0}, "typ": {"1-2 min": -9.0},
          "reps": [{"1-2 min": -8.0}, {"1-2 min": -7.5, "2-5 min": -11.0}]}],
    ):
        with pytest.raises(ValueError, match="window keys"):
            iiv_vpc._summarize_vpc(bad_rows, iiv_vpc.VITALDB_VPC_WINDOWS, expected_reps=2)

    # 3. Non-finite readings in raw VitalDB/MOVER shards and _summarize_vpc.
    nan_rows = copy.deepcopy(d0["rows"])
    nan_rows[0]["rep_readings"][0][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        iiv_vpc.merge_shards(
            [_dump("nan_v", {**d0, "rows": nan_rows}, allow_nan=True), s1],
            output_path=tmp_path / "err_nan.json",
            residual_sd=12.25,
        )
    inf_rows = copy.deepcopy(dm["rows"])
    inf_rows[0]["rep_readings"][0][0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        iiv_vpc.merge_shards(
            [s0, s1],
            mover_shard_path=_dump("inf_m", {**dm, "rows": inf_rows}, allow_nan=True),
            output_path=tmp_path / "err_inf.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="finite"):
        iiv_vpc._summarize_vpc(
            [{"obs": {"1-2 min": -10.0}, "typ": {"1-2 min": -9.0}, "reps": [{"1-2 min": -8.0}, {"1-2 min": float("nan")}]}],
            iiv_vpc.VITALDB_VPC_WINDOWS,
            expected_reps=2,
        )

    # 4. Partial MOVER cohort, duplicate VitalDB caseid, and missing VitalDB shard.
    with pytest.raises(ValueError, match="MOVER n_patients=2 != manifest 3"):
        iiv_vpc.merge_shards(
            [s0, s1],
            mover_shard_path=_dump("partial_m", {**dm, "rows": dm["rows"][:2]}),
            manifest_path=manifest_path,
            output_path=tmp_path / "err_partial_m.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="Duplicate caseid"):
        iiv_vpc.merge_shards(
            [s0, _dump("dup_cid", {**d1, "rows": [d0["rows"][0]]})],
            output_path=tmp_path / "err_dup.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="Missing VitalDB shard"):
        iiv_vpc.merge_shards([s0], output_path=tmp_path / "err_missing.json", residual_sd=12.25)

    # 5. Mismatched source_fingerprint (shard and manifest).
    with pytest.raises(ValueError, match="source_fingerprint"):
        iiv_vpc.merge_shards(
            [s0, _dump("bad_fp_v", {**d1, "source_fingerprint": "other_fp"})],
            output_path=tmp_path / "err_fp_v.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="source_fingerprint"):
        iiv_vpc.merge_shards(
            [s0, s1],
            mover_shard_path=m_shard,
            manifest_path=_dump("bad_fp_man", {**manifest, "source_fingerprint": "other_fp"}),
            output_path=tmp_path / "err_fp_man.json",
            residual_sd=12.25,
        )

    # 6. Simplified or missing mover_protocol (MOVER shard and manifest).
    for label, proto_patch in (("simplified", {"mover_protocol": "propofol_remi_only"}), ("missing", {})):
        m_bad = {k: v for k, v in dm.items() if k != "mover_protocol"}
        m_bad.update(proto_patch)
        with pytest.raises(ValueError, match="mover_protocol"):
            iiv_vpc.merge_shards(
                [s0, s1],
                mover_shard_path=_dump(f"bad_proto_{label}", m_bad),
                manifest_path=manifest_path,
                output_path=tmp_path / f"err_proto_{label}.json",
                residual_sd=12.25,
            )
    with pytest.raises(ValueError, match="mover_protocol"):
        iiv_vpc.merge_shards(
            [s0, s1],
            mover_shard_path=m_shard,
            manifest_path=_dump(
                "bad_proto_man", {**manifest, "mover": {**manifest["mover"], "mover_protocol": "propofol_remi_only"}}
            ),
            output_path=tmp_path / "err_proto_man.json",
            residual_sd=12.25,
        )

    # 7. Mismatched phase8_execution_fingerprint (VitalDB shard, MOVER shard, and manifest).
    with pytest.raises(ValueError, match="phase8_execution_fingerprint"):
        iiv_vpc.merge_shards(
            [s0, _dump("bad_efp_v", {**d1, "phase8_execution_fingerprint": "0000other0000exec000"})],
            output_path=tmp_path / "err_efp_v.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="phase8_execution_fingerprint"):
        iiv_vpc.merge_shards(
            [s0, s1],
            mover_shard_path=_dump("bad_efp_m", {**dm, "phase8_execution_fingerprint": "0000other0000exec000"}),
            output_path=tmp_path / "err_efp_m.json",
            residual_sd=12.25,
        )
    with pytest.raises(ValueError, match="phase8_execution_fingerprint"):
        iiv_vpc.merge_shards(
            [s0, s1],
            mover_shard_path=m_shard,
            manifest_path=_dump("bad_efp_man", {**manifest, "phase8_execution_fingerprint": "0000other0000exec000"}),
            output_path=tmp_path / "err_efp_man.json",
            residual_sd=12.25,
        )


@pytest.mark.invariant
def test_compare_vitaldb_tiva_canonical_order_bootstrap_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restoring original candidate order after duration scheduling keeps compare_vitaldb_tiva bootstrap CIs invariant."""
    # Deliberately mix short and long durations (including untreated Open, supine cases that sort first by opend)
    # plus one excluded case so longest-first scheduling strictly permutes the candidate list.
    specs = [
        (201, 400, 1200, "0", "Laparoscopic", False, 1.2),
        (202, 500, 4800, "0", "Open", False, -6.5),
        (203, 950, 2000, "1", "Open", False, 4.1),
        (204, 300, 1100, "0", "Laparoscopic", True, 0.0),  # Excluded case
        (205, 450, 5400, "0", "Open", False, -2.8),
        (206, 700, 1800, "0", "Laparoscopic", False, 7.3),
        (207, 620, 4200, "0", "Open", False, -9.0),
        (208, 360, 1500, "0", "Laparoscopic", False, 3.4),
    ]
    candidates: list[tuple[dict[str, Any], dict[str, str]]] = []
    err_by_cid: dict[int, float] = {}
    excluded_cids: set[int] = set()
    for cid, opstart, opend, phe, approach, is_excl, err_val in specs:
        case = {
            "caseid": str(cid),
            "subjectid": str(cid),
            "anestart": "0",
            "opstart": str(opstart),
            "opend": str(opend),
            "approach": approach,
            "position": "Supine",
            "intraop_epi": "0",
            "intraop_phe": phe,
            "intraop_eph": "0",
        }
        candidates.append((case, {}))
        err_by_cid[cid] = err_val
        if is_excl:
            excluded_cids.add(cid)

    # Confirm duration sorting strictly changes candidate order.
    orig_cids = [int(c["caseid"]) for c, _ in candidates]
    dur_cids = [int(c["caseid"]) for c, _ in sorted(candidates, key=compare_vitaldb_tiva._work_duration, reverse=True)]
    assert dur_cids != orig_cids

    def _fake_eval(args: tuple[tuple[dict[str, Any], dict[str, str]], bool]) -> dict[str, Any]:
        (case, _tracks), _include_ares = args
        cid = int(case["caseid"])
        if cid in excluded_cids:
            return {"caseid": cid, "exclusion": "synthetic exclusion"}
        e = err_by_cid[cid]
        is_treated = case["intraop_phe"] != "0"
        proc = "Open, supine" if case["approach"] == "Open" else "Other"
        model_entry: dict[str, Any] = {
            "treated": is_treated,
            "procedure": proc,
            "primary": {"stats": [[3.0, 3.0 * e, 3.0 * (e * e + 4.0)], [2.0, 2.0 * e, 2.0 * (e * e + 2.0)]]},
            "ind_mae": abs(e) + 2.5,
            "ind_rmse": math.sqrt(e * e + 9.0),
            "ind_mdpe": -1.5 * e,
            "ind_mdape": abs(1.5 * e) + 4.0,
            "course": {"1-2 min": (-12.0, -12.0 + 0.5 * e), "lowest in 10 min": (-25.0, -25.0 + e)},
            "hr": {"median_error": 0.6 * e},
        }
        if not is_treated and proc == "Open, supine":
            model_entry["before_incision"] = {
                "map": {"observed": 72.0, "predicted": 72.0 + 0.5 * e},
                "hr": {"observed": 64.0, "predicted": 64.0 + 0.2 * e},
            }
            model_entry["maintenance"] = {
                "map": {"observed": 84.0, "predicted": 84.0 + e},
                "hr": {"observed": 70.0, "predicted": 70.0 + 0.4 * e},
            }
        return {"caseid": cid, "age": 55.0, "models": {"anasim_default": model_entry}}

    monkeypatch.setattr(compare_vitaldb_tiva, "_evaluate_case", _fake_eval)

    # Canonical reference evaluated strictly in original candidate order (no duration sorting).
    ref_rows = [
        res
        for cand in candidates
        if "exclusion" not in (res := _fake_eval((cand, False)))
    ]
    _, ref_payload = compare_vitaldb_tiva._render_report(ref_rows, compare_vitaldb_tiva.Counter({"synthetic exclusion": 1}), len(candidates))

    # Actual _evaluate_candidates schedules longest-first and restores original index order.
    got_rows, got_excl = compare_vitaldb_tiva._evaluate_candidates(candidates, include_ares=False, workers=1)
    assert [r["caseid"] for r in got_rows] == [r["caseid"] for r in ref_rows]
    assert dict(got_excl) == {"synthetic exclusion": 1}
    _, got_payload = compare_vitaldb_tiva._render_report(got_rows, got_excl, len(candidates))
    assert got_payload == ref_payload

    # Non-vacuity check: leaving rows in duration-sorted order changes the bootstrap 95% CIs.
    permuted_rows = [
        res
        for cand in sorted(candidates, key=compare_vitaldb_tiva._work_duration, reverse=True)
        if "exclusion" not in (res := _fake_eval((cand, False)))
    ]
    _, perm_payload = compare_vitaldb_tiva._render_report(permuted_rows, got_excl, len(candidates))
    assert perm_payload["models"]["anasim_default"]["ind_map_err"] != ref_payload["models"]["anasim_default"]["ind_map_err"]


@pytest.mark.invariant
def test_override_context_prevents_worker_contamination() -> None:
    """Unconditional override reset prevents stale worker overrides from leaking into default replays."""
    from anasim.patient.pd import anesthesia as anesthesia_pd
    from validation.vitaldb import vitaldb_replay as vr_mod
    from validation.vitaldb.vitaldb_replay import (
        apply_hemo_override,
        hemo_override_context,
    )

    spec = PatientSpec(age=40.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=75.0)
    u_prop = np.zeros(181, dtype=float)
    u_prop[:30] = 2.0 * 75.0 / 30.0
    u_remi = np.zeros(181, dtype=float)

    clean = replay_hemo_anasim(spec, u_prop, u_remi, hemo_overrides=None, concomitant_opioids=False)
    # Simulate a dirty worker left with a strong override before a default (None) replay.
    apply_hemo_override({"prop_symp_hr_emax": -0.15})
    try:
        overridden = replay_hemo_anasim(
            spec, u_prop, u_remi, hemo_overrides={"prop_symp_hr_emax": -0.15}, concomitant_opioids=False
        )
        assert float(overridden["hr"][-1]) < float(clean["hr"][-1]) - 3.0
        apply_hemo_override({"prop_symp_hr_emax": -0.15})
        after_dirty = replay_hemo_anasim(spec, u_prop, u_remi, hemo_overrides=None, concomitant_opioids=False)
        assert float(after_dirty["hr"][-1]) == pytest.approx(float(clean["hr"][-1]), abs=1e-9)

        # Invalid override mid-context must not leak partial module globals or stale init hooks.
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
    assert vr_mod._ACTIVE_HEMO_OVERRIDE is None
    # Entering/exiting a default context after reset must NOT resurrect any prior override.
    with hemo_override_context(None):
        pass
    assert vr_mod._ACTIVE_HEMO_OVERRIDE is None
    after_reset = replay_hemo_anasim(spec, u_prop, u_remi, hemo_overrides=None, concomitant_opioids=False)
    assert float(after_reset["hr"][-1]) == pytest.approx(float(clean["hr"][-1]), abs=1e-9)


# Manuscript closed-loop coupling ablations ------------------------------------


@pytest.mark.invariant
def test_closed_loop_demo_single_link_ablations_isolate_deferred_pending_hemo() -> None:
    """Single-link ablations in run_closed_loop_demo isolate each link and wrap _apply_hemodynamics on deferred boluses."""
    cld = pytest.importorskip("manuscript.scripts.run_closed_loop_demo")

    def _fresh_engine(mode: str) -> SimulationEngine:
        pat = Patient(age=50.0, weight=75.0, height=175.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
        eng = SimulationEngine(pat, SimulationConfig(mode="awake", dt=1.0, rng_seed=1))
        cld._apply_plant_coupling(eng, mode)
        eng.start()
        return eng

    # 1. no_alb_only pins propofol effect_input_fraction to 1.0 without disabling CO/BV/temp or Pit.
    eng_alb = _fresh_engine("no_alb_only")
    eng_alb.pk["propofol"].effect_input_fraction = 1.4
    eng_alb.pk["propofol"].step(1.0, 0.0)
    assert eng_alb.pk["propofol"].effect_input_fraction == pytest.approx(1.0)
    assert eng_alb.hemo.config.paw_transmission > 0.0

    # 2. no_co_bv_shed_only isolates deferred _pending_hemo -> _apply_hemodynamics on rocuronium bolus:
    #    CO/BV and shed-blood are ablated, while core temperature scaling and albumin remain intact.
    eng_cb = _fresh_engine("no_co_bv_shed_only")
    roc_cb = eng_cb.pk["roc"]
    roc_cb._pending_hemo = (0.7, 0.6, 0.5, None, 34.5, None, None)
    eng_cb.give_drug_bolus("rocuronium", 40.0)
    roc_cb.step(1.0, 0.0)
    assert roc_cb.v1 == pytest.approx(roc_cb.v1_base)
    assert roc_cb._renal_perfusion == pytest.approx(1.0)
    assert roc_cb._temp_c == pytest.approx(34.5)
    assert roc_cb._temp_met_scale < 1.0
    assert roc_cb.cl2 == pytest.approx(roc_cb.cl2_base * roc_cb._temp_dist_scale)
    c1_before_bleed = roc_cb.state.c1
    roc_cb.remove_blood(0.5, 5.0)
    assert roc_cb.state.c1 == pytest.approx(c1_before_bleed)
    eng_cb.pk["propofol"].effect_input_fraction = 1.35
    eng_cb.pk["propofol"].step(1.0, 0.0)
    assert eng_cb.pk["propofol"].effect_input_fraction == pytest.approx(1.35)

    # 3. no_temp_only isolates deferred _pending_hemo -> _apply_hemodynamics on rocuronium bolus:
    #    temperature stays at 37 C / unit scale, while CO/BV and shed-blood remain active.
    eng_tmp = _fresh_engine("no_temp_only")
    roc_tmp = eng_tmp.pk["roc"]
    roc_tmp._pending_hemo = (0.7, 0.6, 0.5, None, 34.5, None, None)
    eng_tmp.give_drug_bolus("rocuronium", 40.0)
    roc_tmp.step(1.0, 0.0)
    assert roc_tmp._temp_c == pytest.approx(37.0)
    assert roc_tmp._temp_met_scale == pytest.approx(1.0)
    assert roc_tmp.v1 < roc_tmp.v1_base
    assert roc_tmp._renal_perfusion == pytest.approx(0.5)
    assert roc_tmp.cl1 < roc_tmp.cl1_base
    c1_before = roc_tmp.state.c1
    roc_tmp.remove_blood(0.5, 5.0)
    assert roc_tmp.state.c1 < c1_before

    # 4. no_pit_only zeros Pit transmission while keeping PK/albumin intact.
    eng_pit = _fresh_engine("no_pit_only")
    assert eng_pit.hemo.config.paw_transmission == 0.0
    assert eng_pit.hemo.config.alpha_peep == 0.0

    # 5. no_pneumo_only leaves Pit transmission and PK/albumin intact (pneumo is skipped at runtime).
    eng_pn = _fresh_engine("no_pneumo_only")
    assert eng_pn.hemo.config.paw_transmission > 0.0
    assert eng_pn.hemo.config.alpha_peep > 0.0
    assert cld.ARM_SPECS["no_pneumo_only_cl"][0] == "no_pneumo_only"
