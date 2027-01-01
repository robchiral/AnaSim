"""Dexmedetomidine (Precedex) PK, PD, physiological, clinical, and invariant tests."""

from __future__ import annotations

import copy
import itertools
import math

import pytest

from anasim.core.projection import sync_state_from_models
from anasim.core.state import SimulationConfig
from anasim.extracorporeal.sequestration import (
    SEQUESTRATION_SPECS,
    CircuitSequestration,
)
from anasim.patient.patient import Patient
from anasim.patient.pk_models import DexmedetomidinePK
from anasim.physiology.hemodynamics import HemodynamicModel
from anasim.physiology.respiration import RespiratoryModel
from anasim.physiology.thermal import (
    dex_shivering_shift_c,
    dex_vasoconstriction_shift_c,
)


def _awake(engine_factory, advance_time, *, tci_enabled: bool = True, **patient):
    engine = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=tci_enabled, rng_seed=3),
        start=True,
        **patient,
    )
    engine.set_airway_mode("Mask")
    engine.set_fgf(8.0, 0.0)
    advance_time(engine, 30.0, dt=1.0, monitors=False)
    return engine


def _settle_dex_steady(
    engine,
    advance_time,
    target_ng_ml: float,
    settle_s: float = 300.0,
    dt: float = 4.0,
) -> None:
    """Pre-equilibrate dexmedetomidine compartments to target_ng_ml and settle coupled physiology."""
    pk = engine.pk["dexmedetomidine"]
    for attr in ("c1", "c2", "c3", "ce", "ce_response", "ce_cv", "ce_hr", "ce_vasc"):
        setattr(pk.state, attr, target_ng_ml)
    # Settle hemodynamic CO first over a brief phase, then hold steady infusion at the new clearance.
    probe_s = min(120.0, 0.5 * settle_s)
    engine.infusion_rates["dexmedetomidine"] = target_ng_ml * pk.cl1 / 60.0
    advance_time(engine, probe_s, dt=dt, monitors=False)
    for attr in ("c1", "c2", "c3", "ce", "ce_response", "ce_cv", "ce_hr", "ce_vasc"):
        setattr(pk.state, attr, target_ng_ml)
    rem_s = settle_s - probe_s
    tail_s = 360.0 if target_ng_ml > 2.0 else 240.0
    if rem_s > tail_s and target_ng_ml <= 6.0 and engine.state.propofol_ce == 0.0 and engine.state.mac == 0.0:
        # Fast-forward baroreflex setpoint adaptation directly before final coupled settle.
        fast_s = rem_s - tail_s
        n_fast = int(fast_s // 10.0)
        co_ref = max(0.5, engine.hemo.base_co_l_min)
        rate = target_ng_ml * pk.cl1 / 60.0
        for _ in range(n_fast):
            if target_ng_ml > 2.0:
                rs = engine.resp.step(
                    10.0, 0.0, 0.0, fio2=1.0, ce_dex=pk.state.ce, cardiac_output=engine.hemo.state.co,
                )
                pa_co2, pao2 = rs.pa_co2, rs.p_arterial_o2
                st = engine.hemo.step(
                    10.0, 0.0, 0.0, engine.state.nore_ce, -2.0, pa_co2, pao2,
                    ce_dex_cv=pk.state.ce_cv, ce_dex_vasc=pk.state.ce_vasc, ce_dex_hr=pk.state.ce_hr,
                )
                pk.update_hemodynamics(1.0, st.co / co_ref)
                pk.step(10.0, rate)
            else:
                st = engine.hemo.step(
                    10.0, 0.0, 0.0, 0.25, -2.0, engine.state.pa_co2, engine.state.pao2,
                    ce_dex_cv=target_ng_ml, ce_dex_vasc=target_ng_ml, ce_dex_hr=target_ng_ml,
                )
                pk.update_hemodynamics(1.0, st.co / co_ref)
        rem_s -= n_fast * 10.0
    if target_ng_ml <= 2.0:
        for attr in ("c1", "c2", "c3", "ce", "ce_response", "ce_cv", "ce_hr", "ce_vasc"):
            setattr(pk.state, attr, target_ng_ml)
        engine.infusion_rates["dexmedetomidine"] = target_ng_ml * pk.cl1 / 60.0
    else:
        engine.infusion_rates["dexmedetomidine"] = rate if rem_s < settle_s - probe_s else target_ng_ml * pk.cl1 / 60.0
    advance_time(engine, rem_s, dt=max(dt, 10.0) if rem_s > 300.0 else dt, monitors=False)


def _bisect(fn, target: float, hi: float = 6.0, *, increasing: bool = True) -> float:
    lo = 0.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if (fn(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.clinical
def test_dexmedetomidine_pk_covariates_bolus_and_co_clearance():
    """Hannivoort 2015 distribution and 4 h CSHT, Bloor 1992 2 mcg/kg bolus Cp at 10 and 60 min,
    Morse 2020 obese lean-weight clearance, Dutta 2000 cardiac-output feedback, De Wolf 2001 renal
    preservation, and Weerink 2017 severe hepatic impairment (53% CL).
    """
    normal = DexmedetomidinePK(Patient(age=35, weight=70, height=176, sex="male"))
    vss = normal.v1 + normal.v2 + normal.v3
    assert 80.0 <= vss <= 88.0

    # 4 h constant infusion -> 50% plasma decrement time (Hannivoort 2015: ~50-53 min).
    pk_csht = DexmedetomidinePK(Patient(age=35, weight=70, height=176, sex="male"))
    rate_ug_s = 0.7 * 70.0 / 3600.0
    for _ in range(4 * 60):
        pk_csht.step(60.0, rate_ug_s)
    c0 = pk_csht.state.c1
    t_half_min = 0.0
    for m in range(1, 240):
        pk_csht.step(60.0, 0.0)
        if pk_csht.state.c1 <= 0.5 * c0:
            t_half_min = float(m)
            break
    assert 40.0 <= t_half_min <= 62.0

    # Bloor 1992: 2 mcg/kg over 2 min -> Cp ~2.35 ng/mL at 10 min, ~0.60 ng/mL at 60 min (coupled with CO feedback).
    bloor_pat = Patient(age=24, weight=75, height=177, sex="male")
    pk_bloor = DexmedetomidinePK(bloor_pat)
    hemo_bloor = HemodynamicModel(bloor_pat)
    co0 = hemo_bloor.state.co
    for _ in range(120):
        st = hemo_bloor.step(
            1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0,
            ce_dex_cv=pk_bloor.state.ce_cv, ce_dex_vasc=pk_bloor.state.ce_vasc, ce_dex_hr=pk_bloor.state.ce_hr,
        )
        pk_bloor.update_hemodynamics(1.0, st.co / co0)
        pk_bloor.step(1.0, 2.0 * 75.0 / 120.0)
    for sec in range(1, 60 * 60 + 1):
        st = hemo_bloor.step(
            1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0,
            ce_dex_cv=pk_bloor.state.ce_cv, ce_dex_vasc=pk_bloor.state.ce_vasc, ce_dex_hr=pk_bloor.state.ce_hr,
        )
        pk_bloor.update_hemodynamics(1.0, st.co / co0)
        pk_bloor.step(1.0, 0.0)
        if sec == 10 * 60:
            assert 1.4 <= pk_bloor.state.c1 <= 3.0
    assert 0.45 <= pk_bloor.state.c1 <= 0.85

    # Obese adult (BMI 39): clearance scales with lean weight rather than TBW^0.75.
    obese = DexmedetomidinePK(Patient(age=40, weight=120, height=175, sex="male"))
    tbw_scale = (120.0 / 70.0) ** 0.75
    assert obese.cl1 / normal.cl1 < 0.90 * tbw_scale
    assert (obese.v1 + obese.v2 + obese.v3) > vss

    # Renal failure preserves clearance (De Wolf 2001); hepatic impairment halves it (Weerink 2017).
    renal = DexmedetomidinePK(Patient(age=49, weight=70, height=176, sex="male", renal_function=0.15))
    hepatic = DexmedetomidinePK(Patient(age=45, weight=70, height=176, sex="male", hepatic_function=0.5))
    assert renal.cl1 == pytest.approx(normal.cl1, rel=0.01)
    assert 0.50 <= hepatic.cl1 / normal.cl1 <= 0.56

    # Dutta 2000: -19% cardiac output (5.6 -> 4.5 L/min) reduces clearance by ~12%.
    cl_base = normal.cl1
    normal.update_hemodynamics(1.0, 4.5 / 5.6)
    assert 0.84 <= normal.cl1 / cl_base <= 0.91


@pytest.mark.parametrize("mode", ["plasma", "effect_site"])
def test_dexmedetomidine_tci_tracking_and_csht(engine_factory, advance_time, measure_decay, mode):
    """TCI tracks 1.0 ng/mL cleanly in plasma and effect-site modes with physiological CSHT
    and uses awake reference clearances (no 0.82 GA cardiac-output bias)."""
    eng = _awake(engine_factory, advance_time, age=35, weight=70, height=175)
    eng.enable_tci("dexmedetomidine", 1.0, mode=mode)
    ref_pk = DexmedetomidinePK(eng.patient)
    assert eng.tci["dexmedetomidine"].pk_model.cl1 == pytest.approx(ref_pk.cl1, rel=1e-6)
    peak_ce = 0.0
    duration_min = 12 if mode == "effect_site" else 30
    for _ in range(duration_min):
        advance_time(eng, 60.0, dt=2.0, monitors=False)
        peak_ce = max(peak_ce, eng.state.dexmedetomidine_ce)
    assert 0.85 <= eng.state.dexmedetomidine_ce <= 1.25
    assert peak_ce < 1.50
    csht = measure_decay(eng.prediction_model("dexmedetomidine"), max_seconds=7200)
    assert 8.0 <= csht <= 65.0


@pytest.mark.clinical
def test_dexmedetomidine_ecmo_sequestration_dallefeld():
    """Dallefeld 2020 (ex vivo): fresh 1.8 m^2 PMP ECMO circuit extracts dexmedetomidine, with AnaSim circuit-age passivation by 12 h."""
    assert "dexmedetomidine" in SEQUESTRATION_SPECS
    pk = DexmedetomidinePK(Patient(age=40, weight=70, height=175, sex="male"))
    seq = CircuitSequestration()
    pk.state.c1 = 1.0
    m0 = pk.state.c1 * pk.v1
    seq.step(60.0, 4.0, {"dexmedetomidine": pk}, membrane_area_m2=1.8, active=True)
    m1 = pk.state.c1 * pk.v1
    fresh_cl = -pk.v1 * math.log(m1 / m0)
    assert 0.16 <= fresh_cl / pk.cl1 <= 0.28

    seq.circuit_age_s = 12.0 * 3600.0
    pk.state.c1 = 1.0
    m2 = pk.state.c1 * pk.v1
    seq.step(60.0, 4.0, {"dexmedetomidine": pk}, membrane_area_m2=1.8, active=True)
    m3 = pk.state.c1 * pk.v1
    late_cl = -pk.v1 * math.log(m3 / m2)
    assert late_cl / pk.cl1 < 0.05


@pytest.mark.clinical
def test_dexmedetomidine_biphasic_steady_state_hemodynamics(engine_factory, advance_time):
    """Ebert 2000 / Snapir 2006 / Frölich 2011: low steady Cp (0.8 ng/mL) causes sympatholytic
    hypotension and bradycardia with preserved SV, while high steady Cp (~5.0 ng/mL) raises
    MAP, SVR, and PVR and lowers CO.
    """
    base_eng = _awake(engine_factory, advance_time, age=24, weight=78, height=177, sex="male")
    b_map, b_hr, b_sv, b_co, b_svr, b_pvr = (
        base_eng.state.map,
        base_eng.state.hr,
        base_eng.state.sv,
        base_eng.state.co,
        base_eng.state.svr,
        base_eng.hemo.state.pvr,
    )

    eng_low = copy.deepcopy(base_eng)
    _settle_dex_steady(eng_low, advance_time, 0.8, settle_s=1800.0, dt=5.0)
    assert -0.18 <= (eng_low.state.map / b_map - 1.0) <= -0.08
    assert -0.22 <= (eng_low.state.hr / b_hr - 1.0) <= -0.06
    assert abs(eng_low.state.sv / b_sv - 1.0) <= 0.10

    eng_hi = copy.deepcopy(base_eng)
    _settle_dex_steady(eng_hi, advance_time, 5.0, settle_s=1800.0, dt=5.0)
    assert 0.03 <= (eng_hi.state.map / b_map - 1.0) <= 0.20
    assert 0.40 <= (eng_hi.state.svr / b_svr - 1.0) <= 0.90
    assert -0.42 <= (eng_hi.state.co / b_co - 1.0) <= -0.22
    assert (eng_hi.hemo.state.pvr / b_pvr - 1.0) >= 0.60


@pytest.mark.clinical
def test_dexmedetomidine_biphasic_bolus_bloor(engine_factory, advance_time):
    """Bloor 1992: biphasic 2.0 mcg/kg 2-min bolus (acute pressor peak, early bradycardia,
    late hypotension) vs monophasic 0.5 mcg/kg bolus.
    """
    base_bol = _awake(engine_factory, advance_time, age=28, weight=75, height=176, sex="male")
    eng_bol = copy.deepcopy(base_bol)
    base_map, base_hr = eng_bol.state.map, eng_bol.state.hr
    eng_bol.infusion_rates["dexmedetomidine"] = 2.0 * 75.0 / 120.0
    peak_map, min_hr_early = base_map, base_hr
    for _ in range(120):
        advance_time(eng_bol, 1.0, dt=1.0, monitors=False)
        peak_map = max(peak_map, eng_bol.state.map)
        min_hr_early = min(min_hr_early, eng_bol.state.hr)
    eng_bol.infusion_rates["dexmedetomidine"] = 0.0
    for sec in range(1, 301):
        advance_time(eng_bol, 1.0, dt=1.0, monitors=False)
        peak_map = max(peak_map, eng_bol.state.map)
        if sec <= 180:
            min_hr_early = min(min_hr_early, eng_bol.state.hr)
    nadir_map = eng_bol.state.map
    # Advance coupled full engine 15 min past peak, then fast-forward PK+hemo through the 140-min washout nadir.
    for _ in range(8):
        advance_time(eng_bol, 120.0, dt=4.0, monitors=False)
        nadir_map = min(nadir_map, eng_bol.state.map)
    pk_b = eng_bol.pk["dexmedetomidine"]
    hemo_b = eng_bol.hemo
    co_ref = max(0.5, hemo_b.base_co_l_min)
    for _ in range(62 * 12):
        st = hemo_b.step(
            10.0, 0.0, 0.0, 0.25, -2.0, eng_bol.state.pa_co2, eng_bol.state.pao2,
            ce_dex_cv=pk_b.state.ce_cv, ce_dex_vasc=pk_b.state.ce_vasc, ce_dex_hr=pk_b.state.ce_hr,
        )
        pk_b.update_hemodynamics(1.0, st.co / max(0.5, co_ref))
        pk_b.step(10.0, 0.0)
        nadir_map = min(nadir_map, st.map)
    assert 0.14 <= (peak_map / base_map - 1.0) <= 0.34
    assert -0.32 <= (nadir_map / base_map - 1.0) <= -0.15
    assert (min_hr_early / base_hr - 1.0) <= -0.18

    eng_low = copy.deepcopy(base_bol)
    eng_low.infusion_rates["dexmedetomidine"] = 0.5 * 75.0 / 120.0
    peak_low = eng_low.state.map
    for _ in range(120):
        advance_time(eng_low, 1.0, dt=1.0, monitors=False)
        peak_low = max(peak_low, eng_low.state.map)
    eng_low.infusion_rates["dexmedetomidine"] = 0.0
    for _ in range(180):
        advance_time(eng_low, 1.0, dt=1.0, monitors=False)
        peak_low = max(peak_low, eng_low.state.map)
    assert (peak_low / base_map - 1.0) < 0.12


@pytest.mark.clinical
def test_dexmedetomidine_atropine_rebound_lawrence(engine_factory, advance_time):
    """Lawrence and De Lange 1997: atropine reverses dexmedetomidine bradycardia with a
    transient pressor rebound.
    """
    eng_atr = _awake(engine_factory, advance_time, age=40, weight=75, height=175)
    eng_atr.infusion_rates["dexmedetomidine"] = 2.0 * 75.0 / 300.0
    advance_time(eng_atr, 300.0, dt=2.0, monitors=False)
    eng_atr.infusion_rates["dexmedetomidine"] = 0.0
    advance_time(eng_atr, 120.0, dt=1.0, monitors=False)
    pre_hr, pre_map = eng_atr.state.hr, eng_atr.state.map
    eng_atr.give_drug_bolus("atropine", 0.5)
    peak_hr, peak_map_atr = pre_hr, pre_map
    for _ in range(180):
        advance_time(eng_atr, 1.0, dt=1.0, monitors=False)
        peak_hr = max(peak_hr, eng_atr.state.hr)
        peak_map_atr = max(peak_map_atr, eng_atr.state.map)
    assert peak_hr - pre_hr >= 15.0
    assert peak_map_atr - pre_map >= 8.0


@pytest.mark.clinical
def test_dexmedetomidine_baroreflex_dissociation_ebert(engine_factory, advance_time):
    """Ebert 2000 Fig. 8: at 1.3 ng/mL, pressor bradycardic R-R interval slope (ms/mmHg) is
    potentiated while depressor tachycardic response to acute hemorrhage remains intact.
    """
    base_eng = _awake(engine_factory, advance_time, age=24, weight=78, height=177, sex="male")

    def _pressor_rr_slope(eng) -> float:
        b_hr, b_map = eng.state.hr, eng.state.map
        eng.give_drug_bolus("phenyl", 200.0)
        min_hr, max_map = b_hr, b_map
        for _ in range(120):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            min_hr = min(min_hr, eng.state.hr)
            max_map = max(max_map, eng.state.map)
        return (60000.0 / max(20.0, min_hr) - 60000.0 / b_hr) / max(1.0, max_map - b_map)

    slope0 = _pressor_rr_slope(copy.deepcopy(base_eng))
    eng_dex = copy.deepcopy(base_eng)
    _settle_dex_steady(eng_dex, advance_time, 1.3, settle_s=1800.0, dt=5.0)
    slope1 = _pressor_rr_slope(eng_dex)
    assert slope1 / max(1e-6, slope0) >= 1.25

    # Steady-setpoint pressor dRR/dMAP rises monotonically across low-to-high ce_dex_cv (0 -> 1.3).
    unit_slopes = []
    for ce in (0.0, 0.064, 0.2, 0.364, 1.3):
        h = copy.deepcopy(base_eng.hemo)
        for _ in range(240):
            s0 = h.step(10.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=ce, ce_dex_vasc=ce, ce_dex_hr=ce)
        for _ in range(60):
            h._baro_setpoint = s0.map - 25.0
            h._prev_map = s0.map
            s2 = h.step(0.5, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=ce, ce_dex_vasc=ce, ce_dex_hr=ce)
        unit_slopes.append((60000.0 / s2.hr - 60000.0 / s0.hr) / 25.0)
    assert all(b > a for a, b in itertools.pairwise(unit_slopes))

    eng_hem = copy.deepcopy(base_eng)
    _settle_dex_steady(eng_hem, advance_time, 1.0, settle_s=1800.0, dt=5.0)
    hr_pre = eng_hem.state.hr
    eng_hem.hemo.add_volume(-650.0)
    advance_time(eng_hem, 120.0, dt=1.0, monitors=False)
    assert eng_hem.state.hr - hr_pre >= 2.0


@pytest.mark.clinical
def test_dexmedetomidine_unmasks_alpha2b_pressor_under_ga(engine_factory, advance_time):
    """Talke 2003 / Talke and Stapelfeldt 2006: under GA where sympathetic tone is suppressed,
    dexmedetomidine raises blood pressure via peripheral alpha-2B vasoconstriction without tachycardia.
    """
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", tci_enabled=True, rng_seed=3),
        start=True, age=26, weight=68, height=173, sex="male",
    )
    eng.enable_tci("propofol", 3.5, mode="effect_site")
    eng.enable_tci("remi", 3.0, mode="effect_site")
    advance_time(eng, 2.0 * 60.0, dt=2.0, monitors=False)
    pre_sbp, pre_map, pre_hr = eng.state.sbp, eng.state.map, eng.state.hr
    _settle_dex_steady(eng, advance_time, 1.2)
    assert eng.state.sbp - pre_sbp >= 8.0
    assert eng.state.map - pre_map >= 6.0
    assert eng.state.hr - pre_hr <= 2.0


@pytest.mark.clinical
def test_dexmedetomidine_bis_curve_arousal_age_loc_and_remi_dissociation(engine_factory, advance_time):
    """Colin 2017a / Kasuya 2009 / Kaskinoro 2011 solo BIS curve and reversible arousal on noxious
    stimulation, plus Weerink 2019 age-dependent LOC and dexmedetomidine-remifentanil dissociation
    (zero clinical tolerance shift, strong EEG synergy).
    """
    base_eng = _awake(engine_factory, advance_time, age=30, weight=70, height=175)
    assert base_eng.response.loss_of_response(0.0, 4.0, ce_dex=2.0) == pytest.approx(
        base_eng.response.loss_of_response(0.0, 0.0, ce_dex=2.0), abs=1e-6,
    )
    assert base_eng.response.tolerance(0.0, 4.0, ce_dex=2.0) == pytest.approx(
        base_eng.response.tolerance(0.0, 0.0, ce_dex=2.0), abs=1e-6,
    )

    bis_pts: dict[float, float] = {}
    eng_2 = None
    for target in (0.6, 1.2, 2.0, 4.0):
        eng_t = copy.deepcopy(base_eng)
        _settle_dex_steady(eng_t, advance_time, target, settle_s=180.0)
        bis_pts[target] = eng_t.state.bis
        if target == 2.0:
            eng_2 = eng_t
    assert 68.0 <= bis_pts[0.6] <= 84.0
    assert 58.0 <= bis_pts[1.2] <= 74.0
    assert 48.0 <= bis_pts[2.0] <= 64.0
    assert 34.0 <= bis_pts[4.0] <= 50.0
    assert eng_2 is not None
    bis_quiet = eng_2.state.bis
    assert eng_2.state.loc < 0.35

    # Adding remifentanil deepens BIS on a clone without increasing solo dex LOC.
    eng_remi = copy.deepcopy(eng_2)
    eng_remi.enable_tci("remi", 4.0, mode="effect_site")
    advance_time(eng_remi, 5.0 * 60.0, dt=5.0, monitors=False)
    assert bis_quiet - eng_remi.state.bis >= 12.0
    assert eng_remi.state.loc == pytest.approx(eng_2.state.loc, abs=0.05)

    # Reversible BIS arousal on stimulation under solo dexmedetomidine.
    eng_2.start_disturbance("stim_intubation_pulse")
    bis_peak = bis_quiet
    for _ in range(90):
        advance_time(eng_2, 1.0, dt=1.0, monitors=False)
        bis_peak = max(bis_peak, eng_2.state.bis)
    eng_2.stop_disturbance()
    advance_time(eng_2, 5.0 * 60.0, dt=5.0, monitors=False)
    assert bis_peak - bis_quiet >= 12.0
    assert bis_peak - eng_2.state.bis >= 10.0

    # Weerink 2019: rousable at 1.0 ng/mL (35 y) and marked age sensitivity at 2.5 ng/mL (20 vs 65 y).
    e1 = _awake(engine_factory, advance_time, age=35, weight=70, height=175)
    _settle_dex_steady(e1, advance_time, 1.0, settle_s=180.0)
    e20 = _awake(engine_factory, advance_time, age=20, weight=70, height=175)
    _settle_dex_steady(e20, advance_time, 2.5, settle_s=180.0)
    e65 = _awake(engine_factory, advance_time, age=65, weight=70, height=175)
    _settle_dex_steady(e65, advance_time, 2.5, settle_s=180.0)
    assert e1.state.loc < 0.25
    assert e65.state.loc - e20.state.loc >= 0.15
    assert e65.state.loc < 0.80


@pytest.mark.clinical
def test_dexmedetomidine_sparing_mac_vs_mac_bar_and_propofol(engine_factory):
    """Fragen and Fitzgerald 1999 pure sevoflurane MAC (-17% at 0.70 ng/mL) vs Yuan 2025
    MAC-BAR (-38% at 0.30, -60% at 0.60 ng/mL), plus Le Guen 2014 BIS-50 propofol sparing (-29%)
    and Dutta 2001 propofol LOC50 sparing (-41% at 0.66 ng/mL).
    """
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=3), start=True)
    mac0 = _bisect(lambda m: eng.response.tolerance(0.0, 0.0, mac_sevo=m, intensity=1.25, ce_dex=0.0), 0.5)
    mac07 = _bisect(lambda m: eng.response.tolerance(0.0, 0.0, mac_sevo=m, intensity=1.25, ce_dex=0.70), 0.5)
    bar0 = _bisect(
        lambda m: eng.response.stimulus_response_fractions(0.0, 0.0, mac_sevo=m, intensity=1.25, ce_dex=0.0)[0],
        0.5,
        increasing=False,
    )
    bar03 = _bisect(
        lambda m: eng.response.stimulus_response_fractions(0.0, 0.0, mac_sevo=m, intensity=1.25, ce_dex=0.30)[0],
        0.5,
        increasing=False,
    )
    bar06 = _bisect(
        lambda m: eng.response.stimulus_response_fractions(0.0, 0.0, mac_sevo=m, intensity=1.25, ce_dex=0.60)[0],
        0.5,
        increasing=False,
    )
    assert -0.22 <= (mac07 / mac0 - 1.0) <= -0.12
    assert -0.48 <= (bar03 / bar0 - 1.0) <= -0.28
    assert -0.68 <= (bar06 / bar0 - 1.0) <= -0.50

    bis50_0 = _bisect(
        lambda p: eng.bis.compute_bis(eng.bis._effective_hypnotic_ce(p, ce_dex=0.0)),
        50.0,
        hi=8.0,
        increasing=False,
    )
    bis50_dex = _bisect(
        lambda p: eng.bis.compute_bis(eng.bis._effective_hypnotic_ce(p, ce_dex=0.75)),
        50.0,
        hi=8.0,
        increasing=False,
    )
    assert -0.38 <= (bis50_dex / bis50_0 - 1.0) <= -0.18

    loc50_0 = _bisect(lambda p: eng.response.loss_of_response(p, 0.0, ce_dex=0.0), 0.5)
    loc50_dex = _bisect(lambda p: eng.response.loss_of_response(p, 0.0, ce_dex=0.66), 0.5)
    assert -0.55 <= (loc50_dex / loc50_0 - 1.0) <= -0.25


@pytest.mark.clinical
def test_dexmedetomidine_intubation_blunting_kunisawa(engine_factory, advance_time):
    """Kunisawa 2009: dexmedetomidine load + infusion with fentanyl Ce 2 and propofol Ce 2.6
    protects induction SBP and blunts intubation SBP/HR.
    """
    base_k = _awake(engine_factory, advance_time, age=65, weight=58, height=162, sex="male")

    def _run_kunisawa(with_dex: bool) -> tuple[float, float, float]:
        eng = copy.deepcopy(base_k)
        if with_dex:
            pk = eng.pk["dexmedetomidine"]
            co_ref = max(0.5, eng.hemo.base_co_l_min)
            # Fast-forward the 10-min load and first 12 min of infusion via PK+hemo, then settle full engine for 3 min.
            for rate_ug_s, steps_10s in ((1.0 * 58.0 / 600.0, 60), (0.7 * 58.0 / 3600.0, 72)):
                for _ in range(steps_10s):
                    pk.step(10.0, rate_ug_s)
                    st = eng.hemo.step(
                        10.0, 0.0, 0.0, 0.25, -2.0, eng.state.pa_co2, eng.state.pao2,
                        ce_dex_cv=pk.state.ce_cv, ce_dex_vasc=pk.state.ce_vasc, ce_dex_hr=pk.state.ce_hr,
                    )
                    pk.update_hemodynamics(1.0, st.co / co_ref)
            eng.set_drug_rate("dexmedetomidine", 0.7)
            advance_time(eng, 180.0, dt=2.0, monitors=False)
        pre_ind_sbp = eng.state.sbp
        eng.enable_tci("fentanyl", 2.0, mode="effect_site")
        advance_time(eng, 300.0, dt=2.0, monitors=False)
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.45, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.enable_tci("propofol", 2.6, mode="effect_site")
        min_sbp = pre_ind_sbp
        for _ in range(150):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            min_sbp = min(min_sbp, eng.state.sbp)
        pre_intub_sbp, pre_intub_hr = eng.state.sbp, eng.state.hr
        eng.start_disturbance("stim_intubation_pulse")
        peak_sbp, peak_hr = pre_intub_sbp, pre_intub_hr
        for _ in range(180):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            peak_sbp = max(peak_sbp, eng.state.sbp)
            peak_hr = max(peak_hr, eng.state.hr)
        return (
            100.0 * (min_sbp / pre_ind_sbp - 1.0),
            100.0 * (peak_sbp / pre_intub_sbp - 1.0),
            100.0 * (peak_hr / pre_intub_hr - 1.0),
        )

    f2_ind, f2_sbp, f2_hr = _run_kunisawa(False)
    df2_ind, df2_sbp, df2_hr = _run_kunisawa(True)
    assert df2_ind > f2_ind + 5.0
    assert df2_sbp < 0.55 * f2_sbp
    assert df2_hr < 0.65 * f2_hr


@pytest.mark.clinical
def test_dexmedetomidine_intubation_blunting_lawrence(engine_factory, advance_time):
    """Lawrence and De Lange 1997: 2 mcg/kg dexmedetomidine over 5 min pre-induction blunts
    propofol/fentanyl intubation SBP and HR surges.
    """
    base_l = _awake(engine_factory, advance_time, age=40, weight=75, height=175, sex="male")

    def _run_lawrence(with_dex: bool) -> tuple[float, float]:
        eng = copy.deepcopy(base_l)
        if with_dex:
            pk = eng.pk["dexmedetomidine"]
            co_ref = max(0.5, eng.hemo.base_co_l_min)
            # Fast-forward 5-min load and first 8 min of wait via PK+hemo, then settle full engine 2 min.
            for rate_ug_s, steps_10s in ((2.0 * 75.0 / 300.0, 30), (0.0, 48)):
                for _ in range(steps_10s):
                    pk.step(10.0, rate_ug_s)
                    st = eng.hemo.step(
                        10.0, 0.0, 0.0, 0.25, -2.0, eng.state.pa_co2, eng.state.pao2,
                        ce_dex_cv=pk.state.ce_cv, ce_dex_vasc=pk.state.ce_vasc, ce_dex_hr=pk.state.ce_hr,
                    )
                    pk.update_hemodynamics(1.0, st.co / co_ref)
            advance_time(eng, 120.0, dt=2.0, monitors=False)
        eng.give_drug_bolus("fentanyl", 150.0)
        eng.give_drug_bolus("propofol", 140.0)
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        advance_time(eng, 120.0, dt=1.0, monitors=False)
        pre_sbp, pre_hr = eng.state.sbp, eng.state.hr
        eng.start_disturbance("stim_intubation_pulse")
        peak_sbp, peak_hr = pre_sbp, pre_hr
        for _ in range(180):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            peak_sbp = max(peak_sbp, eng.state.sbp)
            peak_hr = max(peak_hr, eng.state.hr)
        return peak_sbp - pre_sbp, peak_hr - pre_hr

    ctrl_sbp, ctrl_hr = _run_lawrence(False)
    dex_sbp, dex_hr = _run_lawrence(True)
    assert dex_sbp < 0.50 * ctrl_sbp
    assert dex_hr < 0.65 * ctrl_hr


@pytest.mark.clinical
def test_dexmedetomidine_extubation_blunting_guler(engine_factory, advance_time):
    """Güler 2005: 0.5 mcg/kg dexmedetomidine 5 min before sevoflurane discontinuation blunts
    extubation SBP surge and ETT coughing/bucking during emergence.
    """
    warm = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=3),
        start=True, age=68, weight=70, height=170, sex="male",
    )
    warm.set_drug_rate("fentanyl", 0.0)
    warm.pk["fentanyl"].reset()
    warm.set_fgf(2.0, 2.0)
    warm.set_vaporizer(2.0)
    advance_time(warm, 2.0 * 60.0, dt=2.0, monitors=False)

    def _run_emerge(with_dex: bool) -> tuple[float, float]:
        eng = copy.deepcopy(warm)
        if with_dex:
            eng.infusion_rates["dexmedetomidine"] = 0.5 * 70.0 / 60.0
            advance_time(eng, 60.0, dt=1.0, monitors=False)
            eng.infusion_rates["dexmedetomidine"] = 0.0
            advance_time(eng, 240.0, dt=2.0, monitors=False)
        else:
            advance_time(eng, 300.0, dt=2.0, monitors=False)
        eng.set_vaporizer(0.0)
        eng.set_fgf(8.0, 0.0)
        eng.set_vent_power(False)
        max_buck = 0.0
        for _ in range(420):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            max_buck = max(max_buck, eng._ett_bucking)
            if eng.state.loc < 0.25 and eng.state.bis > 72.0:
                break
        pre_sbp = eng.state.sbp
        eng.start_disturbance("stim_extubation_pulse")
        peak_sbp = pre_sbp
        for _ in range(120):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            peak_sbp = max(peak_sbp, eng.state.sbp)
        return peak_sbp - pre_sbp, max_buck

    ctrl_sbp, ctrl_buck = _run_emerge(False)
    dex_sbp, dex_buck = _run_emerge(True)
    assert ctrl_buck > 0.2
    assert dex_sbp < 0.65 * ctrl_sbp
    assert dex_buck < 0.70 * ctrl_buck


@pytest.mark.clinical
def test_dexmedetomidine_ketamine_blunting_levanen(engine_factory, advance_time):
    """Levänen 1995: dexmedetomidine 2.5 mcg/kg IM (~57 min prior; Dyck 1993 IM absorption)
    blunts ketamine 2 mg/kg + intubation tachycardia relative to midazolam premedication.
    """
    base_eng = _awake(engine_factory, advance_time, age=20, weight=75, height=178, sex="male")

    def _run_arm(with_dex: bool) -> tuple[float, float]:
        eng = copy.deepcopy(base_eng)
        if with_dex:
            dose_mcg = 2.5 * 75.0 * 0.73
            ka_s = 0.48 / 3600.0
            # Advance IM absorption directly in PK for the first 52 min, then settle the full engine for 5 min.
            pk = eng.pk["dexmedetomidine"]
            for m in range(52):
                t_mid = (m + 0.5) * 60.0
                pk.step(60.0, dose_mcg * ka_s * math.exp(-ka_s * t_mid))
            for m in range(52, 57):
                t_mid = (m + 0.5) * 60.0
                eng.infusion_rates["dexmedetomidine"] = dose_mcg * ka_s * math.exp(-ka_s * t_mid)
                advance_time(eng, 60.0, dt=2.0, monitors=False)
            eng.infusion_rates["dexmedetomidine"] = 0.0
        else:
            eng.give_drug_bolus("midazolam", 0.07 * 75.0 * 0.5)
            mid_pk = eng.pk["midazolam"]
            for _ in range(13):
                mid_pk.step(60.0, 0.0)
            advance_time(eng, 120.0, dt=4.0, monitors=False)
        pre_hr = eng.state.hr
        eng.give_drug_bolus("ketamine", 2.0 * 75.0)
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        advance_time(eng, 60.0, dt=1.0, monitors=False)
        eng.start_disturbance("stim_intubation_pulse")
        peak_hr = pre_hr
        for _ in range(180):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            peak_hr = max(peak_hr, eng.state.hr)
        return peak_hr, peak_hr - pre_hr

    mid_peak, mid_dhr = _run_arm(False)
    dex_peak, dex_dhr = _run_arm(True)
    assert mid_peak - dex_peak >= 15.0
    assert dex_dhr < mid_dhr


@pytest.mark.clinical
def test_dexmedetomidine_ventilation_hcvr_hvr_and_airway(engine_factory, advance_time):
    """Belleville 1992 / Hsu 2004 apnea-free sedation with modest PaCO2 rise, Lodenius 2016
    hypercapnic (-18%) and isocapnic hypoxic (-41%) ventilatory depression at 0.66 ng/mL,
    and Lodenius 2019 CPAP-reversible pharyngeal collapsibility.
    """
    pat = Patient(age=28, weight=75, height=177, sex="male")

    def _clamped_mv(pco2: float, ce_dex: float) -> float:
        resp = RespiratoryModel(pat)
        st = resp.state
        for _ in range(90):
            resp.state.pa_co2 = resp.state.p_alveolar_co2 = pco2
            resp.state.p_arterial_o2 = 200.0
            st = resp.step(1.0, ce_prop=0.0, ce_remi=0.0, fio2=0.4, ce_dex=ce_dex)
        return st.mv

    slope0 = (_clamped_mv(54.0, 0.0) - _clamped_mv(44.0, 0.0)) / 10.0
    slope_dex = (_clamped_mv(54.0, 0.66) - _clamped_mv(44.0, 0.66)) / 10.0
    assert -0.28 <= (slope_dex / slope0 - 1.0) <= -0.10

    r0 = RespiratoryModel(pat)
    r1 = RespiratoryModel(pat)
    for _ in range(60):
        d0 = r0._step_hypoxic_control(1.0, 0.0, 0.0, 0.0, pao2_override=45.0, ce_dex=0.0)
        d1 = r1._step_hypoxic_control(1.0, 0.0, 0.0, 0.0, pao2_override=45.0, ce_dex=0.66)
    assert -0.49 <= (d1 / d0 - 1.0) <= -0.33

    base_v = _awake(engine_factory, advance_time, age=28, weight=75, height=177, sex="male")
    base_v.set_vent_settings(rr=12, vt=0.5, peep=6.0, ie="1:2", mode="CPAP")
    e_low = copy.deepcopy(base_v)
    _settle_dex_steady(e_low, advance_time, 0.66)
    e_hi = copy.deepcopy(base_v)
    _settle_dex_steady(e_hi, advance_time, 3.5)
    assert 41.0 <= e_low.state.pa_co2 <= 46.5
    assert 42.5 <= e_hi.state.pa_co2 <= 49.0
    assert not e_hi.resp.state.apnea
    assert e_hi.state.rr >= 13.0

    eng = _awake(engine_factory, advance_time, age=46, weight=75, height=172)
    _settle_dex_steady(eng, advance_time, 1.6, settle_s=180.0)
    assert not eng.resp.state.apnea
    assert eng.state.rr >= 12.0
    eng.set_airway_mode("None")
    advance_time(eng, 15.0, dt=1.0, monitors=False)
    assert 0.12 <= eng.state.airway_obstruction <= 0.40
    eng.set_airway_mode("Mask")
    eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="CPAP")
    eng.set_vent_power(True)
    advance_time(eng, 15.0, dt=1.0, monitors=False)
    assert eng.state.airway_obstruction < 0.05


@pytest.mark.clinical
def test_dexmedetomidine_thermoregulation_vo2_and_cerebral_coupling(engine_factory, advance_time):
    """Talke 1997 vasoconstriction (-1.61 C/(ng/mL)) and shivering (-2.40 C/(ng/mL)) threshold
    suppression, Belleville 1992 VO2 reduction, and Drummond 2008 coupled CBF/CMRO2 reduction.
    """
    base_eng = _awake(engine_factory, advance_time, age=46, weight=85, height=178, sex="male")
    vc0 = base_eng.thermal.vasoconstriction_threshold()
    sh0 = base_eng.thermal.shivering_threshold()
    vc_084 = base_eng.thermal.vasoconstriction_threshold(dex_vc_shift_c=dex_vasoconstriction_shift_c(0.84))
    sh_083 = base_eng.thermal.shivering_threshold(dex_shiver_shift_c=dex_shivering_shift_c(0.83))
    assert abs((vc0 - vc_084) - 1.35) < 0.15
    assert abs((sh0 - sh_083) - 1.99) < 0.15

    _, met0 = base_eng.thermal.depth_and_metabolism(37.0, 0.0, 0.0, 0.0, ce_dex=0.0)
    _, met_hi = base_eng.thermal.depth_and_metabolism(37.0, 0.0, 0.0, 0.0, ce_dex=1.5)
    assert -0.18 <= (met_hi / met0 - 1.0) <= -0.10

    cbf0 = base_eng.cerebral.last_cbf_ratio
    e_06 = copy.deepcopy(base_eng)
    _settle_dex_steady(e_06, advance_time, 0.6, settle_s=180.0)
    e_12_normo = copy.deepcopy(base_eng)
    _settle_dex_steady(e_12_normo, advance_time, 1.2, settle_s=180.0)
    e_12 = copy.deepcopy(base_eng)
    e_12.state.temp_c = 35.3
    advance_time(e_12, 60.0, dt=1.0, monitors=False)
    assert e_12.state.shivering > 0.30
    _settle_dex_steady(e_12, advance_time, 1.2, settle_s=180.0)
    assert e_12.state.shivering < 0.05
    assert -0.28 <= (e_06.cerebral.last_cbf_ratio / cbf0 - 1.0) <= -0.08
    assert -0.38 <= (e_12_normo.cerebral.last_cbf_ratio / cbf0 - 1.0) <= -0.12
    assert e_12_normo.cerebral.tissue_oxygen >= 0.98


@pytest.mark.invariant
@pytest.mark.parametrize("is_sevo", [False, True], ids=["tiva", "sevo"])
def test_dexmedetomidine_zero_dose_invariance_tiva_and_sevo(engine_factory, advance_time, is_sevo):
    """Zero-dose dexmedetomidine matches an untouched TIVA or sevoflurane reference trajectory."""
    ref = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=3),
        start=True,
    )
    ref.set_airway_mode("ETT")
    ref.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    ref.set_vent_power(True)
    ref.set_fgf(2.0, 2.0)
    if is_sevo:
        ref.give_drug_bolus("fentanyl", 150.0)
        ref.give_drug_bolus("propofol", 120.0)
        ref.set_vaporizer(2.2)
    else:
        ref.enable_tci("propofol", 4.0, mode="effect_site")
        ref.enable_tci("remi", 4.0, mode="effect_site")
    eng = copy.deepcopy(ref)
    eng.give_drug_bolus("dexmedetomidine", 0.0)
    eng.set_drug_rate("dexmedetomidine", 0.0)
    advance_time(ref, 300.0, dt=2.0, monitors=False)
    advance_time(eng, 300.0, dt=2.0, monitors=False)
    assert eng.state.dexmedetomidine_ce == 0.0
    assert eng.state.dexmedetomidine_cp == 0.0
    for attr in ("bis", "map", "hr", "co", "pa_co2"):
        assert getattr(eng.state, attr) == pytest.approx(getattr(ref.state, attr), abs=1e-12)
    assert 25.0 <= eng.state.bis <= 65.0
    assert eng.state.map > 45.0


@pytest.mark.invariant
def test_dexmedetomidine_arrest_isolation_dt_invariance_and_continuity(engine_factory, advance_time):
    """Verify zero-flow arrest mass conservation and effect-site isolation, step-size invariance
    across dt = 0.05..2.0 s, and continuous baroreflex transition as ce_dex_cv -> 0+.
    """
    # Zero-flow arrest isolation and mass conservation.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=2), start=True)
    eng.set_rhythm("VFIB")
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    pk = eng.pk["dexmedetomidine"]
    eng.give_drug_bolus("dexmedetomidine", 50.0)
    mass_before = pk.state.c1 * pk.v1 + pk.state.c2 * pk.v2 + pk.state.c3 * pk.v3
    advance_time(eng, 30.0, dt=1.0, monitors=False)
    mass_after = pk.state.c1 * pk.v1 + pk.state.c2 * pk.v2 + pk.state.c3 * pk.v3
    assert mass_after == pytest.approx(mass_before, abs=1e-6)
    assert eng.state.dexmedetomidine_ce == 0.0
    assert pk.state.ce_vasc == 0.0

    # Step-size invariance across dt = 0.05 and 2.0 s during a bolus + infusion.
    base = _awake(engine_factory, advance_time, age=35, weight=70, height=175)
    e_fine = copy.deepcopy(base)
    e_coarse = copy.deepcopy(base)
    for ed, dt in ((e_fine, 0.05), (e_coarse, 2.0)):
        ed.give_drug_bolus("dexmedetomidine", 35.0)
        ed.set_drug_rate("dexmedetomidine", 0.7)
        advance_time(ed, 120.0, dt=dt, monitors=False)
    assert e_coarse.state.dexmedetomidine_cp == pytest.approx(e_fine.state.dexmedetomidine_cp, rel=0.01)
    assert e_coarse.state.map == pytest.approx(e_fine.state.map, rel=0.01)
    assert e_coarse.state.hr == pytest.approx(e_fine.state.hr, rel=0.01)
    assert e_coarse.state.bis == pytest.approx(e_fine.state.bis, rel=0.01)

    # Baroreflex HR continuity at ce_dex_cv -> 0+ and across sensed_error == 0.
    e_baro = _awake(engine_factory, advance_time, age=35, weight=70, height=175)
    e_baro.give_drug_bolus("phenyl", 500.0)
    advance_time(e_baro, 30.0, dt=1.0, monitors=False)
    e_baro_eps = copy.deepcopy(e_baro)
    h0 = e_baro.hemo.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_phenyl=e_baro.state.phenyl_ce, ce_dex_cv=0.0)
    h1 = e_baro_eps.hemo.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_phenyl=e_baro_eps.state.phenyl_ce, ce_dex_cv=1e-12)
    assert abs(h1.hr - h0.hr) < 1e-6

    pe_hrs = []
    for err in (-1e-4, 1e-4):
        h = copy.deepcopy(e_baro.hemo)
        h.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_phenyl=0.4, ce_dex_cv=1.3, ce_dex_vasc=1.3, ce_dex_hr=1.3)
        h._baro_setpoint = h._prev_map - err
        h._stim_map = 0.0
        h.smoothed_baro_hr = 0.0
        h.step(0.5, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_phenyl=0.4, ce_dex_cv=1.3, ce_dex_vasc=1.3, ce_dex_hr=1.3)
        pe_hrs.append(h.smoothed_baro_hr)
    assert abs(pe_hrs[1] - pe_hrs[0]) < 0.05

    low_hr_baro = []
    for ce in (0.0, 1e-9):
        h = HemodynamicModel(Patient(age=30, weight=70, height=175, sex="male", baseline_hr=42.0, baseline_map=90.0))
        h._prev_map = 145.0
        h._baro_setpoint = 90.0
        h._stim_map = 0.0
        h.smoothed_baro_hr = 0.0
        h.step(0.5, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=ce, ce_dex_vasc=ce, ce_dex_hr=ce)
        low_hr_baro.append(h.smoothed_baro_hr)
    assert abs(low_hr_baro[1] - low_hr_baro[0]) < 1e-4


@pytest.mark.invariant
def test_dexmedetomidine_paused_sync_teardown_and_nonfinite_guards(engine_factory, advance_time):
    """Paused monitor resync, stop_events teardown, dt == 0 arousal guard, etomidate ga_suppress,
    and NaN/inf/overflow unit-model inputs stay finite and drift-free.
    """
    eng = _awake(engine_factory, advance_time, age=35, weight=70, height=175)
    _settle_dex_steady(eng, advance_time, 2.0, settle_s=180.0)
    bis_pre = eng.state.bis
    met_pre = eng.thermal.metabolic_factor

    sync_state_from_models(eng)
    eng._sync_paused_consciousness_and_resp()
    assert abs(eng.state.bis - bis_pre) < 0.2
    assert abs(eng.thermal.metabolic_factor - met_pre) < 1e-4

    eng.stop_events()
    assert abs(eng.thermal.metabolic_factor - met_pre) < 1e-4

    # dt == 0 must not latch _dex_relax; unopposed stimulation drops it while deep etomidate suppresses reset.
    from anasim.patient.pd.anesthesia import BISModel

    bis_m = BISModel(Patient(age=35, weight=70, height=175, sex="male"))
    bis_m.step(0.0, 0.0, ce_dex=1.9, disturbance_bis=8.0)
    assert bis_m._dex_relax == 1.0
    bis_ctrl = BISModel(Patient(age=35, weight=70, height=175, sex="male"))
    bis_ctrl.step(1.0, 0.0, ce_dex=1.5, disturbance_bis=8.0)
    assert bis_ctrl._dex_relax < 0.1
    bis_m.step(1.0, 0.0, ce_etomidate=0.6, ce_dex=1.5, disturbance_bis=8.0)
    assert bis_m._dex_relax >= 0.99

    # Non-finite and overflow-magnitude direct unit-model inputs stay finite.
    for val in (float("nan"), float("inf"), float("-inf"), 1e260):
        b = eng.bis.step(1.0, 0.0, ce_dex=val)
        loc = eng.response.loss_of_response(0.0, 0.0, ce_dex=val)
        tol = eng.response.tolerance(0.0, 0.0, ce_dex=val)
        sf = eng.response.stimulus_response_fractions(0.0, 0.0, intensity=1.25, ce_dex=val)
        hs = eng.hemo.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=val, ce_dex_vasc=val, ce_dex_hr=val)
        rs = eng.resp.step(1.0, 0.0, 0.0, fio2=0.21, ce_dex=val)
        hvr = eng.resp._step_hypoxic_control(1.0, 0.0, 0.0, 0.0, pao2_override=45.0, ce_dex=val)
        td, tm = eng.thermal.depth_and_metabolism(37.0, 0.0, 0.0, ce_dex=val)
        vc = eng.thermal.vasoconstriction_threshold(dex_vc_shift_c=val)
        sh = eng.thermal.shivering_threshold(dex_shiver_shift_c=val)
        assert all(math.isfinite(x) for x in (b, loc, tol, *sf, hs.map, hs.hr, rs.pa_co2, hvr, td, tm, vc, sh))


@pytest.mark.clinical
def test_dexmedetomidine_remimazolam_shared_sympatholysis_and_vagolytic_blunting(
    engine_factory, advance_time,
):
    """Wei 2023: dexmedetomidine pre-treatment suppresses remimazolam vagolytic HR rise
    and saturates central arterial sympatholysis monotonically without SVR collapse or rebound."""
    awake = _awake(engine_factory, advance_time, age=40, weight=70, height=175)
    remim_only = copy.deepcopy(awake)
    dex_base = copy.deepcopy(awake)

    remim_only.give_drug_bolus("remimazolam", 14.0)
    remim_only.set_drug_rate("remimazolam", 1.5)
    advance_time(remim_only, 180.0, dt=2.0, monitors=False)

    dex_base.set_drug_rate("dexmedetomidine", 4.0)
    advance_time(dex_base, 600.0, dt=2.0, monitors=False)
    dex_base.set_drug_rate("dexmedetomidine", 0.5)
    dex_only = copy.deepcopy(dex_base)
    dex_remim = copy.deepcopy(dex_base)
    dex_remim.give_drug_bolus("remimazolam", 10.0)
    dex_remim.set_drug_rate("remimazolam", 1.5)
    advance_time(dex_only, 180.0, dt=2.0, monitors=False)
    advance_time(dex_remim, 180.0, dt=2.0, monitors=False)

    assert remim_only.state.hr > awake.state.hr + 10.0
    assert dex_remim.state.hr < remim_only.state.hr - 8.0
    assert dex_only.state.svr * 0.80 < dex_remim.state.svr < dex_only.state.svr


def _fast_forward_dex_aquaresis(
    eng,
    advance_time,
    total_s: float,
    *,
    lead_s: float = 180.0,
    tail_s: float = 180.0,
) -> None:
    """Run full-engine lead-in and tail around a direct 1 s PK/hemo/fluids fast-forward."""
    advance_time(eng, lead_s, dt=5.0, monitors=False)
    mid_steps = round(total_s - lead_s - tail_s)
    hemo = eng.hemo
    pk_prop = eng.pk["propofol"]
    pk_remi = eng.pk["remi"]
    pk_dex = eng.pk["dexmedetomidine"]
    pk_vaso = eng.pk["vaso"]
    prop_rate = eng.infusion_rates["propofol"]
    remi_rate = eng.infusion_rates["remi"]
    dex_rate = eng.infusion_rates["dexmedetomidine"]
    vaso_rate = eng.infusion_rates["vaso"]
    from anasim.core.runtime import compute_pit_estimates

    maint_ml_s = eng.get_continuous_fluid_rate() / 3600.0
    _, pit = compute_pit_estimates(eng, 0.0)
    peep = eng.vent.settings.peep if eng.vent.is_on else 0.0
    paco2 = eng.resp.state.pa_co2_37
    pao2 = eng.resp.state.p_arterial_o2
    sao2 = eng.resp.state.sao2
    ph_37 = eng.resp.state.ph_37
    resting_paco2 = eng.resp.paco2_setpoint
    rf = eng.patient.renal_function
    rcf = eng.patient.renal_clearance_factor
    hf = eng.patient.hepatic_function
    temp_c = eng.state.temp_c
    for _ in range(mid_steps):
        if prop_rate > 0.0 or pk_prop.state.c1 > 0.0:
            pk_prop.step(1.0, prop_rate)
        if remi_rate > 0.0 or pk_remi.state.c1 > 0.0:
            pk_remi.step(1.0, remi_rate)
        dex_st = pk_dex.step(1.0, dex_rate) if (dex_rate > 0.0 or pk_dex.state.c1 > 0.0) else pk_dex.state
        vaso_ce = pk_vaso.step(1.0, vaso_rate).ce if (vaso_rate > 0.0 or pk_vaso.state.c1 > 0.0) else 0.0
        if maint_ml_s > 0.0:
            hemo.add_volume(maint_ml_s, hematocrit=0.0, label="crystalloid")
        hemo_st = hemo.step(
            1.0, pk_prop.state.c1, pk_remi.state.c1, 0.0, pit, paco2, pao2,
            ce_vaso=vaso_ce,
            ce_dex_cv=dex_st.ce_cv,
            ce_dex_vasc=dex_st.ce_vasc,
            ce_dex_hr=dex_st.ce_hr,
            temp_c=temp_c,
            peep_cmH2O=peep,
            sao2=sao2,
            remifentanil_cp=pk_remi.state.c1,
            ph=ph_37,
            ph_37=ph_37,
        )
        osm = hemo.fluids.step(
            1.0, ph=ph_37, paco2=paco2, resting_paco2=resting_paco2,
            renal_function=rf, renal_clearance_factor=rcf,
            renal_perfusion=hemo.renal_perfusion, hepatic_function=hf,
            oxygen_supply=1.0, epinephrine=0.0,
            circulation=hemo.circulation_fraction(hemo_st.co),
            temp_c=temp_c, enforce_urine_gate=True,
        )
        if osm != 0.0:
            hemo.apply_osmotic_plasma_shift(osm)
    eng.resp.sync_fluid_balance_now(hemo.hb_conc, hemo.get_hematocrit(), hemo.blood_volume)
    advance_time(eng, tail_s, dt=5.0, monitors=False)


@pytest.mark.clinical
def test_dexmedetomidine_aquaresis_and_chronic_beta_blocker_hr_preservation(
    engine_factory, advance_time,
):
    """Jalonen 1997 / Leino 2011 / Balkanay 2015 / canine Villela 2005: moderate dexmedetomidine
    induces concentration-dependent hypotonic aquaresis (reversed by vasopressin) with mild Na+
    rise while avoiding excessive resting HR collapse under chronic beta-blockade."""
    bb_ctrl = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=1),
        start=True, chronic_beta_blocker=True,
    )
    bb_dex = copy.deepcopy(bb_ctrl)
    bb_low = copy.deepcopy(bb_ctrl)
    bb_dex.set_drug_rate("dexmedetomidine", 1.5)
    bb_low.set_drug_rate("dexmedetomidine", 0.15)
    for eng in (bb_ctrl, bb_dex, bb_low):
        _fast_forward_dex_aquaresis(eng, advance_time, 3600.0)

    # Jalonen 1997: chronic beta-blocker + dex preserves resting HR near control without collapse.
    assert bb_ctrl.state.hr - bb_dex.state.hr < 7.0
    # Leino 2011 / Balkanay 2015: moderate dex markedly increases UOP with mild Na+ rise; low dose minimal.
    assert bb_dex.hemo.total_urine_out_ml > bb_ctrl.hemo.total_urine_out_ml * 1.35
    assert bb_low.hemo.total_urine_out_ml < bb_dex.hemo.total_urine_out_ml * 0.85
    assert bb_dex.state.sodium > bb_ctrl.state.sodium + 0.02

    # Normotensive vasopressin abolishes alpha-2 AVP-suppression aquaresis.
    awake_dex = _awake(engine_factory, advance_time, age=40, weight=70, height=175)
    awake_vaso = copy.deepcopy(awake_dex)
    awake_dex.set_drug_rate("dexmedetomidine", 1.2)
    awake_vaso.set_drug_rate("dexmedetomidine", 1.2)
    awake_vaso.set_drug_rate("vaso", 0.04)
    _fast_forward_dex_aquaresis(awake_dex, advance_time, 1800.0, lead_s=120.0, tail_s=120.0)
    _fast_forward_dex_aquaresis(awake_vaso, advance_time, 1800.0, lead_s=120.0, tail_s=120.0)
    assert awake_vaso.hemo.total_urine_out_ml < awake_dex.hemo.total_urine_out_ml * 0.85


@pytest.mark.clinical
def test_dexmedetomidine_bis_ga_sparing_symmetry_and_midazolam_arousal():
    """GA dexmedetomidine-opioid BIS-50 sparing stays in clinical bounds (Le Guen 2014; Ohtani 2008),
    iso-BIS propofol and sevoflurane combine symmetrically with dexmedetomidine, and deep
    midazolam suppresses dexmedetomidine arousal rebound."""
    from anasim.patient.pd.anesthesia import BISModel

    pat = Patient(age=40, weight=70, height=175, sex="male")
    bis = BISModel(pat)

    # Under remifentanil 4.0 ng/mL, dex 0.5-0.8 ng/mL produces clinical sparing (~15-42%), not 60-98%.
    base_prop_50 = _bisect(lambda c: bis.step(0.0, c, ce_opioid=4.0), 50.0, hi=8.0, increasing=False)
    dex05_prop_50 = _bisect(
        lambda c: bis.step(0.0, c, ce_opioid=4.0, ce_dex=0.5), 50.0, hi=8.0, increasing=False,
    )
    dex08_prop_50 = _bisect(
        lambda c: bis.step(0.0, c, ce_opioid=4.0, ce_dex=0.8), 50.0, hi=8.0, increasing=False,
    )
    sparing_05 = 1.0 - dex05_prop_50 / base_prop_50
    sparing_08 = 1.0 - dex08_prop_50 / base_prop_50
    assert 0.12 <= sparing_05 <= 0.35
    assert 0.18 <= sparing_08 <= 0.45

    # Solo remifentanil + low-dose dex (no propofol/sevo) stays above surgical GA depth.
    assert bis.step(0.0, 0.0, ce_opioid=4.0, ce_dex=0.8) > 55.0

    # Iso-BIS propofol vs sevoflurane combine symmetrically with dexmedetomidine.
    def _steady_bis(ce_prop: float = 0.0, mac_sevo: float = 0.0, ce_dex: float = 0.0) -> float:
        return bis.compute_bis(
            bis._effective_hypnotic_ce(ce_prop, mac_sevo=mac_sevo, ce_dex=ce_dex),
            mac_sevo=mac_sevo,
        )

    sevo_iso = _bisect(lambda m: _steady_bis(mac_sevo=m), 50.0, hi=3.0, increasing=False)
    prop_iso = _bisect(lambda c: _steady_bis(ce_prop=c), 50.0, hi=8.0, increasing=False)
    assert 0.5 < sevo_iso < 1.0
    assert 2.0 < prop_iso < 3.5
    bis_prop_dex = _steady_bis(ce_prop=prop_iso, ce_dex=1.0)
    bis_sevo_dex = _steady_bis(mac_sevo=sevo_iso, ce_dex=1.0)
    assert 30.0 < bis_prop_dex < 46.0
    assert abs(bis_prop_dex - bis_sevo_dex) < 1.5

    # Deep midazolam suppresses dexmedetomidine arousal reset during noxious stimulation.
    bis_unopp = BISModel(pat)
    bis_unopp.step(1.0, 0.0, ce_dex=1.0, disturbance_bis=8.0)
    assert bis_unopp._dex_relax < 0.1
    bis.step(1.0, 0.0, ce_midazolam=400.0, ce_dex=1.0, disturbance_bis=8.0)
    assert 0.75 <= bis._dex_relax < 0.95
    bis_deep = BISModel(pat)
    bis_deep.step(1.0, 0.0, ce_midazolam=800.0, ce_dex=1.0, disturbance_bis=8.0)
    assert bis_deep._dex_relax >= 0.99


@pytest.mark.invariant
def test_dexmedetomidine_cooperative_guardrails_and_no_false_bis_high_alarm(
    engine_factory, advance_time,
):
    """Solo dexmedetomidine stays cooperative without Stage II extubation laryngospasm,
    false BIS HIGH awareness alarms, or OPA/NMBA guardrail bypasses."""
    from anasim.core.clinical_actions import (
        check_drug_administration,
        check_oral_airway,
    )

    eng = _awake(engine_factory, advance_time, age=40, weight=70, height=175)
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    _settle_dex_steady(eng, advance_time, 2.0, settle_s=120.0)
    fb_opa = check_oral_airway(eng)
    assert fb_opa is not None and fb_opa.blocked
    fb_roc = check_drug_administration(eng, "roc", amount=50.0)
    assert fb_roc is not None and fb_roc.code == "awake_neuromuscular_block"
    eng.set_airway_mode("Mask")
    eng.set_vent_power(False)
    advance_time(eng, 20.0, dt=1.0, monitors=False)
    assert eng.state.laryngospasm == 0.0

    # Deep solo dex sedation (display_bis < 65) waking above 70 under active surgery must not latch
    # a false BIS HIGH alarm (whereas a latched _bis_anesthetized state would fire BIS HIGH).
    sp = _awake(engine_factory, advance_time, age=40, weight=70, height=175)
    sp.give_spinal("bupivacaine", 12.5)
    _settle_dex_steady(sp, advance_time, 2.5, settle_s=120.0)
    advance_time(sp, 30.0, dt=1.0, monitors=False)
    assert sp.state.display_bis < 65.0
    assert not sp._bis_anesthetized
    sp.start_disturbance("stim_sustained_surgery")
    sp.set_drug_rate("dexmedetomidine", 0.0)
    for attr in ("c1", "c2", "c3", "ce", "ce_response", "ce_cv", "ce_hr", "ce_vasc"):
        setattr(sp.pk["dexmedetomidine"].state, attr, 0.0)
    advance_time(sp, 45.0, dt=1.0, monitors=False)
    assert sp.state.display_bis > 70.0
    assert not sp.state.alarms.get("BIS", {}).get("high")

    sp_latched = copy.deepcopy(sp)
    sp_latched._bis_anesthetized = True
    advance_time(sp_latched, 1.0, dt=1.0, monitors=False)
    assert sp_latched.state.alarms.get("BIS", {}).get("high") is True


@pytest.mark.clinical
def test_dexmedetomidine_neuraxial_block_and_acidosis_vascular_response():
    """Neuraxial block attenuates central dexmedetomidine sympatholysis while preserving alpha-2B
    vasoconstriction, and acidemia blunts alpha-2B constriction (rat skeletal-muscle microvessels
    in McGillivray-Anderson and Faber 1990)."""
    h_ctrl = HemodynamicModel(Patient(age=40, weight=70, height=175, sex="male"))
    h_nx = copy.deepcopy(h_ctrl)
    s_ctrl_0 = h_ctrl.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=0.0, ce_dex_vasc=0.0)
    s_ctrl_lo = h_ctrl.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=0.4, ce_dex_vasc=0.4)
    s_nx_0 = h_nx.step(
        1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=0.0, ce_dex_vasc=0.0,
        neuraxial_symp_vasc_block=0.85, neuraxial_cardioaccel_block=0.60, neuraxial_venous_pool_frac=0.10,
    )
    s_nx_lo = h_nx.step(
        1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=0.4, ce_dex_vasc=0.4,
        neuraxial_symp_vasc_block=0.85, neuraxial_cardioaccel_block=0.60, neuraxial_venous_pool_frac=0.10,
    )
    s_nx_hi = h_nx.step(
        1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_dex_cv=5.0, ce_dex_vasc=5.0,
        neuraxial_symp_vasc_block=0.85, neuraxial_cardioaccel_block=0.60, neuraxial_venous_pool_frac=0.10,
    )
    ctrl_drop = (s_ctrl_0.svr - s_ctrl_lo.svr) / s_ctrl_0.svr
    nx_drop = (s_nx_0.svr - s_nx_lo.svr) / s_nx_0.svr
    assert nx_drop < 0.45 * ctrl_drop
    assert s_nx_hi.svr > s_nx_0.svr * 1.25

    h_acid = copy.deepcopy(h_ctrl)
    s_norm_hi = h_ctrl.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ph=7.40, ce_dex_cv=5.0, ce_dex_vasc=5.0)
    s_acid_hi = h_acid.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ph=7.05, ce_dex_cv=5.0, ce_dex_vasc=5.0)
    assert s_acid_hi.svr < s_norm_hi.svr * 0.90


@pytest.mark.invariant
def test_dexmedetomidine_and_ketamine_shift_resting_pco2_setpoint():
    """Respiratory resting PaCO2 setpoint rises with dexmedetomidine and falls with ketamine."""
    resp = RespiratoryModel(Patient(age=40, weight=70, height=175, sex="male"))
    resp.step(2.0, 3.0, 0.0, fio2=0.21, ce_dex=0.0, ketamine_ce=0.0)
    r0 = resp._resting_pco2
    resp.step(2.0, 3.0, 0.0, fio2=0.21, ce_dex=2.0, ketamine_ce=0.0)
    r_dex = resp._resting_pco2
    resp.step(2.0, 3.0, 0.0, fio2=0.21, ce_dex=0.0, ketamine_ce=2.2)
    r_ket = resp._resting_pco2
    assert r0 is not None and r_dex is not None and r_ket is not None
    assert r_dex > r0 + 0.5
    assert r_ket < r0 - 0.1


@pytest.mark.invariant
def test_dexmedetomidine_vv_ecmo_sequestration_is_dt_invariant(engine_factory, advance_time):
    """VV-ECMO dexmedetomidine circuit sequestration stays invariant across dt = 0.05 vs 2.0 s."""
    ecmo_base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True,
    )
    ecmo_base.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    e_fine = copy.deepcopy(ecmo_base)
    e_coarse = copy.deepcopy(ecmo_base)
    for ed, dt in ((e_fine, 0.05), (e_coarse, 2.0)):
        ed.give_drug_bolus("dexmedetomidine", 70.0)
        advance_time(ed, 60.0, dt=dt, monitors=False)
    assert e_coarse.state.dexmedetomidine_cp == pytest.approx(e_fine.state.dexmedetomidine_cp, rel=0.01)
