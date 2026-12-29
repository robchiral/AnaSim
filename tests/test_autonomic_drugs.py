"""Esmolol, labetalol, glycopyrrolate, atropine, ephedrine, milrinone, neostigmine, nitroglycerin, nicardipine, adenosine (coronary flow), and clevidipine through the engine and circulation; docstrings cite each bound."""

import copy

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.monitors.arterial import ArterialWaveformRenderer
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.patient.patient import Patient
from anasim.patient.pk_models import EsmololPK, LabetalolPK
from anasim.physiology.hemodynamics import HemodynamicModel


def _extreme_hr(engine, advance_time, seconds, pick, dt=0.5):
    values = []
    for _ in range(round(seconds / dt)):
        advance_time(engine, dt, dt=dt, monitors=False)
        values.append(engine.state.hr)
    return pick(values)


def _tiva(engine_factory):
    return engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=3), start=True
    )


@pytest.mark.clinical
def test_labetalol_lowers_heart_rate_longer_than_blood_pressure():
    """Abernethy 1987, 50 mg over 10 min in young hypertensive adults (32 y, 95 kg; elderly
    cohort 67 ± 4 y, 84 ± 17 kg): young HR fell up to 17 bpm and SBP up to 25 mmHg while
    elderly HR slowing was smaller despite slower clearance; BP recovered within 30 min and
    HR stayed low for 3 h. In AnaSim the ~23 mmHg SBP fall recovers more than halfway by
    60 min while HR depression persists at 3 h and a 70 y comparator slows less than 32 y.
    """
    patient = Patient(age=32, weight=95, height=180)
    hemo = HemodynamicModel(patient)
    pk = LabetalolPK(patient)
    cycle = CardiacCycle(np.random.default_rng(3))
    renderer = ArterialWaveformRenderer(age=32)
    base = hemo.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    bp0 = renderer.step(
        cycle.seed(base.hr, RhythmType.SINUS), base.map, base.sv,
        static_pressure=base.venous_pressure, pulse_pressure_factor=base.pulse_pressure_factor,
    )
    base_hr, base_sbp = base.hr, bp0.systolic

    base_bv = hemo.blood_volume_0
    base_co = hemo.base_co_l_min / hemo.failure.output_factor
    state = base
    changes = []
    for minute in range(180):
        if minute < 10:
            pk.state.c1 += 5000.0 / pk.v1
        for _ in range(12):
            pk.update_hemodynamics(hemo.blood_volume / base_bv, state.co / base_co, hemo.renal_perfusion)
            ce = pk.step(5.0, 0.0).ce
            state = hemo.step(5.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_labetalol=ce)
        bp = renderer.step(
            cycle.step(1.0, state.hr, state.rhythm_type), state.map, state.sv,
            static_pressure=state.venous_pressure, pulse_pressure_factor=state.pulse_pressure_factor,
        )
        changes.append((state.hr - base_hr, bp.systolic - base_sbp))

    max_hr_fall = min(hr for hr, _ in changes)
    max_sbp_fall = min(sbp for _, sbp in changes)
    assert -20.0 < max_hr_fall < -8.0
    assert -35.0 < max_sbp_fall < -15.0
    assert changes[59][1] > 0.5 * max_sbp_fall
    # The paper reports a persistent decrease at 3 h, without a fixed peak ratio.
    assert changes[179][0] < -3.0

    # Elderly comparator (age 70): blunted chronotropic sensitivity gives a smaller peak HR drop.
    elder = Patient(age=70, weight=95, height=180)
    hemo_e = HemodynamicModel(elder)
    pk_e = LabetalolPK(elder)
    state_e = hemo_e.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    base_hr_e = state_e.hr
    base_bv_e = hemo_e.blood_volume_0
    base_co_e = hemo_e.base_co_l_min / hemo_e.failure.output_factor
    elder_hr_fall = 0.0
    for minute in range(60):
        if minute < 10:
            pk_e.state.c1 += 5000.0 / pk_e.v1
        for _ in range(12):
            pk_e.update_hemodynamics(hemo_e.blood_volume / base_bv_e, state_e.co / base_co_e, hemo_e.renal_perfusion)
            ce_e = pk_e.step(5.0, 0.0).ce
            state_e = hemo_e.step(5.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_labetalol=ce_e)
        elder_hr_fall = min(elder_hr_fall, state_e.hr - base_hr_e)
    assert max_hr_fall + 1.0 < elder_hr_fall < -4.0


@pytest.mark.clinical
def test_esmolol_onset_offset_and_atrial_fibrillation_rate(engine_factory, advance_time):
    """Wiest and Haney 2012: a 500 mcg/kg load gives 90% of beta block by 5 min, recovery
    takes 18-30 min after stopping, and esmolol controls the AF ventricular rate.
    Flaherty 1989 Table II (Wiest 1995 Table I): steady-state blood level ~0.9-1.1 mcg/mL
    at 150 mcg/kg/min (CL 163 mL/kg/min).
    """
    patient = Patient()
    hemo = HemodynamicModel(patient)
    pk = EsmololPK(patient)
    base_hr = hemo.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0).hr

    def run_esmolol(seconds: int, mcg_kg_min: float, dt: float = 1.0):
        rate_mg_s = mcg_kg_min * patient.weight / 60000.0
        for _ in range(round(seconds / dt)):
            ce = pk.step(dt, rate_mg_s).ce
            state = hemo.step(dt, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_esmolol=ce)
        return state

    run_esmolol(60, 500.0)
    state_5m = run_esmolol(240, 150.0)
    fall_at_5_min = state_5m.hr - base_hr
    steady = run_esmolol(1500, 150.0, dt=5.0)
    steady_fall = steady.hr - base_hr
    assert steady_fall < -6.0
    assert fall_at_5_min < 0.8 * steady_fall
    assert pk.state.c1 == pytest.approx(0.90, rel=0.15)

    state_18m = run_esmolol(18 * 60, 0.0, dt=5.0)
    assert state_18m.hr - base_hr > 0.35 * steady_fall
    state_30m = run_esmolol(12 * 60, 0.0, dt=5.0)
    assert state_30m.hr - base_hr > -1.5

    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=3), start=True)
    engine.set_rhythm("AFIB")
    advance_time(engine, 120, dt=2.0, monitors=False)
    assert engine.state.hr == pytest.approx(110.0, abs=2.0)
    engine.set_drug_rate("esmolol", 500.0)
    advance_time(engine, 60, dt=2.0, monitors=False)
    engine.set_drug_rate("esmolol", 150.0)
    advance_time(engine, 240, dt=2.0, monitors=False)
    assert engine.state.hr < 95.0


@pytest.mark.clinical
def test_esmolol_reduces_intubation_and_epinephrine_tachycardia(engine_factory, advance_time):
    """Wiest and Haney 2012: esmolol 1-2 mg/kg attenuates the HR response to laryngoscopy.
    Competitive beta-1 block shifts the epinephrine chronotropy curve right.
    """
    base_engine = _tiva(engine_factory)
    # Clear remifentanil and settle once, then branch for control vs esmolol.
    base_engine.set_drug_rate("remi", 0.0)
    base_engine.pk["remi"].reset()
    advance_time(base_engine, 120, dt=2.0, monitors=False)

    responses = {}
    for esmolol_mg in (0.0, 70.0):
        engine = copy.deepcopy(base_engine) if esmolol_mg == 0.0 else base_engine
        engine.give_drug_bolus("esmolol", esmolol_mg)
        advance_time(engine, 120, dt=2.0, monitors=False)
        base_hr = engine.state.hr
        engine.start_disturbance("stim_intubation_pulse")
        stimulation = _extreme_hr(engine, advance_time, 60, max, dt=0.5) - base_hr
        advance_time(engine, 60, dt=2.0, monitors=False)
        base_hr = engine.state.hr
        engine.give_drug_bolus("epi", 10.0)
        responses[esmolol_mg] = stimulation, _extreme_hr(engine, advance_time, 120, max, dt=0.5) - base_hr

    (stim_off, epi_off), (stim_on, epi_on) = responses[0.0], responses[70.0]
    assert stim_off > 3.0
    assert stim_on < 0.6 * stim_off
    assert epi_on < 0.6 * epi_off


@pytest.mark.clinical
def test_glycopyrrolate_raises_rate_and_blocks_vagal_bradycardia(engine_factory, advance_time):
    """Ali-Melkkilä 1993: 4 mcg/kg after induction gave 11.8 ng/mL about 5 min
    later and prevented reflex bradycardia during eye-muscle traction.
    """
    engine = _tiva(engine_factory)
    base_hr = engine.state.hr
    engine.give_drug_bolus("phenyl", 100.0)
    reflex_before = _extreme_hr(engine, advance_time, 180, min) - base_hr
    advance_time(engine, 300, monitors=False)

    base_hr = engine.state.hr
    engine.give_drug_bolus("glyco", 0.004 * engine.patient.weight)
    advance_time(engine, 60, monitors=False)
    assert engine.state.hr - base_hr > 3.0
    advance_time(engine, 240, monitors=False)
    assert engine.pk["glyco"].state.c1 == pytest.approx(11.8, rel=0.25)
    # Mirakhur 1981: glycopyrrolate peaks around 3.7 min; Poterman 2017: under
    # remifentanil-propofol, methylatropine HR rose from mean 80 +/- 14 bpm to a
    # peak median 102 bpm (IQR 86-116).
    assert 8.0 < engine.state.hr - base_hr < 36.0

    base_hr = engine.state.hr
    engine.give_drug_bolus("phenyl", 100.0)
    reflex_after = _extreme_hr(engine, advance_time, 180, min) - base_hr
    assert reflex_before < -6.0
    assert reflex_after > 0.5 * reflex_before

    engine.set_rhythm("SINUS_BRADY")
    advance_time(engine, 120, monitors=False)
    assert engine.state.hr > 60.0

    engine.set_rhythm("SINUS")
    advance_time(engine, 30, monitors=False)
    hr_after_glyco = engine.state.hr
    engine.give_drug_bolus("atropine", 0.5)
    advance_time(engine, 60, monitors=False)
    assert engine.state.hr >= hr_after_glyco - 0.5


def test_ephedrine_competitive_blockade_and_acidosis_blunting(patient):
    low_eph, high_eph = HemodynamicModel(patient), HemodynamicModel(patient)
    s_low = low_eph.step(0.5, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_labetalol=400.0, ce_ephedrine=300.0)
    s_high = high_eph.step(0.5, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_labetalol=400.0, ce_ephedrine=10000.0)
    assert s_high.svr > s_low.svr and s_high.sv > s_low.sv
    for _ in range(20):
        s_low = low_eph.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_labetalol=400.0, ce_ephedrine=300.0)
        s_high = high_eph.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_labetalol=400.0, ce_ephedrine=10000.0)
    assert s_high.hr > s_low.hr + 5.0 and s_high.hr < 150.0

    norm_p, acid_p = HemodynamicModel(patient), HemodynamicModel(patient)
    b_norm = norm_p.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=7.40)
    b_acid = acid_p.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=6.90)
    for _ in range(15):
        r_norm = norm_p.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=400.0, ph=7.40)
        r_acid = acid_p.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=400.0, ph=6.90)
    assert (r_acid.map - b_acid.map) < 0.75 * (r_norm.map - b_norm.map)

    # Tolerance builds from raw exposure independently of extracellular pH:
    # after identical ephedrine exposure at pH 7.40 vs 6.85, re-challenging at normalized pH 7.40
    # yields matched blunted pressor rises compared with a naive control.
    tol_norm, tol_acid, naive = HemodynamicModel(patient), HemodynamicModel(patient), HemodynamicModel(patient)
    for _ in range(180):
        tol_norm.step(5.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=500.0, ph=7.40)
        tol_acid.step(5.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=500.0, ph=6.85)
    for model in (tol_norm, tol_acid, naive):
        for _ in range(120):
            model.step(5.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=0.0, ph=7.40)
    base_maps = [m.state.map for m in (tol_norm, tol_acid, naive)]
    for model in (tol_norm, tol_acid, naive):
        for _ in range(15):
            model.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=400.0, ph=7.40)
    norm_rise = tol_norm.state.map - base_maps[0]
    acid_rise = tol_acid.state.map - base_maps[1]
    naive_rise = naive.state.map - base_maps[2]
    assert acid_rise == pytest.approx(norm_rise, abs=0.5)
    assert acid_rise < 0.75 * naive_rise


def test_atropine_exceeds_glycopyrrolate_under_propofol(engine_factory, advance_time):
    """Under propofol, atropine raises HR more than glycopyrrolate and both exceed baseline."""
    tiva_a = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    base_hr = tiva_a.state.hr
    tiva_g = copy.deepcopy(tiva_a)
    tiva_a.give_drug_bolus("atropine", 1.0)
    tiva_g.give_drug_bolus("glyco", 0.4)
    advance_time(tiva_a, 300.0, dt=1.0, monitors=False)
    advance_time(tiva_g, 300.0, dt=1.0, monitors=False)
    assert tiva_a.state.hr > base_hr + 15.0
    assert tiva_g.state.hr > base_hr + 8.0
    assert tiva_a.state.hr > tiva_g.state.hr + 5.0


def test_ephedrine_retains_pressor_effect_at_one_hour(engine_factory, advance_time):
    """A repeat ephedrine bolus 1 h after the initial dose retains >55% of its pressor effect."""
    eph = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=4), start=True)
    advance_time(eph, 30.0, dt=1.0, monitors=False)
    m0 = eph.state.map
    eph.give_drug_bolus("ephedrine", 10.0)
    peak1 = m0
    for _ in range(300):
        advance_time(eph, 1.0, dt=1.0, monitors=False)
        peak1 = max(peak1, eph.state.map)
    # Advance ephedrine PK and hemodynamic tolerance directly for 50 min, then settle the full engine 5 min.
    eph_pk = eph.pk["ephedrine"]
    prop_ce, remi_ce, nore_ce = eph.state.propofol_ce, eph.state.remi_ce, eph.state.nore_ce
    for _ in range(50 * 6):
        eph_pk.step(10.0, 0.0)
        eph.hemo.step(10.0, prop_ce, remi_ce, nore_ce, -1.4, 40.0, 95.0, ce_ephedrine=eph_pk.state.ce)
    advance_time(eph, 300.0, dt=5.0, monitors=False)
    m1 = eph.state.map
    eph.give_drug_bolus("ephedrine", 10.0)
    peak2 = m1
    for _ in range(300):
        advance_time(eph, 1.0, dt=1.0, monitors=False)
        peak2 = max(peak2, eph.state.map)
    assert (peak2 - m1) > 0.55 * (peak1 - m0)


@pytest.mark.clinical
def test_awake_hfref_milrinone_unloads_svr_and_raises_co(engine_factory, advance_time):
    """Label milrinone dosing (50 mcg/kg over 10 min + 0.5 mcg/kg/min; DailyMed 2026) in awake HFrEF raises CO and lowers SVR (Baim 1983)."""
    engine = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=65, weight=75, height=172, sex="male", heart_failure="hfref",
    )
    base_co = engine.state.co
    base_svr = engine.state.svr
    base_map = engine.state.map

    # milri rate unit is mcg/kg/min: 5.0 mcg/kg/min for 10 min = 50 mcg/kg load.
    engine.set_drug_rate("milri", 5.0)
    advance_time(engine, 600.0, dt=2.0, monitors=False)
    engine.set_drug_rate("milri", 0.5)
    advance_time(engine, 600.0, dt=2.0, monitors=False)

    assert engine.state.co > base_co * 1.25
    assert engine.state.svr < base_svr * 0.80
    assert abs(engine.state.map - base_map) < 10.0

    # By contrast, a rapid 50 mcg/kg milrinone bolus in a normal anesthetized heart lowers MAP.
    normal = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True,
        age=65, weight=75, height=172, sex="male",
    )
    norm_map0 = normal.state.map
    normal.give_drug_bolus("milri", 50.0 * 75.0)
    advance_time(normal, 300.0, dt=2.0, monitors=False)
    assert normal.state.map < norm_map0 - 8.0


@pytest.mark.clinical
def test_atropine_chronotropic_response_declines_with_age(engine_factory, advance_time):
    """Older adults have smaller peak HR rises after atropine (Jose and Collison 1970; Dauchot and Gravenstein 1971)."""
    young = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=25)
    elderly = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=75)
    for eng in (young, elderly):
        eng.give_drug_bolus("atropine", 1.0)
        advance_time(eng, 120.0, dt=1.0, monitors=False)
    young_rise = young.state.hr - young.patient.baseline_hr
    assert young_rise > 25.0
    assert (elderly.state.hr - elderly.patient.baseline_hr) < 0.78 * young_rise


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("hypnotic", "h_dose", "blockers"),
    [
        pytest.param("propofol", 140.0, (("labetalol", 20.0),), id="propofol"),
        pytest.param("etomidate", 20.0, (("esmolol", 50.0), ("labetalol", 20.0)), id="etomidate"),
    ],
)
def test_beta_blockers_do_not_spike_map_under_induction_drugs(
    engine_factory, advance_time, hypnotic, h_dose, blockers
):
    """Esmolol and labetalol do not paradoxically raise MAP during propofol or etomidate induction."""
    ctrl = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    ctrl.set_airway_mode("ETT")
    ctrl.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    ctrl.set_vent_power(True)
    ctrl.give_drug_bolus(hypnotic, h_dose)
    advance_time(ctrl, 60.0, dt=2.0, monitors=False)

    treated = []
    for blocker, b_dose in blockers:
        arm = copy.deepcopy(ctrl)
        arm.give_drug_bolus(blocker, b_dose)
        treated.append(arm)

    max_excess = [-1e9] * len(treated)
    min_hr_diff = [1e9] * len(treated)
    for _ in range(90):
        advance_time(ctrl, 2.0, dt=2.0, monitors=False)
        for idx, arm in enumerate(treated):
            advance_time(arm, 2.0, dt=2.0, monitors=False)
            max_excess[idx] = max(max_excess[idx], arm.state.map - ctrl.state.map)
            min_hr_diff[idx] = min(min_hr_diff[idx], arm.state.hr - ctrl.state.hr)
    assert all(excess <= 0.5 for excess in max_excess)
    assert all(hr_diff < -3.0 for hr_diff in min_hr_diff)


@pytest.mark.clinical
def test_labetalol_pk_matches_mcneil_1984_and_daneshmend_1982():
    """McNeil and Louis 1984 / Daneshmend and Roberts 1982: IV labetalol central volume (~1.5 L/kg lean)
    matches 100 mg (0/15/30/60 min) and 35 mg plasma profiles."""
    p_mc = Patient(age=50.0, weight=75.0, height=172.0, sex="male")
    pk_lab = LabetalolPK(p_mc)
    pk_lab.state.c1 += 100_000.0 / pk_lab.v1
    c0 = pk_lab.state.c1
    pts = {}
    for m in range(1, 61):
        for _ in range(12):
            pk_lab.step(5.0, 0.0)
        if m in (15, 30, 60):
            pts[m] = pk_lab.state.c1
    assert 700.0 < c0 < 1200.0
    assert 260.0 < pts[15] < 450.0
    assert 150.0 < pts[30] < 280.0
    assert 110.0 < pts[60] < 210.0

    p_dan = Patient(age=22.0, weight=70.0, height=175.0, sex="male")
    pk_dan = LabetalolPK(p_dan)
    pk_dan.state.c1 += 35_000.0 / pk_dan.v1
    pts_dan = {}
    for m in range(1, 61):
        for _ in range(12):
            pk_dan.step(5.0, 0.0)
        if m in (15, 30, 60):
            pts_dan[m] = pk_dan.state.c1
    assert 95.0 < pts_dan[15] < 170.0
    assert 55.0 < pts_dan[30] < 110.0
    assert 40.0 < pts_dan[60] < 85.0


@pytest.mark.clinical
def test_esmolol_rapidly_slows_anesthetized_tachycardia_gold_1989(engine_factory, advance_time):
    """Gold 1989 (n=30, 80 mg + 12 mg/min): placebo-adjusted HR fell ~15 bpm at 75 s and
    12-14 bpm at 2-5 min (raw -26 bpm vs placebo -14 bpm as surgical stimulation waned)."""
    gold_eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True, age=55.0, weight=75.0, height=172.0, sex="male", baseline_map=125.0, baseline_hr=112.0,
    )
    gold_eng.set_drug_rate("remi", 0.0)
    gold_eng.pk["remi"].reset()
    advance_time(gold_eng, 180.0, dt=1.0, monitors=False)
    hr0 = gold_eng.state.hr
    gold_eng.give_drug_bolus("esmolol", 80.0)
    gold_eng.set_drug_rate("esmolol", 12000.0 / 75.0)
    advance_time(gold_eng, 75.0, dt=1.0, monitors=False)
    drop_75s = hr0 - gold_eng.state.hr
    advance_time(gold_eng, 165.0, dt=1.0, monitors=False)
    drop_4m = hr0 - gold_eng.state.hr
    assert drop_75s > 12.0
    assert 12.0 < drop_4m < 28.0


@pytest.mark.clinical
def test_esmolol_gray_1987_awake_hyperadrenergic_tachycardia_and_ga_monotonicity(engine_factory, advance_time):
    """Gray 1987 (n=20 awake post-cardiac-surgery, age 64, HR 97, 147 mcg/kg/min esmolol):
    HR fell 14 bpm (-14%). Excess sympathetic tachycardia above the calibrated 78 bpm
    resting cutoff stays beta-1-responsive awake and under GA without an awake-vs-GA inversion."""
    gray = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=64.0, weight=75.0, height=170.0, sex="male",
        baseline_map=104.0, baseline_hr=97.0,
    )
    advance_time(gray, 60.0, dt=1.0, monitors=False)
    hr0 = gray.state.hr
    gray.give_drug_bolus("esmolol", 37.5)
    gray.set_drug_rate("esmolol", 147.0)
    advance_time(gray, 600.0, dt=2.0, monitors=False)
    drop_gray = hr0 - gray.state.hr
    assert 10.0 < drop_gray < 18.0

    # Awake esmolol slowing increases monotonically across HR 70 -> 95 -> 115 and exceeds
    # 1 MAC sevoflurane slowing at matched pre-esmolol tachycardia (~115 bpm).
    awake_drops = []
    awake_pres = []
    for base_hr in (70.0, 95.0, 115.0):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True, age=55.0, weight=75.0, height=172.0, sex="male",
            baseline_map=95.0, baseline_hr=base_hr,
        )
        advance_time(eng, 60.0, dt=1.0, monitors=False)
        h_pre = eng.state.hr
        eng.give_drug_bolus("esmolol", 50.0)
        advance_time(eng, 120.0, dt=1.0, monitors=False)
        awake_pres.append(h_pre)
        awake_drops.append(h_pre - eng.state.hr)
    assert awake_drops[0] < awake_drops[1] < awake_drops[2]

    ga_tachy = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True, age=55.0, weight=75.0, height=172.0, sex="male",
        baseline_map=105.0, baseline_hr=127.0,
    )
    ga_tachy.set_drug_rate("remi", 0.0)
    ga_tachy.pk["remi"].reset()
    advance_time(ga_tachy, 180.0, dt=1.0, monitors=False)
    ga_pre = ga_tachy.state.hr
    assert abs(ga_pre - awake_pres[2]) < 2.0
    ga_tachy.give_drug_bolus("esmolol", 50.0)
    advance_time(ga_tachy, 120.0, dt=1.0, monitors=False)
    ga_drop = ga_pre - ga_tachy.state.hr
    assert awake_drops[2] > ga_drop


def test_labetalol_promptly_attenuates_active_phenylephrine_and_epinephrine(engine_factory, advance_time):
    """Labetalol promptly reverses both active phenylephrine pressor drive and epinephrine tachycardia."""
    pe_ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=32), start=True)
    pe_ctrl.set_drug_rate("phenyl", 100.0)
    advance_time(pe_ctrl, 120.0, dt=1.0, monitors=False)
    pe_lab = copy.deepcopy(pe_ctrl)
    pe_lab.give_drug_bolus("labetalol", 40.0)
    advance_time(pe_ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(pe_lab, 60.0, dt=1.0, monitors=False)
    assert pe_lab.state.map < pe_ctrl.state.map - 8.0

    epi_ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=34), start=True)
    epi_ctrl.set_drug_rate("epi", 10.0)
    advance_time(epi_ctrl, 120.0, dt=1.0, monitors=False)
    epi_lab = copy.deepcopy(epi_ctrl)
    epi_lab.give_drug_bolus("labetalol", 40.0)
    advance_time(epi_ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(epi_lab, 60.0, dt=1.0, monitors=False)
    assert epi_lab.state.hr < epi_ctrl.state.hr - 8.0


@pytest.mark.clinical
def test_richards_1977_iv_labetalol_bolus_hypotension(engine_factory, advance_time):
    """Richards 1977 (n=6 supine adults, IV labetalol 1.5 mg/kg): acute alpha-mediated MAP fall
    of ~15-25% with blunted reflex tachycardia."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True,
        age=33.0,
        weight=72.0,
        baseline_map=84.0,
        baseline_hr=68.0,
    )
    advance_time(eng, 30.0, dt=1.0, monitors=False)
    map0, hr0 = eng.state.map, eng.state.hr
    eng.give_drug_bolus("labetalol", 1.5 * 72.0)
    min_map = map0
    max_hr = hr0
    for _ in range(300):
        advance_time(eng, 1.0, dt=1.0, monitors=False)
        min_map = min(min_map, eng.state.map)
        max_hr = max(max_hr, eng.state.hr)
    rel_drop = (map0 - min_map) / map0
    assert 0.10 <= rel_drop <= 0.36
    assert max_hr - hr0 < 15.0


@pytest.mark.clinical
def test_mirakhur_1977_neostigmine_bradycardia_and_antimuscarinic_stability(engine_factory, advance_time):
    """Mirakhur 1977 (n=40): unopposed neostigmine causes severe bradycardia, while
    glycopyrrolate stabilizes HR better than atropine."""
    mir_base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True, age=53.0, weight=65.0, height=168.0, sex="female", baseline_hr=87.0,
    )
    mir_base.set_drug_rate("remi", 0.06)
    advance_time(mir_base, 180.0, dt=5.0, monitors=False)
    hr_traces: dict[str, list[float]] = {}
    for label, adj, adj_mg in (("alone", None, 0.0), ("glyco", "glyco", 0.5), ("atropine", "atropine", 1.2)):
        eng = copy.deepcopy(mir_base)
        hr0 = eng.state.hr
        eng.give_drug_bolus("neostigmine", 2.5)
        if adj is not None:
            eng.give_drug_bolus(adj, adj_mg)
        deltas = []
        for _ in range(7):
            advance_time(eng, 60.0, dt=2.0, monitors=False)
            deltas.append(eng.state.hr - hr0)
        hr_traces[label] = deltas

    assert min(hr_traces["alone"]) < -15.0
    assert abs(hr_traces["glyco"][0]) < abs(hr_traces["atropine"][0])
    assert hr_traces["atropine"][0] > 3.0 and hr_traces["atropine"][-1] < 0.0
    assert max(abs(x) for x in hr_traces["glyco"]) < max(abs(x) for x in hr_traces["atropine"])


@pytest.mark.clinical
def test_mirakhur_1977_high_dose_neostigmine_glycopyrrolate_hr_balance(engine_factory, advance_time):
    """Mirakhur 1977 / Ostheimer 1977: matched high-dose neostigmine + glycopyrrolate
    (5:1 mg ratio) keeps late HR balanced near baseline."""
    bal_base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True, age=53.0, weight=75.0, height=170.0, sex="male", baseline_hr=80.0,
    )
    bal_base.infusion_rates["remi"] = 0.0
    bal_base.pk["remi"].reset()
    advance_time(bal_base, 120.0, dt=5.0, monitors=False)
    for neo_mg, glyco_mg in ((3.5, 0.7), (5.0, 1.0)):
        eng = copy.deepcopy(bal_base)
        hr0 = eng.state.hr
        eng.give_drug_bolus("neostigmine", neo_mg)
        eng.give_drug_bolus("glyco", glyco_mg)
        late = []
        for minute in range(1, 8):
            advance_time(eng, 60.0, dt=5.0, monitors=False)
            if minute >= 4:
                late.append(eng.state.hr - hr0)
        assert -6.0 < min(late) and max(late) < 6.0


@pytest.mark.clinical
def test_mirakhur_1981_glycopyrrolate_graded_tachycardia(engine_factory, advance_time):
    """Mirakhur 1981 (n=120): IV glycopyrrolate at 5, 10, and 15 mcg/kg produces graded tachycardia."""
    glyco_rises = []
    for dose_ug_kg, wt, hr0_base in ((5.0, 60.0, 86.0), (10.0, 63.0, 82.0), (15.0, 73.0, 78.0)):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
            start=True, age=35.0, weight=wt, height=168.0, sex="female", baseline_hr=hr0_base,
        )
        eng.infusion_rates["remi"] = 0.0
        eng.pk["remi"].reset()
        eng.set_vaporizer(1.2)
        advance_time(eng, 240.0, dt=5.0, monitors=False)
        h0 = eng.state.hr
        eng.give_drug_bolus("glyco", dose_ug_kg * wt / 1000.0)
        advance_time(eng, 360.0, dt=5.0, monitors=False)
        glyco_rises.append(eng.state.hr - h0)
    assert 5.0 < glyco_rises[0] < 16.0
    assert glyco_rises[0] + 4.0 < glyco_rises[1] < 24.0
    assert glyco_rises[1] + 2.0 < glyco_rises[2] < 30.0


@pytest.mark.clinical
def test_herbstreit_2010_unneeded_neostigmine_impairs_pharyngeal_tone(engine_factory, advance_time):
    """Herbstreit 2010 (n=10): 0.03 mg/kg neostigmine after spontaneous recovery to TOF ~0.98
    (and without NMBA) impairs pharyngeal dilator tone while TOF stays >= 90%, whereas
    neostigmine at TOF 0.50-0.80 improves tone (rat partial-block reversal in Eikermann 2008)."""
    awake = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=35.0, weight=75.0, height=178.0, sex="male",
    )
    tone0 = awake.tof_pd.pharyngeal_tone_fraction()
    awake.give_drug_bolus("neostigmine", 0.04 * 75.0)
    awake.give_drug_bolus("glyco", 0.008 * 75.0)
    advance_time(awake, 480.0, dt=5.0, monitors=False)
    assert awake.state.tof >= 90.0
    assert awake.tof_pd.pharyngeal_tone_fraction() < tone0 - 0.15

    # Exact Herbstreit 2010 protocol: spontaneous recovery to normalized TOF 0.98 + 0.03 mg/kg neo.
    rec = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=34.0, weight=82.0, height=181.0, sex="male",
    )
    rec.tof_pd.ce = 0.516  # Normalized TOF ~0.98 (Herbstreit 2009/2010 recovery point)
    tone_rec = rec.tof_pd.pharyngeal_tone_fraction()
    assert 0.80 <= tone_rec <= 0.88
    rec.tof_pd.neostigmine_ce = 24.0  # ~10 min after 0.03 mg/kg IV neostigmine
    tone_post_neo = rec.tof_pd.pharyngeal_tone_fraction()
    assert tone_post_neo < tone_rec * 0.80
    assert 0.55 <= tone_post_neo <= 0.72

    # Partial residual block (TOF ~0.50): neostigmine still improves pharyngeal dilator tone.
    rec.tof_pd.neostigmine_ce = 0.0
    rec.tof_pd.ce = 0.93  # TOF ~50%
    tone_half_pre = rec.tof_pd.pharyngeal_tone_fraction()
    rec.tof_pd.neostigmine_ce = 24.0
    assert rec.tof_pd.pharyngeal_tone_fraction() > tone_half_pre + 0.15


@pytest.mark.clinical
def test_atropine_chronotropy_under_sevoflurane_vs_propofol_and_awake(engine_factory, advance_time):
    """Atropine produces a larger HR rise under volatile anesthesia than propofol
    (isoflurane vs propofol in Kimura 2002 extended to sevoflurane; Kanaya 2003;
    Yamaguchi 1988) without exceeding the awake rise (Horiguchi and Nishikawa 2002)."""
    rises = {}
    for kind in ("awake", "tiva", "balanced"):
        cfg = (
            SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1)
            if kind == "awake"
            else SimulationConfig(mode="steady_state", maint_type=kind, maintenance_fluid_ml_hr=0.0, rng_seed=1)
        )
        eng = engine_factory(config=cfg, start=True, age=40, weight=70.0, height=170.0, sex="male")
        advance_time(eng, 30.0, dt=2.0, monitors=False)
        hr0 = eng.state.hr
        eng.give_drug_bolus("atropine", 0.5)
        peak = hr0
        for _ in range(180):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            peak = max(peak, eng.state.hr)
        rises[kind] = peak - hr0
    assert 12.0 < rises["tiva"] < 23.0
    assert 23.0 < rises["balanced"] < rises["awake"]
    assert rises["balanced"] > rises["tiva"] + 7.0


@pytest.mark.clinical
def test_atropine_peaks_faster_than_glycopyrrolate_with_sustained_block(engine_factory, advance_time):
    """Mirakhur 1981 / Ostheimer 1977: IV atropine peaks earlier (~2-3.5 min) than glycopyrrolate
    (~4-6 min) while retaining sustained peripheral muscarinic block."""
    atrop = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    glyco = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    atrop.give_drug_bolus("atropine", 0.6)
    glyco.give_drug_bolus("glyco", 0.3)
    a_hrs, g_hrs = [], []
    for _ in range(300):
        advance_time(atrop, 2.0, dt=2.0, monitors=False)
        advance_time(glyco, 2.0, dt=2.0, monitors=False)
        a_hrs.append(atrop.state.hr)
        g_hrs.append(glyco.state.hr)
    a_peak_min = (a_hrs.index(max(a_hrs)) * 2.0) / 60.0
    g_peak_min = (g_hrs.index(max(g_hrs)) * 2.0) / 60.0
    assert 1.5 <= a_peak_min <= 3.6
    assert 3.8 <= g_peak_min <= 7.0
    assert a_peak_min < g_peak_min - 1.0
    assert atrop.state.hr > atrop.patient.baseline_hr + 12.0


@pytest.mark.clinical
def test_esmolol_preserves_beta2_bronchodilation_more_than_labetalol(engine_factory, advance_time):
    """Beta-1-selective esmolol spares beta-2 bronchodilation relative to non-selective labetalol
    (extending human beta-2 selectivity data in Hiatt 1985)."""
    esmo = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    labet = copy.deepcopy(esmo)
    esmo.set_bronchospasm(0.8)
    labet.set_bronchospasm(0.8)
    esmo.give_drug_bolus("esmolol", 70.0)
    esmo.set_drug_rate("esmolol", 150.0)
    labet.give_drug_bolus("labetalol", 40.0)
    advance_time(esmo, 120.0, dt=2.0, monitors=False)
    advance_time(labet, 120.0, dt=2.0, monitors=False)
    esmo.give_albuterol(4.0)
    labet.give_albuterol(4.0)
    advance_time(esmo, 240.0, dt=2.0, monitors=False)
    advance_time(labet, 240.0, dt=2.0, monitors=False)
    assert esmo.state.bronchospasm < labet.state.bronchospasm - 0.08


@pytest.mark.clinical
def test_kanaya_2002_propofol_enhances_ephedrine_over_sevoflurane(engine_factory, advance_time):
    """Kanaya 2002 (n=30, 0.1 mg/kg IV ephedrine): propofol anesthesia enhances the
    pressor response compared with awake and 2% sevoflurane states."""
    rises = {}
    for arm in ("awake", "sevo", "propofol"):
        mode = "awake" if arm == "awake" else "steady_state"
        maint = "balanced" if arm == "sevo" else "tiva"
        eng = engine_factory(
            config=SimulationConfig(mode=mode, maint_type=maint, dt=1.0, rng_seed=1),
            start=True, age=42.0, weight=58.0, height=162.0, sex="female",
            baseline_map=85.0, baseline_hr=68.0,
        )
        if arm != "awake":
            if arm == "sevo":
                eng.set_vaporizer(2.3)
            else:
                eng.set_drug_rate("remi", 0.0)
                eng.pk["remi"].reset()
                eng.infusion_rates["propofol"] = 0.100 * 58.0 / 60.0
            advance_time(eng, 360.0, dt=2.0, monitors=False)
        m0 = eng.state.map
        eng.give_drug_bolus("ephedrine", 0.1 * 58.0)
        peak = m0
        for _ in range(150):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            peak = max(peak, eng.state.map)
        rises[arm] = peak - m0

    assert rises["propofol"] > rises["sevo"] + 3.0
    assert rises["propofol"] > rises["awake"] + 3.0


@pytest.mark.clinical
def test_nitroglycerin_venoselective_icp_hpv_and_tolerance(engine_factory, advance_time):
    """Miller 1976 / Imhof 1980 / Anjou-Lindskog 1982 / Cottrell 1980 / Zimrin 1988:
    low-dose NTG selectively lowers venous preload, higher doses add SVR reduction, HPV
    inhibition lowers PaO2, cerebral venodilation raises ICP, and prolonged continuous
    infusion induces partial tolerance."""
    low = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    advance_time(low, 60.0, dt=1.0, monitors=False)
    high = copy.deepcopy(low)
    svr0, cvp0, lap0, icp0, pao2_0 = (
        low.state.svr, low.state.cvp, low.hemo.state.lap,
        low.cerebral.icp_mmhg, low.resp.state.p_arterial_o2,
    )
    low.set_drug_rate("nitroglycerin", 20.0)
    high.set_drug_rate("nitroglycerin", 100.0)
    advance_time(low, 360.0, dt=5.0, monitors=False)
    advance_time(high, 360.0, dt=5.0, monitors=False)

    # Low dose is venoselective; high dose adds arteriolar SVR reduction and ICP rise.
    assert low.hemo.state.lap < lap0 - 0.8 and low.state.cvp < cvp0 - 0.4
    assert low.state.svr > svr0 * 0.94
    assert high.state.svr < svr0 * 0.88
    assert high.state.map < low.state.map - 5.0
    assert high.cerebral.icp_mmhg > icp0 + 3.0
    assert high.resp.state.p_arterial_o2 < pao2_0 - 15.0

    # Continuous 6 h infusion builds tolerance and attenuates the MAP fall (dt=1 s avoids >1 s substepping).
    hemo_tol = HemodynamicModel(Patient())
    hemo_tol.initialize_steady_state(3.5, 2.0, 0.0)
    for _ in range(900):
        st_15m = hemo_tol.step(1.0, 3.5, 2.0, 0.0, -1.4, 40.0, 95.0, ce_ntg=15.0)
    for _ in range(21600):
        st_6h = hemo_tol.step(1.0, 3.5, 2.0, 0.0, -1.4, 40.0, 95.0, ce_ntg=15.0)
    assert hemo_tol._ntg_tolerance_state > 0.30
    assert st_6h.map > st_15m.map + 2.5


@pytest.mark.clinical
def test_nitroglycerin_copd_attenuates_pao2_drop(engine_factory, advance_time):
    """Anjou-Lindskog 1982, 1984: COPD attenuates the NTG HPV-inhibition PaO2 drop relative to normal lungs."""
    norm = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    copd = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True, copd_severity=0.8,
    )
    advance_time(norm, 60.0, dt=5.0, monitors=False)
    advance_time(copd, 60.0, dt=5.0, monitors=False)
    norm_pao2_0 = norm.resp.state.p_arterial_o2
    copd_pao2_0 = copd.resp.state.p_arterial_o2
    norm.set_drug_rate("nitroglycerin", 100.0)
    copd.set_drug_rate("nitroglycerin", 100.0)
    advance_time(norm, 600.0, dt=5.0, monitors=False)
    advance_time(copd, 600.0, dt=5.0, monitors=False)
    assert (norm_pao2_0 - norm.resp.state.p_arterial_o2) > 15.0
    assert (copd_pao2_0 - copd.resp.state.p_arterial_o2) < (norm_pao2_0 - norm.resp.state.p_arterial_o2)


@pytest.mark.clinical
def test_nitroglycerin_unloads_cad_ischemia(engine_factory, advance_time):
    """Kaplan 1976: in active CAD ischemia, NTG unloads LAP, raises S/D ratio, and lowers ST depression."""
    cad_base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, coronary_flow_reserve=1.05, baseline_map=130.0, heart_failure="hfref",
    )
    cad_base.set_drug_rate("epi", 4.0)
    advance_time(cad_base, 300.0, dt=5.0, monitors=False)
    cad_ctrl = copy.deepcopy(cad_base)
    cad_ntg = copy.deepcopy(cad_base)
    cad_ntg.set_drug_rate("nitroglycerin", 35.0)
    advance_time(cad_ctrl, 300.0, dt=5.0, monitors=False)
    advance_time(cad_ntg, 300.0, dt=5.0, monitors=False)
    assert cad_ntg.hemo.state.lap < cad_ctrl.hemo.state.lap - 2.0
    assert cad_ntg.hemo.coronary.supply_demand_ratio > cad_ctrl.hemo.coronary.supply_demand_ratio + 0.05
    assert cad_ntg.hemo.coronary.st_depression_mv < cad_ctrl.hemo.coronary.st_depression_mv - 0.015


@pytest.mark.clinical
def test_nicardipine_arterial_vasodilation_hfref_hepatic_and_neutral_icp(engine_factory, advance_time):
    """Cheung 1999 / Bernard 1991, 1992 / Aroney 1989 / Razak 1990 / Nishiyama 2000 / Suard 2025:
    bolus nicardipine peaks near 1-2 min with arterial SVR reduction and preserved CVP/ICP,
    raises CO in HFrEF via afterload unloading, slows washout in hepatic impairment, and inhibits HPV."""
    bol = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    advance_time(bol, 60.0, dt=1.0, monitors=False)
    map0, cvp0, icp0 = bol.state.map, bol.state.cvp, bol.cerebral.icp_mmhg
    bol.give_drug_bolus("nicardipine", 1.0)
    min_map, t_nadir = map0, 0.0
    for idx in range(180):
        advance_time(bol, 1.0, dt=1.0, monitors=False)
        if bol.state.map < min_map:
            min_map = bol.state.map
            t_nadir = float(idx + 1)
    assert 45.0 <= t_nadir <= 135.0
    assert map0 - min_map > 12.0
    assert abs(bol.state.cvp - cvp0) < 0.8
    assert abs(bol.cerebral.icp_mmhg - icp0) < 0.25

    # HFrEF afterload reduction raises cardiac output without dropping LAP below preload collapse.
    hf = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True, heart_failure="hfref",
    )
    advance_time(hf, 60.0, dt=1.0, monitors=False)
    co0, svr0 = hf.state.co, hf.state.svr
    hf.set_drug_rate("nicardipine", 5.0)
    advance_time(hf, 1800.0, dt=5.0, monitors=False)
    assert hf.state.svr < svr0 * 0.84
    assert hf.state.co > co0 * 1.12

    # Hepatic impairment slows nicardipine elimination.
    from anasim.patient.pk_models import NicardipinePK

    retained = {}
    for label, hep in (("normal", 1.0), ("impaired", 0.5)):
        pk = NicardipinePK(Patient(hepatic_function=hep))
        rate_mg_s = 5.0 / 3600.0
        for _ in range(360):
            pk.step(5.0, rate_mg_s)
        ce_end = pk.state.ce
        for _ in range(360):
            pk.step(5.0, 0.0)
        retained[label] = pk.state.ce / max(1e-6, ce_end)
    assert retained["impaired"] > retained["normal"] + 0.03

    # Obese GA HPV inhibition lowers PaO2 relative to time-matched obese control.
    ob = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, weight=130.0, height=170.0,
    )
    advance_time(ob, 120.0, dt=5.0, monitors=False)
    ob_ctrl = copy.deepcopy(ob)
    ob.give_drug_bolus("nicardipine", 2.0)
    ob.set_drug_rate("nicardipine", 10.0)
    advance_time(ob, 600.0, dt=5.0, monitors=False)
    advance_time(ob_ctrl, 600.0, dt=5.0, monitors=False)
    assert ob.resp.state.p_arterial_o2 < ob_ctrl.resp.state.p_arterial_o2 - 8.0


@pytest.mark.clinical
def test_nicardipine_terminal_pk_and_coronary_vasodilator_cfr_ceiling(engine_factory, advance_time):
    """Cook 1990 / Wilson 1987, 1990 / Aarnoudse 2004 / Ogilby 1992 / Takeishi 1994 / Brown 1981:
    NicardipinePK matches 3-compartment t1/2_gamma (~14.4 h) and Varea (~8.4 L/kg); neither
    nicardipine nor adenosine bypasses fixed epicardial stenosis CFR, hypotensive nicardipine
    in normotensive CAD SVT worsens ischemia while nitroglycerin relieves it, and adenosine
    hyperemia provokes coronary steal in severe CAD while sparing normal coronaries."""
    import math

    from anasim.patient.pk_models import NicardipinePK
    from anasim.physiology.coronary import CoronaryModel

    pk84 = NicardipinePK(Patient(weight=84.5))
    mat_a, _ = pk84.get_ss_matrices()
    eigs = np.sort(np.abs(np.linalg.eigvals(mat_a[:3, :3])))
    t_half_gamma_h = (math.log(2.0) / float(eigs[0])) / 60.0
    v_area_l_kg = (pk84.cl1_base / float(eigs[0])) / 84.5
    assert 11.0 <= t_half_gamma_h <= 18.0
    assert 6.0 <= v_area_l_kg <= 11.0

    # Isolated fixed-hemodynamics check: neither nicardipine nor adenosine exceeds CFR, and
    # adenosine provokes steal in severe CAD while sparing normal coronaries.
    for cfr in (5.0, 2.0, 1.3):
        cm_base = CoronaryModel(cfr, 70.0, 90.0, 9.0)
        cm_nic = CoronaryModel(cfr, 70.0, 90.0, 9.0)
        cm_adeno = CoronaryModel(cfr, 70.0, 90.0, 9.0)
        cm_base.step(60.0, 70.0, 120.0, 72.0, 9.0, 13.5, 98.0)
        cm_nic.step(60.0, 70.0, 120.0, 72.0, 9.0, 13.5, 98.0, microvascular_dilation=0.85)
        cm_adeno.step(60.0, 70.0, 120.0, 72.0, 9.0, 13.5, 98.0, adenosine_hyperemia=0.90)
        assert cm_nic.supply_demand_ratio <= cm_base.supply_demand_ratio + 1e-6
        if cfr >= 3.5:
            assert cm_adeno.supply_demand_ratio == pytest.approx(cm_base.supply_demand_ratio, rel=1e-6)
        elif cfr <= 1.3:
            assert cm_adeno.supply_demand_ratio < cm_base.supply_demand_ratio * 0.90
    # Continuity across reserve = 2.5 at low DBP (no step jump in nicardipine conductance).
    cm_lo = CoronaryModel(2.499, 70.0, 90.0, 9.0)
    cm_hi = CoronaryModel(2.501, 70.0, 90.0, 9.0)
    cm_lo.step(0.0, 120.0, 140.0, 55.0, 9.0, 13.5, 98.0, microvascular_dilation=0.85)
    cm_hi.step(0.0, 120.0, 140.0, 55.0, 9.0, 13.5, 98.0, microvascular_dilation=0.85)
    assert cm_lo.supply_demand_ratio == pytest.approx(cm_hi.supply_demand_ratio, abs=1e-3)

    # Full-engine normotensive CAD SVT: crashing MAP with 2 mg nicardipine worsens ischemia,
    # whereas nitroglycerin relieves stenosis resistance and improves S/D and ST depression.
    svt = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True, coronary_flow_reserve=2.0,
    )
    svt.hemo.rhythm_type = RhythmType.SVT
    advance_time(svt, 180.0, dt=1.0, monitors=False)
    svt_nic = copy.deepcopy(svt)
    svt_ntg = copy.deepcopy(svt)
    svt_nic.give_drug_bolus("nicardipine", 2.0)
    svt_ntg.set_drug_rate("nitroglycerin", 50.0)
    for eng in (svt, svt_nic, svt_ntg):
        advance_time(eng, 90.0, dt=1.0, monitors=False)
    assert svt_nic.state.map < svt.state.map - 15.0
    assert svt_nic.hemo.coronary.supply_demand_ratio < svt.hemo.coronary.supply_demand_ratio - 0.05
    assert svt_nic.hemo.coronary.st_depression_mv > svt.hemo.coronary.st_depression_mv + 0.015
    assert svt_ntg.hemo.coronary.supply_demand_ratio > svt.hemo.coronary.supply_demand_ratio + 0.03
    assert svt_ntg.hemo.coronary.st_depression_mv < svt.hemo.coronary.st_depression_mv - 0.01


@pytest.mark.clinical
def test_clevidipine_arterial_selectivity_rapid_washout_hypothermia_hpv_and_guardrails(
    engine_factory, advance_time,
):
    """Bailey 2002 / Kieler-Jensen 2000 / Ericsson 1999a (in vitro whole blood), 1999b, 2000:
    clevidipine lowers arterial SVR and MAP while preserving CVP, ICP, and SV, shows ultrashort
    esterase washout (CSHT <2.5 min), hypothermia-slowed clearance (~1.8x at 30 C),
    renal/hepatic independence, HPV attenuation, and CCB safety advisories in LAST/MH."""
    from anasim.core.clinical_actions import check_drug_administration
    from anasim.patient.pk_models import ClevidipinePK

    # 1. Kieler-Jensen 2000 arterial selectivity (lower SVR/MAP) with preserved SV, CVP, and ICP.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    map0, svr0, cvp0, icp0, sv0 = (
        eng.state.map, eng.state.svr, eng.state.cvp, eng.cerebral.icp_mmhg, eng.state.sv,
    )
    eng.set_drug_rate("clevidipine", 12.0)
    advance_time(eng, 300.0, dt=2.0, monitors=False)
    assert eng.state.svr < svr0 * 0.85
    assert eng.state.map < map0 - 7.0
    assert eng.state.sv >= sv0 * 0.99
    assert abs(eng.state.cvp - cvp0) < 0.6
    assert abs(eng.cerebral.icp_mmhg - icp0) < 0.25

    # Ultrashort washout after stopping infusion (CSHT <2.5 min; Ericsson 2000).
    ce_end = eng.state.clevidipine_ce
    eng.set_drug_rate("clevidipine", 0.0)
    advance_time(eng, 150.0, dt=1.0, monitors=False)
    assert eng.state.clevidipine_ce < 0.50 * ce_end
    advance_time(eng, 210.0, dt=2.0, monitors=False)
    assert eng.state.clevidipine_ce < 0.22 * ce_end
    assert eng.state.map > map0 - 3.0

    # 2. Ericsson 1999a (in vitro whole blood): hypothermia 30 °C vs 37 °C raises steady-state Ce ~1.8x; renal/hepatic independent.
    pk_37 = ClevidipinePK(Patient())
    pk_30 = ClevidipinePK(Patient())
    pk_organ = ClevidipinePK(Patient(renal_function=0.1, hepatic_function=0.5))
    pk_37.update_hemodynamics(1.0, 1.0, temp_c=37.0)
    pk_30.update_hemodynamics(1.0, 1.0, temp_c=30.0)
    pk_organ.update_hemodynamics(1.0, 1.0, temp_c=37.0)
    rate_ug_s = 6.0 * 1000.0 / 3600.0
    for _ in range(180):
        pk_37.step(5.0, rate_ug_s)
        pk_30.step(5.0, rate_ug_s)
        pk_organ.step(5.0, rate_ug_s)
    assert 1.65 <= pk_30.state.ce / pk_37.state.ce <= 2.00
    assert pk_organ.state.ce == pytest.approx(pk_37.state.ce, rel=1e-6)

    # 3. HPV inhibition lowers PaO2 in obese lung relative to time-matched control.
    ob = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, weight=130.0, height=170.0,
    )
    advance_time(ob, 120.0, dt=5.0, monitors=False)
    ob_ctrl = copy.deepcopy(ob)
    ob.set_drug_rate("clevidipine", 16.0)
    advance_time(ob, 420.0, dt=5.0, monitors=False)
    advance_time(ob_ctrl, 420.0, dt=5.0, monitors=False)
    assert ob.resp.state.p_arterial_o2 < ob_ctrl.resp.state.p_arterial_o2 - 6.0

    # 4. Clinical CCB guardrails during LAST and MH.
    last_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    last_eng.trigger_last_crisis("bupivacaine", 150.0)
    advance_time(last_eng, 30.0, dt=1.0, monitors=False)
    fb_last = check_drug_administration(last_eng, "clevidipine")
    assert fb_last is not None and fb_last.code == "ccb_in_last"

    mh_eng = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1), start=True)
    mh_eng.start_malignant_hyperthermia()
    advance_time(mh_eng, 30.0, dt=1.0, monitors=False)
    fb_mh = check_drug_administration(mh_eng, "clevidipine")
    assert fb_mh is not None and fb_mh.code == "ccb_in_mh"


@pytest.mark.clinical
def test_methylene_blue_antagonizes_nitroglycerin_sgc_vasodilation(engine_factory, advance_time):
    """Bovine coronary artery sGC/GTN inhibition (Gruetter 1981) calibrated to partial
    human antagonism: IV methylene blue blunts nitroglycerin hypotension, epicardial
    coronary dilation, and cerebral venodilator ICP rise."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    ntg = copy.deepcopy(base)
    ntg_mb = copy.deepcopy(base)
    ntg.set_drug_rate("nitroglycerin", 100.0)
    ntg_mb.give_drug_bolus("methylene_blue", 140.0)
    ntg_mb.set_drug_rate("nitroglycerin", 100.0)
    advance_time(base, 600.0, dt=5.0, monitors=False)
    advance_time(ntg, 600.0, dt=5.0, monitors=False)
    advance_time(ntg_mb, 600.0, dt=5.0, monitors=False)
    assert ntg.state.map < base.state.map - 10.0
    assert ntg_mb.state.map > ntg.state.map + 6.0
    assert ntg_mb.hemo.epicardial_coronary_dilation < ntg.hemo.epicardial_coronary_dilation * 0.70
    assert ntg_mb.hemo.vasodilator_icp_add < ntg.hemo.vasodilator_icp_add * 0.70


@pytest.mark.invariant
def test_dhp_shared_saturation_and_multiclass_vasodilator_svr_floor(engine_factory, advance_time):
    """Nicardipine and clevidipine saturate monotonically on shared L-type Ca2+ channels
    without partial-agonist reversal, and stacked vasodilators stay bounded above the SVR floor."""
    from anasim.physiology.hemodynamics import HemodynamicModel

    h_nic = HemodynamicModel(Patient())
    h_both = HemodynamicModel(Patient())
    s_nic = h_nic.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_nicardipine=500.0)
    s_both = h_both.step(1.0, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, ce_nicardipine=500.0, ce_clevidipine=500.0)
    assert s_both.svr <= s_nic.svr + 1e-9
    assert s_both.svr > s_nic.svr * 0.80
    assert h_both.vasodilator_hpv_inhib >= h_nic.vasodilator_hpv_inhib
    assert h_both.vasodilator_hpv_inhib < 0.70

    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    stacked = copy.deepcopy(base)
    stacked.set_drug_rate("nicardipine", 15.0)
    stacked.set_drug_rate("nitroglycerin", 200.0)
    stacked.set_drug_rate("milri", 0.75)
    advance_time(base, 600.0, dt=5.0, monitors=False)
    advance_time(stacked, 600.0, dt=5.0, monitors=False)
    assert stacked.state.svr > base.state.svr * 0.35
    assert stacked.state.map > 30.0


@pytest.mark.clinical
def test_adenosine_beta_blocker_additive_av_delay_without_threshold_shift(engine_factory, advance_time):
    """Lai 1996 / Lauer 1994: beta-blockade adds modest AV-nodal conduction delay to
    sub-maximal adenosine without dramatically shifting its A1 block threshold."""
    ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    bb = copy.deepcopy(ctrl)
    bb.give_drug_bolus("esmolol", 70.0)
    advance_time(ctrl, 30.0, dt=0.5, monitors=False)
    advance_time(bb, 30.0, dt=0.5, monitors=False)
    ctrl.give_drug_bolus("adenosine", 3.0)
    bb.give_drug_bolus("adenosine", 3.0)
    peak_ctrl = peak_bb = 0.0
    for _ in range(80):
        advance_time(ctrl, 0.5, dt=0.5, monitors=False)
        advance_time(bb, 0.5, dt=0.5, monitors=False)
        peak_ctrl = max(peak_ctrl, ctrl.hemo.adenosine_av_block)
        peak_bb = max(peak_bb, bb.hemo.adenosine_av_block)
    assert 0.01 < (peak_bb - peak_ctrl) < 0.12
