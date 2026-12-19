"""Fentanyl and stimulation cardiovascular calibration, with induction and intubation replays."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from anasim.core.projection import stimulus_tolerance
from anasim.core.runtime import step_disturbances, stimulus_effects
from anasim.core.state import SimulationConfig
from anasim.patient.pd.anesthesia import opioid_equivalent
from anasim.web import WebSession
from tests.intubation_replays import (
    BILLARD_CASES,
    SAWANO_CASES,
    replay_billard,
    replay_sawano,
)


@pytest.mark.clinical
@pytest.mark.parametrize("fentanyl,propofol,baseline_sbp,increase,reference,hr,hr_percent,hr_reference", [
    (1.2, 16.4, 92.8, 19.5, 92.3 * 0.245, 70.3, 8.5, 83.7 * 0.203),
    (1.2, 32.6, 79.6, 20.2, 70.3 * 0.287, 60.4, 13.2, 65.2 * 0.199),
    (2.6, 10.6, 95.5, 15.0, 92.3 * 0.245, 64.9, 7.7, 83.7 * 0.203),
    (2.6, 21.2, 86.4, 11.9, 70.3 * 0.287, 60.8, 4.8, 65.2 * 0.199),
    (4.1, 9.8, 90.6, 12.0, 92.3 * 0.245, 62.1, 4.8, 83.7 * 0.203),
    (4.1, 19.6, 78.0, 7.8, 70.3 * 0.287, 61.4, 3.3, 65.2 * 0.199),
    (5.5, 7.9, 88.7, 7.2, 92.3 * 0.245, 60.9, 3.3, 83.7 * 0.203),
    (5.5, 15.7, 74.8, 2.0, 70.3 * 0.287, 56.5, 1.8, 65.2 * 0.199),
])
def test_kazama_fentanyl_cardiovascular_calibration(
    engine_factory, fentanyl, propofol, baseline_sbp, increase, reference, hr, hr_percent, hr_reference,
):
    """Kazama 1997 Tables 2-3: absolute SBP rises at the motor Cp50 and Cp95,
    relative to the no-fentanyl rise. Infusions were held to equilibrium, so
    plasma concentrations stand for effect sites. SBP and HR have separate fits.
    """
    engine = engine_factory(start=True)
    engine.start_disturbance("stim_intubation_pulse")
    engine.state.time += 40.0
    engine.state.hypnotic_response_ce = engine.state.hypnotic_ce = propofol
    engine._tol_current = stimulus_tolerance(engine)
    control = step_disturbances(engine, 0.1)
    engine.state.fentanyl_ce = fentanyl
    engine.state.opioid_ce = opioid_equivalent(0.0, fentanyl)
    engine._tol_current = stimulus_tolerance(engine)
    treated = step_disturbances(engine, 0.1)
    expected_fraction = baseline_sbp * increase / 100.0 / reference
    assert treated.svr / control.svr == pytest.approx(expected_fraction, abs=0.11)
    assert treated.sv / control.sv == pytest.approx(treated.svr / control.svr)
    expected_hr_fraction = hr * hr_percent / 100.0 / hr_reference
    assert treated.hr / control.hr == pytest.approx(expected_hr_fraction, abs=0.14)


def test_intubation_transient_preserves_ongoing_surgery_and_expires(advance_time):
    session = WebSession({"mode": "steady_state"})
    engine = session.engine
    engine.start()
    engine.set_airway_mode("Mask")
    profile, started = engine.disturbance_profile, engine.disturbance_start_time
    engine.attempt_intubation()
    assert engine.intubation_start_time == engine.state.time
    advance_time(engine, 20, dt=0.1, monitors=False)
    combined = stimulus_effects(engine, 0.1)
    pulse_start = engine.intubation_start_time
    engine.intubation_start_time = None
    surgery = stimulus_effects(engine, 0.1)
    engine.intubation_start_time = pulse_start
    assert combined.hr > surgery.hr and combined.svr > surgery.svr
    advance_time(engine, 281, dt=1.0, monitors=False)
    assert engine.intubation_start_time is None
    assert engine.disturbance_active and (engine.disturbance_profile, engine.disturbance_start_time) == (profile, started)


@pytest.mark.clinical
def test_billard_bolus_pressure_and_hr_calibration():
    """Billard 1994 Tables 1-3: bolus transfer of the Kazama fentanyl fit, before
    and 1 min after intubation averaged over 10 s, for all four propofol doses.

    These cohorts also calibrate the stimulus profile, so the RMSE bounds guard
    the calibration. SBP rises remain too small at every fentanyl dose, and HR
    rises with fentanyl 6-7 bpm too small. python -m tests.intubation_replays
    prints the full errors.
    """
    pressure_rises, hr_rises = [], []
    errors = []
    for dose in (0.0, 2.0, 4.0):
        cohorts = [case for case in BILLARD_CASES if case.fentanyl == dose]
        readings = [replay_billard(case) for case in cohorts]
        pressure_rises.append(float(np.mean([after.sbp - before.sbp for before, after in readings])))
        for case, (before, after) in zip(cohorts, readings, strict=True):
            errors.append((before.sbp - case.pre_sbp,
                           (after.sbp - before.sbp) - (case.post_sbp - case.pre_sbp),
                           (after.hr - before.hr) - (case.post_hr - case.pre_hr)))
        hr_rises.append(float(np.mean([after.hr - before.hr for before, after in readings])))
    assert 0.0 < pressure_rises[2] < pressure_rises[1] < pressure_rises[0]
    assert 0.0 < hr_rises[2] < hr_rises[1] < hr_rises[0]
    pre_sbp_rmse, sbp_rise_rmse, hr_rise_rmse = np.sqrt(np.mean(np.square(errors), axis=0))
    assert pre_sbp_rmse < 15.0
    assert sbp_rise_rmse < 25.0
    assert hr_rise_rmse < 8.0


@pytest.mark.clinical
@pytest.mark.parametrize("case,ci_sd,svi_sd", [
    (SAWANO_CASES[0], 1.4, 16.0),
    (SAWANO_CASES[1], 1.1, 7.0),
    (SAWANO_CASES[2], 0.9, 11.0),
], ids=["no_fentanyl", "fentanyl_2", "fentanyl_4"])
def test_sawano_normotensive_pressure_and_flow_calibration(case, ci_sd, svi_sd):
    """Sawano 2013 Table 2a: MAP before and 1-10 min after intubation within two
    of the cohort's median SDs across readings, as for other research
    inductions; HR at 1 and 3-10 min, and CI and SVI at 1 min, within one SD.
    CI and SVI rise at intubation, and HR does not rebound after 3 min.
    """
    predicted = replay_sawano(case)
    map_sd = float(np.median(case.map_sd))
    for model, observed, pt_sd in zip(predicted[1:], case.observed[1:], case.map_sd[1:], strict=True):
        # Allow 2 SD using the larger of the cohort median SD and the point-specific SD
        # (e.g., Sawano Table 2a 1-min intubation SD is 14 mmHg vs quiet-period SD 4-5 mmHg).
        assert model.map == pytest.approx(observed.map, abs=2 * max(map_sd, float(pt_sd)))
    for index in (2, 4, 5, 6, 7):
        assert predicted[index].hr == pytest.approx(case.observed[index].hr, abs=case.hr_sd[index])
    assert predicted[2].ci == pytest.approx(case.observed[2].ci, abs=ci_sd)
    assert predicted[2].svi == pytest.approx(case.observed[2].svi, abs=svi_sd)
    assert predicted[2].ci > predicted[1].ci
    assert predicted[2].svi > predicted[1].svi
    # Observed HR falls 3-7 bpm from 3 to 10 min; allow 1 bpm for rounding.
    assert max(point.hr for point in predicted[5:]) <= predicted[4].hr + 1.0


@pytest.mark.clinical
def test_hayakawa_propofol_fentanyl_pressure_hr_and_flow(engine_factory, advance_time):
    """Hayakawa-Fujii 2001 Table 1: SBP/DBP 102/57, HR 67, and CO 4.4 L/min
    3 min after induction; MAP near 94 and HR near 72 in the first minute after
    intubation; SBP/DBP 110/61, HR 70, and CO 5.2 L/min 3 min after
    intubation. Bounds allow the reported SD.
    """
    base = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=4), start=True,
        age=52.5, weight=60, height=165, sex="male", baseline_hr=71,
        baseline_map=77.0 + (134.0 - 77.0) / 3.0,
    )
    base.set_airway_mode("ETT")
    base.set_vent_settings(rr=12, vt=0.6, peep=0.0, ie="1:2", mode="VCV")
    base.set_vent_power(True)
    base.set_fgf(6.0, 0.0)
    base.set_continuous_fluid_rate(10.0 * base.patient.weight)
    base.give_drug_bolus("fentanyl", 3.0 * base.patient.weight)

    def reading(eng):
        s = eng.state
        return SimpleNamespace(sbp=s.sbp, map=s.map, hr=s.hr, co=s.co)

    advance_time(base, 60.0, dt=0.5, monitors=False)
    base.give_drug_bolus("propofol", 2.0 * base.patient.weight)
    advance_time(base, 180.0, dt=0.5, monitors=False)
    induction = reading(base)
    advance_time(base, 60.0, dt=0.5, monitors=False)
    assert induction.sbp == pytest.approx(102.0, abs=13.0)
    assert induction.map == pytest.approx((102.0 + 2.0 * 57.0) / 3.0, abs=11.0)
    assert induction.hr == pytest.approx(67.0, abs=11.0)
    assert induction.co == pytest.approx(4.4, abs=1.2)

    for intubation_minutes in (4.0, 5.0):
        engine = copy.deepcopy(base) if intubation_minutes == 4.0 else base
        if intubation_minutes == 5.0:
            advance_time(engine, 60.0, dt=0.5, monitors=False)
        engine.start_disturbance("stim_intubation_pulse")
        engine.set_drug_rate("propofol", 100.0)  # mcg/kg/min = 6 mg/kg/h.
        engine.set_fgf(3.0, 0.0, n2o_l_min=3.0)
        advance_time(engine, 60.0, dt=0.5, monitors=False)
        intubation = reading(engine)
        advance_time(engine, 120.0, dt=0.5, monitors=False)
        after = reading(engine)
        assert intubation.map == pytest.approx(94.0, abs=20.0)
        assert intubation.hr == pytest.approx(72.0, abs=11.0)
        assert after.sbp == pytest.approx(110.0, abs=20.0)
        assert after.map == pytest.approx((110.0 + 2.0 * 61.0) / 3.0, abs=16.0)
        assert after.hr == pytest.approx(70.0, abs=11.0)
        assert after.co == pytest.approx(5.2, abs=1.3)


def test_opioids_without_propofol_cause_bradycardia_and_fentanyl_blunts_ketamine_pressor(
    engine_factory, advance_time
):
    """Awake fentanyl slows HR without raising SV/MAP, and fentanyl blunts ketamine intubation surge."""
    awake = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    awake.set_airway_mode("ETT")
    awake.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5.0, ie="1:2")
    awake.set_vent_power(True)
    advance_time(awake, 60.0, dt=1.0, monitors=False)
    hr0, map0, sv0 = awake.state.hr, awake.state.map, awake.state.sv
    awake.give_drug_bolus("fentanyl", 350.0)
    advance_time(awake, 180.0, dt=1.0, monitors=False)
    assert awake.state.hr < hr0 - 1.5
    assert awake.state.sv <= sv0 + 3.0
    assert awake.state.map <= map0 + 1.0

    p_ket, _ = awake.response.cardiovascular_response_fractions(
        0.0, 0.0, ce_ketamine=1.5, intensity=1.0, ce_fentanyl=0.0,
    )
    p_kf, _ = awake.response.cardiovascular_response_fractions(
        0.0, 0.0, ce_ketamine=1.5, intensity=1.0, ce_fentanyl=6.7,
    )
    assert p_kf < 0.65 * p_ket


@pytest.mark.clinical
def test_lone_fentanyl_vagal_bradycardia_and_propofol_synergy_vettorello_stanley_van_aken(
    engine_factory, advance_time,
):
    """Vettorello 2008 and Stanley and Webster 1978: lone fentanyl slows HR dose-dependently
    via antimuscarinic-reversible central vagal tone with modest-to-moderate MAP fall.
    Van Aken 1988: adding fentanyl 3 mcg/kg to propofol 2.4 mg/kg deepens MAP, HR, and CO
    falls relative to propofol alone without raising SVR.
    """
    # Lone fentanyl dose-response (1 -> 4 mcg/kg) and atropine reversibility.
    base_fent = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=42, weight=70.0, height=172.0, sex="male", baseline_map=89.0, baseline_hr=72.0,
    )
    base_fent.set_airway_mode("ETT")
    base_fent.set_vent_settings(rr=12.0, vt=0.5, peep=0.0, ie="1:2", mode="VCV")
    base_fent.set_vent_power(True)
    advance_time(base_fent, 60.0, dt=2.0, monitors=False)
    hr_drops = {}
    for dose in (1.0, 4.0):
        eng = copy.deepcopy(base_fent)
        h0, m0 = eng.state.hr, eng.state.map
        eng.give_drug_bolus("fentanyl", dose * 70.0)
        advance_time(eng, 300.0, dt=2.0, monitors=False)
        hr_drops[dose] = eng.state.hr - h0
        assert -12.0 < eng.state.map - m0 < 1.0
        if dose == 4.0:
            hr_pre_atr = eng.state.hr
            eng.give_drug_bolus("atropine", 0.6)
            advance_time(eng, 120.0, dt=2.0, monitors=False)
            assert eng.state.hr > hr_pre_atr + 5.0
    assert hr_drops[4.0] < hr_drops[1.0] < -0.8

    # Van Aken 1988: propofol 2.4 mg/kg alone vs fentanyl 3 mcg/kg + propofol 2.4 mg/kg at 3 min.
    arms = {}
    for fent_dose in (0.0, 3.0):
        eng = engine_factory(
            config=SimulationConfig(
                mode="awake", concomitant_opioids=fent_dose > 0.0,
                maintenance_fluid_ml_hr=700.0, rng_seed=1,
            ),
            start=True, age=58, weight=70.0, height=170.0, sex="male", baseline_map=102.0, baseline_hr=82.0,
        )
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12.0, vt=0.55, peep=0.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        advance_time(eng, 60.0, dt=1.0, monitors=False)
        bh, bc, br = eng.state.hr, eng.state.co, eng.state.svr
        if fent_dose > 0.0:
            eng.give_drug_bolus("fentanyl", fent_dose * 70.0)
        eng.set_fgf(1.8, 0.0, n2o_l_min=4.2)
        eng.infusion_rates["propofol"] = 2.4 * 70.0 / 60.0
        advance_time(eng, 60.0, dt=1.0, monitors=False)
        eng.infusion_rates["propofol"] = 0.0
        advance_time(eng, 120.0, dt=1.0, monitors=False)
        arms[fent_dose] = (
            eng.state.map, eng.state.hr - bh,
            100.0 * (eng.state.co / bc - 1.0), 100.0 * (eng.state.svr / br - 1.0),
        )
    assert arms[3.0][0] < arms[0.0][0] - 5.0
    assert arms[3.0][1] < arms[0.0][1] - 8.0
    assert arms[3.0][2] < arms[0.0][2] - 6.0
    assert arms[3.0][3] < 0.0


@pytest.mark.clinical
def test_fentanyl_hr_propofol_depth_scaling_and_surgical_stimulation_partition(engine_factory):
    """Fentanyl HR attenuation scales monotonically with propofol depth (routine bolus vs
    Kazama 1997 deep propofol). Sustained surgery raises HR and SVR under light anesthesia
    (Inada 1997), while strong opioids block the sustained HR surge (Jung 2012) while
    leaving the tonic vasoconstrictor plateau."""
    eng = engine_factory(start=True)
    resp = eng.response

    # Routine propofol (2.5 mcg/mL) retains more fentanyl intubation HR fraction than deep (10 mcg/mL).
    _, hr_light = resp.cardiovascular_response_fractions(2.5, 0.0, ce_fentanyl=2.0, intensity=1.64)
    _, hr_deep = resp.cardiovascular_response_fractions(10.0, 0.0, ce_fentanyl=2.0, intensity=1.64)
    _, hr_deep_hi = resp.cardiovascular_response_fractions(10.0, 0.0, ce_fentanyl=5.0, intensity=1.64)
    assert hr_light > hr_deep > hr_deep_hi > 0.0

    # Sustained surgery: light sevoflurane (1.0 MAC, no opioid) retains HR and SVR surges,
    # whereas high remifentanil (6 ng/mL) suppresses surgical HR while keeping tonic SVR.
    eng.start_disturbance("stim_sustained_surgery")
    eng.state.time += 1200.0
    eng.hemo.ce_sevo = 1.0
    eng.pk_sevo.state.mac = 1.0
    eng.state.mac_sevo = 1.0
    eng.pk["remi"].state.ce = 0.0
    eng.state.opioid_ce = 0.0
    eng.state.fentanyl_ce = 0.0
    eng._tol_current = stimulus_tolerance(eng)
    light_surg = step_disturbances(eng, 0.1)

    eng.pk["remi"].state.ce = 6.0
    eng.state.opioid_ce = 6.0
    eng._tol_current = stimulus_tolerance(eng)
    opioid_surg = step_disturbances(eng, 0.1)

    assert light_surg.hr > 2.5
    assert opioid_surg.hr < 0.5
    assert opioid_surg.svr > 1.5
    assert light_surg.svr > opioid_surg.svr


@pytest.mark.clinical
def test_etomidate_and_midazolam_preserve_surgical_pressor_tone_during_tiva(engine_factory, advance_time):
    """Samuelson 1981, Stockham 1988, No 2015, Jiang 2023, and Hao 2025: etomidate and
    midazolam neither blunt sympathetic pressor tone nor potentiate opioid/volatile MAC-BAR
    suppression, while still providing sustained hypnosis for check_intubation."""
    from anasim.core.projection import (
        cardiovascular_hypnotic_ce,
        cardiovascular_propofol_ce,
        cardiovascular_response_fractions,
    )

    session = WebSession({"mode": "steady_state", "maint_type": "tiva"})
    base = session.engine
    base.start()
    advance_time(base, 120.0, dt=1.0, monitors=False)

    ctrl = copy.deepcopy(base)
    eto = copy.deepcopy(base)
    midaz = copy.deepcopy(base)
    fent = copy.deepcopy(base)
    eto.give_drug_bolus("etomidate", 20.0)
    midaz.give_drug_bolus("midazolam", 2.0)
    fent.give_drug_bolus("fentanyl", 100.0)
    for eng in (ctrl, eto, midaz, fent):
        advance_time(eng, 180.0, dt=1.0, monitors=False)

    assert cardiovascular_propofol_ce(eto) == pytest.approx(eto._pk_propofol.state.ce, abs=1e-9)
    assert cardiovascular_propofol_ce(midaz) == pytest.approx(midaz._pk_propofol.state.ce, abs=1e-9)
    assert cardiovascular_hypnotic_ce(eto) > cardiovascular_propofol_ce(eto) + 1.0
    assert cardiovascular_hypnotic_ce(midaz) > cardiovascular_propofol_ce(midaz) + 0.5
    assert cardiovascular_response_fractions(eto, 1.25) == pytest.approx(
        cardiovascular_response_fractions(ctrl, 1.25), abs=0.01,
    )
    assert cardiovascular_response_fractions(midaz, 1.25) == pytest.approx(
        cardiovascular_response_fractions(ctrl, 1.25), abs=0.02,
    )
    assert abs(eto.state.map - ctrl.state.map) < 1.5
    assert abs(midaz.state.map - ctrl.state.map) < 1.5
    assert fent.state.map < ctrl.state.map - 2.5

    # Etomidate alone satisfies check_intubation depth gating without entering CV stimulus
    # potentiation (so etomidate + remi retains more intubation surge than propofol + remi).
    from anasim.core.clinical_actions import check_intubation

    ind = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    ind.give_drug_bolus("etomidate", 20.0)
    ind.give_drug_bolus("roc", 42.0)
    advance_time(ind, 90.0, dt=1.0, monitors=False)
    assert cardiovascular_hypnotic_ce(ind) > 2.5
    assert cardiovascular_propofol_ce(ind) == 0.0
    assert check_intubation(ind) is None
    ind.pk["remi"].state.ce = 4.0
    eto_p, eto_h = cardiovascular_response_fractions(ind, 1.64)
    prop_p, prop_h = ind.response.cardiovascular_response_fractions(3.4, 4.0, intensity=1.64)
    assert (eto_p, eto_h) == ind.response.cardiovascular_response_fractions(0.0, 4.0, intensity=1.64)
    assert eto_p > prop_p + 0.15 and eto_h >= prop_h

    # Negative hypnotic_ce overrides clamp non-negatively in cardiovascular_propofol_ce.
    ind.state.hypnotic_ce = -3.0
    assert cardiovascular_propofol_ce(ind) == 0.0
