"""Fixed anesthetic model endpoints and their integrated opioid behavior."""

import random
from itertools import pairwise

import numpy as np
import pytest

from anasim.core.projection import stimulus_tolerance
from anasim.core.runtime import step_disturbances
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pd.anesthesia import (
    FENTANYL_REMI_POTENCY,
    BISModel,
    ClinicalResponseModel,
)


def test_published_response_thresholds_and_bis_delay():
    # Bouillon 2004a Bayesian table at the cohort's median age: 50% no response
    # with propofol alone.
    response = ClinicalResponseModel(age=33.5)
    assert response.loss_of_response(3.2064, 0.0) == pytest.approx(0.5)
    assert response.tolerance(5.5444, 0.0) == pytest.approx(0.5)
    assert response.tolerance(3.0, 4.0) > 0.9
    bis = BISModel(Patient(age=35, weight=70, height=170, sex="male"))
    assert bis.compute_bis(3.07944689) == pytest.approx(46.4912, abs=0.001)
    assert bis.compute_bis(1.0) > 80.0
    assert bis.compute_bis(6.0) < 30.0
    assert 0.0 <= bis.compute_bis(1e9, 1e6, 0.0) <= 100.0
    assert bis.delay == pytest.approx(21.116, abs=0.01)
    # Eleveld's delay applies before the displayed BIS responds.
    assert bis.step(20.0, bis.c50) == bis.baseline
    assert bis.step(30.0, bis.c50) == pytest.approx(bis.baseline / 2.0)

    fent_p, fent_hr = response.cardiovascular_response_fractions(
        0.0, 0.0, mac_sevo=1.0, intensity=1.0, ce_fentanyl=3.0
    )
    remi_p, remi_hr = response.cardiovascular_response_fractions(
        0.0, 3.0 * FENTANYL_REMI_POTENCY, mac_sevo=1.0, intensity=1.0, ce_fentanyl=0.0
    )
    assert remi_p == pytest.approx(fent_p, rel=0.02)
    assert remi_hr == pytest.approx(fent_hr, rel=0.02)

    bis_85 = BISModel(Patient(age=85, weight=70, height=170, sex="male"))
    assert bis_85.delay > 90.0 and bis_85.monitor_delay <= 18.0 and bis_85.ischemia_delay == pytest.approx(20.0)
    for _ in range(250):
        val = bis_85.step(0.1, bis_85.c50, cortical_function=0.2)
    assert bis_85.cortical_function == pytest.approx(0.2)
    assert val == pytest.approx(bis_85.baseline * 0.2)
    for _ in range(800):
        val = bis_85.step(0.1, bis_85.c50, cortical_function=0.2)
    assert val == pytest.approx(bis_85.baseline * 0.5 * 0.2)


def test_sevoflurane_deepens_bis_continuously(patient):
    bis = BISModel(patient)
    values = [bis.compute_bis(3.0, mac_sevo=mac) for mac in (0.0, 1e-4, 0.01, 0.02, 0.5, 1.0)]
    assert values[1] == pytest.approx(values[0], abs=0.05)
    assert all(later <= earlier for earlier, later in pairwise(values))


def test_cardiovascular_response_fractions_monotonic_across_all_seven_drugs():
    """Increasing any single drug never increases residual cardiovascular stimulation."""
    crm = ClinicalResponseModel(age=40.0)
    rng = random.Random(101)
    for _ in range(400):
        base = [
            rng.uniform(0.0, 8.0),   # ce_prop
            rng.uniform(0.0, 12.0),  # ce_remi
            rng.uniform(0.0, 2.5),   # mac_sevo
            rng.uniform(0.0, 0.8),   # mac_n2o
            rng.uniform(0.0, 4.0),   # ce_ketamine
            rng.uniform(0.0, 6.0),   # ce_lidocaine
            rng.uniform(0.0, 8.0),   # ce_fentanyl
        ]
        intensity = rng.uniform(0.8, 1.9)
        p0, h0 = crm.cardiovascular_response_fractions(
            base[0], base[1], base[2], base[3], base[4], base[5],
            intensity=intensity, ce_fentanyl=base[6],
        )
        for idx in range(7):
            bumped = list(base)
            bumped[idx] += rng.uniform(0.05, 2.0)
            p1, h1 = crm.cardiovascular_response_fractions(
                bumped[0], bumped[1], bumped[2], bumped[3], bumped[4], bumped[5],
                intensity=intensity, ce_fentanyl=bumped[6],
            )
            assert p1 <= p0 + 1e-12
            assert h1 <= h0 + 1e-12


def test_deeper_iv_hypnosis_preserves_cardiovascular_stimulation(engine_factory):
    """Kazama 1997: propofol alone does not change the BP or HR rise to
    stimulation. Opioids, volatiles, and lidocaine still blunt it in AnaSim.
    """
    engine = engine_factory(start=True)
    engine.start_disturbance("stim_intubation_pulse")
    engine.state.time += 40.0
    responses = []
    for ce in (3.4, 12.0):
        engine.state.hypnotic_response_ce = engine.state.hypnotic_ce = ce
        engine._tol_current = stimulus_tolerance(engine)
        responses.append(step_disturbances(engine, 0.1))
    lighter, deeper = responses
    assert deeper.bis < 0.01 * lighter.bis
    assert deeper.hr == pytest.approx(lighter.hr)
    assert deeper.svr == pytest.approx(lighter.svr)
    assert deeper.sv == pytest.approx(lighter.sv)
    engine.pk["remi"].state.ce = 5.0
    engine.state.opioid_ce = 5.0
    opioid = step_disturbances(engine, 0.1)
    assert opioid.hr < 0.1 * deeper.hr
    assert opioid.svr < 0.1 * deeper.svr

    engine.pk["remi"].state.ce = engine.state.opioid_ce = 0.0
    engine.hemo.ce_sevo = engine.state.mac_sevo = 1.5
    volatile = step_disturbances(engine, 0.1)
    engine.hemo.ce_sevo = engine.state.mac_sevo = 0.0
    engine.state.lidocaine_ce = 4.0
    lidocaine = step_disturbances(engine, 0.1)
    assert 0.0 < volatile.svr < deeper.svr
    assert 0.0 < lidocaine.svr < deeper.svr


def test_remifentanil_blunts_arousal_without_changing_baseline_bis(engine_factory):
    outcomes = []
    for remi_target in (0.0, 4.0):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=2), start=True,
        )
        engine.set_airway_mode("ETT")
        engine.set_vent_power(True)
        # Keep propofol below the calibrated LOC midpoint so the added opioid
        # response can be resolved without saturating both probabilities.
        engine.enable_tci("propofol", 2.0)
        if remi_target:
            engine.enable_tci("remi", remi_target)
        for _ in range(240):
            engine.step(2.0)
        baseline = engine.state.bis
        loc, tolerance = engine.state.loc, engine.state.tol
        breathing = engine.resp.state.mv
        engine.start_disturbance("stim_intubation_pulse")
        peak = baseline
        for _ in range(100):
            engine.step(0.5)
            peak = max(peak, engine.state.bis)
        outcomes.append((baseline, loc, tolerance, breathing, peak - baseline))
    alone, combined = outcomes
    assert combined[0] == pytest.approx(alone[0], abs=0.5)
    assert combined[1] > alone[1] + 0.5
    assert combined[2] > alone[2] + 0.5
    assert combined[3] < alone[3]
    assert combined[4] < 0.2 * alone[4]


def test_older_patients_lose_responsiveness_at_lower_propofol_and_higher_bis(engine_factory):
    """Lysakowski 2009: with 0.5 mcg/mL Ce steps held 5 min, patients aged 78
    lost responsiveness to mild prodding/shaking at median BIS 70 (IQR 65-79),
    and those aged 35 at 58. Hold after Cp/Ce equilibration and average the
    last 30 s before each clinical assessment.

    Use male patients of each cohort's mean age and size, controlled
    ventilation, and Eleveld TCI in place of the study's Schnider TCI.
    """
    at_loss = {}
    for age, weight, height, start_target in ((35, 76, 173, 1.5), (78, 71, 166, 1.0)):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", tci_enabled=True, concomitant_opioids=False, rng_seed=2),
            start=True, age=age, weight=weight, height=height,
        )
        engine.set_airway_mode("ETT")
        engine.set_vent_power(True)
        steps = []
        for target in np.arange(start_target, 4.6, 0.5):
            engine.enable_tci("propofol", target)
            for _ in range(450):
                engine.step(2.0)
                if abs(engine.state.propofol_cp - engine.state.propofol_ce) < 0.05:
                    break
            else:
                pytest.fail("propofol Cp/Ce did not equilibrate before the 5-min hold")
            readings = []
            for step_idx in range(150):
                engine.step(2.0)
                if step_idx >= 135:
                    readings.append((engine.state.loc, engine.state.propofol_ce, engine.state.bis))
            steps.append(np.mean(readings, axis=0))
            if steps[-1][0] > 0.5:
                break
        loc, ce, bis = np.asarray(steps).T
        assert loc[0] < 0.5 < loc[-1]
        at_loss[age] = np.interp(0.5, loc, ce), np.interp(0.5, loc, bis)
    assert at_loss[35][1] == pytest.approx(58.0, abs=5.0)
    assert 65.0 < at_loss[78][1] < 79.0
    assert at_loss[78][0] < 0.75 * at_loss[35][0]
    assert at_loss[78][1] > at_loss[35][1] + 5.0


def test_induction_uses_separate_clinical_and_bis_sites(awake_engine):
    engine = awake_engine
    engine.set_airway_mode("ETT")
    engine.set_vent_power(True)
    engine.give_drug_bolus("propofol", 2.0 * engine.patient.weight)
    clinical_onset = bis_onset = None
    for second in range(720):
        engine.step(1.0)
        if second < 120:
            assert not engine.state.alarms.get("BIS", {}).get("high")
        if clinical_onset is None and engine.state.loc > 0.95:
            clinical_onset = second
            assert engine.pk["propofol"].state.ce_response > engine.pk["propofol"].state.ce
        if bis_onset is None and engine.state.bis < 60.0:
            bis_onset = second
    assert clinical_onset is not None and bis_onset is not None
    assert clinical_onset < bis_onset
    assert engine.state.loc < 0.5


@pytest.mark.invariant
def test_bis_processing_delay_runs_on_simulation_time(patient):
    outputs = []
    for dt in (0.01, 0.1):
        bis = BISModel(patient)
        bis.initialize(93.0)
        trace = []
        for seconds in (10.0, 35.0, 75.0):
            for _ in range(round(seconds / dt)):
                output = bis.step(dt, 6.0)
            trace.append(output)
        outputs.append(trace)
    # The initial reading is delayed, then responds to sustained hypnosis.
    assert outputs[0][0] == outputs[1][0] == pytest.approx(93.0)
    assert 20.0 < outputs[0][-1] < 40.0
    assert outputs[1] == pytest.approx(outputs[0], abs=0.3)


@pytest.mark.invariant
def test_bis_display_noise_variance_is_step_size_invariant(engine_factory):
    """OU BIS display noise keeps stationary jitter SD consistent across dt=0.05 vs 1.0 s."""
    sds = []
    for dt in (0.05, 1.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=42), start=True)
        diffs = []
        for _ in range(round(300.0 / dt)):
            eng.step(dt)
            if eng.state.time > 60.0:
                diffs.append(eng.smooth_bis - eng.state.bis)
        sds.append(float(np.std(diffs)))
    assert 0.5 < sds[0] / sds[1] < 2.0


@pytest.mark.clinical
def test_albertin_2004_and_manyam_2006_sevoflurane_remifentanil_synergy():
    """Manyam 2006 (n=16 volunteers, no N2O): remifentanil 0 -> 1.25 -> 5.0 -> 7.5 ng/mL lowers
    sevoflurane EC95 for OAA/S <= 1 (1.30 -> 0.78 -> 0.33 -> 0.23%) and tetany (6.48 -> 2.63 -> 0.90 -> 0.61%).
    Albertin 2004 (n=74 ASA I, 60% N2O): remifentanil 0 -> 1 -> 3 ng/mL lowers sevoflurane MAC-BAR
    from 2.8% [2.5-3.0] to 1.1% [0.9-1.3] and 0.2% [0.1-0.3]."""
    from anasim.patient.volatile_pk import VolatilePK
    from anasim.physiology.disturbances import PROFILE_SPECS

    young = Patient(age=24.0, weight=70.0, height=175.0, sex="male")
    mac_young = VolatilePK(young, "Sevoflurane", 0.65, 1.7, 2.05).mac_age
    pd_young = ClinicalResponseModel(young.age)

    def _find_sevo_ec_pct(fn, target: float, remi: float) -> float:
        lo, hi = 0.0, 12.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if fn(0.0, remi, mid / mac_young, 0.0) >= target:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    loc95 = [_find_sevo_ec_pct(pd_young.loss_of_response, 0.95, r) for r in (0.0, 1.25, 5.0, 7.5)]
    tol95 = [_find_sevo_ec_pct(pd_young.tolerance, 0.95, r) for r in (0.0, 1.25, 5.0, 7.5)]
    assert loc95[0] > loc95[1] > loc95[2] > loc95[3]
    assert tol95[0] > tol95[1] > tol95[2] > tol95[3]
    assert 1.0 <= loc95[0] <= 2.2
    assert 0.10 <= loc95[3] <= 0.45
    assert tol95[0] > 2.5 and tol95[3] < 1.2

    adult = Patient(age=37.0, weight=61.0, height=167.0, sex="female")
    mac_adult = VolatilePK(adult, "Sevoflurane", 0.65, 1.7, 2.05).mac_age
    pd_adult = ClinicalResponseModel(adult.age)
    inc_intensity = PROFILE_SPECS["stim_sustained_surgery"].sympathetic_intensity
    mac_n2o = 60.0 / 104.0
    fracs_fixed = [
        pd_adult.cardiovascular_response_fractions(
            0.0, remi_ce, 1.1 / mac_adult, mac_n2o, intensity=inc_intensity,
        )[0]
        for remi_ce in (0.0, 1.0, 3.0)
    ]
    assert fracs_fixed[0] > fracs_fixed[1] > fracs_fixed[2]
    assert fracs_fixed[2] < 0.20
    for sevo_pct, remi_ce in ((2.8, 0.0), (1.1, 1.0)):
        map_frac, hr_frac = pd_adult.cardiovascular_response_fractions(
            0.0, remi_ce, sevo_pct / mac_adult, mac_n2o, intensity=inc_intensity,
        )
        assert map_frac < 0.70 and hr_frac < 0.70


@pytest.mark.clinical
def test_mertens_2003_propofol_remifentanil_synergy():
    """Mertens 2003 (n=29 ASA I-II women, age 37): remifentanil 0 -> 7 -> 10 ng/mL lowers awakening
    C50,prop from 3.49 +/- 0.64 (SE) to 0.6 and 0.4 mcg/mL; propofol 2 -> 7.3 mcg/mL lowers
    laryngoscopy C50,rem from 3.8 to 0 ng/mL."""
    pd = ClinicalResponseModel(37.0)

    def _c50_prop(remi: float) -> float:
        lo, hi = 0.0, 12.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if pd.loss_of_response(mid, remi, 0.0, 0.0) >= 0.5:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def _c50_remi(prop: float) -> float:
        if pd.tolerance(prop, 0.0, 0.0, 0.0) >= 0.5:
            return 0.0
        lo, hi = 0.0, 20.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if pd.tolerance(prop, mid, 0.0, 0.0) >= 0.5:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    c50p = [_c50_prop(r) for r in (0.0, 7.0, 10.0)]
    assert 2.2 <= c50p[0] <= 4.2
    assert c50p[0] > c50p[1] > c50p[2]
    assert c50p[1] < 1.0 and c50p[2] < 0.6

    c50r_2 = _c50_remi(2.0)
    c50r_4 = _c50_remi(4.0)
    c50r_73 = _c50_remi(7.3)
    assert 1.2 <= c50r_2 <= 6.5
    assert c50r_2 > c50r_4 > c50r_73
    assert c50r_73 < 0.5
