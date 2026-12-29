"""Fixed anesthetic model endpoints and their integrated opioid behavior."""

import copy
import math
import random
from itertools import pairwise

import numpy as np
import pytest

from anasim.core.monitors import _step_bis_display
from anasim.core.projection import (
    central_muscle_strength,
    nmba_twitch_fraction,
    stimulus_tolerance,
)
from anasim.core.runtime import step_disturbances
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pd.anesthesia import (
    FENTANYL_REMI_POTENCY,
    BISModel,
    ClinicalResponseModel,
)


@pytest.mark.clinical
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

    bis_85 = BISModel(Patient(age=85, weight=70, height=170, sex="male"))
    assert bis_85.delay > 90.0 and bis_85.monitor_delay <= 18.0 and bis_85.ischemia_delay == pytest.approx(20.0)
    for _ in range(250):
        val = bis_85.step(0.1, bis_85.c50, cortical_function=0.2)
    assert bis_85.cortical_function == pytest.approx(0.2)
    assert val == pytest.approx(bis_85.baseline * 0.2)
    for _ in range(800):
        val = bis_85.step(0.1, bis_85.c50, cortical_function=0.2)
    assert val == pytest.approx(bis_85.baseline * 0.5 * 0.2)


@pytest.mark.invariant
def test_sevoflurane_deepens_bis_continuously(patient):
    bis = BISModel(patient)
    values = [bis.compute_bis(3.0, mac_sevo=mac) for mac in (0.0, 1e-4, 0.01, 0.02, 0.5, 1.0)]
    assert values[1] == pytest.approx(values[0], abs=0.05)
    assert all(later <= earlier for earlier, later in pairwise(values))
    assert values[-1] < values[0] - 15.0


@pytest.mark.invariant
def test_cardiovascular_response_fractions_monotonic_across_all_drugs():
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
            rng.uniform(0.85, 4.0),  # magnesium_mmol_l
            rng.uniform(0.0, 4.0),   # ce_dex
        ]
        intensity = rng.uniform(0.8, 1.9)
        p0, h0 = crm.cardiovascular_response_fractions(
            base[0], base[1], base[2], base[3], base[4], base[5],
            intensity=intensity, ce_fentanyl=base[6],
            magnesium_mmol_l=base[7], ce_dex=base[8],
        )
        for idx in range(len(base)):
            bumped = list(base)
            bumped[idx] += rng.uniform(0.05, 2.0)
            p1, h1 = crm.cardiovascular_response_fractions(
                bumped[0], bumped[1], bumped[2], bumped[3], bumped[4], bumped[5],
                intensity=intensity, ce_fentanyl=bumped[6],
                magnesium_mmol_l=bumped[7], ce_dex=bumped[8],
            )
            assert p1 <= p0 + 1e-12
            assert h1 <= h0 + 1e-12


@pytest.mark.clinical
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


@pytest.mark.clinical
def test_remifentanil_blunts_arousal_without_changing_baseline_bis(engine_factory, advance_time):
    base_engine = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=2), start=True,
    )
    base_engine.set_airway_mode("ETT")
    base_engine.set_vent_power(True)
    # Keep propofol below the calibrated LOC midpoint so the added opioid
    # response can be resolved without saturating both probabilities.
    base_engine.enable_tci("propofol", 2.0)
    advance_time(base_engine, 480.0, dt=2.0, monitors=False)

    outcomes = []
    for remi_target in (0.0, 4.0):
        engine = copy.deepcopy(base_engine)
        if remi_target:
            engine.enable_tci("remi", remi_target)
            advance_time(engine, 240.0, dt=2.0, monitors=False)
        baseline = engine.state.bis
        loc, tolerance = engine.state.loc, engine.state.tol
        breathing = engine.resp.state.mv
        engine.start_disturbance("stim_intubation_pulse")
        peak = baseline
        for _ in range(50):
            advance_time(engine, 1.0, dt=1.0, monitors=False)
            peak = max(peak, engine.state.bis)
        outcomes.append((baseline, loc, tolerance, breathing, peak - baseline))
    alone, mid_opioid = outcomes
    assert mid_opioid[0] == pytest.approx(alone[0], abs=0.5)
    assert mid_opioid[1] > alone[1] + 0.5
    assert mid_opioid[2] > alone[2] + 0.5
    assert mid_opioid[3] < alone[3]
    # Guignard 2000: remifentanil blunts intubation BIS arousal (~45-55% remaining at 4 ng/mL;
    # full 0/2/4/8 ng/mL dose-response is checked at propofol 4 mcg/mL below).
    assert mid_opioid[4] < 0.65 * alone[4]


@pytest.mark.clinical
def test_older_patients_lose_responsiveness_at_lower_propofol_and_higher_bis(engine_factory, advance_time):
    """Lysakowski 2009: with 0.5 mcg/mL Ce steps held 5 min, patients aged 78
    lost responsiveness to mild prodding/shaking at median BIS 70 (IQR 65-79),
    and those aged 35 at 58. Hold after Cp/Ce equilibration and average the
    last 30 s before each clinical assessment.

    Use male patients of each cohort's mean age and size, controlled
    ventilation, and Eleveld TCI in place of the study's Schnider TCI.
    """
    at_loss = {}
    for age, weight, height, start_target in ((35, 76, 173, 2.0), (78, 71, 166, 1.0)):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", tci_enabled=True, concomitant_opioids=False, rng_seed=2),
            start=True, age=age, weight=weight, height=height,
        )
        engine.set_airway_mode("ETT")
        engine.set_vent_power(True)
        steps = []
        for target in np.arange(start_target, 4.6, 0.5):
            engine.enable_tci("propofol", target)
            for _ in range(180):
                advance_time(engine, 5.0, dt=5.0, monitors=False)
                if abs(engine.state.propofol_cp - engine.state.propofol_ce) < 0.05:
                    break
            else:
                pytest.fail("propofol Cp/Ce did not equilibrate before the 5-min hold")
            advance_time(engine, 270.0, dt=5.0, monitors=False)
            readings = []
            for _ in range(6):
                advance_time(engine, 5.0, dt=5.0, monitors=False)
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


def test_induction_uses_separate_clinical_and_bis_sites(engine_factory, advance_time):
    """Propofol reaches clinical LOC before BIS < 60, and RSI paralysis during the
    induction BIS lag suppresses false BIS HIGH alarms until the BIS latch sets."""
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    engine.set_airway_mode("ETT")
    engine.set_vent_power(True)
    engine.give_drug_bolus("propofol", 2.0 * engine.patient.weight)
    clinical_onset = bis_onset = None
    rsi = None
    for second in range(120):
        advance_time(engine, 1.0, dt=1.0, monitors=False)
        if clinical_onset is None and engine.state.loc > 0.95:
            clinical_onset = second
            assert engine.pk["propofol"].state.ce_response > engine.pk["propofol"].state.ce
            rsi = copy.deepcopy(engine)
        if bis_onset is None and engine.state.bis < 60.0:
            bis_onset = second
            break
    assert clinical_onset is not None and bis_onset is not None and rsi is not None
    assert clinical_onset < bis_onset
    advance_time(engine, 720.0 - engine.state.time, dt=5.0, monitors=False)
    assert engine.state.loc < 0.5

    # Give succinylcholine at LOC so paralysis occurs while display_bis is still > 70,
    # genuinely exercising inducing_lag suppression.
    rsi.give_drug_bolus("succinylcholine", 1.5 * rsi.patient.weight)
    saw_inducing_lag = False
    for _ in range(10):
        advance_time(rsi, 1.0, dt=1.0, monitors=False)
        paralyzed = nmba_twitch_fraction(rsi) < 0.90 or central_muscle_strength(rsi) < 0.85
        if paralyzed and rsi.state.display_bis > 70.0:
            saw_inducing_lag = True
            assert not rsi.state.alarms.get("BIS", {}).get("high")
            break
    assert saw_inducing_lag
    # Confirm the alarm check is non-vacuous: once anesthetized latch is set, the same
    # paralyzed high-BIS state triggers BIS HIGH.
    rsi._bis_anesthetized = True
    advance_time(rsi, 0.1, dt=0.1, monitors=False)
    assert rsi.state.alarms.get("BIS", {}).get("high") is True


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
    """OU BIS display noise keeps stationary jitter SD consistent across dt=0.1 vs 1.0 s."""
    sds = []
    for dt in (0.1, 1.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=42), start=True)
        diffs = []
        for idx in range(1, round(240.0 / dt) + 1):
            _step_bis_display(eng, dt, 45.0)
            if idx * dt > 60.0:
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
    mac_young = VolatilePK(young, "Sevoflurane", 0.65, 1.7, 1.80).mac_age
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
    mac_adult = VolatilePK(adult, "Sevoflurane", 0.65, 1.7, 1.80).mac_age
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
        assert 0.20 <= map_frac <= 0.65 and 0.20 <= hr_frac <= 0.65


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


@pytest.mark.clinical
def test_sevoflurane_opioid_intubation_avoids_overblunting_and_matches_equipotent_opioids():
    """Katoh 1999a and Albertin 2004 calibrated sevoflurane MAC-BAR opioid potency at skin
    incision (intensity 1.25). At stronger intubation stimulation (intensity 1.64; Albertin
    2005; Takaki 2024), moderate sevoflurane plus remifentanil or fentanyl retains a clear
    hemodynamic response rather than collapsing to zero, and equipotent opioids match under
    pure sevoflurane without double-counting opioid pathways.
    """
    crm = ClinicalResponseModel(age=45.0)
    p_intub, h_intub = crm.cardiovascular_response_fractions(
        0.0, 4.0, mac_sevo=0.6, intensity=1.64,
    )
    assert p_intub > 0.15 and h_intub > 0.15
    pf_intub, hf_intub = crm.cardiovascular_response_fractions(
        0.0, 0.0, mac_sevo=0.6, intensity=1.64, ce_fentanyl=2.0,
    )
    assert pf_intub > 0.15 and hf_intub > 0.15

    p_inc, h_inc = crm.cardiovascular_response_fractions(
        0.0, 0.0, mac_sevo=1.0, intensity=1.25, ce_fentanyl=3.0,
    )
    assert p_inc < 0.05 and h_inc < 0.05

    pf, hf = crm.cardiovascular_response_fractions(
        0.0, 0.0, mac_sevo=0.8, intensity=1.25, ce_fentanyl=2.0,
    )
    pr, hr = crm.cardiovascular_response_fractions(
        0.0, 2.0 * FENTANYL_REMI_POTENCY, mac_sevo=0.8, intensity=1.25,
    )
    assert pr == pytest.approx(pf, rel=0.02)
    assert hr == pytest.approx(hf, rel=0.02)

    # Higher sevoflurane MAC deepens heart-rate stimulus attenuation.
    _, h_sevo_high = crm.cardiovascular_response_fractions(0.0, 0.0, mac_sevo=1.0, intensity=1.25)
    _, h_sevo_low = crm.cardiovascular_response_fractions(0.0, 0.0, mac_sevo=0.2, intensity=1.25)
    assert h_sevo_high < h_sevo_low


@pytest.mark.clinical
def test_sevoflurane_bis_plateau_and_age_paradox_olofsen_1999_ni_2019_kreuzer_2020():
    """Sevoflurane BIS anchors on the Nickalls and Mapleson 2003 MAC40 = 1.80% scale:
    Olofsen and Dahan 1999 (age 42 +/- 11, Fig. 5: ~46 at 1.5% [0.84 MAC], ~41
    at 1.8% [1.0 MAC], ~35 at 3.0% [1.69 MAC]), Kanazawa 2017 (1.0 MAC median 41
    across ages), Ryu 2018 (1.0 MAC 37 pre- / 41 post-stim), Paraskeva 2005
    (age 30, 3.0% [1.57 MAC] mean 29-32), Bruhn 2000 (propofol BIS algorithm)
    and Ellerkmann 2004 (sevoflurane flat plateau below 40% BSR), Soehle 2008
    (deep sevoflurane burst-suppression drop above ~2 MAC), and Ni 2019 /
    Kreuzer 2020 (~+0.9 to +1.6 BIS/decade at equal aaMAC).
    """
    bis_42 = BISModel(Patient(age=42, weight=70, height=170, sex="male"))
    assert 88.0 <= bis_42.compute_bis(0.0, mac_sevo=0.25) <= 93.0
    assert 68.0 <= bis_42.compute_bis(0.0, mac_sevo=0.50) <= 80.0
    assert 46.0 <= bis_42.compute_bis(0.0, mac_sevo=0.75) <= 56.0
    assert 43.0 <= bis_42.compute_bis(0.0, mac_sevo=0.84) <= 49.0
    assert 38.0 <= bis_42.compute_bis(0.0, mac_sevo=1.00) <= 43.0
    assert 35.0 <= bis_42.compute_bis(0.0, mac_sevo=1.25) <= 41.0
    assert 33.0 <= bis_42.compute_bis(0.0, mac_sevo=1.50) <= 39.0
    assert 24.0 <= bis_42.compute_bis(0.0, mac_sevo=2.00) <= 32.0
    assert bis_42.compute_bis(0.0, mac_sevo=2.50) < 20.0

    bis_30 = BISModel(Patient(age=30, weight=58, height=163, sex="female"))
    assert 28.0 <= bis_30.compute_bis(0.0, mac_sevo=1.57) <= 36.0

    bis_35 = BISModel(Patient(age=35, weight=70, height=170, sex="male"))
    bis_75 = BISModel(Patient(age=75, weight=70, height=170, sex="male"))
    assert bis_75.compute_bis(0.0, mac_sevo=0.0) == pytest.approx(bis_35.compute_bis(0.0, mac_sevo=0.0))
    diff_1mac = bis_75.compute_bis(0.0, mac_sevo=1.0) - bis_35.compute_bis(0.0, mac_sevo=1.0)
    assert 3.0 <= diff_1mac <= 6.5

    # Mixed propofol + sevoflurane stays continuous at both zero boundaries and strictly decreasing.
    s_only = bis_42.compute_bis(0.0, mac_sevo=0.8)
    s_tiny_p = bis_42.compute_bis(1e-4, mac_sevo=0.8)
    assert s_tiny_p == pytest.approx(s_only, abs=0.05)
    assert s_tiny_p <= s_only
    p_only = bis_42.compute_bis(2.0, mac_sevo=0.0)
    p_tiny_s = bis_42.compute_bis(2.0, mac_sevo=1e-4)
    assert p_tiny_s == pytest.approx(p_only, abs=0.05)
    assert p_tiny_s <= p_only
    mix = [bis_42.compute_bis(p, mac_sevo=0.8) for p in (0.0, 0.5, 1.5, 3.0, 5.0)]
    assert all(b < a for a, b in pairwise(mix))
    assert mix[-1] < mix[0] - 15.0

    # End-tidal sevoflurane to BIS washout (VolatilePK cerebral perfusion +
    # cortical EEG lag + 18 s monitor lag) matches Olofsen and Dahan 1999
    # (t1/2 ke0 3.5 +/- 2.0 min) and Soehle 2008 (NONMEM ke0 0.20/min).
    from anasim.patient.volatile_pk import VolatilePK

    pt_42 = Patient(age=42, weight=70, height=170, sex="male")
    vpk = VolatilePK(pt_42, "Sevoflurane", lambda_b_g=0.686, lambda_t_b_vrg=1.70, mac_40=1.80)
    k_brain_s = vpk.brain_equilibration_rate_min() / 60.0
    p_brain = vpk.mac_age / 100.0
    bis_start = bis_42.compute_bis(0.0, mac_sevo=1.0)
    bis_42.initialize(bis_start, mac_sevo=1.0)
    t_mid = None
    for step_idx in range(1, 301):
        p_brain *= math.exp(-k_brain_s * 2.0)
        b_now = bis_42.step(2.0, 0.0, mac_sevo=100.0 * p_brain / vpk.mac_age)
        if t_mid is None and b_now >= 0.5 * (bis_start + bis_42.baseline):
            t_mid = step_idx * 2.0 / 60.0
    assert t_mid is not None and 2.8 <= t_mid <= 4.2
    assert b_now > 88.0


@pytest.mark.clinical
def test_doufas_2004_propofol_clinical_response_site_scaling():
    """Calibrated propofol clinical-response equilibration (informed by Doufas 2004 and
    Struys 2007) peaks near 2.2 min after bolus and keeps a fixed ratio to Eleveld's
    BIS ke0 across body weights and interindividual variability."""
    from anasim.patient.pk_models import PropofolPKEleveld
    from anasim.patient.variability import PatientVariability, PropofolVariability

    pk_ref = PropofolPKEleveld(Patient(age=35, weight=70.0, height=170.0, sex="male"), concomitant_opioids=False)
    ref_rates = dict(pk_ref.effect_sites)
    ref_ratio = ref_rates["ce_response"] / ref_rates["ce"]
    assert ref_rates["ce_response"] > ref_rates["ce"]

    for weight, eta_ke0 in ((55.0, 1.0), (130.0, 1.0), (70.0, 1.8)):
        pt = Patient(age=35, weight=weight, height=170, sex="male")
        pt.variability = PatientVariability(propofol=PropofolVariability(ke0=eta_ke0))
        pk = PropofolPKEleveld(pt, concomitant_opioids=False)
        rates = dict(pk.effect_sites)
        assert rates["ce_response"] > rates["ce"]
        assert rates["ce_response"] / rates["ce"] == pytest.approx(ref_ratio, rel=1e-6)

    pk_ref.state.c1 = 140.0 / pk_ref.v1
    peak_s, peak_ce = 0, 0.0
    for s in range(1, 301):
        pk_ref.step(1.0, 0.0)
        if pk_ref.state.ce_response > peak_ce:
            peak_ce = pk_ref.state.ce_response
            peak_s = s
    assert 115 <= peak_s <= 150


@pytest.mark.invariant
def test_pd_drug_equivalents_handle_non_finite_and_extreme_inputs():
    """Hypnotic/opioid equivalents and cardiovascular response fractions stay finite for NaN/inf
    and stay finite and monotone up to 1e308."""
    from anasim.patient.pd.anesthesia import (
        ClinicalResponseModel,
        hypnotic_equivalent,
        opioid_equivalent,
    )

    crm = ClinicalResponseModel(40.0)
    for bad in (math.nan, math.inf, -math.inf):
        assert math.isfinite(hypnotic_equivalent(bad, bad, bad, bad, bad))
        assert math.isfinite(opioid_equivalent(bad, bad, bad, bad))
        p_frac, h_frac = crm.cardiovascular_response_fractions(
            bad, bad, mac_sevo=bad, intensity=1.25, ce_fentanyl=bad,
        )
        assert math.isfinite(p_frac) and math.isfinite(h_frac)
        assert math.isfinite(crm.loss_of_response(bad, bad, bad, bad, bad))
    assert crm.loss_of_response(0.0, math.inf) > 0.99
    p_inf, h_inf = crm.cardiovascular_response_fractions(math.inf, 0.0, intensity=1.25)
    assert 0.0 <= p_inf <= 1.0 and 0.0 <= h_inf <= 1.0

    h_max = hypnotic_equivalent(1e308, 1e308, 1e308, 100.0, age_factor=1e308, mac_sevo=1e308)
    assert math.isfinite(h_max) and h_max > 0.0
    assert (
        hypnotic_equivalent(0.0, 0.0, 0.0, 100.0)
        < hypnotic_equivalent(5.0, 0.0, 0.0, 100.0)
        < hypnotic_equivalent(1e308, 0.0, 0.0, 100.0)
        == pytest.approx(hypnotic_equivalent(math.inf, 0.0, 0.0, 100.0))
    )
    assert (
        hypnotic_equivalent(0.0, 0.0, 0.0, 100.0)
        < hypnotic_equivalent(0.0, 1.0, 0.0, 100.0)
        < hypnotic_equivalent(0.0, 1e308, 0.0, 100.0)
    )
    assert (
        hypnotic_equivalent(0.0, 0.0, 0.0, 100.0)
        < hypnotic_equivalent(0.0, 0.0, 50.0, 100.0)
        < hypnotic_equivalent(0.0, 0.0, 1e308, 100.0)
    )

    op_max = opioid_equivalent(1e308, 1e308, 1e308, 1e308)
    assert math.isfinite(op_max) and op_max > 0.0
    for low, hi in (
        ((5.0, 0.0, 0.0, 0.0), (1e308, 0.0, 0.0, 0.0)),
        ((0.0, 5.0, 0.0, 0.0), (0.0, 1e308, 0.0, 0.0)),
        ((0.0, 0.0, 50.0, 0.0), (0.0, 0.0, 1e308, 0.0)),
        ((0.0, 0.0, 0.0, 15.0), (0.0, 0.0, 0.0, 1e308)),
    ):
        v_low = opioid_equivalent(*low)
        v_hi = opioid_equivalent(*hi)
        assert math.isfinite(v_hi) and 0.0 < v_low < v_hi


@pytest.mark.invariant
def test_combined_remi_fentanyl_cardiovascular_response_is_loewe_additive_and_monotonic():
    """Splitting an equipotent opioid dose between remifentanil and fentanyl follows
    the Loewe isobole without an infra-additive hump and stays monotonically non-increasing
    in every drug."""
    crm = ClinicalResponseModel(45.0)
    r_max = 3.0
    f_max = r_max / FENTANYL_REMI_POTENCY
    for kw in (
        dict(ce_prop=3.5, intensity=1.64),
        dict(ce_prop=3.5, intensity=1.25),
        dict(ce_prop=0.0, mac_sevo=1.0, intensity=1.64),
    ):
        p_r, h_r = crm.cardiovascular_response_fractions(ce_remi=r_max, ce_fentanyl=0.0, **kw)
        p_f, h_f = crm.cardiovascular_response_fractions(ce_remi=0.0, ce_fentanyl=f_max, **kw)
        p_lo, p_hi = min(p_r, p_f), max(p_r, p_f)
        h_lo, h_hi = min(h_r, h_f), max(h_r, h_f)
        for alpha in (0.75, 0.50, 0.25):
            p_m, h_m = crm.cardiovascular_response_fractions(
                ce_remi=alpha * r_max, ce_fentanyl=(1.0 - alpha) * f_max, **kw,
            )
            assert p_lo - 1e-6 <= p_m <= p_hi + 1e-6
            assert h_lo - 1e-6 <= h_m <= h_hi + 1e-6
    # Adding either opioid on top of the other always reduces or preserves survival fractions.
    p_base, h_base = crm.cardiovascular_response_fractions(3.5, 1.5, ce_fentanyl=1.5, intensity=1.64)
    p_more_r, h_more_r = crm.cardiovascular_response_fractions(3.5, 2.5, ce_fentanyl=1.5, intensity=1.64)
    p_more_f, h_more_f = crm.cardiovascular_response_fractions(3.5, 1.5, ce_fentanyl=2.5, intensity=1.64)
    p_more_p, h_more_p = crm.cardiovascular_response_fractions(5.5, 1.5, ce_fentanyl=1.5, intensity=1.64)
    assert p_more_r < p_base and h_more_r < h_base
    assert p_more_f < p_base and h_more_f < h_base
    assert p_more_p <= p_base + 1e-9 and h_more_p <= h_base + 1e-9
    # Extreme tiny-to-huge opioid ratios stay strictly monotonic without overflow.
    prev_p, prev_h = 1.0, 1.0
    for r_val in (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e20, 1e308, math.inf):
        p_t, h_t = crm.cardiovascular_response_fractions(3.5, r_val, ce_fentanyl=1e-3, intensity=1.64)
        assert p_t <= prev_p + 1e-12 and h_t <= prev_h + 1e-12
        prev_p, prev_h = p_t, h_t
    # Non-positive or non-finite sevoflurane_mac falls back safely without crashing.
    for bad_mac in (0.0, -1.0, math.nan, math.inf):
        bad_crm = ClinicalResponseModel(45.0, sevoflurane_mac=bad_mac)
        pb, hb = bad_crm.cardiovascular_response_fractions(0.0, 0.0, mac_sevo=1.0, mac_n2o=0.5, intensity=1.25)
        assert 0.0 <= pb <= 1.0 and 0.0 <= hb <= 1.0 and math.isfinite(pb) and math.isfinite(hb)


@pytest.mark.clinical
def test_midazolam_sevoflurane_mac_sparing_and_bis_eeg_synergy():
    """Inagaki 1993 (n=50 women, age 23-50; halothane data extended to sevoflurane): serum
    midazolam 134, 250, and 539 ng/mL reduces volatile MAC by 39.7%, 51.3%, and 70.5%
    toward a sub-100% ceiling (Hendrickx 2008). Wilder-Smith 2001: premedication midazolam
    lowers cumulative propofol ED50 to EEG burst suppression by ~20%."""
    from anasim.patient.pd.anesthesia import (
        hypnotic_equivalent,
        midazolam_loss_of_response,
    )

    crm = ClinicalResponseModel(38.0)
    mc50 = midazolam_loss_of_response(38.0)

    def _mac50(midaz_ce: float) -> float:
        def _tol(mac: float) -> float:
            hyp = hypnotic_equivalent(
                0.0, 0.0, midaz_ce, mc50, crm.noxious_age_factor, mac_sevo=mac, noxious=True,
            )
            return crm.tolerance(hyp, 0.0, mac_sevo=mac, intensity=crm._noxious_mac_scale)

        lo, hi = 0.0, 3.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if _tol(mid) >= 0.5:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    mac0 = _mac50(0.0)
    r134 = 100.0 * (1.0 - _mac50(134.0) / mac0)
    r250 = 100.0 * (1.0 - _mac50(250.0) / mac0)
    r539 = 100.0 * (1.0 - _mac50(539.0) / mac0)
    assert 30.0 <= r134 <= 45.0
    assert 45.0 <= r250 <= 58.0
    assert 65.0 <= r539 <= 78.0
    assert r134 < r250 < r539
    # Midazolam alone cannot abolish incision movement without a volatile or IV hypnotic.
    solo_hyp = hypnotic_equivalent(0.0, 0.0, 2000.0, mc50, crm.noxious_age_factor, noxious=True)
    assert crm.tolerance(solo_hyp, 0.0, mac_sevo=0.0, intensity=crm._noxious_mac_scale) < 0.25

    # Midazolam-propofol BIS sparing relative to solo propofol at BIS 50 (Wilder-Smith 2001
    # measured ~20% cumulative propofol ED50 sparing to EEG burst suppression after 0.05 mg/kg
    # premedication ~50-75 ng/mL; Vuyk 2004 showed large BIS drops in awake volunteers).
    bis = BISModel(Patient(age=40.0, weight=70.0, height=170.0, sex="male"))

    def _prop_for_bis50(midaz_ce: float) -> float:
        lo, hi = 0.0, 6.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            eff = bis._effective_hypnotic_ce(mid, 0.0, 0.0, midaz_ce)
            if bis.compute_bis(eff) < 50.0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    prop_solo = _prop_for_bis50(0.0)
    sparing_50 = 100.0 * (1.0 - _prop_for_bis50(50.0) / prop_solo)
    sparing_75 = 100.0 * (1.0 - _prop_for_bis50(75.0) / prop_solo)
    assert 11.0 <= sparing_50 <= 18.0
    assert 17.0 <= sparing_75 <= 25.0
    assert sparing_75 > sparing_50


@pytest.mark.clinical
def test_cardiovascular_stimulus_multi_drug_primary_trials():
    """Unified cardiovascular stimulus attenuation across Guignard 2000, Jiang 2023,
    Hao 2025, Kazama 1998b, Bi 2013, and Chen 2021."""
    crm = ClinicalResponseModel(40.0)

    # Guignard 2000 (Prop 4.0, Remi 0/2/4/8/16 ng/mL, intubation): smooth monotonic
    # blunting with slower HR roll-off than MAP at 4-8 ng/mL.
    g = [crm.cardiovascular_response_fractions(4.0, r, intensity=1.64) for r in (0.0, 2.0, 4.0, 8.0, 16.0)]
    assert all(b[0] <= a[0] and b[1] <= a[1] for a, b in pairwise(g))
    assert g[0] == (1.0, 1.0)
    assert g[1][0] > 0.70 and g[1][1] > 0.55
    assert 0.30 <= g[2][0] <= 0.60 and 0.30 <= g[2][1] <= 0.60
    assert g[3][0] < 0.25 and g[3][1] > g[3][0]
    assert g[4][0] < 0.05 and g[4][1] < 0.20

    # Jiang 2023 (EC50 7.73 ng/mL) and Hao 2025 (EC50 6.53 ng/mL) etomidate intubation
    # vs Albertin 2005 (EC50 5.0 ng/mL at Prop 3.4): propofol-free induction needs
    # more remifentanil to reach the same pressure blunting.
    p_eto_5, _ = crm.cardiovascular_response_fractions(0.0, 5.0, intensity=1.64)
    p_eto_65, _ = crm.cardiovascular_response_fractions(0.0, 6.53, intensity=1.64)
    p_eto_77, _ = crm.cardiovascular_response_fractions(0.0, 7.73, intensity=1.64)
    p_prop_5, _ = crm.cardiovascular_response_fractions(3.4, 5.0, intensity=1.64)
    assert p_eto_5 > p_prop_5 + 0.15
    assert abs(p_eto_77 - p_prop_5) < 0.10
    assert 0.30 <= p_eto_65 <= 0.55

    # Kazama 1998b (skin incision): propofol alone does not blunt pressor surges,
    # and Fent 5.3 alone matches Fent 3.6 + Prop 2.5 (~1.47x shift).
    assert crm.cardiovascular_response_fractions(2.5, 0.0, intensity=1.25) == (1.0, 1.0)
    p_f53, _ = crm.cardiovascular_response_fractions(0.0, 0.0, intensity=1.25, ce_fentanyl=5.3)
    p_f36p25, _ = crm.cardiovascular_response_fractions(2.5, 0.0, intensity=1.25, ce_fentanyl=3.6)
    assert abs(p_f53 - p_f36p25) < 0.10

    # Chen 2021 (sevoflurane MAC-BAR with low-dose ketamine): bounded ~38-40% ceiling.
    def _sevo_mac50(ce_ket: float, ce_remi: float = 0.0, intensity: float = 1.25) -> float:
        lo, hi = 0.0, 6.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if crm.cardiovascular_response_fractions(
                0.0, ce_remi, mac_sevo=mid, ce_ketamine=ce_ket, intensity=intensity,
            )[0] <= 0.5:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    mac0 = _sevo_mac50(0.0)
    drop_low = 1.0 - _sevo_mac50(0.15) / mac0
    drop_mid = 1.0 - _sevo_mac50(0.50) / mac0
    drop_hi = 1.0 - _sevo_mac50(5.0) / mac0
    assert 0.05 < drop_low < drop_mid <= drop_hi
    assert 0.36 <= drop_hi <= 0.42

    # Bi 2013 (laryngoscopy sevoflurane + remifentanil): monotonic MAC-BAR sparing
    # (~65% at 2 ng/mL and ~75% at 4 ng/mL) without zeroing out at moderate remi.
    intub_mac0 = _sevo_mac50(0.0, ce_remi=0.0, intensity=1.64)
    intub_mac2 = _sevo_mac50(0.0, ce_remi=2.0, intensity=1.64)
    intub_mac4 = _sevo_mac50(0.0, ce_remi=4.0, intensity=1.64)
    assert intub_mac0 > intub_mac2 > intub_mac4 > 0.15 * intub_mac0
    assert 0.30 * intub_mac0 < intub_mac2 < 0.55 * intub_mac0
    assert intub_mac4 < 0.35 * intub_mac0

    # Smooth multi-drug combinations avoid steep somatic-surface collapse.
    p_tiva_sevo, _ = crm.cardiovascular_response_fractions(2.8, 2.5, mac_sevo=0.5, intensity=1.25)
    assert p_tiva_sevo > 0.15
    p_bal, _ = crm.cardiovascular_response_fractions(0.0, 0.0, mac_sevo=0.89, intensity=1.25, ce_fentanyl=1.2)
    p_bal_ket, _ = crm.cardiovascular_response_fractions(
        0.0, 0.0, mac_sevo=0.89, ce_ketamine=0.5, intensity=1.25, ce_fentanyl=1.2,
    )
    assert 0.15 < p_bal_ket < p_bal and (p_bal - p_bal_ket) < 0.25


@pytest.mark.clinical
def test_noxious_bis_arousal_tracks_opioid_esmolol_and_volatile_depth(engine_factory, advance_time):
    """Guignard 2000 (N=50, Prop Ce 4.0 + Remi 0-16 ng/mL): intubation BIS arousal attenuates
    monotonically with remifentanil. Menigaux 2002 (N=50, Prop Ce 4.0): esmolol 1 mg/kg +
    250 mcg/kg/min cuts intubation dBIS by ~80%. Ryu 2018 (N=89): 1.0 MAC sevoflurane retains
    modest noxious BIS arousal (~+5 BIS)."""
    prop_base = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1), start=True,
        age=45.0, weight=70.0, height=170.0, sex="male",
    )
    prop_base.set_airway_mode("ETT")
    prop_base.set_vent_power(True)
    prop_base.enable_tci("propofol", 4.0)
    advance_time(prop_base, 300.0, dt=2.0, monitors=False)

    def _peak_dbis(
        *,
        remi_ce: float = 0.0,
        sevo_pct: float = 0.0,
        esmolol: bool = False,
        profile: str = "stim_intubation_pulse",
    ) -> float:
        if sevo_pct > 0.0:
            eng = engine_factory(
                config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
                start=True, age=45.0, weight=70.0, height=170.0, sex="male",
            )
            for key in ("propofol", "remi", "fentanyl"):
                if key in eng.tci:
                    eng.disable_tci(key)
                eng.set_drug_rate(key, 0.0)
                eng.pk[key].reset()
            eng.set_vaporizer(sevo_pct)
            advance_time(eng, 120.0, dt=5.0, monitors=False)
        else:
            eng = copy.deepcopy(prop_base)
            if remi_ce > 0.0:
                eng.enable_tci("remi", remi_ce)
                advance_time(eng, 180.0, dt=2.0, monitors=False)
        if esmolol:
            eng.give_drug_bolus("esmolol", 70.0)
            eng.set_drug_rate("esmolol", 250.0)
            advance_time(eng, 180.0, dt=2.0, monitors=False)
        base = eng.state.bis
        eng.start_disturbance(profile)
        peak = base
        for _ in range(60):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            peak = max(peak, eng.state.bis)
        return peak - base

    dbis_0 = _peak_dbis(remi_ce=0.0)
    dbis_2 = _peak_dbis(remi_ce=2.0)
    dbis_4 = _peak_dbis(remi_ce=4.0)
    dbis_8 = _peak_dbis(remi_ce=8.0)
    dbis_esmo = _peak_dbis(remi_ce=0.0, esmolol=True)
    dbis_sevo = _peak_dbis(sevo_pct=2.0, profile="stim_sustained_surgery")

    assert 13.0 <= dbis_0 <= 22.0
    assert dbis_0 > dbis_2 > dbis_4 > dbis_8 > 1.5
    assert dbis_esmo < 0.30 * dbis_0
    assert 2.0 <= dbis_sevo <= 9.0


@pytest.mark.invariant
def test_noxious_bis_arousal_is_zero_in_brain_death_and_infinite_hypnotic(engine_factory, advance_time):
    """Brain death and infinite hypnotic concentration both abolish noxious BIS arousal."""
    bd = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    bd.cerebral.anoxic_s = 700.0
    bd.cerebral.cortical_injury = 1.0
    bd.cerebral.brainstem_injury = 1.0
    advance_time(bd, 60.0, dt=1.0, monitors=False)
    bd.start_disturbance("stim_intubation_pulse")
    advance_time(bd, 60.0, dt=1.0, monitors=False)
    assert bd.state.bis < 0.5

    inf_eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    inf_eng.start_disturbance("stim_intubation_pulse")
    inf_eng.state.time += 40.0
    inf_eng.state.hypnotic_ce = float("inf")
    assert step_disturbances(inf_eng, 0.1).bis < 1e-6


@pytest.mark.clinical
def test_etomidate_bis_curve_bolus_nadirs_and_loc_ordering(engine_factory, advance_time):
    """Kaneda 2011 (Table III: EC50_BIS 0.526 mcg/mL plasma ~= 0.475 whole blood,
    gamma 2.25, floor 27.3), Lallemand 2003 (0.2-0.4 mg/kg boluses: eyelash loss
    before BIS 50, flat nadirs ~37-41), Arden 1986 (age-invariant PD, no burst
    suppression up to 1 mg/kg), and Möller Petrun and Kamenik 2013 (0.05 mg/kg/min
    infusion to BIS 60 at 0.15 +/- 0.05 mg/kg, 179 +/- 55 s)."""
    b25 = BISModel(Patient(age=25.0, weight=70.0, height=175.0, sex="male"))
    b70 = BISModel(Patient(age=70.0, weight=70.0, height=175.0, sex="male"))
    # Age-invariant etomidate BIS EC50 and Kaneda floor without early burst suppression.
    e_half = b25.compute_bis(b25._effective_hypnotic_ce(0.0, 0.0, 0.475, 0.0))
    assert e_half == pytest.approx(b70.compute_bis(b70._effective_hypnotic_ce(0.0, 0.0, 0.475, 0.0)), abs=1e-4)
    assert 58.0 <= e_half <= 62.0
    assert 37.0 <= b25.compute_bis(b25._effective_hypnotic_ce(0.0, 0.0, 0.90, 0.0)) <= 43.0
    assert b25.compute_bis(b25._effective_hypnotic_ce(0.0, 0.0, 1.5, 0.0)) > 27.0

    # Sub-hypnotic 0.15 mg/kg in a 40yo stays above surgical BIS without LOC/BIS inversion,
    # while 0.2-0.4 mg/kg reach LOC before BIS 60 with graded nadirs (30-58, avoiding early
    # burst suppression as in Lallemand 2003).
    sub = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=40, weight=70)
    sub.give_drug_bolus("etomidate", 0.15 * 70.0)
    sub_min = sub.state.bis
    for _ in range(180):
        advance_time(sub, 1.0, dt=1.0, monitors=False)
        sub_min = min(sub_min, sub.state.bis)
    assert sub_min > 60.0

    nadirs = {}
    for dose_mg_kg in (0.2, 0.3, 0.4):
        eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=40, weight=70)
        eng.give_drug_bolus("etomidate", dose_mg_kg * 70.0)
        t_loc = t_b60 = None
        bmin = eng.state.bis
        for sec in range(1, 241):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            bmin = min(bmin, eng.state.bis)
            if t_loc is None and eng.state.loc >= 0.5:
                t_loc = sec
            if t_b60 is None and eng.state.bis <= 60.0:
                t_b60 = sec
        assert t_loc is not None and t_b60 is not None and t_loc < t_b60
        nadirs[dose_mg_kg] = bmin
    assert 48.0 <= nadirs[0.2] <= 58.0
    assert 35.0 <= nadirs[0.3] <= 46.0
    assert 30.0 <= nadirs[0.4] <= 40.0

    # Möller Petrun and Kamenik 2013: 0.05 mg/kg/min etomidate infusion in 68yo after oral-equivalent
    # midazolam premed (~35 ng/mL) and fentanyl 3 mcg/kg (ventilated to prevent opioid apnea hypoxia).
    mp = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=68, weight=75.6, height=170, sex="male",
    )
    mp.set_airway_mode("ETT")
    mp.set_vent_power(True)
    mp.give_drug_bolus("midazolam", 2.5)
    midaz_pk = mp.pk["midazolam"]
    for _ in range(168):
        midaz_pk.step(10.0, 0.0)
    advance_time(mp, 120.0, dt=5.0, monitors=False)
    mp.give_drug_bolus("fentanyl", 3.0 * 75.6)
    advance_time(mp, 60.0, dt=2.0, monitors=False)
    t_hit = None
    for sec in range(1, 361):
        mp.give_drug_bolus("etomidate", 0.05 * 75.6 / 60.0)
        advance_time(mp, 1.0, dt=1.0, monitors=False)
        if mp.state.bis <= 60.0:
            t_hit = sec
            break
    assert t_hit is not None and 125 <= t_hit <= 235
    dose_hit = 0.05 * t_hit / 60.0
    assert 0.10 <= dose_hit <= 0.20


@pytest.mark.clinical
def test_ketamine_bis_dose_response_and_background_depth_dependence(engine_factory, advance_time):
    """Ketamine BIS response across Suzuki 1998 (solo flat), Faraoni 2009 / Sengupta 2011
    (0.2 mg/kg minimal), Hans 2005 (0.5 mg/kg on 2% sevoflurane +13), Hayashi 2007 (1.0 mg/kg
    on propofol median +21.4), and Sakai 1999 (co-induction raises BIS at LOC)."""
    bis = BISModel(Patient(age=40.0, weight=70.0, height=170.0, sex="male"))

    # Suzuki 1998: solo ketamine does not shift awake BIS at any concentration.
    for ce_k in (0.1, 0.4, 0.8, 2.0, 10.0):
        assert bis.compute_bis(0.0, 0.0, ce_k) == pytest.approx(bis.baseline, abs=1e-9)

    # Depth-dependent shift at surgical propofol (BIS ~42) vs deep burst suppression (BIS ~15) vs flatline (0).
    base_surg = bis.compute_bis(3.5, 0.0, 0.0)
    d_02 = bis.compute_bis(3.5, 0.0, 0.30) - base_surg  # ~0.2 mg/kg peak (Faraoni 2009 / Sengupta 2011)
    d_05 = bis.compute_bis(3.5, 0.0, 0.77) - base_surg  # ~0.5 mg/kg peak (Hans 2005)
    d_10 = bis.compute_bis(3.5, 0.0, 1.55) - base_surg  # ~1.0 mg/kg peak (Hayashi 2007)
    assert 0.5 <= d_02 <= 3.5
    assert 10.0 <= d_05 <= 17.0
    assert 17.0 <= d_10 <= 23.0
    assert d_02 < d_05 < d_10

    # Deep burst suppression attenuates the shift; electrocerebral silence stays at 0.
    base_bs = bis.compute_bis(10.0, 0.0, 0.0)
    assert base_bs < 16.0
    assert 0.0 < bis.compute_bis(10.0, 0.0, 1.55) - base_bs < 9.0
    assert bis.compute_bis(1e9, 0.0, 1.55) == 0.0

    # Hans 2005: 0.5 mg/kg ketamine bolus during 2% sevoflurane raises BIS ~9-17 points.
    sevo = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        start=True, age=45, weight=66.0, height=164.0, sex="female",
    )
    advance_time(sevo, 60.0, dt=1.0, monitors=False)
    b0 = sevo.state.bis
    sevo.give_drug_bolus("ketamine", 0.5 * 66.0)
    peak_rise = 0.0
    for _ in range(360):
        advance_time(sevo, 1.0, dt=1.0, monitors=False)
        peak_rise = max(peak_rise, sevo.state.bis - b0)
    assert 9.0 <= peak_rise <= 17.0

    # Sakai 1999: co-induction ketamine reduces propofol needed for LOC (raising BIS@LOC)
    # and raises steady surgical BIS monotonically once Eleveld's propofol delay has cleared.
    bis_at_loc = []
    bis_steady = []
    for k_dose in (0.0, 0.25, 0.50):
        ind = engine_factory(
            config=SimulationConfig(mode="awake", rng_seed=1),
            start=True, age=38, weight=65.0, height=162.0, sex="female",
        )
        if k_dose > 0.0:
            ind.give_drug_bolus("ketamine", k_dose * 65.0)
            ind.set_drug_rate("ketamine", k_dose)
            advance_time(ind, 60.0, dt=1.0, monitors=False)
        ind.set_drug_rate("propofol", 500.0)
        for _ in range(300):
            advance_time(ind, 1.0, dt=1.0, monitors=False)
            if ind.state.loc >= 0.5:
                bis_at_loc.append(ind.state.bis)
                break
        # Continue propofol past Eleveld delay to surgical depth (Sakai 1999 deep INBMR arm).
        advance_time(ind, 120.0, dt=2.0, monitors=False)
        bis_steady.append(ind.state.bis)
    assert len(bis_at_loc) == 3 and bis_at_loc[0] < bis_at_loc[1] < bis_at_loc[2]
    assert bis_steady[0] < bis_steady[1] < bis_steady[2] and bis_steady[2] > bis_steady[0] + 10.0


@pytest.mark.clinical
def test_midazolam_solo_bis_curve_matches_glass_and_morse():
    """Glass 1997 (n=10, age 29 +/- 8 yr: BIS50 70 at Cp50 270 ng/mL, BIS95 49, plateau ~46-50)
    and Morse 2002 (0.075 mg/kg slow bolus drops BIS from ~95 to ~83)."""
    b29 = BISModel(Patient(age=29.0, weight=70.0, height=175.0, sex="male"))
    g270 = b29.compute_bis(b29._effective_hypnotic_ce(0.0, 0.0, 0.0, 270.0))
    g400 = b29.compute_bis(b29._effective_hypnotic_ce(0.0, 0.0, 0.0, 400.0))
    g600 = b29.compute_bis(b29._effective_hypnotic_ce(0.0, 0.0, 0.0, 600.0))
    g_inf = b29.compute_bis(b29._effective_hypnotic_ce(0.0, 0.0, 0.0, 1e6))
    assert 70.0 <= g270 <= 78.0
    assert 60.0 <= g400 <= 71.0
    assert 53.0 <= g600 <= 63.0
    assert 47.0 <= g_inf <= 50.0
    assert g270 > g400 > g600 > g_inf

    b40 = BISModel(Patient(age=40.0, weight=70.0, height=170.0, sex="male"))
    morse_bis = b40.compute_bis(b40._effective_hypnotic_ce(0.0, 0.0, 0.0, 154.0))
    assert 79.0 <= morse_bis <= 86.0


@pytest.mark.invariant
def test_bis_multi_drug_monotonicity_round_trip_and_non_finite_safety():
    """BISModel stays monotonic across propofol, sevoflurane, etomidate, midazolam, opioid,
    and ketamine (even with high ketamine), inverts etomidate and midazolam accurately across
    IIV, and keeps non-finite inputs bounded."""
    from anasim.patient.variability import PatientVariability, PropofolVariability

    for ce50_mult in (0.1, 0.5, 1.0, 1.8, 5.0):
        pt = Patient(age=50.0, weight=70.0, height=170.0, sex="male")
        pt.variability = PatientVariability(propofol=PropofolVariability(ce50=ce50_mult))
        bis = BISModel(pt)
        for eto in (0.0, 0.2, 0.475, 1.0, 3.0):
            eb = bis._etomidate_bis(eto)
            assert bis.compute_bis(bis._effective_hypnotic_ce(0.0, 0.0, eto, 0.0)) == pytest.approx(eb, abs=1e-4)
        for mid in (0.0, 50.0, 250.0, 600.0, 2000.0):
            mb = bis._midazolam_bis(mid)
            assert bis.compute_bis(bis._effective_hypnotic_ce(0.0, 0.0, 0.0, mid)) == pytest.approx(mb, abs=1e-4)
        # Saturation stays exact at 0.0 even when c50 > 10 and inversion stays monotonic near 0.
        assert bis.compute_bis(math.inf, 0.0, 1.55) == 0.0
        assert bis.compute_bis(bis._effective_hypnotic_ce(0.0, 0.0, math.inf, 0.0)) == 0.0
        prev_ce = 0.0
        for target_b in (bis.baseline, 60.0, 1.0, 1e-12, 1e-320, 0.0):
            ce_inv = bis._propofol_ce_for_bis(target_b)
            assert math.isfinite(ce_inv) and ce_inv >= prev_ce
            prev_ce = ce_inv

    # Invalid variability.propofol.ce50 is rejected at construction, and BISModel falls back safely if mutated.
    for bad_sens in (math.nan, 0.0, -1.0, math.inf, True, False):
        with pytest.raises(ValueError, match="ce50"):
            PropofolVariability(ce50=bad_sens)
        if isinstance(bad_sens, bool):
            continue
        pt_bad = Patient(age=40.0, weight=70.0, height=170.0, sex="male")
        pv = PropofolVariability()
        object.__setattr__(pv, "ce50", bad_sens)
        pt_bad.variability = PatientVariability(propofol=pv)
        b_bad = BISModel(pt_bad)
        assert math.isfinite(b_bad.c50) and b_bad.c50 > 0.0
        assert 40.0 < b_bad.compute_bis(b_bad.c50) < 55.0
        assert b_bad._propofol_ce_for_bis(50.0) > 0.0

    rng = random.Random(2026)
    bis = BISModel(Patient(age=45.0, weight=70.0, height=170.0, sex="male"))
    for _ in range(200):
        prop = rng.choice([0.0, rng.uniform(0.0, 10.0)])
        sevo = rng.choice([0.0, rng.uniform(0.0, 2.5)])
        eto = rng.choice([0.0, rng.uniform(0.0, 3.5)])
        mid = rng.choice([0.0, rng.uniform(0.0, 1200.0)])
        opi = rng.choice([0.0, rng.uniform(0.0, 25.0)])
        ket = rng.choice([0.0, rng.uniform(0.0, 4.0), 50.0])

        def _eval(p=prop, s=sevo, e=eto, m=mid, o=opi, k=ket) -> float:
            return bis.compute_bis(bis._effective_hypnotic_ce(p, 0.0, e, m, s), s, k, o)

        b0 = _eval()
        for kw in (
            dict(p=prop + rng.uniform(0.01, 2.0)),
            dict(s=sevo + rng.uniform(0.01, 0.5)),
            dict(e=eto + rng.uniform(0.01, 0.5)),
            dict(m=mid + rng.uniform(1.0, 200.0)),
            dict(o=opi + rng.uniform(0.1, 5.0)),
        ):
            assert _eval(**kw) <= b0 + 1e-7
        assert _eval(k=ket + rng.uniform(0.01, 2.0)) >= b0 - 1e-9

    for bad in (math.nan, math.inf, -math.inf, -1.0):
        assert math.isfinite(bis._etomidate_bis(bad))
        assert math.isfinite(bis._midazolam_bis(bad))
        assert math.isfinite(bis._effective_hypnotic_ce(bad, bad, bad, bad, bad))
        assert 0.0 <= bis.compute_bis(bad, bad, bad, bad, temp_c=bad) <= 100.0
        tmp = BISModel(Patient(age=40.0))
        tmp.initialize(bad, bad, ce_prop=bad, ce_etomidate=bad, ce_midazolam=bad, mac_sevo=bad, ce_ketamine=bad)
        # Non-finite dt early-return guard AND positive-dt sanitization path.
        for dt_val in (bad, 1.0):
            stepped = tmp.step(dt_val, bad, bad, bad, bad, bad, bad, bad, ce_etomidate=bad, ce_midazolam=bad)
            assert math.isfinite(stepped) and 0.0 <= stepped <= 100.0

    # Positive-dt +inf drug inputs saturate BIS monotonically instead of dropping to awake baseline.
    for kw in (
        dict(ce_prop=math.inf),
        dict(ce_prop=0.0, ce_etomidate=math.inf),
        dict(ce_prop=0.0, mac_sevo=math.inf),
    ):
        sat = BISModel(Patient(age=40.0))
        out = sat.baseline
        for _ in range(40):
            out = sat.step(1.0, **kw)
        assert out == pytest.approx(0.0, abs=1e-4)

    sat_midaz = BISModel(Patient(age=40.0))
    out_midaz = sat_midaz.baseline
    for _ in range(40):
        out_midaz = sat_midaz.step(1.0, ce_prop=0.0, ce_midazolam=math.inf)
    assert 47.0 <= out_midaz <= 50.0
    assert out_midaz == pytest.approx(
        sat_midaz.compute_bis(sat_midaz._effective_hypnotic_ce(0.0, 0.0, 0.0, 1e6)), abs=0.05,
    )

    # BISModel.initialize honors disturbance_bis immediately on initialization.
    bis_dist = BISModel(Patient(age=40.0))
    bis_dist.initialize(50.0, ce_prop=3.0, disturbance_bis=12.0)
    bis_plain = BISModel(Patient(age=40.0))
    bis_plain.initialize(50.0, ce_prop=3.0, disturbance_bis=0.0)
    assert bis_dist.step(0.0, 3.0, disturbance_bis=12.0) > bis_plain.step(0.0, 3.0) + 5.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_lidocaine_cv_attenuation_saturates_at_ceiling():
    """IV lidocaine provides modest, saturable cardiovascular attenuation (Qi 2013, 37 RCTs,
    N=1429; Kindler 1996; Wilson 1991); AnaSim caps attenuation near 25% so intubation surges do not collapse."""
    crm = ClinicalResponseModel(45.0)
    p0, h0 = crm.cardiovascular_response_fractions(3.0, 0.0, ce_lidocaine=0.0, intensity=1.64)
    p2, h2 = crm.cardiovascular_response_fractions(3.0, 0.0, ce_lidocaine=2.0, intensity=1.64)
    p6, h6 = crm.cardiovascular_response_fractions(3.0, 0.0, ce_lidocaine=6.0, intensity=1.64)
    p50, h50 = crm.cardiovascular_response_fractions(3.0, 0.0, ce_lidocaine=50.0, intensity=1.64)
    assert p0 > p2 > p6 > p50 >= 0.74 * p0
    assert h0 > h2 > h6 > h50 >= 0.74 * h0
    assert 0.06 <= 1.0 - p2 / p0 <= 0.12
    for bad in (float("nan"), float("inf"), -3.0):
        pb, hb = crm.cardiovascular_response_fractions(3.0, 0.0, ce_lidocaine=bad, intensity=1.64)
        assert 0.0 <= pb <= 1.0 and 0.0 <= hb <= 1.0


@pytest.mark.invariant
def test_dual_benzodiazepine_hypnotic_equivalent_and_bis_are_monotonic():
    """Adding remimazolam on top of midazolam and GABA hypnotics monotonically raises equivalent depth and lowers BIS."""
    from anasim.patient.pd.anesthesia import hypnotic_equivalent

    bis_m = BISModel(Patient())
    for gaba in (0.0, 2.0):
        for m in (0.0, 0.2, 1.0, 5.0):
            prev_eq = -1.0
            prev_bis = 101.0
            for r in (0.0, 0.05, 0.3, 1.0, 4.0):
                eq = hypnotic_equivalent(gaba, 0.0, m, 1.0, ce_remimazolam=r)
                assert eq >= prev_eq - 1e-12
                prev_eq = eq
                b = bis_m.compute_bis(
                    bis_m._effective_hypnotic_ce(gaba, 0.0, 0.0, m, ce_remimazolam=r), 0.0, 0.0, 0.0,
                )
                assert b <= prev_bis + 1e-9
                prev_bis = b
