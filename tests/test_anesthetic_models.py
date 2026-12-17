"""Fixed anesthetic model endpoints and their integrated opioid behavior."""

import random
from itertools import pairwise

import numpy as np
import pytest

from anasim.core.projection import stimulus_tolerance
from anasim.core.runtime import step_disturbances, step_simulation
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


@pytest.mark.invariant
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
            step_simulation(engine, 2.0, update_monitors=False)
            engine.state.time += 2.0
        baseline = engine.state.bis
        loc, tolerance = engine.state.loc, engine.state.tol
        breathing = engine.resp.state.mv
        engine.start_disturbance("stim_intubation_pulse")
        peak = baseline
        for _ in range(100):
            step_simulation(engine, 0.5, update_monitors=False)
            engine.state.time += 0.5
            peak = max(peak, engine.state.bis)
        outcomes.append((baseline, loc, tolerance, breathing, peak - baseline))
    alone, combined = outcomes
    assert combined[0] == pytest.approx(alone[0], abs=0.5)
    assert combined[1] > alone[1] + 0.5
    assert combined[2] > alone[2] + 0.5
    assert combined[3] < alone[3]
    assert combined[4] < 0.2 * alone[4]


@pytest.mark.clinical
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
                step_simulation(engine, 2.0, update_monitors=False)
                engine.state.time += 2.0
                if abs(engine.state.propofol_cp - engine.state.propofol_ce) < 0.05:
                    break
            else:
                pytest.fail("propofol Cp/Ce did not equilibrate before the 5-min hold")
            readings = []
            for step_idx in range(150):
                step_simulation(engine, 2.0, update_monitors=False)
                engine.state.time += 2.0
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
        if second < 120:
            engine.step(1.0)
            assert not engine.state.alarms.get("BIS", {}).get("high")
        else:
            step_simulation(engine, 1.0, update_monitors=False)
            engine.state.time += 1.0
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
    """OU BIS display noise keeps stationary jitter SD consistent across dt=0.1 vs 1.0 s."""
    sds = []
    for dt in (0.1, 1.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=42), start=True)
        diffs = []
        for _ in range(round(240.0 / dt)):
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
    pure sevoflurane without double-counting Kazama's HR denominator.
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
    """Olofsen and Dahan 1999 (age 42 +/- 11): sevoflurane BIS drops steeply across
    0.4-0.75 MAC toward a surgical plateau (~47 at 0.75 MAC, ~40 at 1.0 MAC, ~35 at
    1.25-1.5 MAC before burst suppression). Ni 2019 (n=4699) and Kreuzer 2020 (n=168):
    older adults show ~+0.9 to +1.6 higher BIS per decade at equal age-adjusted MAC.
    """
    bis_42 = BISModel(Patient(age=42, weight=70, height=170, sex="male"))
    assert 86.0 <= bis_42.compute_bis(0.0, mac_sevo=0.25) <= 92.5
    assert 62.0 <= bis_42.compute_bis(0.0, mac_sevo=0.50) <= 74.0
    assert 43.0 <= bis_42.compute_bis(0.0, mac_sevo=0.75) <= 52.0
    assert 38.0 <= bis_42.compute_bis(0.0, mac_sevo=1.00) <= 43.0
    assert 33.0 <= bis_42.compute_bis(0.0, mac_sevo=1.25) <= 39.0
    assert 28.0 <= bis_42.compute_bis(0.0, mac_sevo=1.50) <= 36.0
    assert bis_42.compute_bis(0.0, mac_sevo=2.50) < 20.0

    bis_35 = BISModel(Patient(age=35, weight=70, height=170, sex="male"))
    bis_75 = BISModel(Patient(age=75, weight=70, height=170, sex="male"))
    assert bis_75.compute_bis(0.0, mac_sevo=0.0) == pytest.approx(bis_35.compute_bis(0.0, mac_sevo=0.0))
    diff_1mac = bis_75.compute_bis(0.0, mac_sevo=1.0) - bis_35.compute_bis(0.0, mac_sevo=1.0)
    assert 3.0 <= diff_1mac <= 6.5

    # Mixed propofol + sevoflurane stays continuous at both boundaries and strictly decreasing.
    s_only = bis_42.compute_bis(0.0, mac_sevo=0.8)
    s_tiny_p = bis_42.compute_bis(1e-4, mac_sevo=0.8)
    assert s_tiny_p == pytest.approx(s_only, abs=0.05)
    assert s_tiny_p <= s_only
    mix = [bis_42.compute_bis(p, mac_sevo=0.8) for p in (0.0, 0.5, 1.5, 3.0, 5.0)]
    assert all(b <= a for a, b in pairwise(mix))

    # Olofsen and Dahan 1999 Table 2: sevoflurane BIS equilibrates slower than cerebral
    # perfusion (t1/2 ke0 = 3.5 +/- 2.0 min vs brain ~2.2 min), so sudden washout lags.
    bis_42.initialize(bis_42.compute_bis(0.0, mac_sevo=1.0), mac_sevo=1.0)
    for _ in range(30):
        mid_bis = bis_42.step(2.0, 0.0, mac_sevo=0.0)
    assert mid_bis < 65.0
    for _ in range(270):
        late_bis = bis_42.step(2.0, 0.0, mac_sevo=0.0)
    assert late_bis > 90.0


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
def test_pd_drug_equivalents_handle_non_finite_inputs():
    """Hypnotic/opioid equivalents and cardiovascular response fractions stay finite for NaN and +/-inf."""
    import math

    from anasim.patient.pd.anesthesia import (
        ClinicalResponseModel,
        hypnotic_equivalent,
        opioid_equivalent,
    )

    crm = ClinicalResponseModel(40.0)
    for bad in (math.nan, math.inf, -math.inf):
        assert math.isfinite(hypnotic_equivalent(bad, bad, bad, bad, bad))
        assert math.isfinite(opioid_equivalent(bad, bad, bad))
        p_frac, h_frac = crm.cardiovascular_response_fractions(
            bad, bad, mac_sevo=bad, intensity=1.25, ce_fentanyl=bad,
        )
        assert math.isfinite(p_frac) and math.isfinite(h_frac)
        assert math.isfinite(crm.loss_of_response(bad, bad, bad, bad, bad))
    assert crm.loss_of_response(0.0, math.inf) > 0.99
    p_inf, h_inf = crm.cardiovascular_response_fractions(math.inf, 0.0, intensity=1.25)
    assert 0.0 <= p_inf <= 1.0 and 0.0 <= h_inf <= 1.0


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
    # Extreme tiny-to-large opioid ratios stay strictly monotonic without bisection drift.
    prev_p, prev_h = 1.0, 1.0
    for r_tiny in (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0):
        p_t, h_t = crm.cardiovascular_response_fractions(3.5, r_tiny, ce_fentanyl=1e-3, intensity=1.64)
        assert p_t <= prev_p + 1e-12 and h_t <= prev_h + 1e-12
        prev_p, prev_h = p_t, h_t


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

    # Midazolam-propofol BIS sparing calibrated ~16-24% at 50 ng/mL (Wilder-Smith 2001 measured
    # cumulative propofol ED50 sparing for EEG burst suppression; Vuyk 2004 showed large BIS drops).
    bis = BISModel(Patient(age=40.0, weight=70.0, height=170.0, sex="male"))
    mc50_40 = midazolam_loss_of_response(40.0)
    lo, hi = 0.0, 6.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        eff = hypnotic_equivalent(mid, 0.0, 50.0, mc50_40, bis.age_factor, bis=True)
        if bis.compute_bis(eff) < 50.0:
            hi = mid
        else:
            lo = mid
    sparing_pct = 100.0 * (1.0 - 0.5 * (lo + hi) / bis.c50)
    assert 15.0 <= sparing_pct <= 25.0
