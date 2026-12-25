"""Sampled patients: a repeatable seed and plausible responses to induction."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pd import ClinicalResponseModel
from anasim.patient.pd.anesthesia import BISModel
from anasim.patient.pk_models import NorepinephrinePK
from anasim.patient.variability import TYPICAL, sample_variability
from anasim.patient.volatile_pk import VolatilePK
from anasim.physiology.disturbances import Disturbances
from anasim.physiology.hemodynamics import HemodynamicModel
from anasim.web import WebSession

ADULT: dict[str, Any] = dict(age=45, weight=75, height=172, sex="male", baseline_map=95, baseline_hr=75)


def _bolus_induction(seed, engine_factory, advance_time):
    """Seconds from propofol 2 mg/kg (after fentanyl 1.5 mcg/kg) to BIS < 60, and the MAP nadir (% fall) in 3.5 min after propofol."""
    engine = engine_factory(
        config=SimulationConfig(patient_variability=seed is not None, rng_seed=seed),
        start=True, **ADULT,
    )
    engine.set_airway_mode("Mask")
    engine.set_fgf(6.0, 0.0)
    advance_time(engine, 10.0, dt=10.0, monitors=False)
    awake = engine.state.map
    engine.give_drug_bolus("fentanyl", 1.5 * ADULT["weight"])
    advance_time(engine, 120.0, dt=10.0, monitors=False)
    engine.give_drug_bolus("propofol", 2.0 * ADULT["weight"])
    engine.give_drug_bolus("roc", 0.6 * ADULT["weight"])
    onset, lowest = None, awake
    for second in range(2, 211, 2):
        if second == 60:
            engine.set_airway_mode("ETT")
            engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
            engine.set_vent_power(True)
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        if onset is None and engine.state.bis < 60.0:
            onset = second
        lowest = min(lowest, engine.state.map)
    return onset, 100.0 * (1.0 - lowest / awake)


def test_a_seed_fixes_the_patient_and_the_typical_patient_is_the_default():
    patient = Patient(**ADULT)
    typical = SimulationEngine(patient, SimulationConfig(rng_seed=3))
    first, second = (SimulationEngine(patient, SimulationConfig(patient_variability=True, rng_seed=3)) for _ in range(2))
    assert typical.patient is patient and patient.variability == TYPICAL
    assert first.patient.variability == second.patient.variability != TYPICAL
    for drug in ("propofol", "remi", "fentanyl"):
        assert first.pk[drug].v1 == second.pk[drug].v1 != typical.pk[drug].v1
    assert first.hemo.config.ec50_prop_tpr != typical.hemo.config.ec50_prop_tpr
    assert first.hemo.config.sevo_ec50_tpr != typical.hemo.config.sevo_ec50_tpr
    assert first.patient.variability.opioid_rate != TYPICAL.opioid_rate
    assert WebSession({"patient_variability": True}).engine.patient.variability != TYPICAL


def test_tci_pumps_predict_with_the_typical_patient(engine_factory, advance_time):
    """Pumps use population PK. After 10 min at an effect-site target of
    4 mcg/mL, sampled patients' propofol differs from the target and the typical
    patient's matches it."""
    concentrations = []
    for seed in (None, *range(1, 5)):
        engine = engine_factory(
            config=SimulationConfig(
                mode="awake", tci_enabled=True, patient_variability=seed is not None, rng_seed=seed,
            ),
            start=True, **ADULT,
        )
        engine.give_drug_bolus("roc", 0.6 * ADULT["weight"])
        engine.set_drug_rate("roc", 10.0)
        engine.set_airway_mode("ETT")
        engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        engine.set_vent_power(True)
        engine.enable_tci("propofol", 4.0)
        advance_time(engine, 600.0, dt=5.0, monitors=False)
        assert engine.prediction_model("propofol").state.ce == pytest.approx(4.0, rel=0.01)
        concentrations.append(engine.pk["propofol"].state.ce)
    typical, *sampled = concentrations
    assert typical == pytest.approx(4.0, rel=0.01)
    assert max(sampled) - min(sampled) > 0.5
    assert all(2.8 < ce < 5.2 for ce in sampled)


@pytest.mark.parametrize("drug", ["morphine", "hydromorphone"])
def test_sampled_opioid_c25_scales_engine_respiratory_rate_depression(engine_factory, drug):
    typical = engine_factory(config=SimulationConfig(patient_variability=False, rng_seed=3), start=True, **ADULT)
    sampled = engine_factory(config=SimulationConfig(patient_variability=True, rng_seed=3), start=True, **ADULT)
    scale = sampled.patient.variability.opioid_rate.c25
    assert abs(scale - 1.0) > 0.05
    base_ce = 10.0 if drug == "morphine" else 3.0
    typical.pk[drug].state.ce_rr = base_ce
    sampled.pk[drug].state.ce_rr = base_ce * scale
    typical.step(0.1)
    sampled.step(0.1)
    assert typical.state.rr < typical.patient.baseline_rr - 1.0
    unscaled = engine_factory(config=SimulationConfig(patient_variability=True, rng_seed=3), start=True, **ADULT)
    unscaled.pk[drug].state.ce_rr = base_ce
    unscaled.step(0.1)
    assert abs(unscaled.state.rr - typical.state.rr) > 0.25
    assert abs(sampled.state.rr - typical.state.rr) < 0.5 * abs(unscaled.state.rr - typical.state.rr)


@pytest.mark.clinical
def test_sampled_bolus_inductions_vary_within_clinical_limits(engine_factory, advance_time):
    """Propofol 2 mg/kg after fentanyl in 12 sampled adults. A few slow responders
    need more propofol. Pressure falls stay within routine practice (VitalDB TIVA
    lowest reading in 10 min, 1st-99th percentile 6-54% in legacy core and 7-59%
    overall), and the typical patient sits mid-population."""
    typical_onset, typical_fall = _bolus_induction(None, engine_factory, advance_time)
    results = [_bolus_induction(seed, engine_factory, advance_time) for seed in range(1, 13)]
    onsets = np.array([onset for onset, _ in results if onset is not None and onset <= 180])
    falls = np.array([fall for _, fall in results])
    assert len(onsets) >= 10
    assert np.percentile(onsets, 75) - np.percentile(onsets, 25) >= 15.0
    assert np.percentile(onsets, 25) <= typical_onset <= np.percentile(onsets, 75)
    assert 15.0 <= falls.min() and falls.max() <= 50.0
    assert np.percentile(falls, 25) <= typical_fall <= np.percentile(falls, 75)


def _incision_rise(seed, sevo):
    """Largest HR or MAP rise within 5 min of incision at steady end-tidal sevoflurane alone."""
    patient = Patient(age=42, weight=57, height=160, sex="female")
    patient.variability = sample_variability(seed)
    pk_sevo = VolatilePK(patient, "Sevoflurane", lambda_b_g=0.65, mac_40=1.80)
    mac = sevo / pk_sevo.mac_age
    nore = NorepinephrinePK(patient)
    nore.equilibrate_endogenous()
    hemo = HemodynamicModel(patient)
    hemo.initialize_steady_state(0.0, 0.0, nore.state.ce, mac_sevo=mac, pit=-1.4, peep_cmH2O=5.0)
    response = ClinicalResponseModel(patient.age, patient.variability.sevoflurane_mac)
    disturbance = Disturbances("stim_sustained_surgery")
    assert disturbance.spec is not None
    p_frac, hr_frac = response.cardiovascular_response_fractions(
        0.0, 0.0, mac_sevo=mac, intensity=disturbance.spec.sympathetic_intensity,
    )
    hr, pressure = hemo.state.hr, hemo.state.map
    rise = 0.0
    for step_idx in range(150):
        t_rel = step_idx * 2.0
        stim = disturbance.compute_average(t_rel, t_rel + 2.0)
        svr_dist = stim.svr * p_frac + disturbance.spec.tonic_svr(t_rel + 1.0, 1000.0 * hemo.tpr)
        hr_dist = stim.hr * hr_frac + disturbance.spec.tonic_hr(t_rel + 1.0, hemo.base_hr)
        state = hemo.step(
            2.0, 0.0, 0.0, nore.state.ce, -1.4, 40.0, 450.0, mac_sevo=mac, peep_cmH2O=5.0,
            dist_svr=svr_dist, dist_sv=stim.sv * p_frac, dist_hr=hr_dist,
        )
        rise = max(rise, state.hr / hr - 1.0, state.map / pressure - 1.0)
    return rise


@pytest.mark.clinical
@pytest.mark.parametrize(("sevo", "fewest", "most"), [(4.15, 6, 14), (6.26, 0, 3)])
def test_sampled_patients_split_at_sevoflurane_mac_bar(sevo, fewest, most):
    """Katoh 1999a: in patients aged 20-50, end-tidal sevoflurane blocked a >15%
    HR or MAP rise within 5 minutes of incision in half at 4.15% (MAC-BAR) and
    in 95% at 6.26%. Bounds are the 95% binomial range for 20 patients."""
    responders = sum(_incision_rise(seed, sevo) > 0.15 for seed in range(1, 21))
    assert fewest <= responders <= most


def test_sevoflurane_bis_preserves_interindividual_sensitivity_spread():
    """Individual hypnotic sensitivity shifts BIS during volatile-only exposure."""
    base = TYPICAL
    sensitive, resistant = Patient(**ADULT), Patient(**ADULT)
    sensitive.variability = replace(base, propofol=replace(base.propofol, ce50=0.7))
    resistant.variability = replace(base, propofol=replace(base.propofol, ce50=1.4))
    assert BISModel(resistant).compute_bis(0.0, 1.0, 0.0) > BISModel(sensitive).compute_bis(0.0, 1.0, 0.0) + 8.0


@pytest.mark.clinical
def test_resting_sympathetic_tone_and_preop_volume_bsv_bounds():
    """Keir 2020 / Charkoudian 2005, 2006 / Jacob 2008 / Bundgaard-Nielsen 2010:
    resting sympathetic tone creates a reciprocal resting TPR-CO trade-off while
    leaving baseline MAP invariant, and preoperative functional volume variability
    shifts resting stressed volume without triggering acute hemorrhage deficits."""
    base = TYPICAL
    low_symp, high_symp = Patient(**ADULT), Patient(**ADULT)
    low_symp.variability = replace(
        base, hemodynamics=replace(base.hemodynamics, resting_sympathetic_tone=0.75, preop_volume_fraction=1.0),
    )
    high_symp.variability = replace(
        base, hemodynamics=replace(base.hemodynamics, resting_sympathetic_tone=1.35, preop_volume_fraction=1.0),
    )
    h_low, h_high = HemodynamicModel(low_symp), HemodynamicModel(high_symp)
    assert h_low.state.map == pytest.approx(h_high.state.map, abs=0.5)
    assert h_high.base_tpr > h_low.base_tpr * 1.25
    assert h_high.base_co_l_min < h_low.base_co_l_min * 0.80

    dry, full = Patient(**ADULT), Patient(**ADULT)
    dry.variability = replace(
        base, hemodynamics=replace(base.hemodynamics, resting_sympathetic_tone=1.0, preop_volume_fraction=0.94),
    )
    full.variability = replace(
        base, hemodynamics=replace(base.hemodynamics, resting_sympathetic_tone=1.0, preop_volume_fraction=1.06),
    )
    h_dry, h_full = HemodynamicModel(dry), HemodynamicModel(full)
    assert h_dry.blood_volume == pytest.approx(h_dry.blood_volume_0)
    assert h_dry._calc_stressed_volume() < h_full._calc_stressed_volume() - 400.0
    assert h_dry._volume_deficit_fraction == 0.0
