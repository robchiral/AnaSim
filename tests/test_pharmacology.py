import copy
import itertools
import math

import numpy as np
import pytest
from scipy.linalg import expm

from anasim.core.drug_registry import DRUG_REGISTRY
from anasim.core.projection import central_muscle_strength, sync_pk_state
from anasim.core.runtime import update_pk_covariates
from anasim.core.state import SimulationConfig
from anasim.monitors.neuromuscular import NeuromuscularMonitor
from anasim.patient.patient import Patient
from anasim.patient.pd.nmba import TOFModel
from anasim.patient.pk_models import (
    AtropinePK,
    BupivacainePK,
    EpinephrinePK,
    EsmololPK,
    EtomidatePK,
    FentanylPK,
    GlycopyrrolatePK,
    HydromorphonePK,
    KetaminePK,
    LabetalolPK,
    LidocainePK,
    MammillaryPK,
    MidazolamPK,
    MilrinonePK,
    MorphinePK,
    NeostigminePK,
    PropofolPKEleveld,
    RemifentanilPKEleveld,
    RocuroniumPK,
    RopivacainePK,
    SuccinylcholinePK,
)


def _infuse(model, seconds: int, rate: float) -> None:
    for _ in range(seconds):
        model.step(1.0, rate)


def _tof_trace(patient, roc_mg_kg, seconds):
    """TOF each second after a rocuronium bolus."""
    pk = RocuroniumPK(patient)
    pd = TOFModel(patient)
    pk.state.c1 = roc_mg_kg * patient.weight / pk.v1
    trace = []
    for _ in range(seconds):
        pk.step(1.0, 0.0)
        trace.append(pd.step_recovery(1.0, pk))
    return np.asarray(trace)


def _first_second(trace, condition, start=0):
    hits = np.flatnonzero(condition(trace[start:]))
    return start + int(hits[0]) if hits.size else None


@pytest.mark.invariant
@pytest.mark.parametrize("model_type", [RemifentanilPKEleveld, SuccinylcholinePK, EsmololPK])
def test_local_esterase_metabolism_continues_without_delivering_drug_to_tissue(patient, model_type):
    model = model_type(patient)
    model.circulation = 0.0
    model.state.c1 = 10.0
    initial_mass = model.v1 * model.state.c1
    _infuse(model, 60, 0.0)
    assert 0.0 < model.v1 * model.state.c1 < initial_mass
    assert model.state.c2 == model.state.c3 == model.state.ce == 0.0


@pytest.mark.invariant
@pytest.mark.parametrize("circulation", [0.0, 0.2, 1.0])
def test_pk_predictions_follow_delivery_during_arrest_and_cpr(patient, circulation):
    model = EpinephrinePK(patient)
    model.circulation = circulation
    model.state.c1 = 10.0
    matrix, _ = model.get_ss_matrices()
    expected = expm(matrix) @ model.state_vector()
    _infuse(model, 60, 0.0)
    assert model.state_vector() == pytest.approx(expected, rel=0.02, abs=0.001)


@pytest.mark.invariant
@pytest.mark.parametrize("model_type", [EpinephrinePK, RemifentanilPKEleveld, SuccinylcholinePK, KetaminePK])
def test_bolus_pk_with_reduced_volume_and_large_steps(patient, model_type):
    model = model_type(patient)
    model.update_hemodynamics(0.2, 0.5)
    model.state.c1 = 10.0
    matrix, _ = model.get_ss_matrices()
    expected = expm(matrix * 0.5) @ model.state_vector()
    model.step(30.0, 0.0)
    assert model.state_vector() == pytest.approx(expected, rel=0.05, abs=0.01)


@pytest.mark.clinical
def test_eleveld_reference_adult_and_opioid_covariate_match_publication():
    """Eleveld 2018 reference male with and without concomitant opioids."""
    patient = Patient(age=35, weight=70, height=170, sex="male")
    no_opioid = PropofolPKEleveld(patient, concomitant_opioids=False)
    assert no_opioid.v1 == pytest.approx(6.283, abs=0.02)
    assert no_opioid.v2 == pytest.approx(25.501, abs=0.05)
    assert no_opioid.v3 == pytest.approx(272.817, abs=0.6)
    assert no_opioid.k10 * no_opioid.v1 == pytest.approx(1.790, abs=0.03)
    assert no_opioid.k12 * no_opioid.v1 == pytest.approx(1.831, abs=0.03)
    assert no_opioid.k13 * no_opioid.v1 == pytest.approx(1.109, abs=0.03)
    assert no_opioid.ke0 == pytest.approx(0.146, abs=0.002)

    with_opioid = PropofolPKEleveld(patient)
    assert with_opioid.v3 == pytest.approx(168.19, abs=0.05)
    assert with_opioid.cl1 == pytest.approx(1.6193, abs=0.001)
    assert with_opioid.cl3 == pytest.approx(0.7713, abs=0.002)
    assert with_opioid.v1 == no_opioid.v1 and with_opioid.v2 == no_opioid.v2
    assert with_opioid.ke0 == no_opioid.ke0


@pytest.mark.clinical
def test_propofol_half_time_is_context_sensitive(patient, measure_decay):
    """Hughes 1992: propofol CSHT is 10-40 min after 2 h and rises with duration."""
    model = PropofolPKEleveld(patient)
    rate = 10.0 * patient.weight / 3600.0
    _infuse(model, 2 * 3600, rate)
    two_hours = measure_decay(model, target_fraction=0.5, max_seconds=3600)
    _infuse(model, 2 * 3600, rate)
    four_hours = measure_decay(model, target_fraction=0.5, max_seconds=3600)
    assert 6 < two_hours < 45
    assert four_hours > two_hours


@pytest.mark.invariant
def test_decay_prediction_preserves_basal_input_and_reports_first_crossing(patient, measure_decay):
    model = MammillaryPK(v1=1.0, cl1=1.0, ke0=1.0, basal_input_rate=1.0 / 60.0)
    model.state.c1 = model.state.ce = 3.0
    initial = model.state_vector()
    # Ce(t) = 1 + 2(1 + t) exp(-t), with t in minutes. Ce reaches 1.5
    # after 161.56 seconds; basal input keeps it above 1 indefinitely.
    assert measure_decay(model, max_seconds=600) == 162.0 / 60.0
    assert measure_decay(model, target_fraction=0.25, max_seconds=600) == 10.0
    np.testing.assert_array_equal(model.state_vector(), initial)

    redist = MammillaryPK(v1=1.0, cl1=0.05, ke0=4.0, v2=10.0, cl2=0.2)
    redist.set_state_vector([0.0, 4.0, 1.0])
    # Ce drops below 0.5 at 12 s, then rises above 1 as peripheral drug returns.
    assert measure_decay(redist, max_seconds=120) == 12 / 60

    # Residual secondary effect-site mass still decays after plasma is empty.
    prop = PropofolPKEleveld(patient)
    prop.step(1.0, 0.0)
    prop.state.ce_resp = 1.0
    prop.step(1.0, 0.0)
    assert prop.state.c1 == 0.0
    assert 0.0 < prop.state.ce_resp < 1.0


@pytest.mark.clinical
def test_remifentanil_reference_pk_and_context_insensitive_offset(measure_decay):
    """Eleveld 2017 Table 3; Egan 1993 and Kapila 1995 report a 3-5 min offset."""
    model = RemifentanilPKEleveld(Patient(age=35, weight=70, height=170, sex="male"))
    assert (model.v1, model.v2, model.v3) == pytest.approx((5.81, 8.82, 5.03))
    assert (model.cl1, model.cl2, model.cl3) == pytest.approx((2.58, 1.72, 0.124))
    assert model.ke0 == pytest.approx(1.09)
    rate = 0.1 * 70 / 60.0
    _infuse(model, 15 * 60, rate)
    short = measure_decay(model, max_seconds=1200)
    _infuse(model, (240 - 15) * 60, rate)
    long = measure_decay(model, max_seconds=1200)
    assert model.state.c1 == pytest.approx(7.0 / 2.58, rel=0.01)
    assert 2.0 < short < 6.0 and 2.0 < long < 6.0
    assert long == pytest.approx(short, abs=2.0)


@pytest.mark.clinical
@pytest.mark.invariant
def test_reciprocal_propofol_midazolam_pk_preserves_mass_and_reverses(patient):
    """Vuyk 2009 and Lichtenbelt 2010: reciprocal propofol-midazolam PK covariates reduce
    clearances and midazolam V1 (bounded at studied levels), conserve drug mass across
    volume shifts, and reverse when concentrations return to zero.
    """
    prop, mid = PropofolPKEleveld(patient), MidazolamPK(patient)
    prop_cl = (prop.cl1, prop.cl2, prop.cl3)
    mid_cl = (mid.cl1, mid.cl2)
    mid.state.c1, mid.state.c2, mid.state.c3 = 100.0, 40.0, 10.0
    mid_mass = mid.v1 * mid.state.c1 + mid.v2 * mid.state.c2 + mid.v3 * mid.state.c3
    prop.update_midazolam(225.0)
    mid.update_propofol(1.2)
    assert 0.70 * prop_cl[0] < prop.elimination_clearance < 0.90 * prop_cl[0]
    assert 0.40 * prop_cl[1] < prop.cl2 < 0.65 * prop_cl[1]
    assert 0.60 * prop_cl[2] < prop.cl3 < 0.85 * prop_cl[2]
    assert 0.70 * mid_cl[0] < mid.elimination_clearance < 0.85 * mid_cl[0]
    assert 0.65 * mid_cl[1] < mid.cl2 < 0.85 * mid_cl[1]
    assert 0.50 < mid.v1 / mid.v1_base < 0.65
    mid_cl_at_cap = (mid.elimination_clearance, mid.cl2)
    mid.update_propofol(8.0)  # Higher concentrations retain the bounded covariate.
    assert (mid.elimination_clearance, mid.cl2) == pytest.approx(mid_cl_at_cap)
    mid.update_hemodynamics(0.6, 0.7, blood_volume_l=patient.estimate_blood_volume() / 1000.0)
    assert mid.v1 * mid.state.c1 + mid.v2 * mid.state.c2 + mid.v3 * mid.state.c3 == pytest.approx(mid_mass)
    mid.update_propofol(0.0)
    mid.update_hemodynamics(1.0, 1.0)
    prop.update_midazolam(0.0)
    assert mid.v1 == mid.v1_base and mid.state.c1 == pytest.approx(100.0)
    assert (mid.elimination_clearance, mid.cl2) == pytest.approx(mid_cl)
    assert (prop.elimination_clearance, prop.cl2, prop.cl3) == pytest.approx(prop_cl)


@pytest.mark.clinical
def test_hemorrhage_increases_anesthetic_exposure_and_resuscitation_restores_pk(patient):
    """Johnson 2001, 2003, 2004: swine-informed hemorrhagic shock PK covariates; crystalloid resuscitation restores clearance (propofol data in Johnson 2004, extended to remifentanil)."""
    for model_type in (PropofolPKEleveld, RemifentanilPKEleveld):
        normal, shock = model_type(patient), model_type(patient)
        shock.update_hemodynamics(0.5, 0.4, blood_volume_l=patient.estimate_blood_volume() / 1000.0)
        normal_cl = (normal.cl1, normal.cl2, normal.cl3)
        if model_type is RemifentanilPKEleveld:
            assert (shock.cl2, shock.cl3, shock.ke0) == (normal.cl2, normal.cl3, normal.ke0)
        _infuse(normal, 600, 1.0)
        _infuse(shock, 600, 1.0)
        assert shock.state.c1 > 1.4 * normal.state.c1
        shock.update_hemodynamics(1.0, 1.0, blood_volume_l=patient.estimate_blood_volume() / 1000.0)
        assert (shock.cl1, shock.cl2, shock.cl3) == pytest.approx(normal_cl)
        _infuse(normal, 3600, 1.0)
        _infuse(shock, 3600, 1.0)
        assert shock.state.c1 == pytest.approx(normal.state.c1, rel=0.08)


def test_organ_impairment_scales_pk():
    """Organ impairment affects each drug's distribution and elimination routes."""
    normal = Patient(age=40, weight=70, height=170, sex="male")
    renal = Patient(age=40, weight=70, height=170, sex="male", renal_function=0.4)
    cirrhosis = Patient(age=40, weight=70, height=170, sex="male", hepatic_function=0.5)
    both = Patient(
        age=40, weight=70, height=170, sex="male", renal_function=0.4, hepatic_function=0.5
    )

    assert PropofolPKEleveld(both).v1 > PropofolPKEleveld(normal).v1 * 1.5
    assert PropofolPKEleveld(renal).k10 == pytest.approx(PropofolPKEleveld(normal).k10)
    roc_norm, roc_cirr, roc_both = RocuroniumPK(normal), RocuroniumPK(cirrhosis), RocuroniumPK(both)
    assert roc_cirr.v1 > roc_norm.v1 * 1.10
    assert roc_cirr.v2 > roc_norm.v2 * 1.25
    assert roc_both.v1 > roc_norm.v1 * 1.3
    assert roc_both.k10 < roc_norm.k10 * 0.7

    # Renal impairment reduces clearance in proportion to renal elimination share, and
    # low renal perfusion acts only on the renal clearance remaining after impairment.
    renal_ratios = {}
    for model_type in (MilrinonePK, GlycopyrrolatePK, AtropinePK, RocuroniumPK):
        normal_model, renal_model = model_type(normal), model_type(renal)
        normal_cl0, renal_cl0 = normal_model.cl1, renal_model.cl1
        assert renal_cl0 < normal_cl0
        renal_ratios[model_type] = renal_cl0 / normal_cl0
        normal_model.update_hemodynamics(1.0, 1.0, renal_perfusion=0.5)
        renal_model.update_hemodynamics(1.0, 1.0, renal_perfusion=0.5)
        assert renal_model.cl1 < renal_cl0
        assert (renal_cl0 - renal_model.cl1) / renal_cl0 < (normal_cl0 - normal_model.cl1) / normal_cl0
    assert (
        renal_ratios[MilrinonePK]
        < renal_ratios[GlycopyrrolatePK]
        < renal_ratios[AtropinePK]
        < renal_ratios[RocuroniumPK]
        < 1.0
    )

    impaired = Patient(age=80, weight=50, height=165, sex="male", renal_function=0.4, hepatic_function=0.5)
    obese = Patient(age=40, weight=150, height=170, sex="male")
    m_norm, m_obese = MorphinePK(normal), MorphinePK(obese)
    assert 1.25 < m_obese.v1 / m_norm.v1 < 1.55
    assert m_obese.v2 / m_norm.v2 == pytest.approx(m_obese.v1 / m_norm.v1)
    assert m_obese.cl2 / m_norm.cl2 == pytest.approx((m_obese.v1 / m_norm.v1) ** 0.75)
    assert MorphinePK(impaired).v1 < m_norm.v1 and MorphinePK(impaired).cl1 < 0.55 * m_norm.cl1
    assert HydromorphonePK(impaired).v1 < HydromorphonePK(normal).v1
    assert HydromorphonePK(impaired).cl1 < 0.55 * HydromorphonePK(normal).cl1
    assert MorphinePK(renal).cl1 / m_norm.cl1 < HydromorphonePK(renal).cl1 / HydromorphonePK(normal).cl1
    assert FentanylPK(impaired).cl1 < FentanylPK(normal).cl1
    assert FentanylPK(normal).v1 < FentanylPK(obese).v1 < 1.9 * FentanylPK(normal).v1
    assert RocuroniumPK(impaired).cl1 < 0.65 * RocuroniumPK(normal).cl1

    f_lean = FentanylPK(Patient(age=40, weight=68.5, height=170.0, sex="female"))
    f_obese = FentanylPK(Patient(age=40, weight=117.3, height=165.0, sex="female"))
    assert 1.32 < f_obese.cl1 / f_lean.cl1 < 1.48


@pytest.mark.clinical
def test_lidocaine_disposition_in_cirrhosis_renal_failure_and_heart_failure(engine_factory, advance_time):
    """Stenson 1971 and Thomson 1973: cirrhosis expands lidocaine Vdss ~1.75x
    while reducing plasma clearance ~40% and prolonging elimination; severe renal
    impairment leaves Vdss and clearance unchanged; low cardiac output raises
    arterial concentrations during constant infusion in proportion to reduced flow.
    """
    normal = Patient(age=52, weight=70.0, height=172.0, sex="male")
    cirrhosis = Patient(age=52, weight=70.0, height=172.0, sex="male", hepatic_function=0.5)
    renal = Patient(
        age=52, weight=70.0, height=172.0, sex="male",
        renal_function=0.4, creatinine_clearance_ml_min=10.0,
    )
    pk_norm, pk_cirr, pk_renal = LidocainePK(normal), LidocainePK(cirrhosis), LidocainePK(renal)
    vdss_norm = pk_norm.v1 + pk_norm.v2 + pk_norm.v3
    vdss_cirr = pk_cirr.v1 + pk_cirr.v2 + pk_cirr.v3
    vdss_renal = pk_renal.v1 + pk_renal.v2 + pk_renal.v3

    assert 1.12 <= pk_cirr.v1 / pk_norm.v1 <= 1.20
    assert 1.70 <= vdss_cirr / vdss_norm <= 1.80
    assert 0.50 <= pk_cirr.cl1 / pk_norm.cl1 <= 0.65
    assert vdss_renal == pytest.approx(vdss_norm) and pk_renal.cl1 == pytest.approx(pk_norm.cl1)

    for pk in (pk_norm, pk_cirr):
        pk.state.c1 = 50.0 / pk.v1
    c30_norm = c30_cirr = 0.0
    for minute in range(1, 241):
        pk_norm.step(60.0, 0.0)
        pk_cirr.step(60.0, 0.0)
        if minute == 30:
            c30_norm, c30_cirr = pk_norm.state.c1, pk_cirr.state.c1
    assert c30_cirr < c30_norm  # Larger distribution space lowers early post-bolus levels.
    assert pk_cirr.state.c1 > pk_norm.state.c1  # Slower elimination crosses above normal later.
    assert (pk_cirr.state.c1 / c30_cirr) > 2.0 * (pk_norm.state.c1 / c30_norm)

    # Stenson 1971: 50 mg bolus + 40 mcg/kg/min (2.4 mg/kg/h) for 100 min;
    # whole-blood levels (~0.8x plasma base) were 1.5 vs 2.4 mcg/mL at CI 3.3 vs 1.9 L/min/m^2.
    pk_ci_norm = LidocainePK(normal)
    pk_ci_low = LidocainePK(normal)
    pk_ci_norm.update_hemodynamics(1.0, 3.3 / 3.0)
    pk_ci_low.update_hemodynamics(1.0, 1.9 / 3.0)
    for pk in (pk_ci_norm, pk_ci_low):
        pk.step(60.0, 50.0 / 60.0)
        for _ in range(99):
            pk.step(60.0, 0.04 * 70.0 / 60.0)
    blood_norm = 0.8 * pk_ci_norm.state.c1
    blood_low = 0.8 * pk_ci_low.state.c1
    assert 1.3 <= blood_norm <= 1.9 and 2.0 <= blood_low <= 2.8
    assert blood_low / blood_norm > 1.35

    hf = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=58, weight=70.0, height=172.0, sex="male", heart_failure="hfref",
    )
    ctrl = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=58, weight=70.0, height=172.0, sex="male",
    )
    for eng in (ctrl, hf):
        eng.give_drug_bolus("lidocaine", 50.0)
        eng.set_drug_rate("lidocaine", 2.4)
        advance_time(eng, 1.0, dt=1.0, monitors=False)
        for _ in range(100):
            eng.pk["lidocaine"].step(60.0, eng.infusion_rates["lidocaine"])
    assert hf.pk["lidocaine"].state.c1 > 1.22 * ctrl.pk["lidocaine"].state.c1


@pytest.mark.clinical
def test_measured_creatinine_clearance_separates_reversal_from_complex_elimination():
    """Kleijn 2011: renal impairment prolongs complex retention, with rapid reversal.

    Compare equal-age adults at measured CrCl 10 and 119 mL/min, keeping the
    other organ-function factors equal to isolate the published CrCl covariates.
    """
    outcomes = {}
    for clearance in (10.0, 119.0):
        patient = Patient(age=43, weight=70, creatinine_clearance_ml_min=clearance)
        roc = RocuroniumPK(patient)
        pd = TOFModel(patient)
        roc.state.c1 = 42.0 / roc.v1
        reversal_s = None
        for second in range(1, 7201):
            roc.step(1.0, 0.0)
            tof = pd.step_recovery(1.0, roc)
            if second == 1800:
                assert tof < 10.0
                total_before = roc.state.c1 + pd.bound_rocuronium(roc.v1)
                pd.give_sugammadex(280.0)
                roc.step(0.01, 0.0)
                pd.step_recovery(0.01, roc)
                assert roc.state.c1 + pd.bound_rocuronium(roc.v1) == pytest.approx(total_before, rel=0.02)
            elif second > 1800 and reversal_s is None and tof >= 90.0:
                reversal_s = second - 1800
        assert reversal_s is not None and 20 < reversal_s < 180
        complex_ = pd.complex
        bound_amount = complex_.state.c1 * complex_.v1 + complex_.state.c2 * complex_.v2
        outcomes[clearance] = roc.v1, complex_.elimination_clearance, bound_amount, reversal_s
    assert outcomes[10.0][0] > outcomes[119.0][0]  # Rocuronium central distribution volume.
    assert outcomes[10.0][1] < 0.1 * outcomes[119.0][1]
    assert outcomes[10.0][2] > 1.5 * outcomes[119.0][2]
    assert abs(outcomes[10.0][3] - outcomes[119.0][3]) < 30

    # Kleijn 2011: complex clears ~1/3 as fast as free rocuronium, raising total plasma rocuronium.
    totals, free = [], []
    for sug_mg_kg in (0.0, 4.0):
        pt = Patient()
        roc = RocuroniumPK(pt)
        pd = TOFModel(pt)
        roc.state.c1 = 0.6 * pt.weight / roc.v1
        for _ in range(180):
            roc.step(1.0, 0.0)
            pd.step_recovery(1.0, roc)
        pd.give_sugammadex(sug_mg_kg * pt.weight)
        for _ in range(1800):
            roc.step(1.0, 0.0)
            pd.step_recovery(1.0, roc)
        totals.append(roc.state.c1 + pd.bound_rocuronium(roc.v1))
        free.append(roc.state.c1)
    assert totals[1] > 1.4 * totals[0]
    assert free[1] < 0.5 * free[0]


@pytest.mark.invariant
@pytest.mark.parametrize("volume_ratio", [0.5, 1.5])
def test_hemodynamic_rescaling_conserves_drug_mass(awake_engine, volume_ratio):
    """Changing effective V1 must not act as an unlogged drug dose or loss."""
    for spec in DRUG_REGISTRY:
        pk = awake_engine.pk[spec.key]
        pk.state.c1, pk.state.c2, pk.state.c3, pk.state.ce = 4.0, 2.0, 1.0, 3.0
        original_v1 = pk.v1
        original_mass = pk.v1 * 4.0 + pk.v2 * 2.0 + pk.v3
        pk.update_hemodynamics(volume_ratio, 0.7)
        assert pk.v1 * pk.state.c1 + pk.v2 * pk.state.c2 + pk.v3 * pk.state.c3 == pytest.approx(original_mass)
        assert pk.state.c1 == pytest.approx(4.0 * original_v1 / pk.v1)
        assert (pk.state.c2, pk.state.c3, pk.state.ce) == (2.0, 1.0, 3.0)

        # A clearance-only change and repeated volume update cannot rescale twice.
        cp = pk.state.c1
        pk.update_hemodynamics(volume_ratio, 1.2)
        assert pk.state.c1 == cp
        pk.update_hemodynamics(1.0, 1.0)
        assert pk.state.c1 == pytest.approx(4.0)


@pytest.mark.invariant
def test_shed_blood_removes_drug_without_instantaneous_concentration_rise(awake_engine):
    engine = awake_engine
    models = (engine.pk["propofol"], engine.pk["roc"], engine.tof_pd.sugammadex, engine.tof_pd.complex)
    for model in models:
        model.state.c1, model.state.c2, model.state.ce = 4.0, 2.0, 3.0
    masses = [model.v1 * model.state.c1 for model in models]
    engine.hemo.add_volume(-2000)
    update_pk_covariates(engine, engine.state.co)
    for model, mass in zip(models, masses, strict=True):
        assert model.state.c1 == pytest.approx(4.0)
        assert model.v1 * model.state.c1 < mass
        assert model.state.c2 == 2.0 and model.state.ce == 3.0
    update_pk_covariates(engine, engine.state.co)
    for model in models:
        assert model.state.c1 == pytest.approx(4.0)
    engine.hemo.add_volume(2000)
    update_pk_covariates(engine, engine.state.co)
    for model, mass in zip(models, masses, strict=True):
        assert model.state.c1 < 4.0
        assert model.v1 * model.state.c1 < mass


@pytest.mark.clinical
def test_rocuronium_spontaneous_recovery_slows_with_age(patient_factory):
    """Kleijn 2011: after 0.6 mg/kg under propofol, TOF ratio 0.9 at about 40-80 min.
    Clearance is 25% lower over 65 years (Varrique 2016), so recovery is later.
    """
    recovery = {}
    for age in (30, 70):
        tof = _tof_trace(patient_factory(age=age), 0.6, 9000)
        block = _first_second(tof, lambda x: x < 5.0)
        assert block is not None and block < 180
        recovery[age] = _first_second(tof, lambda x: x >= 90.0, start=block)
    assert 40 * 60 < recovery[30] < 80 * 60
    assert recovery[70] > recovery[30] + 10 * 60

    # Meyhoff 2009: in morbid obesity (IBW cohort median 132 kg, 173 cm, age 37),
    # 0.6 mg/kg IBW (42 mg, median TOF 0.9 at 63 min, range 43-107) recovers
    # meaningfully faster than 0.6 mg/kg IBW + 40% excess (56 mg, median 76 min).
    obese_pt = patient_factory(age=37, weight=132.0, height=173.0, sex="female")
    ibw_trace = _tof_trace(obese_pt, 42.0 / 132.0, 6000)
    cbw40_trace = _tof_trace(obese_pt, 56.0 / 132.0, 6000)
    ibw_rec = _first_second(ibw_trace, lambda x: x >= 90.0, start=180)
    cbw40_rec = _first_second(cbw40_trace, lambda x: x >= 90.0, start=180)
    assert ibw_rec is not None and cbw40_rec is not None
    assert 45 * 60 < ibw_rec < 68 * 60
    assert cbw40_rec > ibw_rec + 10 * 60


def _replay_rocuronium_recovery(
    pt: Patient, dose: float, *, mac_sevo: float = 0.0, mac_n2o: float = 0.0, temp_c: float = 37.0,
):
    roc = RocuroniumPK(pt)
    pd = TOFModel(pt)
    roc.update_hemodynamics(1.0, 1.0, 1.0, temp_c=temp_c)
    pd.update_hemodynamics(1.0, 1.0, 1.0, temp_c=temp_c)
    roc.state.c1 += dose * pt.weight / roc.v1
    out: dict[str, float | None] = {
        k: None for k in ("ptc1", "t1", "t2", "t3", "t4", "t25", "t90", "f80", "f90")
    }
    carroll_on: dict[float, float] = {}
    carroll_rec: dict[float, float] = {}
    carroll_cnt_rec: dict[float, int] = {}
    t1_at_tof58: float | None = None
    prev_t1 = 1.0
    past_peak = False

    nmb_tof = NeuromuscularMonitor()
    nmb_ptc = NeuromuscularMonitor()
    nmb_ptc.set_mode("ptc", 0.0)
    for step_idx in range(1, 3601):  # 180 min at 3 s steps
        roc.step(3.0, 0.0)
        tof_pct = pd.step_recovery(3.0, roc, mac_sevo=mac_sevo, mac_n2o=mac_n2o)
        t_min = (step_idx * 3.0) / 60.0
        tof_f = tof_pct / 100.0
        t1_f = 1.0 - pd.twitch_block(pd.ce_t1, mac_sevo, mac_n2o)
        if t1_f > prev_t1 + 1e-6 and t_min > 1.5:
            past_peak = True
        prev_t1 = t1_f
        nmb_tof._started = 0.0
        nmb_tof._responses = []
        nmb_tof.step(2.0, t1_f, tof_f)
        assert nmb_tof.reading is not None
        cnt = nmb_tof.reading.count
        if not past_peak:
            for lvl in (0.75, 0.50, 0.25):
                if lvl not in carroll_on and t1_f <= lvl:
                    carroll_on[lvl] = tof_pct
            continue
        dbr = pd.ce_t1 / max(1e-6, pd._t1_ec50(mac_sevo, mac_n2o))
        nmb_ptc._started = 0.0
        nmb_ptc._responses = []
        nmb_ptc.step(2.0, t1_f, tof_f, deep_block_ratio=dbr)
        assert nmb_ptc.reading is not None
        ptc = nmb_ptc.reading.count
        if out["ptc1"] is None and ptc >= 1:
            out["ptc1"] = t_min
        for lvl in (0.25, 0.50, 0.75, 0.90):
            if lvl not in carroll_rec and t1_f >= lvl:
                carroll_rec[lvl] = tof_pct
                carroll_cnt_rec[lvl] = cnt
        if t1_at_tof58 is None and tof_f >= 0.58:
            t1_at_tof58 = t1_f * 100.0
        if out["t1"] is None and cnt >= 1:
            out["t1"] = t_min
        if out["t2"] is None and cnt >= 2:
            out["t2"] = t_min
        if out["t3"] is None and cnt >= 3:
            out["t3"] = t_min
        if out["t4"] is None and cnt >= 4:
            out["t4"] = t_min
        if out["t25"] is None and t1_f >= 0.25:
            out["t25"] = t_min
        if out["t90"] is None and t1_f >= 0.90:
            out["t90"] = t_min
        if out["f80"] is None and tof_f >= 0.80:
            out["f80"] = t_min
        if out["f90"] is None and tof_f >= 0.90:
            out["f90"] = t_min
            break
    return out, carroll_on, carroll_rec, carroll_cnt_rec, t1_at_tof58


@pytest.mark.clinical
def test_carroll_1998_rocuronium_onset_vs_recovery_fade_hysteresis():
    """Carroll 1998 Tables 2-3 (0.6 mg/kg, 66% N2O, MMG): less fade on onset (TOF 73% at T1 50%)
    than recovery (median 0 [0-22], 25 [0-42], 45 [14-64], 58 [22-86]% at T1 25/50/75/90%)."""
    car_out, car_on, car_rec, car_cnt, t1_at_58 = _replay_rocuronium_recovery(
        Patient(age=31.0, weight=73.0, height=173.0, sex="male"), 0.6, mac_n2o=0.63,
    )
    assert car_on[0.50] > car_rec[0.50] + 25.0  # Faster postsynaptic T1 equilibration -> onset hysteresis
    assert car_cnt[0.25] < 4  # T4 still undetectable at T1 25% (median displayed TOF 0%)
    assert 5.0 <= car_rec[0.50] <= 42.0
    assert 20.0 <= car_rec[0.75] <= 64.0
    assert 40.0 <= car_rec[0.90] <= 80.0
    assert t1_at_58 is not None and 80.0 <= t1_at_58 <= 95.0
    assert car_out["t25"] is not None and 25.0 <= car_out["t25"] <= 42.0


@pytest.mark.clinical
def test_kim_2012_and_schmartz_2021_rocuronium_tiva_twitch_return_and_age():
    """Kim 2012a Table 2 (TIVA T1-T4 return: 22.4/26.4/29.4/32.1 min) and Schmartz 2021 Table 2
    (TIVA T4 return slows from young median 36 min to >=80 yr median 52 min)."""
    kim, *_ = _replay_rocuronium_recovery(Patient(age=41.7, weight=60.0, height=161.0, sex="female"), 0.6)
    assert kim["t1"] is not None and 18.0 <= kim["t1"] <= 27.0
    assert kim["t2"] is not None and 22.0 <= kim["t2"] <= 32.0
    assert kim["t3"] is not None and 25.0 <= kim["t3"] <= 36.0
    assert kim["t4"] is not None and 28.0 <= kim["t4"] <= 39.0
    assert kim["t1"] < kim["t2"] < kim["t3"] < kim["t4"]

    sch_y, *_ = _replay_rocuronium_recovery(Patient(age=39.0, weight=69.6, height=172.0, sex="male"), 0.6)
    sch_e, *_ = _replay_rocuronium_recovery(Patient(age=85.0, weight=70.5, height=168.0, sex="male"), 0.6)
    assert sch_y["t4"] is not None and sch_e["t4"] is not None
    assert 30.0 <= sch_y["t4"] <= 42.0 and sch_e["t4"] > sch_y["t4"] + 5.0


@pytest.mark.clinical
def test_jeong_2003_lowry_1998_and_sahin_2019_rocuronium_sevoflurane_recovery():
    """Jeong 2003 Table 2 (PTC1 and T1 under propofol vs sevoflurane), Lowry 1998 Table 3
    (T1 90% precedes TOF 0.80 under propofol and sevoflurane), and Şahin 2019 Table 2
    (sevoflurane T1/T2 at 36 C)."""
    jeong_p, *_ = _replay_rocuronium_recovery(
        Patient(age=41.6, weight=57.0, height=155.9, sex="female"), 0.6, mac_n2o=0.48,
    )
    jeong_s, *_ = _replay_rocuronium_recovery(
        Patient(age=38.6, weight=60.3, height=160.3, sex="female"), 0.6, mac_sevo=1.0, mac_n2o=0.48,
    )
    assert jeong_p["ptc1"] is not None and 8.0 <= jeong_p["ptc1"] <= 18.0
    assert jeong_s["ptc1"] is not None and 12.0 <= jeong_s["ptc1"] <= 23.0
    assert jeong_p["t1"] is not None and 19.0 <= jeong_p["t1"] <= 30.0
    assert jeong_s["t1"] is not None and 25.0 <= jeong_s["t1"] <= 42.0
    assert jeong_s["ptc1"] > jeong_p["ptc1"] + 2.0
    assert (jeong_s["t1"] - jeong_s["ptc1"]) > (jeong_p["t1"] - jeong_p["ptc1"])
    assert jeong_s["t1"] > jeong_p["t1"] + 3.0

    lowry_p, *_ = _replay_rocuronium_recovery(
        Patient(age=36.0, weight=87.0, height=179.0, sex="male"), 0.6, mac_n2o=0.63,
    )
    lowry_s, *_ = _replay_rocuronium_recovery(
        Patient(age=32.0, weight=72.0, height=173.0, sex="male"), 0.6, mac_sevo=0.95, mac_n2o=0.63,
    )
    assert lowry_p["t25"] is not None and 28.0 <= lowry_p["t25"] <= 42.0
    assert lowry_p["t90"] is not None and lowry_p["f80"] is not None and lowry_p["t90"] < lowry_p["f80"]
    assert lowry_s["t25"] is not None and 35.0 <= lowry_s["t25"] <= 55.0
    assert lowry_s["t90"] is not None and lowry_s["f80"] is not None and lowry_s["t90"] < lowry_s["f80"]

    sahin, *_ = _replay_rocuronium_recovery(
        Patient(age=58.6, weight=73.0, height=167.0, sex="male"), 0.6, mac_sevo=1.15, temp_c=36.0,
    )
    assert sahin["t1"] is not None and 28.0 <= sahin["t1"] <= 48.0
    assert sahin["t2"] is not None and 36.0 <= sahin["t2"] <= 60.0


@pytest.mark.clinical
def test_lee_2016_rocuronium_dose_response_under_tiva_and_sevoflurane():
    """Lee 2016a Table 4: dose-specific TOF 0.90 under TIVA (42.7/74.8/118.4 min) and
    sevoflurane (66.5/110.2/144.4 min) across 0.3, 0.6, and 0.9 mg/kg."""
    pt_lee = Patient(age=55.0, weight=60.0, height=161.0, sex="female")
    tiva_f90 = [_replay_rocuronium_recovery(pt_lee, d)[0]["f90"] for d in (0.3, 0.6, 0.9)]
    sevo_f90 = [_replay_rocuronium_recovery(pt_lee, d, mac_sevo=1.15)[0]["f90"] for d in (0.3, 0.6, 0.9)]
    assert all(x is not None for x in tiva_f90 + sevo_f90)
    assert tiva_f90[0] < tiva_f90[1] < tiva_f90[2]
    assert sevo_f90[0] < sevo_f90[1] < sevo_f90[2]
    assert 30.0 <= tiva_f90[0] <= 55.0 and 58.0 <= tiva_f90[1] <= 90.0 and 88.0 <= tiva_f90[2] <= 135.0
    assert 50.0 <= sevo_f90[0] <= 85.0 and 85.0 <= sevo_f90[1] <= 135.0 and 115.0 <= sevo_f90[2] <= 165.0


@pytest.mark.clinical
def test_nicardipine_potentiates_rocuronium_while_preserving_neostigmine_reversal(
    engine_factory, advance_time,
):
    """Human vecuronium potentiation in Kawabata 1994 (extended to rocuronium) and
    20 mcg/kg nicardipine rocuronium onset acceleration in Lee 2016b: IV nicardipine
    accelerates rocuronium T1 block onset while leaving neostigmine reversal effective."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    ctrl = copy.deepcopy(base)
    nic = copy.deepcopy(base)
    nic.give_drug_bolus("nicardipine", 1.4)
    nic.set_drug_rate("nicardipine", 8.4)
    advance_time(ctrl, 120.0, dt=1.0, monitors=False)
    advance_time(nic, 120.0, dt=1.0, monitors=False)

    ctrl.give_drug_bolus("roc", 42.0)
    nic.give_drug_bolus("roc", 42.0)
    t_ctrl = t_nic = None
    for sec in range(1, 241):
        advance_time(ctrl, 1.0, dt=1.0, monitors=False)
        advance_time(nic, 1.0, dt=1.0, monitors=False)
        if t_ctrl is None and ctrl.state.twitch <= 10.0:
            t_ctrl = sec
        if t_nic is None and nic.state.twitch <= 10.0:
            t_nic = sec
    assert t_ctrl is not None and t_nic is not None
    assert t_nic < t_ctrl - 6
    assert nic.tof_pd.potentiation_factor() < 0.88

    # Neostigmine still raises TOF recovery under nicardipine (Kawabata 1994 Table 4).
    nic_mod = copy.deepcopy(nic)
    nic_mod.tof_pd.ce = 1.05
    tof_pre = nic_mod.tof_pd.compute_tof_from_ce(1.05, neostigmine_ce=0.0)
    tof_rev = nic_mod.tof_pd.compute_tof_from_ce(1.05, neostigmine_ce=40.0)
    assert tof_rev > tof_pre + 40.0


@pytest.mark.clinical
@pytest.mark.parametrize(
    ("roc_mg_kg", "given_at_s", "sugammadex_mg_kg", "max_reversal_s"),
    [
        (0.6, 1800, 2.0, 204),  # Moderate block: observed median 1.7 min, range 0.9-3.4
        (0.6, 900, 4.0, 180),  # Deep block: predicted median 1.5 min
    ],
)
def test_sugammadex_reversal_time(patient, roc_mg_kg, given_at_s, sugammadex_mg_kg, max_reversal_s):
    """Time to TOF ratio 0.9 after sugammadex (Kleijn 2011, Tables 5 and 6)."""
    roc = RocuroniumPK(patient)
    pd = TOFModel(patient)
    roc.state.c1 += roc_mg_kg * patient.weight / roc.v1
    for _ in range(given_at_s):
        roc.step(1.0, 0.0)
        tof = pd.step_recovery(1.0, roc)
    assert tof < 10.0

    pd.give_sugammadex(sugammadex_mg_kg * patient.weight)
    recovered = None
    for elapsed in range(max_reversal_s + 1):
        if tof >= 90.0:
            recovered = elapsed
            break
        roc.step(1.0, 0.0)
        tof = pd.step_recovery(1.0, roc)
    assert recovered is not None
    assert 20 <= recovered <= max_reversal_s


class TestNeuromuscularEffectSite:
    """Free rocuronium drives the adductor pollicis and the central muscles."""

    def test_sugammadex_restores_spontaneous_breathing(self, anesthetized_engine, advance_time):
        engine = anesthetized_engine
        engine.give_drug_bolus("roc", 0.6 * engine.patient.weight)
        advance_time(engine, 600.0, dt=5.0, monitors=False)
        engine.set_drug_rate("propofol", 0.0)
        engine.set_drug_rate("remi", 0.0)
        advance_time(engine, 600.0, dt=5.0, monitors=False)
        assert engine.state.tof < 5.0
        assert engine.resp.state.muscle_factor < 0.5

        engine.give_drug_bolus("sugammadex", 4.0 * engine.patient.weight)
        advance_time(engine, 180.0, dt=5.0, monitors=False)
        assert engine.state.tof > 90.0
        assert engine.resp.state.muscle_factor > 0.95
        assert engine.state.roc_cp > engine.pk["roc"].state.c1
        engine.set_vent_power(False)
        advance_time(engine, 180.0, dt=5.0, monitors=False)
        assert engine.resp.state.mv > 3.0
        assert engine.state.mv > 3.0
        assert engine.state.etco2_signal_valid

    @pytest.mark.clinical
    def test_diaphragm_recovers_before_adductor_pollicis(self, anesthetized_engine, advance_time):
        """The diaphragm needs about 1.8x the adductor concentration (Cantineau 1994a)."""
        engine = anesthetized_engine
        engine.give_drug_bolus("roc", 0.6 * engine.patient.weight)
        advance_time(engine, 120.0, dt=2.0, monitors=False)
        tof_when_breathing_recovers = None
        for _ in range(3000):
            advance_time(engine, 2.0, dt=2.0, monitors=False)
            if engine.resp.state.muscle_factor > 0.5:
                tof_when_breathing_recovers = engine.state.tof
                break
        assert tof_when_breathing_recovers is not None
        assert tof_when_breathing_recovers < 25.0

        for ce_central in (0.6, 1.8):
            engine.tof_pd.ce_central = ce_central
            strengths = []
            for mac in (0.0, 0.5, 1.0):
                engine.state.mac_sevo = mac
                strengths.append(central_muscle_strength(engine))
            assert strengths[0] > strengths[1] > strengths[2]

    @pytest.mark.invariant
    def test_sugammadex_extreme_weight_v1_and_zero_circulation_decay(self):
        """Sugammadex V1 stays bounded at extreme body weight, and zero circulation halts TOF decay."""
        assert (
            TOFModel(Patient(weight=200.0, height=190.0)).sugammadex.v1
            >= TOFModel(Patient(weight=150.0, height=190.0)).sugammadex.v1 * 0.95
        )
        roc_zero = RocuroniumPK(Patient())
        tof_zero = TOFModel(Patient())
        roc_zero.state.c1 = 5.0
        roc_zero.circulation = 0.0
        tof_zero.ce = 3.0
        roc_zero.step(60.0, 0.0)
        tof_zero.step_recovery(60.0, roc_zero)
        assert roc_zero.state.c1 == pytest.approx(5.0)
        assert tof_zero.ce == pytest.approx(3.0)


@pytest.mark.clinical
def test_obesity_lean_pk_scaling_prevents_200kg_underdosing_and_extreme_clearances(engine_factory, advance_time):
    """Lean-weight scaling (Ingrande and Lemmens 2010) prevents 200 kg supraphysiologic clearances and induction failure."""
    p70 = Patient(age=40, weight=70, height=175, sex="male")
    p200 = Patient(age=40, weight=200, height=185, sex="male")
    assert EtomidatePK(p70).cl1 < EtomidatePK(p200).cl1 < 2.8
    assert LabetalolPK(p70).cl1 < LabetalolPK(p200).cl1 < 2.3
    assert KetaminePK(p70).cl1 < KetaminePK(p200).cl1 < 2.4
    assert AtropinePK(p70).v1 < AtropinePK(p200).v1 < 1.9 * AtropinePK(p70).v1

    eto = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=40, weight=200, height=185, sex="male",
    )
    eto.give_drug_bolus("etomidate", 25.0)
    max_loc = 0.0
    for _ in range(180):
        advance_time(eto, 1.0, dt=1.0, monitors=False)
        max_loc = max(max_loc, eto.state.loc)
    assert max_loc > 0.80

    atr = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=40, weight=200, height=185, sex="male", baseline_hr=50.0,
    )
    hr0 = atr.state.hr
    atr.give_drug_bolus("atropine", 1.0)
    peak_hr = hr0
    for _ in range(240):
        advance_time(atr, 1.0, dt=1.0, monitors=False)
        peak_hr = max(peak_hr, atr.state.hr)
    assert peak_hr > hr0 + 10.0


@pytest.mark.clinical
def test_low_dose_sugammadex_produces_recurarization_rebound(patient):
    """Eleveld 2007: subtherapeutic 0.5 mg/kg sugammadex under deep rocuronium rebounds."""
    roc = RocuroniumPK(patient)
    pd = TOFModel(patient)
    roc.state.c1 += 0.9 * patient.weight / roc.v1
    for _ in range(252):
        roc.step(10.0, 0.0)
        tof = pd.step_recovery(10.0, roc)
    assert tof < 5.0

    pd.give_sugammadex(0.5 * patient.weight)
    peak_tof = 0.0
    min_after_tof = 100.0
    for step_idx in range(1, 361):
        roc.step(5.0, 0.0)
        tof = pd.step_recovery(5.0, roc)
        if step_idx <= 60:
            peak_tof = max(peak_tof, tof)
        else:
            min_after_tof = min(min_after_tof, tof)
    assert peak_tof > 50.0
    assert min_after_tof < peak_tof - 8.0


def test_esrd_accumulates_morphine_m6g_and_deepens_respiratory_depression(engine_factory, advance_time, measure_decay):
    """ESRD accumulates active morphine-6-glucuronide with longer CSHT and deeper late respiratory depression."""
    normal_renal = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    esrd = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, renal_function=0.05)
    normal_renal.give_drug_bolus("morphine", 20.0)
    esrd.give_drug_bolus("morphine", 20.0)
    # Advance morphine PK through 6 h so M6G accumulates in ESRD, then verify CSHT and full-engine respiration.
    norm_pk = normal_renal.pk["morphine"]
    esrd_pk = esrd.pk["morphine"]
    assert isinstance(norm_pk, MorphinePK) and isinstance(esrd_pk, MorphinePK)
    for _ in range(360):
        norm_pk.step(60.0, 0.0)
        esrd_pk.step(60.0, 0.0)
    assert esrd_pk.m6g_excess_ce > norm_pk.m6g_excess_ce + 8.0
    assert (
        measure_decay(esrd_pk, max_seconds=28800, step_s=5.0)
        > measure_decay(norm_pk, max_seconds=28800, step_s=5.0) + 30.0
    )
    advance_time(normal_renal, 600.0, dt=2.0, monitors=False)
    advance_time(esrd, 600.0, dt=2.0, monitors=False)
    assert esrd.state.pa_co2 > normal_renal.state.pa_co2 + 8.0
    assert esrd.state.sao2 < normal_renal.state.sao2 - 20.0


@pytest.mark.invariant
def test_morphine_m6g_kinetics_and_hemodynamic_scaling():
    """MorphinePK tracks M6G mass, sheds M6G with blood loss, rescales on V1 change, ignores non-finite steps, and slows ke0 in hypothermia."""
    mpk = MorphinePK(Patient())
    assert not mpk.has_mass()
    mpk._m6g_actual = 50.0
    mpk._m6g_normal = 20.0
    assert mpk.has_mass()
    mpk.remove_blood(1.0, 5.0)
    assert mpk._m6g_actual < 50.0 and mpk._m6g_normal < 20.0

    # Non-finite or non-positive step inputs leave morphine and M6G state unchanged.
    m_guard = MorphinePK(Patient())
    m_guard.state.c1 = 120.0
    m_guard._m6g_actual = 15.0
    for bad_dt, bad_rate in ((math.nan, 0.0), (1.0, math.inf), (0.0, 10.0), (-1.0, 10.0)):
        m_guard.step(bad_dt, bad_rate)
    assert m_guard.state.c1 == pytest.approx(120.0)
    assert m_guard._m6g_actual == pytest.approx(15.0)

    mpk2 = MorphinePK(Patient())
    mpk2._m6g_actual = 20.0
    mpk2._m6g_normal = 10.0
    v1_old = mpk2.v1
    mpk2.update_hemodynamics(0.5, 0.5, temp_c=32.0)
    assert mpk2._m6g_actual == pytest.approx(20.0 * v1_old / mpk2.v1, rel=1e-6)

    # Hypothermia slows M6G effect-site equilibration.
    warm_m = MorphinePK(Patient())
    cold_m = MorphinePK(Patient())
    warm_m.update_hemodynamics(1.0, 1.0, temp_c=37.0)
    cold_m.update_hemodynamics(1.0, 1.0, temp_c=32.0)
    warm_m._m6g_actual = cold_m._m6g_actual = 20.0
    for _ in range(60):
        warm_m.step(1.0, 0.0)
        cold_m.step(1.0, 0.0)
    assert cold_m._m6g_ce_actual < warm_m._m6g_ce_actual


@pytest.mark.clinical
def test_hypothermia_slows_rocuronium_onset(engine_factory, advance_time):
    """Hypothermia slows rocuronium onset (extrapolated from vecuronium in Caldwell 2000)."""
    onsets = []
    for temp in (37.0, 33.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
            start=True,
            baseline_temp=temp,
        )
        eng.give_drug_bolus("roc", 0.6 * eng.patient.weight)
        t95 = 300.0
        for step_idx in range(1, 301):
            eng.state.temp_c = temp
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            if eng.state.twitch < 5.0:
                t95 = float(step_idx)
                break
        onsets.append(t95)
    assert onsets[1] > onsets[0] + 15.0


@pytest.mark.clinical
def test_remifentanil_obese_deep_volume_stays_bounded():
    """Egan 1998 (n=12 obese 113 kg vs n=12 lean 64 kg): remifentanil distributes with lean mass;
    Eleveld V3 stays bounded rather than collapsing or diverging in severe obesity."""
    lean = RemifentanilPKEleveld(Patient(age=38.0, weight=64.0, height=170.0, sex="female"))
    obese = RemifentanilPKEleveld(Patient(age=38.0, weight=113.0, height=171.0, sex="female"))
    super_obese = RemifentanilPKEleveld(Patient(age=38.0, weight=195.0, height=182.0, sex="male"))
    extreme_obese = RemifentanilPKEleveld(Patient(weight=200.0, height=185.0))
    assert obese.v3 > 0.30 * lean.v3
    assert 1.0 < super_obese.v3 < 4.5
    assert 1.0 < extreme_obese.v3 < 4.5


@pytest.mark.clinical
def test_olofsen_bupivacaine_and_ropivacaine_age_scaling():
    """Olofsen 2008 Table 3 (levobupivacaine and ropivacaine, applied to bupivacaine): aging lowers CL and V3 while expanding V2."""
    p30 = Patient(age=30, weight=70, height=170, sex="male")
    p80 = Patient(age=80, weight=70, height=170, sex="male")
    for cls in (BupivacainePK, RopivacainePK):
        young = cls(p30)
        old = cls(p80)
        assert old.cl1 < young.cl1 * 0.88
        assert old.v2 > young.v2 * 1.30
        assert old.v3 < young.v3 * 0.88


def _measure_sux_t90(eng, *, neo_mg: float = 0.0, delay_s: float = 0.0) -> tuple[float, float, float]:
    from anasim.patient.pd.nmba import (
        succinylcholine_phase2_tof_fraction,
        succinylcholine_twitch_fraction,
    )

    neo_pk = eng.pk["neostigmine"]
    sux_pk = eng.pk["succinylcholine"]
    bche_at_sux = sux_pk.bche_activity
    if neo_mg > 0.0:
        eng.give_drug_bolus("neostigmine", neo_mg)
        for _ in range(int(delay_s // 5.0)):
            neo_pk.step(5.0, 0.0)
        rem = delay_s - 5.0 * int(delay_s // 5.0)
        if rem > 0.0:
            neo_pk.step(rem, 0.0)
        sux_pk.update_neostigmine(neo_pk.state.c1, neo_pk.state.ce_nmj)
        bche_at_sux = sux_pk.bche_activity
    eng.give_drug_bolus("succinylcholine", 70.0)
    t90_min = 60.0
    min_tof = 100.0
    reached_deep = False
    for step_idx in range(1, 1801):
        neo_pk.step(2.0, 0.0)
        sux_pk.update_neostigmine(neo_pk.state.c1, neo_pk.state.ce_nmj)
        sux_pk.step(2.0, 0.0)
        twitch = 100.0 * succinylcholine_twitch_fraction(sux_pk.state.ce)
        p2_tof = succinylcholine_phase2_tof_fraction(sux_pk.phase2_exposure) if sux_pk.phase2_exposure > 32.0 else 1.0
        tof = eng.tof_pd.compute_tof_from_ce(
            0.0, neostigmine_ce=neo_pk.state.ce_nmj, sux_ce=sux_pk.state.ce,
        ) * p2_tof
        if twitch < 10.0:
            reached_deep = True
        if reached_deep and twitch >= 10.0:
            min_tof = min(min_tof, tof)
        if reached_deep and twitch >= 90.0:
            t90_min = (step_idx * 2.0) / 60.0
            break
    return t90_min, bche_at_sux, min_tof


@pytest.mark.clinical
def test_neostigmine_prolongs_succinylcholine_sunew_1978_and_fleming_1996(engine_factory, advance_time):
    """Sunew and Hicks 1978 and Fleming 1996: neostigmine inhibits BChE and slows junctional
    Phase I succinylcholine washout while preserving TOF near 100%."""
    sux_pk = SuccinylcholinePK(Patient())
    sux_pk.update_neostigmine(math.inf, math.inf)
    assert math.isfinite(sux_pk.bche_activity) and math.isfinite(sux_pk._ce_washout_scale)
    sux_pk.update_neostigmine(math.nan, math.nan)
    assert sux_pk.bche_activity == 1.0 and sux_pk._ce_washout_scale == 1.0

    base = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=3), start=True)
    # Verify engine wiring from neostigmine bolus to BChE inhibition and succinylcholine block.
    wired = copy.deepcopy(base)
    wired.give_drug_bolus("neostigmine", 5.0)
    advance_time(wired, 60.0, dt=5.0, monitors=False)
    assert wired.pk["succinylcholine"].bche_activity < 0.35
    wired.give_drug_bolus("succinylcholine", 70.0)
    advance_time(wired, 60.0, dt=2.0, monitors=False)
    assert wired.state.twitch < 5.0

    t90_ctrl, bche_ctrl, _ = _measure_sux_t90(copy.deepcopy(base))
    t90_sunew, bche_sunew, tof_sunew = _measure_sux_t90(copy.deepcopy(base), neo_mg=5.0, delay_s=300.0)
    t90_fleming, bche_fleming, tof_fleming = _measure_sux_t90(base, neo_mg=3.5, delay_s=900.0)

    assert bche_ctrl == pytest.approx(1.0)
    assert 0.12 <= bche_sunew <= 0.35
    assert 2.3 <= t90_sunew / t90_ctrl <= 4.2
    assert tof_sunew >= 95.0
    assert 0.30 <= bche_fleming <= 0.65
    assert t90_ctrl + 6.0 < t90_fleming < t90_sunew
    assert tof_fleming >= 95.0


@pytest.mark.clinical
def test_neostigmine_esrd_prolongs_delayed_succinylcholine_bishop_1983(engine_factory, advance_time):
    """Bishop and Hornbein 1983: severe renal impairment retains neostigmine 2 h later and prolongs subsequent sux."""
    def _delayed_sux_t90(renal_fn: float) -> float:
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=3),
            start=True, renal_function=renal_fn,
        )
        eng.pk["roc"].reset()
        eng.tof_pd.ce = 0.0
        eng.give_drug_bolus("neostigmine", 2.5)
        neo_pk = eng.pk["neostigmine"]
        for _ in range(118):
            neo_pk.step(60.0, 0.0)
        advance_time(eng, 120.0, dt=2.0, monitors=False)
        t90, _, _ = _measure_sux_t90(eng, neo_mg=0.0, delay_s=0.0)
        return t90

    t90_esrd = _delayed_sux_t90(0.05)
    t90_norm = _delayed_sux_t90(1.0)
    assert t90_esrd > t90_norm + 2.0


def test_unopposed_neostigmine_fade_returns_after_succinylcholine_washout(engine_factory, advance_time):
    """After full succinylcholine washout (Ce < 0.05 mcg/mL), unopposed neostigmine fade is restored."""
    wash = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=4),
        start=True,
    )
    wash.give_drug_bolus("succinylcholine", 70.0)
    sux_pk = wash.pk["succinylcholine"]
    for _ in range(174):
        sux_pk.step(10.0, 0.0)
    advance_time(wash, 60.0, dt=2.0, monitors=False)
    assert wash.state.succinylcholine_ce < 0.05
    wash.give_drug_bolus("neostigmine", 3.5)
    advance_time(wash, 240.0, dt=2.0, monitors=False)
    assert wash.state.tof < 98.0


@pytest.mark.clinical
def test_uremic_bche_stays_near_normal_without_apnea_ryan_1977(engine_factory, advance_time):
    """Ryan 1977: ESRD reduces BChE modestly (~80% of normal) without causing prolonged apnea."""
    norm = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=2), start=True)
    esrd = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=2),
        start=True, renal_function=0.05,
    )
    assert 0.72 <= esrd.pk["succinylcholine"].bche_activity <= 0.88
    norm.give_drug_bolus("succinylcholine", 70.0)
    esrd.give_drug_bolus("succinylcholine", 70.0)
    advance_time(norm, 720.0, dt=2.0, monitors=False)
    advance_time(esrd, 720.0, dt=2.0, monitors=False)
    assert norm.state.twitch >= 90.0 and esrd.state.twitch >= 80.0


@pytest.mark.clinical
def test_neostigmine_reverses_established_phase2_fade_donati_1985(engine_factory, advance_time):
    """Donati and Bevan 1985: neostigmine antagonizes established Phase II block after succinylcholine washout."""
    p2_ctrl = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=3), start=True)
    p2_ctrl.pk["roc"].reset()
    p2_ctrl.tof_pd.ce = 0.0
    for _ in range(4):
        p2_ctrl.give_drug_bolus("succinylcholine", 140.0)
        advance_time(p2_ctrl, 180.0, dt=2.0, monitors=False)
    advance_time(p2_ctrl, 600.0, dt=2.0, monitors=False)
    assert p2_ctrl.state.tof < 85.0
    p2_neo = copy.deepcopy(p2_ctrl)
    p2_neo.give_drug_bolus("neostigmine", 1.5)
    advance_time(p2_ctrl, 300.0, dt=2.0, monitors=False)
    advance_time(p2_neo, 300.0, dt=2.0, monitors=False)
    assert p2_neo.state.tof > p2_ctrl.state.tof + 5.0


@pytest.mark.invariant
def test_pk_pending_hemo_flushes_on_set_state_vector(engine_factory):
    """Deferred _pending_hemo rescaling flushes on set_state_vector without losing mass."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=4), start=True)
    prop = eng.pk["propofol"]
    v1_before = prop.v1
    prop.reset()
    prop.update_hemodynamics(0.6, 0.7, blood_volume_l=5.0)
    assert prop._pending_hemo is not None
    vec = [2.0] + [0.0] * (len(prop.state_fields) - 1)
    prop.set_state_vector(vec)
    assert prop._pending_hemo is None
    assert prop.v1 < v1_before
    assert prop.state.c1 == pytest.approx(2.0, rel=1e-9)


@pytest.mark.invariant
def test_deferred_pk_hemodynamics_does_not_rescale_direct_c1_assignment():
    """Flushing deferred idle hemodynamic updates does not rescale a directly assigned state.c1."""
    from anasim.patient.pk_models import HeparinPK

    for cls in (HeparinPK, PropofolPKEleveld):
        deferred = cls(Patient())
        eager = cls(Patient())
        deferred.update_hemodynamics(0.5, 0.4, 0.3, blood_volume_l=4.5, temp_c=32.0)
        eager._apply_hemodynamics(0.5, 0.4, 0.3, blood_volume_l=4.5, temp_c=32.0)
        deferred.state.c1 = 1.0
        eager.state.c1 = 1.0
        deferred.step(1.0, 0.0)
        eager.step(1.0, 0.0)
        assert deferred.state.c1 == pytest.approx(eager.state.c1, rel=1e-12)


@pytest.mark.invariant
def test_sugammadex_diaphragm_rebound_activates_from_peripheral_gradient(patient):
    """Diaphragmatic sugammadex rebound activates when _ce_peri > ce_central even if _ce_peri < ce."""
    roc = RocuroniumPK(patient)
    tof = TOFModel(patient)
    tof._rebound_drive = 1.0
    tof._ce_peri = 1.2
    tof.ce = 1.5
    tof.ce_central = 0.4
    tof.step_recovery(20.0, roc)
    assert tof.ce_central > 0.41


@pytest.mark.invariant
def test_sugammadex_dose_response_is_continuous_and_monotone(patient):
    """Sugammadex 60-min TOF recovery is continuous and monotone from 0 to 140 mg."""
    tofs_60m = []
    for dose in (0.0, 1e-12, 1.0, 10.0, 35.0, 140.0):
        r = RocuroniumPK(patient)
        t = TOFModel(patient)
        r.state.c1 += 42.0 / r.v1
        for _ in range(45):
            r.step(2.0, 0.0)
            t.step_recovery(2.0, r)
        if dose > 0.0:
            t.give_sugammadex(dose)
        for _ in range(1800):
            r.step(2.0, 0.0)
            tof_pct = t.step_recovery(2.0, r)
        tofs_60m.append(tof_pct)
    assert tofs_60m[1] == pytest.approx(tofs_60m[0], abs=0.05)
    for lo, hi in itertools.pairwise(tofs_60m):
        assert hi >= lo - 0.05
    assert tofs_60m[-1] > 99.0


@pytest.mark.invariant
def test_repeat_rocuronium_after_sugammadex_recovers_like_naive(patient):
    """Repeat rocuronium 4 h after 280 mg sugammadex recovers like a naive dose without permanent latch."""
    r_naive, t_naive = RocuroniumPK(patient), TOFModel(patient)
    r_naive.state.c1 += 42.0 / r_naive.v1
    for _ in range(1845):
        r_naive.step(2.0, 0.0)
        tof_naive = t_naive.step_recovery(2.0, r_naive)

    r_prev, t_prev = RocuroniumPK(patient), TOFModel(patient)
    r_prev.state.c1 += 42.0 / r_prev.v1
    for _ in range(45):
        r_prev.step(2.0, 0.0)
        t_prev.step_recovery(2.0, r_prev)
    t_prev.give_sugammadex(280.0)
    for _ in range(7200):  # 4 h
        r_prev.step(2.0, 0.0)
        t_prev.step_recovery(2.0, r_prev)
    r_prev.state.c1 += 42.0 / r_prev.v1
    min_repeat_tof = 100.0
    for _ in range(1800):  # 60 min
        r_prev.step(2.0, 0.0)
        tof_repeat = t_prev.step_recovery(2.0, r_prev)
        min_repeat_tof = min(min_repeat_tof, tof_repeat)
    assert min_repeat_tof < 5.0
    assert tof_repeat == pytest.approx(tof_naive, abs=5.0)


@pytest.mark.clinical
def test_cirrhotic_amide_la_vss_jokinen_2007():
    """Jokinen 2007 (ropivacaine; extrapolated to bupivacaine): severe hepatic dysfunction lowers CL and expands V2/V3 (Vss)."""
    healthy = Patient(age=45, weight=70, height=175, sex="male", hepatic_function=1.0)
    cirrhotic = Patient(age=45, weight=70, height=175, sex="male", hepatic_function=0.5)
    for cls in (RopivacainePK, BupivacainePK):
        p_norm = cls(healthy)
        p_esld = cls(cirrhotic)
        vss_norm = p_norm.v1 + p_norm.v2 + p_norm.v3
        vss_esld = p_esld.v1 + p_esld.v2 + p_esld.v3
        assert p_esld.v1 == pytest.approx(p_norm.v1, rel=0.05)
        assert vss_esld > vss_norm * 1.25
        assert p_esld.cl1 < p_norm.cl1 * 0.65


@pytest.mark.invariant
def test_sugammadex_coupling_is_step_size_invariant(engine_factory, advance_time):
    """Sugammadex-rocuronium binding substeps keep TOF recovery invariant across dt=0.05 vs 1.0 s."""
    sug_fine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    sug_fine.give_drug_bolus("roc", 70.0)
    advance_time(sug_fine, 60.0, dt=1.0, monitors=False)
    sug_coarse = copy.deepcopy(sug_fine)
    sug_fine.give_drug_bolus("sugammadex", 140.0)
    sug_coarse.give_drug_bolus("sugammadex", 140.0)
    advance_time(sug_fine, 30.0, dt=0.05, monitors=False)
    advance_time(sug_coarse, 30.0, dt=1.0, monitors=False)
    assert sug_coarse.state.tof == pytest.approx(sug_fine.state.tof, abs=2.0)


@pytest.mark.clinical
def test_caldwell_2000_and_smeulers_1995_hypothermic_rocuronium():
    """Caldwell 2000 (vecuronium at 34.0-38.0 °C, CL -11.3%/°C, slower ke0; extrapolated to rocuronium)
    and Smeulers 1995 (rocuronium at 27.7 °C CPB): core cooling progressively prolongs 0.6 mg/kg rocuronium duration to T1 25%."""
    patient = Patient()
    t25s = []
    for temp_c in (37.0, 34.3, 27.7):
        pk = RocuroniumPK(patient)
        tof = TOFModel(patient)
        pk.update_hemodynamics(1.0, 1.0, 1.0, temp_c=temp_c)
        tof.update_hemodynamics(1.0, 1.0, 1.0, temp_c=temp_c)
        pk.state.c1 += 0.6 * patient.weight / pk.v1
        t25 = None
        for sec in range(1, 18000):
            pk.step(1.0, 0.0)
            tof.step_recovery(1.0, pk)
            tw = (1.0 - tof.twitch_block(tof.ce_t1)) * 100.0
            if sec > 300 and tw >= 25.0:
                t25 = float(sec)
                break
        assert t25 is not None
        t25s.append(t25)
    assert t25s[0] < t25s[1] < t25s[2]
    assert t25s[1] > t25s[0] * 1.15
    assert t25s[2] > t25s[0] * 2.0

    # Smeulers 1995: at 27.7 C CPB, peripheral EC50 halves (~0.50x) and persists during
    # core rewarming to 36.3 C while peripheral muscle remains cool (~29.8 C), normalizing
    # once peripheral shell rewarming completes (and remaining neutral at steady 33 C core).
    tof_rw = TOFModel(patient)
    tof_rw.update_hemodynamics(1.0, 1.0, 1.0, temp_c=36.3)
    pot_norm = tof_rw.potentiation_factor(0.0, 0.0, twitch=True)
    tof_rw.update_hemodynamics(1.0, 1.0, 1.0, temp_c=27.7)
    pot_cold = tof_rw.potentiation_factor(0.0, 0.0, twitch=True)
    assert pot_cold == pytest.approx(0.52 * pot_norm, abs=0.05)
    tof_rw.update_hemodynamics(1.0, 1.0, 1.0, temp_c=36.3)
    tof_rw._peripheral_temp_c = 29.8  # Post-CPB core rewarmed with cool peripheral shell
    pot_lag = tof_rw.potentiation_factor(0.0, 0.0, twitch=True)
    assert pot_lag < pot_norm * 0.65
    tof_rw._peripheral_temp_c = 31.8  # Steady mild-hypothermia peripheral shell stays neutral
    assert tof_rw.potentiation_factor(0.0, 0.0, twitch=True) == pytest.approx(pot_norm)
    tof_rw._peripheral_temp_c = 35.0
    assert tof_rw.potentiation_factor(0.0, 0.0, twitch=True) == pytest.approx(pot_norm)


@pytest.mark.clinical
def test_masui_2022_kim_2026_remimazolam_obesity_abw_scaling():
    """Masui 2022 (ABW 0.40 excess weight scaling) and Kim 2026 (BMI >= 25 TBW vs IBW):
    RemimazolamPK stays exact Eleveld 2025 through BMI 25, scales sub-linearly above BMI 25,
    and TBW-based dosing yields higher exposure than IBW dosing in obesity."""
    from anasim.patient.pk_models import RemimazolamPK

    lean = Patient(age=45, weight=70, height=170, sex="male")  # BMI 24.2
    obese = Patient(age=45, weight=120, height=170, sex="male")  # BMI 41.5
    pk_lean = RemimazolamPK(lean, concomitant_opioids=False)
    pk_obese = RemimazolamPK(obese, concomitant_opioids=False)
    assert pk_lean.v1 == pytest.approx(4.30730, rel=1e-5)
    assert pk_lean.cl1 == pytest.approx(1.11977, rel=1e-5)
    # Obesity scales V1 and CL sub-linearly relative to linear TBW (120/70 = 1.714x).
    assert 1.15 < pk_obese.v1 / pk_lean.v1 < 1.40
    assert 1.10 < pk_obese.cl1 / pk_lean.cl1 < 1.30

    # Kim 2026 dosing comparison in obesity: TBW-based loading + infusion produces higher Ce than IBW.
    ibw = 50.0 + 0.91 * (170.0 - 152.4)
    pk_tbw = RemimazolamPK(obese, concomitant_opioids=False)
    pk_ibw = RemimazolamPK(obese, concomitant_opioids=False)
    for pk, wt in ((pk_tbw, obese.weight), (pk_ibw, ibw)):
        load_rate = (0.075 * wt) / 60.0
        for _ in range(60):
            pk.step(1.0, load_rate)
        maint_rate = (0.5 * wt) / 3600.0
        for _ in range(1800):
            pk.step(1.0, maint_rate)
    assert pk_tbw.state.ce > pk_ibw.state.ce * 1.45


@pytest.mark.clinical
def test_van_miert_1997_rocuronium_cirrhosis(engine_factory, advance_time):
    """van Miert 1997 (cirrhosis vs healthy): similar 90% onset and ~50% longer TOF recovery."""
    def _onset_and_tof70(hepatic_function: float) -> tuple[float, float]:
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=1.0, rng_seed=1),
            start=True,
            hepatic_function=hepatic_function,
        )
        eng.give_drug_bolus("roc", 0.6 * eng.patient.weight)
        onset_s = None
        for _ in range(300):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            if onset_s is None and eng.state.twitch <= 10.0:
                onset_s = eng.state.time
        roc, tof = eng.pk["roc"], eng.tof_pd
        tof70_s = None
        for sec in range(305, 10805, 5):
            roc.step(5.0, 0.0)
            tof_pct = tof.step_recovery(5.0, roc)
            tw_pct = (1.0 - tof.twitch_block(tof.ce_t1)) * 100.0
            if tof_pct >= 70.0 and tw_pct >= 70.0:
                tof70_s = float(sec)
                break
        assert onset_s is not None and tof70_s is not None
        return onset_s, tof70_s

    on_norm, rec_norm = _onset_and_tof70(1.0)
    on_cirr, rec_cirr = _onset_and_tof70(0.5)
    assert abs(on_cirr - on_norm) < 25.0
    assert rec_cirr > rec_norm * 1.25


@pytest.mark.clinical
def test_puhringer_2008_sugammadex_rsi_dose_response():
    """Pühringer 2008 (n=167, Table 4, 1.2 mg/kg rocuronium + sugammadex at 3 min,
    median [range] min to TOF 0.9): 2 mg/kg 63.3 [36.3-117.2], 4 mg/kg 11.3 [5.3-28.5],
    8 mg/kg 3.6 [1.5-4.7], 12 mg/kg 1.9 [1.2-4.1], 16 mg/kg 1.3 [0.8-2.3]."""
    p = Patient(age=40, weight=70, height=170, sex="male")
    times = {}
    for dose_mg_kg in (2.0, 4.0, 8.0, 12.0, 16.0):
        roc = RocuroniumPK(p)
        pd = TOFModel(p)
        roc.state.c1 += 1.2 * p.weight / roc.v1
        for _ in range(180):
            roc.step(1.0, 0.0)
            pd.step_recovery(1.0, roc)
        pd.give_sugammadex(dose_mg_kg * p.weight)
        rec = None
        for sec in range(1, 5401):
            roc.step(1.0, 0.0)
            if pd.step_recovery(1.0, roc) >= 90.0:
                rec = sec / 60.0
                break
        assert rec is not None
        times[dose_mg_kg] = rec

    assert 36.0 <= times[2.0] <= 115.0
    assert 5.3 <= times[4.0] <= 25.0
    assert 1.5 <= times[8.0] <= 4.7
    assert 1.2 <= times[12.0] <= 4.1
    assert 0.8 <= times[16.0] <= 2.3
    assert times[2.0] > times[4.0] > times[8.0] > times[12.0] > times[16.0]


@pytest.mark.clinical
def test_staals_2010_esrd_sugammadex_reversal_and_clearance(engine_factory, advance_time):
    """Staals 2010 (n=13 ESRD vs 13 control): ESRD sharply slows sugammadex clearance while
    preserving rapid sustained reversal."""
    esrd_eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, age=60.0, weight=70.0, height=170.0, sex="male", renal_function=0.05,
    )
    norm_p = Patient(age=60.0, weight=70.0, height=170.0, sex="male", renal_function=1.0)
    tof_norm = TOFModel(norm_p)
    assert esrd_eng.tof_pd.sugammadex.cl1 < tof_norm.sugammadex.cl1 * 0.15
    esrd_eng.give_drug_bolus("roc", 42.0)
    advance_time(esrd_eng, 180.0, dt=1.0, monitors=False)
    esrd_eng.give_drug_bolus("sugammadex", 280.0)
    advance_time(esrd_eng, 300.0, dt=1.0, monitors=False)
    assert esrd_eng.state.tof >= 90.0
    # Verify no recurarization over the next 60 min via PK/PD washout, then confirm full-engine sync.
    roc_pk = esrd_eng.pk["roc"]
    for _ in range(360):
        roc_pk.step(10.0, 0.0)
        assert esrd_eng.tof_pd.step_recovery(10.0, roc_pk) >= 90.0
    advance_time(esrd_eng, 10.0, dt=2.0, monitors=False)
    assert esrd_eng.state.tof >= 90.0


@pytest.mark.clinical
def test_favie_2019_hypothermic_morphine_and_m6g_clearance():
    """Favié 2019 (N=244 neonatal HIE Q10): hypothermia lowers morphine and M6G clearance."""
    norm_p = Patient(age=60.0, weight=70.0, height=170.0, sex="male", renal_function=1.0)
    m_warm = MorphinePK(norm_p)
    m_cold = MorphinePK(norm_p)
    m_warm.update_hemodynamics(1.0, 1.0, 1.0, temp_c=37.0)
    m_cold.update_hemodynamics(1.0, 1.0, 1.0, temp_c=33.5)
    m_warm.state.c1 += 10000.0 / m_warm.v1
    m_cold.state.c1 += 10000.0 / m_cold.v1
    for _ in range(360):
        m_warm.step(10.0, 0.0)
        m_cold.step(10.0, 0.0)
    assert m_cold.state.c1 > m_warm.state.c1 * 1.05

    m6g_warm = MorphinePK(norm_p)
    m6g_cold = MorphinePK(norm_p)
    m6g_warm.update_hemodynamics(1.0, 1.0, 1.0, temp_c=37.0)
    m6g_cold.update_hemodynamics(1.0, 1.0, 1.0, temp_c=33.5)
    m6g_warm._m6g_actual = m6g_cold._m6g_actual = 50.0
    for _ in range(360):
        m6g_warm.step(10.0, 0.0)
        m6g_cold.step(10.0, 0.0)
    assert m6g_cold._m6g_actual > m6g_warm._m6g_actual * 1.05


@pytest.mark.clinical
def test_suzuki_2000_nmj_sevoflurane_equilibration_lag(engine_factory, advance_time):
    """Sevoflurane potentiation at the peripheral NMJ equilibrates gradually (calibrated
    t1/2 = 12 min; vecuronium equilibration in Suzuki 2000 extended to rocuronium; rocuronium
    potentiation in Lowry 1998), remaining small at early induction (~2 min), partial at 15 min,
    and largely equilibrated by 30-60 min, while steady-state balanced anesthesia starts
    equilibrated."""
    pt = Patient(age=40, weight=70.0, height=170.0, sex="male")
    tof = TOFModel(pt)
    assert tof.nmj_mac_sevo == 0.0
    tof.step_volatile_equilibration(120.0, 1.0, 0.0)
    early_mac = tof.nmj_mac_sevo
    assert early_mac < 0.15
    tof.step_volatile_equilibration(13.0 * 60.0, 1.0, 0.0)
    mid15_mac = tof.nmj_mac_sevo
    assert 0.50 < mid15_mac < 0.65
    tof.step_volatile_equilibration(15.0 * 60.0, 1.0, 0.0)
    mid30_mac = tof.nmj_mac_sevo
    assert 0.78 < mid30_mac < 0.88
    tof.step_volatile_equilibration(30.0 * 60.0, 1.0, 0.0)
    assert tof.nmj_mac_sevo > 0.95

    # Steady-state balanced anesthesia starts with NMJ volatile exposure equilibrated.
    ss = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, rng_seed=1),
        start=True,
    )
    assert ss.tof_pd.nmj_mac_sevo == pytest.approx(ss.state.mac_sevo, rel=0.05)

    # Fresh sevoflurane exposure from awake lags cerebral MAC during early induction.
    awake = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
        start=True,
    )
    awake.set_airway_mode("ETT")
    awake.set_vent_power(True)
    awake.set_fgf(6.0, 0.0)
    awake.set_vaporizer(4.0)
    advance_time(awake, 240.0, dt=2.0, monitors=False)
    assert awake.state.mac_sevo > 0.5
    assert awake.tof_pd.nmj_mac_sevo < 0.35 * awake.state.mac_sevo


@pytest.mark.clinical
def test_cronnelly_1979_jones_2008_and_kaufhold_2016_neostigmine_reversal(engine_factory, advance_time):
    """Cronnelly 1979 (n=18): ~53% renal clearance doubles neostigmine half-life in anephric patients.
    Jones 2008 / Kirkegaard 2002 / Kaufhold 2016 / Schaller 2010: competitive reversal shows a deep-block
    ceiling, saturates near 0.04-0.07 mg/kg, and reverses shallow/minimal block within minutes."""
    normal_pk = NeostigminePK(Patient(age=40.0, weight=70.0, height=170.0, sex="male", renal_function=1.0))
    anephric_pk = NeostigminePK(Patient(age=40.0, weight=70.0, height=170.0, sex="male", renal_function=0.05))
    assert anephric_pk.cl1 < 0.55 * normal_pk.cl1
    for pk in (normal_pk, anephric_pk):
        pk.state.c1 += 4900.0 / pk.v1
        for _ in range(1440):
            pk.step(5.0, 0.0)
    assert anephric_pk.state.c1 > normal_pk.state.c1 * 1.5

    def _advance_nmb(eng, seconds: float) -> None:
        roc_pk = eng.pk["roc"]
        neo_pk = eng.pk["neostigmine"]
        tof_pd = eng.tof_pd
        mac_sevo = eng.pk_sevo.state.mac
        for _ in range(int(seconds // 2.0)):
            roc_pk.step(2.0, 0.0)
            neo_pk.step(2.0, 0.0)
            tof_pd.step_volatile_equilibration(2.0, mac_sevo, 0.0)
            tof_pd.step_recovery(2.0, roc_pk, tof_pd.nmj_mac_sevo, 0.0, neostigmine_ce=neo_pk.state.ce_nmj)

    def _time_to_tof90_from(eng, dose_mg_kg: float, max_min: int = 35) -> float | None:
        if dose_mg_kg > 0.0:
            eng.give_drug_bolus("neostigmine", dose_mg_kg * 70.0)
            eng.give_drug_bolus("glyco", 0.2 * dose_mg_kg * 70.0)
        roc_pk = eng.pk["roc"]
        neo_pk = eng.pk["neostigmine"]
        tof_pd = eng.tof_pd
        mac_sevo = eng.pk_sevo.state.mac
        for step_idx in range(1, max_min * 30 + 1):
            roc_pk.step(2.0, 0.0)
            neo_pk.step(2.0, 0.0)
            tof_pd.step_volatile_equilibration(2.0, mac_sevo, 0.0)
            tof = tof_pd.step_recovery(2.0, roc_pk, tof_pd.nmj_mac_sevo, 0.0, neostigmine_ce=neo_pk.state.ce_nmj)
            if tof >= 90.0:
                return (step_idx * 2.0) / 60.0
        return None

    deep_eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=170.0, sex="male",
    )
    deep_eng.give_drug_bolus("roc", 0.6 * 70.0)
    _advance_nmb(deep_eng, 20 * 60.0)
    deep_t = _time_to_tof90_from(deep_eng, 0.07, max_min=26)

    tiva_base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=170.0, sex="male",
    )
    tiva_base.give_drug_bolus("roc", 0.6 * 70.0)
    _advance_nmb(tiva_base, 39 * 60.0)
    # Verify full-engine neostigmine reversal wiring on a shallow-block clone before sweeping curves.
    wired_rev = copy.deepcopy(tiva_base)
    wired_ctrl = copy.deepcopy(tiva_base)
    wired_rev.give_drug_bolus("neostigmine", 0.04 * 70.0)
    advance_time(wired_rev, 120.0, dt=2.0, monitors=False)
    advance_time(wired_ctrl, 120.0, dt=2.0, monitors=False)
    assert wired_rev.state.tof > wired_ctrl.state.tof + 15.0

    shallow_placebo = _time_to_tof90_from(copy.deepcopy(tiva_base), 0.0)
    shallow_40 = _time_to_tof90_from(copy.deepcopy(tiva_base), 0.04)
    shallow_70 = _time_to_tof90_from(copy.deepcopy(tiva_base), 0.07)
    _advance_nmb(tiva_base, 8 * 60.0)
    minimal_40 = _time_to_tof90_from(tiva_base, 0.04)

    assert deep_t is None or deep_t > 25.0
    assert shallow_placebo is not None and shallow_40 is not None and shallow_70 is not None
    assert minimal_40 is not None
    assert shallow_40 < shallow_placebo * 0.50
    assert shallow_70 <= shallow_40
    assert minimal_40 < 5.0


@pytest.mark.invariant
def test_tof_reset_preserves_sugammadex_and_complex_stepping(engine_factory, advance_time):
    """TOFModel.reset keeps sugammadex and complex PK stepping and circulation sync active on the engine."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=True)
    eng.tof_pd.reset()
    eng.give_drug_bolus("roc", 42.0)
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    assert eng.state.tof < 5.0
    eng.give_drug_bolus("sugammadex", 280.0)
    advance_time(eng, 180.0, dt=2.0, monitors=False)
    assert eng.state.tof > 90.0
    assert eng.tof_pd.complex.state.c1 > 0.0
    suga_c1 = eng.tof_pd.sugammadex.state.c1
    comp_c1 = eng.tof_pd.complex.state.c1
    advance_time(eng, 60.0, dt=2.0, monitors=False)
    assert eng.tof_pd.sugammadex.state.c1 < suga_c1
    assert eng.tof_pd.complex.state.c1 < comp_c1
    # Circulation sync reaches both models after reset: VFIB arrest halts further clearance.
    eng.set_rhythm("VFIB")
    advance_time(eng, 10.0, dt=2.0, monitors=False)
    suga_vfib, comp_vfib = eng.tof_pd.sugammadex.state.c1, eng.tof_pd.complex.state.c1
    advance_time(eng, 30.0, dt=2.0, monitors=False)
    assert eng.tof_pd.sugammadex.state.c1 == pytest.approx(suga_vfib)
    assert eng.tof_pd.complex.state.c1 == pytest.approx(comp_vfib)


@pytest.mark.invariant
def test_m6g_sync_reflects_and_clears_morphine_ce(engine_factory):
    """sync_pk_state surfaces M6G effect-site concentration in morphine_ce and zeroes it on reset."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=True)
    morph = eng.pk["morphine"]
    morph.reset()
    morph._m6g_ce_actual = 25.0
    sync_pk_state(eng)
    assert eng.state.morphine_ce > 0.0
    morph.reset()
    sync_pk_state(eng)
    assert eng.state.morphine_ce == 0.0


@pytest.mark.invariant
def test_rocuronium_pk_handles_non_finite_temperature():
    """Non-finite temperature defaults to normothermic clearance in RocuroniumPK."""
    roc = RocuroniumPK(Patient())
    base_cl1 = roc.cl1
    for bad_temp in (math.nan, math.inf, -math.inf):
        roc.update_hemodynamics(1.0, 1.0, temp_c=bad_temp)
        assert math.isfinite(roc.cl1)
        assert roc.cl1 == pytest.approx(base_cl1, rel=1e-6)


@pytest.mark.clinical
def test_rocuronium_pretreatment_competitively_antagonizes_succinylcholine(engine_factory, advance_time):
    """Szalados 1990 (n=60): d-tubocurarine pretreatment shifts succinylcholine ED50 right
    by 1.81 +/- 0.24x (SEM; 95% CI 1.56-2.08) with parallel slope. Kim 2014 (n=100):
    rocuronium 0.02-0.06 mg/kg 2 min before 1.5 mg/kg succinylcholine progressively delays
    onset, while full intubating rocuronium still yields deep block."""
    from anasim.patient.pd.nmba import succinylcholine_twitch_fraction

    # Single-agent succinylcholine EC50 midpoint shifts rightward under sub-paralyzing rocuronium.
    sux_alone = succinylcholine_twitch_fraction(0.84, roc_ce=0.0)
    assert 0.45 <= sux_alone <= 0.55
    assert succinylcholine_twitch_fraction(0.84, roc_ce=0.24) > sux_alone + 0.25

    def _pk_min_twitch(roc_mg_kg: float, sux_mg_kg: float) -> float:
        pt = Patient(age=40, weight=70.0, height=170.0, sex="male")
        roc_pk = RocuroniumPK(pt)
        tof = TOFModel(pt)
        sux_pk = SuccinylcholinePK(pt)
        if roc_mg_kg > 0.0:
            roc_pk.state.c1 += (roc_mg_kg * 70.0) / roc_pk.v1
        for _ in range(120):
            roc_pk.step(1.0, 0.0)
            tof.step_recovery(1.0, roc_pk)
        sux_pk.state.c1 += (sux_mg_kg * 70.0) / sux_pk.v1
        min_tw = 100.0
        for _ in range(300):
            roc_pk.step(1.0, 0.0)
            tof.step_recovery(1.0, roc_pk)
            sux_pk.step(1.0, 0.0)
            roc_t1 = 1.0 - tof.twitch_block(tof.ce_t1, sux_ce=sux_pk.state.ce)
            sux_t1 = succinylcholine_twitch_fraction(sux_pk.state.ce, roc_ce=tof.ce_t1)
            min_tw = min(min_tw, 100.0 * roc_t1 * sux_t1)
        return min_tw

    def _ed50(roc_mg_kg: float) -> float:
        lo, hi = 0.05, 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if _pk_min_twitch(roc_mg_kg, mid) <= 50.0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    ed50_ctrl = _ed50(0.0)
    ed50_pre = _ed50(0.05)
    assert 1.55 <= ed50_pre / ed50_ctrl <= 2.10

    base_eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=40, weight=70.0, height=170.0, sex="male",
    )

    def _run(roc_mg_kg: float, sux_mg_kg: float, *, stop_on_deep: bool = False) -> tuple[float, float | None, float | None]:
        eng = copy.deepcopy(base_eng)
        if roc_mg_kg > 0.0:
            eng.give_drug_bolus("roc", roc_mg_kg * 70.0)
        advance_time(eng, 120.0, dt=2.0, monitors=False)
        eng.give_drug_bolus("succinylcholine", sux_mg_kg * 70.0)
        min_tw, onset_s, rec25_s = 100.0, None, None
        elapsed = 0.0
        while elapsed < 600.0:
            step_dt = 1.0 if onset_s is None else 5.0
            advance_time(eng, step_dt, dt=step_dt, monitors=False)
            elapsed += step_dt
            tw = eng.state.twitch
            if tw < min_tw:
                min_tw = tw
            if stop_on_deep and min_tw < 1.0:
                break
            if onset_s is None and tw <= 5.0:
                onset_s = elapsed
            if onset_s is not None and rec25_s is None and tw >= 25.0:
                rec25_s = elapsed
                break
        return min_tw, onset_s, rec25_s

    _, on0, rec0 = _run(0.0, 1.5)
    _, on3, rec3 = _run(0.03, 1.5)
    _, on6, rec6 = _run(0.06, 1.5)
    assert on0 is not None and on3 is not None and on6 is not None
    assert on0 < on3 < on6
    assert rec0 is not None and rec3 is not None and rec6 is not None
    assert rec6 < rec3 < rec0

    # Full intubating rocuronium still achieves complete neuromuscular block.
    min_full, _, _ = _run(0.60, 1.5, stop_on_deep=True)
    assert min_full < 1.0


@pytest.mark.invariant
def test_convert_rate_cancels_per_kg_and_guards_extreme_finite_overflow():
    """convert_rate cancels matching /kg/ units cleanly and avoids intermediate overflow."""
    from anasim.core.units import convert_rate

    assert convert_rate(60.0, "ug/kg/hr", "ug/kg/min") == pytest.approx(1.0)
    assert convert_rate(1e300, "ug/kg/min", "mg/kg/hr") == pytest.approx(6e298, rel=1e-12)
    assert convert_rate(1e307, "ug/kg/min", "mg/min", weight_kg=100.0) == pytest.approx(1e306, rel=1e-12)
    assert convert_rate(1e307, "mg/hr", "ug/kg/hr", weight_kg=1e4) == pytest.approx(1e306, rel=1e-12)
    with pytest.raises(ValueError, match="overflows"):
        convert_rate(1e308, "mg/s", "ug/hr")


@pytest.mark.invariant
def test_pk_models_and_tof_handle_extreme_rates_huge_dt_and_nan_temp(engine_factory, patient):
    """Propofol, Succinylcholine, and Heparin PK stay finite at rate=1e308 and dt=1e10,
    TOFModel._step_plasma_binding solves equilibrium at 1e308, and update_hemodynamics sanitizes NaN temp."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    for key in ("propofol", "succinylcholine", "heparin"):
        model = eng.pk[key]
        model.step(1.0, 1e308)
        vec_peak = model.state_vector()
        assert np.all(np.isfinite(vec_peak)) and np.all(vec_peak >= 0.0)
        c1_peak = model.state.c1
        assert c1_peak > 0.0

        model.step(1e10, 0.0)
        vec_decay = model.state_vector()
        assert np.all(np.isfinite(vec_decay)) and np.all(vec_decay >= 0.0)
        assert model.state.c1 < c1_peak

        model.step(1e10, 1.0)
        vec_steady = model.state_vector()
        assert np.all(np.isfinite(vec_steady)) and np.all(vec_steady >= 0.0)
    assert math.isfinite(eng.pk["succinylcholine"].phase2_exposure)

    from anasim.patient.pd.nmba import MW_ROCURONIUM

    r_eq, s_eq, c_eq = TOFModel._step_plasma_binding(1e308, 1e308, 0.0, 5.0, 4.0, 1.0)
    assert all(math.isfinite(v) and v >= 0.0 for v in (r_eq, s_eq, c_eq))
    assert c_eq > 0.0
    to_um = 1000.0 / MW_ROCURONIUM
    r_tot_scaled = (r_eq / 1e308) * to_um * 5.0 + (c_eq / 1e308) * 4.0
    s_tot_scaled = (s_eq / 1e308) * 4.0 + (c_eq / 1e308) * 4.0
    assert r_tot_scaled == pytest.approx(to_um * 5.0, rel=1e-12)
    assert s_tot_scaled == pytest.approx(4.0, rel=1e-12)

    tof = TOFModel(patient)
    tof.update_hemodynamics(1.0, 1.0, 1.0, temp_c=math.nan)
    assert tof._temp_c == pytest.approx(37.0)
    assert tof.sugammadex._pending_hemo is not None
    assert tof.sugammadex._pending_hemo[4] == pytest.approx(37.0)
    tof.give_sugammadex(140.0)
    tof.update_hemodynamics(1.0, 1.0, 1.0, temp_c=math.nan)
    assert tof._temp_c == pytest.approx(37.0)
    assert math.isfinite(tof.sugammadex.cl1)


@pytest.mark.invariant
def test_young_adult_crcl_matches_organ_function_validation():
    """Patient.creatinine_clearance aligns round-trip with _validate_organ_function across sex/size."""
    for sex, weight, height, age in (
        ("male", 70.0, 175.0, 25.0),
        ("female", 60.0, 162.0, 55.0),
        ("male", 110.0, 180.0, 70.0),
    ):
        default_pat = Patient(age=age, weight=weight, height=height, sex=sex)
        expected_crcl = default_pat._baseline_creatinine_clearance()
        assert default_pat.creatinine_clearance() == pytest.approx(expected_crcl)

        roundtrip_full = Patient(
            age=age, weight=weight, height=height, sex=sex, creatinine_clearance_ml_min=expected_crcl,
        )
        assert roundtrip_full.renal_function == pytest.approx(1.0, rel=1e-9)

        reduced_crcl = 0.7 * expected_crcl
        reduced_pat = Patient(
            age=age, weight=weight, height=height, sex=sex, creatinine_clearance_ml_min=reduced_crcl,
        )
        assert reduced_pat.renal_function == pytest.approx(0.7, rel=1e-6)
        assert reduced_pat.creatinine_clearance() == pytest.approx(reduced_crcl)

        matched_pat = Patient(
            age=age, weight=weight, height=height, sex=sex,
            renal_function=0.5, creatinine_clearance_ml_min=0.5 * expected_crcl,
        )
        assert matched_pat.renal_function == pytest.approx(0.5)


@pytest.mark.invariant
def test_ntg_zero_co_clearance_morphine_sux_large_dt_and_singular_decay(patient, measure_decay):
    """Nitroglycerin intravascular clearance persists at co_ratio=0, Morphine/Succinylcholine stay
    dt-invariant at dt=5 s, and zero-clearance MammillaryPK stepping stays finite and mass-conserving."""
    from anasim.patient.pk_models import (
        MammillaryPK,
        MorphinePK,
        NitroglycerinPK,
        SuccinylcholinePK,
    )

    # 1. Nitroglycerin intravascular RBC/vascular clearance continues at circulation=0 without tissue delivery.
    ntg = NitroglycerinPK(patient)
    ntg.state.c1 = 10.0
    ntg.circulation = 0.0
    ntg.update_hemodynamics(1.0, 0.0)
    ntg.step(120.0, 0.0)
    assert ntg.state.c1 < 4.0 and ntg.state.c2 == 0.0 and ntg.state.ce == 0.0

    # 2. MorphinePK and SuccinylcholinePK stay dt-invariant across dt=0.5 s vs 5.0 s.
    for cls, dose in ((MorphinePK, 10.0), (SuccinylcholinePK, 100.0)):
        m_fine, m_coarse = cls(patient), cls(patient)
        m_fine.state.c1 = m_coarse.state.c1 = dose / m_fine.v1
        for _ in range(120):
            m_fine.step(0.5, 0.0)
        for _ in range(12):
            m_coarse.step(5.0, 0.0)
        assert m_coarse.state.ce == pytest.approx(m_fine.state.ce, rel=0.02)

    # 3. Degenerate zero-rate PK (cl1=0, ke0=0) stays finite and holds initial concentrations.
    deg = MammillaryPK(v1=5.0, cl1=0.0, ke0=0.0)
    deg.state.c1 = deg.state.ce = 2.0
    t_dec = measure_decay(deg, 0.5, max_seconds=30)
    assert math.isfinite(t_dec) and t_dec >= 0.5

    # 4. Lidocaine epidural absorption stays finite and non-negative across extreme dt.
    lido_big = LidocainePK(patient)
    lido_big.add_epidural_dose(100.0)
    lido_big.step(1e7, 0.0)
    assert math.isfinite(lido_big.state.c1) and lido_big.state.c1 >= 0.0


@pytest.mark.clinical
def test_acidemia_rocuronium_potentiation_preserves_neostigmine_antagonism(patient):
    """Taguchi 2016 / Aziz 1994 (in vitro): arterial acidemia (pH < 7.35) lowers rocuronium EC50 while
    leaving pH >= 7.35 unchanged and preserving the neostigmine multiplicative antagonism ratio."""
    tof_norm = TOFModel(patient)
    tof_alk = TOFModel(patient)
    tof_acid = TOFModel(patient)
    tof_norm.arterial_ph = 7.40
    tof_alk.arterial_ph = 7.55
    tof_acid.arterial_ph = 7.20
    assert tof_norm._t1_ec50(0.0, 0.0) == pytest.approx(tof_alk._t1_ec50(0.0, 0.0), rel=1e-9)
    assert tof_acid._t1_ec50(0.0, 0.0) < 0.85 * tof_norm._t1_ec50(0.0, 0.0)
    # Neostigmine multiplicative EC50 antagonism ratio is preserved under acidemia (in vitro Aziz 1994).
    tof_norm.neostigmine_ce = tof_acid.neostigmine_ce = 0.0
    ec50_norm_0, ec50_acid_0 = tof_norm._t1_ec50(0.0, 0.0), tof_acid._t1_ec50(0.0, 0.0)
    tof_norm.neostigmine_ce = tof_acid.neostigmine_ce = 80.0
    ratio_norm = tof_norm._t1_ec50(0.0, 0.0) / ec50_norm_0
    ratio_acid = tof_acid._t1_ec50(0.0, 0.0) / ec50_acid_0
    assert ratio_acid == pytest.approx(ratio_norm, rel=1e-6)


@pytest.mark.invariant
def test_pk_renal_capacity_temp_cache_cold_hand_nmba_and_m6g_hemorrhage(
    engine_factory, advance_time, patient,
):
    """RemimazolamPK pregnancy renal capacity, MorphinePK baseline_temp cache invalidation,
    PropofolPKEleveld non-finite temp fallback, cold-hand peripheral vs central NMBA separation,
    and Morphine M6G hemorrhage conservation at zero parent concentration."""
    from anasim.patient.pk_models import RemimazolamPK

    # RemimazolamPK._m_renal_capacity scales smoothly above 1.0 under pregnancy GFR hyperfiltration.
    preg = Patient(age=28.0, weight=65.0, height=165.0, sex="female", gestational_age_weeks=39.0)
    rem_preg = RemimazolamPK(preg)
    assert rem_preg._m_renal_capacity > 1.0

    # MorphinePK invalidates _last_hemo_args after setting baseline_temp, and non-finite temp_met/dist fall back to Q10.
    hypo_patient = Patient(age=40.0, weight=70.0, height=170.0, sex="male")
    hypo_patient.baseline_temp = 35.0
    mpk = MorphinePK(hypo_patient)
    mpk.step(0.1, 100.0)
    mpk.update_hemodynamics(1.0, 1.0, 1.0, temp_c=37.0)
    assert mpk._temp_c == pytest.approx(37.0)
    mpk.reset()
    mpk.step(0.1, 100.0)
    mpk.update_hemodynamics(1.0, 1.0, 1.0, temp_c=37.0)
    assert mpk._temp_c == pytest.approx(37.0)

    ppk = PropofolPKEleveld(patient)
    ppk.step(0.1, 10.0)
    ppk.update_hemodynamics(1.0, 1.0, 1.0, temp_c=37.0, temp_met=math.inf, temp_dist=-math.inf)
    assert ppk._temp_met_scale == pytest.approx(1.0)
    assert ppk._temp_dist_scale == pytest.approx(1.0)

    # Cold-hand peripheral temperature dissociation does not depress warm central diaphragm.
    cold = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=22), start=True)
    cold.pk["roc"].state.ce = 0.65
    cold.tof_pd.ce = cold.tof_pd.ce_t1 = 0.65
    cold.tof_pd._temp_c = 37.0
    cold.tof_pd._peripheral_temp_c = 37.0
    warm_central = central_muscle_strength(cold)
    cold.tof_pd._peripheral_temp_c = 28.5
    assert central_muscle_strength(cold) == pytest.approx(warm_central, abs=1e-6)

    # Morphine M6G hemorrhage removes shed mass (conserving concentration) even when parent c1 == 0.
    m_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=61), start=True)
    m_eng.pk["morphine"]._m6g_actual = 50.0
    m_eng.pk["morphine"].state.c1 = 0.0
    m_ctrl = copy.deepcopy(m_eng)
    m_eng.start_hemorrhage(600.0)
    advance_time(m_eng, 30.0, dt=0.5, monitors=False)
    advance_time(m_ctrl, 30.0, dt=0.5, monitors=False)
    m_hem = m_eng.pk["morphine"]
    m_ref = m_ctrl.pk["morphine"]
    assert m_hem._m6g_actual * m_hem.v1 < m_ref._m6g_actual * m_ref.v1 * 0.99
    assert abs(m_hem._m6g_actual - m_ref._m6g_actual) < 0.05


@pytest.mark.invariant
def test_sync_pk_state_twitch_recovery_crcl_roundtrip_and_morphine_hypothermic_init(engine_factory):
    """sync_pk_state recovers depressed state.twitch after pure Phase I / dantrolene washout,
    RocuroniumPK/SugammadexPK stay identical across imputed-vs-explicit CrCl including domain corners,
    and MorphinePK applies baseline_temp scaling at init and reset."""
    from anasim.patient.pd.nmba import _sugammadex_pk

    # 1. sync_pk_state recovers depressed state.twitch when tof == 100.0 after dantrolene/sux washout.
    for drug_key in ("dantrolene", "succinylcholine"):
        eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
        eng.state.tof = 100.0
        eng.state.twitch = 42.0
        eng.pk[drug_key].reset()
        sync_pk_state(eng)
        assert eng.state.twitch == pytest.approx(100.0, abs=1e-6)
        assert eng.state.tof == pytest.approx(100.0, abs=1e-6)

    # 2. RocuroniumPK / SugammadexPK imputed-vs-explicit CrCl identity + domain-corner round-trip.
    identity_patients = (
        Patient(age=35.0, weight=50.0, height=160.0, sex="female", renal_function=1.0),
        Patient(age=40.0, weight=70.0, height=170.0, sex="male", renal_function=1.0),
        Patient(age=50.0, weight=110.0, height=182.0, sex="male", renal_function=1.0),
        Patient(age=55.0, weight=150.0, height=175.0, sex="male", renal_function=1.0),
        Patient(age=72.0, weight=65.0, height=165.0, sex="female", renal_function=0.35),
        Patient(age=28.0, weight=65.0, height=165.0, sex="female", gestational_age_weeks=39.0, renal_function=1.0),
    )
    for p_imp in identity_patients:
        crcl = p_imp.creatinine_clearance()
        p_exp = Patient(
            age=p_imp.age,
            weight=p_imp.weight,
            height=p_imp.height,
            sex=p_imp.sex,
            renal_function=p_imp.renal_function,
            gestational_age_weeks=p_imp.gestational_age_weeks,
            creatinine_clearance_ml_min=crcl,
        )
        assert p_exp.creatinine_clearance() == pytest.approx(crcl, rel=1e-12)
        roc_imp, roc_exp = RocuroniumPK(p_imp), RocuroniumPK(p_exp)
        sug_imp, sug_exp = _sugammadex_pk(p_imp), _sugammadex_pk(p_exp)
        for m_imp, m_exp in ((roc_imp, roc_exp), (sug_imp, sug_exp)):
            assert m_imp.v1 == pytest.approx(m_exp.v1, rel=1e-12)
            assert m_imp.cl1 == pytest.approx(m_exp.cl1, rel=1e-12)
            assert m_imp.v2 == pytest.approx(m_exp.v2, rel=1e-12)
            assert m_imp.cl2 == pytest.approx(m_exp.cl2, rel=1e-12)

    # Extreme domain corners clamp imputed CrCl into CREATININE_CLEARANCE_RANGE_ML_MIN so round-tripping never raises.
    for p_corner in (
        Patient(age=18.0, weight=180.0, height=200.0, sex="male", renal_function=1.0),
        Patient(age=85.0, weight=50.0, height=150.0, sex="female", renal_function=0.05),
        Patient(age=28.0, weight=120.0, height=185.0, sex="female", gestational_age_weeks=39.0, renal_function=1.0),
    ):
        crcl_corner = p_corner.creatinine_clearance()
        p_roundtrip = Patient(
            age=p_corner.age,
            weight=p_corner.weight,
            height=p_corner.height,
            sex=p_corner.sex,
            renal_function=p_corner.renal_function,
            gestational_age_weeks=p_corner.gestational_age_weeks,
            creatinine_clearance_ml_min=crcl_corner,
        )
        assert p_roundtrip.creatinine_clearance() == pytest.approx(crcl_corner, rel=1e-12)

    # 3. MorphinePK(baseline_temp=32.0) applies hypothermic scaling at init and preserves it across reset().
    m37 = MorphinePK(Patient(baseline_temp=37.0))
    m37_cooled = MorphinePK(Patient(baseline_temp=37.0))
    m37_cooled.update_hemodynamics(1.0, 1.0, 1.0, temp_c=32.0)
    m32 = MorphinePK(Patient(baseline_temp=32.0))
    cl_init_32 = m32.cl1
    assert cl_init_32 < m37.cl1 * 0.85
    assert cl_init_32 == pytest.approx(m37_cooled.cl1, rel=1e-12)
    assert m32._temp_c == pytest.approx(32.0)
    m32.step(1.0, 100.0)
    m32.update_hemodynamics(1.0, 1.0, 1.0, temp_c=37.0)
    assert m32.cl1 == pytest.approx(m37.cl1, rel=1e-9)
    m32.reset()
    assert m32._temp_c == pytest.approx(32.0)
    assert m32.cl1 == pytest.approx(cl_init_32, rel=1e-12)
