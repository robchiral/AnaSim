import copy
import math

import numpy as np
import pytest
from scipy.linalg import expm

from anasim.core import runtime as runtime_core
from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.monitors.ecg import ECGMonitor, displayed_rhythm
from anasim.patient.pk_models import LidocainePK
from anasim.physiology.arrhythmia import antiarrhythmic_effects
from anasim.physiology.hemodynamics import HemodynamicModel
from anasim.physiology.methemoglobin import (
    MethemoglobinModel,
    methylene_blue_propofol_ec50_scale,
)
from anasim.physiology.toxicity import (
    LocalAnestheticToxicity,
    french_2011_lipid_extraction,
)


def _step(tox, seconds=60, **changes):
    inputs = dict(neural_ce=0.0, cardiac_ce=0.0, ph=7.4, propofol_ce=0.0,
                  midazolam_ce=0.0, mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0)
    inputs.update(changes)
    tox.step(seconds, **inputs)


def test_therapeutic_lidocaine_does_not_cause_toxicity_but_high_exposure_does():
    tox = LocalAnestheticToxicity(70)
    _step(tox, neural_ce=3, cardiac_ce=3)
    assert tox.seizure_activity == tox.conduction_block == tox.contractility_loss == tox.heart_rate_increase == 0
    _step(tox, neural_ce=8, cardiac_ce=8)
    assert tox.heart_rate_increase > 10 and tox.svr_increase > 1.2
    _step(tox, neural_ce=10, cardiac_ce=10)
    assert tox.seizure_activity > 0.95 and tox.unresponsiveness > 0.95
    assert tox.conduction_block == tox.contractility_loss == 0
    _step(tox, neural_ce=50, cardiac_ce=50)
    assert tox.neural_depression == tox.conduction_block == tox.contractility_loss == 1
    assert tox.respiratory_drive == 0 and tox.heart_rate_increase < 0.001


@pytest.mark.parametrize(
    "suppression",
    [
        {"midazolam_ce": 100},
        {"propofol_ce": 4},
        {"etomidate_ce": 0.6},
        {"mac_sevo": 1.5},
        {"cortical_function": 0},
    ],
)
def test_anesthetics_and_cortical_failure_suppress_seizures_and_sympathetic_rise(suppression):
    awake = LocalAnestheticToxicity(70)
    _step(awake, neural_ce=8, cardiac_ce=8)
    blunted = LocalAnestheticToxicity(70)
    _step(blunted, neural_ce=8, cardiac_ce=8, **suppression)
    assert blunted.seizure_activity < awake.seizure_activity * 0.25
    assert blunted.heart_rate_increase < awake.heart_rate_increase * 0.25
    assert blunted.svr_increase < awake.svr_increase * 0.25


@pytest.mark.invariant
def test_lipid_needs_circulation_and_does_not_directly_switch_off_seizures():
    tox = LocalAnestheticToxicity(70)
    tox.add_lipid(100)
    for _ in range(150):
        tox.step_lipid(1, 0)
    assert tox.lipid_effect == 0 and tox.lipid_ml == 100
    for _ in range(150):
        tox.step_lipid(1, 1)
    assert 0.75 < tox.effect_input_fraction < 0.95
    _step(tox, neural_ce=10, cardiac_ce=20)
    assert tox.seizure_activity > 0.95
    assert tox.total_lipid_ml == 100


@pytest.mark.invariant
def test_lipid_effect_preserves_drug_mass_and_matches_the_pk_matrix(patient):
    model = LidocainePK(patient)
    model.state.c1 = 20
    model.effect_input_fraction = 0.8
    initial = model.state_vector()
    a, _ = model.get_ss_matrices()
    expected = expm(a * 0.1 / 60) @ initial
    model.step(0.1, 0)
    assert model.state_vector() == pytest.approx(expected, abs=0.002)
    untreated = LidocainePK(patient)
    untreated.state.c1 = 20
    untreated.step(0.1, 0)
    assert model.state.c1 == untreated.state.c1
    assert model.state.ce_cv < untreated.state.ce_cv


@pytest.mark.clinical
@pytest.mark.parametrize("sex", ["male", "female"])
def test_lidocaine_dose_exposure_scales_with_published_fat_free_mass(patient_factory, sex):
    """Foong 2025: V1 and clearances scale with FFM, so excess fat does not dilute a bolus proportionally."""
    models = [LidocainePK(patient_factory(weight=weight, sex=sex)) for weight in (70, 120)]
    assert models[0].v1 < models[1].v1 < models[0].v1 * (120.0 / 70.0)
    assert models[0].cl1 < models[1].cl1 < models[0].cl1 * (120.0 / 70.0) ** 0.75
    concentrations = [100.0 / model.v1 for model in models]
    assert concentrations[0] * (70.0 / 120.0) < concentrations[1] < concentrations[0]


def test_last_suppresses_lidocaine_antiarrhythmic_effect():
    therapeutic, _ = antiarrhythmic_effects(3.0, 0.0, last_block=0.0)
    toxic, _ = antiarrhythmic_effects(20.0, 0.0, last_block=0.0)
    during_last, _ = antiarrhythmic_effects(3.0, 0.0, last_block=0.7)
    assert therapeutic > 0.5
    assert toxic == 0.0
    assert during_last < 0.05


def test_sodium_block_widens_qrs_without_implying_ischemic_p_wave_loss():
    waveforms = []
    for block in (0, 0.8):
        clock, ecg = CardiacCycle(np.random.default_rng(1)), ECGMonitor(np.random.default_rng(1))
        sample = clock.seed(70, RhythmType.SINUS)
        ecg.step(0.01, sample, sodium_block=block)
        qrs = []
        for _ in range(10):
            sample = clock.step(0.005, 70, RhythmType.SINUS)
            qrs.append(ecg.step(0.005, sample, sodium_block=block))
        waveforms.append(qrs)
    assert waveforms[1][-1] > waveforms[0][-1] + 0.1
    assert displayed_rhythm(RhythmType.SINUS, 0, 0.8) == "Wide-complex rhythm"
    assert displayed_rhythm(RhythmType.SINUS, 0, 0.995) == "Asystole"
    assert displayed_rhythm(RhythmType.SINUS, 0.8, 0.8) == "Idioventricular rhythm"
    assert displayed_rhythm(RhythmType.SINUS, 0.98, 0.8) == "Agonal rhythm"


def _ventilated(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=7), start=True)
    engine.set_airway_mode("ETT")
    engine.set_fgf(10, 0)
    engine.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5, ie="1:2")
    engine.set_vent_power(True)
    return engine


def test_overdose_causes_seizures_despite_oxygenation_and_midazolam_treats_them(engine_factory, advance_time):
    engine = _ventilated(engine_factory)
    engine.give_drug_bolus("lidocaine", 500)
    advance_time(engine, 60.0, dt=1.0, monitors=False)
    assert engine.state.sao2 > 98 and engine.state.seizure_activity > 0.5
    assert engine.state.convulsions and engine.state.loc > 0.9
    engine.give_drug_bolus("midazolam", 5)
    advance_time(engine, 90.0, dt=1.0, monitors=False)
    assert engine.state.seizure_activity < 0.2 and not engine.state.convulsions


def test_motor_block_hides_overdose_convulsions_without_treating_the_seizure(engine_factory, advance_time):
    engine = _ventilated(engine_factory)
    engine.give_drug_bolus("lidocaine", 500)
    advance_time(engine, 60.0, dt=1.0, monitors=False)
    assert engine.state.convulsions
    engine.give_drug_bolus("roc", 30)
    advance_time(engine, 150.0, dt=1.0, monitors=False)
    assert engine.state.twitch < 10 and engine.state.seizure_activity > 0.5
    assert not engine.state.convulsions
    assert engine.toxicity.metabolic_factor > 1  # Cerebral activity persists.


def test_large_overdose_depresses_circulation_before_myocardial_energy_is_exhausted(engine_factory, advance_time):
    engine = _ventilated(engine_factory)
    engine.give_drug_bolus("lidocaine", 2000)
    advance_time(engine, 60.0, dt=1.0, monitors=False)
    assert engine.hemo.state.perfusion_map < 10 and engine.state.intrinsic_co < 0.3
    assert engine.state.dbp <= engine.state.map <= engine.state.sbp
    assert engine.hemo.coronary.energy_reserve > 0.5
    assert engine.toxicity.conduction_block > 0.5
    hypoxia, energy_failure, _ = runtime_core.myocardial_substrate(engine)
    assert hypoxia > 0.65 and energy_failure < 0.3


def test_cerebral_oxygen_failure_suppresses_toxic_convulsions_despite_retained_drug(engine_factory, advance_time):
    engine = _ventilated(engine_factory)
    engine.give_drug_bolus("lidocaine", 500)
    advance_time(engine, 60.0, dt=1.0, monitors=False)
    assert engine.state.convulsions
    engine.set_rhythm("VFIB")
    advance_time(engine, 60.0, dt=1.0, monitors=False)
    assert engine.pk["lidocaine"].state.ce_neuro > 6
    assert engine.cerebral.cortical_function < 0.01
    assert engine.state.seizure_activity < 0.02 and not engine.state.convulsions


def test_lipid_rescue_gradually_reduces_cardiac_toxicity_during_supported_ventilation(engine_factory, advance_time):
    base = _ventilated(engine_factory)
    base.give_drug_bolus("lidocaine", 1100)
    advance_time(base, 30.0, dt=1.0, monitors=False)
    outcomes = []
    for rescue in (False, True):
        engine = copy.deepcopy(base) if not rescue else base
        engine.give_drug_bolus("midazolam", 5)
        if rescue:
            engine.give_lipid_emulsion(100)
            engine.set_lipid_infusion(17.5)
        advance_time(engine, 2.0, dt=1.0, monitors=False)
        if rescue:
            assert engine.toxicity.lipid_effect < 0.01
        advance_time(engine, 208.0, dt=1.0, monitors=False)
        outcomes.append((
            engine.hemo.state.perfusion_map,
            engine.state.map,
            engine.toxicity.conduction_block,
            engine.toxicity.contractility_loss,
        ))
    assert outcomes[1][0] > outcomes[0][0] + 10
    assert outcomes[1][1] > outcomes[0][1]
    assert 0.3 < outcomes[1][2] < outcomes[0][2]  # Rescue leaves substantial toxicity.
    assert outcomes[1][3] < outcomes[0][3] - 0.15


@pytest.mark.clinical
def test_lidocaine_post_distribution_kinetics_and_subconvulsive_infusions(patient_factory):
    """Tucker and Boas 1971 (3 mg/kg over 3 min [n=5] or 19 min [n=1]) and Rowland 1971 (110 mg bolus + 0.75 mg/min)."""
    patient = patient_factory(age=30, weight=69, height=175, sex="male")
    pk = LidocainePK(patient)
    # The Foong 2025 model relates HCl dose to base plasma concentration; Tucker's mean was 0.93 L/min.
    assert 0.85 < pk.cl1 < 1.05
    pk.step(60.0, 110.0 / 60.0)
    for minute in range(2, 241):
        pk.step(60.0, (0.75 / 60.0) if 31 <= minute <= 150 else 0.0)
        if minute == 150:
            plateau_hcl = pk.state.c1 / 0.8654  # Rowland reported concentrations as the HCl salt.
    assert 0.80 < plateau_hcl < 1.20 and pk.state.c1 / 0.8654 < 0.40

    for minutes, weight in ((3, 69), (19, 75)):
        pt = patient_factory(age=30, weight=weight, height=175, sex="male")
        lido = LidocainePK(pt)
        tox = LocalAnestheticToxicity(weight)
        duration = minutes * 60
        rate_mg_s = 3.0 * weight / duration
        c1_10m = c1_30m = peak_c1 = 0.0
        convulsed = False
        for second in range(1, max(duration + 60, 1800) + 1):
            lido.step(1.0, rate_mg_s if second <= duration else 0.0)
            _step(tox, seconds=1.0, neural_ce=lido.state.ce_neuro, cardiac_ce=lido.state.ce_cv)
            c1 = lido.state.c1
            peak_c1 = max(peak_c1, c1)
            convulsed = convulsed or (tox.convulsion_intensity > 0.2)
            if second == 600:
                c1_10m = c1
            elif second == 1800:
                c1_30m = c1
        assert not convulsed
        if minutes == 3:
            assert 2.4 < c1_10m < 3.6 and 1.1 < c1_30m < 1.9
        else:
            assert 2.8 < peak_c1 < 4.0


@pytest.mark.clinical
def test_awake_convulsive_infusion_raises_rate_and_pressure_then_recovers(engine_factory, advance_time):
    """Foldes 1960 (0.5 mg/kg/min for 12.8 min) and Jorfeldt 1968: HR and pressure rise before
    convulsions, sustained convulsions raise lactate, and symptoms recover after stopping."""
    engine = engine_factory(
        age=28, weight=70, height=175, sex="male",
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
    )
    base_hr, base_sbp, base_lactate = engine.state.hr, engine.state.sbp, engine.state.lactate
    engine.set_drug_rate("lidocaine", 30.0)
    pre_hr = pre_sbp = peak_hr = 0.0
    peak_lactate = base_lactate
    convulsed = False
    for second in range(2, 768 + 120 + 1, 2):
        if second == 770:
            engine.set_drug_rate("lidocaine", 0.0)
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        if not convulsed and not engine.state.convulsions:
            pre_hr = max(pre_hr, engine.state.hr)
            pre_sbp = max(pre_sbp, engine.state.sbp)
        peak_hr = max(peak_hr, engine.state.hr)
        peak_lactate = max(peak_lactate, engine.state.lactate)
        convulsed = convulsed or engine.state.convulsions
    # Fast-forward quiet mid-washout (15 min) via LidocainePK before final coupled settle.
    lido_pk = engine.pk["lidocaine"]
    for _ in range(90):
        lido_pk.step(10.0, 0.0)
    advance_time(engine, 120.0, dt=2.0, monitors=False)
    assert convulsed
    assert pre_hr > base_hr * 1.10 and pre_sbp > base_sbp * 1.10
    assert peak_hr > base_hr * 1.15
    assert peak_lactate > base_lactate + 1.0
    assert not engine.state.convulsions and engine.state.loc < 0.05


@pytest.mark.clinical
def test_one_hour_overdose_in_hfref_stays_in_sinus_rhythm_and_recovers(engine_factory, advance_time):
    """Armstrong 1988: 2 g over 1 h causes hypotension and coma in sinus rhythm.

    With linear kinetics and moderate HFrEF, the model clears lidocaine faster
    than in that case report (3.8 h total half-life at EF 15%).
    """
    engine = engine_factory(
        age=68, weight=74, height=172, sex="male", heart_failure="hfref",
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
    )
    engine.set_airway_mode("ETT")
    engine.set_fgf(2, 4)
    engine.set_vent_settings(mode="VCV", rr=12, vt=0.50, peep=5, ie="1:2")
    engine.set_vent_power(False)
    engine.set_drug_rate("lidocaine", 2000.0 / 74.0)
    lido_pk = engine.pk["lidocaine"]
    midaz_pk = engine.pk["midazolam"]
    lido_rate = engine.infusion_rates["lidocaine"]
    co_ref = max(0.5, engine.hemo.base_co_l_min / engine.hemo.failure.output_factor)
    bv0 = engine.hemo.blood_volume_0

    def _assert_sinus(*, check_no_convulsions: bool = False) -> None:
        rhythm = displayed_rhythm(
            engine.hemo.rhythm_type, engine.hemo.coronary.energy_failure, engine.toxicity.conduction_block,
        )
        assert rhythm == "Sinus rhythm"
        if check_no_convulsions:
            assert not engine.state.convulsions

    def _fast_forward_coupled(minutes: int, rate_mg_s: float) -> None:
        for _ in range(minutes * 6):
            lido_pk.step(10.0, rate_mg_s)
            midaz_pk.step(10.0, 0.0)
            engine.toxicity.step(
                10.0,
                neural_ce=lido_pk.state.ce_neuro,
                cardiac_ce=lido_pk.state.ce_cv,
                ph=engine.state.ph,
                propofol_ce=0.0,
                midazolam_ce=midaz_pk.state.ce,
                mac_sevo=0.0,
                motor_strength=1.0,
                cortical_function=1.0,
                hr=engine.hemo.state.hr,
            )
            st = engine.hemo.step(
                10.0, 0.0, 0.0, engine.state.nore_ce, -2.0, engine.state.pa_co2, engine.state.pao2,
                sodium_block=engine.toxicity.conduction_block,
                toxic_contractility_loss=engine.toxicity.contractility_loss,
                crisis_hr=engine.toxicity.heart_rate_increase,
                crisis_svr=engine.toxicity.svr_increase,
                cns_depression=engine.toxicity.neural_depression,
            )
            lido_pk.update_hemodynamics(
                engine.hemo.blood_volume / bv0,
                st.co / co_ref,
                engine.hemo.renal_perfusion,
                blood_volume_l=bv0 / 1000.0,
            )
            _assert_sinus()

    # Keep full-engine wiring through the first 5 min, then fast-forward the quiet middle ramp (min 6..58)
    # via coupled PK + toxicity + hemodynamics before full-engine checks at min 60 and min 75.
    for _ in range(5):
        advance_time(engine, 60.0, dt=5.0, monitors=False)
        _assert_sinus()
    _fast_forward_coupled(54, lido_rate)
    engine.set_vent_power(True)
    advance_time(engine, 60.0, dt=5.0, monitors=False)
    _assert_sinus()
    map_60m = engine.state.map
    engine.set_drug_rate("lidocaine", 0.0)

    _fast_forward_coupled(14, 0.0)
    advance_time(engine, 60.0, dt=5.0, monitors=False)
    _assert_sinus()
    c1_75m = lido_pk.state.c1
    loc_75m = engine.state.loc
    engine.give_drug_bolus("midazolam", 5)
    advance_time(engine, 60.0, dt=5.0, monitors=False)
    _assert_sinus(check_no_convulsions=True)

    # Advance quiet washout windows via PK directly, checking full engine around the 120-min
    # midazolam redose and final 240-min recovery endpoint.
    for _ in range(43):
        lido_pk.step(60.0, 0.0)
        midaz_pk.step(60.0, 0.0)
    engine.give_drug_bolus("midazolam", 5)
    advance_time(engine, 30.0, dt=5.0, monitors=False)
    _assert_sinus(check_no_convulsions=True)
    for _ in range(119):
        lido_pk.step(60.0, 0.0)
        midaz_pk.step(60.0, 0.0)
    advance_time(engine, 30.0, dt=5.0, monitors=False)
    _assert_sinus(check_no_convulsions=True)

    assert 45 < map_60m < 75
    assert 14.5 < c1_75m < 20.5 and loc_75m > 0.7
    # Recovery follows the model's faster washout, not Armstrong's 3.8 h total half-life.
    assert lido_pk.state.c1 < 5.0
    assert engine.state.loc < 0.05 and engine.toxicity.respiratory_drive > 0.95


@pytest.mark.clinical
def test_volunteer_lipid_protocol_reduces_effective_lidocaine_auc(patient_factory):
    """Heinonen 2015: lipid reduces 30-min unentrapped lidocaine AUC by 23%
    (from larger tissue distribution plus ~6% plasma entrapment), modeled here
    as reduced effect-site input.

    Both arms receive 1.5 mL/kg over 1 min before 1 mg/kg lidocaine,
    then 0.25 mL/kg/min of the same study fluid for 30 min.
    """
    patient = patient_factory(age=25, weight=75, height=180, sex="male")
    bolus_ml = 1.5 * 75
    infusion_ml_min = 0.25 * 75
    aucs = []
    for use_lipid in (False, True):
        hemo = HemodynamicModel(patient)
        lido = LidocainePK(patient)
        tox = LocalAnestheticToxicity(75.0)
        base_bv = hemo.blood_volume_0
        base_co = hemo.base_co_l_min / hemo.failure.output_factor
        for _ in range(60):
            if use_lipid:
                hemo.add_volume(bolus_ml / 60.0, retention_fraction=0.25, label="lipid")
                tox.add_lipid(bolus_ml / 60.0)
            else:
                hemo.add_volume(bolus_ml / 60.0, label="crystalloid")
            state = hemo.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
            hemo.fluids.step(
                1.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
                renal_perfusion=hemo.renal_perfusion, hepatic_function=1.0,
                oxygen_supply=1.0, epinephrine=0.0,
            )
            lido.update_hemodynamics(
                hemo.blood_volume / base_bv, state.co / base_co, hemo.renal_perfusion,
                blood_volume_l=base_bv / 1000.0,
            )
            tox.step_lipid(1.0, lido.circulation)
            lido.effect_input_fraction = tox.effect_input_fraction
            lido.step(1.0, 0.0)
        if use_lipid:
            assert tox.total_lipid_ml == pytest.approx(bolus_ml)
        else:
            assert hemo.total_crystalloid_in_ml == pytest.approx(bolus_ml)

        lido.state.c1 += 75.0 / lido.v1
        auc = 0.0
        for _ in range(1800):
            if use_lipid:
                hemo.add_volume(infusion_ml_min / 60.0, retention_fraction=0.25, label="lipid")
                tox.add_lipid(infusion_ml_min / 60.0)
            else:
                hemo.add_volume(infusion_ml_min / 60.0, label="crystalloid")
            state = hemo.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
            hemo.fluids.step(
                1.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
                renal_perfusion=hemo.renal_perfusion, hepatic_function=1.0,
                oxygen_supply=1.0, epinephrine=0.0,
            )
            lido.update_hemodynamics(
                hemo.blood_volume / base_bv, state.co / base_co, hemo.renal_perfusion,
                blood_volume_l=base_bv / 1000.0,
            )
            tox.step_lipid(1.0, lido.circulation)
            lido.effect_input_fraction = tox.effect_input_fraction
            lido.step(1.0, 0.0)
            auc += lido.state.c1 * tox.effect_input_fraction / 60.0
        total_ml = tox.total_lipid_ml if use_lipid else hemo.total_crystalloid_in_ml
        assert total_ml == pytest.approx(bolus_ml + infusion_ml_min * 30)
        aucs.append(auc)
    reduction = 1.0 - aucs[1] / aucs[0]
    assert 0.19 < reduction < 0.26


@pytest.mark.invariant
def test_lipid_is_delivered_over_time_accounted_as_fluid_and_sheds_proportionally(engine_factory, advance_time):
    engine = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=7), start=True,
    )
    engine.set_airway_mode("ETT")
    engine.set_fgf(10, 0)
    engine.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5, ie="1:2")
    engine.set_vent_power(True)

    bolus_arm = copy.deepcopy(engine)
    infusion_arm = copy.deepcopy(engine)
    bolus_arm.give_lipid_emulsion(100.0)
    infusion_arm.set_lipid_infusion(40.0)
    advance_time(bolus_arm, 150.0, dt=1.0, monitors=False)
    advance_time(infusion_arm, 150.0, dt=1.0, monitors=False)
    infusion_arm.set_lipid_infusion(0.0)
    assert bolus_arm.hemo.blood_volume == pytest.approx(infusion_arm.hemo.blood_volume, abs=1e-6)
    assert bolus_arm.hemo.fluids.ecf_l == pytest.approx(infusion_arm.hemo.fluids.ecf_l, abs=1e-6)
    lipid_before = bolus_arm.toxicity.lipid_ml
    bv_before = bolus_arm.hemo.blood_volume
    bolus_arm.hemo.add_volume(-1000.0)
    advance_time(bolus_arm, 0.1, dt=0.1, monitors=False)
    assert bolus_arm.toxicity.lipid_ml / lipid_before == pytest.approx(
        (bv_before - 1000.0) / bv_before, rel=1e-3
    )

    engine.give_lipid_emulsion(100)
    engine.set_lipid_infusion(17.5)
    advance_time(engine, 1.0, dt=1.0, monitors=False)
    assert 0 < engine.toxicity.total_lipid_ml < 2
    advance_time(engine, 149.0, dt=1.0, monitors=False)
    assert engine.toxicity.total_lipid_ml == pytest.approx(143.75)
    assert engine.hemo.total_colloid_in_ml == pytest.approx(143.75)
    assert engine.toxicity.lipid_effect > 0
    engine.set_lipid_infusion(0)
    given = engine.toxicity.total_lipid_ml
    advance_time(engine, 10.0, dt=1.0, monitors=False)
    assert engine.toxicity.total_lipid_ml == given
    for invalid in (math.nan, math.inf, -1):
        with pytest.raises(ValueError):
            engine.set_lipid_infusion(invalid)


@pytest.mark.clinical
def test_bupivacaine_ropivacaine_pk_and_epidural_absorption(patient_factory):
    """Bupivacaine and ropivacaine arterial 3-compartment PK (Olofsen 2008 levobupivacaine/ropivacaine model) and biphasic epidural absorption."""
    from anasim.patient.pk_models import BupivacainePK, RopivacainePK

    pt = patient_factory(age=50, weight=70, height=170, sex="male")
    bupi = BupivacainePK(pt)
    ropi = RopivacainePK(pt)
    assert bupi.v1 == pytest.approx(6.85, rel=0.05)
    assert ropi.v1 == pytest.approx(6.85, rel=0.05)
    assert bupi.v3 > ropi.v3 * 1.5  # Olofsen 2008: Vdss ~67 vs ~45 L

    # Epinephrine slows fast epidural systemic absorption.
    b_plain, b_epi = BupivacainePK(pt), BupivacainePK(pt)
    b_plain.add_epidural_dose(100.0, with_epinephrine=False)
    b_epi.add_epidural_dose(100.0, with_epinephrine=True)
    peak_plain = peak_epi = 0.0
    for _ in range(1800):
        b_plain.step(1.0, 0.0)
        b_epi.step(1.0, 0.0)
        peak_plain = max(peak_plain, b_plain.state.c1)
        peak_epi = max(peak_epi, b_epi.state.c1)
    assert 0.5 < peak_plain < 2.2
    assert peak_epi < peak_plain * 0.85


@pytest.mark.clinical
def test_bupivacaine_ropivacaine_cc_cns_margins_rate_and_pregnancy():
    """Comparative local anesthetic CC/CNS margins, rate-dependent bupivacaine block (guinea pig
    Clarkson and Hondeghem 1985), and pregnancy cardiotoxicity sensitivity (ovine Morishima 1985; Neal 2018)."""
    # At 4.5 mcg/mL, bupivacaine causes severe conduction block + seizures, ropivacaine milder, lidocaine neither.
    t_lido, t_ropi, t_bupi = LocalAnestheticToxicity(70), LocalAnestheticToxicity(70), LocalAnestheticToxicity(70)
    for _ in range(120):
        _step(t_lido, seconds=1.0, neural_ce=4.5, cardiac_ce=4.5)
        _step(t_ropi, seconds=1.0, ropivacaine_neuro_ce=4.5, ropivacaine_cv_ce=4.5)
        _step(t_bupi, seconds=1.0, bupivacaine_neuro_ce=4.5, bupivacaine_cv_ce=4.5)
    assert t_lido.seizure_activity == 0.0 and t_lido.conduction_block == 0.0
    assert t_bupi.seizure_activity > 0.7 and t_bupi.conduction_block > 0.25
    assert t_bupi.conduction_block > t_ropi.conduction_block + 0.20

    # Rate-dependent bupivacaine block: tachycardia worsens conduction block.
    slow, fast = LocalAnestheticToxicity(70), LocalAnestheticToxicity(70)
    for _ in range(60):
        _step(slow, seconds=1.0, bupivacaine_cv_ce=4.5, hr=55.0)
        _step(fast, seconds=1.0, bupivacaine_cv_ce=4.5, hr=145.0)
    assert fast.conduction_block > slow.conduction_block + 0.15

    # Pregnancy lowers AAG (Wulf 1991; Dallmann 2017), raising unbound LA exposure for both
    # cardiac and CNS endpoints (including lidocaine) smoothly across gestational age.
    nonpreg = LocalAnestheticToxicity(70, pregnant=False, gestational_age_weeks=0.0)
    early_preg = LocalAnestheticToxicity(70, pregnant=True, gestational_age_weeks=8.0)
    term_preg = LocalAnestheticToxicity(70, pregnant=True, gestational_age_weeks=39.0)
    for _ in range(60):
        _step(nonpreg, seconds=1.0, bupivacaine_neuro_ce=2.6, bupivacaine_cv_ce=4.0)
        _step(early_preg, seconds=1.0, bupivacaine_neuro_ce=2.6, bupivacaine_cv_ce=4.0)
        _step(term_preg, seconds=1.0, bupivacaine_neuro_ce=2.6, bupivacaine_cv_ce=4.0)
    assert nonpreg.conduction_block < early_preg.conduction_block < term_preg.conduction_block
    assert term_preg.conduction_block > nonpreg.conduction_block + 0.08
    assert term_preg.seizure_activity > nonpreg.seizure_activity + 0.10
    assert math.isfinite(LocalAnestheticToxicity(math.nan).weight)


@pytest.mark.clinical
def test_lipid_partitioning_follows_lipophilicity():
    """Lipid partitioning follows lipophilicity (volunteer levobupivacaine/ropivacaine PK in
    Dureau 2016; in vitro whole human serum in Ruan 2012)."""
    tox = LocalAnestheticToxicity(70)
    tox.add_lipid(200.0)
    for _ in range(180):
        tox.step_lipid(1.0, 1.0)
    f_bupi = tox.effect_input_fraction_for("bupivacaine")
    f_ropi = tox.effect_input_fraction_for("ropivacaine")
    f_lido = tox.effect_input_fraction_for("lidocaine")
    assert f_bupi < f_ropi < f_lido < 1.0


@pytest.mark.clinical
def test_asra_vasopressin_and_high_dose_epinephrine_harm_in_bupivacaine_last(engine_factory, advance_time):
    """Neal 2018 (ASRA practice advisory), Di Gregorio 2009 (rat vasopressin pulmonary edema and
    lactic acidosis), and Hiller 2009 (rat high-dose epinephrine impairment during lipid rescue):
    vasopressin worsens pulmonary edema and lactic acidosis and high-dose epinephrine worsens
    conduction block during bupivacaine LAST resuscitation."""
    ctrl = _ventilated(engine_factory)
    ctrl.trigger_last_crisis("bupivacaine", 75.0)
    advance_time(ctrl, 30.0, dt=1.0, monitors=False)
    vaso = copy.deepcopy(ctrl)
    epi_hi = copy.deepcopy(ctrl)
    for eng in (ctrl, vaso, epi_hi):
        eng.set_chest_compressions(True)
        eng.give_drug_bolus("midazolam", 5.0)
        eng.give_lipid_emulsion(100.0)
        eng.set_lipid_infusion(17.5)
    vaso.give_drug_bolus("vaso", 40.0)
    epi_hi.give_drug_bolus("epi", 1000.0)
    for eng in (ctrl, vaso, epi_hi):
        advance_time(eng, 180.0, dt=1.0, monitors=False)
    assert vaso.toxicity.vaso_last_harm > 0.3
    assert vaso.state.lung_water > ctrl.state.lung_water + 0.4
    assert vaso.state.lactate > ctrl.state.lactate + 0.45
    assert epi_hi.toxicity.epi_last_harm > 0.3
    assert epi_hi.toxicity.conduction_block > ctrl.toxicity.conduction_block
    assert vaso.toxicity.active is True


def test_epidural_intravascular_injection_and_epinephrine_test_dose(engine_factory, advance_time):
    """Accidental intravascular epidural test dose produces systemic bupivacaine exposure without
    neuraxial block and triggers immediate epi test-dose tachycardia."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=3), start=True)
    hr0 = eng.state.hr
    eng.give_epidural_bolus(
        drug="bupivacaine", volume_ml=3.0, concentration_pct=0.5,
        with_epinephrine=True, accidental_intravascular=True,
    )
    advance_time(eng, 45.0, dt=1.0, monitors=False)
    assert eng.state.hr > hr0 + 12.0  # 15 mcg IV epi positive test dose
    assert eng.neuraxial.sensory_level == 0.0  # No neuraxial block from IV injection
    assert eng.state.bupivacaine_ce > 0.5


def test_naloxone_reverses_morphine_apnea_with_withdrawal_surge_and_renarcotization(engine_factory, advance_time):
    """Naloxone reverses morphine respiratory depression with a sympathetic surge, followed by renarcotization."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=2), start=True)
    eng.set_airway_mode("Mask")
    eng.set_fgf(10.0, 0.0, 0.0)
    eng.give_drug_bolus("morphine", 40.0)
    advance_time(eng, 900.0, dt=2.0, monitors=False)
    rr_depressed = eng.state.rr
    paco2_depressed = eng.state.pa_co2
    assert rr_depressed < 6.0 and paco2_depressed > 52.0

    hr_pre = eng.state.hr
    eng.give_drug_bolus("naloxone", 0.4)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    assert eng.state.rr > rr_depressed + 4.0
    assert eng.state.hr > hr_pre + 5.0  # Acute sympathetic reversal surge
    rr_reversed = eng.state.rr

    # Wait 75 min: naloxone clears faster than morphine -> renarcotization.
    morph_pk = eng.pk["morphine"]
    nal_pk = eng.pk["naloxone"]
    for _ in range(73):
        morph_pk.step(60.0, 0.0)
        nal_pk.step(60.0, 0.0)
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    assert eng.state.naloxone_ce < 0.45
    assert eng.state.rr < rr_reversed - 2.0


def test_high_dose_fentanyl_rigidity_blocks_intubation_until_roc_or_naloxone(engine_factory, advance_time):
    """Rapid high-dose fentanyl triggers chest-wall and glottic rigidity that rocuronium or naloxone relieves."""
    from anasim.core.clinical_actions import check_intubation

    rig = engine_factory(config=SimulationConfig(mode="awake", rng_seed=5), start=True)
    rig.set_airway_mode("Mask")
    rig.set_fgf(10.0, 0.0, 0.0)
    rig.give_drug_bolus("fentanyl", 750.0)
    advance_time(rig, 120.0, dt=1.0, monitors=False)
    assert rig.state.opioid_rigidity > 0.55
    assert rig.state.muscle_rigidity is True
    assert rig.opioid_toxicity.glottic_obstruction > 0.50
    fb = check_intubation(rig)
    assert fb is not None and fb.blocked and fb.code == "opioid_rigidity_blocked"

    rig_nal = copy.deepcopy(rig)
    rig.give_drug_bolus("roc", 70.0)
    advance_time(rig, 90.0, dt=1.0, monitors=False)
    assert rig.state.opioid_rigidity < 0.15
    assert rig.opioid_toxicity.glottic_obstruction < 0.15

    rig_nal.give_drug_bolus("naloxone", 0.8)
    advance_time(rig_nal, 120.0, dt=1.0, monitors=False)
    assert rig_nal.state.opioid_rigidity < 0.15


@pytest.mark.clinical
def test_flumazenil_reverses_midazolam_and_permits_resedation(engine_factory, advance_time):
    """Flumazenil rapidly reverses loaded midazolam hypnosis and permits resedation as flumazenil clears (Klotz and Kanto 1988)."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=4), start=True)
    eng.set_airway_mode("Mask")
    eng.set_fgf(10.0, 0.0, 0.0)
    eng.give_drug_bolus("midazolam", 15.0)
    eng.set_drug_rate("midazolam", 60.0)
    midaz_pk = eng.pk["midazolam"]
    flum_pk = eng.pk["flumazenil"]
    midaz_rate = eng.infusion_rates["midazolam"]
    for _ in range(58):
        midaz_pk.step(60.0, midaz_rate)
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    eng.set_drug_rate("midazolam", 0.0)
    loc_sedated = eng.state.loc
    bis_sedated = eng.state.bis
    assert loc_sedated > 0.65 and bis_sedated < 75.0

    eng.give_drug_bolus("flumazenil", 0.2)
    advance_time(eng, 120.0, dt=1.0, monitors=False)
    loc_reversed = eng.state.loc
    bis_reversed = eng.state.bis
    assert loc_reversed < 0.25 and bis_reversed > bis_sedated + 12.0

    # Short-lived flumazenil (t1/2 ~53 min) clears faster than loaded midazolam over 90 min.
    for _ in range(88):
        midaz_pk.step(60.0, 0.0)
        flum_pk.step(60.0, 0.0)
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    assert eng.state.flumazenil_ce < 1.0
    assert eng.state.loc > loc_reversed + 0.08
    assert eng.state.bis < bis_reversed - 1.5


def test_flumazenil_unmasks_midazolam_suppressed_last_convulsions(engine_factory, advance_time):
    """Flumazenil unmasks LAST convulsions previously suppressed by midazolam."""
    last_eng = _ventilated(engine_factory)
    last_eng.give_drug_bolus("lidocaine", 300.0)
    advance_time(last_eng, 45.0, dt=1.0, monitors=False)
    assert last_eng.state.convulsions
    last_eng.give_drug_bolus("midazolam", 8.0)
    advance_time(last_eng, 60.0, dt=1.0, monitors=False)
    assert not last_eng.state.convulsions
    last_eng.give_drug_bolus("flumazenil", 1.0)
    advance_time(last_eng, 45.0, dt=1.0, monitors=False)
    assert last_eng.state.convulsions and last_eng.state.seizure_activity > 0.5


@pytest.mark.invariant
def test_renal_impairment_slows_magnesium_clearance_without_sid_shift(engine_factory, advance_time):
    """Renal impairment slows MgSO4 clearance while electroneutral MgSO4 preserves arterial pH."""
    norm = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, renal_function=1.0)
    ckd = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, renal_function=0.2)
    ph0 = norm.state.ph
    for eng in (norm, ckd):
        eng.give_magnesium_sulfate(4.0)
        advance_time(eng, 300.0, dt=5.0, monitors=False)
        for _ in range(110):
            eng.hemo.fluids.step(
                30.0, ph=eng.state.ph, paco2=eng.state.pa_co2,
                resting_paco2=eng.resp.paco2_setpoint,
                renal_function=eng.patient.renal_function,
                renal_perfusion=eng.hemo.renal_perfusion,
                hepatic_function=eng.patient.hepatic_function,
                oxygen_supply=1.0, epinephrine=0.0, temp_c=eng.state.temp_c,
            )
        eng.resp.sync_fluid_balance_now(eng.hemo.hb_conc, eng.hemo.get_hematocrit(), eng.hemo.blood_volume)
        advance_time(eng, 10.0, dt=5.0, monitors=False)
    assert ckd.state.magnesium > norm.state.magnesium + 0.15
    assert abs(norm.state.ph - ph0) < 0.02


def test_severe_hypermagnesemia_paralysis_extubation_warning_and_calcium_reversal(engine_factory, advance_time):
    """Severe hypermagnesemia causes presynaptic paralysis, pharyngeal weakness, unsafe-extubation
    warning, and cardiac conduction block relieved by IV CaCl2."""
    from anasim.core.clinical_actions import check_airway_removal

    tox = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    tox.set_airway_mode("ETT")
    tox.give_magnesium_sulfate(24.0)
    advance_time(tox, 240.0, dt=1.0, monitors=False)
    assert tox.state.magnesium > 6.5
    assert tox.state.twitch < 40.0
    assert tox.tof_pd.pharyngeal_tone_fraction() < 0.85
    warn = check_airway_removal(tox)
    assert warn is not None and warn.code == "unsafe_airway_removal"
    assert "neuromuscular recovery is incomplete" in warn.message
    assert tox.hemo.magnesium_block > 0.15
    abg = tox.draw_blood_gas()
    assert abg.magnesium == pytest.approx(tox.state.magnesium, abs=0.15)
    block_pre = tox.hemo.magnesium_block
    twitch_pre = tox.state.twitch
    tox.give_calcium_chloride(2000.0)
    advance_time(tox, 90.0, dt=1.0, monitors=False)
    assert tox.hemo.magnesium_block < block_pre
    assert tox.state.twitch > twitch_pre


def test_methemoglobinemia_spo2_gap_and_methylene_blue_rescue(engine_factory, advance_time):
    """Benzocaine MetHb lowers ABG fractional SaO2 while SpO2 plateaus near 85%; methylene blue rescues MetHb."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True)
    eng.set_fgf(10.0, 0.0, 0.0)
    advance_time(eng, 180.0, dt=5.0, monitors=False)
    advance_time(eng, 15.0, dt=1.0, monitors=True)
    assert eng.state.pao2 > 400.0 and eng.state.spo2 > 98.0

    eng.trigger_methemoglobinemia("benzocaine", severity=1.1)
    advance_time(eng, 60.0, dt=2.0, monitors=False)
    assert eng.state.methb_pct > 2.0
    # Fast-forward benzocaine MetHb accumulation via MethemoglobinModel, then settle full engine + monitors.
    for _ in range(106):
        eng.methemoglobin.step(10.0, methylene_blue_ce=0.0, circulation=1.0)
    advance_time(eng, 60.0, dt=2.0, monitors=False)
    advance_time(eng, 20.0, dt=1.0, monitors=True)
    assert 25.0 < eng.state.methb_pct < 50.0
    assert eng.state.pao2 > 350.0  # PaO2 remains high on 100% O2
    # Fractional SaO2 drops roughly linearly with MetHb while 2-wavelength SpO2 plateaus near ~85%.
    assert eng.state.sao2 < 75.0
    assert 82.0 <= eng.state.spo2 <= 89.0
    abg = eng.draw_blood_gas()
    assert abg.methb_pct == pytest.approx(eng.state.methb_pct, abs=0.5)
    assert abg.sao2 < 75.0 and abg.pao2 > 350.0

    # Methylene blue 1.5 mg/kg clears MetHb substantially over 60 min (optical dip tested separately below).
    methb_pre = eng.state.methb_pct
    eng.give_drug_bolus("methylene_blue", 1.5 * eng.patient.weight)
    advance_time(eng, 60.0, dt=5.0, monitors=False)
    assert eng.state.methb_pct < methb_pre
    mb_pk = eng.pk["methylene_blue"]
    for _ in range(54 * 6):
        mb_pk.step(10.0, 0.0)
        eng.methemoglobin.step(10.0, methylene_blue_ce=mb_pk.state.ce, circulation=1.0)
    advance_time(eng, 300.0, dt=5.0, monitors=False)
    assert eng.state.methb_pct < methb_pre * 0.45
    assert eng.state.sao2 > 85.0


@pytest.mark.invariant
def test_vasopressin_does_not_latch_last_harm_after_resolution():
    """Sub-threshold or resolved LAST does not permanently latch vasopressin harm."""
    tox = LocalAnestheticToxicity(70)
    for _ in range(30):
        _step(tox, seconds=1.0, bupivacaine_neuro_ce=4.5, bupivacaine_cv_ce=4.5, vaso_ce=40.0)
    assert tox.vaso_last_harm > 0.2
    for _ in range(900):
        _step(tox, seconds=1.0, vaso_ce=0.0)
    harm_before_vaso = tox.vaso_last_harm
    assert harm_before_vaso < 0.01
    for _ in range(60):
        _step(tox, seconds=1.0, vaso_ce=40.0)
    assert tox.vaso_last_harm < harm_before_vaso and tox.vaso_lactate_mmol_kg_min < 1e-4


@pytest.mark.invariant
def test_zero_flow_arrest_pauses_last_and_opioid_rigidity_progression():
    """Zero-flow circulation pauses LAST channel/pressor-harm progression and opioid rigidity onset."""
    from anasim.physiology.toxicity import OpioidToxicityModel

    tox0 = LocalAnestheticToxicity(70)
    tox0.step(
        30.0, neural_ce=0.0, cardiac_ce=0.0, ph=7.4, propofol_ce=0.0, midazolam_ce=0.0,
        mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0,
        bupivacaine_neuro_ce=6.0, bupivacaine_cv_ce=6.0, epi_ce=40.0, vaso_ce=40.0,
        circulation=0.0,
    )
    assert tox0._bupi_channel_ce == 0.0 and tox0.vaso_last_harm == 0.0 and tox0.epi_last_harm == 0.0

    op0 = OpioidToxicityModel()
    op0.step(
        30.0, fentanyl_ce=15.0, remi_ce=0.0, opioid_ce_raw=15.0,
        naloxone_ce=0.0, muscle_strength=1.0, circulation=0.0,
    )
    assert op0.glottic_obstruction == 0.0 and op0.central_rigidity == 0.0


@pytest.mark.invariant
def test_stop_last_crisis_resets_la_lipid_epidural_and_metabolism(engine_factory, advance_time):
    """stop_last_crisis resets dual-LA, lipid infusion/boluses, effect_input_fraction,
    epidural infusion, and thermal metabolism."""
    eng = _ventilated(engine_factory)
    eng.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(eng, 20.0, dt=1.0, monitors=False)
    eng.place_epidural(True)
    eng.set_epidural_infusion(12.0, drug="bupivacaine")
    eng.give_drug_bolus("lidocaine", 400.0)
    eng.give_lipid_emulsion(100.0)
    eng.set_lipid_infusion(15.0)
    advance_time(eng, 15.0, dt=1.0, monitors=False)
    assert eng.pk["bupivacaine"].effect_input_fraction < 1.0

    eng.stop_last_crisis()
    assert eng.state.bupivacaine_ce == 0.0 and not eng.toxicity.active
    assert eng.lipid_infusion_ml_min == 0.0
    assert not any(inf.label == "lipid" for inf in eng.pending_infusions)
    for la_key in ("bupivacaine", "ropivacaine", "lidocaine"):
        assert eng.pk[la_key].effect_input_fraction == 1.0
    assert eng.neuraxial.epidural_infusion_ml_hr == 0.0
    assert eng.thermal.metabolic_factor < 1.3
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    assert eng.toxicity.seizure_activity < 0.05

    # stop_last_crisis preserves early-pregnancy gestational age rather than promoting to term (39 w).
    preg = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=12),
        start=True, sex="female", gestational_age_weeks=10.0,
    )
    preg.trigger_last_crisis("bupivacaine", 60.0)
    preg.stop_last_crisis()
    assert preg.toxicity.gestational_age_weeks == pytest.approx(10.0)


@pytest.mark.invariant
def test_last_magnesium_and_methb_step_size_invariance(engine_factory, advance_time):
    """Bupivacaine LAST with lipid rescue, MgSO4, and MetHb trajectories match across dt=0.2 and 2.0 s."""
    results = []
    for dt in (0.2, 2.0):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=dt, rng_seed=13, maintenance_fluid_ml_hr=0.0),
            start=True,
        )
        eng.set_airway_mode("ETT")
        eng.set_fgf(10.0, 0.0, 0.0)
        eng.set_vent_power(True)
        eng.trigger_last_crisis("bupivacaine", 80.0)
        eng.give_magnesium_sulfate(4.0)
        eng.trigger_methemoglobinemia("benzocaine", severity=0.8)
        advance_time(eng, 60.0, dt=dt, monitors=False)
        eng.give_drug_bolus("midazolam", 5.0)
        eng.give_lipid_emulsion(100.0)
        eng.set_lipid_infusion(15.0)
        eng.give_drug_bolus("methylene_blue", 105.0)
        advance_time(eng, 60.0, dt=dt, monitors=False)
        mb_dip = eng.methemoglobin.mb_optical_dip
        advance_time(eng, 120.0, dt=dt, monitors=False)
        results.append((eng, mb_dip))

    (fine, fine_dip), (coarse, coarse_dip) = results
    assert abs(coarse.state.bupivacaine_ce - fine.state.bupivacaine_ce) < 0.25
    assert abs(coarse.toxicity.conduction_block - fine.toxicity.conduction_block) < 0.06
    assert abs(coarse.state.magnesium - fine.state.magnesium) < 0.05
    assert abs(coarse.state.methb_pct - fine.state.methb_pct) < 0.8
    assert fine_dip > 1.0 and abs(coarse_dip - fine_dip) < 0.5


@pytest.mark.invariant
def test_methylene_blue_reductase_taper_is_smooth():
    """Methylene blue >7 mg/kg reductase ceiling transitions smoothly across the dose boundary."""
    mb_69, mb_71, mb_85 = MethemoglobinModel(70.0), MethemoglobinModel(70.0), MethemoglobinModel(70.0)
    for model, mg_kg in ((mb_69, 6.9), (mb_71, 7.1), (mb_85, 8.5)):
        model.trigger("benzocaine", severity=0.8, initial_fraction=0.50)
        model.record_methylene_blue_dose(mg_kg * 70.0)
        for _ in range(60):
            model.step(10.0, methylene_blue_ce=1.0, circulation=1.0)
    assert mb_85.methb_fraction - mb_69.methb_fraction > 0.08
    assert abs(mb_69.methb_fraction - mb_71.methb_fraction) < 0.02


@pytest.mark.invariant
def test_last_mixture_cardiotoxicity_is_smooth():
    """Lidocaine and trace bupivacaine mixture cardiotoxicity transitions smoothly under active lipid rescue."""
    t_lido = LocalAnestheticToxicity(70.0)
    t_mix = LocalAnestheticToxicity(70.0)
    t_lido.add_lipid(200.0)
    t_mix.add_lipid(200.0)
    for _ in range(30):
        t_lido.step_lipid(1.0, 1.0)
        t_mix.step_lipid(1.0, 1.0)
        t_lido.step(
            1.0, neural_ce=8.0, cardiac_ce=30.0, ph=7.4, propofol_ce=0.0, midazolam_ce=0.0,
            mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0,
        )
        t_mix.step(
            1.0, neural_ce=8.0, cardiac_ce=30.0, ph=7.4, propofol_ce=0.0, midazolam_ce=0.0,
            mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0, bupivacaine_cv_ce=0.1,
        )
    assert t_lido.conduction_block > 0.2 and t_lido.contractility_loss > 0.1
    assert abs(t_lido.conduction_block - t_mix.conduction_block) < 0.08
    assert abs(t_lido.contractility_loss - t_mix.contractility_loss) < 0.08


@pytest.mark.invariant
def test_naloxone_withdrawal_decay():
    """Naloxone withdrawal stress decays monotonically once opioid antagonism ends."""
    from anasim.physiology.toxicity import OpioidToxicityModel

    op = OpioidToxicityModel()
    for _ in range(60):
        op.step(1.0, fentanyl_ce=12.0, remi_ce=0.0, opioid_ce_raw=12.0, naloxone_ce=0.0, muscle_strength=1.0)
    for _ in range(30):
        op.step(1.0, fentanyl_ce=12.0, remi_ce=0.0, opioid_ce_raw=12.0, naloxone_ce=25.0, muscle_strength=1.0, surgical_stress=0.8)
    peak_w = op.withdrawal_surge
    assert peak_w > 0.1
    prev = peak_w
    for _ in range(180):
        op.step(1.0, fentanyl_ce=0.0, remi_ce=0.0, opioid_ce_raw=0.0, naloxone_ce=0.0, muscle_strength=1.0, surgical_stress=0.8)
        assert op.withdrawal_surge <= prev + 1e-9
        prev = op.withdrawal_surge
    assert prev < peak_w * 0.6


@pytest.mark.clinical
def test_two_site_la_protein_binding_matches_human_serum_ph_and_saturation():
    """McNamara 1981 (lidocaine 1.4 mcg/mL: fu 0.29 at pH 7.4 -> 0.36 at 7.2 -> 0.43 at 7.1),
    Routledge 1980 (3.0 mcg/mL: fu 0.302 +/- 0.055 SD), Denson 1984 / Coyle 1984 (bupivacaine
    pH 7.4 -> 7.0 ~1.84-2.0x at 1-3 mcg/mL vs ~1.25x at 20-40 mcg/mL after AAG saturation),
    Mazoit 1996, Taheri 2003, and Ruan 2012 (whole-serum lipid extraction preserved at pH 6.9).
    """
    from anasim.physiology.toxicity import (
        la_acidemia_free_multiplier,
        la_free_fraction,
    )

    # Lidocaine: McNamara 1981 and Routledge 1980.
    fu_lido_74 = la_free_fraction("lidocaine", 1.4, 7.40)
    fu_lido_72 = la_free_fraction("lidocaine", 1.4, 7.20)
    fu_lido_71 = la_free_fraction("lidocaine", 1.4, 7.10)
    assert 0.25 <= fu_lido_74 <= 0.35
    assert 1.18 <= fu_lido_72 / fu_lido_74 <= 1.32
    assert 1.32 <= fu_lido_71 / fu_lido_74 <= 1.52
    assert 0.25 <= la_free_fraction("lidocaine", 3.0, 7.40) <= 0.40

    # Bupivacaine: Denson 1984, Coyle 1984, Mazoit 1996.
    fu_bupi_1_74 = la_free_fraction("bupivacaine", 1.0, 7.40)
    fu_bupi_3_74 = la_free_fraction("bupivacaine", 3.0, 7.40)
    fu_bupi_20_74 = la_free_fraction("bupivacaine", 20.0, 7.40)
    assert 0.035 <= fu_bupi_1_74 <= 0.070
    assert fu_bupi_1_74 < fu_bupi_3_74 < fu_bupi_20_74
    m_bupi_low = la_acidemia_free_multiplier("bupivacaine", 2.0, 7.00)
    m_bupi_high = la_acidemia_free_multiplier("bupivacaine", 25.0, 7.00)
    assert 1.65 <= m_bupi_low <= 2.25
    assert 1.08 <= m_bupi_high <= 1.35
    assert m_bupi_low > m_bupi_high + 0.45

    # Ropivacaine: Taheri 2003 / Ruan 2012 (~94% bound at low concentrations, similar AAG pH shift).
    assert 0.04 <= la_free_fraction("ropivacaine", 1.0, 7.40) <= 0.08
    assert la_acidemia_free_multiplier("ropivacaine", 2.0, 7.00) > la_acidemia_free_multiplier("ropivacaine", 25.0, 7.00) + 0.45

    # Alkalemia does not double-count above pH 7.40 in the acidemic free-fraction multiplier.
    assert la_acidemia_free_multiplier("bupivacaine", 2.0, 7.55) == 1.0
    # Acidemia increases bupivacaine CNS seizure activity at threshold concentrations.
    t_norm, t_acid = LocalAnestheticToxicity(70.0), LocalAnestheticToxicity(70.0)
    _step(t_norm, seconds=30.0, bupivacaine_neuro_ce=2.6, ph=7.40)
    _step(t_acid, seconds=30.0, bupivacaine_neuro_ce=2.6, ph=7.05)
    assert t_acid.seizure_activity > t_norm.seizure_activity + 0.35


@pytest.mark.invariant
def test_flumazenil_alone_does_not_suppress_active_last_seizures(engine_factory, advance_time):
    """Flumazenil alone during active LAST neither suppresses seizures nor deepens coma."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
    base.trigger_last_crisis("bupivacaine", 60.0)
    advance_time(base, 25.0, dt=0.5, monitors=False)
    flum = copy.deepcopy(base)
    flum.give_drug_bolus("flumazenil", 1.0)
    advance_time(base, 30.0, dt=0.5, monitors=False)
    advance_time(flum, 30.0, dt=0.5, monitors=False)
    assert flum.state.flumazenil_ce > 5.0
    assert base.toxicity.seizure_activity > 0.15
    assert flum.toxicity.seizure_activity >= base.toxicity.seizure_activity - 0.02
    assert flum.toxicity.neural_depression <= base.toxicity.neural_depression + 0.05


@pytest.mark.invariant
def test_last_crisis_stays_active_without_dead_window_in_obesity(engine_factory, advance_time):
    """LAST crisis pending flag remains continuously active in obesity without a dead window."""
    ob = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=4),
        start=True, weight=130.0, height=170.0,
    )
    ob.trigger_last_crisis("bupivacaine", 75.0)
    for _ in range(30):
        advance_time(ob, 1.0, dt=1.0, monitors=False)
        assert ob.event_active("last_crisis")


@pytest.mark.invariant
def test_brain_death_clears_opioid_rigidity(engine_factory, advance_time):
    """Opioid rigidity clears during brain-dead zero-flow asystole rather than freezing permanently."""
    op = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=6), start=True)
    op.give_drug_bolus("fentanyl", 750.0)
    advance_time(op, 90.0, dt=1.0, monitors=False)
    assert op.state.opioid_rigidity > 0.4
    op.set_rhythm("ASYSTOLE")
    op.cerebral.anoxic_s = 700.0
    op.cerebral.cortical_injury = 1.0
    op.cerebral.brainstem_injury = 1.0
    advance_time(op, 60.0, dt=1.0, monitors=False)
    assert op.state.opioid_rigidity < 0.05


@pytest.mark.invariant
def test_methylene_blue_optical_spo2_dip_is_continuous_at_zero_dose(engine_factory, advance_time):
    """Infinitesimal methylene blue boluses produce negligible optical SpO2 dip without a step cliff at 0+."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=7), start=True)
    advance_time(eng, 5.0, dt=1.0)
    spo2_before = eng.state.spo2
    for _ in range(5):
        eng.give_drug_bolus("methylene_blue", 1e-12)
    advance_time(eng, 5.0, dt=1.0)
    assert eng.methemoglobin.mb_optical_dip < 1e-6
    assert abs(eng.state.spo2 - spo2_before) < 0.05


def test_naloxone_promptly_reverses_fentanyl_respiratory_depression(engine_factory, advance_time):
    """Naloxone promptly clears fentanyl-induced respiratory depression without prolonged lag."""
    op_ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=33), start=True)
    op_ctrl.give_drug_bolus("fentanyl", 400.0)
    advance_time(op_ctrl, 150.0, dt=1.0, monitors=False)
    assert op_ctrl.resp.state.apnea or op_ctrl.state.rr < 7.0
    op_nal = copy.deepcopy(op_ctrl)
    op_nal.give_drug_bolus("naloxone", 0.4)
    advance_time(op_ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(op_nal, 60.0, dt=1.0, monitors=False)
    assert op_nal.state.rr > op_ctrl.state.rr + 4.0


@pytest.mark.clinical
def test_methylene_blue_optical_spo2_dip_kessler_1986_and_rong_2019(engine_factory, advance_time):
    """IV methylene blue 100 mg produces a transient optical SpO2 dip of 20-55
    percentage points with recovery checked over 8.5 min (Kessler 1986; Rong 2019);
    true SaO2 remains unchanged as a model physical property (neither study collected
    paired ABGs)."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=12),
        start=True, weight=80.0, height=175.0, sex="male",
    )
    advance_time(eng, 15.0, dt=1.0)
    sao2_pre = eng.state.sao2
    spo2_pre = eng.state.display_spo2
    eng.give_drug_bolus("methylene_blue", 100.0)
    min_spo2 = spo2_pre
    for _ in range(90):
        eng.step(1.0)
        min_spo2 = min(min_spo2, eng.state.display_spo2)
    assert spo2_pre - 55.0 <= min_spo2 <= spo2_pre - 20.0
    assert abs(eng.state.sao2 - sao2_pre) < 1.0
    advance_time(eng, 400.0, dt=2.0, monitors=False)
    advance_time(eng, 20.0, dt=1.0, monitors=True)
    assert eng.state.display_spo2 > spo2_pre - 4.0


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("drug", "dose"),
    [
        pytest.param("bupivacaine", 75.0, id="bupivacaine"),
        pytest.param("ropivacaine", 220.0, id="ropivacaine"),
    ],
)
def test_last_vfib_cpr_stays_chatter_free(engine_factory, advance_time, drug, dose):
    """Severe bupivacaine or ropivacaine LAST during VFIB with CPR does not chatter between VFIB and ASYSTOLE."""
    eng = _ventilated(engine_factory)
    eng.trigger_last_crisis(drug, dose)
    eng.set_rhythm("VFIB")
    eng.set_chest_compressions(True)
    transitions = 0
    max_cb = 0.0
    prev = eng.hemo.state.rhythm_type
    for _ in range(120):
        advance_time(eng, 0.5, dt=0.5, monitors=False)
        max_cb = max(max_cb, eng.toxicity.conduction_block)
        cur = eng.hemo.state.rhythm_type
        if cur is not prev:
            transitions += 1
            prev = cur
    assert max_cb > 0.8
    assert transitions <= 3


@pytest.mark.invariant
def test_severe_conduction_block_and_hypothermia_relabel_slowed_tachyarrhythmias(engine_factory, advance_time):
    """Severe Na+ block or hypothermia slows VTACH/SVT/AFIB below 100 bpm and relabels displayed rhythm
    away from sinus or tachyarrhythmia labels."""
    tachy = _ventilated(engine_factory)
    tachy.trigger_last_crisis("bupivacaine", 140.0)
    advance_time(tachy, 30.0, dt=1.0, monitors=False)

    for rhythm in (RhythmType.VTACH, RhythmType.SVT, RhythmType.AFIB):
        tachy.set_rhythm(rhythm)
        hs = tachy.hemo.evaluate_state()
        assert hs.hr < 100.0
        label = displayed_rhythm(
            hs.rhythm_type,
            tachy.hemo.coronary.energy_failure,
            hr=hs.hr,
            sodium_block=tachy.hemo.sodium_block,
            magnesium_block=tachy.hemo.magnesium_block,
        )
        assert label not in ("Sinus rhythm", "Sinus bradycardia")
        if rhythm in (RhythmType.VTACH, RhythmType.SVT):
            assert label != rhythm.value

    # Hypothermic slowed VTach keeps its non-sinus physiology and displays as Wide-complex rhythm.
    hypo = _ventilated(engine_factory)
    hypo.hemo.rhythm_type = RhythmType.VTACH
    hypo.state.temp_c = 28.5
    advance_time(hypo, 10.0, dt=1.0, monitors=False)
    assert hypo.hemo.state.rhythm_type is RhythmType.VTACH
    assert hypo.hemo.state.hr < 100.0
    assert displayed_rhythm(hypo.hemo.state.rhythm_type, 0.0, hr=hypo.hemo.state.hr) == "Wide-complex rhythm"


@pytest.mark.clinical
def test_knudsen_1997_and_zausig_2009_bupivacaine_vs_ropivacaine_last_and_lipid(engine_factory, advance_time):
    """Knudsen 1997 (human IV bupivacaine vs ropivacaine at 10 mg/min): bupivacaine produces
    earlier CNS and cardiac conduction toxicity. Zausig 2009 (isolated rat hearts): lipid
    emulsion improves bupivacaine conduction recovery more strongly than ropivacaine
    (human volunteer PK in Dureau 2016 showed lower Cmax and larger V_IL without changing
    tolerated CNS dose)."""
    from anasim.patient.patient import Patient
    from anasim.patient.pk_models import BupivacainePK, RopivacainePK

    # 1. Knudsen 1997 (10 mg/min IV in healthy volunteers): bupivacaine vs ropivacaine onset.
    p = Patient(age=30.0, weight=75.0, height=178.0, sex="male")
    b_pk, r_pk = BupivacainePK(p), RopivacainePK(p)
    b_tox, r_tox = LocalAnestheticToxicity(75.0), LocalAnestheticToxicity(75.0)
    b_cns_t = r_cns_t = None
    for sec in range(1, 900):
        rate = 10.0 / 60.0  # 10 mg/min
        b_pk.step(1.0, rate)
        r_pk.step(1.0, rate)
        b_tox.step(
            1.0, neural_ce=0.0, cardiac_ce=0.0, ph=7.4, propofol_ce=0.0, midazolam_ce=0.0,
            mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0,
            bupivacaine_neuro_ce=b_pk.state.ce_neuro, bupivacaine_cv_ce=b_pk.state.ce_cv, hr=75.0,
        )
        r_tox.step(
            1.0, neural_ce=0.0, cardiac_ce=0.0, ph=7.4, propofol_ce=0.0, midazolam_ce=0.0,
            mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0,
            ropivacaine_neuro_ce=r_pk.state.ce_neuro, ropivacaine_cv_ce=r_pk.state.ce_cv, hr=75.0,
        )
        if b_cns_t is None and b_tox.seizure_activity > 0.25:
            b_cns_t = sec
        if r_cns_t is None and r_tox.seizure_activity > 0.25:
            r_cns_t = sec
    assert b_cns_t is not None and r_cns_t is not None
    assert b_cns_t < r_cns_t
    assert b_tox.conduction_block > r_tox.conduction_block + 0.20

    # 2. Zausig 2009 (isolated rat hearts): lipid conduction recovery for bupivacaine vs ropivacaine.
    def _lipid_gain(drug: str, dose_mg: float) -> float:
        eng_ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
        eng_ctrl.set_airway_mode("ETT")
        eng_ctrl.set_fgf(10.0, 0.0, 0.0)
        eng_ctrl.set_vent_power(True)
        eng_ctrl.trigger_last_crisis(drug, dose_mg)
        advance_time(eng_ctrl, 30.0, dt=1.0, monitors=False)
        eng_ctrl.set_chest_compressions(True)
        eng_lip = copy.deepcopy(eng_ctrl)
        eng_ctrl.give_drug_bolus("midazolam", 5.0)
        eng_lip.give_drug_bolus("midazolam", 5.0)
        eng_lip.give_lipid_emulsion(100.0)
        eng_lip.set_lipid_infusion(17.5)
        for eng in (eng_ctrl, eng_lip):
            advance_time(eng, 180.0, dt=1.0, monitors=False)
        return eng_ctrl.toxicity.conduction_block - eng_lip.toxicity.conduction_block

    bupi_gain = _lipid_gain("bupivacaine", 90.0)
    ropi_gain = _lipid_gain("ropivacaine", 145.0)
    assert bupi_gain > 0.10
    assert bupi_gain > ropi_gain


@pytest.mark.invariant
def test_same_step_hemorrhage_and_colloid_lipid_washout_matches_sequential(engine_factory, advance_time):
    """Lipid-emulsion hemorrhage washout uses pre-resuscitation blood volume so same-step
    hemorrhage plus colloid resuscitation matches sequential steps."""
    l1 = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=22),
        start=True,
    )
    l1.toxicity.add_lipid(100.0)
    advance_time(l1, 1.0, dt=1.0, monitors=False)
    l2 = copy.deepcopy(l1)
    l1.hemo.add_volume(-1000.0)
    l1.hemo.add_volume(1000.0, label="colloid")
    advance_time(l1, 1.0, dt=1.0, monitors=False)
    l2.hemo.add_volume(-1000.0)
    advance_time(l2, 1.0, dt=1.0, monitors=False)
    l2.hemo.add_volume(1000.0, label="colloid")
    assert l1.toxicity.lipid_ml == pytest.approx(l2.toxicity.lipid_ml, rel=1e-5)


@pytest.mark.invariant
def test_last_toxicity_washout_snaps_to_exact_zero():
    """Resolved LAST symptoms decay to exact 0.0 so idle fast paths and teardown checks stay clean."""
    tox = LocalAnestheticToxicity(70.0)
    for _ in range(30):
        _step(tox, seconds=1.0, bupivacaine_neuro_ce=4.5, bupivacaine_cv_ce=4.5)
    assert tox.last_severity > 0.2
    for _ in range(1800):
        _step(tox, seconds=1.0)
    assert tox.seizure_activity == 0.0
    assert tox.neural_depression == 0.0
    assert tox.sympathetic_drive == 0.0
    assert tox.cardiac_stress == 0.0
    assert tox.conduction_block == 0.0
    assert tox.contractility_loss == 0.0
    assert tox.last_severity == 0.0

    tox.lipid_ml = 5e-5
    tox.lipid_effect = 5e-6
    tox.step_lipid(10.0, circulation=1.0)
    assert tox.lipid_ml == 0.0 and tox.lipid_effect == 0.0


@pytest.mark.clinical
def test_hiller_2009_french_2011_last_epi_threshold_lipophilic_extraction_and_lipid_overload():
    """Hiller 2009 (rat) / French 2011 (in vitro serum regression) / Neal 2021: small rescue epi
    is spared while high-dose epi impairs LAST recovery, lipid extraction scales with
    lipophilicity (amiodarone > fentanyl), and >12 mL/kg flags overload."""
    assert french_2011_lipid_extraction("amiodarone") > french_2011_lipid_extraction("fentanyl") > 0.0

    low_epi = LocalAnestheticToxicity(weight=70.0)
    high_epi = LocalAnestheticToxicity(weight=70.0)
    for model in (low_epi, high_epi):
        model.add_lipid(150.0)
    for _ in range(12):
        _step(low_epi, seconds=5.0, bupivacaine_neuro_ce=2.5, bupivacaine_cv_ce=2.5, epi_ce=10.0)
        _step(high_epi, seconds=5.0, bupivacaine_neuro_ce=2.5, bupivacaine_cv_ce=2.5, epi_ce=120.0)
    assert high_epi.epi_last_harm > 0.4
    assert low_epi.epi_last_harm == 0.0

    low_epi.add_lipid(800.0)
    assert low_epi.lipid_overload is True


@pytest.mark.clinical
def test_guay_2009_methemoglobin_high_dose_methylene_blue_oxidation():
    """Guay 2009: therapeutic methylene blue (<=7 mg/kg) does not oxidize hemoglobin, whereas
    cumulative doses above 7 mg/kg trigger paradoxical methemoglobinemia."""
    ther = MethemoglobinModel(weight_kg=70.0)
    over = MethemoglobinModel(weight_kg=70.0)
    ther.record_methylene_blue_dose(140.0)  # 2 mg/kg (therapeutic)
    over.record_methylene_blue_dose(700.0)  # 10 mg/kg (>7 mg/kg ceiling)
    for _ in range(120):
        ther.step(60.0, methylene_blue_ce=1.2)
        over.step(60.0, methylene_blue_ce=4.0)
    assert ther.methb_fraction == pytest.approx(0.0, abs=1e-6)
    assert 0.08 < over.methb_fraction < 0.35


@pytest.mark.clinical
def test_licker_2008_methylene_blue_propofol_ec50_sparing_and_noxious_attenuation(
    engine_factory, advance_time,
):
    """Licker 2008: 5 mg/kg IV methylene blue (plasma MB not measured in the trial) reduces
    propofol requirement (~31-33% predicted maintenance Ce sparing at matched BIS) and
    deepens propofol BIS/noxious suppression in live engine simulation."""
    assert 0.65 <= methylene_blue_propofol_ec50_scale(3.0) <= 0.78
    assert methylene_blue_propofol_ec50_scale(0.0) == pytest.approx(1.0)

    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=19),
        start=True, age=45.0, weight=70.0, height=175.0, sex="male",
    )
    advance_time(base, 60.0, dt=2.0, monitors=False)
    ctrl = copy.deepcopy(base)
    mb = copy.deepcopy(base)
    mb.give_drug_bolus("methylene_blue", 5.0 * 70.0)
    advance_time(ctrl, 300.0, dt=2.0, monitors=False)
    advance_time(mb, 300.0, dt=2.0, monitors=False)
    assert mb.state.bis < ctrl.state.bis - 6.0

    # Noxious stimulus tolerance (TOL) increases under methylene blue propofol potentiation.
    from anasim.core.projection import stimulus_tolerance

    light = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=20),
        start=True, age=45.0, weight=70.0, height=175.0, sex="male",
    )
    light.set_drug_rate("remi", 0.0)
    advance_time(light, 300.0, dt=2.0, monitors=False)
    light_ctrl = copy.deepcopy(light)
    light_mb = copy.deepcopy(light)
    light_mb.give_drug_bolus("methylene_blue", 5.0 * 70.0)
    advance_time(light_ctrl, 240.0, dt=2.0, monitors=False)
    advance_time(light_mb, 240.0, dt=2.0, monitors=False)
    assert stimulus_tolerance(light_mb) > stimulus_tolerance(light_ctrl) + 0.10


@pytest.mark.invariant
def test_concurrent_lipid_bolus_and_infusion_respects_asra_12_ml_kg_ceiling(engine_factory, advance_time):
    """Concurrent 20% lipid pending bolus and continuous infusion never exceed the ASRA 12 mL/kg ceiling."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=7),
        start=True,
    )
    eng.give_lipid_emulsion(1500.0)
    eng.set_lipid_infusion(200.0)
    advance_time(eng, 70.0, dt=5.0, monitors=False)
    eng.give_lipid_emulsion(200.0)
    advance_time(eng, 10.0, dt=5.0, monitors=False)
    assert eng.toxicity.cumulative_lipid_ml_kg <= 12.0 + 1e-6
    assert eng.toxicity.cumulative_lipid_ml_kg == pytest.approx(12.0, abs=1e-4)
    assert not eng.toxicity.lipid_overload
    assert not any(inf.label == "lipid" for inf in eng.pending_infusions)


@pytest.mark.invariant
def test_mixed_last_non_lidocaine_conduction_block_matches_bupivacaine_under_dominant_lidocaine():
    """Mixed bupivacaine plus high lidocaine with lipid keeps non_lidocaine_conduction_block
    <= conduction_block and equal to bupivacaine-only block even when lidocaine dominates."""
    bupi_only = LocalAnestheticToxicity(70.0)
    mixed = LocalAnestheticToxicity(70.0)
    lido_only = LocalAnestheticToxicity(70.0)
    for model in (bupi_only, mixed, lido_only):
        model.add_lipid(200.0)
        for _ in range(180):
            model.step_lipid(1.0, 1.0)
    for _ in range(60):
        _step(bupi_only, seconds=1.0, bupivacaine_neuro_ce=7.5, bupivacaine_cv_ce=7.5)
        _step(mixed, seconds=1.0, neural_ce=55.0, cardiac_ce=55.0, bupivacaine_neuro_ce=7.5, bupivacaine_cv_ce=7.5)
        _step(lido_only, seconds=1.0, neural_ce=55.0, cardiac_ce=55.0)
    assert mixed.dominant_agent == "lidocaine"
    assert 0.2 < mixed.non_lidocaine_conduction_block <= mixed.conduction_block
    assert mixed.non_lidocaine_conduction_block == pytest.approx(bupi_only.non_lidocaine_conduction_block, abs=1e-9)
    assert bupi_only.non_lidocaine_conduction_block == pytest.approx(bupi_only.conduction_block, abs=1e-9)
    assert lido_only.non_lidocaine_conduction_block == 0.0


@pytest.mark.invariant
def test_propofol_into_last_cv_collapse_flags_violation_for_continued_but_not_stopped_or_low_tci(
    engine_factory, advance_time,
):
    """High-dose propofol (manual or TCI, newly ordered or pre-existing) delivered during LAST CV
    collapse flags _last_propofol_cv_violation, whereas stopping pre-existing TIVA before CV
    compromise or using a low TCI target (despite transient loading rate) does not."""
    from anasim.core.clinical_actions import _large_propofol_infusing_in_last

    eng_inf = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, tci_enabled=True, rng_seed=7),
        start=True,
    )
    eng_inf.trigger_last_crisis("bupivacaine", 95.0)
    advance_time(eng_inf, 14.0, dt=2.0, monitors=False)
    assert eng_inf.toxicity.seizure_activity > 0.2
    assert eng_inf.toxicity.conduction_block < 0.15 and eng_inf.toxicity.contractility_loss < 0.15

    eng_tci = copy.deepcopy(eng_inf)
    eng_low_tci = copy.deepcopy(eng_inf)
    eng_inf.set_drug_rate("propofol", 100.0)
    assert eng_inf._last_propofol_cv_violation is False
    advance_time(eng_inf, 15.0, dt=5.0, monitors=False)
    assert eng_inf.toxicity.conduction_block >= 0.15 or eng_inf.toxicity.contractility_loss >= 0.15
    assert eng_inf._last_propofol_cv_violation is True

    eng_tci.set_drug_target("propofol", 4.0)
    assert eng_tci._last_propofol_cv_violation is False
    advance_time(eng_tci, 15.0, dt=5.0, monitors=False)
    assert eng_tci.toxicity.conduction_block >= 0.15 or eng_tci.toxicity.contractility_loss >= 0.15
    assert eng_tci._last_propofol_cv_violation is True

    # Low propofol TCI target (0.5 ug/mL) must not trigger CV violation during transient loading rate.
    advance_time(eng_low_tci, 15.0, dt=5.0, monitors=False)
    assert eng_low_tci.toxicity.conduction_block >= 0.15 or eng_low_tci.toxicity.contractility_loss >= 0.15
    eng_low_tci.set_drug_target("propofol", 0.5)
    assert _large_propofol_infusing_in_last(eng_low_tci) is False
    advance_time(eng_low_tci, 2.0, dt=0.5, monitors=False)
    assert eng_low_tci._last_propofol_cv_violation is False

    # Pre-existing high-dose TIVA left running into CV collapse flags violation; stopping beforehand avoids it.
    eng_ss_cont = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", tci_enabled=True, dt=2.0, rng_seed=7),
        start=True,
    )
    eng_ss_stop = copy.deepcopy(eng_ss_cont)
    eng_ss_cont.trigger_last_crisis("bupivacaine", 95.0)
    advance_time(eng_ss_cont, 20.0, dt=5.0, monitors=False)
    assert eng_ss_cont.toxicity.conduction_block >= 0.15 or eng_ss_cont.toxicity.contractility_loss >= 0.15
    assert eng_ss_cont._last_propofol_cv_violation is True

    eng_ss_stop.trigger_last_crisis("bupivacaine", 95.0)
    eng_ss_stop.set_drug_target("propofol", 0.0)
    advance_time(eng_ss_stop, 20.0, dt=5.0, monitors=False)
    assert eng_ss_stop.toxicity.conduction_block >= 0.15 or eng_ss_stop.toxicity.contractility_loss >= 0.15
    assert eng_ss_stop._last_propofol_cv_violation is False


@pytest.mark.clinical
@pytest.mark.invariant
def test_lipid_extracts_lipophilic_adjuncts(engine_factory, advance_time):
    """French 2011 logP/Vd lipid-sink regression extrapolated to nicardipine, dexmedetomidine, and remimazolam."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=8), start=True)
    eng.give_lipid_emulsion(250.0)
    eng.set_lipid_infusion(25.0)
    advance_time(eng, 240.0, dt=2.0, monitors=False)
    assert eng.pk["nicardipine"].effect_input_fraction < 0.88
    assert eng.pk["dexmedetomidine"].effect_input_fraction < 0.92
    assert eng.pk["remimazolam"].effect_input_fraction < 0.97
    assert eng.pk["nicardipine"].effect_input_fraction < eng.pk["dexmedetomidine"].effect_input_fraction
    eng.stop_last_crisis()
    assert eng.pk["nicardipine"].effect_input_fraction == 1.0
    assert eng.pk["dexmedetomidine"].effect_input_fraction == 1.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_lipid_emulsion_vascular_tone_accelerates_map_ahead_of_co_recovery(engine_factory, advance_time):
    """Porcine bupivacaine LAST (Heinonen 2017; Litonius 2012b) and rat PBPK/PD data
    (Fettiplace 2014): 20% lipid emulsion raises vascular resistance and restores MAP
    faster than cardiac output recovers, and high-dose epi/vasopressin blunt this effect."""
    ctrl = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True)
    base_map = ctrl.state.map
    base_co = ctrl.state.co
    ctrl.trigger_last_crisis("bupivacaine", dose_mg=55.0)
    advance_time(ctrl, 60.0, dt=1.0, monitors=False)

    lip = copy.deepcopy(ctrl)
    lip.give_lipid_emulsion(105.0)
    lip.set_lipid_infusion(17.5)
    advance_time(ctrl, 120.0, dt=1.0, monitors=False)
    advance_time(lip, 120.0, dt=1.0, monitors=False)

    assert lip.toxicity.lipid_svr_factor > 1.05
    assert lip.state.svr > ctrl.state.svr * 1.04
    assert lip.state.map > ctrl.state.map + 12.0
    # MAP fraction of baseline recovers faster than CO fraction of baseline during washout.
    assert (lip.state.map / base_map) > (lip.state.co / base_co) + 0.08

    # High-dose epinephrine/vasopressin LAST harm attenuates direct lipid vascular tone,
    # lidocaine-only vs trace long-acting lipid contractility gain stays continuous across 0 -> 0+,
    # and NaN/Inf inputs to HemodynamicModel.step are safely sanitized.
    tox = LocalAnestheticToxicity(70.0)
    tox.lipid_effect = 0.6
    clean_svr = tox.lipid_svr_factor
    tox.epi_last_harm = 0.8
    assert tox.lipid_svr_factor < clean_svr

    t_lido = LocalAnestheticToxicity(70.0)
    t_trace = LocalAnestheticToxicity(70.0)
    t_lido.lipid_effect = t_trace.lipid_effect = 0.7
    step_kw = dict(
        neural_ce=25.0, cardiac_ce=25.0, ph=7.40, propofol_ce=0.0,
        midazolam_ce=0.0, mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0,
    )
    t_lido.step(1.0, **step_kw, bupivacaine_cv_ce=0.0)
    t_trace.step(1.0, **step_kw, bupivacaine_cv_ce=1e-12)
    assert abs(t_lido.contractility_loss - t_trace.contractility_loss) < 1e-6

    st_nan = lip.hemo.step(1.0, 3.0, 2.0, 0.0, -2.0, 40.0, 95.0, lipid_svr_factor=float("nan"))
    st_inf = lip.hemo.step(1.0, 3.0, 2.0, 0.0, -2.0, 40.0, 95.0, lipid_svr_factor=float("inf"))
    assert st_nan.map > 0.0 and st_inf.map > 0.0
    assert lip.hemo._lipid_svr_factor <= 1.35


@pytest.mark.invariant
def test_stop_last_crisis_preserves_preexisting_hfref_congestion_and_baroreflex(
    engine_factory, advance_time,
):
    """Stopping LAST leaves pulmonary congestion and baroreflex to recover via hemodynamic
    kinetics, preserving both pre-existing and newly acquired concurrent HFrEF congestion."""
    hf_ctrl = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=98),
        start=True,
        heart_failure="hfref",
    )
    hf_last = copy.deepcopy(hf_ctrl)

    # Volume-loaded HFrEF developing congestion over 60 s during concurrent non-arresting LAST.
    hf_ctrl.fluid_infusion_rate_ml_min = 1200.0
    hf_last.fluid_infusion_rate_ml_min = 1200.0
    hf_ctrl.give_fluid(1200.0)
    hf_last.give_fluid(1200.0)
    hf_last.trigger_last_crisis("bupivacaine", 60.0)
    advance_time(hf_ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(hf_last, 60.0, dt=1.0, monitors=False)
    cong_ctrl = hf_ctrl.hemo._pulmonary_congestion_ml
    cong_with_last = hf_last.hemo._pulmonary_congestion_ml
    assert cong_ctrl > 20.0 and cong_with_last > 20.0

    baro_hr_before = hf_last.hemo.smoothed_baro_hr
    baro_vasc_before = hf_last.hemo.smoothed_baro_vasc
    hf_last.stop_last_crisis()
    # Stopping LAST does not wipe concurrent HFrEF congestion or baroreflex state.
    assert hf_last.hemo._pulmonary_congestion_ml == pytest.approx(cong_with_last, abs=1e-6)
    assert hf_last.hemo.smoothed_baro_hr == pytest.approx(baro_hr_before, abs=1e-6)
    assert hf_last.hemo.smoothed_baro_vasc == pytest.approx(baro_vasc_before, abs=1e-6)

    # Dynamic hemodynamic recovery converges back toward the no-LAST HFrEF trajectory.
    advance_time(hf_ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(hf_last, 60.0, dt=1.0, monitors=False)
    assert abs(hf_last.hemo._pulmonary_congestion_ml - hf_ctrl.hemo._pulmonary_congestion_ml) < 10.0
