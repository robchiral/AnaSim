import copy
import math
from typing import Any

import pytest

from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pk_models import FentanylPK, RemifentanilPKEleveld
from anasim.physiology.blood_gas_math import po2_and_sat_from_content
from anasim.physiology.respiration import RespiratoryModel


def _breath(patient, paco2=None, **drugs):
    model = RespiratoryModel(patient)
    if paco2 is not None:
        model.state.p_alveolar_co2 = paco2
    drugs.setdefault("ce_prop", 0.0)
    drugs.setdefault("ce_remi", 0.0)
    drugs.setdefault("fio2", 1.0)  # Isolate CO2/drug effects from hypoxic feedback.
    model.initialize_drug_effects(drugs["ce_prop"], drugs["ce_remi"])
    # Concentration-response checks hold CO2 fixed while the controller settles.
    for _ in range(300):
        model.state.p_alveolar_co2 = 40.0 if paco2 is None else paco2
        model.state.pa_co2 = model.state.p_alveolar_co2
        state = model.step(1.0, **drugs)
    return state


def test_opioid_slows_rate_and_propofol_reduces_depth(patient):
    baseline = _breath(patient)

    remi = _breath(patient, ce_remi=1.0)
    remi_rr = remi.rr / baseline.rr
    assert 0.6 < remi_rr < 0.8
    assert remi.vt / baseline.vt >= remi_rr - 0.1
    assert _breath(patient, ce_remi=5.0).rr < 6

    propofol = _breath(patient, ce_prop=3.5)
    propofol_vt = propofol.vt / baseline.vt
    assert propofol_vt < 0.7
    assert propofol.rr / baseline.rr >= propofol_vt - 0.1


@pytest.mark.clinical
def test_remifentanil_step_matches_olofsen_2010_equations_at_fixed_co2(patient):
    """Eqs. 2 and 6: at baseline CO2, Ce 1.6 ng/mL gives a first-order decline toward 50%,
    and without opioids a PaCO2 drop produces no opioid-lag rebound."""
    model = RespiratoryModel(patient)
    baseline = model.state.mv
    for second in range(1, 301):
        model.state.pa_co2 = model.state.p_alveolar_co2 = 40.0
        model.state.p_arterial_o2 = 120.0
        state = model.step(1.0, ce_prop=0.0, ce_remi=1.6, fio2=1.0)
        if second in (30, 150, 300):
            assert state.mv / baseline == pytest.approx(0.5 + 0.5 * math.exp(-second / 150.0), abs=1e-10)

    drug_free = RespiratoryModel(patient)
    drug_free.state.pa_co2 = 60.0
    for _ in range(30):
        drug_free.step(1.0, ce_prop=0.0, ce_remi=0.0, fio2=0.21)
    drug_free.state.pa_co2 = 40.0
    for _ in range(10):
        drug_free.step(1.0, ce_prop=0.0, ce_remi=0.0, fio2=0.21)
    assert drug_free._opioid_drive_fraction == pytest.approx(1.0, abs=1e-4)


@pytest.mark.invariant
def test_bradypnea_preserves_controller_ventilation_until_apnea(patient):
    """A smooth opioid response must not halve ventilation again at RR 4.

    Hold CO2 at baseline and seed the settled controller, as in a controlled
    ventilatory-response protocol. The apnea cutoff still suppresses breaths.
    """
    for rate in (1.99, 2.01, 3.99, 4.01):
        model = RespiratoryModel(patient)
        remi = 2.0 * model.c50_remi * (1.0 - rate / model.rr_0)
        model.initialize_drug_effects(0.0, remi)
        state = model.step(0.0, ce_prop=0.0, ce_remi=remi, fio2=1.0)
        if rate < 2.0:
            assert state.apnea and state.rr == state.va == 0.0
        else:
            assert not state.apnea
            assert state.rr == pytest.approx(rate)
            assert state.va == pytest.approx(model.va_baseline * state.drive_central)


@pytest.mark.clinical
@pytest.mark.parametrize("ce_prop", [2.0, 3.0, 6.0])
def test_bouillon_spontaneous_steady_state_co2_and_alveolar_ventilation(patient, ce_prop):
    """Bouillon 2004b Eq. 18, with and without its CO2-production correction."""
    keep = 1.0 / (1.0 + (ce_prop / 1.33)**1.68)
    for production in (1.0, 0.7 + 0.3 * keep):
        model = RespiratoryModel(patient)
        # The slow tissue CO2 store takes longer than one hour to settle at deep anesthesia.
        for _ in range(7200):
            state = model.step(
                1.0, ce_prop=ce_prop, ce_remi=0.0, fio2=1.0,
                unconscious=1.0, metabolic_factor=production,
            )
        expected_co2 = 40.0 * (production / keep)**(1.0 / 5.37)
        expected_va = model.va_baseline * production**(4.37 / 5.37) * keep**(1.0 / 5.37)
        assert state.p_alveolar_co2 == pytest.approx(expected_co2, abs=0.5)
        assert state.va == pytest.approx(expected_va, rel=0.02)
        assert not state.apnea


@pytest.mark.invariant
def test_oxygen_saturation_gradient_matches_pressure_perturbation(patient):
    model = RespiratoryModel(patient)
    for temperature in (32.0, 37.0, 40.0):
        p50 = model._temperature_p50(temperature)
        for pressure in (0.0, 1.0, 20.0, 40.0, 100.0, 500.0):
            saturation, derivative = model._saturation_gradient(pressure, p50)
            assert saturation == model._saturation_at_p50(pressure, p50)
            if pressure == 0.0:
                assert derivative == 0.0
                continue
            epsilon = 1e-4
            expected = (model._saturation_at_p50(pressure + epsilon, p50)
                        - model._saturation_at_p50(pressure - epsilon, p50)) / (2 * epsilon)
            assert derivative == pytest.approx(expected, rel=1e-5, abs=1e-9)


def test_propofol_induction_causes_transient_hypoventilation_with_patent_airway(awake_engine, advance_time):
    engine = awake_engine
    engine.set_airway_mode("ETT")
    # Preoxygenate so hypoxemia does not add cerebral depression.
    engine.set_fgf(10.0, 0.0)
    advance_time(engine, 180.0, dt=1.0, monitors=False)
    engine.give_drug_bolus("propofol", 2.0 * engine.patient.weight)
    baseline_va = engine.resp.va_baseline
    low_ventilation_seconds = 0.0
    min_va = baseline_va
    min_bis = 100.0
    for _ in range(720):
        advance_time(engine, 1.0, dt=1.0, monitors=False)
        min_va = min(min_va, engine.resp.state.va)
        low_ventilation_seconds += 1.0 * (engine.resp.state.va < 0.5 * baseline_va)
        min_bis = min(min_bis, engine.state.bis)
    assert min_va < 0.3 * baseline_va
    # Without hypoxic drive, ventilation recovers within 7 minutes.
    assert 60.0 < low_ventilation_seconds < 420.0
    assert min_bis < 60.0
    assert engine.resp.state.rr > 8.0
    assert engine.resp.state.va > 0.8 * baseline_va


@pytest.mark.clinical
def test_low_dose_propofol_promotes_transient_remifentanil_apnea(patient):
    """Olofsen 2010: low-dose propofol promotes apnea; accumulating CO2
    restores ventilation even while remifentanil remains present.
    """
    apnea = {}
    for propofol in (0.0, 1.0):
        model = RespiratoryModel(patient)
        apnea[propofol] = 0
        peak_co2 = 40.0
        for second in range(1500):
            remi = 4.0 if second < 600 else 0.0
            state = model.step(1.0, ce_prop=propofol, ce_remi=remi, fio2=1.0)
            apnea[propofol] += state.apnea
            peak_co2 = max(peak_co2, state.pa_co2)
            if second == 599:
                assert not state.apnea  # CO2 feedback restores breathing before drug withdrawal.
        assert not state.apnea and state.rr > 8.0
        assert peak_co2 > 50.0
    assert apnea[0.0] == 0
    assert 10 < apnea[1.0] < 300


@pytest.mark.clinical
@pytest.mark.invariant
def test_hypoxic_response_declines_with_sustained_exposure_and_propofol():
    """Nieuwenhuijs 2000: fractional responses to pulsed and sustained hypoxia."""
    def run_challenge(propofol: float, dt: float = 1.0):
        model = RespiratoryModel(Patient(age=24))
        model.initialize_drug_effects(propofol, 0.0)

        def expose(pressure, seconds):
            for _ in range(round(seconds / dt)):
                model.state.p_alveolar_co2 = 46.6
                model.state.pa_co2 = 46.6
                model.state.p_arterial_o2 = pressure
                model.state.p_alveolar_o2 = pressure + model.aa_grad_base
                state = model.step(dt, ce_prop=propofol, ce_remi=0.0, fio2=0.5)
            return state.va

        baseline = expose(110.0, 300.0)
        acute = expose(55.0, 180.0) - baseline
        sustained = expose(55.0, 720.0) - baseline
        assert acute > 0.5 * baseline
        decline = 1.0 - sustained / acute
        assert decline == pytest.approx(0.35 if propofol == 0 else 0.54, abs=0.08)
        # Two minutes of normoxia do not erase the sustained-hypoxia history.
        expose(110.0, 120.0)
        rechallenge = expose(55.0, 180.0) - baseline
        assert 0.4 < rechallenge / acute < 0.8
        return acute, sustained, rechallenge

    responses = {propofol: run_challenge(propofol, dt=1.0) for propofol in (0.0, 0.6)}
    assert responses[0.6][0] / responses[0.0][0] == pytest.approx(0.5, abs=0.1)
    assert run_challenge(0.6, dt=0.2) == pytest.approx(responses[0.6], rel=0.005)

    # Repeated 3-min challenges generate no sustained ventilatory decline.
    model = RespiratoryModel(Patient(age=24))
    model.initialize_drug_effects(0.6, 0.0)
    pulses = []
    for _ in range(6):
        for pressure, seconds in ((110.0, 300), (55.0, 180)):
            for _ in range(seconds):
                model.state.p_alveolar_co2 = 46.6
                model.state.pa_co2 = 46.6
                model.state.p_arterial_o2 = pressure
                model.state.p_alveolar_o2 = pressure + model.aa_grad_base
                state = model.step(1.0, ce_prop=0.6, ce_remi=0.0, fio2=0.5)
        pulses.append(state.va)
    assert pulses[-1] == pytest.approx(pulses[0], rel=0.01)


@pytest.mark.clinical
def test_age_separates_hypoxic_and_hypercapnic_ventilatory_responses():
    """Calibrated age curves follow García-Río 2007 and Poulin 1993:
    acute hypoxic gain holds through age 60 and declines to 40% from 75 onward,
    whereas moderate hypercapnic sensitivity stays at 70-85% (curving lower at
    PCO2 60 mmHg toward Peterson 1981's Read-rebreathing reduction; Lhuissier
    2012 instead reports higher poikilocapnic hypoxic responses in older men).
    """
    hypoxic_gains = {}
    moderate_co2_gains = {}
    for age in (25, 60, 67, 72, 77, 82):
        model = RespiratoryModel(Patient(age=age, weight=63.0, height=167.0, sex="male"))

        def clamp_gas(pco2, po2, seconds, model=model):
            for _ in range(round(seconds)):
                model.state.p_alveolar_co2 = pco2
                model.state.pa_co2 = pco2
                model.state.p_arterial_o2 = po2
                model.state.p_alveolar_o2 = po2 + model.aa_grad_base
                state = model.step(1.0, ce_prop=0.0, ce_remi=0.0, fio2=0.5)
            return state.va

        base_va = clamp_gas(40.0, 110.0, 300.0)
        hypox_va = clamp_gas(40.0, 40.0, 60.0)
        clamp_gas(40.0, 120.0, 60.0)
        co2_va = clamp_gas(48.0, 120.0, 300.0)
        hypoxic_gains[age] = hypox_va - base_va
        moderate_co2_gains[age] = (co2_va - base_va) / 8.0

    assert hypoxic_gains[60] == pytest.approx(hypoxic_gains[25], rel=0.02)
    assert hypoxic_gains[25] > hypoxic_gains[67] > hypoxic_gains[72] > hypoxic_gains[77]
    assert hypoxic_gains[77] / hypoxic_gains[25] == pytest.approx(0.40, abs=0.05)
    assert hypoxic_gains[82] / hypoxic_gains[25] == pytest.approx(0.40, abs=0.05)
    assert 0.70 < moderate_co2_gains[77] / moderate_co2_gains[25] < 0.85
    assert moderate_co2_gains[77] / moderate_co2_gains[25] > hypoxic_gains[77] / hypoxic_gains[25] + 0.25

    # Peterson 1981 Read rebreathing to PCO2 60 mmHg (73.3 yr vs 24.4 yr):
    young = _breath(Patient(age=24.4, weight=62.1, height=168.4, sex="male"), paco2=60.0)
    young_base = _breath(Patient(age=24.4, weight=62.1, height=168.4, sex="male"), paco2=40.0)
    elderly = _breath(Patient(age=73.3, weight=63.0, height=165.4, sex="male"), paco2=60.0)
    elderly_base = _breath(Patient(age=73.3, weight=63.0, height=165.4, sex="male"), paco2=40.0)
    ratio_60 = (elderly.mv - elderly_base.mv) / (young.mv - young_base.mv)
    assert 0.50 < ratio_60 < 0.70


@pytest.mark.clinical
def test_surgical_anesthesia_abolishes_hypoxic_drive_while_preserving_co2_response():
    """0.1 MAC sevoflurane (Sarton 1996) and low-dose propofol (Blouin 1993) partially
    preserve acute hypoxic drive, whereas >=1.1 MAC volatile or surgical propofol
    anesthesia abolishes hypoxic hyperventilation (extended from 1.1 MAC halothane
    in Knill and Gelb 1978) while retaining hypercapnic ventilatory drive.
    """
    def isocapnic_hypoxic_delta_va(pco2: float, dt: float = 1.0, **drugs: Any) -> tuple[float, float]:
        model = RespiratoryModel(Patient(age=24, weight=70.0, height=171.0, sex="male"))
        model.initialize_drug_effects(drugs.get("ce_prop", 0.0), drugs.get("ce_remi", 0.0))
        normox_va = 0.0
        for _ in range(round(900.0 / dt)):
            model.state.p_alveolar_co2 = model.state.pa_co2 = pco2
            model.state.p_arterial_o2 = 120.0
            model.state.p_alveolar_o2 = 125.0
            normox_va = model.step(dt, fio2=0.5, **drugs).va
        hypox_va = 0.0
        for _ in range(round(90.0 / dt)):
            model.state.p_alveolar_co2 = model.state.pa_co2 = pco2
            model.state.p_arterial_o2 = 45.0
            model.state.p_alveolar_o2 = 50.0
            hypox_va = model.step(dt, fio2=0.5, **drugs).va
        return normox_va, hypox_va - normox_va

    _, awake_dva = isocapnic_hypoxic_delta_va(40.0, ce_prop=0.0, ce_remi=0.0, mac_sevo=0.0)
    _, sevo_01_dva = isocapnic_hypoxic_delta_va(40.0, ce_prop=0.0, ce_remi=0.0, mac_sevo=0.1)
    assert 0.45 < sevo_01_dva / awake_dva < 0.75

    normox_52, sevo_11_dva = isocapnic_hypoxic_delta_va(
        52.0, ce_prop=0.0, ce_remi=0.0, mac_sevo=1.1, unconscious=1.0
    )
    normox_62, sevo_11_hyper_dva = isocapnic_hypoxic_delta_va(
        62.0, ce_prop=0.0, ce_remi=0.0, mac_sevo=1.1, unconscious=1.0
    )
    assert sevo_11_dva == pytest.approx(0.0, abs=0.01)
    assert sevo_11_hyper_dva == pytest.approx(0.0, abs=0.01)
    assert normox_62 > normox_52 + 1.5

    _, prop_20_dva = isocapnic_hypoxic_delta_va(50.0, ce_prop=2.0, ce_remi=0.0)
    normox_prop_45, prop_45_dva = isocapnic_hypoxic_delta_va(
        60.0, ce_prop=4.5, ce_remi=0.0, unconscious=1.0
    )
    normox_prop_45_hi, _ = isocapnic_hypoxic_delta_va(
        70.0, ce_prop=4.5, ce_remi=0.0, unconscious=1.0
    )
    assert 0.12 < prop_20_dva / awake_dva < 0.35
    assert prop_45_dva == pytest.approx(0.0, abs=0.01)
    assert normox_prop_45_hi > normox_prop_45 + 1.0


@pytest.mark.invariant
def test_apneic_co2_accumulation_and_ventilated_recovery(patient_factory):
    outcomes = []
    for baseline_rr in (0.0, 12.0):
        model = RespiratoryModel(patient_factory(baseline_rr=baseline_rr))
        initial = model.state.p_alveolar_co2
        for _ in range(300):
            state = model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                               fio2=1.0, metabolic_factor=0.8)
        assert state.apnea and state.va == 0.0
        assert state.p_alveolar_co2 > initial + 15.0
        outcomes.append(state.p_alveolar_co2)
        for _ in range(2400):
            state = model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                               fio2=1.0, metabolic_factor=0.8)
        assert state.p_alveolar_co2 > outcomes[-1] + 20.0
        recovered = []
        for dt in (1.0, 300.0):
            ventilated = copy.deepcopy(model)
            for _ in range(round(600.0 / dt)):
                state = ventilated.step(
                    dt, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                    fio2=1.0, metabolic_factor=0.8, mech_rr=12.0,
                    mech_vt_l=0.5, measured_breaths=True,
                )
            # Slow stores prolong CO2 washout after 45 minutes of apnea.
            assert 25.0 < state.etco2 < state.pa_co2 < 0.7 * model.state.pa_co2
            recovered.append((state.pa_co2, state.etco2))
        assert recovered[1] == pytest.approx(recovered[0], abs=1e-8)
    assert outcomes[0] == pytest.approx(outcomes[1], abs=0.1)


def _ventilated(patient, seconds, **inputs):
    model = RespiratoryModel(patient)
    for _ in range(round(seconds)):
        state = model.step(
            1.0, ce_prop=0.0, ce_remi=0.0, mech_vent_mv=6.0, mech_rr=12.0, mech_vt_l=0.5,
            measured_breaths=True,
            **inputs,
        )
    return state


def test_anemia_and_low_cardiac_output_do_not_lower_pao2(patient):
    """They reduce O2 content and delivery, not arterial O2 tension."""
    reference = _ventilated(patient, 60.0)
    for inputs in ({"hb_g_dl": 6.0}, {"cardiac_output": 0.1}):
        state = _ventilated(patient, 60.0, **inputs)
        assert state.p_arterial_o2 >= reference.p_arterial_o2 - 2.0
        if "hb_g_dl" in inputs:
            assert state.sao2 > 95.0
            oxygen_content = 1.34 * inputs["hb_g_dl"] * state.sao2 / 100.0 + 0.0031 * state.p_arterial_o2
            reference_content = 1.34 * patient.baseline_hb * reference.sao2 / 100.0 + 0.0031 * reference.p_arterial_o2
            assert oxygen_content < 0.6 * reference_content
        else:
            # Low pulmonary flow washes CO2 out of the lung. Arterial blood
            # follows with a transit delay and gains affinity as pH rises.
            assert state.pa_co2 < reference.pa_co2
            assert state.ph > reference.ph
            assert state.sao2 > reference.sao2


@pytest.mark.clinical
@pytest.mark.invariant
def test_blood_temperature_shifts_oxygen_affinity_without_creating_oxygen(patient, engine_factory):
    """Dash 2016: cooling increases affinity, with O2 supplied by existing stores."""
    model = RespiratoryModel(patient)
    model.equilibrate_oxygen(0.14)
    model.equilibrate_blood_gases(5.0, model.vco2 / 1000.0)
    model.step(0.0, ce_prop=0, ce_remi=0, airway_patency=0.0)

    def oxygen_l():
        state = model.state
        gas = model.gas_volume_l * model._gas_capacity_per_l * state.p_alveolar_o2
        return gas + model.gas_transport.oxygen_l

    stored = oxygen_l()
    initial_pressure = model.state.p_arterial_o2
    for temperature in (34.0, 40.0, 37.0):
        model.step(0.0, ce_prop=0, ce_remi=0, temp_c=temperature, airway_patency=0.0)
        assert oxygen_l() == pytest.approx(stored, abs=1e-9)
        # A blood gas analyzer warms the sample to 37 °C at unchanged content. The
        # saturation change shifts pH slightly through oxygen-dependent buffering.
        assert model.arterial_po2_at_37() == pytest.approx(initial_pressure, rel=1e-3)
        if temperature == 34:
            assert model.state.p_arterial_o2 < initial_pressure
        elif temperature == 40:
            assert model.state.p_arterial_o2 > initial_pressure
    assert model.state.p_arterial_o2 == pytest.approx(initial_pressure, abs=1e-7)
    endpoints = [_ventilated(patient, 900, fio2=0.14, temp_c=temperature) for temperature in (34, 37, 40)]
    assert endpoints[0].sao2 > endpoints[1].sao2 > endpoints[2].sao2
    assert endpoints[0].p_arterial_o2 == pytest.approx(endpoints[2].p_arterial_o2, abs=1.0)

    # Hypothermic steady-state initialization uses in-vivo pH/PCO2 for left-shifted P50.
    cold = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, baseline_temp=30.0)
    assert cold.resp._p50 < 19.0
    assert cold.resp.arterial_po2_at_37() > cold.state.pao2


@pytest.mark.invariant
def test_changing_shunt_redistributes_existing_oxygen(patient):
    model = RespiratoryModel(patient)
    model.equilibrate_oxygen(1.0)
    model.equilibrate_blood_gases(5.0, model.vco2 / 1000.0)
    model.step(0.0, ce_prop=0, ce_remi=0, airway_patency=0.0)

    def stored_oxygen():
        state = model.state
        return (
            model.gas_volume_l * model._gas_capacity_per_l * state.p_alveolar_o2
            + model.gas_transport.oxygen_l
        )

    initial = stored_oxygen()
    for shunt in (0.1, 0.35, 0.0):
        for _ in range(100):
            model.step(0.1, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                       airway_patency=0.0, shunt_fraction=shunt)
        assert stored_oxygen() + model.gas_transport.consumed_o2_l == pytest.approx(initial, abs=1e-8)


def test_low_flow_shallow_breaths_and_high_peep_widen_paco2_etco2_gap(
    patient, engine_factory, advance_time
):
    """Low cardiac output, shallow measured breaths, and high PEEP widen the PaCO2-EtCO2 gradient."""
    normal = _ventilated(patient, 30.0, fio2=0.5)
    low_flow = _ventilated(patient, 30.0, fio2=0.5, cardiac_output=0.5)
    assert low_flow.etco2 < normal.etco2
    assert low_flow.pa_co2 - low_flow.etco2 > normal.pa_co2 - normal.etco2 + 3.0

    shallow = RespiratoryModel(patient).step(
        0.0, ce_prop=0.0, ce_remi=0.0, measured_breaths=True,
        mech_rr=12.0, mech_vt_l=0.2, mech_vent_mv=2.4,
    )
    assert shallow.pa_co2 - shallow.etco2 > 10.0

    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    base_grad = engine.state.pa_co2 - engine.state.etco2
    engine.vent.update_settings(peep=20.0)
    advance_time(engine, 120.0, dt=2.0, monitors=False)
    assert engine.state.pa_co2 - engine.state.etco2 > base_grad + 2.0


@pytest.mark.clinical
def test_low_cardiac_output_amplifies_atelectatic_shunt(engine_factory, advance_time):
    """ZEEP atelectasis shunts 1-12% of cardiac output (Tokics 1996). Blood loss
    lowers mixed venous O2, so the same shunt lowers PaO2 further."""
    base = engine_factory(config=SimulationConfig(mode="steady_state"), start=True)
    base.set_fgf(10.0, 0.0)
    base.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=0, ie="1:2")
    endpoints = []
    # Keep delivery above critical so this comparison isolates the shunt effect.
    for loss in (0.0, 0.3):
        engine = copy.deepcopy(base)
        engine.hemo.add_volume(-loss * engine.hemo.blood_volume)
        advance_time(engine, 240.0, dt=1.0, monitors=False)
        assert engine.state.fio2 > 0.95
        assert 0.05 < engine.resp.shunt_fraction < 0.12
        assert engine.resp.oxygen_supply_fraction == 1.0
        endpoints.append((engine.state.co, engine.state.pao2, engine.state.sao2))
    normal, bled = endpoints
    assert bled[0] < 3.0
    assert bled[1] < 0.85 * normal[1]
    # Ventilated lung still saturates most of the blood.
    assert bled[2] > 95.0


@pytest.mark.clinical
def test_co2_drives_breathing_and_opioids_blunt_it(patient):
    """Babenco 2000: opioids shift the CO2 response right and flatten it."""
    baseline = _breath(patient, paco2=40.0)
    assert _breath(patient, paco2=50.0).drive_central > baseline.drive_central
    assert (
        _breath(patient, paco2=45.0, ce_remi=3.0).drive_central
        < _breath(patient, paco2=45.0).drive_central
    )
    mild = _breath(patient, paco2=40.5)
    assert mild.rr == baseline.rr
    assert mild.va > baseline.va
    low = _breath(patient, paco2=25.0)
    assert low.rr == baseline.rr and not low.apnea
    assert low.vt < baseline.vt  # Awake hypocapnia weakens effort without imposing apnea.

    assert _breath(patient, paco2=40.0, ce_prop=3.5, ce_remi=4.0).apnea
    assert _breath(patient, paco2=70.0, ce_prop=3.5, ce_remi=4.0).apnea
    moderate = _breath(patient, paco2=70.0, ce_remi=1.0)
    assert moderate.mv > _breath(patient, paco2=40.0, ce_remi=1.0).mv
    assert moderate.mv < _breath(patient, paco2=70.0).mv


@pytest.mark.clinical
def test_hyperventilation_stops_breathing_under_anesthesia_until_co2_recovers(patient):
    """Hickey 1971: under anesthesia, breathing stops 4-5 mmHg below the
    resting PaCO2, whatever the agent and depth. Hold drug concentrations and
    consciousness fixed to isolate the CO2 threshold from PK and induction kinetics.
    """
    model = RespiratoryModel(patient)
    inputs: dict[str, Any] = dict(ce_prop=2.0, ce_remi=0.0, unconscious=1.0, fio2=1.0)
    for _ in range(1800):
        model.step(0.5, **inputs)
    assert model.state.rr > 8.0
    resting = model.state.pa_co2
    assert resting > 45.0  # Propofol raises the resting PaCO2.

    for _ in range(1200):
        model.step(0.5, **inputs, mech_rr=20.0, mech_vt_l=0.5, mech_vent_mv=10.0)
    assert model.state.apnea

    for _ in range(1200):
        model.step(0.5, **inputs)
        if not model.state.apnea:
            break
    assert not model.state.apnea
    assert 3.75 <= resting - model.state.pa_co2 <= 5.0


@pytest.mark.clinical
def test_sevoflurane_spontaneous_ventilation_nmba_potentiation_and_apnea(engine_factory, advance_time):
    """Sevoflurane preserves MV at 0.1 MAC (Pandit 1999), causes rapid shallow
    breathing with PaCO2 ~55 mmHg at 1.4 MAC (Doi and Ikeda 1987), potentiates
    rocuronium block (Kleijn 2011), and causes apnea above 2 MAC.
    """
    sevo_01 = engine_factory(config=SimulationConfig(sevoflurane_enabled=True, rng_seed=1), start=True)
    sevo_14 = copy.deepcopy(sevo_01)
    mv_awake = sevo_01.state.mv
    for model, target_mac, step_dt, n_steps in ((sevo_01, 0.1, 2.0, 150), (sevo_14, 1.4, 2.0, 300)):
        model.set_airway_mode("ETT")
        model.set_fgf(6.0, 2.0)
        for _ in range(n_steps):
            err = target_mac - model.state.mac_sevo
            model.set_vaporizer(min(8.0, max(0.0, target_mac * 1.9 + 10.0 * err)))
            advance_time(model, step_dt, dt=step_dt, monitors=False)

    assert sevo_01.state.mv > 0.94 * mv_awake
    assert sevo_14.state.mv < mv_awake
    assert sevo_14.state.rr > 18.0 and sevo_14.state.vt < 300.0
    assert 50.0 < sevo_14.state.pa_co2 < 59.0

    # Volatile potentiation of NMBA (Kleijn 2011): sub-paralyzing 15 mg rocuronium deepens TOF block
    # much more at 1.4 MAC sevoflurane than at 0.1 MAC, and a full 35 mg bolus produces apnea.
    high_mac = copy.deepcopy(sevo_14)
    sevo_01_roc = copy.deepcopy(sevo_01)
    sevo_14_roc = copy.deepcopy(sevo_14)
    for eng in (sevo_01_roc, sevo_14_roc):
        eng.give_drug_bolus("roc", 15.0)
        advance_time(eng, 180.0, dt=2.0, monitors=False)
    assert sevo_14_roc.state.tof < sevo_01_roc.state.tof - 10.0

    sevo_14.give_drug_bolus("roc", 35.0)
    advance_time(sevo_14, 180.0, dt=2.0, monitors=False)
    assert sevo_14.state.tof < 5.0 and sevo_14.state.apnea is True

    high_mac.set_vent_power(True)
    high_mac.set_fgf(8.0, 0.0)
    high_mac.set_vaporizer(8.0)
    advance_time(high_mac, 180.0, dt=2.0, monitors=False)
    high_mac.set_vent_power(False)
    advance_time(high_mac, 30.0, dt=1.0, monitors=False)
    assert high_mac.state.mac_sevo > 2.0 and high_mac.state.apnea is True


class TestOxygenStores:
    """Apneic desaturation follows lung and blood O2 stores (Benumof 1997)."""

    @pytest.mark.clinical
    def test_blood_loss_shortens_apneic_desaturation_at_the_same_flow(self, patient):
        """Blood loss reduces O2 reserve; fixed flow isolates it from arterial transit delay."""
        times = []
        stores = []
        for loss_fraction in (0.0, 0.3):
            model = RespiratoryModel(patient)
            blood_volume = model.baseline_blood_volume_ml * (1.0 - loss_fraction)
            model.step(0.0, ce_prop=0.0, ce_remi=0.0, blood_volume_ml=blood_volume)
            stores.append(model.gas_transport.oxygen_l)
            for _step in range(1200):
                model.step(0.1, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                           airway_patency=0.0, blood_volume_ml=blood_volume, cardiac_output=5.0)
                if model.state.sao2 < 80.0:
                    break
            times.append((_step + 1) * 0.1)
        assert stores[1] < 0.75 * stores[0]
        assert times[1] < times[0] - 3.0

    @staticmethod
    def _induce_apnea(engine):
        engine.give_drug_bolus("propofol", 2.0 * engine.patient.weight)
        engine.give_drug_bolus("roc", 0.6 * engine.patient.weight)

    @pytest.mark.clinical
    @pytest.mark.parametrize(
        ("air_l_min", "eto2", "seconds"),
        [
            pytest.param(0.0, 93.0, (327.0, 495.0), id="fio2_1.0"),
            pytest.param(1.52, 75.0, (244.0, 362.0), id="fio2_0.8"),
            pytest.param(3.04, 53.0, (144.0, 282.0), id="fio2_0.6"),
        ],
    )
    def test_preoxygenation_sets_open_airway_apnea_time(
        self, engine_factory, advance_time, air_l_min, eto2, seconds,
    ):
        """Edmark 2003: women aged 44 given 100, 80, or 60% O2 at 6 L/min during
        induction reached EtO2 93, 75, and 53%; with the tube open to air,
        SpO2 fell to 90% after 411 ± 84, 303 ± 59, and 213 ± 69 s.
        """
        dt = 0.5
        engine = engine_factory(
            config=SimulationConfig(tci_enabled=True, dt=dt, rng_seed=1), start=True,
            age=44, height=166, weight=67, sex="female", baseline_hb=12.1,
        )

        engine.set_airway_mode("Mask")
        engine.set_fgf(6.0 - air_l_min, air_l_min)
        advance_time(engine, 60.0, dt=dt, monitors=False)
        engine.give_drug_bolus("fentanyl", 300)  # Fentanyl 0.2 mg and alfentanil 1 mg
        advance_time(engine, 60.0, dt=dt, monitors=False)
        engine.enable_tci("propofol", 8.0, mode="plasma")
        advance_time(engine, 30.0, dt=dt, monitors=False)
        engine.give_drug_bolus("roc", 30)
        engine.set_bag_mask_ventilation(True, rr=9, vt=0.55, p_max=20.0)
        advance_time(engine, 180.0, dt=dt, monitors=False)
        assert engine.state.et_o2 == pytest.approx(eto2, abs=5.0)

        engine.set_bag_mask_ventilation(False)
        engine.set_apl_valve(0.0)
        engine.set_airway_mode("ETT")
        engine.set_fgf(0.0, 10.0)
        start = engine.state.time
        while engine.state.display_spo2 >= 90.0 and engine.state.time - start < 900.0:
            advance_time(engine, 1.0, dt=1.0, monitors=False)
        assert seconds[0] < engine.state.time - start < seconds[1]

    @pytest.mark.clinical
    def test_clamped_tube_after_oxygen_matches_stock_blood_gases(self, engine_factory, advance_time):
        """Stock 1989 Table 1: after 10 min of O2 ventilation the tracheal tube was clamped.

        Changes are applied to the PaCO2 39 and PaO2 412 mmHg baselines; bounds
        are 2 SEM. ZEEP is assumed, and Stock used enflurane rather than propofol.
        The sealed lung shrinks as it absorbs O2, so PaO2 falls slowly.
        """
        engine = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
                                start=True, age=36)
        settings = engine.vent.settings
        engine.set_vent_settings(rr=settings.rr, vt=settings.tv / 1000.0, peep=0.0, ie="1:2", mode="VCV")
        engine.set_fgf(6.0, 0.0)
        advance_time(engine, 600.0, dt=2.0, monitors=False)
        engine.set_airway_obstruction(1.0)
        resp = engine.resp.state
        pa_co2, pa_o2 = [resp.pa_co2], [resp.p_arterial_o2]
        for _ in range(300):
            advance_time(engine, 1.0, dt=1.0, monitors=False)
            pa_co2.append(resp.pa_co2)
            pa_o2.append(resp.p_arterial_o2)
        for time, mean, sd, n in ((20, 44, 7, 13), (40, 48, 8, 14), (60, 50, 7, 14), (120, 53, 6, 13),
                                  (180, 56, 6, 11), (240, 59, 7, 9), (300, 63, 9, 7)):
            assert 39.0 + pa_co2[time] - pa_co2[0] == pytest.approx(mean, abs=2.0 * sd / n**0.5)
        assert 412.0 + pa_o2[300] - pa_o2[0] == pytest.approx(314.0, abs=2.0 * 87.0 / 7**0.5)

    @pytest.mark.clinical
    @pytest.mark.invariant
    def test_room_air_frc_breath_hold_matches_sasse_1996_blood_gases(self):
        """Sasse 1996 Table 1 (n = 8 supine adults, 35-s FRC breath-hold on room air):
        from PaCO2 37.0 mmHg after mouthpiece breathing, 35 s of apnea raises PaCO2
        to 47.3 +/- 3.7 mmHg and lowers pH to 7.37 +/- 0.03 and PaO2 to 60.5 +/- 7.2 mmHg,
        with arterial O2 continuing to dip briefly after ventilation resumes.
        """
        endpoints = []
        for dt in (0.1, 1.0):
            model = RespiratoryModel(Patient(age=42, weight=75.0, height=175.0, sex="male"))
            model.frc = 2.2
            model.equilibrate_oxygen(0.21)
            model.equilibrate_blood_gases(model.baseline_co_l_min, model.vco2 / 1000.0)
            while model.state.pa_co2 > 37.0:
                model.step(
                    dt, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, fio2=0.21,
                    mech_rr=16.0, mech_vt_l=0.62, measured_breaths=True,
                    cardiac_output=model.baseline_co_l_min, lung_volume_l=2.2,
                )
            pao2_0, paco2_0, ph_0 = model.state.p_arterial_o2, model.state.pa_co2, model.state.ph
            for sec in range(1, 36):
                for _ in range(round(1.0 / dt)):
                    model.step(
                        dt, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, fio2=0.21,
                        mech_rr=0.0, mech_vt_l=0.0, airway_patency=0.0, measured_breaths=True,
                        cardiac_output=model.baseline_co_l_min, lung_volume_l=2.2,
                    )
                if sec == 5:
                    pao2_5 = model.state.p_arterial_o2
            pao2_35, paco2_35, ph_35 = model.state.p_arterial_o2, model.state.pa_co2, model.state.ph
            assert abs(pao2_5 - pao2_0) < 2.0
            assert paco2_35 - paco2_0 == pytest.approx(10.3, abs=2.6)
            assert ph_35 - ph_0 == pytest.approx(-0.06, abs=0.02)
            assert 56.0 < pao2_35 < 71.0

            nadir = pao2_35
            for _ in range(round(10.0 / dt)):
                model.step(
                    dt, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, fio2=0.21,
                    mech_rr=16.0, mech_vt_l=0.60, airway_patency=1.0, measured_breaths=True,
                    cardiac_output=model.baseline_co_l_min, lung_volume_l=2.2,
                )
                nadir = min(nadir, model.state.p_arterial_o2)
            if dt == 0.1:
                assert nadir < pao2_35
            endpoints.append((pao2_35, paco2_35, ph_35))
        assert endpoints[0] == pytest.approx(endpoints[1], rel=0.01)

    @pytest.mark.clinical
    def test_severe_apneic_desaturation_to_fifty_percent_follows_hardman_2000(self):
        """Hardman 2000 (computational apnea model): closed-airway apnea reaches SaO2 50% faster than an airway
        open to air, and anemia accelerates the steep 90-to-50% fall much more than
        the initial denitrogenated plateau.
        """
        def apnea_times(frc_l=2.0, vo2_ml=250.0, hb=14.0, fn2=0.05, patency=1.0):
            model = RespiratoryModel(Patient(age=40, weight=70.0, height=175.0, sex="male", baseline_hb=hb))
            model.frc = frc_l
            model.vco2 = vo2_ml * 0.8
            model.rq = 0.8
            fio2_init = 0.21 if fn2 >= 0.78 else 1.0 - fn2
            model.equilibrate_oxygen(fio2_init, unconscious=1.0, airway_pressure=6.0, fin2=fn2)
            model.equilibrate_blood_gases(5.0, model.vco2 / 1000.0)
            t90 = t50 = None
            for sec in range(1, 900):
                model.step(
                    1.0, ce_prop=3.5, ce_remi=2.0, ce_roc=10.0, fio2=0.21,
                    mech_rr=0.0, mech_vt_l=0.0, airway_patency=patency, measured_breaths=True,
                    cardiac_output=5.0, unconscious=1.0, lung_volume_l=frc_l,
                    shunt_fraction=0.01, airway_pressure=6.0,
                )
                if t90 is None and model.state.sao2 <= 90.0:
                    t90 = sec
                if t50 is None and model.state.sao2 <= 50.0:
                    t50 = sec
                    break
            assert t90 is not None and t50 is not None
            return t90, t50

        closed_90, closed_50 = apnea_times(patency=0.0)
        open_90, open_50 = apnea_times(patency=1.0)
        anemic_90, anemic_50 = apnea_times(hb=8.0, patency=1.0)
        partial_90, partial_50 = apnea_times(fn2=0.25, patency=1.0)
        air_90, air_50 = apnea_times(frc_l=2.2, fn2=0.79, patency=0.0)

        assert closed_50 < open_50 - 45
        assert 55 <= closed_50 - closed_90 <= 105
        assert 60 <= open_50 - open_90 <= 110
        assert abs(anemic_90 - open_90) < 15
        assert (anemic_50 - anemic_90) < 0.75 * (open_50 - open_90)
        assert air_90 < partial_90 < open_90
        assert air_50 < partial_50 < open_50

    def test_apneic_oxygenation_through_patent_airway(self, engine_factory, advance_time):
        preox = engine_factory(start=True)
        preox.set_airway_mode("Mask")
        preox.set_fgf(10.0, 0.0)
        advance_time(preox, 180.0, dt=2.0, monitors=False)
        self._induce_apnea(preox)
        # A tracheal tube keeps the patent arm open during induction;
        # the obstructed arm models an occluded tube.
        preox.set_airway_mode("ETT")
        empty_bag = copy.deepcopy(preox)
        endpoints = []
        for obstruction in (0.0, 1.0):
            engine = copy.deepcopy(preox)
            engine.set_airway_obstruction(obstruction)
            frc_0 = engine.aeration.frc
            relaxed_0 = engine.aeration.relaxed_volume
            advance_time(engine, 600.0, dt=5.0, monitors=False)
            if obstruction == 1.0:
                assert engine.resp._apneic_gas_deficit_l > 0.15
                assert engine.aeration.frc < frc_0 - 0.10
                assert engine.aeration.relaxed_volume < relaxed_0 - 0.10
            endpoints.append((engine.resp.state.p_alveolar_o2, engine.state.sao2, engine.state.pa_co2))
        patent, blocked = endpoints
        # Absorbed O2 is replenished through the airway; atelectasis still
        # leaves an arterial-alveolar difference despite high alveolar oxygen.
        assert patent[0] > blocked[0] + 150.0
        assert patent[1] > 95.0 and blocked[1] < 90.0
        # Prolonged apnea retains CO2 even when oxygenation is sustained.
        assert 60.0 < patent[2] < 100.0

        # Without prior denitrogenation or available circuit gas, passive O2 draw fails.
        no_preox = engine_factory(start=True)
        self._induce_apnea(no_preox)
        while not no_preox.resp.state.apnea:
            advance_time(no_preox, 2.0, dt=2.0, monitors=False)
        no_preox.set_airway_mode("ETT")
        no_preox.set_fgf(10.0, 0.0)
        advance_time(no_preox, 270.0, dt=5.0, monitors=False)
        assert no_preox.state.spo2 < 85.0

        empty_bag.set_fgf(0.0, 0.0)
        empty_bag.circuit.reservoir_volume = 0.0
        for _ in range(120):
            advance_time(empty_bag, 5.0, dt=5.0, monitors=False)
            if empty_bag.state.spo2 < 85.0:
                break
        assert empty_bag.state.spo2 < 85.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_airway_rescue_reoxygenates_during_ongoing_apnea(patient):
    """Laviola 2020: opening an obstructed airway causes oxygen-dependent passive refill.

    This checks the reported direction and mechanism, rather than numerical
    agreement with that paper's different cardiopulmonary model.
    """
    peaks, endpoints = [], []
    for fio2 in (0.21, 0.6, 1.0):
        model = RespiratoryModel(patient)
        model.equilibrate_oxygen(1.0)
        for _ in range(900):
            state = model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                               fio2=1.0, airway_patency=0.0, unconscious=1.0)
            if state.sao2 <= 60.0:
                break
        assert 55.0 < state.sao2 <= 60.0
        assert model.oxygen_exchange_l_min(1.0, 0.0, 0.0, 0.0) == 0.0
        # The circuit uses this same transport function before the lung step.
        # Opening the airway draws more O2 than maintenance apneic uptake.
        transport = model.oxygen_exchange_l_min(fio2, 0.0, 1.0, 0.0)
        assert transport > fio2 * model.vco2 / model.rq / 1000.0
        peak = state.sao2
        for _ in range(300):
            state = model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                               fio2=fio2, airway_patency=1.0, unconscious=1.0)
            assert state.apnea and state.va == 0.0
            peak = max(peak, state.sao2)
        peaks.append(peak)
        endpoints.append(state.sao2)
    assert 70.0 < peaks[0] < peaks[1] < peaks[2]
    assert endpoints[0] < 90.0 < endpoints[1] < endpoints[2]

    # Rapid refill must conserve O2 through the nonlinear blood store, so
    # subdividing the same interval cannot change the rescued oxygen tension.
    fine = RespiratoryModel(patient)
    fine.equilibrate_oxygen(1.0)
    for _ in range(9000):
        state = fine.step(0.1, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                          fio2=1.0, airway_patency=0.0, unconscious=1.0)
        if state.sao2 <= 60.0:
            break
    for _ in range(3000):
        state = fine.step(0.1, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                          fio2=1.0, airway_patency=1.0, unconscious=1.0)
    assert state.p_arterial_o2 == pytest.approx(model.state.p_arterial_o2, rel=0.01)


@pytest.mark.clinical
def test_ventilation_requirement_scales_with_body_size(engine_factory, advance_time):
    """Resting breathing matches CO2 production; fixed ventilator settings do not.

    VO2 scales with weight^0.75 and dead space with predicted body weight, so
    awake room-air oxygenation is the same across the supported domain, while
    VCV 500 mL x 12 overventilates a small patient and underventilates a large
    one (PaCO2 = 0.863 VCO2 / VA).
    """
    sizes: tuple[dict[str, Any], ...] = (
        dict(weight=50, height=165, sex="female"), {}, dict(weight=100, height=177),
    )
    ventilated_co2 = []
    for size in sizes:
        engine = engine_factory(start=True, **size)
        advance_time(engine, 120.0, dt=2.0, monitors=False)
        assert engine.state.sao2 > 95.0
        assert engine.state.pa_co2 == pytest.approx(40.0, abs=1.5)

        engine = engine_factory(config=SimulationConfig(mode="steady_state"), start=True, **size)
        engine.set_vent_settings(rr=12, vt=0.5, peep=5, ie="1:2", mode="VCV")
        advance_time(engine, 1200.0, dt=5.0, monitors=False)
        ventilated_co2.append(engine.state.pa_co2)
    small, typical, large = ventilated_co2
    # Under anesthetized IPPV parallel alveolar dead space (Nunn and Hill 1960; Fletcher and Jonson 1984),
    # fixed VCV 500 mL x 12 (6.0 L/min) holds a 70 kg adult near normocapnia (Sprung 2002)
    # while overventilating a 50 kg adult and underventilating a 100 kg adult.
    assert small < 36.0 and 38.0 < typical < 44.0
    assert large > typical + 4.0


@pytest.mark.invariant
def test_oxygen_exchange_preview_anoxic_floor_and_haldane_equilibration(patient):
    """oxygen_exchange_l_min accounts for V/Q mismatch, tidal shrinkage, and FiO2=0;
    equilibrate_oxygen preserves the dry-gas Dalton sum with N2O and across dt=0 Hb changes.
    """
    model = RespiratoryModel(patient)
    va_mech = 10.0 * (0.65 - model.vd_deadspace)
    full = model.oxygen_exchange_l_min(0.8, va_mech, 1.0, 0.0, dt=0.1)
    mismatched = model.oxygen_exchange_l_min(0.8, va_mech, 1.0, 0.5, dt=0.1)
    assert mismatched < full
    before = model.gas_transport.oxygen_from_air_l
    model.step(
        0.1, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, fio2=0.8,
        mech_rr=10.0, mech_vt_l=0.65, measured_breaths=True, vq_mismatch=0.5,
    )
    assert (model.gas_transport.oxygen_from_air_l - before) * 600.0 == pytest.approx(mismatched, rel=0.05)

    anoxic = RespiratoryModel(patient)
    assert anoxic.oxygen_exchange_l_min(0.0, 4.0, 1.0, 0.0, dt=0.1) <= 0.0
    for _ in range(120):
        st = anoxic.step(
            1.0, ce_prop=3.0, ce_remi=2.0, ce_roc=10.0, fio2=0.0,
            mech_rr=12.0, mech_vt_l=0.5, measured_breaths=True, cardiac_output=5.0,
        )
    assert st.p_alveolar_o2 >= 0.0 and st.ph > 5.0

    haldane = RespiratoryModel(patient)
    haldane.equilibrate_oxygen(0.50, fin2=0.10)
    dry_sum = (haldane.state.p_alveolar_o2 + haldane.state.p_alveolar_co2) / haldane._atm_dry + haldane.alveolar_fn2 + 0.40
    assert dry_sum == pytest.approx(1.0, abs=0.01)

    preox = RespiratoryModel(patient)
    preox.equilibrate_oxygen(1.0)
    po2_0 = preox.state.p_arterial_o2
    preox.step(0.0, ce_prop=0.0, ce_remi=0.0, hb_g_dl=0.99 * preox.baseline_hb)
    assert preox.state.p_arterial_o2 == pytest.approx(po2_0, abs=0.1)


@pytest.mark.invariant
def test_apneic_tracheal_fio2_washin_is_smooth_across_trace_circuit_nitrogen(engine_factory, advance_time):
    """Trace nitrogen in an O2-flushed circuit does not create a discontinuous wash-in cliff during apnea."""
    base = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    base.set_airway_mode("ETT")
    base.give_drug_bolus("roc", 70.0)
    base.set_fgf(10.0, 0.0)
    advance_time(base, 90.0, dt=2.0, monitors=False)
    assert base.resp.state.apnea and base.state.va == 0.0
    deltas = []
    for fin2 in (0.0005, 0.002):
        eng = copy.deepcopy(base)
        eng.circuit.composition.fio2 = 1.0 - fin2
        eng.circuit.composition.fin2 = fin2
        eng._tracheal_fio2 = 0.21
        advance_time(eng, 1.0, dt=1.0, monitors=False)
        assert eng.resp.state.apnea and eng.state.va == 0.0
        deltas.append(eng._tracheal_fio2 - 0.21)
    assert deltas[0] > 0.0 and deltas[1] > 0.0
    assert deltas[0] / deltas[1] < 2.0


def test_remifentanil_depresses_hypoxic_ventilatory_response(patient):
    """Opioids depress hypoxic ventilatory response rather than amplifying it."""
    deltas = []
    for remi in (0.0, 2.0):
        model = RespiratoryModel(patient)
        model.initialize_drug_effects(0.0, remi)
        for _ in range(180):
            base = model.step(1.0, ce_prop=0.0, ce_remi=remi, fio2=0.21)
        base_mv = float(base.mv)
        for _ in range(60):
            hyp = model.step(1.0, ce_prop=0.0, ce_remi=remi, fio2=0.10)
        deltas.append(float(hyp.mv) - base_mv)
    assert deltas[0] > 1.5
    assert deltas[1] < 0.6 * deltas[0]


@pytest.mark.parametrize(("drug", "dose", "duration_s", "dt", "min_loc"), [
    ("fentanyl", 1000.0, 300.0, 1.0, 0.4),
    ("morphine", 500.0, 1200.0, 2.0, 0.5),
    ("hydromorphone", 50.0, 1200.0, 2.0, 0.5),
])
def test_opioid_overdose_causes_room_air_apnea_and_sedation(
    engine_factory, advance_time, drug, dose, duration_s, dt, min_loc,
):
    """Massive opioid overdoses cause sustained room-air apnea and sedation."""
    od = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    od.give_drug_bolus(drug, dose)
    apnea_s = 0.0
    max_loc = 0.0
    for _ in range(round(duration_s / dt)):
        advance_time(od, dt, dt=dt, monitors=False)
        if od.state.apnea:
            apnea_s += dt
        max_loc = max(max_loc, od.state.loc)
        if apnea_s > 120.0 and max_loc > min_loc:
            break
    assert apnea_s > 120.0
    assert max_loc > min_loc


def test_light_propofol_room_air_bolus_survives_via_hypoxic_rescue(engine_factory, advance_time):
    """A 90 mg propofol room-air bolus causes transient hypoventilation and desaturation
    before recovering without hypoxic cardiac arrest."""
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    baseline_va = engine.resp.va_baseline
    engine.give_drug_bolus("propofol", 90.0)
    min_va = baseline_va
    min_spo2 = 100.0
    for _ in range(300):
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        min_va = min(min_va, engine.resp.state.va)
        min_spo2 = min(min_spo2, engine.state.spo2)
    assert min_va < 0.6 * baseline_va
    assert min_spo2 < 95.0
    assert not engine.state.cardiac_arrest
    assert engine.state.rr > 8.0
    assert engine.state.spo2 > min_spo2 + 2.0


@pytest.mark.clinical
def test_metabolic_alkalosis_raises_paco2_via_lower_tidal_volume(patient):
    """Metabolic alkalosis elevates PaCO2 through lower VT at steady RR (Javaheri 1982)."""
    resp = RespiratoryModel(patient)
    # NaHCO3 adds equimolar buffer base and total CO2.
    resp.remove_buffer_base(-140.0)
    resp.add_organic_carbon(140.0)
    for _ in range(600):
        resp.step(1.0, 0.0, 0.0, 0.0, 0.21, cardiac_output=5.0)
    assert resp.state.base_excess > 6.0
    assert resp.state.pa_co2 > 44.0
    assert abs(resp.state.rr - resp.rr_0) < 0.5
    assert resp.state.vt < resp.vt_0 - 30.0


@pytest.mark.invariant
def test_methemoglobin_oxidation_and_reduction_preserve_dissolved_po2(engine_factory, advance_time):
    """MetHb oxidation lowers O2 binding capacity without dumping bound O2 into hyperbaric PaO2,
    and reduction to deoxy-Hb conserves total blood O2 until ventilated lungs re-oxygenate it."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    eng.set_fgf(6.0, 0.0, 0.0)
    eng.circuit.equilibrate(0.25, 0.0)
    advance_time(eng, 120.0, dt=2.0, monitors=False)

    def _total_o2_l() -> float:
        r = eng.resp
        return r.gas_transport.oxygen_l + r.gas_volume_l * r._gas_capacity_per_l * r.state.p_alveolar_o2

    o2_pre = _total_o2_l()
    pao2_pre = eng.resp.state.p_arterial_o2
    pao2_alv = eng.resp.state.p_alveolar_o2
    eng.resp.step(
        0.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, cardiac_output=eng.state.co,
        hb_g_dl=eng.hemo.hb_conc, hematocrit=eng.hemo.get_hematocrit(),
        blood_volume_ml=eng.hemo.blood_volume, temp_c=eng.state.temp_c, methb_fraction=0.30,
    )
    assert eng.resp.state.p_arterial_o2 == pytest.approx(pao2_pre, rel=1e-4)
    assert eng.resp.state.p_arterial_o2 <= pao2_alv + 1.0
    assert eng.resp.state.sao2 + 30.0 <= 100.1
    o2_ox = _total_o2_l()
    assert o2_ox < o2_pre - 0.10

    eng.resp.step(
        0.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, cardiac_output=eng.state.co,
        hb_g_dl=eng.hemo.hb_conc, hematocrit=eng.hemo.get_hematocrit(),
        blood_volume_ml=eng.hemo.blood_volume, temp_c=eng.state.temp_c, methb_fraction=0.0,
    )
    # Reducing ferric MetHb yields deoxy-Hb without synthesizing new O2 molecules.
    assert _total_o2_l() == pytest.approx(o2_ox, rel=1e-4)
    assert eng.resp.state.p_arterial_o2 < pao2_pre
    advance_time(eng, 30.0, dt=1.0, monitors=False)
    assert eng.resp.state.p_arterial_o2 > 250.0
    assert eng.resp.state.sao2 > 99.0


@pytest.mark.clinical
def test_babenco_2000_remifentanil_bolus_hypercapnic_slope_and_vt_drop():
    """Babenco 2000: 0.5 mcg/kg remifentanil cuts hypercapnic CO2 slope >50% and acts mainly on VT."""
    babenco_patient = Patient(age=27, weight=70, height=180, sex="male", baseline_rr=14.1)

    def _run_remi_clamped(pco2: float, dose_mcg_kg: float) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
        resp = RespiratoryModel(babenco_patient)
        pk = RemifentanilPKEleveld(babenco_patient)
        for _ in range(240):
            resp.state.pa_co2 = resp.state.p_alveolar_co2 = pco2
            resp.state.p_arterial_o2 = 200.0
            st0 = resp.step(0.5, ce_prop=0.0, ce_remi=0.0, fio2=0.4)
        base = (st0.mv, st0.rr, st0.vt)
        best = base
        t_nadir_s = 0.0
        for idx in range(900):
            rate = (dose_mcg_kg * babenco_patient.weight / 5.0) if idx * 0.5 < 5.0 else 0.0
            pk.step(0.5, rate)
            resp.state.pa_co2 = resp.state.p_alveolar_co2 = pco2
            resp.state.p_arterial_o2 = 200.0
            st = resp.step(0.5, ce_prop=0.0, ce_remi=pk.state.ce_resp, fio2=0.4)
            if st.mv < best[0]:
                best = (st.mv, st.rr, st.vt)
                t_nadir_s = (idx + 1) * 0.5
        return base, best, t_nadir_s

    b46, n46, t46 = _run_remi_clamped(46.0, 0.5)
    b56, n56, _ = _run_remi_clamped(56.0, 0.5)
    slope0 = (b56[0] - b46[0]) / 10.0
    slope1 = (n56[0] - n46[0]) / 10.0
    ve50_frac = (0.6 * n46[0] + 0.4 * n56[0]) / (0.6 * b46[0] + 0.4 * b56[0])
    assert 0.37 <= ve50_frac <= 0.57
    assert slope1 / slope0 < 0.45
    assert n46[2] / b46[2] < n46[1] / b46[1] - 0.15  # VT falls more than RR in awake hypercapnia
    assert 120.0 <= t46 <= 210.0


@pytest.mark.clinical
def test_gelberg_2012_fentanyl_bolus_nadir_timing_and_magnitude():
    """Gelberg 2012: 1.0 mcg/kg fentanyl reaches ~0.50 VE nadir around 4.5-6 min."""
    gelberg_patient = Patient(age=32, weight=70, height=180, sex="male", baseline_rr=13.0, baseline_vt=8000.0 / 13.0)
    resp_f = RespiratoryModel(gelberg_patient)
    resp_f.vd_deadspace += 0.095
    pk_f = FentanylPK(gelberg_patient)
    for _ in range(240):
        resp_f.state.pa_co2 = resp_f.state.p_alveolar_co2 = 6.1 * 7.50062
        resp_f.state.p_arterial_o2 = 120.0
        st0_f = resp_f.step(0.5, ce_prop=0.0, ce_remi=0.0, fio2=0.4)
    base_mv_f = float(st0_f.mv)
    min_mv_f, t_nadir_f = base_mv_f, 0.0
    for idx in range(1200):
        rate = (1.0 * gelberg_patient.weight / 10.0) if idx * 0.5 < 10.0 else 0.0
        pk_f.step(0.5, rate)
        resp_f.state.pa_co2 = resp_f.state.p_alveolar_co2 = 6.1 * 7.50062
        resp_f.state.p_arterial_o2 = 120.0
        st_f = resp_f.step(0.5, ce_prop=0.0, ce_remi=0.0, ce_fentanyl=pk_f.state.ce, fio2=0.4)
        if st_f.mv < min_mv_f:
            min_mv_f = st_f.mv
            t_nadir_f = (idx + 1) * 0.5
    assert 0.38 <= min_mv_f / base_mv_f <= 0.64
    assert 240.0 <= t_nadir_f <= 420.0


@pytest.mark.clinical
def test_ferguson_drummond_2006_sevoflurane_fentanyl_rate_slowing_and_vt_rise():
    """Ferguson and Drummond 2006: 0.5 mcg/kg fentanyl under 1.35 MAC sevoflurane slows RR ~42% and raises VT ~12%."""
    ferg_patient = Patient(age=40, weight=70, height=170, sex="male")
    resp_s = RespiratoryModel(ferg_patient)
    pk_s = FentanylPK(ferg_patient)
    for _ in range(240):
        resp_s.state.pa_co2 = resp_s.state.p_alveolar_co2 = 52.1
        resp_s.state.p_arterial_o2 = 250.0
        st0_s = resp_s.step(1.0, ce_prop=0.0, ce_remi=0.0, mac_sevo=1.35, fio2=0.5, unconscious=1.0)
    base_rr_s, base_vt_s, base_mv_s = float(st0_s.rr), float(st0_s.vt), float(st0_s.mv)
    min_rr_s, max_vt_s, min_mv_s = base_rr_s, base_vt_s, base_mv_s
    for sec in range(1, 241):
        pk_s.step(1.0, (0.5 * 70.0 / 5.0) if sec <= 5 else 0.0)
        resp_s.state.pa_co2 = resp_s.state.p_alveolar_co2 = 52.1
        resp_s.state.p_arterial_o2 = 250.0
        st_s = resp_s.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_fentanyl=pk_s.state.ce,
                           mac_sevo=1.35, fio2=0.5, unconscious=1.0)
        min_rr_s = min(min_rr_s, st_s.rr)
        max_vt_s = max(max_vt_s, st_s.vt)
        min_mv_s = min(min_mv_s, st_s.mv)
    assert -0.52 <= (min_rr_s / base_rr_s - 1.0) <= -0.32
    assert 0.05 <= (max_vt_s / base_vt_s - 1.0) <= 0.25
    assert -0.45 <= (min_mv_s / base_mv_s - 1.0) <= -0.25


@pytest.mark.clinical
def test_egan_2004_remifentanil_room_air_bolus_age_desaturation(engine_factory, advance_time):
    """Egan 2004: room-air rapid 75 mcg remifentanil bolus desaturates in 2-4 min, more deeply in older adults."""
    nadirs = {}
    times = {}
    for age in (28, 67):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True, age=age, weight=74.0, height=175.0, sex="male",
        )
        eng.give_drug_bolus("remi", 75.0)
        min_sao2, t_min = 100.0, 0.0
        for sec in range(1, 301):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            if eng.state.sao2 < min_sao2:
                min_sao2, t_min = eng.state.sao2, float(sec)
        nadirs[age], times[age] = min_sao2, t_min
    assert 120.0 <= times[28] <= 240.0 and 120.0 <= times[67] <= 240.0
    assert nadirs[67] < nadirs[28] - 10.0


@pytest.mark.invariant
def test_methb_zero_flow_preserves_arterial_and_venous_o2(patient):
    """MetHb shifts at zero cardiac output preserve arterial and venous blood O2 mass."""
    m = RespiratoryModel(patient)
    m.step(1.0, ce_prop=0.0, ce_remi=0.0, fio2=1.0, cardiac_output=5.0, methb_fraction=0.40, arterial_methb_fraction=0.40)
    t = m.gas_transport
    o2_art_before = t.oxygen[1]
    o2_ven_before = t.oxygen[2]
    m.step(
        1.0, ce_prop=0.0, ce_remi=0.0, fio2=1.0, cardiac_output=0.0,
        metabolic_factor=0.0, methb_fraction=0.05, arterial_methb_fraction=0.40,
    )
    assert t.oxygen[1] == pytest.approx(o2_art_before, abs=1e-9)
    assert t.oxygen[2] == pytest.approx(o2_ven_before, abs=1e-9)


@pytest.mark.invariant
def test_pool0_low_vq_equilibration_is_step_size_invariant(patient):
    """Pool-0 low-V/Q alveolar equilibration agrees between dt=0.05 s and dt=1.0 s."""
    po2_by_dt = {}
    for dt in (0.05, 1.0):
        eng = RespiratoryModel(patient)
        for _ in range(round(20.0 / dt)):
            st = eng.step(
                dt, ce_prop=4.0, ce_remi=0.0, ce_roc=10.0, fio2=0.5,
                cardiac_output=5.0, vq_mismatch=0.45,
                mech_rr=12.0, mech_vt_l=0.50, measured_breaths=True,
            )
        po2_by_dt[dt] = st.p_arterial_o2
    assert abs(po2_by_dt[0.05] - po2_by_dt[1.0]) < 1.5


@pytest.mark.clinical
@pytest.mark.invariant
def test_low_co_under_ippv_expands_zone1_dead_space_askrog_1966():
    """Falling cardiac output under IPPV expands Zone 1 dead space (Askrog 1966),
    monotonically lowering effective VA and EtCO2 while widening PaCO2-EtCO2 at PEEP 0 and 5."""
    for peep in (0.0, 5.0):
        vas, etco2s, gaps = [], [], []
        for co in (5.0, 3.0, 1.5):
            r = RespiratoryModel(Patient(age=60, weight=70, height=170, sex="male"))
            st = r.step(
                0.0, ce_prop=4.0, ce_remi=0.0, ce_roc=10.0, fio2=0.5,
                cardiac_output=co, airway_pressure=peep,
                mech_rr=12.0, mech_vt_l=0.50, measured_breaths=True,
                ppv_alveolar_deadspace=r.ppv_alveolar_deadspace,
            )
            vas.append(st.va * r._last_va_ratio)
            etco2s.append(st.etco2)
            gaps.append(st.pa_co2 - st.etco2)
        assert vas[0] > vas[1] > vas[2]
        assert etco2s[0] > etco2s[1] > etco2s[2]
        assert gaps[0] < gaps[1] < gaps[2]


@pytest.mark.invariant
def test_po2_and_sat_from_content_handles_tiny_positive_content():
    """Blood gas O2 content inversion stays finite and positive for subnormal O2 content."""
    po2_tiny, sat_tiny = po2_and_sat_from_content(1e-80, 14.0, 27.0, 40.0, 0.00003)
    assert math.isfinite(po2_tiny) and po2_tiny > 0.0 and 0.0 <= sat_tiny <= 1.0


@pytest.mark.clinical
def test_fletcher_1984_and_nunn_1960_anesthetized_ippv_alveolar_dead_space_with_age(engine_factory, advance_time):
    """Nunn and Hill 1960 / Fletcher and Jonson 1984 (Table VI) / Maisch 2008: anesthetized IPPV
    introduces age-dependent parallel alveolar dead space, widening PaCO2-EtCO2 at matched
    ventilation and raising both PaCO2 and PaCO2-EtCO2 at VCO2-matched ventilation."""
    grads = []
    paco2s_matched = []
    grads_matched = []
    for age in (30.0, 72.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
            start=True, age=age, weight=72.0, height=172.0, sex="male",
        )
        eng.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=5.0, ie="1:2")
        advance_time(eng, 600.0, dt=5.0, monitors=False)
        grads.append(eng.state.pa_co2 - eng.state.etco2)

        matched = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
            start=True, age=age, weight=72.0, height=172.0, sex="male",
        )
        matched.set_vent_settings(mode="VCV", vt=0.50, rr=12.0 * matched.patient.bmr_scale(), peep=5.0, ie="1:2")
        advance_time(matched, 1050.0, dt=5.0, monitors=False)
        paco2s_matched.append(matched.state.pa_co2)
        grads_matched.append(matched.state.pa_co2 - matched.state.etco2)
    assert grads[1] > grads[0] + 2.0
    assert grads_matched[1] > grads_matched[0] + 2.5
    assert 35.0 <= paco2s_matched[0] <= 42.0
    assert paco2s_matched[1] > paco2s_matched[0] + 2.0

    # Fletcher and Jonson 1984 Table II (age 64): larger VT (740 vs 450 mL at matched MV)
    # narrows PaCO2-EtCO2 by ~2 mmHg as Phase III progresses further.
    vt_grads = []
    for vt_l, rr in ((0.45, 16.0), (0.74, 9.7)):
        eng_vt = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
            start=True, age=64.0, weight=72.0, height=172.0, sex="male",
        )
        eng_vt.set_vent_settings(mode="VCV", vt=vt_l, rr=rr, peep=5.0, ie="1:2")
        advance_time(eng_vt, 450.0, dt=5.0, monitors=False)
        vt_grads.append(eng_vt.state.pa_co2 - eng_vt.state.etco2)
    assert 1.2 < vt_grads[0] - vt_grads[1] < 3.5

    # Monotonic spontaneous -> PPV widening in young adults and positive gradient in term pregnancy.
    r_young = RespiratoryModel(Patient(age=20.0, weight=70.0, height=170.0, sex="male"))
    s_spont = r_young.step(
        0.0, ce_prop=0, ce_remi=0, ce_roc=10, measured_breaths=True,
        mech_rr=12.0, mech_vt_l=0.5, mech_vent_mv=6.0, fio2=0.5,
        unconscious=0.0, ppv_alveolar_deadspace=0.0, cardiac_output=5.0,
    )
    spont_grad = s_spont.pa_co2 - s_spont.etco2
    s_ppv = r_young.step(
        0.0, ce_prop=0, ce_remi=0, ce_roc=10, measured_breaths=True,
        mech_rr=12.0, mech_vt_l=0.5, mech_vent_mv=6.0, fio2=0.5,
        unconscious=1.0, ppv_alveolar_deadspace=r_young.ppv_alveolar_deadspace, cardiac_output=5.0,
    )
    assert (s_ppv.pa_co2 - s_ppv.etco2) > spont_grad

    r_preg = RespiratoryModel(Patient(age=28.0, weight=80.0, height=165.0, sex="female", gestational_age_weeks=38.0))
    for _ in range(120):
        s_preg = r_preg.step(
            1.0, ce_prop=0, ce_remi=0, ce_roc=10, measured_breaths=True,
            mech_rr=11.8, mech_vt_l=0.55, mech_vent_mv=6.5, fio2=0.5,
            unconscious=1.0, ppv_alveolar_deadspace=r_preg.ppv_alveolar_deadspace,
            cardiac_output=r_preg.baseline_co_l_min * 0.9,
        )
    assert s_preg.etco2 < s_preg.pa_co2

    # Sequential Phase III alveolar dead space lowers VA under IPPV without widening
    # parallel alveolar_deadspace_fraction or altering awake/unassisted ventilation.
    r_seq = RespiratoryModel(Patient(age=55.0, weight=70.0, height=170.0, sex="male"))
    r_seq.set_airway_mode("ETT")
    s_awake = r_seq.step(
        0.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, measured_breaths=True,
        mech_rr=12.0, mech_vt_l=0.50, mech_vent_mv=6.0, mech_va_l_min=4.2, fio2=0.5,
        unconscious=0.0, ppv_alveolar_deadspace=0.0, cardiac_output=5.0,
    )
    assert s_awake.va == pytest.approx(4.2, abs=1e-6)
    s_ippv = r_seq.step(
        0.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, measured_breaths=True,
        mech_rr=12.0, mech_vt_l=0.50, mech_vent_mv=6.0, mech_va_l_min=4.2, fio2=0.5,
        unconscious=1.0, ppv_alveolar_deadspace=r_seq.ppv_alveolar_deadspace, cardiac_output=5.0,
    )
    expected_seq = r_seq.sequential_alveolar_deadspace(0.50 - r_seq.vd_deadspace)
    assert expected_seq > 0.05
    assert s_ippv.va == pytest.approx(4.2 * (1.0 - r_seq.ppv_alveolar_deadspace) * (1.0 - expected_seq), rel=1e-6)
    assert r_seq.alveolar_deadspace_fraction == pytest.approx(r_seq.ppv_alveolar_deadspace, abs=1e-6)
    assert r_seq.sequential_alveolar_deadspace(float("nan")) == 0.0
    assert r_seq.sequential_alveolar_deadspace(float("inf")) == 0.0

    # Solo dexmedetomidine sedation preserves native respiratory tone and does not engage PPV alveolar dead space,
    # whereas dexmedetomidine-spared general anesthesia retains full PPV alveolar dead space.
    eng_dex = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=55.0)
    eng_dex.set_airway_mode("ETT")
    eng_dex.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=5.0, ie="1:2")
    eng_dex.set_vent_power(True)
    eng_dex._pk_dexmedetomidine.state.c1 = 1.5
    eng_dex._pk_dexmedetomidine.state.ce_response = 1.5
    advance_time(eng_dex, 15.0, dt=1.0, monitors=False)
    assert eng_dex.state.loc > 0.15
    assert eng_dex.vent.monitors.mv_supported / max(1e-6, eng_dex.vent.monitors.mv_exp) > 0.5
    assert eng_dex.resp.alveolar_deadspace_fraction == pytest.approx(0.0, abs=1e-6)

    eng_dex_ga = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1), start=True, age=55.0,
    )
    eng_dex_ga.set_airway_mode("ETT")
    eng_dex_ga.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=5.0, ie="1:2")
    eng_dex_ga.set_vent_power(True)
    eng_dex_ga.give_drug_bolus("roc", 70.0)
    eng_dex_ga.set_drug_target("propofol", 2.0)
    eng_dex_ga.set_drug_target("dexmedetomidine", 1.0)
    advance_time(eng_dex_ga, 120.0, dt=2.0, monitors=False)
    assert eng_dex_ga.resp.alveolar_deadspace_fraction > 0.10


@pytest.mark.clinical
def test_mifflin_1990_bmr_scales_vco2_and_heat_production_symmetrically():
    """Resting VO2 and basal heat production share adult-plateau Mifflin-St Jeor + post-60 BMR scaling
    (Mifflin 1990; Pontzer 2021; Jakobsson 2019, 2021), and supine female FRC tracks Edmark 2003."""
    from anasim.physiology.pneumoperitoneum import PneumoperitoneumModel
    from anasim.physiology.thermal import ThermalModel

    young_m = Patient(age=25.0, weight=70.0, height=170.0, sex="male")
    ref = Patient(age=40.0, weight=70.0, height=170.0, sex="male")
    mid_m = Patient(age=60.0, weight=70.0, height=170.0, sex="male")
    elderly_m = Patient(age=73.0, weight=78.0, height=176.0, sex="male")
    elderly_f = Patient(age=75.0, weight=58.0, height=158.0, sex="female")
    edmark_f = Patient(age=44.0, weight=67.0, height=166.0, sex="female")

    # Pontzer 2021 / Henry 2005: adult BMR is flat from age 20 to 60, then declines -0.7%/yr above 60.
    assert young_m.bmr_scale() == pytest.approx(ref.bmr_scale(), rel=1e-9)
    assert mid_m.bmr_scale() == pytest.approx(ref.bmr_scale(), rel=1e-9)
    assert Patient(age=75.0, weight=70.0, height=170.0, sex="male").bmr_scale() == pytest.approx(
        1.0 - 0.007 * 15.0, rel=1e-6
    )

    r_ref, t_ref = RespiratoryModel(ref), ThermalModel(ref)
    r_ef, t_ef = RespiratoryModel(elderly_f), ThermalModel(elderly_f)
    r_em = RespiratoryModel(elderly_m)
    assert r_ref.vco2 == pytest.approx(3.6 * 70.0 * 0.8, rel=1e-6)
    assert t_ref.heat_production_basal == pytest.approx(70.0, rel=1e-6)
    assert (r_ef.vco2 / r_ref.vco2) == pytest.approx(
        t_ef.heat_production_basal / t_ref.heat_production_basal, rel=1e-9
    )
    assert 0.55 < r_ef.vco2 / r_ref.vco2 < 0.72
    # Jakobsson 2021 (age ~73): awake VO2I ~127-144 mL/min/m^2.
    vo2i_73m = (r_em.vco2 / r_em.rq) / elderly_m.bsa
    assert 122.0 <= vo2i_73m <= 145.0
    assert 1.75 <= edmark_f.functional_residual_capacity() <= 2.05

    # Peritoneal CO2 absorption scales sublinearly by BSA (Nguyen 2004) rather than age/sex BMR.
    pneumo = PneumoperitoneumModel()
    pneumo.start(14.0)
    for _ in range(180):
        pneumo.step(5.0)
    age30_m = Patient(age=30.0, weight=70.0, height=170.0, sex="male")
    age75_f = Patient(age=75.0, weight=70.0, height=170.0, sex="female")
    assert pneumo.co2_absorption_for_bsa_ml_min(age30_m.bsa) == pytest.approx(
        pneumo.co2_absorption_for_bsa_ml_min(age75_f.bsa), rel=1e-9
    )
    obese = Patient(age=44.0, weight=135.0, height=168.0, sex="female")
    ref_abs = pneumo.co2_absorption_for_bsa_ml_min(age30_m.bsa)
    obese_abs = pneumo.co2_absorption_for_bsa_ml_min(obese.bsa)
    assert 30.0 < ref_abs < obese_abs < 75.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_intubated_and_hmef_dead_space_syncs_resp_and_capnograph(engine_factory):
    """Securing the airway replaces extrathoracic dead space with ~75 mL apparatus/HMEF volume
    (Nunn 1959; Prat 2003; Morán 2006; Le Bourdellès 1996), syncing Capnograph while keeping va_baseline fixed."""
    petite = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=58.0, weight=57.0, height=158.0, sex="female",
    )
    tall = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=40.0, weight=85.0, height=185.0, sex="male",
    )
    va_base_petite = petite.resp.va_baseline
    vd_native_petite = petite.resp.vd_deadspace
    vd_native_tall = tall.resp.vd_deadspace

    petite.set_airway_mode("ETT")
    tall.set_airway_mode("ETT")
    assert petite.resp.vd_deadspace > vd_native_petite + 0.015
    assert tall.resp.vd_deadspace < vd_native_tall - 0.008
    assert petite.capno.dead_space == pytest.approx(petite.resp.vd_deadspace, abs=1e-9)
    assert sum(seg[0] for seg in petite.capno._column) == pytest.approx(petite.capno._col_len, abs=1e-9)
    assert petite.resp.va_baseline == pytest.approx(va_base_petite, abs=1e-9)

    # Extubating restores native conducting dead space and column length cleanly.
    petite.set_airway_mode("None")
    assert petite.resp.vd_deadspace == pytest.approx(vd_native_petite, abs=1e-9)
    assert petite.capno.dead_space == pytest.approx(vd_native_petite, abs=1e-9)
    assert sum(seg[0] for seg in petite.capno._column) == pytest.approx(petite.capno._col_len, abs=1e-9)


@pytest.mark.clinical
def test_propofol_and_fentanyl_induction_apnea_timing(engine_factory, advance_time):
    """Propofol 2 mg/kg induction preserves early minute-1 breathing before transient apnea
    (Rolly and Versichelen 1985: 37 ± 5 s after 2 mg/kg; cf. Taylor 1986: minute-1 VE ~67%
    and ~50 s apnea after 2.5 mg/kg), and fentanyl 2 mcg/kg + propofol 2 mg/kg recovers
    spontaneous effort within Naguib 2005 (2.7 ± 1.2 min from LOC)."""
    def _run_induction(prop_mg_kg: float, dur_s: float, fent_ug_kg: float = 0.0):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", rng_seed=1, concomitant_opioids=(fent_ug_kg > 0.0)),
            start=True, age=40, weight=70.0, height=170.0, sex="male",
        )
        eng.set_airway_mode("ETT")
        eng.set_fgf(10.0, 0.0)
        for sec in range(-180, 0):
            if fent_ug_kg > 0.0 and sec == -120:
                eng.give_drug_bolus("Fentanyl", fent_ug_kg * eng.patient.weight)
            advance_time(eng, 1.0, dt=1.0, monitors=False)
        base_mv = eng.resp.state.mv
        apnea_s: list[int] = []
        loc_s: int | None = None
        m1_mvs: list[float] = []
        for sec in range(360):
            eng.infusion_rates["propofol"] = (prop_mg_kg * eng.patient.weight / dur_s) if sec < dur_s else 0.0
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            if loc_s is None and eng.state.loc >= 0.5:
                loc_s = sec + 1
            if eng.resp.state.apnea:
                apnea_s.append(sec + 1)
            if sec < 60:
                m1_mvs.append(eng.resp.state.mv)
        assert loc_s is not None and apnea_s
        return loc_s, apnea_s[0], apnea_s[-1], len(apnea_s), sum(m1_mvs) / len(m1_mvs) / base_mv

    _, a0_rolly, _, dur_rolly, m1_rolly = _run_induction(2.0, 20.0)
    assert a0_rolly >= 45
    assert 20 <= dur_rolly <= 65
    assert m1_rolly >= 0.45

    loc_nag, a0_nag, a1_nag, dur_nag, _ = _run_induction(2.0, 20.0, fent_ug_kg=2.0)
    assert a0_nag >= 30  # Does not cut off before the 20-s propofol bolus finishes.
    assert 90 <= (a1_nag - loc_nag) <= 234  # Naguib 2005: 162 ± 72 s from LOC.
    assert dur_nag > dur_rolly + 30


@pytest.mark.invariant
def test_alveolar_gas_conservation_is_continuous_across_near_apnea_va():
    """Alveolar gas conservation and Dalton sum stay continuous across effective_va = 1e-4."""
    pao2s = []
    for va in (5e-5, 1.5e-4):
        rm = RespiratoryModel(Patient())
        rm.equilibrate_oxygen(0.95, 1.0, 5.0, fin2=0.05)
        for _ in range(30):
            st = rm.step(
                1.0, 0.0, 0.0, 0.0, fio2=0.95, fin2=0.05,
                cardiac_output=5.0, mech_rr=0.0, mech_vt_l=0.0, mech_va_l_min=va,
                measured_breaths=True,
            )
        assert st.va == pytest.approx(va, abs=1e-9)
        pao2s.append((st.p_arterial_o2, st.pa_co2, st.p_alveolar_o2 + st.p_alveolar_co2 + rm.alveolar_fn2 * 713.0))
    assert abs(pao2s[0][0] - pao2s[1][0]) < 1.5
    assert abs(pao2s[0][1] - pao2s[1][1]) < 0.2
    assert pao2s[0][2] == pytest.approx(713.0, abs=1.0)
    assert pao2s[1][2] == pytest.approx(713.0, abs=1.0)


@pytest.mark.invariant
def test_zero_dt_step_preserves_pulmonary_methb_idempotently():
    """A zero-dt respiratory step preserves internal pulmonary MetHb fraction idempotently."""
    rm0 = RespiratoryModel(Patient())
    rm0.step(1.0, 0.0, 0.0, 0.0, methb_fraction=0.25)
    mh_before = rm0._pulm_methb_fraction
    assert mh_before > 0.1
    rm0.step(0.0, 0.0, 0.0, 0.0, methb_fraction=0.0)
    assert rm0._pulm_methb_fraction == pytest.approx(mh_before)


@pytest.mark.invariant
def test_extreme_direct_api_blood_volume_and_co_stay_finite():
    """Extreme direct-API blood volume and non-finite cardiac output remain finite and bounded."""
    rm_ext = RespiratoryModel(Patient())
    st_ext = rm_ext.step(1.0, 0.0, 0.0, 0.0, cardiac_output=float("inf"), blood_volume_ml=1e-16)
    assert math.isfinite(st_ext.p_arterial_o2) and st_ext.p_arterial_o2 >= 0.0
    assert math.isfinite(st_ext.pa_co2) and st_ext.pa_co2 >= 0.0
    assert 0.0 <= st_ext.sao2 <= 100.0


@pytest.mark.clinical
def test_hypoxic_ventilatory_decline_recovers_faster_under_hyperoxia():
    """Easton 1988: hyperoxia accelerates recovery of hypoxic ventilatory decline
    compared with room air, restoring stronger ventilation on hypoxic re-challenge
    without erasing sustained exposure during brief normoxic blips."""
    pt = Patient()
    rm_air = RespiratoryModel(pt)
    rm_air.equilibrate_oxygen(0.21)
    for _ in range(900):
        rm_air.step(1.0, 0.0, 0.0, 0.0, fio2=0.11, fin2=0.89, cardiac_output=5.0)
    assert rm_air.state.p_arterial_o2 < 60.0
    assert rm_air._hypoxic_decline > 0.20

    # Brief 5 s normoxic blip decays the exposure timer smoothly rather than resetting it to zero.
    rm_blip = copy.deepcopy(rm_air)
    for _ in range(5):
        rm_blip.step(1.0, 0.0, 0.0, 0.0, fio2=0.50, fin2=0.50, cardiac_output=5.0)
    assert rm_blip._hypoxic_exposure_s > 100.0

    # Recover for 8 min once both arms exceed PaO2 >= 60 mmHg (Easton 1988 ~7-min hyperoxic recovery).
    rm_o2 = copy.deepcopy(rm_air)
    for _ in range(480):
        rm_air.step(1.0, 0.0, 0.0, 0.0, fio2=0.21, fin2=0.79, cardiac_output=5.0)
        rm_o2.step(1.0, 0.0, 0.0, 0.0, fio2=1.0, fin2=0.0, cardiac_output=5.0)
    assert rm_air.state.p_arterial_o2 >= 60.0 and rm_o2.state.p_arterial_o2 > 300.0
    assert rm_o2._hypoxic_decline < rm_air._hypoxic_decline * 0.5

    # Re-equilibrate both arms to room air so hypoxic re-challenge starts from matched alveolar O2,
    # confirming the behavioral HVR recovery advantage after hyperoxia.
    rm_air.equilibrate_oxygen(0.21, fin2=0.79)
    rm_o2.equilibrate_oxygen(0.21, fin2=0.79)
    for _ in range(90):
        rm_air.step(1.0, 0.0, 0.0, 0.0, fio2=0.11, fin2=0.89, cardiac_output=5.0)
        rm_o2.step(1.0, 0.0, 0.0, 0.0, fio2=0.11, fin2=0.89, cardiac_output=5.0)
    assert rm_o2.state.mv > rm_air.state.mv + 0.3


@pytest.mark.clinical
def test_propofol_sedation_preserves_respiratory_rate_while_lowering_tidal_volume():
    """Goodman 1987 / Blouin 1991: sedative propofol depresses tidal volume and blunts
    the hypercapnic rate slope while preserving resting respiratory rate before deep-bolus slowing."""
    pt = Patient(age=55.0, weight=75.0, height=170.0, sex="male", baseline_rr=15.0)
    base = _breath(pt, ce_prop=0.0)
    states = {}
    for ce in (1.0, 1.5, 2.0, 2.5):
        rm = RespiratoryModel(pt)
        rm.initialize_drug_effects(ce, 0.0)
        for _ in range(300):
            st = rm.step(1.0, ce_prop=ce, ce_remi=0.0, fio2=0.35, unconscious=min(1.0, max(0.0, (ce - 1.8) / 1.5)))
        assert abs(st.rr - base.rr) <= 1.2
        assert st.vt < base.vt
        states[ce] = st
    # At Ce = 2.5 mcg/mL, tidal volume falls substantially while rate remains near baseline.
    assert states[2.5].vt / base.vt < 0.72
    assert states[2.5].rr / base.rr > 0.95
    # Deep propofol still reduces rate as medullary suppression approaches apnea.
    deep = _breath(pt, ce_prop=6.0)
    assert deep.rr < base.rr * 0.80


@pytest.mark.invariant
def test_post_apnea_reopening_with_low_vq_keeps_capillary_gas_bounded():
    """Post-apnea reopening with low V/Q onto FiO2 1.0 or 0.0 keeps capillary O2 and SO2 bounded."""
    reopen_po2 = {}
    for reopen_fio2 in (1.0, 0.0):
        rm = RespiratoryModel(Patient())
        rm.equilibrate_oxygen(0.21, 1.0, 5.0, fin2=0.79)
        for _ in range(90):
            ap_st = rm.step(
                1.0, 6.0, 10.0, 0.0, fio2=0.21, fin2=0.79,
                cardiac_output=4.5, mech_rr=0.0, mech_vt_l=0.0, mech_va_l_min=0.0,
                shunt_fraction=0.35, vq_mismatch=0.65,
            )
        assert ap_st.sao2 < 85.0
        st = rm.step(
            1.0, 6.0, 10.0, 0.0, fio2=reopen_fio2, fin2=1.0 - reopen_fio2,
            cardiac_output=4.5, mech_rr=12.0, mech_vt_l=0.5, mech_va_l_min=4.2,
            shunt_fraction=0.35, vq_mismatch=0.65,
        )
        assert math.isfinite(st.p_arterial_o2) and st.p_arterial_o2 >= 0.0
        assert math.isfinite(st.sao2) and 0.0 <= st.sao2 <= 100.0
        assert math.isfinite(st.pa_co2) and st.pa_co2 > 0.0
        for _ in range(15):
            st = rm.step(
                1.0, 6.0, 10.0, 0.0, fio2=reopen_fio2, fin2=1.0 - reopen_fio2,
                cardiac_output=4.5, mech_rr=12.0, mech_vt_l=0.5, mech_va_l_min=4.2,
                shunt_fraction=0.35, vq_mismatch=0.65,
            )
            assert math.isfinite(st.p_arterial_o2) and st.p_arterial_o2 >= 0.0
            assert math.isfinite(st.sao2) and 0.0 <= st.sao2 <= 100.0
        reopen_po2[reopen_fio2] = st.p_arterial_o2
    assert reopen_po2[1.0] > reopen_po2[0.0] + 5.0


@pytest.mark.clinical
def test_sevoflurane_potentiates_hypercapnic_opioid_depression_while_hypoxic_drive_stays_additive():
    """Dahan 2001 (n=9, clamped PETCO2 48.3 +/- 0.5 mmHg SEM): sub-anesthetic sevoflurane
    and alfentanil (extended across opioids) synergistically depress resting hypercapnic
    ventilation while hypoxic drive stays additive. Single-agent propofol C50 shift
    (Olofsen 2010) remains unchanged."""
    pt = Patient(age=40.0, weight=70.0, height=170.0, sex="male")
    # Olofsen 2010 propofol-only C50 shift lowers opioid C50 and stacks further with sevoflurane.
    prop_only_c50 = RespiratoryModel._anesthetic_opioid_c50_factor(1.0, 0.0)
    assert 0.78 <= prop_only_c50 <= 0.90
    assert RespiratoryModel._anesthetic_opioid_c50_factor(0.0, 0.25) < 0.88
    assert RespiratoryModel._anesthetic_opioid_c50_factor(1.0, 0.25) < prop_only_c50

    def _mv_at_48(mac_sevo: float, ce_remi: float) -> float:
        rm = RespiratoryModel(pt)
        rm.initialize_drug_effects(0.0, ce_remi, mac_sevo=mac_sevo)
        for _ in range(240):
            rm.state.pa_co2 = rm.state.p_alveolar_co2 = 48.0
            rm.state.p_arterial_o2 = 200.0
            st = rm.step(1.0, ce_prop=0.0, ce_remi=ce_remi, mac_sevo=mac_sevo, fio2=0.5)
        return float(st.mv)

    mv0 = _mv_at_48(0.0, 0.0)
    f_sevo = _mv_at_48(0.25, 0.0) / mv0
    f_remi = _mv_at_48(0.0, 1.0) / mv0
    f_combo = _mv_at_48(0.25, 1.0) / mv0
    # Combined hypercapnic ventilation falls strictly further than multiplicative additivity.
    assert f_combo < f_sevo * f_remi - 0.03

    # Hypoxic chemoreflex scaling remains multiplicative/additive without extra sevo-opioid HVR cross-term.
    def _hvr(mac_sevo: float, ce_remi: float) -> float:
        rm = RespiratoryModel(pt)
        for _ in range(90):
            d = rm._step_hypoxic_control(1.0, 0.0, mac_sevo, ce_remi=ce_remi, pao2_override=48.0)
        return d

    h0 = _hvr(0.0, 0.0)
    assert (_hvr(0.10, 0.5) / h0) == pytest.approx((_hvr(0.10, 0.0) / h0) * (_hvr(0.0, 0.5) / h0), rel=1e-6)


@pytest.mark.clinical
@pytest.mark.invariant
def test_morphine_hydromorphone_c50_shift_and_unshifted_hvr_separation():
    """Morphine and hydromorphone share anesthetic leftward C50 shifting (Olofsen 2010;
    Dahan 2001 extended) while keeping Olofsen 2026 single-drug values exact at c50_factor=1.0,
    staying bounded on non-finite/extreme inputs, and separating unshifted HVR from shifted CO2 drive."""
    from anasim.patient.pd.anesthesia import (
        opioid_controller_fraction,
        opioid_rate_fraction,
    )

    for morph, hydro in ((12.0, 0.0), (0.0, 2.0), (8.0, 1.0)):
        c_base = opioid_controller_fraction(morph, hydro)
        r_base = opioid_rate_fraction(morph, hydro)
        assert opioid_controller_fraction(morph, hydro, c50_factor=1.0) == pytest.approx(c_base, rel=1e-12)
        assert opioid_rate_fraction(morph, hydro, c50_factor=1.0) == pytest.approx(r_base, rel=1e-12)
        assert opioid_controller_fraction(morph, hydro, c50_factor=0.75) < c_base
        assert opioid_rate_fraction(morph, hydro, c50_factor=0.75) < r_base
        assert opioid_controller_fraction(morph, hydro, c50_factor=1.5) > c_base
        assert opioid_rate_fraction(morph, hydro, c50_factor=1.5) > r_base

    # Defensive non-finite, negative, and unbounded c50_factor inputs stay finite and ordered.
    assert opioid_controller_fraction(0.0, 0.0, c50_factor=0.5) == 1.0
    assert opioid_rate_fraction(-5.0, float("nan"), c50_factor=0.5) == 1.0
    c_m10 = opioid_controller_fraction(10.0, 0.0)
    r_h2 = opioid_rate_fraction(0.0, 2.0)
    assert opioid_controller_fraction(10.0, 0.0, c50_factor=float("nan")) == pytest.approx(c_m10, rel=1e-12)
    assert opioid_rate_fraction(0.0, 2.0, c50_factor=float("nan")) == pytest.approx(r_h2, rel=1e-12)
    c_neg = opioid_controller_fraction(10.0, 0.0, c50_factor=-1.0)
    r_inf = opioid_rate_fraction(0.0, 2.0, c50_factor=float("inf"))
    assert 0.0 < c_neg < c_m10
    assert r_h2 < r_inf <= 1.0

    # RespiratoryModel HVR stays unshifted when opioid_hvr_fraction is passed separately.
    pt = Patient(age=40.0, weight=70.0, height=170.0, sex="male")
    c50_fac = RespiratoryModel._anesthetic_opioid_c50_factor(0.0, 0.25)
    unshifted = opioid_controller_fraction(12.0, 0.0)
    shifted = opioid_controller_fraction(12.0, 0.0, c50_factor=c50_fac)
    assert shifted < unshifted

    def _step_hvr_drive(hvr_frac: float | None) -> float:
        rm = RespiratoryModel(pt)
        for _ in range(120):
            rm.state.pa_co2 = rm.state.p_alveolar_co2 = 40.0
            rm.state.p_arterial_o2 = 48.0
            st = rm.step(
                1.0,
                ce_prop=0.0,
                ce_remi=0.0,
                mac_sevo=0.25,
                fio2=0.14,
                opioid_controller_fraction=shifted,
                opioid_hvr_fraction=hvr_frac,
            )
        return float(st.mv)

    assert _step_hvr_drive(unshifted) > _step_hvr_drive(None)


@pytest.mark.clinical
def test_sevoflurane_and_midazolam_potentiate_morphine_respiratory_depression(
    engine_factory, advance_time,
):
    """Sub-anesthetic sevoflurane and midazolam potentiate morphine hypercapnic ventilatory
    depression supra-additively relative to single-agent reductions (extending propofol-remifentanil
    in Olofsen 2010, sevoflurane-alfentanil in Dahan 2001, and midazolam-fentanyl in Bailey 1990)."""
    base_awake = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=35.0, weight=70.0, height=175.0, sex="male",
    )
    sevo_warm = copy.deepcopy(base_awake)
    sevo_warm.set_airway_mode("Mask")
    sevo_warm.set_fgf(6.0, 4.0)
    sevo_warm.set_vaporizer(0.20 * 2.1)
    advance_time(sevo_warm, 300.0, dt=2.0, monitors=False)
    midaz_warm = copy.deepcopy(base_awake)
    midaz_warm.give_drug_bolus("midazolam", 5.0)
    advance_time(midaz_warm, 60.0, dt=2.0, monitors=False)

    def _min_mv(template, *, give_morphine: bool = True) -> float:
        eng = copy.deepcopy(template)
        if give_morphine:
            eng.give_drug_bolus("morphine", 10.0)
        min_mv = eng.state.mv
        for _ in range(120):
            advance_time(eng, 5.0, dt=5.0, monitors=False)
            min_mv = min(min_mv, eng.state.mv)
        return float(min_mv)

    mv_base = float(base_awake.state.mv)
    mv_morph = _min_mv(base_awake)
    mv_sevo_only = _min_mv(sevo_warm, give_morphine=False)
    mv_midaz_only = _min_mv(midaz_warm, give_morphine=False)
    mv_morph_sevo = _min_mv(sevo_warm)
    mv_morph_midaz = _min_mv(midaz_warm)
    assert mv_morph < mv_base - 0.3
    assert mv_morph_sevo < min(mv_morph, mv_sevo_only) - 0.15
    assert mv_morph_midaz < min(mv_morph, mv_midaz_only) - 0.15
    assert (mv_base - mv_morph_sevo) > (mv_base - mv_morph) + (mv_base - mv_sevo_only)
    assert (mv_base - mv_morph_midaz) > (mv_base - mv_morph) + (mv_base - mv_midaz_only)


@pytest.mark.clinical
def test_nitrous_oxide_hypoxic_ventilatory_depression_matches_literature():
    """N2O weakly depresses HVR at 0.1-0.2 MAC relative to halogenated volatiles
    (Knill and Clement 1982; Dahan and Ward 1994 found no significant depression at 20% N2O)
    and depresses HVR strongly at 30-50% N2O and higher concentrations (Yacoub 1976)."""
    pt = Patient(age=35.0, weight=70.0, height=175.0, sex="male")

    def _hvr(*, mac_n2o: float = 0.0, mac_sevo: float = 0.0) -> float:
        rm = RespiratoryModel(pt)
        base_mv = 0.0
        for _ in range(180):
            rm.state.pa_co2 = rm.state.p_alveolar_co2 = 40.0
            rm.state.p_arterial_o2 = 120.0
            rm.state.p_alveolar_o2 = 125.0
            base_mv = rm.step(
                1.0, ce_prop=0.0, ce_remi=0.0, mac_sevo=mac_sevo, mac_n2o=mac_n2o, fio2=0.5,
            ).mv
        hyp_mv = 0.0
        for _ in range(90):
            rm.state.pa_co2 = rm.state.p_alveolar_co2 = 40.0
            rm.state.p_arterial_o2 = 48.0
            rm.state.p_alveolar_o2 = 53.0
            hyp_mv = rm.step(
                1.0, ce_prop=0.0, ce_remi=0.0, mac_sevo=mac_sevo, mac_n2o=mac_n2o, fio2=0.14,
            ).mv
        return float(hyp_mv - base_mv)

    h0 = _hvr()
    r_01 = _hvr(mac_n2o=0.10) / h0
    r_02 = _hvr(mac_n2o=0.19) / h0
    r_05 = _hvr(mac_n2o=0.48) / h0
    r_07 = _hvr(mac_n2o=0.67) / h0
    r_sevo_01 = _hvr(mac_sevo=0.10) / h0

    assert 0.88 <= r_01 <= 0.96
    assert r_01 > r_sevo_01 + 0.15  # Much weaker than halogenated 0.1 MAC (Knill and Clement 1982)
    assert 0.72 <= r_02 <= 0.88     # Modest ~15-25% calibrated attenuation at 20% N2O (vs 0% in Dahan and Ward 1994)
    assert 0.35 <= r_05 <= 0.52     # ~50% HVR reduction at 50% N2O (Yacoub 1976)
    assert 0.22 <= r_07 <= 0.38     # Deeper HVR depression at 70% N2O (extrapolated above Yacoub 1976 30-50%)
    assert r_01 > r_02 > r_05 > r_07
    assert _hvr(mac_n2o=-0.2) == pytest.approx(h0, rel=1e-9)


@pytest.mark.clinical
@pytest.mark.invariant
def test_nociceptive_respiratory_drive_stimulates_spontaneous_ventilation(engine_factory, advance_time):
    """Eger 1972 (N=30, isoflurane, extended here to sevoflurane), Borgbjerg 1996 (N=10), Sarton 1997 (N=8): surgical incision during
    spontaneous volatile anesthesia raises RR and MV and lowers PaCO2 via chemoreflex-independent
    tonic drive and leftward CO2 threshold shift; opioid blunts it, brain death zeroes it, and
    dynamics are dt-invariant and finite on bad inputs."""
    from anasim.core.projection import nociceptive_respiratory_drive

    sevo_base = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=175.0, sex="male",
    )
    sevo_base.set_airway_mode("Mask")
    sevo_base.set_fgf(6.0, 4.0)
    sevo_base.set_vaporizer(2.2)
    op_eng = copy.deepcopy(sevo_base)
    op_eng.enable_tci("remi", 3.0)
    advance_time(sevo_base, 600.0, dt=2.0, monitors=False)
    advance_time(op_eng, 600.0, dt=2.0, monitors=False)

    def _run_stim(eng, dt: float) -> tuple[float, float, float, float, float, float]:
        rr0, mv0, co2_0 = eng.state.rr, eng.state.mv, eng.state.pa_co2
        eng.start_disturbance("stim_sustained_surgery")
        advance_time(eng, 180.0, dt=dt, monitors=False)
        return rr0, eng.state.rr, mv0, eng.state.mv, co2_0, eng.state.pa_co2

    rr0, rr1, mv0, mv1, co2_0, co2_1 = _run_stim(copy.deepcopy(sevo_base), 1.0)
    _, rr1_f, _, mv1_f, _, co2_1_f = _run_stim(copy.deepcopy(sevo_base), 0.2)
    _, _, mv_op0, mv_op1, _, _ = _run_stim(op_eng, 1.0)

    assert rr1 > rr0 * 1.15
    assert mv1 > mv0 * 1.15
    assert co2_1 < co2_0 - 1.5
    assert (mv_op1 - mv_op0) < 0.75 * (mv1 - mv0)
    assert abs(rr1 - rr1_f) < 0.8 and abs(mv1 - mv1_f) < 0.3 and abs(co2_1 - co2_1_f) < 0.8

    bd = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    bd.cerebral.anoxic_s = 700.0
    bd.cerebral.cortical_injury = 1.0
    bd.cerebral.brainstem_injury = 1.0
    bd.start_disturbance("stim_sustained_surgery")
    assert nociceptive_respiratory_drive(bd, 1.0) == 0.0

    # Teardown clears latched _nociceptive_drive immediately and substepped dt=2.0 matches dt=0.2.
    sub_vals = {}
    for sub_dt in (0.2, 2.0):
        se = engine_factory(config=SimulationConfig(mode="awake", dt=sub_dt, rng_seed=1), start=True)
        se.start_disturbance("stim_sustained_surgery")
        advance_time(se, 20.0, dt=sub_dt, monitors=False)
        sub_vals[sub_dt] = se.resp._nociceptive_drive
        if sub_dt == 2.0:
            se.stop_events()
            assert se.resp._nociceptive_drive == 0.0
    assert abs(sub_vals[0.2] - sub_vals[2.0]) < 0.01

    rm = RespiratoryModel(Patient())
    for bad in (float("nan"), float("inf"), -2.0):
        st = rm.step(1.0, ce_prop=0.0, ce_remi=0.0, nociceptive_drive=bad)
        assert math.isfinite(st.mv) and math.isfinite(st.pa_co2)


@pytest.mark.invariant
def test_respiration_extreme_inputs_huge_dt_and_blood_gas_nonfinite_content(patient):
    """RespiratoryModel.step bounds extreme N2O uptake, lung volume, and dt cleanly, and
    po2_and_sat_from_content rejects non-finite O2 content with ValueError."""
    rm_inf = RespiratoryModel(patient)
    st_inf = rm_inf.step(
        1e9, ce_prop=0.0, ce_remi=0.0,
        n2o_uptake_l_min=math.inf, lung_volume_l=1e308, vq_mismatch=0.5,
    )
    assert math.isfinite(st_inf.pa_co2) and st_inf.pa_co2 > 0.0
    assert math.isfinite(st_inf.p_arterial_o2) and st_inf.p_arterial_o2 >= 0.0
    assert math.isfinite(st_inf.sao2) and 0.0 <= st_inf.sao2 <= 100.0

    # Extreme finite inputs clamp identically to the 50.0 ceilings.
    rm_a, rm_b = RespiratoryModel(patient), RespiratoryModel(patient)
    st_a = rm_a.step(
        1.0, ce_prop=0.0, ce_remi=0.0,
        n2o_uptake_l_min=1e308, lung_volume_l=1e308, vq_mismatch=0.5,
    )
    st_b = rm_b.step(
        1.0, ce_prop=0.0, ce_remi=0.0,
        n2o_uptake_l_min=50.0, lung_volume_l=50.0, vq_mismatch=0.5,
    )
    assert st_a.pa_co2 == pytest.approx(st_b.pa_co2, abs=1e-9)
    assert st_a.p_arterial_o2 == pytest.approx(st_b.p_arterial_o2, abs=1e-9)

    for bad_content in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="O2 content must be finite"):
            po2_and_sat_from_content(bad_content, 14.0, 27.0, 40.0)
    assert po2_and_sat_from_content(0.0, 14.0, 27.0, 40.0) == (0.0, 0.0)
    assert po2_and_sat_from_content(-0.01, 14.0, 27.0, 40.0) == (0.0, 0.0)


@pytest.mark.clinical
@pytest.mark.invariant
def test_moderate_vq_o2_responsiveness_copd_bmi_blunting_cap_and_share_conservation():
    """moderate_vq_awake (AWAKE_VQ_RATIO=0.30) responds better to FiO2 0.35-0.40 than LOW_VQ_RATIO=0.05,
    obesity V/Q scaling is blunted by COPD and capped at BMI 50, and denom > 0.85 conserves 3-unit shares."""
    # 1. At identical total V/Q share, moderate_vq_awake (V/Q=0.30) yields higher PaO2 at FiO2 0.35-0.40.
    base_pt = Patient(age=40.0, weight=70.0, height=170.0, sex="male")
    for fio2 in (0.35, 0.40):
        rm_mod = RespiratoryModel(base_pt)
        rm_low = RespiratoryModel(base_pt)
        rm_mod.moderate_vq_awake, rm_mod.low_vq_awake = 0.12, 0.0
        rm_low.moderate_vq_awake, rm_low.low_vq_awake = 0.0, 0.12
        rm_mod.equilibrate_oxygen(fio2)
        rm_low.equilibrate_oxygen(fio2)
        assert rm_mod.state.p_arterial_o2 > rm_low.state.p_arterial_o2 + 12.0

    # 2. COPD blunts obesity-driven awake V/Q mismatch and BMI scaling caps at 50 kg/m^2.
    rm_ob = RespiratoryModel(Patient(age=40.0, weight=130.0, height=170.0, sex="male", copd_severity=0.0))
    rm_ob_copd = RespiratoryModel(Patient(age=40.0, weight=130.0, height=170.0, sex="male", copd_severity=1.0))
    assert rm_ob_copd.moderate_vq_awake < rm_ob.moderate_vq_awake - 0.015
    assert rm_ob_copd.low_vq_awake < rm_ob.low_vq_awake - 0.003

    rm_bmi50 = RespiratoryModel(Patient(age=40.0, weight=144.5, height=170.0, sex="male"))  # BMI 50.0
    rm_bmi58 = RespiratoryModel(Patient(age=40.0, weight=167.62, height=170.0, sex="male"))  # BMI 58.0
    assert rm_bmi58.moderate_vq_awake == pytest.approx(rm_bmi50.moderate_vq_awake, abs=1e-12)
    assert rm_bmi58.low_vq_awake == pytest.approx(rm_bmi50.low_vq_awake, abs=1e-12)

    # 3. When denom > 0.85, low_vq_fraction clamps at 0.85 and 3-unit shares still sum to _low_vq_share <= 1.0.
    rm_cap = RespiratoryModel(base_pt)
    rm_cap.moderate_vq_awake = 0.50
    rm_cap.low_vq_copd = 0.40
    rm_cap.low_vq_awake = 0.25
    rm_cap.shunt_fraction = 0.05
    rm_cap._set_low_vq(unconscious=1.0, airway_pressure=0.0, vq_mismatch=0.5)
    assert rm_cap.low_vq_fraction == pytest.approx(0.85, abs=1e-12)
    assert 0.0 < rm_cap._low_vq_share <= 1.0
    assert sum(u.share for u in rm_cap._low_vq_units) == pytest.approx(rm_cap._low_vq_share, abs=1e-12)
