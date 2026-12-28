"""Integrated responses of the reduced patient-condition models."""

import copy
import math
from dataclasses import asdict

import pytest

from anasim.core.enums import RhythmType
from anasim.core.state import AirwayType, SimulationConfig
from anasim.monitors.capno import Capnograph
from anasim.patient.patient import Patient
from anasim.patient.pk_models import (
    EtomidatePK,
    GlycopyrrolatePK,
    MilrinonePK,
    MorphinePK,
    RocuroniumPK,
)
from anasim.patient.volatile_pk import VolatilePK
from anasim.physiology.respiration import RespiratoryModel


def _ventilate(engine, rr=12):
    engine.set_airway_mode(AirwayType.ETT)
    engine.set_fgf(5.0, 0.0)
    engine.set_vent_settings(rr=rr, vt=0.5, peep=5, ie="1:2", mode="VCV")
    engine.set_vent_power(True)


def test_limited_coronary_reserve_causes_reversible_ischemia_during_normoxic_tachycardia(
    engine_factory, advance_time,
):
    engines = [
        engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            coronary_flow_reserve=reserve,
            baseline_rr=0,
        )
        for reserve in (5, 1.3)
    ]
    for engine in engines:
        _ventilate(engine)
        advance_time(engine, 30, dt=5.0, monitors=False)
        assert engine.state.myocardial_ischemia < 0.01
        engine.set_rhythm(RhythmType.SVT.value)
        advance_time(engine, 90, dt=5.0, monitors=False)
        assert engine.state.sao2 > 98
    normal, coronary = engines
    peak = coronary.state.myocardial_ischemia
    assert normal.state.myocardial_ischemia < 0.01
    assert peak > 0.25
    assert coronary.state.coronary_supply_demand_ratio < 1
    assert coronary.state.st_depression_mv > 0.075
    assert coronary.state.co < 0.90 * normal.state.co
    coronary.set_rhythm(RhythmType.SINUS.value)
    advance_time(coronary, 180, dt=5.0, monitors=False)
    assert coronary.state.myocardial_ischemia < 0.15 * peak
    assert coronary.state.co > 0.9 * coronary.hemo.base_co_l_min

    anemic = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True,
        coronary_flow_reserve=1.3,
        baseline_hb=8,
        baseline_rr=0,
    )
    _ventilate(anemic)
    advance_time(anemic, 90, dt=5.0, monitors=False)
    assert anemic.state.sao2 > 98
    assert anemic.state.myocardial_ischemia > 0.15


def test_heart_failure_profiles_change_output_afterload_response_and_fluid_tolerance(
    engine_factory, advance_time,
):
    output, pressure, water, pressor_output = {}, {}, {}, {}
    for failure in ("none", "hfref", "hfpef"):
        base = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            heart_failure=failure,
        )
        advance_time(base, 30, monitors=False)
        # Chronic filling pressure alone does not flood the lungs.
        assert base.state.lung_water == 0
        output[failure] = base.state.co

        pressor = copy.deepcopy(base)
        pressor.give_drug_bolus("Phenylephrine", 200)
        advance_time(pressor, 60, monitors=False)
        pressor_output[failure] = pressor.state.co / output[failure]

        fluid = base
        fluid.give_fluid(1000)
        advance_time(fluid, 300, dt=5.0, monitors=False)
        pressure[failure], water[failure] = fluid.state.lap, fluid.state.lung_water
    assert output["hfref"] < output["hfpef"] < output["none"]
    assert pressor_output["hfref"] < pressor_output["hfpef"]
    assert pressure["hfpef"] > 1.5 * pressure["none"]
    assert pressure["hfref"] > 25
    assert water["none"] == 0
    assert water["hfref"] > water["hfpef"] > 0.1

    overload = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        heart_failure="hfref",
        start=True,
    )
    overload.set_fgf(0.2, 1.8)
    advance_time(overload, 60.0, dt=5.0, monitors=False)
    co_before = overload.state.co
    overload.give_fluid(3000.0)
    advance_time(overload, 1260.0, dt=10.0, monitors=False)
    assert not overload.state.cardiac_arrest
    assert overload.state.co < co_before
    assert overload.state.lung_water > 4.0 and overload.state.spo2 < 95.0

    # A 750 mL crystalloid bolus in HFrEF + severe CAD should not trigger flash edema arrest.
    cad_hf = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True,
        age=72,
        weight=80,
        height=175,
        sex="male",
        heart_failure="hfref",
        coronary_flow_reserve=1.8,
    )
    cad_hf.give_drug_bolus("roc", 80.0)
    cad_hf.set_drug_rate("roc", 10.0)
    cad_hf.give_fluid(750.0)
    advance_time(cad_hf, 900.0, dt=10.0, monitors=False)
    assert not cad_hf.state.cardiac_arrest
    assert cad_hf.state.lung_water < 3.0


def test_chronic_low_output_changes_flow_sensitive_drug_exposure(engine_factory, advance_time):
    normal, failure = (
        engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            heart_failure=condition,
            baseline_rr=0,
        )
        for condition in ("none", "hfref")
    )
    for engine in (normal, failure):
        _ventilate(engine)
        engine.give_drug_bolus("Fentanyl", 100)
        advance_time(engine, 120, monitors=False)
        assert engine.state.sao2 > 98
    assert failure.state.fentanyl_cp > 1.15 * normal.state.fentanyl_cp


def test_copd_has_persistent_obstruction_gas_trapping_and_wasted_ventilation(
    engine_factory, advance_time,
):
    normal, copd = (
        engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            copd_severity=severity,
            baseline_rr=0,
        )
        for severity in (0, 1)
    )
    for engine in (normal, copd):
        _ventilate(engine, rr=24)
        advance_time(engine, 120, monitors=False)
        assert engine.state.vt == pytest.approx(500, abs=5)
    assert copd.resp.frc > 1.5 * normal.resp.frc
    assert copd.vent.monitors.auto_peep > normal.vent.monitors.auto_peep + 3
    assert copd.state.paw_peak > normal.state.paw_peak + 5
    assert copd.state.pa_co2 > normal.state.pa_co2 + 2
    # Acute bronchospasm resolves; the chronic obstruction remains.
    copd.set_bronchospasm(0.8)
    advance_time(copd, 10, monitors=False)
    copd.set_bronchospasm(0)
    advance_time(copd, 30, monitors=False)
    assert copd.state.bronchospasm == 0
    assert copd.resp_mech.resistance > 1.5 * normal.resp_mech.resistance

    # Replay the expired gas through an analyzer without obstruction. COPD
    # delays the CO2 rise for the same flow and end-tidal value.
    analyzer = Capnograph(copd.capno.dead_space)
    copd.capno.reset()
    differences = []
    for _ in range(120):
        copd.step(0.1)
        for duration, change, _, _, _ in copd.vent.samples:
            analyzer.step(duration, change, copd.resp.state.etco2)
        differences.append(analyzer.co2 - copd.state.capno_co2)
    assert copd.state.etco2_signal_valid
    assert max(differences) > 5

    # Trapped COPD hyperinflation does not double exchangeable alveolar O2 reserve during apnea.
    apnea_times = []
    for severity in (0.0, 1.0):
        model = RespiratoryModel(Patient(age=40, weight=70, height=170, copd_severity=severity))
        model.equilibrate_oxygen(1.0)
        sec = 0
        while model.state.sao2 >= 90.0 and sec < 900:
            model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, airway_patency=0.0, unconscious=1.0)
            sec += 1
        apnea_times.append(sec)
    assert apnea_times[1] < apnea_times[0]


@pytest.mark.clinical
def test_copd_controlled_oxygen_response(engine_factory, advance_time):
    """Wagner 1977 and DeGaute 1981 COPD controlled-oxygen responses.

    Advanced COPD breathing air has PaO2 38-71 mmHg from V/Q mismatch rather
    than shunt, so supplemental O2 corrects hypoxemia (Wagner 1977). Controlled
    oxygen (FiO2 0.28) raises PaO2 and PvO2 with a modest PaCO2 rise and pH fall
    (DeGaute's cardiac-index drop from 3.9 to 3.4 L/min/m^2 in moderate hypoxemia
    vs 4.0 unchanged at PaO2 40 mmHg is not modeled).
    """
    exac = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True,
        age=64,
        weight=68,
        height=170,
        sex="male",
        copd_severity=1.0,
    )
    exac.set_bronchospasm(0.45)
    exac.set_airway_mode(AirwayType.MASK)
    exac.set_fgf(0.0, 15.0)
    advance_time(exac, 480, dt=5.0, monitors=False)
    air_pao2 = exac.state.pao2
    air_pvo2 = exac.resp.state.pv_o2
    air_paco2 = exac.state.pa_co2
    air_ph = exac.state.ph

    o2_flow_28 = 15.0 * (0.28 - 0.21) / 0.79
    exac.set_fgf(o2_flow_28, 15.0 - o2_flow_28)
    advance_time(exac, 1100, dt=5.0, monitors=False)
    assert 48.0 < air_pao2 < 60.0 and air_paco2 > 44.0
    assert 68.0 < exac.state.pao2 < 82.0
    assert 4.0 < exac.resp.state.pv_o2 - air_pvo2 < 9.0
    assert 2.0 < exac.state.pa_co2 - air_paco2 < 6.0
    assert -0.045 < exac.state.ph - air_ph < -0.015


@pytest.mark.clinical
def test_copd_high_flow_oxygen_hypercapnia(engine_factory, advance_time):
    """Wagner 1977 and Robinson 2000: on 100% O2, severe COPD exacerbation increases PaCO2 and wasted ventilation."""
    deltas = {}
    wasted_shifts = {}
    for label, bronch in (("mild", 0.0), ("severe_exac", 0.55)):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            age=64,
            weight=68,
            height=170,
            sex="male",
            copd_severity=1.0,
        )
        eng.set_bronchospasm(bronch)
        eng.set_airway_mode(AirwayType.MASK)
        eng.set_fgf(0.0, 15.0)
        advance_time(eng, 360, dt=5.0, monitors=False)
        if label == "mild":
            assert 38.0 < eng.state.pao2 < 71.0
        paco2_air = eng.state.pa_co2
        wasted_air = 1.0 - eng.resp.state.va / eng.resp.state.mv

        eng.set_fgf(15.0, 0.0)
        advance_time(eng, 600, dt=5.0, monitors=False)
        assert eng.state.pao2 > 450.0
        deltas[label] = eng.state.pa_co2 - paco2_air
        wasted_shifts[label] = (1.0 - eng.resp.state.va / eng.resp.state.mv) - wasted_air

    assert deltas["mild"] <= 3.0
    assert 5.0 < deltas["severe_exac"] < 10.0
    assert wasted_shifts["severe_exac"] > 0.01 > wasted_shifts["mild"]


def _gradient_kpa(state):
    """Room-air A-a gradient as Lindberg 1992 calculated it, with R = 0.8."""
    return (0.21 * (760.0 - 47.0) - state.pa_co2 / 0.8 - state.pao2) / 7.50062


def _postoperative_gradient_kpa(engine_factory, advance_time, site):
    """A-a gradient 10 min after extubation to room air, following emergence on 100% O2."""
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        age=68,
        surgical_site=site,
        start=True,
    )
    engine.set_vaporizer(0.0)
    engine.set_fgf(10.0, 0.0)
    engine.give_drug_bolus("sugammadex", 2.0 * engine.patient.weight)
    for _ in range(360):
        if engine.vent.is_on and engine.resp.state.neural_rr > 1.0:
            engine.set_vent_power(False)
        if engine.state.bis > 80.0 and engine.resp.state.mv > 3.0:
            break
        advance_time(engine, 5.0, dt=5.0, monitors=False)
    else:
        raise AssertionError("Patient did not meet extubation criteria")
    engine.set_airway_mode("None")
    advance_time(engine, 600.0, dt=10.0, monitors=False)
    return _gradient_kpa(engine.state)


@pytest.mark.clinical
def test_abdominal_surgery_keeps_airway_closure_after_emergence(engine_factory, advance_time):
    """Lindberg 1992, colon surgery at age 68 (n = 13): the A-a gradient was
    1.8 +/- 1.7 kPa awake and 3.7 +/- 1.9 kPa 2 h after surgery. The gradient
    excludes the PaCO2 rise from postoperative opioids. Bands are 2 SE. After
    upper abdominal surgery, FRC is at or below its anesthetized value (Wahba
    1975), so the gradient widens further. The site has no effect before
    anesthesia.
    """
    awake = []
    for site in ("other", "upper_abdominal"):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            age=68,
            surgical_site=site,
        )
        advance_time(engine, 30, dt=2.0, monitors=False)
        awake.append(_gradient_kpa(engine.state))
    assert awake[0] == awake[1] == pytest.approx(1.8, abs=2 * 1.7 / math.sqrt(13))
    gradients = {
        site: _postoperative_gradient_kpa(engine_factory, advance_time, site)
        for site in ("other", "lower_abdominal", "upper_abdominal")
    }
    assert gradients["lower_abdominal"] == pytest.approx(3.7, abs=2 * 1.9 / math.sqrt(13))
    assert gradients["other"] < gradients["lower_abdominal"] < gradients["upper_abdominal"]


@pytest.mark.parametrize("profile", ["copd_rr_cap", "morbid_obesity_ppeak", "cirrhosis_hfref_tiva"])
def test_steady_state_startup_adapts_to_patient_conditions(profile, engine_factory, advance_time):
    """Steady-state startup caps COPD ventilator RR, avoids morbid-obesity high-Ppeak alarms,
    and settles cirrhosis plus HFrEF manual TIVA within surgical BIS bounds."""
    if profile == "copd_rr_cap":
        engine = engine_factory(
            config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1),
            start=True,
            copd_severity=1,
            baseline_rr=30,
        )
        advance_time(engine, 120.0, dt=2.0, monitors=False)
        assert engine.vent.settings.rr == 18
        assert 38 < engine.state.pa_co2 < 42
        assert 7.38 < engine.state.ph < 7.42
    elif profile == "morbid_obesity_ppeak":
        engine = engine_factory(
            config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1),
            start=True,
            age=45,
            weight=170.0,
            height=170.0,
            sex="male",
        )
        advance_time(engine, 20.0, dt=1.0, monitors=False)
        advance_time(engine, 10.0, dt=0.5, monitors=True)
        assert engine.state.paw_peak < 39.0
        assert "Ppeak" not in engine.state.alarms
    else:
        cirr = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", tci_enabled=False, rng_seed=1),
            start=True,
            age=55,
            weight=70,
            height=172,
            sex="male",
            hepatic_function=0.5,
            heart_failure="hfref",
        )
        assert 40.0 <= cirr.state.bis <= 58.0


def test_pregnancy_changes_resting_gases_and_circulation_and_responds_to_position(
    engine_factory, advance_time,
):
    control = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, sex="female",
    )
    pregnant = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True,
        sex="female",
        gestational_age_weeks=36,
        position="supine",
    )
    lateral = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True,
        sex="female",
        gestational_age_weeks=36,
        position="left_lateral",
    )
    for engine in (control, pregnant, lateral):
        advance_time(engine, 60, dt=5.0, monitors=False)
    assert 30 < pregnant.state.pa_co2 < 34
    assert 7.42 < pregnant.state.ph < 7.46
    assert 19 < pregnant.state.hco3 < 24
    assert pregnant.state.base_excess == pytest.approx(-2.2, abs=0.2)
    assert 0.8 < pregnant.resp.frc / control.resp.frc < 0.95
    assert 1.25 < pregnant.state.blood_volume / control.state.blood_volume < 1.6
    assert 1.15 < pregnant.hemo.fluids.ecf_l / control.hemo.fluids.ecf_l < 1.25
    assert 1.08 < pregnant.hemo.fluids.interstitial_l / control.hemo.fluids.interstitial_l < 1.20
    assert lateral.state.co > 1.3 * control.state.co
    assert 0.8 < pregnant.state.co / lateral.state.co < 0.95
    # Hemoglobin is the entered starting measurement, not diluted a second time.
    assert pregnant.state.hb_g_dl == pytest.approx(control.state.hb_g_dl, abs=0.05)
    # Abbassi-Ghanavati 2009: third-trimester fibrinogen range 3.73-6.19 g/L (midpoint 4.9 g/L).
    assert 4.4 <= pregnant.coagulation.state.fibrinogen_g_l <= 5.4
    before = pregnant.state.co
    pregnant.set_position("left_lateral")
    advance_time(pregnant, 60, dt=5.0, monitors=False)
    assert pregnant.state.co > 1.1 * before
    assert pregnant.state.co == pytest.approx(lateral.state.co, rel=0.04)

    # Posture-specific aortocaval compression (Milsom and Forssman 1984; Higuchi 2015; Saravanakumar 2016):
    # right_lateral retains intermediate compression (~62% of supine), reverse_trendelenburg retains most
    # compression (~85%), and sitting relieves gravid IVC compression without stacking supine penalty.
    cos = {}
    for pos in ("left_lateral", "right_lateral", "supine", "reverse_trendelenburg", "sitting"):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True, sex="female", gestational_age_weeks=38, position=pos,
        )
        advance_time(eng, 45, dt=5.0, monitors=False)
        cos[pos] = eng.state.co
    assert cos["supine"] < cos["right_lateral"] < cos["left_lateral"]
    assert cos["reverse_trendelenburg"] < cos["supine"]
    # Sitting has orthostatic pooling (~-12% CO) without stacked supine aortocaval penalty (~-25%).
    assert cos["sitting"] > cos["left_lateral"] * 0.82


def test_severe_obesity_reduces_respiratory_reserve_at_the_same_height(engine_factory, advance_time):
    normal, obese = (
        engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            weight=weight,
            baseline_rr=0,
        )
        for weight in (70, 140)
    )
    assert obese.patient.predicted_body_weight() == normal.patient.predicted_body_weight()
    for engine in (normal, obese):
        advance_time(engine, 45, monitors=False)
    assert obese.resp.frc < 0.5 * normal.resp.frc
    assert obese.resp_mech.reference_compliance < 0.75 * normal.resp_mech.reference_compliance
    assert obese.state.sao2 < normal.state.sao2 - 15


@pytest.mark.invariant
@pytest.mark.parametrize("technique", ["tiva", "balanced"])
def test_combined_conditions_start_and_run_with_finite_drug_and_physiology_outputs(
    technique, engine_factory, advance_time,
):
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type=technique, dt=0.5, rng_seed=1),
        sex="female",
        weight=140,
        gestational_age_weeks=36,
        heart_failure="hfpef",
        copd_severity=0.65,
        coronary_flow_reserve=2,
        start=True,
    )
    patient = engine.patient
    advance_time(engine, 30, monitors=False)
    state = engine.state
    assert engine.vent.settings.tv <= 8.0 * patient.predicted_body_weight()
    assert engine.vent.settings.rr <= 18.0
    # Plateau and dynamic compliance are blank when breathing effort coincides with a mandatory breath.
    unmeasured = {"paw_plat", "compliance_dyn"}
    assert all(
        math.isfinite(value)
        for key, value in asdict(state).items()
        if isinstance(value, float) and key not in unmeasured
    )
    assert 20 < state.map < 160 and 0 < state.co < 20
    assert 25 < state.pa_co2 < 50 and 7.25 < state.ph < 7.55
    assert 30 < state.bis < 65 and state.sao2 > 94


@pytest.mark.clinical
def test_hypertensive_vs_normotensive_propofol_fentanyl_intubation_matches_sawano_2013(
    engine_factory, advance_time,
):
    """Sawano 2013 (n = 90, ages 65-67): under propofol 4 mcg/mL TCI, controlled
    hypertensive patients (MAP ~120 mmHg) have larger absolute post-induction MAP
    drops and higher post-intubation peaks than normotensive patients (MAP ~98
    mmHg); fentanyl 2 mcg/kg keeps normotensive peak MAP near baseline whereas
    hypertensives require 4 mcg/kg.
    """
    results: dict[tuple[str, float], tuple[float, float]] = {}
    for label, base_map, base_hr in (("normo", 98.0, 74.0), ("htn", 120.0, 75.0)):
        prefix = engine_factory(
            config=SimulationConfig(mode="awake", tci_enabled=True, dt=2.0, rng_seed=1),
            start=True,
            age=65,
            weight=57,
            height=160,
            sex="male",
            baseline_map=base_map,
            baseline_hr=base_hr,
        )
        prefix.set_airway_mode("Mask")
        prefix.set_fgf(10.0, 0.0)
        prefix.enable_tci("propofol", 4.0, mode="plasma")
        advance_time(prefix, 60.0, dt=5.0, monitors=False)
        prefix.give_drug_bolus("roc", 0.9 * 57.0)
        prefix.set_bag_mask_ventilation(True, rr=12, vt=0.45, p_max=20.0)
        advance_time(prefix, 60.0, dt=5.0, monitors=False)
        for fent_ug_kg in (0.0, 2.0, 4.0):
            engine = copy.deepcopy(prefix)
            if fent_ug_kg > 0.0:
                engine.give_drug_bolus("fentanyl", fent_ug_kg * 57.0)
            advance_time(engine, 120.0, dt=5.0, monitors=False)
            pre_intub_drop = base_map - engine.state.map

            engine.set_bag_mask_ventilation(False)
            engine.set_airway_mode("ETT")
            engine.set_vent_settings(mode="VCV", vt=0.45, rr=12, peep=5, ie="1:2")
            engine.set_vent_power(True)
            engine.start_disturbance("stim_intubation_pulse")
            peak_map = 0.0
            for _ in range(60):
                advance_time(engine, 2.0, dt=2.0, monitors=False)
                peak_map = max(peak_map, engine.state.map)
            results[(label, fent_ug_kg)] = (pre_intub_drop, peak_map)

    for fent_ug_kg in (0.0, 2.0, 4.0):
        assert results[("htn", fent_ug_kg)][0] > results[("normo", fent_ug_kg)][0] + 5.0
        assert results[("htn", fent_ug_kg)][1] > results[("normo", fent_ug_kg)][1] + 10.0
    assert results[("normo", 0.0)][1] > results[("normo", 2.0)][1] > results[("normo", 4.0)][1]
    assert results[("htn", 0.0)][1] > results[("htn", 2.0)][1] > results[("htn", 4.0)][1]
    assert results[("normo", 2.0)][1] == pytest.approx(103.0, abs=18.0)
    assert results[("htn", 0.0)][1] == pytest.approx(144.0, abs=19.0)
    assert results[("htn", 4.0)][1] < 115.0


@pytest.mark.clinical
def test_ketamine_induction_in_atherosclerotic_disease_and_labetalol_blunting(
    engine_factory, advance_time,
):
    """Bålfors 1983 (control arm, n = 8 atherosclerotic disease without
    droperidol): ketamine 2 mg/kg over 1 min on FiO2 0.25 raises MAP (103 ->
    146 +/- 25.5 SD) and HR (73 -> 84 +/- 11.3 SD) at 2-3 min without ischemia.
    Combined alpha/beta blockade with labetalol blunts both surges in AnaSim.
    """
    control = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True,
        age=57,
        weight=75,
        height=175,
        sex="male",
        baseline_map=103.0,
        baseline_hr=73.0,
        coronary_flow_reserve=2.0,
    )
    control.set_airway_mode("Mask")
    control.set_fgf(0.5, 9.5)  # FiO2 ~0.25
    blocked = copy.deepcopy(control)
    blocked.give_drug_bolus("labetalol", 40.0)
    for eng in (control, blocked):
        advance_time(eng, 120.0, dt=2.0, monitors=False)
        eng.set_drug_rate("ketamine", 2.0 * 60.0)
        advance_time(eng, 60.0, dt=2.0, monitors=False)
        eng.set_drug_rate("ketamine", 0.0)
        advance_time(eng, 150.0, dt=2.0, monitors=False)

    assert control.state.map == pytest.approx(146.0, abs=2.0 * 25.5)
    assert control.state.map > 120.0
    assert control.state.hr == pytest.approx(84.0, abs=2.0 * 11.3)
    assert control.state.hr > 80.0
    assert control.state.coronary_supply_demand_ratio > 1.0
    assert control.state.myocardial_ischemia < 0.01
    assert blocked.state.map < control.state.map - 15.0
    assert blocked.state.hr < control.state.hr - 8.0


@pytest.mark.clinical
def test_low_vs_normal_cardiac_output_propofol_fentanyl_matches_sherry_1995(
    engine_factory, advance_time,
):
    """Sherry 1995 (n = 39 cardiac surgery): propofol 8 mg/kg/h to LOC followed
    by 4 mg/kg/h (T2) and fentanyl 15 mcg/kg (T3) lowers MAP in both normal- and
    low-output patients, while elevated resting filling pressure in low-output
    patients preserves stroke volume and attenuates the fractional fall in CI.
    """
    outcomes = {}
    for condition, base_map, base_hr in (("none", 98.1, 70.2), ("hfref", 93.8, 63.8)):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
            start=True,
            age=60,
            weight=75,
            height=172,
            sex="male",
            heart_failure=condition,
            baseline_map=base_map,
            baseline_hr=base_hr,
        )
        engine.set_airway_mode("Mask")
        engine.set_fgf(10.0, 0.0)
        advance_time(engine, 30.0, dt=5.0, monitors=False)
        bsa = engine.patient.bsa
        base = (engine.state.map, engine.state.co / bsa, engine.state.sv)

        engine.set_drug_rate("propofol", 8000.0 / 60.0)
        t_loc = 0
        while engine.state.loc < 0.5 and t_loc < 600:
            advance_time(engine, 2.0, dt=2.0, monitors=False)
            t_loc += 2
        assert 150 <= t_loc <= 420

        engine.set_drug_rate("propofol", 4000.0 / 60.0)
        engine.set_bag_mask_ventilation(True, rr=12, vt=0.50, p_max=20.0)
        advance_time(engine, 180.0, dt=5.0, monitors=False)
        t2 = (engine.state.map, engine.state.co / bsa, engine.state.sv)

        engine.give_drug_bolus("fentanyl", 7.5 * 75.0)
        advance_time(engine, 60.0, dt=5.0, monitors=False)
        engine.give_drug_bolus("fentanyl", 7.5 * 75.0)
        advance_time(engine, 120.0, dt=5.0, monitors=False)
        t3 = (engine.state.map, engine.state.co / bsa, engine.state.sv)
        outcomes[condition] = (
            t2[0] / base[0] - 1.0,
            t2[1] / base[1] - 1.0,
            t2[2] / base[2] - 1.0,
            t3[0] / base[0] - 1.0,
            t3[1] / base[1] - 1.0,
            t3[2] / base[2] - 1.0,
        )

    norm, low = outcomes["none"], outcomes["hfref"]
    assert -0.30 < norm[0] < -0.05 and -0.30 < low[0] < -0.05
    assert -0.35 < norm[3] < -0.10 and -0.35 < low[3] < -0.10
    # Low-CO patients lose less fractional SV and CI than normal-CO patients.
    assert low[2] > norm[2]
    assert low[1] > norm[1]
    assert low[5] > norm[5] + 0.04
    assert low[4] > norm[4] + 0.03


@pytest.mark.clinical
def test_end_stage_renal_disease_propofol_infusion_matches_ickx_1998(
    engine_factory, advance_time,
):
    """Ickx 1998 (n = 11 ESRD vs n = 9 controls): 3-stage propofol infusion
    (21 -> 12 -> 6 mg/kg/h) with fentanyl 100 mcg and 60% N2O yields unchanged
    steady-state propofol Cp (~3.1-3.5 mcg/mL), total body clearance, and
    maintenance MAP in ESRD, with prompt emergence after infusion stop.
    """
    results = {}
    for group, wt, ht, hb, rf, crcl in (
        ("control", 72.6, 171.6, 14.2, 1.0, 102.8),
        ("esrd", 62.3, 164.0, 9.9, 0.4, 7.3),
    ):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            age=45.0,
            weight=wt,
            height=ht,
            sex="female",
            baseline_hb=hb,
            renal_function=rf,
            creatinine_clearance_ml_min=crcl,
        )
        engine.set_airway_mode("Mask")
        engine.set_fgf(10.0, 0.0)
        advance_time(engine, 30.0, dt=5.0, monitors=False)
        engine.give_drug_bolus("fentanyl", 100.0)
        engine.set_drug_rate("propofol", 350.0)
        advance_time(engine, 300.0, dt=5.0, monitors=False)
        engine.give_drug_bolus("roc", 0.6 * wt)
        engine.set_drug_rate("roc", 10.0)
        engine.set_airway_mode("ETT")
        engine.set_fgf(2.0, 0.0, 3.0)
        engine.set_vent_settings(mode="VCV", vt=0.48, rr=11, peep=5, ie="1:2")
        engine.set_vent_power(True)
        engine.set_drug_rate("propofol", 200.0)
        advance_time(engine, 600.0, dt=10.0, monitors=False)
        engine.set_drug_rate("propofol", 100.0)
        advance_time(engine, 1800.0, dt=10.0, monitors=False)
        cp_maint = engine.state.propofol_cp
        cl_ml_kg_min = engine.pk["propofol"].elimination_clearance * 1000.0 / wt
        map_maint = engine.state.map

        engine.set_drug_rate("propofol", 0.0)
        engine.set_fgf(8.0, 0.0, 0.0)
        wake_s = None
        for elapsed in range(5, 1801, 5):
            advance_time(engine, 5.0, dt=5.0, monitors=False)
            if engine.state.loc < 0.5:
                wake_s = elapsed
                break
        assert wake_s is not None
        results[group] = (cp_maint, cl_ml_kg_min, map_maint, wake_s)

    ctrl, esrd = results["control"], results["esrd"]
    assert ctrl[0] == pytest.approx(3.11, abs=0.74)
    assert esrd[0] == pytest.approx(3.49, abs=0.97)
    assert esrd[0] == pytest.approx(ctrl[0], rel=0.10)
    assert esrd[1] == pytest.approx(ctrl[1], rel=0.10)
    assert esrd[2] == pytest.approx(ctrl[2], abs=4.0)
    assert 400 <= esrd[3] <= 1200 and 400 <= ctrl[3] <= 1200


def test_hfref_caps_anaphylaxis_unloading_co_rise(engine_factory, advance_time):
    """HFrEF caps distributive-shock afterload unloading cardiac output rise relative to a normal heart."""
    anaph = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True,
        heart_failure="hfref",
    )
    normal = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True,
    )
    base_co = anaph.state.co
    for eng in (anaph, normal):
        eng.start_anaphylaxis()
        advance_time(eng, 180.0, dt=5.0, monitors=False)
    assert base_co < anaph.state.co < 1.45 * base_co
    assert anaph.state.co < normal.state.co


def test_hfref_inodilators_lower_lap_and_raise_co(engine_factory, advance_time):
    """Combined milrinone and dobutamine unload LAP and raise CO in fluid-loaded HFrEF."""
    hf_ctrl = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True,
        heart_failure="hfref",
    )
    hf_ctrl.give_fluid(1000.0)
    advance_time(hf_ctrl, 120.0, dt=5.0, monitors=False)
    hf = copy.deepcopy(hf_ctrl)
    hf.give_drug_bolus("milri", 3500.0)
    hf.set_drug_rate("milri", 0.5)
    hf.set_drug_rate("dobu", 5.0)
    advance_time(hf_ctrl, 240.0, dt=5.0, monitors=False)
    advance_time(hf, 240.0, dt=5.0, monitors=False)
    assert hf.state.lap < hf_ctrl.state.lap - 4.0
    assert hf.state.co > hf_ctrl.state.co + 0.5


def test_hfref_low_co_raises_propofol_cp_and_deepens_bis(engine_factory, advance_time):
    """Low cardiac output in HFrEF raises propofol plasma concentration and lowers BIS."""
    norm = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True, heart_failure="none",
    )
    hfref = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True, heart_failure="hfref",
    )
    for eng in (norm, hfref):
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(4.0, 0.0)
        eng.give_drug_bolus("roc", 50.0)
        eng.set_drug_rate("roc", 10.0)
        eng.give_drug_bolus("propofol", 70.0)
        eng.set_drug_rate("propofol", 100.0)
    advance_time(norm, 300.0, dt=5.0, monitors=False)
    advance_time(hfref, 300.0, dt=5.0, monitors=False)
    assert hfref.state.propofol_cp > norm.state.propofol_cp * 1.06
    assert hfref.state.bis < norm.state.bis - 1.5


@pytest.mark.clinical
def test_pregnancy_lowers_mac_and_expands_central_v1():
    """Term pregnancy lowers MAC ~28% (early-pregnancy isoflurane reduction in Gin and Chan 1994,
    applied through term) and expands central V1 (Dallmann 2017)."""
    nonpreg = Patient(age=30, weight=65, height=165, sex="female", gestational_age_weeks=0.0)
    preg = Patient(age=30, weight=65, height=165, sex="female", gestational_age_weeks=38.0)
    mac_ratio = (
        VolatilePK(preg, "Sevo", 0.65, mac_40=2.0).mac_age
        / VolatilePK(nonpreg, "Sevo", 0.65, mac_40=2.0).mac_age
    )
    assert 0.68 <= mac_ratio <= 0.76
    assert RocuroniumPK(preg).v1 > RocuroniumPK(nonpreg).v1 * 1.15
    assert EtomidatePK(preg).v1 > EtomidatePK(nonpreg).v1 * 1.15


def test_esrd_creatinine_clearance_propagates_to_renal_drugs():
    """ESRD creatinine_clearance_ml_min propagates to renal_function and renally cleared drug PK."""
    normal = Patient(age=45, weight=70, height=170, sex="male")
    esrd = Patient(age=45, weight=70, height=170, sex="male", creatinine_clearance_ml_min=5.0)
    assert esrd.renal_function == pytest.approx(0.05)
    assert esrd.renal_status == "Severe"
    assert MilrinonePK(esrd).cl1 < 0.25 * MilrinonePK(normal).cl1
    assert GlycopyrrolatePK(esrd).cl1 < 0.45 * GlycopyrrolatePK(normal).cl1
    assert MorphinePK(esrd).cl1 < 0.75 * MorphinePK(normal).cl1


@pytest.mark.invariant
def test_pregnancy_factors_rejects_bool_and_non_numeric_gestational_age():
    """pregnancy_factors rejects booleans and non-numeric gestational age inputs."""
    from anasim.patient.conditions import pregnancy_factors

    for invalid in (True, False, "39", object()):
        with pytest.raises(ValueError):
            pregnancy_factors(invalid)  # type: ignore[arg-type]


@pytest.mark.clinical
def test_fowler_1986_and_steen_1978_hfref_beta1_downregulation(engine_factory, advance_time):
    """Fowler 1986: severe heart failure blunts dobutamine inotropy (modeled in HFrEF).
    Steen 1978 (n=34 post-CPB patients with preop LV dysfunction): epi 0.04 mcg/kg/min raises CO and widens PP."""
    def _dob_ci_gain(heart_failure: str) -> float:
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            heart_failure=heart_failure,
        )
        advance_time(eng, 30.0, dt=5.0, monitors=False)
        ci0 = eng.state.co / eng.patient.bsa
        eng.set_drug_rate("dobu", 8.2)
        advance_time(eng, 300.0, dt=5.0, monitors=False)
        return eng.state.co / eng.patient.bsa - ci0

    normal_gain = _dob_ci_gain("none")
    hfref_gain = _dob_ci_gain("hfref")
    assert normal_gain > 0.5
    assert 0.25 * normal_gain < hfref_gain < 0.85 * normal_gain

    # Steen 1978 dose (0.04 mcg/kg/min epinephrine) applied in HFrEF raises CO and widens PP.
    epi = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True,
        heart_failure="hfref",
    )
    pp0 = epi.state.sbp - epi.state.dbp
    co0 = epi.state.co
    epi.set_drug_rate("epi", 0.04 * epi.patient.weight)
    advance_time(epi, 300.0, dt=5.0, monitors=False)
    assert epi.state.co > co0 * 1.05
    assert (epi.state.sbp - epi.state.dbp) > pp0 * 1.15


@pytest.mark.clinical
def test_reverse_trendelenburg_prone_and_sitting_physiology_and_zeroing(engine_factory, advance_time):
    """Hirvonen 2000 / Perilli 2000 / Ramos 2024 / Pelosi 1995, 1996 / Roth 2014 /
    Vieillard-Baron 2007 / Mazer 2003 / Buhre 2000 / Drummond 2019 / McCulloch 2010 /
    Liguori 1998 / Loke 2002: reverse Trendelenburg, prone, and sitting positions alter
    venous return, FRC/Crs/ARDS shunt, ICP/CBF, prone CPR pressure, hyperbaric spinal
    spread, and brain-level arterial transducer zeroing."""
    # 1. Reverse Trendelenburg: lowers CVP/CO/MAP/ICP; obese RT raises FRC & Crs; lowers hyperbaric spinal.
    rt = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    advance_time(rt, 60.0, dt=2.0, monitors=False)
    m0, co0, cvp0, icp0 = rt.state.map, rt.state.co, rt.state.cvp, rt.cerebral.icp_mmhg
    rt.set_position("reverse_trendelenburg")
    advance_time(rt, 120.0, dt=2.0, monitors=False)
    assert rt.state.cvp < cvp0 - 1.5
    assert rt.state.co < co0 * 0.96
    assert 65.0 <= rt.state.map < m0 - 2.0
    assert rt.cerebral.icp_mmhg < icp0 - 2.0

    ob_sup = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, weight=130.0, height=170.0,
    )
    advance_time(ob_sup, 60.0, dt=2.0, monitors=False)
    ob_frc0, ob_crs0 = ob_sup.resp.frc, ob_sup.resp_mech.compliance
    ob_sup.set_position("reverse_trendelenburg")
    advance_time(ob_sup, 120.0, dt=2.0, monitors=False)
    assert ob_sup.resp.frc > ob_frc0 * 1.15
    assert ob_sup.resp_mech.compliance > ob_crs0 * 1.10

    sp_sup = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    sp_rt = copy.deepcopy(sp_sup)
    sp_rt.set_position("reverse_trendelenburg")
    sp_sup.give_spinal("bupivacaine", 12.0, baricity="hyperbaric")
    sp_rt.give_spinal("bupivacaine", 12.0, baricity="hyperbaric")
    advance_time(sp_sup, 600.0, dt=5.0, monitors=False)
    advance_time(sp_rt, 600.0, dt=5.0, monitors=False)
    assert sp_rt.neuraxial.sensory_level < sp_sup.neuraxial.sensory_level - 0.8

    # 2. Prone: lowers CO/Crs, raises CVP/ICP/FRC, improves ARDS PaO2, boosts prone CPR pressure.
    pr = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    pr.set_ards_shunt(0.25)
    advance_time(pr, 90.0, dt=2.0, monitors=False)
    p_co0, p_cvp0, p_icp0, p_frc0, p_crs0, p_pao20 = (
        pr.state.co, pr.state.cvp, pr.cerebral.icp_mmhg,
        pr.resp.frc, pr.resp_mech.compliance, pr.state.pao2,
    )
    pr.set_position("prone")
    advance_time(pr, 150.0, dt=2.0, monitors=False)
    assert pr.state.co < p_co0 * 0.94
    assert pr.state.map >= 65.0
    assert pr.state.cvp > p_cvp0 + 1.5
    assert pr.cerebral.icp_mmhg > p_icp0 + 2.0
    assert pr.resp.frc > p_frc0 * 1.15
    assert pr.resp_mech.compliance < p_crs0 * 0.90
    assert pr.state.pao2 > p_pao20 + 10.0

    cpr_sup = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    cpr_pr = copy.deepcopy(cpr_sup)
    cpr_pr.set_position("prone")
    advance_time(cpr_pr, 90.0, dt=2.0, monitors=False)
    for e in (cpr_sup, cpr_pr):
        e.set_rhythm("VFIB")
        advance_time(e, 15.0, dt=1.0, monitors=False)
        e.set_chest_compressions(True)
        advance_time(e, 20.0, dt=0.5)
    assert cpr_pr.state.art_sbp > cpr_sup.state.art_sbp + 6.0
    assert cpr_pr.state.art_map > cpr_sup.state.art_map + 4.0

    # 3. Sitting + awake vs GA tachycardia + brain-level transducer zeroing.
    awake_sit = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    advance_time(awake_sit, 60.0, dt=2.0, monitors=False)
    a_m0, a_hr0, a_co0 = awake_sit.state.map, awake_sit.state.hr, awake_sit.state.co
    awake_sit.set_position("sitting")
    advance_time(awake_sit, 180.0, dt=2.0, monitors=False)
    assert awake_sit.state.map >= a_m0 + 1.0
    assert awake_sit.state.hr > a_hr0 + 4.0
    assert awake_sit.state.co < a_co0 * 0.92

    sit = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1, arterial_line_enabled=True),
        start=True,
    )
    advance_time(sit, 60.0, dt=2.0, monitors=False)
    s_co0, s_hr0, s_o2_0 = sit.state.co, sit.state.hr, sit.cerebral.tissue_oxygen
    sit.set_position("sitting")
    advance_time(sit, 110.0, dt=2.0, monitors=False)
    advance_time(sit, 10.0, dt=0.5)
    assert sit.state.co < s_co0 * 0.90
    assert 56.0 <= sit.state.map <= 66.0
    assert sit.state.hr < s_hr0 + 2.5
    assert sit.cerebral.tissue_oxygen < s_o2_0 * 0.94
    heart_art_map = sit.state.art_map
    sit.set_arterial_transducer_level("brain")
    advance_time(sit, 10.0, dt=0.5)
    assert heart_art_map - sit.state.art_map == pytest.approx(23.3, abs=4.0)
    assert sit.state.map == pytest.approx(heart_art_map, abs=3.0)
    assert sit.state.alarms["MAP"]["low"]


@pytest.mark.clinical
def test_severe_aortic_stenosis_vasopressors_and_arrhythmias(engine_factory, advance_time):
    """Goertz 1993, 1994 / Burup Kristensen 2012 / Tashiro 2014 / Rajappan 2002 / Lumley 2016:
    severe AS has elevated resting LAP and narrowed pulse pressure with non-ischemic resting S/D,
    preserves SV during phenylephrine under GA, drops MAP steeply during AFib (rescued by
    phenylephrine), and develops subendocardial ST depression during SVT."""
    from anasim.core.enums import RhythmType

    ctrl = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1), start=True)
    as_eng = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1),
        start=True, aortic_stenosis=True,
    )
    advance_time(ctrl, 60.0, dt=2.0, monitors=False)
    advance_time(as_eng, 60.0, dt=2.0, monitors=False)
    assert as_eng.state.lap > ctrl.state.lap + 5.0
    assert (as_eng.state.sbp - as_eng.state.dbp) < (ctrl.state.sbp - ctrl.state.dbp) - 4.0
    assert as_eng.state.coronary_supply_demand_ratio > 1.5 and as_eng.state.st_depression_mv == 0.0

    # Phenylephrine under propofol TIVA preserves SV in AS vs SV drop in control (Goertz 1993/1994).
    c_ga, a_ga = copy.deepcopy(ctrl), copy.deepcopy(as_eng)
    for e in (c_ga, a_ga):
        e.set_airway_mode("ETT")
        e.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=5.0, ie="1:2")
        e.set_vent_power(True)
        e.enable_tci("propofol", 3.5)
        advance_time(e, 240.0, dt=2.0, monitors=False)
    c_sv0, a_sv0 = c_ga.state.sv, a_ga.state.sv
    c_ga.set_drug_rate("phenyl", 80.0)
    a_ga.set_drug_rate("phenyl", 80.0)
    advance_time(c_ga, 180.0, dt=2.0, monitors=False)
    advance_time(a_ga, 180.0, dt=2.0, monitors=False)
    assert c_ga.state.sv < c_sv0 * 0.85
    assert a_ga.state.sv >= a_sv0 * 0.98

    # AFib causes steeper hypotension in AS than control; phenylephrine restores MAP and SV.
    c_af, a_af = copy.deepcopy(ctrl), copy.deepcopy(as_eng)
    c_af.set_rhythm(RhythmType.AFIB)
    a_af.set_rhythm(RhythmType.AFIB)
    advance_time(c_af, 90.0, dt=2.0, monitors=False)
    advance_time(a_af, 90.0, dt=2.0, monitors=False)
    assert a_af.state.map < c_af.state.map - 12.0
    af_map_before = a_af.state.map
    a_af.give_drug_bolus("phenyl", 100.0)
    a_af.set_drug_rate("phenyl", 50.0)
    advance_time(a_af, 90.0, dt=2.0, monitors=False)
    assert a_af.state.map > af_map_before + 15.0

    # SVT triggers subendocardial ST depression in severe AS.
    a_svt = copy.deepcopy(as_eng)
    a_svt.set_rhythm(RhythmType.SVT)
    advance_time(a_svt, 120.0, dt=2.0, monitors=False)
    assert a_svt.state.coronary_supply_demand_ratio < 0.90
    assert a_svt.state.st_depression_mv > 0.04


@pytest.mark.clinical
def test_chronic_pulmonary_hypertension_vasopressors_fluid_overload_and_rv_ischemia(
    engine_factory, advance_time,
):
    """Kwak 2002 / Tayama 2007 / Currigan 2014 / Pilkington 2015 / Tello 2019:
    chronic precapillary PH starts with elevated PVR and mPAP; phenylephrine raises PVR and
    drops CO, norepinephrine preserves CO, and vasopressin spares PVR with the lowest mPAP/MAP;
    rapid volume overload drops CO via septal shift; systemic hypotension below mPAP triggers
    RV ischemia."""
    ph = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1),
        start=True, pulmonary_hypertension=True,
    )
    advance_time(ph, 60.0, dt=2.0, monitors=False)
    assert 6.0 <= ph.hemo._last_pvr <= 8.5
    assert 38.0 <= ph.hemo.estimated_mpap_mmhg <= 52.0
    assert ph.state.cvp >= 7.5

    # Vasopressor comparison: PE vs NE vs AVP.
    res = {}
    for drug, rate in (("phenyl", 50.0), ("nore", 6.0), ("vaso", 0.04)):
        e = copy.deepcopy(ph)
        pvr0, co0, map0 = e.hemo._last_pvr, e.state.co, e.state.map
        e.set_drug_rate(drug, rate)
        advance_time(e, 300.0, dt=2.0, monitors=False)
        res[drug] = (
            e.hemo._last_pvr / pvr0,
            e.state.co / co0,
            e.hemo.estimated_mpap_mmhg / e.state.map,
            e.state.map - map0,
        )
    assert res["phenyl"][0] > 1.08 and res["phenyl"][1] < 0.93
    assert res["nore"][1] > res["phenyl"][1] + 0.06 and res["nore"][3] > 5.0
    assert res["vaso"][0] <= 1.01 and res["vaso"][2] < res["phenyl"][2] and res["vaso"][3] > 5.0

    # Rapid volume overload raises CVP >12 mmHg and drops CO via RV overdistension/septal shift.
    fl = copy.deepcopy(ph)
    co0 = fl.state.co
    fl.give_albumin(1000.0)
    advance_time(fl, 420.0, dt=5.0, monitors=False)
    assert fl.state.cvp > 12.0 and fl.state.co < co0 * 0.75

    # Severe propofol/opioid hypotension below RV perfusion margin induces RV coronary ischemia.
    isch = copy.deepcopy(ph)
    isch.set_airway_mode("ETT")
    isch.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=10.0, ie="1:2")
    isch.set_vent_power(True)
    isch.enable_tci("propofol", 6.5)
    isch.enable_tci("remi", 4.0)
    advance_time(isch, 300.0, dt=2.0, monitors=False)
    assert isch.hemo.rv_ischemia > 0.15
    rv_before = isch.hemo.rv_ischemia
    isch.set_drug_rate("nore", 12.0)
    advance_time(isch, 180.0, dt=2.0, monitors=False)
    assert isch.hemo.rv_ischemia < rv_before - 0.10


@pytest.mark.clinical
def test_chronic_acei_arb_induction_hypotension_vasopressin_rescue_and_anaphylaxis(
    engine_factory, advance_time,
):
    """Colson 1992 / Coriat 1994 / Brabant 1999 / Bertrand 2001 / Licker 1996 / Boccara 2003 /
    Nassiri 2015: unheld chronic ACEi/ARB stays normotensive awake, deepens induction hypotension,
    blunts phenylephrine while preserving vasopressin V1 rescue, and worsens anaphylaxis."""
    ctrl = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1), start=True)
    ace = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1),
        start=True, chronic_acei_arb=True,
    )
    for e in (ctrl, ace):
        e.set_airway_mode("ETT")
        e.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=5.0, ie="1:2")
        e.set_vent_power(True)
        advance_time(e, 60.0, dt=2.0, monitors=False)
    assert ace.state.map == pytest.approx(ctrl.state.map, abs=1.0)

    # Deeper MAP fall on propofol induction.
    c_ind, a_ind = copy.deepcopy(ctrl), copy.deepcopy(ace)
    c_ind.give_drug_bolus("propofol", 140.0)
    a_ind.give_drug_bolus("propofol", 140.0)
    c_min, a_min = c_ind.state.map, a_ind.state.map
    for _ in range(150):
        advance_time(c_ind, 2.0, dt=2.0, monitors=False)
        advance_time(a_ind, 2.0, dt=2.0, monitors=False)
        c_min = min(c_min, c_ind.state.map)
        a_min = min(a_min, a_ind.state.map)
    assert c_min - a_min >= 6.0

    # Blunted phenylephrine vs preserved vasopressin under propofol TCI.
    c_tci, a_tci = copy.deepcopy(ctrl), copy.deepcopy(ace)
    for e in (c_tci, a_tci):
        e.enable_tci("propofol", 3.5)
        advance_time(e, 300.0, dt=2.0, monitors=False)
    c_pe, a_pe = copy.deepcopy(c_tci), copy.deepcopy(a_tci)
    c_vp, a_vp = copy.deepcopy(c_tci), copy.deepcopy(a_tci)
    c_pe0, a_pe0, c_vp0, a_vp0 = c_pe.state.map, a_pe.state.map, c_vp.state.map, a_vp.state.map
    c_pe.set_drug_rate("phenyl", 35.0)
    a_pe.set_drug_rate("phenyl", 35.0)
    c_vp.set_drug_rate("vaso", 0.04)
    a_vp.set_drug_rate("vaso", 0.04)
    for e in (c_pe, a_pe, c_vp, a_vp):
        advance_time(e, 240.0, dt=2.0, monitors=False)
    assert (a_pe.state.map - a_pe0) < 0.70 * (c_pe.state.map - c_pe0)
    assert (a_vp.state.map - a_vp0) >= 0.90 * (c_vp.state.map - c_vp0)

    # Deeper anaphylaxis hypotension.
    c_an, a_an = copy.deepcopy(ctrl), copy.deepcopy(ace)
    c_an.start_anaphylaxis()
    a_an.start_anaphylaxis()
    advance_time(c_an, 180.0, dt=2.0, monitors=False)
    advance_time(a_an, 180.0, dt=2.0, monitors=False)
    assert a_an.state.map < c_an.state.map - 1.5


@pytest.mark.clinical
def test_chronic_beta_blocker_resting_hr_intubation_inotropes_and_hemorrhage(
    engine_factory, advance_time,
):
    """Sear 1994 / Pontén 1983 / Stone 1988 / Metra 2002 / Lowes 2001 / Nassiri 2015:
    chronic beta-blockade lowers resting HR ~18% with preserved MAP/CO, blunts intubation,
    atropine, hemorrhage, and anaphylaxis tachycardia, and blunts dobutamine while preserving
    milrinone inotropy."""
    ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    bb = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, chronic_beta_blocker=True,
    )
    advance_time(ctrl, 60.0, dt=2.0, monitors=False)
    advance_time(bb, 60.0, dt=2.0, monitors=False)
    assert bb.state.hr == pytest.approx(0.82 * ctrl.state.hr, abs=1.5)
    assert bb.state.map == pytest.approx(ctrl.state.map, abs=1.0)
    assert bb.state.co == pytest.approx(ctrl.state.co, rel=0.03)

    # Intubation HR surge blunted by ~15-25 bpm (Stone 1988).
    c_i, b_i = copy.deepcopy(ctrl), copy.deepcopy(bb)
    for e in (c_i, b_i):
        e.set_airway_mode("ETT")
        e.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=5.0, ie="1:2")
        e.set_vent_power(True)
        e.give_drug_bolus("propofol", 100.0)
        advance_time(e, 60.0, dt=2.0, monitors=False)
        e.start_disturbance("stim_intubation_pulse")
    c_pk, b_pk = 0.0, 0.0
    for _ in range(45):
        advance_time(c_i, 2.0, dt=2.0, monitors=False)
        advance_time(b_i, 2.0, dt=2.0, monitors=False)
        c_pk = max(c_pk, c_i.state.hr)
        b_pk = max(b_pk, b_i.state.hr)
    assert c_pk - b_pk >= 14.0

    # Dobutamine blunted vs milrinone preserved in HFrEF (Metra 2002; Lowes 2001).
    hf_c = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, heart_failure="hfref")
    hf_b = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, heart_failure="hfref", chronic_beta_blocker=True,
    )
    advance_time(hf_c, 60.0, dt=2.0, monitors=False)
    advance_time(hf_b, 60.0, dt=2.0, monitors=False)
    c_dob, b_dob = copy.deepcopy(hf_c), copy.deepcopy(hf_b)
    c_mil, b_mil = copy.deepcopy(hf_c), copy.deepcopy(hf_b)
    c_dob0, b_dob0, c_mil0, b_mil0 = c_dob.state.co, b_dob.state.co, c_mil.state.co, b_mil.state.co
    c_dob.set_drug_rate("dobu", 10.0)
    b_dob.set_drug_rate("dobu", 10.0)
    c_mil.give_drug_bolus("milri", 3500.0)
    b_mil.give_drug_bolus("milri", 3500.0)
    c_mil.set_drug_rate("milri", 0.5)
    b_mil.set_drug_rate("milri", 0.5)
    for e in (c_dob, b_dob, c_mil, b_mil):
        advance_time(e, 300.0, dt=2.0, monitors=False)
    assert (b_dob.state.co / b_dob0 - 1.0) < 0.70 * (c_dob.state.co / c_dob0 - 1.0)
    assert (b_mil.state.co / b_mil0 - 1.0) >= 0.95 * (c_mil.state.co / c_mil0 - 1.0)

    # Atropine and hemorrhage HR rises blunted; anaphylaxis worse.
    c_at, b_at = copy.deepcopy(ctrl), copy.deepcopy(bb)
    c_at0, b_at0 = c_at.state.hr, b_at.state.hr
    c_at.give_drug_bolus("atropine", 0.5)
    b_at.give_drug_bolus("atropine", 0.5)
    advance_time(c_at, 120.0, dt=2.0, monitors=False)
    advance_time(b_at, 120.0, dt=2.0, monitors=False)
    assert (b_at.state.hr - b_at0) < 0.75 * (c_at.state.hr - c_at0)

    c_h, b_h = copy.deepcopy(ctrl), copy.deepcopy(bb)
    c_h0, b_h0 = c_h.state.hr, b_h.state.hr
    c_h.start_hemorrhage(200.0)
    b_h.start_hemorrhage(200.0)
    advance_time(c_h, 300.0, dt=2.0, monitors=False)
    advance_time(b_h, 300.0, dt=2.0, monitors=False)
    assert (b_h.state.hr - b_h0) < 0.55 * (c_h.state.hr - c_h0)

    c_an, b_an = copy.deepcopy(ctrl), copy.deepcopy(bb)
    c_an.start_anaphylaxis()
    b_an.start_anaphylaxis()
    advance_time(c_an, 180.0, dt=2.0, monitors=False)
    advance_time(b_an, 180.0, dt=2.0, monitors=False)
    assert b_an.state.map < c_an.state.map - 5.0 and b_an.state.hr < c_an.state.hr - 25.0


@pytest.mark.clinical
def test_chronic_bb_steady_state_smooth_ph_copd_max_pvr_and_mpap_floor(engine_factory, advance_time):
    """Chronic beta-blocker awake startup has no step-1 HR jump, PH+COPD allows hypercapnic/embolic
    PVR surges above 10x normal, and estimated_mpap_mmhg stays >= LAP even during low pulmonary flow."""
    bb_aw = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=71), start=True, chronic_beta_blocker=True,
    )
    hr0 = bb_aw.state.hr
    advance_time(bb_aw, 1.0, dt=0.5, monitors=False)
    assert abs(bb_aw.state.hr - hr0) < 1.5

    ph_copd = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=72),
        start=True, pulmonary_hypertension=True, copd_severity=0.7,
    )
    pvr_base = ph_copd.hemo._last_eff_pvr
    ph_copd.start_pulmonary_embolism(obstruction=0.55)
    advance_time(ph_copd, 30.0, dt=1.0, monitors=False)
    assert ph_copd.hemo._last_eff_pvr > max(10.0, pvr_base * 1.4)
    assert ph_copd.hemo.estimated_mpap_mmhg >= ph_copd.state.lap - 1e-6
