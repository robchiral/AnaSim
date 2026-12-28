"""Core engine lifecycle, action logging, domain bounds, drug registry, state projection, and teardown."""

import copy
import math
from typing import Any

import pytest

from anasim.cli import build_models_from_config
from anasim.core.action_log import (
    ACTION_DRUG_BOLUS,
    ACTION_EVENT_START,
    ACTION_EVENT_STOP,
    ACTION_FLUID,
    ACTION_INFUSION_RATE,
    ACTION_TCI_TARGET,
)
from anasim.core.drug_registry import DRUG_REGISTRY
from anasim.core.engine import SimulationEngine
from anasim.core.enums import RhythmType
from anasim.core.projection import stimulus_tolerance, sync_state_from_models
from anasim.core.runtime import step_simulation
from anasim.core.state import SimulationConfig
from anasim.core.units import convert_rate
from anasim.core.utils import (
    advance_arterial_lag,
    clamp,
    clamp01,
    commit_arterial_step,
    hill_function,
)
from anasim.monitors.arterial import ArterialLineMonitor
from anasim.monitors.neuromuscular import NeuromuscularMonitor
from anasim.patient.domain import (
    AGE_RANGE_YEARS,
    CREATININE_CLEARANCE_RANGE_ML_MIN,
    HEIGHT_RANGE_CM,
    HEMATOCRIT_RANGE,
    HEMOGLOBIN_RANGE_G_DL,
    HEPATIC_FUNCTION_RANGE,
    RENAL_FUNCTION_RANGE,
    WEIGHT_RANGE_KG,
)
from anasim.patient.patient import Patient
from anasim.physiology.disturbances import Disturbances


def test_engine_logs_controls_and_event_transitions(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", tci_enabled=True), start=True)
    # Setup at the same paused timestamp stays outside the case.
    engine.give_fluid(1000)
    engine.actions.begin_case("CASE", engine.state.time)

    engine.give_fluid(500)
    engine.give_albumin(250)
    engine.give_blood(300)
    engine.give_drug_bolus("propofol", 150)
    engine.set_drug_rate("nore", 4.0)
    engine.set_drug_target("remi", 3.0)
    engine.start_hemorrhage(400.0)
    engine.start_hemorrhage(400.0)
    engine.stop_hemorrhage()
    engine.stop_hemorrhage()

    fluids = engine.actions.since_case(ACTION_FLUID)
    assert [(record.label, record.amount) for record in fluids] == [
        ("crystalloid", 500),
        ("colloid", 250),
        ("blood", 300),
    ]

    def amounts(action, label):
        return [record.amount for record in engine.actions.since_case(action, labels=(label,))]

    assert amounts(ACTION_DRUG_BOLUS, "propofol") == [150]
    assert amounts(ACTION_INFUSION_RATE, "nore") == [4.0]
    assert amounts(ACTION_TCI_TARGET, "remi") == [3.0]
    # Repeating a start or stop does not log another transition.
    assert amounts(ACTION_EVENT_START, "hemorrhage") == [400.0]
    assert len(amounts(ACTION_EVENT_STOP, "hemorrhage")) == 1
    # Single-pass generator label filters are materialized so every matching record is returned.
    engine.actions.record(engine.state.time + 1.0, ACTION_DRUG_BOLUS, label="epi", amount=10.0)
    engine.actions.record(engine.state.time + 2.0, ACTION_DRUG_BOLUS, label="epi", amount=20.0)
    matched = engine.actions.since_case(ACTION_DRUG_BOLUS, labels=(k for k in ("epi",)))
    assert len(matched) == 2


def test_action_log_records_crisis_event_transitions(engine_factory, advance_time):
    ev = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=7), start=True)
    ev.give_drug_bolus("propofol", 200.0)
    ev.give_drug_bolus("roc", 50.0)
    advance_time(ev, 45.0, dt=0.5, monitors=False)

    ev.set_difficult_airway("anterior_dl")
    assert any(r.label == "difficult_airway" for r in ev.actions.records if r.action == ACTION_EVENT_START)
    ev.set_difficult_airway("none")
    assert any(r.label == "difficult_airway" for r in ev.actions.records if r.action == ACTION_EVENT_STOP)

    ev.arm_esophageal_intubation(True)
    ev.attempt_intubation("dl")
    assert any(r.label == "esophageal_intubation" for r in ev.actions.records if r.action == ACTION_EVENT_START)
    ev.perform_fona()
    assert any(r.label == "esophageal_intubation" for r in ev.actions.records if r.action == ACTION_EVENT_STOP)

    ev.give_spinal("bupivacaine", 50.0)
    assert any(r.label == "high_spinal" for r in ev.actions.records if r.action == ACTION_EVENT_START)

    ev.give_drug_bolus("heparin", 5000.0)
    ev.arm_protamine_reaction(True)
    ev.give_drug_bolus("protamine", 50.0)
    assert any(r.label == "protamine_reaction" for r in ev.actions.records if r.action == ACTION_EVENT_START)


def test_awake_initial_snapshot_uses_patient_baselines(advance_time):
    patient, config = build_models_from_config(
        {
            "baseline_hb": 8.0,
            "baseline_hct": None,
            "baseline_hr": 95.0,
            "baseline_map": 105.0,
            "baseline_rr": 16.0,
            "baseline_vt": 620.0,
            "rng_seed": 123,
        }
    )
    engine = SimulationEngine(patient, config)

    assert engine.state.hr == pytest.approx(95.0, abs=1e-3)
    assert engine.state.map == pytest.approx(105.0, abs=1e-3)
    assert engine.state.display_hr == pytest.approx(engine.state.hr, abs=1e-3)
    assert engine.state.art_map == pytest.approx(engine.state.map, abs=1e-3)
    assert engine.state.rr == pytest.approx(16.0, abs=1e-3)
    assert engine.state.vt == pytest.approx(620.0, abs=1e-3)
    assert engine.state.hb_g_dl == pytest.approx(8.0, abs=1e-6)
    # A null configured hematocrit is derived from hemoglobin.
    assert engine.state.hct == pytest.approx(0.24, abs=1e-6)
    assert engine.patient.baseline_hct == pytest.approx(0.24, abs=1e-6)
    assert engine.state.nibp_map == pytest.approx(engine.state.map, abs=1e-3)

    engine.start()
    engine.step(0.1)
    assert engine.state.alarms == {}

    engine.give_drug_bolus("roc", 50.0)
    advance_time(engine, 60.0, dt=0.5, monitors=False)
    snapshot = engine.get_latest_state()
    assert snapshot.alarms["BIS"]["high"]
    snapshot.alarms["BIS"]["high"] = False
    assert engine.state.alarms["BIS"]["high"]
    snapshot.alarms.clear()
    assert "BIS" in engine.state.alarms
    engine.step(0.1)
    assert snapshot.alarms == {}


def test_steady_state_startup_capno_sync_and_projection_preserves_temperature(engine_factory):
    """Steady-state startup resets breath_count and syncs capno_co2, and projection
    preserves live hyperthermic temperature.
    """
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    assert engine.vent.breath_count == 0
    assert engine.state.capno_co2 == pytest.approx(engine.capno.co2)

    engine.state.temp_c = 39.2
    sync_state_from_models(engine)
    assert engine.state.temp_c == pytest.approx(39.2)


def test_state_tol_reflects_current_step_pk_update(engine_factory, advance_time):
    """state.tol updates after step_pk within the same simulation step."""
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    engine.give_drug_bolus("remi", 150.0)
    engine.give_drug_bolus("propofol", 140.0)
    advance_time(engine, 0.5, dt=0.5, monitors=False)
    assert engine.state.tol > 0.0
    assert engine.state.tol == pytest.approx(stimulus_tolerance(engine), rel=1e-9)
    advance_time(engine, 15.0, dt=0.5, monitors=False)
    assert engine.state.tol > 0.2
    assert engine.state.tol == pytest.approx(stimulus_tolerance(engine), rel=1e-9)


def test_output_buffer_holds_one_respiratory_sweep_of_10_ms_samples(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.01), start=True)
    initial_len = len(engine.output_buffer)
    engine.step(0.01)
    engine.step(0.01)
    assert len(engine.output_buffer) == initial_len + 2
    assert engine.output_buffer[-1].time == pytest.approx(engine.state.time)
    # A longer step still yields a sample every 10 ms, ending at the published state.
    engine.step(0.05)
    assert [sample.time for sample in list(engine.output_buffer)[-5:]] == pytest.approx(
        [0.03, 0.04, 0.05, 0.06, 0.07]
    )
    state, last = engine.state, engine.output_buffer[-1]
    assert last[1:8] == (
        state.ecg_voltage,
        state.pleth_voltage,
        state.capno_co2,
        state.art_pressure,
        state.paw,
        state.flow,
        state.volume,
    )

    advance_time(engine, 22.0, dt=0.1)
    span = engine.output_buffer[-1].time - engine.output_buffer[0].time
    assert 19.8 <= span <= 20.0 + 1e-9


def test_peep_reduces_preload_without_automatically_recruiting_lung(engine_factory, advance_time):
    # Positive-pressure ventilation lowers preload relative to spontaneous breathing.
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=123), start=True)
    awake.set_airway_mode("Mask")
    advance_time(awake, 20.0, dt=0.1, monitors=False)
    preload_spont = awake.hemo.state.preload_factor
    awake.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    awake.set_vent_power(True)
    advance_time(awake, 20.0, dt=0.1, monitors=False)
    assert awake.hemo.state.preload_factor < preload_spont

    # Increasing PEEP raises intrathoracic pressure and lowers preload/MAP without auto-recruiting lung.
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=0.5, rng_seed=123),
        start=True,
    )
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    advance_time(engine, 60.0, dt=0.5, monitors=False)
    pit_low = engine.state.pit
    preload_low = engine.hemo.state.preload_factor
    map_low = engine.state.map
    aeration_low = engine.aeration.recruited

    engine.set_vent_settings(rr=12, vt=0.5, peep=15.0, ie="1:2", mode="VCV")
    advance_time(engine, 60.0, dt=0.5, monitors=False)

    assert engine.state.pit > pit_low + 0.5
    assert engine.hemo.state.preload_factor < preload_low
    assert engine.state.map < map_low
    assert engine.aeration.recruited == pytest.approx(aeration_low, abs=1e-4)


@pytest.mark.invariant
def test_zero_step_is_noop_and_nonfinite_inputs_are_rejected_atomically(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    time_0 = engine.state.time
    buf_len = len(engine.output_buffer)
    step_simulation(engine, 0.0)
    assert engine.state.time == time_0
    assert len(engine.output_buffer) == buf_len

    with pytest.raises(ValueError):
        engine.step(float("nan"))
    with pytest.raises(ValueError):
        engine.step(float("inf"))

    o2_before = engine.circuit.fgf_o2
    with pytest.raises(ValueError):
        engine.set_fgf(5.0, float("nan"), 0.0)
    assert engine.circuit.fgf_o2 == o2_before


def _as_tuple(effects) -> tuple[float, float, float, float]:
    return (effects.bis, effects.hr, effects.svr, effects.sv)


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("profile", "intervals"),
    [
        ("stim_intubation_pulse", [(0.0, 25.0, 50.0), (150.0, 180.0, 240.0), (295.0, 300.0, 305.0)]),
        ("stim_intubation_clinical", [(0.0, 25.0, 50.0), (150.0, 190.0, 240.0), (805.0, 810.0, 815.0)]),
        ("stim_sustained_surgery", [(0.0, 10.0, 80.0), (50.0, 60.0, 70.0), (290.0, 300.0, 310.0), (890.0, 900.0, 950.0)]),
    ],
)
def test_average_retains_ramps_and_plateaus_across_step_boundaries(profile, intervals):
    dist = Disturbances(profile)
    assert dist.spec is not None
    for a, b, c in intervals:
        whole = _as_tuple(dist.compute_average(a, c))
        left = _as_tuple(dist.compute_average(a, b))
        right = _as_tuple(dist.compute_average(b, c))
        weighted = tuple(
            (lv * (b - a) + rv * (c - b)) / (c - a)
            for lv, rv in zip(left, right, strict=True)
        )
        assert whole == pytest.approx(weighted, rel=1e-12, abs=1e-12)

    if dist.spec.finite:
        dur = dist.spec.duration_s
        assert dur is not None
        # Crossing the pulse endpoint retains the final ramp tail, then drops cleanly to zero.
        straddle = _as_tuple(dist.compute_average(dur - 1.0, dur + 1.0))
        tail = _as_tuple(dist.compute_average(dur - 1.0, dur))
        assert straddle == pytest.approx(tuple(0.5 * v for v in tail), rel=1e-12, abs=1e-12)
        assert any(v > 0.0 for v in straddle)
        assert dist.is_complete(dur)
        assert _as_tuple(dist.compute_average(dur, dur + 5.0)) == pytest.approx((0.0, 0.0, 0.0, 0.0))
    else:
        plateau_start = float(dist.spec.points[-1, 0])
        plateau = _as_tuple(dist.compute_dist(plateau_start))
        assert all(v > 0.0 for v in plateau)
        assert _as_tuple(dist.compute_average(plateau_start, plateau_start + 600.0)) == pytest.approx(plateau)
        assert _as_tuple(dist.compute_average(plateau_start, plateau_start + 3000.0)) == pytest.approx(plateau)


def test_clinical_intubation_keeps_the_literature_peak_and_decays_more_slowly():
    """The VitalDB-fitted clinical response shares the Ebert 1992/1995 peak but stays elevated for longer."""
    pulse, clinical = Disturbances("stim_intubation_pulse"), Disturbances("stim_intubation_clinical")
    assert _as_tuple(clinical.compute_dist(15.0)) == pytest.approx(_as_tuple(pulse.compute_dist(15.0)))
    for t in (120.0, 240.0, 400.0):
        assert clinical.compute_dist(t).hr >= pulse.compute_dist(t).hr
        assert clinical.compute_dist(t).svr > pulse.compute_dist(t).svr
    assert pulse.is_complete(300.0) and not clinical.is_complete(300.0)
    assert (
        clinical.spec is not None
        and pulse.spec is not None
        and clinical.spec.sympathetic_intensity <= pulse.spec.sympathetic_intensity
    )


def test_steady_state_settle_and_disturbance_switching(engine_factory, advance_time):
    baseline = engine_factory(
        config=SimulationConfig(mode="steady_state", disturbance_profile=None, rng_seed=1),
        start=True,
    )
    with_pulse = engine_factory(
        config=SimulationConfig(mode="steady_state", disturbance_profile="stim_intubation_pulse", rng_seed=1),
        start=True,
    )
    sustained = engine_factory(
        config=SimulationConfig(mode="steady_state", disturbance_profile="stim_sustained_surgery", rng_seed=1),
        start=True,
    )
    assert with_pulse.disturbances.spec is not None and with_pulse.disturbances.spec.finite
    assert with_pulse.disturbance_start_time == 0.0
    assert with_pulse.state.map == pytest.approx(baseline.state.map, abs=0.05)
    assert with_pulse.state.hr == pytest.approx(baseline.state.hr, abs=0.05)
    assert sustained.disturbance_start_time < 0.0
    assert sustained.state.map > baseline.state.map + 3.0

    # Switching disturbance resets start time and passing None clears the active disturbance.
    baseline.start_disturbance("stim_sustained_surgery")
    advance_time(baseline, 10.0, dt=0.5, monitors=False)
    baseline.set_disturbance_profile("stim_intubation_pulse")
    assert baseline.disturbance_start_time == pytest.approx(baseline.state.time, abs=1e-6)
    baseline.set_disturbance_profile(None)
    assert not baseline.disturbance_active


@pytest.mark.invariant
def test_stop_events_clears_all_crises(engine_factory, advance_time):
    """stop_events clears active crises, antidotes, TXA, lipid/gas accumulators, pipelines, and resyncs compliance."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    c0 = eng.resp_mech.compliance
    # Clear startup NMBA so high-dose fentanyl also develops opioid chest-wall rigidity before teardown.
    eng.pk["roc"].reset()
    eng.tof_pd.ce = 0.0

    eng.set_pipeline_connected("o2", False)
    eng.set_pipeline_connected("air", False)
    eng.set_pipeline_connected("n2o", False)
    eng.set_cylinder_valve("o2", True)
    eng.set_auto_laryngospasm(True)
    eng.set_ventilator_drive_gas("air")
    eng.set_rhythm("AFIB")
    eng.start_disturbance("stim_sustained_surgery")
    eng.start_pneumothorax(severity=0.9, initial_volume_l=0.4)
    eng.start_pneumoperitoneum(15.0)
    eng.start_pulmonary_embolism(0.5)
    eng.start_venous_air_embolism(rate_ml_min=50.0, initial_bolus_ml=40.0)
    eng.place_epidural(True)
    eng.trigger_high_spinal()
    eng.trigger_last_crisis("bupivacaine", 80.0)
    eng.trigger_methemoglobinemia("benzocaine", severity=0.8)
    eng.give_drug_bolus("fentanyl", 700.0)
    eng.give_drug_bolus("dantrolene", 175.0)
    eng.give_drug_bolus("naloxone", 0.4)
    eng.set_drug_rate("naloxone", 0.4)
    eng.give_drug_bolus("methylene_blue", 100.0)
    eng.give_drug_bolus("txa", 1000.0)
    eng.set_drug_rate("txa", 500.0)
    eng.give_lipid_emulsion(100.0)
    eng.set_magnesium_infusion(2.0)
    eng.aeration.extra_shunt = 0.25
    eng.thermal.extra_heat_w = 50.0
    eng.set_bronchospasm(0.6)
    advance_time(eng, 15.0, dt=0.5, monitors=False)

    assert eng.hemo._embolic_pvr_factor > 1.0
    assert eng.hemo._neuraxial_svr_factor < 1.0
    assert eng.coagulation.state.txa_plasma_mg_l > 0.0

    eng.stop_events()

    assert not eng.pneumothorax.active and eng.pneumothorax.total_volume_l == 0.0
    assert not eng.embolism.pe_active and eng.embolism.vae_air_ml == 0.0
    assert eng.hemo._embolic_pvr_factor == 1.0
    assert not eng.neuraxial.active and not eng.neuraxial.epidural_catheter
    assert eng.hemo._neuraxial_svr_factor == 1.0
    assert not eng.toxicity.active and eng.state.bupivacaine_ce == 0.0
    assert eng.toxicity.total_lipid_ml == 0.0
    assert not eng.methemoglobin.active and eng.state.methb_pct == 0.0
    assert eng.state.opioid_rigidity == 0.0 and eng.magnesium_infusion_g_hr == 0.0
    assert eng.pk["dantrolene"].state.c1 == 0.0
    assert eng.state.naloxone_ce == 0.0 and eng.infusion_rates["naloxone"] == 0.0
    assert eng.pk["methylene_blue"].state.c1 == 0.0
    assert eng.infusion_rates["txa"] == 0.0 and eng.pk["txa"].state.c1 == 0.0
    assert eng.coagulation.state.txa_plasma_mg_l == 0.0
    assert eng.circuit.gas_supply.o2.pipeline_connected
    assert eng.circuit.gas_supply.air.pipeline_connected
    assert eng.circuit.gas_supply.n2o.pipeline_connected
    assert eng.circuit.gas_supply.o2.cylinder_valve_open is False
    assert eng.circuit.gas_supply.vent_drive_available
    assert eng.resp_mech.compliance == pytest.approx(c0, rel=0.10)
    assert eng.aeration.extra_shunt == 0.0
    assert eng.thermal.extra_heat_w == 0.0
    assert eng.bronchospasm_manual == 0.0
    assert eng.auto_laryngospasm_enabled is False
    assert eng.circuit.gas_supply.drive_gas_mode == "o2"
    assert eng.hemo.rhythm_type.value == "Sinus rhythm"
    assert eng.disturbance_profile is None

    eng.set_pipeline_pressure("o2", 40.0)
    eng.stop_events()
    assert eng.circuit.gas_supply.o2.pipeline_pressure_psig == pytest.approx(50.0)


def test_engine_command_bounds_and_pipeline_pressure_coercion(engine_factory):
    """Engine step(dt), FGF, bolus, hemorrhage, gas-pipeline, monitor, and unit guards reject invalid inputs."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    with pytest.raises(ValueError):
        eng.step(2.1)
    with pytest.raises(ValueError):
        eng.step(1000.0)
    with pytest.raises(ValueError):
        eng.set_fgf(100.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        eng.give_drug_bolus("propofol", 1e30)
    with pytest.raises(ValueError):
        eng.start_hemorrhage(0.0)
    with pytest.raises(ValueError):
        eng.start_hemorrhage(99999.0)
    eng.set_pipeline_connected("o2", True, pressure_psig=0.0)
    assert eng.circuit.gas_supply.o2.pipeline_connected is False
    assert eng.circuit.gas_supply.o2.delivery_scale == 0.0
    assert eng.actions.records[-1].label == "pipeline_disconnected"
    with pytest.raises(ValueError):
        ArterialLineMonitor(natural_frequency_hz=float("nan"))
    with pytest.raises(ValueError):
        NeuromuscularMonitor().set_repeat(False, 0.0)
    with pytest.raises(ValueError):
        NeuromuscularMonitor().set_repeat(10, True)
    with pytest.raises(ValueError):
        NeuromuscularMonitor().set_repeat(5, 0.0)
    with pytest.raises(ValueError):
        convert_rate(1.0, "bogus_unit", "bogus_unit", weight_kg=70.0)


_BOUNDARY_PATIENTS: tuple[dict[str, Any], ...] = (
    {
        "age": AGE_RANGE_YEARS[0],
        "weight": WEIGHT_RANGE_KG[0],
        "height": HEIGHT_RANGE_CM[0],
        "sex": "female",
        "baseline_hb": HEMOGLOBIN_RANGE_G_DL[0],
        "baseline_hct": HEMATOCRIT_RANGE[0],
        "renal_function": RENAL_FUNCTION_RANGE[0],
        "creatinine_clearance_ml_min": CREATININE_CLEARANCE_RANGE_ML_MIN[0],
        "hepatic_function": HEPATIC_FUNCTION_RANGE[0],
    },
    {
        "age": AGE_RANGE_YEARS[1],
        "weight": WEIGHT_RANGE_KG[1],
        "height": HEIGHT_RANGE_CM[1],
        "sex": "male",
        "baseline_hb": HEMOGLOBIN_RANGE_G_DL[1],
        "baseline_hct": HEMATOCRIT_RANGE[1],
        "renal_function": RENAL_FUNCTION_RANGE[1],
        "creatinine_clearance_ml_min": CREATININE_CLEARANCE_RANGE_ML_MIN[1],
        "hepatic_function": HEPATIC_FUNCTION_RANGE[1],
    },
    {"age": 40, "weight": 72.0, "height": HEIGHT_RANGE_CM[1], "sex": "male"},
    {"age": 40, "weight": 72.0, "height": HEIGHT_RANGE_CM[0], "sex": "female"},
    # BMI 60 as entered; floating-point division gives 60.00000000000001.
    {"age": 40, "weight": 173.4, "height": 170.0, "sex": "male"},
)


@pytest.mark.invariant
def test_supported_patient_boundaries_run_through_integrated_model(engine_factory, advance_time):
    for patient_kwargs in _BOUNDARY_PATIENTS:
        engine = engine_factory(
            config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1),
            start=True,
            **patient_kwargs,
        )
        baseline = engine.get_latest_state()
        engine.give_drug_bolus("Propofol", 1.5 * engine.patient.weight)
        # The Eleveld BIS processing delay reaches 96 s at age 85.
        advance_time(engine, 120.0, dt=2.0, monitors=False)
        assert 20.0 <= engine.state.hr <= 220.0
        assert 10.0 <= engine.state.map <= 220.0
        assert 0.0 < engine.state.co <= 20.0
        assert 0.0 <= engine.state.bis <= 100.0
        assert 0.0 <= engine.state.loc <= 1.0
        assert 0.0 <= engine.state.spo2 <= 100.0
        assert 0.0 < engine.state.hb_g_dl <= 25.0
        assert 0.0 < engine.state.hct <= 0.70
        assert engine.state.propofol_cp >= 0.0
        assert engine.state.propofol_ce > 0.0
        assert engine.state.bis < baseline.bis


def test_invalid_patient_values_are_rejected():
    invalid_values: tuple[tuple[dict[str, Any], str], ...] = (
        ({"age": float("nan")}, "age"),
        ({"age": 17.0}, "age"),
        ({"age": 85.1}, "age"),
        ({"weight": 49.9}, "weight"),
        ({"height": "unknown"}, "height"),
        ({"height": 200.1}, "height"),
        ({"sex": "other"}, "sex"),
        ({"baseline_hb": 5.9}, "baseline_hb"),
        ({"baseline_hct": 0.61}, "baseline_hct"),
        ({"baseline_hb": 8.0, "baseline_hct": 0.42}, "grossly inconsistent"),
        ({"renal_function": 0.04}, "renal_function"),
        ({"creatinine_clearance_ml_min": float("nan")}, "creatinine_clearance_ml_min"),
        ({"creatinine_clearance_ml_min": True}, "creatinine_clearance_ml_min"),
        ({"creatinine_clearance_ml_min": 4.2}, "creatinine_clearance_ml_min"),
        ({"creatinine_clearance_ml_min": 221.1}, "creatinine_clearance_ml_min"),
        ({"hepatic_function": 1.01}, "hepatic_function"),
        ({"weight": 50.0, "height": 200.0}, "bmi"),
        ({"weight": 200.0, "height": 150.0}, "bmi"),
        ({"coronary_flow_reserve": float("nan")}, "coronary_flow_reserve"),
        ({"coronary_flow_reserve": 0.9}, "coronary_flow_reserve"),
        ({"heart_failure": "unknown"}, "heart_failure"),
        ({"heart_failure": []}, "heart_failure"),
        ({"copd_severity": 1.1}, "copd_severity"),
        ({"surgical_site": "thoracic"}, "surgical_site"),
        ({"gestational_age_weeks": 36.0}, "gestational_age_weeks"),
        ({"sex": "female", "gestational_age_weeks": 2.0}, "gestational_age_weeks"),
        ({"sex": "female", "gestational_age_weeks": 41.0}, "gestational_age_weeks"),
        ({"position": "upright"}, "position"),
        ({"baseline_hr": 900}, "baseline_hr"),
        ({"baseline_map": 500}, "baseline_map"),
        ({"baseline_rr": 200}, "baseline_rr"),
        ({"baseline_vt": 9000}, "baseline_vt"),
    )
    for patient_kwargs, field_name in invalid_values:
        with pytest.raises(ValueError, match=field_name):
            Patient(**patient_kwargs)


def test_invalid_simulation_config_is_rejected(engine_factory):
    invalid_values: tuple[tuple[dict[str, Any], str], ...] = (
        ({"dt": float("nan")}, "dt"),
        ({"dt": 2.5}, "dt"),
        ({"concomitant_opioids": "false"}, "concomitant_opioids"),
        ({"sevoflurane_enabled": "false"}, "sevoflurane_enabled"),
        ({"arterial_line_enabled": "no"}, "arterial_line_enabled"),
        ({"maint_type": "balanced", "sevoflurane_enabled": False}, "sevoflurane_enabled"),
        ({"maintenance_fluid_ml_hr": -10.0}, "maintenance_fluid_ml_hr"),
        ({"maintenance_fluid_ml_hr": 99999.0}, "maintenance_fluid_ml_hr"),
        ({"rng_seed": True}, "rng_seed"),
        ({"disturbance_profile": "nonexistent_profile"}, "dist_profile"),
    )
    for config_kwargs, field_name in invalid_values:
        with pytest.raises(ValueError, match=field_name):
            SimulationConfig(**config_kwargs)

    engine = engine_factory(start=True)
    with pytest.raises(ValueError):
        engine.set_continuous_fluid_rate(-5.0)


def test_infusion_rates_convert_the_prescribed_units(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.5))
    rate_cases = (
        ("propofol", 60000.0 / engine.patient.weight),
        ("remi", 60.0 / engine.patient.weight),
        ("fentanyl", 3600.0),
        ("midazolam", 3.6),
        ("remimazolam", 3600.0 / engine.patient.weight),
        ("morphine", 3.6),
        ("hydromorphone", 3.6),
        ("ketamine", 3600.0 / engine.patient.weight),
        ("dexmedetomidine", 3600.0 / engine.patient.weight),
        ("lidocaine", 3600.0 / engine.patient.weight),
        ("amiodarone", 60.0),
        ("nore", 60.0),
        ("vaso", 0.06),
        ("phenyl", 60.0),
        ("epi", 60.0),
        ("dobu", 60.0 / engine.patient.weight),
        ("milri", 60.0 / engine.patient.weight),
        ("nitroglycerin", 60.0),
        ("nicardipine", 3.6),
        ("clevidipine", 3.6),
        ("furosemide", 3600.0),
        ("esmolol", 60000.0 / engine.patient.weight),
        ("roc", 60000.0 / engine.patient.weight),
        ("heparin", 3600.0),
        ("protamine", 60.0),
        ("insulin", 3.6),
        ("naloxone", 3.6),
        ("txa", 3600.0),
    )
    # Each user rate is one model unit per second.
    assert {drug for drug, _ in rate_cases} == set(engine.infusion_rates)
    for drug, user_rate in rate_cases:
        engine.set_drug_rate(drug, user_rate)
        assert engine.infusion_rates[drug] == pytest.approx(1.0)
        assert engine.get_drug_state(drug)["rate"] == pytest.approx(user_rate)


def test_boluses_deliver_the_prescribed_mass_to_each_pk_model(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.5))
    # Prescribed mg or units become mcg or milliunits in these models.
    model_scales = dict.fromkeys(
        (
            "midazolam",
            "vaso",
            "nicardipine",
            "labetalol",
            "glyco",
            "morphine",
            "hydromorphone",
            "atropine",
            "ephedrine",
            "insulin",
            "neostigmine",
            "naloxone",
            "flumazenil",
        ),
        1000.0,
    )
    for spec in DRUG_REGISTRY:
        if not spec.allow_bolus:
            with pytest.raises(ValueError, match="has no bolus"):
                engine.give_drug_bolus(spec.generic_name, 2.0)
            continue
        model = engine.pk[spec.key]
        initial_c1 = model.state.c1

        engine.give_drug_bolus(spec.generic_name, 2.0)

        assert model.state.c1 == pytest.approx(
            initial_c1 + 2.0 * model_scales.get(spec.key, 1.0) / model.v1
        )


def test_controls_a_drug_lacks_or_invalid_inputs_fail_explicitly(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.5))
    assert engine.get_drug_state("glyco") == {"rate": 0.0, "target": 0.0, "is_tci": False}
    with pytest.raises(ValueError, match="Glycopyrrolate has no infusion"):
        engine.set_drug_rate("glyco", 1.0)
    with pytest.raises(ValueError, match="Esmolol has no target-controlled infusion"):
        engine.set_drug_target("esmolol", 1.0)

    tci_eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5), age=45)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            tci_eng.set_drug_rate("propofol", bad)
        with pytest.raises(ValueError):
            tci_eng.enable_tci("propofol", bad)
        with pytest.raises(ValueError):
            tci_eng.set_drug_target("propofol", bad)


def test_rate_converter_and_math_utilities():
    """Rate conversion handles /kg/ and hr aliases; scalar utilities handle NaN safely."""
    assert convert_rate(60.0, "mg/kg/hr", "mg/sec", weight_kg=70.0) == pytest.approx(70.0 / 60.0)
    assert convert_rate(70.0 / 60.0, "mg/sec", "mg/kg/h", weight_kg=70.0) == pytest.approx(60.0)
    assert convert_rate(3.6, "mg/hr", "ug/sec") == pytest.approx(1.0)
    assert convert_rate(60.0, "mg/hr", "mg/min", weight_kg=70.0) == pytest.approx(1.0)
    assert convert_rate(1.0, "mcg/kg/min", "mg/hr", weight_kg=70.0) == pytest.approx(4.2)

    assert math.isnan(clamp(math.nan, 0.0, 1.0))
    assert clamp01(math.nan) == 0.0
    assert hill_function(float("nan"), 1.0, 2.0) == 0.0


@pytest.mark.invariant
def test_arterial_lag_dt_invariance_and_zero_flow_freeze():
    """Exact arterial transit lag is dt-invariant and commit_arterial_step freezes values at zero circulation."""
    val_fine = 0.0
    for _ in range(10):
        val_fine = advance_arterial_lag(val_fine, 10.0, 10.0, 0.5, 0.8, 8.0)
    val_coarse = advance_arterial_lag(0.0, 10.0, 10.0, 5.0, 0.8, 8.0)
    assert val_fine == pytest.approx(val_coarse, rel=1e-12, abs=1e-12)
    assert 0.0 < val_fine < 10.0

    tiny_fine = 0.0
    for i in range(20):
        tiny_fine = advance_arterial_lag(tiny_fine, i * 1e-10 / 20.0, (i + 1) * 1e-10 / 20.0, 0.1, 0.01, 8.0)
    tiny_coarse = advance_arterial_lag(0.0, 0.0, 1e-10, 2.0, 0.01, 8.0)
    assert tiny_fine == pytest.approx(tiny_coarse, rel=1e-3)

    assert commit_arterial_step(4.0, 4.0, 7.0, circulation=0.0) == pytest.approx(4.0)
    assert commit_arterial_step(4.0, 4.0, 7.0, circulation=1.0) == pytest.approx(7.0)


@pytest.mark.invariant
@pytest.mark.parametrize(
    "case",
    [
        "rhythm_and_airway_signal_recovery",
        "methemoglobinemia",
        "fgf_and_drug_alarms",
        "rhythm_and_ecg_lead",
        "neuraxial_and_peep_rebase",
    ],
)
def test_paused_commands_sync_state_and_monitors_immediately(engine_factory, advance_time, case: str):
    """Paused commands update physiological caches, monitor outputs, and instant alarms immediately."""
    if case == "rhythm_and_airway_signal_recovery":
        p = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5), start=True)
        advance_time(p, 5.0, dt=0.5, monitors=True)
        p.stop()
        p.set_rhythm("VFIB")
        assert not p.state.spo2_signal_valid
        p.set_rhythm("SINUS")
        assert not p.state.spo2_signal_valid
        p.set_airway_mode("None")
        assert not p.state.etco2_signal_valid
        p.set_airway_mode("ETT")
        assert not p.state.etco2_signal_valid
        p.start()
        advance_time(p, 8.0, dt=0.5, monitors=True)
        assert p.state.spo2_signal_valid
        assert p.state.etco2_signal_valid
    elif case == "methemoglobinemia":
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=False)
        do2_pre = eng.state.oxygen_delivery_ratio
        eng.trigger_methemoglobinemia(initial_fraction=0.45)
        assert eng.state.oxygen_delivery_ratio < do2_pre * 0.75
        eng.stop_methemoglobinemia()
        assert eng.state.oxygen_delivery_ratio == pytest.approx(do2_pre, rel=0.05)

        eng.start()
        advance_time(eng, 10.0, dt=0.5, monitors=True)
        spo2_base = eng.state.display_spo2
        eng.trigger_methemoglobinemia("benzocaine", severity=0.5)
        advance_time(eng, 165.0, dt=5.0, monitors=False)
        advance_time(eng, 15.0, dt=1.0, monitors=True)
        assert eng.state.display_spo2 < spo2_base - 3.0
        eng.stop()
        eng.stop_methemoglobinemia()
        assert eng.state.display_spo2 == pytest.approx(spo2_base, abs=1.0)
    elif case == "fgf_and_drug_alarms":
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", tci_enabled=True, dt=1.0, rng_seed=45),
            start=True,
        )
        eng.disable_tci("propofol")
        eng.disable_tci("remi")
        for key in ("propofol", "remi", "roc"):
            eng.pk[key].reset()
        eng.tof_pd.ce = 0.0
        advance_time(eng, 40.0, dt=2.0, monitors=False)
        assert eng.state.display_bis > 71.0 and eng.state.tof >= 95.0
        assert "BIS" not in eng.state.alarms

        eng.stop()
        drive_before = eng.state.vent_drive_gas_l_min
        eng.set_fgf(2.0, 0.0, 2.0)
        assert eng.circuit.fgf_n2o == pytest.approx(2.0)
        assert eng.state.alarms["BIS"]["high"] is True

        eng.set_fgf(0.0, 0.0, 0.0)
        assert eng.circuit.fgf_n2o == 0.0
        assert eng.state.vent_drive_gas_l_min > drive_before
        assert "BIS" not in eng.state.alarms

        eng.enable_tci("propofol", 3.0)
        assert eng.get_drug_state("propofol")["is_tci"] is True
        assert eng.get_drug_state("propofol")["target"] == pytest.approx(3.0)
        assert eng.infusion_rates["propofol"] > 0.0
        assert eng.state.alarms["BIS"]["high"] is True

        eng.disable_tci("propofol")
        assert eng.get_drug_state("propofol") == {"rate": 0.0, "target": 0.0, "is_tci": False}
        assert eng.infusion_rates["propofol"] == 0.0
        assert "BIS" not in eng.state.alarms

        eng.set_drug_rate("propofol", 50.0)
        assert eng.get_drug_state("propofol")["rate"] == pytest.approx(50.0)
        assert eng.infusion_rates["propofol"] > 0.0
        assert eng.state.alarms["BIS"]["high"] is True

        eng.set_drug_rate("propofol", 0.0)
        assert eng.infusion_rates["propofol"] == 0.0
        assert "BIS" not in eng.state.alarms
    elif case == "rhythm_and_ecg_lead":
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=48), start=True)
        advance_time(eng, 8.0, dt=0.5)
        assert eng.state.pulse_rate > 30.0 and eng.state.perfusion_index > 0.0
        eng.stop()
        eng.set_rhythm("VFIB")
        assert eng.state.pulse_rate == 0.0 and eng.state.perfusion_index == 0.0

        lead_e = engine_factory(config=SimulationConfig(mode="awake", dt=0.01, rng_seed=51), start=True)
        for _ in range(150):
            lead_e.step(0.01)
            if lead_e.state.ecg_voltage > 0.45:
                break
        assert lead_e.state.ecg_voltage > 0.45
        v_ii = lead_e.state.ecg_voltage
        lead_e.stop()
        lead_e.set_ecg_lead("V5")
        assert lead_e.state.ecg_voltage > v_ii * 1.25
    else:
        hs = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=49), start=True)
        hs.trigger_high_spinal()
        advance_time(hs, 145.0, dt=5.0, monitors=False)
        advance_time(hs, 10.0, dt=1.0, monitors=True)
        assert hs.state.display_bis < 65.0
        hs.stop()
        bis_before_stop = hs.state.display_bis
        hs.stop_neuraxial()
        assert hs.state.display_bis == pytest.approx(hs.state.bis, abs=1.0)
        assert hs.state.display_bis > bis_before_stop + 25.0
        assert hs.state.display_bis > 75.0

        peep_e = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=50), start=True)
        peep_e.set_vent_settings(mode="VCV", rr=12.0, vt=0.5, peep=15.0, ie="1:2")
        advance_time(peep_e, 15.0, dt=0.5, monitors=False)
        cvp_before = peep_e.state.cvp
        peep_e.stop()
        peep_e.set_vent_power(False)
        peep_e.set_airway_mode("None")
        assert peep_e.state.cvp < cvp_before
        assert peep_e.state.cvp == pytest.approx(peep_e.hemo.state.venous_pressure, abs=1e-6)


@pytest.mark.invariant
def test_abg_fio2_tracks_disconnect_and_central_va_ecmo_sweep(engine_factory, advance_time):
    """ABG FiO2 reports room air when disconnected and sweep FiO2 during apneic central VA-ECMO."""
    abg_e = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=8), start=True)
    abg_e.set_fgf(10.0, 0.0, 0.0)
    abg_e.set_airway_mode("None")
    advance_time(abg_e, 5.0, dt=0.5, monitors=False)
    assert abg_e.draw_blood_gas().fio2 == pytest.approx(0.21, abs=0.01)
    abg_e.set_airway_mode("ETT")
    abg_e.set_vent_settings(mode="CPAP", rr=0.0, vt=0.5, peep=5.0, ie="1:2")
    abg_e.give_drug_bolus("roc", 70.0)
    abg_e.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=0.60, cannulation="central", prime_volume_ml=0.0,
    )
    advance_time(abg_e, 15.0, dt=0.5, monitors=False)
    assert abg_e.draw_blood_gas().fio2 == pytest.approx(0.60, abs=0.02)


@pytest.mark.invariant
@pytest.mark.parametrize(
    "case",
    ["anaphylaxis_cache", "ptx_frc_rebase", "vtach_mb_catheter", "fever_hr_and_model_resets"],
)
def test_crisis_teardown_rebases_caches_frc_and_subsystems(engine_factory, advance_time, case: str):
    """Crisis teardown refreshes vasopressor caches, rebases PTX FRC, clears VTACH/MB/catheters,
    preserves febrile HR, clears LAST violations, and leaves reset models clean."""
    if case == "anaphylaxis_cache":
        an = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=36), start=True)
        an.start_anaphylaxis()
        an.set_drug_rate("nore", 20.0)
        advance_time(an, 60.0, dt=0.5, monitors=False)
        an.stop()
        an.stop_events()
        map_paused = an.state.map
        an.start()
        advance_time(an, 0.5, dt=0.5, monitors=False)
        assert abs(an.state.map - map_paused) < 2.0
    elif case == "ptx_frc_rebase":
        ptx = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=38), start=True)
        frc0 = ptx.resp.frc
        ptx.start_pneumothorax(severity=0.9)
        advance_time(ptx, 60.0, dt=0.5, monitors=False)
        frc_ptx = ptx.resp.frc
        assert frc_ptx < frc0 - 0.3
        ptx.stop()
        ptx.stop_events()
        assert ptx.resp.frc == pytest.approx(frc0, abs=0.05)
        assert ptx.resp.frc == pytest.approx(ptx.aeration.frc, abs=0.05)
    elif case == "vtach_mb_catheter":
        e = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=37), start=True)
        e.toxicity.cardiac_stress = 0.8
        e.set_rhythm("VTACH")
        assert e.hemo.rhythm_type == RhythmType.VTACH
        e.stop()
        e.stop_events()
        assert e.hemo.rhythm_type == RhythmType.SINUS

        e.start()
        e.trigger_high_spinal()
        assert e.neuraxial.epidural_catheter
        e.stop_neuraxial()
        assert not e.neuraxial.epidural_catheter

        e.trigger_methemoglobinemia(severity=0.45)
        e.give_drug_bolus("methylene_blue", 100.0)
        advance_time(e, 10.0, dt=0.5, monitors=False)
        assert e.pk["methylene_blue"].state.c1 > 0.0
        e.stop_methemoglobinemia()
        assert e.pk["methylene_blue"].state.c1 == 0.0 and e.pk["methylene_blue"].state.ce == 0.0
    else:
        eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=47), start=True)
        for _ in range(30):
            eng.state.temp_c = 40.0
            advance_time(eng, 1.0, dt=1.0, monitors=False)
        hr_before = eng.state.hr
        assert hr_before > 80.0
        eng._last_propofol_cv_violation = True
        eng.stop_events()
        eng.step(0.1)
        assert eng.state.hr == pytest.approx(hr_before, abs=0.5)
        assert eng._last_propofol_cv_violation is False

        eng._last_propofol_cv_violation = True
        eng.stop_last_crisis()
        assert eng._last_propofol_cv_violation is False

        eng.lactate.update_fluid_volume(eng.lactate._base_volume_l + 2.0, 0.0)
        assert eng.lactate.volume_l == pytest.approx(eng.lactate._base_volume_l + 2.0)
        eng.lactate.reset()
        assert eng.lactate.volume_l == pytest.approx(eng.lactate._base_volume_l)
        eng.neuraxial.epidural_infusion_drug = "ropivacaine"
        eng.neuraxial.epidural_infusion_conc_pct = 0.2
        eng.neuraxial.clear()
        assert eng.neuraxial.epidural_infusion_drug == "bupivacaine"
        assert eng.neuraxial.epidural_infusion_conc_pct == pytest.approx(0.125)


@pytest.mark.invariant
def test_paused_commands_then_resume_match_running_execution(engine_factory, advance_time):
    """Paused commands followed by immediate resume match running execution identically."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=41), start=True)
    advance_time(base, 10.0, dt=0.5)
    run_e = copy.deepcopy(base)
    pau_e = copy.deepcopy(base)
    pau_e.stop()
    for eng in (run_e, pau_e):
        eng.give_drug_bolus("methylene_blue", 100.0)
        eng.set_ards_shunt(0.35)
    pau_e.start()
    for _ in range(6):
        run_e.step(0.5)
        pau_e.step(0.5)
    assert run_e.state.display_spo2 == pytest.approx(pau_e.state.display_spo2, abs=1e-6)
    assert run_e.state.pao2 == pytest.approx(pau_e.state.pao2, abs=1e-6)
    assert run_e.state.map == pytest.approx(pau_e.state.map, abs=1e-6)


@pytest.mark.invariant
def test_febrile_steady_state_startup_avoids_initial_step_jump(engine_factory):
    """Febrile steady-state startup preserves settled HR and MAP across the first simulation step."""
    feb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=42),
        start=True, baseline_temp=40.0,
    )
    hr0, map0 = feb.state.hr, feb.state.map
    feb.step(1.0)
    assert abs(feb.state.hr - hr0) < 2.0
    assert abs(feb.state.map - map0) < 2.0


@pytest.mark.invariant
def test_light_stepping_advances_shock_artifact_and_resyncs_capno_on_full_step(engine_factory, advance_time):
    """Light monitor stepping decays ECG shock artifacts and keeps live capnography continuous on a full step."""
    res = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=46), start=True)
    res.ecg.trigger_shock_artifact()
    assert res.ecg._shock_artifact_s > 0.0
    advance_time(res, 10.0, dt=0.5, monitors=False)
    assert res.ecg._shock_artifact_s == 0.0
    et_light = res.state.display_etco2
    b_light = res.capno.breath_index
    assert et_light > 25.0 and b_light >= 2
    res.step(0.05)
    assert abs(res.state.display_etco2 - et_light) < 2.0
    assert res.capno.breath_index >= b_light


@pytest.mark.invariant
def test_pkdict_mutators_refresh_engine_caches(engine_factory):
    """_PKDict update and in-place union keep cached engine PK references synchronized."""
    from anasim.patient.pk_models import PropofolPKEleveld

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=60), start=True)
    new_prop = PropofolPKEleveld(eng.patient, concomitant_opioids=eng.config.concomitant_opioids)
    eng.pk.update({"propofol": new_prop})
    assert eng._pk_propofol is new_prop
    new_prop2 = PropofolPKEleveld(eng.patient, concomitant_opioids=eng.config.concomitant_opioids)
    eng.pk |= {"propofol": new_prop2}
    assert eng._pk_propofol is new_prop2


@pytest.mark.invariant
def test_empty_vaporizer_and_crisis_validation_run_before_early_returns(engine_factory, tmp_path):
    """Empty vaporizer zeroes setting immediately, and crisis/recording validators fire before early returns."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=60), start=True)
    eng.refill_vaporizer(0.0)
    eng.set_vaporizer(2.5)
    assert eng.circuit.vaporizer_on is False and eng.circuit.vaporizer_setting == 0.0

    with pytest.raises(ValueError):
        eng.start_hemorrhage(1e-12)
    with pytest.raises(ValueError):
        eng.start_venous_air_embolism(rate_ml_min=0.0, initial_bolus_ml=0.0)
    with pytest.raises(ValueError):
        eng.trigger_methemoglobinemia("benzocaine", initial_fraction=0.0)
    with pytest.raises(ValueError):
        eng.set_esophageal_intubation(False, gastric_co2_mmhg=float("nan"))
    with pytest.raises(ValueError):
        eng.start_va_ecmo(bypass_alarm_mode=None)
    with pytest.raises(ValueError):
        eng.start_cpb(bypass_alarm_mode=None)
    eng.start_recording(output_dir=str(tmp_path), sample_interval_sec=1.0)
    try:
        with pytest.raises(ValueError):
            eng.start_recording(output_dir="", sample_interval_sec=-1.0)
    finally:
        eng.stop_recording()


@pytest.mark.invariant
def test_morphine_m6g_hemorrhage_conserves_concentration_at_zero_parent(engine_factory, advance_time):
    """Morphine M6G hemorrhage removes shed mass (conserving concentration) even when parent c1 == 0."""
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
def test_protamine_reaction_restart_resets_quiet_timer(engine_factory, advance_time):
    """Stopping and restarting a protamine reaction resets the 300 s post-reaction quiet timer."""
    p_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=62), start=True)
    p_eng.start_protamine_reaction()
    advance_time(p_eng, 10.0, dt=0.5, monitors=False)
    p_eng.coagulation._reaction_quiet_s = 299.0
    p_eng.stop_protamine_reaction()
    p_eng.start_protamine_reaction()
    sev_before = p_eng.coagulation.reaction_severity
    advance_time(p_eng, 2.0, dt=0.5, monitors=False)
    assert p_eng.coagulation.reaction_active is True
    assert p_eng.coagulation.reaction_severity > sev_before


@pytest.mark.invariant
def test_esophageal_apl_pressurization_is_continuous_at_zero_fgf(engine_factory, advance_time):
    """Esophageal manual APL pressurization stays continuous across FGF = 0 -> 1e-6 L/min."""
    e0 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=63), start=True)
    e0.set_esophageal_intubation(True)
    e0.set_vent_power(False)
    e0.set_apl_valve(20.0)
    e1 = copy.deepcopy(e0)
    e0.set_fgf(0.0, 0.0, 0.0)
    e1.set_fgf(1e-6, 0.0, 0.0)
    advance_time(e0, 5.0, dt=0.5, monitors=False)
    advance_time(e1, 5.0, dt=0.5, monitors=False)
    assert abs(e1.state.paw - e0.state.paw) < 0.05
    e1.set_fgf(2.0, 0.0, 0.0)
    advance_time(e1, 5.0, dt=0.5, monitors=False)
    assert e1.state.paw > 5.0


@pytest.mark.invariant
def test_fast_path_guards_commit_live_pk_pools_and_decay_toxicity_state(engine_factory, advance_time):
    """sync_all_circulation(only_if_changed=True) commits live PK pool jumps and residual LAST state decays."""
    from anasim.core.runtime import sync_all_circulation

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=64), start=True)
    eng.give_drug_bolus("propofol", 150.0)
    eng.give_drug_bolus("midazolam", 5.0)
    sync_all_circulation(eng, 1.0, only_if_changed=True)
    assert eng._inter_midaz_cp == pytest.approx(eng.pk["midazolam"].state.c1, rel=1e-9)

    eng.toxicity._bupi_channel_ce = 2.0
    eng.toxicity.neural_depression = 0.5
    advance_time(eng, 1.0, dt=1.0, monitors=False)
    assert eng.toxicity._bupi_channel_ce < 2.0
    assert eng.toxicity.neural_depression < 0.5


@pytest.mark.invariant
def test_simulation_engine_enforces_12h_max_runtime_and_flushes_csv(engine_factory, tmp_path):
    """SimulationEngine stops cleanly at MAX_SIMULATION_TIME_S (12 h), refuses resume, and flushes one final CSV row."""
    from pathlib import Path

    from anasim.core.constants import MAX_SIMULATION_TIME_S, MIN_DT_S

    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=65), start=True)
    eng.start_recording(output_dir=str(tmp_path), sample_interval_sec=1.0)
    rec_path = eng.recorder.file_path
    assert rec_path is not None
    eng.state.time = MAX_SIMULATION_TIME_S - 0.3
    eng.step(1.0)
    assert eng.state.time == MAX_SIMULATION_TIME_S
    assert eng.max_time_reached is True
    assert eng.running is False
    eng.start()
    assert eng.running is False
    eng.step(0.5)
    assert eng.state.time == MAX_SIMULATION_TIME_S
    eng.stop_recording()
    rows = Path(rec_path).read_text().strip().splitlines()
    times = [float(r.split(",")[0]) for r in rows[1:]]
    assert times[-1] == pytest.approx(MAX_SIMULATION_TIME_S)
    assert len(times) == len(set(times))

    # Sub-MIN_DT_S remainder snaps to MAX_SIMULATION_TIME_S cleanly.
    tiny = engine_factory(config=SimulationConfig(mode="awake", dt=0.05, rng_seed=66), start=True)
    tiny.state.time = MAX_SIMULATION_TIME_S - (MIN_DT_S * 0.25)
    tiny.step(0.05)
    assert tiny.state.time == MAX_SIMULATION_TIME_S
    assert tiny.running is False and tiny.max_time_reached is True


@pytest.mark.invariant
def test_o2_supply_reconnect_pending_infusion_mass_and_line_logging(
    engine_factory, advance_time,
):
    """set_oxygen_supply_connected(True) restores pipeline with open backup cylinder or degraded
    pressure, pending_infusions flushes sub-mL tails without mass loss at dt=0.01 s, and
    set_arterial_line / set_central_line log ACTION_LINE."""
    from anasim.core.action_log import ACTION_LINE
    from anasim.core.engine import PendingInfusion
    from anasim.machine.gas_supply import PIPELINE_LOW_PSIG

    # 1. Reconnecting O2 pipeline succeeds even with open backup cylinder or degraded 20 psig pipeline.
    o2e = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=81), start=True)
    o2e.set_oxygen_supply_connected(False)
    o2e.set_cylinder_valve("o2", True)
    assert o2e.circuit.gas_supply.o2.pipeline_connected is False
    o2e.set_oxygen_supply_connected(True)
    assert o2e.circuit.gas_supply.o2.pipeline_connected is True
    assert o2e.circuit.gas_supply.o2.effective_pipeline_psig >= PIPELINE_LOW_PSIG

    o2e.set_pipeline_pressure("o2", 20.0)
    assert o2e.circuit.gas_supply.o2.effective_pipeline_psig == pytest.approx(20.0)
    o2e.set_oxygen_supply_connected(True)
    assert o2e.circuit.gas_supply.o2.pipeline_connected is True
    assert o2e.circuit.gas_supply.o2.effective_pipeline_psig >= PIPELINE_LOW_PSIG

    # 2. pending_infusions tail-flushing preserves mass at dt=0.01 s for small boluses.
    inf = engine_factory(config=SimulationConfig(mode="awake", dt=0.01, rng_seed=82), start=True)
    target_ml = 0.0508
    inf.pending_infusions.append(
        PendingInfusion(
            remaining_ml=target_ml,
            rate_ml_min=60.0,
            hematocrit=0.0,
            retention_fraction=0.25,
            label="lipid",
        )
    )
    advance_time(inf, 0.08, dt=0.01, monitors=False)
    assert inf.pending_infusions == []
    assert inf.toxicity.total_lipid_ml == pytest.approx(target_ml, abs=1e-12)

    # 3. set_arterial_line and set_central_line record ACTION_LINE entries once per state transition.
    ln = engine_factory(
        config=SimulationConfig(mode="awake", arterial_line_enabled=False, central_line_enabled=False, rng_seed=83),
        start=True,
    )
    ln.set_arterial_line(True)
    ln.set_arterial_line(True)
    ln.set_arterial_line(False)
    ln.set_central_line(True)
    ln.set_central_line(True)
    ln.set_central_line(False)
    line_labels = [r.label for r in ln.actions.records if r.action == ACTION_LINE]
    assert line_labels == ["arterial_on", "arterial_off", "central_on", "central_off"]


@pytest.mark.invariant
def test_intubation_transient_preserves_ongoing_surgery_and_expires(engine_factory, advance_time):
    """Intubation stimulus stacks on ongoing surgery and expires cleanly without disturbing it."""
    from anasim.core.runtime import stimulus_effects

    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", disturbance_profile="stim_sustained_surgery", rng_seed=1),
        start=True,
    )
    engine.set_airway_mode("Mask")
    profile, started = engine.disturbance_profile, engine.disturbance_start_time
    engine.attempt_intubation()
    assert engine.intubation_start_time == engine.state.time
    advance_time(engine, 20, dt=0.5, monitors=False)
    combined = stimulus_effects(engine, 0.1)
    pulse_start = engine.intubation_start_time
    engine.intubation_start_time = None
    surgery = stimulus_effects(engine, 0.1)
    engine.intubation_start_time = pulse_start
    assert combined.hr > surgery.hr and combined.svr > surgery.svr
    advance_time(engine, 281, dt=2.0, monitors=False)
    assert engine.intubation_start_time is None
    assert engine.disturbance_active and (engine.disturbance_profile, engine.disturbance_start_time) == (profile, started)


@pytest.mark.invariant
def test_initialize_state_resets_pk_infusions_crises_and_ecmo(engine_factory, advance_time):
    """initialize_state() clears prior PK/infusions/TCI/volatile drugs, primed ECMO hemodilution,
    pending labs, and alarms cleanly."""
    eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=85), start=True)
    eng.give_drug_bolus("fentanyl", 200.0)
    eng.set_drug_rate("nore", 5.0)
    eng.enable_tci("propofol", 4.0)
    eng.set_vaporizer(2.0)
    advance_time(eng, 30.0, dt=1.0, monitors=False)
    assert eng.state.fentanyl_ce > 0.0 and eng.state.propofol_ce > 0.0
    eng.initialize_state()
    assert eng.state.fentanyl_ce == 0.0 and eng.state.propofol_ce == 0.0
    assert eng.infusion_rates["nore"] == 0.0 and eng.tci == {}
    assert eng._inter_prop_cp == 0.0 and eng._inter_midaz_cp == 0.0 and eng._inter_neo_c1 == 0.0
    assert eng._pk_hemo_scale_cache is not None and eng._pk_nore._cl1 > 0.0

    hb0, bv0 = eng.hemo.hb_conc, eng.hemo.blood_volume
    eng.start_vv_ecmo(blood_flow_l_min=3.0, sweep_gas_l_min=2.0)
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    eng.draw_blood_gas("arterial")
    eng.initialize_state()
    assert not eng.extracorporeal.is_active and eng.blood_gases == []
    assert eng.hemo.hb_conc == pytest.approx(hb0, abs=1e-6)
    assert eng.hemo.blood_volume == pytest.approx(bv0, abs=1e-6)
    assert eng.state.alarms == {}


@pytest.mark.invariant
def test_paused_sync_lifecycle_reset_tamponade_light_parity_and_csv_telemetry(
    engine_factory, advance_time, tmp_path,
):
    """Paused gas/position/OLV sync, ThermalModel.reset and _reset_initialized_subsystems
    parity, stop_last_crisis cleanup, step_light tamponade parity, and CSV position/offset telemetry."""
    import csv

    # 1. Paused FGF/vent changes sync cylinder_minutes_remaining immediately without consuming gas.
    gs = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=91), start=False)
    gs.set_cylinder_valve("o2", True)
    gs.set_pipeline_connected("o2", False)
    vol0 = gs.circuit.gas_supply.o2.cylinder_volume_l
    gs.set_fgf(2.0, 0.0, 0.0)
    rem_low = gs.circuit.gas_supply.o2.cylinder_minutes_remaining
    gs.set_fgf(10.0, 0.0, 0.0)
    rem_high = gs.circuit.gas_supply.o2.cylinder_minutes_remaining
    assert rem_low is not None and rem_high is not None and rem_high < rem_low * 0.70
    assert gs.circuit.gas_supply.o2.cylinder_volume_l == pytest.approx(vol0)

    # 2. Paused OLV PVR change updates hemo.state immediately; set_position updates state.position and CSV.
    gs.set_lung_isolation("dlt_left", isolated_lung="right")
    assert gs.hemo._olv_pvr_factor > 1.0
    gs.set_position("trendelenburg")
    assert gs.state.position == "trendelenburg"
    gs.set_arterial_transducer_level("brain")
    gs.start_recording(output_dir=str(tmp_path), sample_interval_sec=0.5)
    gs.start()
    for _ in range(4):
        gs.step(0.5)
    csv_path = gs.recorder.file_path
    gs.stop_recording()
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and rows[-1]["position"] == "trendelenburg"
    assert "arterial_transducer_offset_mmhg" in rows[0]

    # 3. ThermalModel.reset & initialize_state preserve auto_laryngospasm_enabled=True and reset time/thermal.
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=92), start=True)
    eng.thermal.add_fluid_heat_j(1000.0, 20.0, 37.0)
    eng.defibrillator.charge(0.0, 200.0)
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    eng.initialize_state()
    assert eng.state.time == 0.0
    assert eng.thermal._pending_fluid_heat_j == 0.0
    assert eng.auto_laryngospasm_enabled is True
    assert eng.defibrillator.status(eng.state.time) == "idle"

    # 4. stop_last_crisis clears epidural depots immediately and lets congestion resolve dynamically.
    lc = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=93), start=True)
    lc.give_epidural_bolus("bupivacaine", 15.0, 0.5)
    lc.trigger_last_crisis("bupivacaine", 120.0)
    advance_time(lc, 10.0, dt=0.5, monitors=False)
    lc.hemo._pulmonary_congestion_ml = 180.0
    lc.stop_last_crisis()
    assert lc._pk_bupivacaine.epidural_depot_mg == 0.0
    advance_time(lc, 90.0, dt=1.0, monitors=False)
    assert lc.hemo._pulmonary_congestion_ml < 2.0

    # 5. step_light matches full step_monitors on tamponade + VA-ECMO native_share modulation,
    #    and partial native_share scales PPx linearly (not squared).
    from anasim.core.projection import reference_arterial_pressures

    t_full = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=94), start=True)
    t_full.start_tamponade(initial_volume_ml=260.0)
    t_full.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=2.5, prime_volume_ml=0.0)
    t_light = copy.deepcopy(t_full)
    advance_time(t_full, 20.0, dt=0.5, monitors=True)
    advance_time(t_light, 20.0, dt=0.5, monitors=False)
    assert abs(t_light.state.art_map - t_full.state.art_map) < 3.0

    t_lin = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=95), start=True)
    t_lin.start_tamponade(initial_volume_ml=220.0)
    t_lin.tamponade.step(10.0, pit_inst=-2.0, pit_smooth=-2.0, pit_0=-2.0, ppv_active=False, spont_effort_active=True)
    t_lin.tamponade.step(0.1, pit_inst=-4.5, pit_smooth=-2.0, pit_0=-2.0, ppv_active=False, spont_effort_active=True)
    t_lin.tamponade.update_hemodynamic_feedback(
        cvp_mmhg=16.0, rap_tm_mmhg=1.0, co_loss_frac=0.45, sbp_mmhg=95.0,
        pulsatile_ejection=True, native_flow_share=1.0,
    )
    sbp_100, _ = reference_arterial_pressures(t_lin, t_lin.hemo.state, include_tamponade=True)
    sbp_base, _ = reference_arterial_pressures(t_lin, t_lin.hemo.state, include_tamponade=False)
    t_lin.tamponade.update_hemodynamic_feedback(
        cvp_mmhg=16.0, rap_tm_mmhg=1.0, co_loss_frac=0.45, sbp_mmhg=95.0,
        pulsatile_ejection=True, native_flow_share=0.5,
    )
    t_lin.hemo.state.intrinsic_co = 0.5 * t_lin.hemo.state.co
    sbp_50, _ = reference_arterial_pressures(t_lin, t_lin.hemo.state, include_tamponade=True)
    d100 = abs(sbp_100 - sbp_base)
    d50 = abs(sbp_50 - sbp_base)
    assert d100 > 1.0 and 0.42 <= (d50 / d100) <= 0.58

    # 6. _rebind_owners rebinds pk, infusion_rates, and coronary hook; set_position after step_light
    #    resyncs art_map; esophageal intubation clears resp_mech._mandatory_ventilating.
    src = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=96), start=True)
    dst = object.__new__(type(src))
    dst.__dict__.update(copy.deepcopy(src).__dict__)
    dst._rebind_owners()
    assert dst.pk._owner is dst and dst.infusion_rates._owner is dst
    assert dst._coronary_substep_hook.engine is dst

    src.start_hemorrhage(900.0)
    advance_time(src, 90.0, dt=1.0, monitors=False)
    map_before_pos = src.state.art_map
    src.set_position("trendelenburg")
    assert abs(src.state.art_map - map_before_pos) < 2.0

    src.set_esophageal_intubation(True)
    advance_time(src, 2.0, dt=0.5, monitors=False)
    assert src.resp_mech._ventilator_managed is False and src.resp_mech._mandatory_ventilating is False


@pytest.mark.invariant
def test_reinitialization_rotates_recorder_resets_devices_and_exports_full_telemetry(
    engine_factory, advance_time, tmp_path,
):
    """initialize_state() matches a fresh engine (clearing tof_pd, pacemaker, nmb, vaporizer),
    rotates active recordings so rows resume immediately at t=0, and DataRecorder exports
    device/crisis columns plus companion timestamped actions."""
    import csv
    import json
    from pathlib import Path

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=97), start=True)
    eng.start_recording(output_dir=str(tmp_path), sample_interval_sec=1.0)
    first_csv = eng.recorder.file_path

    # Exercise device/drug state and mutable config setters that previously leaked across reinit.
    eng.give_drug_bolus("roc", 50.0)
    eng.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=80.0, output_ma=75.0)
    eng.set_defibrillator_energy(150.0)
    eng.set_vaporizer(2.0)
    eng.set_arterial_transducer_level("brain")
    eng.start_disturbance("stim_sustained_surgery")
    eng.stop_disturbance()
    eng.start_tamponade(initial_volume_ml=200.0)
    eng.pericardiocentesis()
    for _ in range(90):
        eng.step(1.0)
    assert eng.state.tof < 50.0
    assert eng.pacemaker.mode == "vvi" and eng.pacemaker.output_ma == 75.0

    # Reinitialize at t=90 s: active recording rotates and immediately logs rows for the next 10 s.
    eng.initialize_state()
    second_csv = eng.recorder.file_path
    assert second_csv != first_csv
    assert eng.state.time == 0.0
    assert eng.state.tof == pytest.approx(100.0, abs=0.5)
    assert eng.state.twitch == pytest.approx(100.0, abs=0.5)
    assert eng.pacemaker.mode == "off" and eng.pacemaker.output_ma == 0.0
    assert eng.vaporizer.state.setting == 0.0
    assert eng.config.arterial_transducer_level == "heart"
    assert eng.config.disturbance_profile is None and not eng.disturbance_active
    assert not eng.tamponade.active and not eng.tamponade.drained

    for _ in range(10):
        eng.step(1.0)
    eng.stop_recording()

    with open(first_csv, encoding="utf-8") as fh:
        first_rows = list(csv.DictReader(fh))
    assert len(first_rows) >= 80
    last_first = first_rows[-1]
    assert last_first["pacing_route"] == "transcutaneous"
    assert float(last_first["pacing_rate"]) == pytest.approx(80.0)
    assert float(last_first["pacing_output_ma"]) == pytest.approx(75.0)
    assert float(last_first["shock_energy_j"]) == pytest.approx(150.0)
    assert last_first["tamponade_drained"] == "True"
    for col in (
        "cpb_cardioplegia_active", "ecmo_outlet_temp_c", "ecmo_venous_suction_alarm",
        "ecmo_rewarm_gradient_alarm", "pneumothorax_decompressed", "blocker_malposition",
        "o2_supply_source", "acetate", "gluconate", "nibp_interval_sec",
    ):
        assert col in last_first

    actions_path = Path(first_csv).with_name(f"{Path(first_csv).stem}_actions.jsonl")
    assert actions_path.exists()
    action_records = [json.loads(line) for line in actions_path.read_text(encoding="utf-8").splitlines()]
    assert any(r["action"] == "pacing" for r in action_records)
    assert any(r["action"] == "pericardiocentesis" for r in action_records)

    # Repeated recording with no new actions writes no stale actions from earlier runs.
    second_actions_path = Path(second_csv).with_name(f"{Path(second_csv).stem}_actions.jsonl")
    assert not second_actions_path.exists()
    eng.give_drug_bolus("phenyl", 50.0)
    eng.start_recording(output_dir=str(tmp_path), sample_interval_sec=1.0)
    third_csv = eng.recorder.file_path
    eng.give_drug_bolus("epi", 10.0)
    eng.step(1.0)
    eng.stop_recording()
    third_actions_path = Path(third_csv).with_name(f"{Path(third_csv).stem}_actions.jsonl")
    third_actions = [json.loads(line) for line in third_actions_path.read_text(encoding="utf-8").splitlines()]
    assert [r["label"] for r in third_actions] == ["epi"]

    with open(second_csv, encoding="utf-8") as fh:
        second_rows = list(csv.DictReader(fh))
    assert len(second_rows) == 10
    assert [float(r["time"]) for r in second_rows] == pytest.approx([float(i) for i in range(1, 11)])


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
