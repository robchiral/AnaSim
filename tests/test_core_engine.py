"""Core engine lifecycle, action logging, state projection, disturbances, and crisis teardown."""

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
from anasim.core.engine import SimulationEngine
from anasim.core.monitors import waveform_substeps
from anasim.core.projection import stimulus_tolerance, sync_state_from_models
from anasim.core.runtime import step_simulation
from anasim.core.state import SimulationConfig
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


def test_action_log_records_crisis_event_transitions(engine_factory, advance_time):
    ev = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=7), start=True)
    ev.give_drug_bolus("propofol", 200.0)
    ev.give_drug_bolus("roc", 50.0)
    advance_time(ev, 45.0, dt=0.5)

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
    advance_time(engine, 60.0, dt=0.5)
    snapshot = engine.get_latest_state()
    assert snapshot.alarms["BIS"]["high"]
    snapshot.alarms["BIS"]["high"] = False
    assert engine.state.alarms["BIS"]["high"]
    snapshot.alarms.clear()
    assert "BIS" in engine.state.alarms
    engine.step(0.1)
    assert snapshot.alarms == {}


def test_steady_state_startup_capno_sync_and_projection_preserves_temperature():
    """Steady-state startup resets breath_count and syncs capno_co2, and projection
    preserves live hyperthermic temperature.
    """
    patient, config = build_models_from_config({"mode": "steady_state", "rng_seed": 1})
    engine = SimulationEngine(patient, config)
    engine.start()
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
    engine.step(0.5)
    assert engine.state.tol > 0.0
    assert engine.state.tol == pytest.approx(stimulus_tolerance(engine), rel=1e-9)
    advance_time(engine, 15.0, dt=0.5)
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
    assert waveform_substeps(0.3) == 30


def test_peep_reduces_preload_without_automatically_recruiting_lung(engine_factory, advance_time):
    # Positive-pressure ventilation lowers preload relative to spontaneous breathing.
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=123), start=True)
    awake.set_airway_mode("Mask")
    advance_time(awake, 20.0, dt=0.1)
    preload_spont = awake.hemo.state.preload_factor
    awake.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    awake.set_vent_power(True)
    advance_time(awake, 20.0, dt=0.1)
    assert awake.hemo.state.preload_factor < preload_spont

    # Increasing PEEP raises intrathoracic pressure and lowers preload/MAP without auto-recruiting lung.
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=0.5, rng_seed=123),
        start=True,
    )
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    advance_time(engine, 60.0, dt=0.5)
    pit_low = engine.state.pit
    preload_low = engine.hemo.state.preload_factor
    map_low = engine.state.map
    aeration_low = engine.aeration.recruited

    engine.set_vent_settings(rr=12, vt=0.5, peep=15.0, ie="1:2", mode="VCV")
    advance_time(engine, 60.0, dt=0.5)

    assert engine.state.pit > pit_low + 0.5
    assert engine.hemo.state.preload_factor < preload_low
    assert engine.state.map < map_low
    assert engine.aeration.recruited == pytest.approx(aeration_low, abs=1e-4)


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


@pytest.mark.parametrize(
    ("profile", "intervals"),
    [
        ("stim_intubation_pulse", [(0.0, 25.0, 50.0), (150.0, 180.0, 240.0), (295.0, 300.0, 305.0)]),
        ("stim_sustained_surgery", [(0.0, 10.0, 80.0), (50.0, 60.0, 70.0), (590.0, 600.0, 650.0)]),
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


def test_steady_state_settle_skips_finite_disturbance(engine_factory):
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


def test_stop_events_clears_all_crises(engine_factory, advance_time):
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    # Clear startup NMBA so high-dose fentanyl also develops opioid chest-wall rigidity before teardown.
    eng.pk["roc"].reset()
    eng.tof_pd.ce = 0.0

    eng.start_pneumothorax(severity=0.9, initial_volume_l=0.4)
    eng.start_pulmonary_embolism(0.5)
    eng.start_venous_air_embolism(rate_ml_min=50.0, initial_bolus_ml=40.0)
    eng.place_epidural(True)
    eng.trigger_high_spinal()
    eng.trigger_last_crisis("bupivacaine", 80.0)
    eng.trigger_methemoglobinemia("benzocaine", severity=0.8)
    eng.give_drug_bolus("fentanyl", 700.0)
    eng.set_magnesium_infusion(2.0)
    eng.aeration.extra_shunt = 0.25
    eng.thermal.extra_heat_w = 50.0
    eng.set_bronchospasm(0.6)
    advance_time(eng, 15.0, dt=0.5)

    assert eng.hemo._embolic_pvr_factor > 1.0
    assert eng.hemo._neuraxial_svr_factor < 1.0

    eng.stop_events()

    assert not eng.pneumothorax.active and eng.pneumothorax.total_volume_l == 0.0
    assert not eng.embolism.pe_active and eng.embolism.vae_air_ml == 0.0
    assert eng.hemo._embolic_pvr_factor == 1.0
    assert not eng.neuraxial.active and not eng.neuraxial.epidural_catheter
    assert eng.hemo._neuraxial_svr_factor == 1.0
    assert not eng.toxicity.active and eng.state.bupivacaine_ce == 0.0
    assert not eng.methemoglobin.active and eng.state.methb_pct == 0.0
    assert eng.state.opioid_rigidity == 0.0 and eng.magnesium_infusion_g_hr == 0.0
    assert eng.aeration.extra_shunt == 0.0
    assert eng.thermal.extra_heat_w == 0.0
    assert eng.bronchospasm_manual == 0.0


def test_engine_domain_bounds_coercion_and_cli_arrest_csv_flush(engine_factory, tmp_path, monkeypatch):
    """Verify Patient/SimulationConfig/step/CSHT/monitor/units validation bounds and CLI arrest CSV flush."""
    import argparse

    import anasim.cli as cli_mod
    from anasim.core.units import convert_rate
    from anasim.monitors.arterial import ArterialLineMonitor
    from anasim.monitors.neuromuscular import NeuromuscularMonitor
    from anasim.patient.patient import Patient

    # 1. Patient and SimulationConfig bounds reject non-physical extremes and bools.
    with pytest.raises(ValueError):
        Patient(age=40, weight=70, height=170, sex="male", baseline_hr=900)
    with pytest.raises(ValueError):
        Patient(age=40, weight=70, height=170, sex="male", baseline_map=500)
    with pytest.raises(ValueError):
        Patient(age=40, weight=70, height=170, sex="male", baseline_rr=200)
    with pytest.raises(ValueError):
        Patient(age=40, weight=70, height=170, sex="male", baseline_vt=9000)
    with pytest.raises(ValueError):
        SimulationConfig(rng_seed=True)
    with pytest.raises(ValueError):
        SimulationConfig(disturbance_profile="nonexistent_profile")
    with pytest.raises(ValueError):
        SimulationConfig(maintenance_fluid_ml_hr=99999.0)

    # 2. Engine step(dt), CSHT, FGF, bolus, hemorrhage, arterial/NMB/unit guards.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    with pytest.raises(ValueError):
        eng.step(1000.0)
    with pytest.raises(ValueError):
        eng.get_predicted_csht("propofol", max_seconds=True)
    with pytest.raises(ValueError):
        eng.set_fgf(100.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        eng.give_drug_bolus("propofol", 1e30)
    with pytest.raises(ValueError):
        eng.start_hemorrhage(99999.0)
    with pytest.raises(ValueError):
        ArterialLineMonitor(natural_frequency_hz=float("nan"))
    with pytest.raises(ValueError):
        NeuromuscularMonitor().set_repeat(True, 0.0)
    with pytest.raises(ValueError):
        convert_rate(1.0, "bogus_unit", "bogus_unit", weight_kg=70.0)

    # 3. CLI run_headless flushes final CSV row when irreversible arrest occurs on a remainder step.
    eng_cli = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=False)
    eng_cli.set_rhythm("ASYSTOLE")
    eng_cli.hemo.coronary.injury = 1.0
    eng_cli.state.cardiac_arrest = True
    eng_cli.state.arrest_reason = "Asystole"
    monkeypatch.setattr(cli_mod, "SimulationEngine", lambda _p, _c: eng_cli)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text('{"dt": 0.5}')
    args = argparse.Namespace(
        duration=0.3, config=str(cfg_path), record=True, record_dir=str(tmp_path), record_interval=10.0,
    )
    cli_mod.run_headless(args)
    csvs = list(tmp_path.glob("*.csv"))
    assert len(csvs) == 1
    lines = csvs[0].read_text().strip().splitlines()
    assert len(lines) >= 2
