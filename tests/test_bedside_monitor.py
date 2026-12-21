"""Bedside monitor readouts: pulse rate, perfusion index, CVP waveform, ECG leads, BIS indices, and NMB."""

import math

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.monitors.bis_display import emg_power_db, signal_quality, suppression_ratio
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.monitors.cvp import cvp_pressure
from anasim.monitors.ecg import ECGMonitor
from anasim.monitors.neuromuscular import NeuromuscularMonitor
from anasim.monitors.spo2 import PERFUSION_INDEX_REF_PCT, SpO2Monitor


def _run_oximeter(monitor: SpO2Monitor, strokes: list[float], rr_s: float, perf: float = 1.0) -> None:
    """Feed beats of the given stroke fractions at a fixed R-R interval in 10 ms steps."""
    dt = 0.01
    per_beat = round(rr_s / dt)
    for stroke in strokes:
        for index in range(per_beat):
            monitor.step_raw(dt, True, index == 0, index * dt, rr_s, stroke, 98.0, perf, 1.0)


def test_pulse_rate_counts_perfusing_beats_and_shows_a_pulse_deficit():
    """Every perfusing beat counts; weak beats that barely eject are missed, as with pulse deficit."""
    regular = SpO2Monitor()
    _run_oximeter(regular, [1.0] * 20, 0.6)
    assert regular.pulse_rate == pytest.approx(100.0, abs=1.0)
    assert regular.perfusion_index == pytest.approx(PERFUSION_INDEX_REF_PCT, rel=0.05)

    bigeminy = SpO2Monitor()
    _run_oximeter(bigeminy, [1.0, 0.2] * 10, 0.6)
    assert bigeminy.pulse_rate == pytest.approx(50.0, abs=1.5)

    vasoconstricted = SpO2Monitor()
    _run_oximeter(vasoconstricted, [1.0] * 20, 0.6, perf=0.3)
    assert vasoconstricted.perfusion_index == pytest.approx(0.3 * PERFUSION_INDEX_REF_PCT, rel=0.05)

    # Beats continue without perfusion: the rate falls with the gap, then blanks.
    _run_oximeter(regular, [1.0] * 4, 0.6, perf=0.0)
    assert 0.0 < regular.pulse_rate < 30.0
    _run_oximeter(regular, [1.0] * 10, 0.6, perf=0.0)
    assert regular.pulse_rate == 0.0
    # Disorganized activity clears the pulse history at once.
    _run_oximeter(regular, [1.0] * 5, 0.6)
    regular.step_raw(0.01, False, False, 0.0, 0.6, 0.0, 98.0, 0.0, 1.0)
    assert regular.pulse_rate == 0.0


def test_pulseless_electrical_activity_blanks_pulse_rate_but_not_heart_rate(engine_factory, advance_time):
    """Pulse rate comes from the oximeter, so PEA shows ECG rate with no pulse."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=7), start=True)
    advance_time(eng, 10.0, dt=0.05)
    assert eng.state.pulse_rate == pytest.approx(eng.state.display_hr, abs=3.0)
    assert eng.state.perfusion_index > 0.0
    eng.hemo.sv_tone = 0.0
    eng.hemo.kin_sv = 0.0
    advance_time(eng, 20.0, dt=0.05)
    assert eng.state.display_hr > 20.0
    assert eng.state.pulse_rate == 0.0 and eng.state.perfusion_index == 0.0


def test_cvp_waveform_has_atrial_waves_around_the_mean():
    """The trace averages near mean right atrial pressure; AF loses the a wave."""
    rr = 0.8
    times = np.arange(0.0, rr, 0.005)
    sinus = [cvp_pressure(8.0, True, t, rr, rr, atrial=True) for t in times]
    afib = [cvp_pressure(8.0, True, t, rr, rr, atrial=False) for t in times]
    assert float(np.mean(sinus)) == pytest.approx(8.0, abs=0.6)
    a_wave = [value for t, value in zip(times, sinus, strict=True) if t > rr - 0.12]
    a_wave_af = [value for t, value in zip(times, afib, strict=True) if t > rr - 0.12]
    assert max(a_wave) - 8.0 > 1.5
    assert max(a_wave_af) - 8.0 < 0.5
    v_index = int(np.argmax(sinus[: int(0.5 / 0.005)]))
    assert 0.2 < times[v_index] < 0.45, "the v wave follows ventricular systole"
    assert cvp_pressure(8.0, False, 0.3, rr, rr, atrial=True) == 8.0
    assert cvp_pressure(6.0, False, 0.0, rr, rr, atrial=False, compression_pulse=40.0) > 30.0


def test_central_line_streams_cvp_waveform(engine_factory, advance_time):
    """With a central line, the monitor CVP channel pulsates around the recorded mean."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=8, central_line_enabled=True), start=True,
    )
    advance_time(eng, 5.0, dt=0.05)
    trace = [sample.cvp for sample in list(eng.output_buffer)[-300:]]
    assert max(trace) - min(trace) > 2.0
    assert float(np.mean(trace)) == pytest.approx(eng.state.cvp, abs=1.5)

    plain = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=8), start=True)
    advance_time(plain, 2.0, dt=0.05)
    flat = [sample.cvp for sample in list(plain.output_buffer)[-100:]]
    assert max(flat) - min(flat) < 1.0


def test_lead_v5_shows_taller_r_and_t_waves_with_the_same_st_depression():
    """V5 reshapes lead II R and T amplitudes; ischemic ST depression is not lead-specific in the model."""
    def beat(lead: str, st_mv: float) -> tuple[float, float, float]:
        cycle = CardiacCycle(rng=np.random.default_rng(1))
        ecg = ECGMonitor(rng=np.random.default_rng(1))
        ecg.lead = lead
        r_peak = t_peak = st = -math.inf
        sample = cycle.seed(60.0, RhythmType.SINUS)
        for _ in range(200):
            sample = cycle.step(0.005, 60.0, RhythmType.SINUS)
            value = ecg.step(0.005, sample, st_mv)
            if sample.elapsed_s < 0.03:
                r_peak = max(r_peak, value)
            if abs(sample.elapsed_s - 0.12) < 0.003:
                st = value
            if 0.16 <= sample.elapsed_s <= 0.36:
                t_peak = max(t_peak, value)
        return r_peak, t_peak, st

    r_ii, t_ii, st_ii = beat("II", 0.0)
    r_v5, t_v5, st_v5 = beat("V5", 0.0)
    assert r_v5 > 1.3 * r_ii
    assert t_v5 > 1.3 * t_ii
    _, _, st_ii_dep = beat("II", 0.2)
    _, _, st_v5_dep = beat("V5", 0.2)
    assert (st_ii - st_ii_dep) == pytest.approx(st_v5 - st_v5_dep, abs=0.03)
    with pytest.raises(ValueError, match="ECG lead"):
        ECGMonitor().lead = "V1"


def test_bis_auxiliary_indices():
    """Suppression ratio follows BIS = 50 - SR/2 once suppression dominates; EMG falls with block."""
    assert suppression_ratio(60.0) == 0.0
    assert 0.0 < suppression_ratio(35.0) < 40.0
    assert suppression_ratio(20.0) == pytest.approx(60.0)
    assert suppression_ratio(0.0) == 100.0
    awake = emg_power_db(1.0, 0.0)
    anesthetized = emg_power_db(1.0, 1.0)
    paralyzed = emg_power_db(0.0, 1.0)
    assert awake > anesthetized > paralyzed
    assert paralyzed == pytest.approx(26.0, abs=0.5)
    assert 32.0 <= anesthetized <= 36.0
    assert 47.0 <= awake <= 52.0
    assert emg_power_db(1.0, 0.0, shivering=1.0) >= 54.0
    assert emg_power_db(1.0, 0.0, seizure=1.0) >= 58.0
    assert signal_quality() == 100.0
    assert signal_quality(compressions=True) < 50.0


@pytest.mark.invariant
def test_cvp_waveform_fast_hr_continuity_nonfinite_guards_and_pea_cpr(engine_factory, advance_time):
    """CVP stays smooth and mean-preserving at fast HR, guards non-finite inputs, flattens in PEA,
    and does not inject arterial pressure into CVP during beating-heart chest compressions."""
    for hr in (120.0, 150.0, 200.0):
        rr = 60.0 / hr
        samples = [cvp_pressure(6.0, True, t, rr, rr, atrial=True) for t in np.linspace(0.0, rr, 400, endpoint=False)]
        assert float(np.mean(samples)) == pytest.approx(6.0, abs=0.05)
        edge_jump = abs(
            cvp_pressure(6.0, True, 0.0, rr, rr, atrial=True)
            - cvp_pressure(6.0, True, rr - 1e-4, rr, rr, atrial=True),
        )
        assert edge_jump < 0.1

    for bad_kw in (
        {"compression_pulse": math.inf},
        {"compression_pulse": math.nan},
        {"elapsed_s": math.nan},
        {"rr_interval_s": math.nan},
        {"preceding_rr_s": math.inf},
    ):
        val = cvp_pressure(
            6.0, True,
            bad_kw.get("elapsed_s", 0.2),
            bad_kw.get("rr_interval_s", 0.8),
            bad_kw.get("preceding_rr_s", 0.8),
            atrial=True,
            compression_pulse=bad_kw.get("compression_pulse", 0.0),
        )
        assert math.isfinite(val) and -5.0 <= val <= 40.0

    # PEA flattens CVP waveform pulsatility.
    pea = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=9, central_line_enabled=True), start=True,
    )
    pea.hemo.sv_tone = 0.0
    pea.hemo.kin_sv = 0.0
    advance_time(pea, 5.0, dt=0.05)
    pea_trace = [s.cvp for s in list(pea.output_buffer)[-100:]]
    assert max(pea_trace) - min(pea_trace) < 0.05

    # Beating heart with active compressions does not inject arterial pressure into CVP.
    cpr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=10, central_line_enabled=True), start=True,
    )
    cpr.set_chest_compressions(True)
    advance_time(cpr, 3.0, dt=0.05)
    cpr_trace = [s.cvp for s in list(cpr.output_buffer)[-150:]]
    assert float(np.mean(cpr_trace)) == pytest.approx(cpr.state.cvp, abs=2.0)
    assert max(cpr_trace) < 25.0


@pytest.mark.invariant
def test_spo2_seeded_at_t0_light_stepping_tracks_hr_and_outage_clears_pulses(engine_factory, advance_time):
    """SpO2 seeds PR/PI at t=0, tracks HR in light mode across 60-180 bpm, and clears pulses during prolonged PEA."""
    for mode in ("awake", "steady_state"):
        eng0 = engine_factory(config=SimulationConfig(mode=mode, dt=0.5, rng_seed=11), start=False)
        assert eng0.state.pulse_rate == pytest.approx(eng0.state.hr, abs=1.5)
        assert eng0.state.perfusion_index > 0.0

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=12), start=True)
    for target_hr in (60.0, 140.0, 180.0):
        eng.hemo.hr_baseline = target_hr
        eng.hemo.state.hr = target_hr
        eng.set_rhythm("SINUS")
        advance_time(eng, 15.0, dt=0.5, monitors=False)
        assert eng.state.pulse_rate == pytest.approx(eng.state.hr, abs=6.0)

    # Prolonged organized PEA clears pulse buffer cleanly.
    mon = SpO2Monitor()
    _run_oximeter(mon, [1.0] * 12, 0.75)
    assert mon.pulse_rate > 70.0
    for _ in range(120):
        mon.step_raw(1.0, True, True, 0.0, 0.75, 1.0, 98.0, 0.0, 1.0)
    assert mon.pulse_rate == 0.0 and mon.perfusion_index == 0.0
    assert len(mon._pulse_times) == 0

    # Severe bradycardia (< 7.5 bpm, RR > 8 s) retains a valid pulse rate once two beats arrive,
    # including across inter-beat gaps beyond 8 s.
    brady_cyc = CardiacCycle(rng=np.random.default_rng(13))
    brady_mon = SpO2Monitor()
    brady_cyc.seed(6.0, RhythmType.SINUS_BRADY)
    for _ in range(2900):
        s_b = brady_cyc.step(0.01, 6.0, RhythmType.SINUS_BRADY)
        brady_mon.step(0.01, s_b, 98.0, 0.9)
    assert brady_mon.pulse_rate == pytest.approx(6.0, abs=0.5)

    # Light-mode AFib stepping never fabricates reverse pulse deficit (PR >> HR) on coarse steps.
    af_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=42), start=True)
    af_eng.set_rhythm("AFIB")
    for _ in range(12):
        advance_time(af_eng, 2.0, dt=2.0, monitors=False)
        assert af_eng.state.pulse_rate <= af_eng.state.display_hr + 12.0


@pytest.mark.parametrize("t1,ratio,count,low", [
    (0.04, 1, 0, False),
    (0.1, 0.03, 1, False),
    (0.2, 0.09, 2, False),
    (0.3, 0.16, 3, False),
    (0.8, 0.8, 4, False),
    (0.4, 0.25, 4, False),
    (0.1, 1, 4, True),
])
def test_tof_detects_individual_responses_and_qualifies_weak_trains(t1, ratio, count, low):
    monitor = NeuromuscularMonitor()
    monitor.establish_baseline(1)
    for time in (0, 0.5, 1, 1.5):
        monitor.step(time, t1, ratio)
    reading = monitor.reading
    assert reading is not None
    assert reading.count == count
    assert reading.low_signal is low
    assert reading.t1 == pytest.approx(t1 * 100)
    assert reading.ratio == (pytest.approx(ratio * 100) if count == 4 else None)
    assert reading.responses[0] == t1
    assert reading.responses[-1] == pytest.approx(t1 * ratio)


def test_reading_holds_until_four_separate_pulses_finish():
    monitor = NeuromuscularMonitor()
    for time in (0, 0.5, 1, 1.5):
        monitor.step(time, 1, 1)
    baseline = monitor.reading
    monitor.step(19, 0.2, 0.1)
    assert monitor.reading is baseline
    monitor.step(20, 0.2, 0.1)
    monitor.step(20.49, 0.2, 0.1)
    assert monitor.snapshot(20.49)["pulses"] == 1
    monitor.step(20.5, 0.2, 0.1)
    monitor.step(21, 0.2, 0.1)
    assert monitor.reading is baseline
    monitor.step(21.5, 0.2, 0.1)
    assert monitor.reading is not baseline
    assert monitor.reading is not None and monitor.reading.count == 2


def test_manual_stimulation_mode_change_and_missing_baseline():
    monitor = NeuromuscularMonitor()
    monitor.establish_baseline(0.4)
    monitor.set_repeat(0, 0)
    monitor.set_mode("single", 0)
    monitor.step(5, 0.4, 1)
    assert monitor.reading is None
    monitor.measure(5)
    monitor.step(5, 0.4, 1)
    assert monitor.reading is not None
    assert monitor.reading.t1 is None
    assert monitor.reading.responses == (0.4,)
    with pytest.raises(ValueError, match="10 seconds"):
        monitor.measure(14.9)
    monitor.measure(15)
    with pytest.raises(ValueError, match="finish"):
        monitor.set_mode("tof", 15)
    monitor.step(15, 1, 1)
    monitor.set_mode("tof", 15)
    monitor.set_repeat(20, 15)
    monitor.step(24.9, 1, 1)
    assert monitor.reading is None
    monitor.step(25, 1, 1)
    assert not monitor.snapshot(25)["measuring"]
    monitor.step(35, 1, 1)
    assert monitor.snapshot(35)["measuring"]


def test_ptc_mode_timing_and_lockout(engine_factory, advance_time):
    """PTC runs 10 s after a zero TOF count, reports intermediate counts in deep block, and enforces 60 s lockout."""
    nmb = NeuromuscularMonitor()
    nmb.set_repeat(0, 0.0)
    nmb.measure(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        nmb.step(t, 0.0, 0.0, deep_block_ratio=2.0)
    nmb.set_mode("ptc", 10.0)
    nmb.measure(10.0)
    nmb.step(10.0, 0.0, 0.0, deep_block_ratio=2.0)
    nmb.step(12.0, 0.0, 0.0, deep_block_ratio=2.0)
    assert nmb.reading is not None
    assert nmb.reading.mode == "ptc"
    assert 0 < nmb.reading.count < 15
    nmb.set_mode("tof", 25.0)
    with pytest.raises(ValueError, match="60"):
        nmb.measure(25.0)
    nmb.measure(70.0)

    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    engine.give_drug_bolus("rocuronium", 35.0)
    advance_time(engine, 120.0, dt=2.0, monitors=False)
    engine.nmb.set_mode("ptc", engine.state.time)
    advance_time(engine, 65.0, dt=1.0)
    reading = engine.nmb.reading
    assert reading is not None
    assert reading.mode == "ptc"
    assert 0 < reading.count < 15


@pytest.mark.invariant
def test_ptc_count_decreases_monotonically_with_deeper_block_and_lower_scale():
    """Higher deep_block_ratio or lower ptc_scale monotonically reduces the reported PTC count."""
    ptc_vals = []
    for dbr, scale in ((1.0, 1.0), (1.5, 1.0), (2.2, 1.0), (2.2, 0.5), (3.5, 0.5)):
        nm = NeuromuscularMonitor()
        nm.set_mode("ptc", 0.0)
        nm.set_repeat(0, 0.0)
        nm.measure(0.0)
        nm.step(0.0, t1=0.0, ratio=0.0, deep_block_ratio=dbr, ptc_scale=scale)
        nm.step(2.5, t1=0.0, ratio=0.0, deep_block_ratio=dbr, ptc_scale=scale)
        assert nm.reading is not None
        ptc_vals.append(nm.reading.count)
    assert ptc_vals == sorted(ptc_vals, reverse=True)
    assert ptc_vals[0] > ptc_vals[-1] == 0


def test_ptc_reports_zero_under_succinylcholine_with_subthreshold_residual_rocuronium(engine_factory, advance_time):
    """Depolarizing succinylcholine block with low residual rocuronium (roc T1 >= 5%) does not
    produce false non-zero PTC counts from rocuronium deep_block_ratio."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    # Seed tiny residual rocuronium (below 95% block) and paralyze with succinylcholine.
    eng.give_drug_bolus("roc", 5.0)
    advance_time(eng, 60.0, dt=2.0, monitors=False)
    eng.give_drug_bolus("succinylcholine", 100.0)
    advance_time(eng, 45.0, dt=1.0, monitors=False)
    eng.nmb.set_mode("ptc", eng.state.time)
    advance_time(eng, 65.0, dt=0.5)
    assert eng.nmb.reading is not None
    assert eng.nmb.reading.mode == "ptc"
    assert eng.nmb.reading.count == 0


def test_paralyzed_last_seizure_keeps_low_bis_emg_and_dantrolene_lowers_emg(advance_time):
    """Neuromuscular blockade suppresses LAST seizure EMG elevation and preserves 100% BIS SQI;
    dantrolene lowers BIS EMG via peripheral twitch depression (verified through WebSession)."""
    from anasim.web import WebSession

    def _emg_sqi(session: WebSession) -> tuple[float, float]:
        vitals = session.snapshot()["vitals"]
        return float(vitals["bis_emg"]), float(vitals["bis_sqi"])

    unparalyzed = WebSession({"mode": "awake"})
    unparalyzed.engine.start()
    unparalyzed.engine.trigger_last_crisis("bupivacaine", 120.0)
    advance_time(unparalyzed.engine, 20.0, dt=0.5)
    assert unparalyzed.engine.toxicity.seizure_activity > 0.3
    emg_unpar, sqi_unpar = _emg_sqi(unparalyzed)
    assert emg_unpar > 45.0 and sqi_unpar < 95.0

    paralyzed = WebSession({"mode": "awake"})
    paralyzed.engine.start()
    paralyzed.engine.set_airway_mode("ETT")
    paralyzed.engine.set_vent_power(True)
    paralyzed.engine.give_drug_bolus("roc", 100.0)
    advance_time(paralyzed.engine, 90.0, dt=1.0)
    paralyzed.engine.trigger_last_crisis("bupivacaine", 120.0)
    advance_time(paralyzed.engine, 20.0, dt=0.5)
    assert paralyzed.engine.toxicity.seizure_activity > 0.3
    emg_par, sqi_par = _emg_sqi(paralyzed)
    assert emg_par <= 27.0
    assert emg_par < emg_unpar - 20.0
    assert sqi_par == pytest.approx(100.0, abs=0.05)

    dantrolene = WebSession({"mode": "awake"})
    dantrolene.engine.start()
    advance_time(dantrolene.engine, 2.0, dt=0.5)
    emg_pre, _ = _emg_sqi(dantrolene)
    dantrolene.engine.give_drug_bolus("dantrolene", 2.5 * dantrolene.engine.patient.weight)
    advance_time(dantrolene.engine, 120.0, dt=1.0)
    emg_post, _ = _emg_sqi(dantrolene)
    assert emg_post < emg_pre - 5.0


@pytest.mark.invariant
def test_monitor_subsystems_nonfinite_guards_and_light_mode_parity(engine_factory, advance_time):
    """NIBP, capnograph, arterial renderer, and SpO2 light mode reject/sanitize non-finite inputs
    and preserve breath_index and multi-beat pulse rate accuracy."""
    from anasim.monitors.arterial import (
        ArterialWaveformConfig,
        ArterialWaveformRenderer,
    )
    from anasim.monitors.capno import Capnograph, EtCO2Readout, step_capno_batch
    from anasim.monitors.nibp import NIBPMonitor

    with pytest.raises(ValueError):
        ArterialWaveformConfig(compliance_pressure_ref_mmhg=0.0)

    nibp = NIBPMonitor()
    nibp.trigger()
    nibp.step(1.0, math.nan, 75.0, true_sys=95.0, true_dia=65.0, rhythm_type=RhythmType.SINUS)
    nibp.step(25.0, 26.0, 75.0, true_sys=95.0, true_dia=65.0, rhythm_type=RhythmType.SINUS)
    assert not nibp.measurement_failed and nibp.latest_reading is not None
    assert nibp.latest_reading.timestamp is not None and math.isfinite(nibp.latest_reading.timestamp)

    cap, ro = Capnograph(0.15), EtCO2Readout()
    waves = step_capno_batch(
        cap, ro,
        [(math.nan, 0.1, 0.0, 0.0, 0.0), (0.5, 0.4, 0.0, 0.0, 0.0), (0.5, -0.4, 0.0, 0.0, 0.0)],
        dt=1.0, substeps=2, port_share=1.0, end_tidal=38.0,
    )
    assert len(waves) == 2 and all(math.isfinite(w) for w in waves)

    spo2_l = SpO2Monitor()
    spo2_l.step_light(1.0, True, 2, 0.25, 0.5, 1.0, 98.0, 0.8, 1.0)
    assert spo2_l.pulse_rate == pytest.approx(120.0, abs=1.0)
    spo2_l.step_light(1.0, True, 2, 0.25, 0.5, 1.0, math.nan, 0.8, 1.0)
    assert spo2_l.display_saturation is None or math.isfinite(spo2_l.display_saturation)
    assert math.isfinite(spo2_l.step_light(1.0, True, 1, 0.5, 0.5, 1.0, 98.0, 1.5, 1.0))
    spo2_r = SpO2Monitor()
    spo2_r.step_raw(0.01, True, True, 0.0, 0.8, 1.0, 98.0, 0.06, 1.0)
    assert len(spo2_r._pulse_times) == 0

    sync_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=46), start=True)
    advance_time(sync_eng, 12.0, dt=0.5, monitors=False)
    sync_eng.step(0.1)
    assert sync_eng.capno.breath_index == sync_eng.etco2_readout._last_breath_index
    assert sync_eng.state.display_etco2 > 30.0
    assert ArterialWaveformRenderer(40.0).seed(sync_eng.cardiac_cycle.current, math.nan, 70.0).pressure == 0.0


@pytest.mark.invariant
def test_capno_batch_gas_expiry_parity_subpicosecond_exhale_and_esophageal_resync(engine_factory, advance_time):
    """step_capno_batch matches single-step gas timeout expiry, active sub-picosecond exhalation
    slices do not flip exhaling, and light-to-full resync preserves esophageal EtCO2."""
    from anasim.monitors.capno import Capnograph, EtCO2Readout, step_capno_batch

    c_ref, r_ref = Capnograph(0.15), EtCO2Readout()
    c_bat, r_bat = Capnograph(0.15), EtCO2Readout()
    gases = (80.0, 1.0, 0.0, 0.5)
    for dt_s, dv in ((1.0, 0.5), (1.0, -0.5), (0.5, 0.0), (13.5, 0.0)):
        v = c_ref.step(dt_s, dv, 40.0, 0.0)
        r_ref.update(
            dt_s, c_ref.exhaling, v, inhaled_l=c_ref._inhaled,
            dead_space_l=c_ref.dead_space, breath_index=c_ref.breath_index, et_gases=gases,
        )
        step_capno_batch(
            c_bat, r_bat, [(dt_s, dv, 0.0, 0.0, 0.0)], dt=dt_s, substeps=1,
            end_tidal=40.0, obstruction=0.0, port_share=1.0, et_gases=gases,
        )
    for dt_s, dv in ((1.0, 0.0), (1.0, 0.5)):
        v = c_ref.step(dt_s, dv, 40.0, 0.0)
        r_ref.update(
            dt_s, c_ref.exhaling, v, inhaled_l=c_ref._inhaled,
            dead_space_l=c_ref.dead_space, breath_index=c_ref.breath_index, et_gases=gases,
        )
    step_capno_batch(
        c_bat, r_bat, [(1.0, 0.0, 0.0, 0.0, 0.0), (1.0, 0.5, 0.0, 0.0, 0.0)],
        dt=2.0, substeps=2, end_tidal=40.0, obstruction=0.0, port_share=1.0, et_gases=gases,
    )
    assert r_bat._gas_age_s == pytest.approx(r_ref._gas_age_s, abs=1e-9)
    assert r_bat.gas_valid is False and r_ref.gas_valid is False

    # Sub-picosecond active exhalation slice (0.5 L/s over 1e-13 s) keeps exhaling True.
    c_sliver = Capnograph(0.15)
    c_sliver.step(1.0, 0.5, 40.0, 0.0)
    c_sliver.step(0.4, -0.2, 40.0, 0.0)
    assert c_sliver.exhaling is True
    c_sliver.step(1e-13, -5e-14, 40.0, 0.0)
    assert c_sliver.exhaling is True

    # Light-to-full monitor resync during esophageal intubation tracks continuous full-monitor EtCO2.
    eng_es = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=47), start=True)
    eng_ref = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=47), start=True)
    eng_es.set_esophageal_intubation(True)
    eng_ref.set_esophageal_intubation(True)
    advance_time(eng_es, 20.0, dt=0.5, monitors=False)
    advance_time(eng_ref, 20.0, dt=0.5, monitors=True)
    eng_es.step(0.5)
    eng_ref.step(0.5)
    assert eng_es.state.etco2_signal_valid is True
    assert eng_es.state.display_etco2 == pytest.approx(eng_ref.state.display_etco2, abs=0.3)

    # Light-vs-full parity for AFIB SpO2 PR (dt = 2.0 s) and active CPR capnography.
    af_l = engine_factory(config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=48), start=True)
    af_f = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=48), start=True)
    for eng in (af_l, af_f):
        eng.set_rhythm("AFIB")
    advance_time(af_l, 20.0, dt=2.0, monitors=False)
    advance_time(af_f, 20.0, dt=0.05, monitors=True)
    assert af_l.state.pulse_rate == pytest.approx(af_f.state.pulse_rate, abs=6.0)

    cpr_l = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=49), start=True)
    cpr_f = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=49), start=True)
    for eng in (cpr_l, cpr_f):
        eng.set_rhythm("VFIB")
        eng.set_chest_compressions(True)
    advance_time(cpr_l, 25.0, dt=0.5, monitors=False)
    advance_time(cpr_f, 25.0, dt=0.5, monitors=True)
    assert cpr_l.state.display_etco2 == pytest.approx(cpr_f.state.display_etco2, abs=1.0)
    assert abs(cpr_l.state.apnea_s - cpr_f.state.apnea_s) < 1.0


@pytest.mark.invariant
def test_tracked_dict_ior_spo2_delay_reset_and_light_resync_pulses(engine_factory, advance_time):
    """_TrackedDict |= marks dirty, MetHb stop during arrest resets SpO2 transit delay,
    and light-to-full monitor resync right after ROSC does not fabricate pulse history."""
    from anasim.monitors.alarms import _TrackedDict

    td = _TrackedDict({"a": 1})
    v0 = td._version
    td |= {"b": 2}
    assert td._version > v0 and td["b"] == 2

    # Stopping MetHb during pulseless arrest flushes stale optical transit delay immediately.
    mh = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=57), start=True)
    mh.trigger_methemoglobinemia("benzocaine", severity=0.4)
    advance_time(mh, 110.0, dt=5.0, monitors=False)
    advance_time(mh, 10.0, dt=1.0, monitors=True)
    mh.set_rhythm("VFIB")
    advance_time(mh, 20.0, dt=0.5, monitors=True)
    assert not mh.state.spo2_signal_valid
    mh.stop_methemoglobinemia()
    assert all(v == pytest.approx(mh.state.sao2, abs=1.0) for v in mh.spo2_mon._transit)

    # Light-to-full resync right after ROSC does not fabricate 8 s of historical pulses.
    import copy

    rosc_f = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=58), start=True)
    rosc_f.set_rhythm("ASYSTOLE")
    advance_time(rosc_f, 15.0, dt=0.5, monitors=True)
    rosc_l = copy.deepcopy(rosc_f)
    rosc_f.set_rhythm("SINUS")
    rosc_l.set_rhythm("SINUS")
    advance_time(rosc_f, 0.5, dt=0.1, monitors=True)
    advance_time(rosc_l, 0.4, dt=0.1, monitors=False)
    rosc_l.step(0.1)
    assert len(rosc_l.spo2_mon._pulse_times) <= len(rosc_f.spo2_mon._pulse_times) + 2


@pytest.mark.invariant
def test_spo2_step_light_matches_step_delay_scale_fallback_and_rejects_bool_dt():
    """SpO2Monitor.step_light matches step() on delay_scale <= 0 and rejects bool dt."""
    from anasim.monitors.cardiac_cycle import CardiacCycleSample
    from anasim.monitors.spo2 import SpO2Monitor
    from anasim.physiology.arrhythmia import RhythmType

    full, light = SpO2Monitor(), SpO2Monitor()
    cyc = CardiacCycleSample(
        phase=0.0,
        beat_started=True,
        rr_interval_s=0.8,
        mean_rr_s=0.8,
        stroke_fraction=1.0,
        measured_hr=75.0,
        display_hr=75.0,
        organized=True,
        rhythm_type=RhythmType.SINUS,
        elapsed_s=0.0,
    )
    for _ in range(10):
        full.step(1.0, cyc, 98.0, 1.0)
        light.step_light(1.0, True, 1, 0.0, 0.8, 1.0, 98.0, 1.0, 1.0)
    for _ in range(15):
        full.step(1.0, cyc, 80.0, 1.0, delay_scale=0.0)
        light.step_light(1.0, True, 1, 0.0, 0.8, 1.0, 80.0, 1.0, 0.0)
    assert light.display_saturation == pytest.approx(full.display_saturation, abs=0.25)
    with pytest.raises(ValueError):
        light.step_light(True, True, 1, 0.0, 0.8, 1.0, 98.0, 1.0, 1.0)
