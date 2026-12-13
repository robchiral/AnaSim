"""Bedside monitor readouts: pulse rate, perfusion index, CVP waveform, ECG leads, and BIS indices."""

import math

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.monitors.bis_display import emg_power_db, signal_quality, suppression_ratio
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.monitors.cvp import cvp_pressure
from anasim.monitors.ecg import ECGMonitor
from anasim.monitors.spo2 import PERFUSION_INDEX_REF_PCT, SpO2Monitor


def _run_oximeter(monitor: SpO2Monitor, strokes: list[float], rr_s: float, perf: float = 1.0) -> None:
    """Feed beats of the given stroke fractions at a fixed R-R interval in 10 ms steps."""
    dt = 0.01
    per_beat = round(rr_s / dt)
    for stroke in strokes:
        for index in range(per_beat):
            monitor.step_raw(dt, True, index == 0, index * dt, rr_s, stroke, 98.0, perf, 1.0)


def test_pulse_rate_counts_perfusing_beats_and_shows_a_pulse_deficit():
    """Every perfusing beat counts; weak beats that barely eject are missed, as with pulsus deficit."""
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
    """V5 reshapes lead II amplitudes; ischemic ST depression is not lead-specific in the model."""
    def beat(lead: str, st_mv: float) -> tuple[float, float]:
        cycle = CardiacCycle(rng=np.random.default_rng(1))
        ecg = ECGMonitor(rng=np.random.default_rng(1))
        ecg.lead = lead
        peak = st = -math.inf
        sample = cycle.seed(60.0, RhythmType.SINUS)
        for _ in range(200):
            sample = cycle.step(0.005, 60.0, RhythmType.SINUS)
            value = ecg.step(0.005, sample, st_mv)
            if sample.elapsed_s < 0.03:
                peak = max(peak, value)
            if abs(sample.elapsed_s - 0.12) < 0.003:
                st = value
        return peak, st

    r_ii, st_ii = beat("II", 0.0)
    r_v5, st_v5 = beat("V5", 0.0)
    assert r_v5 > 1.3 * r_ii
    _, st_ii_dep = beat("II", 0.2)
    _, st_v5_dep = beat("V5", 0.2)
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
    assert signal_quality() == 100.0
    assert signal_quality(compressions=True) < 50.0
