import copy
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.monitors import step_cardiac_monitors
from anasim.core.state import SimulationConfig
from anasim.monitors.arterial import ArterialWaveformRenderer
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.monitors.ecg import ECGMonitor
from anasim.monitors.spo2 import SpO2Monitor


def _beats(rhythm: RhythmType, hr: float, failure: float = 0.0) -> list[np.ndarray]:
    """ECG from 300 ms before to 500 ms after each R peak, in 1 ms samples."""
    dt = 0.001
    cycle = CardiacCycle(np.random.default_rng(6))
    ecg = ECGMonitor(rng=np.random.default_rng(7))
    sample = cycle.seed(hr, rhythm)
    voltages, peaks = [], []
    for index in range(max(4000, round(8 * 60.0 / hr / dt))):
        if index:
            sample = cycle.step(dt, hr, rhythm, failure)
        if sample.beat_started:
            peaks.append(index)
        voltages.append(ecg.step(dt, sample, conduction_failure=failure))
    trace = np.array(voltages)
    return [trace[peak - 300:peak + 500] for peak in peaks[1:-1] if peak + 500 <= len(trace)]


def _r_wave_width_ms(rhythm: RhythmType, hr: float, failure: float = 0.0) -> float:
    """Mean R-wave width at half height."""
    windows = [beat[200:400] for beat in _beats(rhythm, hr, failure)]
    return float(np.mean([np.count_nonzero(window > 0.5 * window.max()) for window in windows]))


def test_qrs_width_is_rate_independent_and_wide_in_vt():
    """QRS duration does not scale with R-R; monomorphic VT is wide (QRS > 120 ms)."""
    narrow = [
        _r_wave_width_ms(rhythm, hr)
        for rhythm, hr in (
            (RhythmType.SINUS_BRADY, 45.0),
            (RhythmType.SINUS, 120.0),
            (RhythmType.AFIB, 110.0),
            (RhythmType.SVT, 160.0),
        )
    ]
    assert max(narrow) - min(narrow) < 3.0
    assert _r_wave_width_ms(RhythmType.VTACH, 180.0) > 2.0 * max(narrow)


def test_ischemic_conduction_failure_removes_p_waves_then_widens_qrs():
    """Junctional escape loses the P wave; idioventricular escape widens the QRS and inverts the T wave."""
    sinus, junctional, idioventricular = (
        np.mean(_beats(RhythmType.SINUS, 40.0, failure), axis=0) for failure in (0.0, 0.5, 0.8)
    )
    p_peak = 300 - 165
    assert sinus[p_peak] > 0.06 and abs(junctional[p_peak]) < 0.01
    narrow = _r_wave_width_ms(RhythmType.SINUS, 40.0)
    assert abs(_r_wave_width_ms(RhythmType.SINUS, 40.0, 0.5) - narrow) < 1.0
    assert _r_wave_width_ms(RhythmType.SINUS, 40.0, 0.8) > 1.8 * narrow
    t_region = slice(300 + 150, 800)
    assert sinus[t_region].max() > 0.1
    assert idioventricular[t_region].min() < -0.1 and idioventricular[t_region].max() < 0.05


def test_pulse_oximeter_requires_perfusion_and_an_organized_pulse():
    cycle = CardiacCycle(np.random.default_rng(2))
    sample = cycle.seed(60.0, RhythmType.SINUS)
    spo2 = SpO2Monitor()
    spo2.step(0.1, sample, 98.0, 1.0)

    # Without a usable signal (including NaN perfusion), the pleth is flat and saturation holds its last reading.
    for rhythm, perfusion in ((RhythmType.SINUS, 0.0), (RhythmType.SINUS, float("nan")), (RhythmType.VFIB, 1.0)):
        sample = cycle.seed(60.0, rhythm)
        pleth, saturation = spo2.step(10.0, sample, 50.0, perfusion)
        assert not spo2.signal_valid
        assert pleth == 0.0
        assert saturation == 98.0

    # Multi-beat confirmation prevents single-sample reacquisition, first beat waits for peripheral_delay_s,
    # then tracks finger transit.
    sample = cycle.seed(60.0, RhythmType.SINUS)
    pleth_0, saturation = spo2.step(0.01, sample, 50.0, 1.0)
    assert pleth_0 == 0.0 and not spo2.signal_valid
    for _ in range(30):
        sample = cycle.step(0.1, 60.0, RhythmType.SINUS)
        _, saturation = spo2.step(0.1, sample, 50.0, 1.0)
    assert spo2.signal_valid
    for _ in range(150):
        sample = cycle.step(0.1, 60.0, RhythmType.SINUS)
        _, saturation = spo2.step(0.1, sample, 50.0, 1.0)
    assert 50.0 < saturation < 95.0


def test_shared_cycle_orders_qrs_art_and_pleth():
    cycle = CardiacCycle(np.random.default_rng(4))
    renderer = ArterialWaveformRenderer(age=40)
    ecg = ECGMonitor(rng=np.random.default_rng(5))
    spo2 = SpO2Monitor()
    sample = cycle.seed(60.0, RhythmType.SINUS)

    ecg_values = []
    art_values = []
    pleth_values = []
    for index in range(100):
        if index > 0:
            sample = cycle.step(0.01, 60.0, RhythmType.SINUS)
        ecg_values.append(ecg.step(0.01, sample))
        art_values.append(renderer.step(sample, 90.0, 70.0).pressure)
        pleth_values.append(spo2.step(0.01, sample, 98.0, 1.0)[0])

    assert int(np.argmax(ecg_values)) < int(np.argmax(art_values))
    assert int(np.argmax(art_values)) < int(np.argmax(pleth_values))


def test_ischemic_st_depression_is_horizontal_from_the_j_point_into_the_t_wave():
    """The QRS is unchanged, the segment is flat, and it returns to baseline through the T wave."""
    for rhythm, hr in ((RhythmType.SINUS, 60), (RhythmType.SVT, 160), (RhythmType.VTACH, 180)):
        cycle = CardiacCycle(np.random.default_rng(1))
        normal = ECGMonitor(np.random.default_rng(2))
        ischemic = ECGMonitor(np.random.default_rng(2))
        sample = cycle.seed(hr, rhythm)
        depression = {}
        for index in range(round(60000 / hr)):
            if index:
                sample = cycle.step(0.001, hr, rhythm)
            depression[index] = normal.step(0.001, sample) - ischemic.step(0.001, sample, 0.2)
        if rhythm == RhythmType.VTACH:
            assert not any(depression.values())
            continue
        assert not any(depression[ms] for ms in range(40))
        assert all(0.19 < depression[ms] < 0.201 for ms in range(60, 101))
        if rhythm == RhythmType.SINUS:
            # Still depressed at the T peak (248 ms at 60/min); baseline after the T wave.
            assert depression[248] > 0.08
            assert not any(depression[ms] for ms in range(380, 1000))


@pytest.mark.invariant
def test_batched_monitor_updates_preserve_waveforms_readings_and_noise(engine_factory):
    """Long physiology steps must publish the same monitor samples as 100 Hz updates."""
    reference, batched = [
        engine_factory(config=SimulationConfig(mode="awake", rng_seed=7)) for _ in range(2)
    ]
    fields = ("ecg_voltage", "pleth_voltage", "art_pressure", "art_sbp", "art_dbp", "art_map",
              "sbp", "dbp", "spo2", "spo2_signal_valid")
    for rhythm, hr, saturation, output in (
        (RhythmType.SINUS, 75.0, 98.0, 5.0),
        (RhythmType.AFIB, 110.0, 85.0, 3.0),
        (RhythmType.SVT, 160.0, 93.0, 2.0),
        (RhythmType.VTACH, 180.0, 90.0, 1.0),
        (RhythmType.VFIB, 0.0, 60.0, 0.0),
        (RhythmType.ASYSTOLE, 0.0, 50.0, 0.0),
        (RhythmType.SINUS_BRADY, 45.0, 99.0, 4.0),
    ):
        hemo = replace(reference.hemo.state, rhythm_type=rhythm, hr=hr, co=output)
        for engine in (reference, batched):
            engine.hemo.coronary.ischemia = 0.5
        for _ in range(5):
            waves = [step_cardiac_monitors(reference, 0.01, hemo, saturation)[1][0] for _ in range(100)]
            assert step_cardiac_monitors(batched, 1.0, hemo, saturation)[1] == waves
            assert tuple(getattr(batched.state, name) for name in fields) == tuple(
                getattr(reference.state, name) for name in fields
            )
        assert batched.ecg.rng.bit_generator.state == reference.ecg.rng.bit_generator.state
        assert batched.cardiac_cycle.rng.bit_generator.state == reference.cardiac_cycle.rng.bit_generator.state


@pytest.mark.invariant
def test_pulse_oximeter_blanks_on_dropout_and_reacquires_without_clearing_alarm(
    engine_factory, advance_time,
):
    """SpO2 dropout invalidates the reading without clearing the low-SpO2 alarm, requires
    multi-beat confirmation to reacquire, and tracks current SaO2 after finger transit."""
    for dt in (0.5, 0.05):
        engine = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
        engine.set_rhythm("VFIB")
        advance_time(engine, 10.0, dt=dt)
        assert not engine.state.spo2_signal_valid
        assert engine.state.alarms["SpO2"]["low"]

        engine.resp.gas_transport.oxygen[1] *= 0.82
        engine.set_rhythm("SINUS")
        # Single brief sample does not latch a valid pulse oximeter reading.
        advance_time(engine, dt, dt=dt)
        assert not engine.state.spo2_signal_valid
        assert engine.state.alarms["SpO2"]["low"]
        # Reacquires after multi-beat confirmation (~2-3 s) without clearing low-SpO2 alarm.
        for _ in range(round(3.0 / dt)):
            advance_time(engine, dt, dt=dt)
            assert engine.state.alarms["SpO2"]["low"]
        assert engine.state.spo2_signal_valid
        assert engine.state.display_spo2 < 90.0
        assert engine.state.display_spo2 == pytest.approx(engine.state.sao2, abs=4.0)


def test_chest_compressions_add_110_per_minute_ecg_artifact_during_sinus_rhythm(engine_factory):
    """Chest compressions during perfusing sinus rhythm generate 110 /min ECG compression artifact."""
    cpr_only = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    no_cpr = copy.deepcopy(cpr_only)
    cpr_only.set_chest_compressions(True)
    for _ in range(6):
        cpr_only.step(0.5)
        no_cpr.step(0.5)
    diffs = [
        a.ecg_voltage - b.ecg_voltage
        for a, b in zip(list(cpr_only.output_buffer)[-300:], list(no_cpr.output_buffer)[-300:], strict=True)
    ]
    peaks = [
        i * 0.01
        for i in range(1, len(diffs) - 1)
        if diffs[i] > 0.15 and diffs[i] > diffs[i - 1] and diffs[i] >= diffs[i + 1]
    ]
    periods = [b - a for a, b in pairwise(peaks)]
    assert len(periods) >= 4
    for period in periods:
        assert period == pytest.approx(60.0 / 110.0, abs=0.02)


def test_display_hr_window_decay_and_rhythm_switch_flush(awake_engine, advance_time):
    """CardiacCycle decays display_hr during pauses and engine.set_rhythm flushes stale intervals."""
    cycle = CardiacCycle(np.random.default_rng(1))
    for _ in range(300):
        sample = cycle.step(0.01, 80.0, RhythmType.SINUS)
    assert sample.display_hr == pytest.approx(80.0, abs=1.0)
    for _ in range(900):
        sample = cycle.step(0.01, 12.0, RhythmType.SINUS_BRADY)
    assert sample.display_hr < 20.0

    advance_time(awake_engine, 8.0, dt=0.5)
    awake_engine.set_rhythm("SVT")
    awake_engine.step(0.5)
    assert awake_engine.state.display_hr > 130.0


def test_spo2_latches_perfusion_at_beat_upstroke():
    """SpO2Monitor latches peripheral perfusion at each beat upstroke."""
    low_start, high_start = SpO2Monitor(), SpO2Monitor()
    c_low, c_high = CardiacCycle(np.random.default_rng(1)), CardiacCycle(np.random.default_rng(1))
    low_start.step(0.01, c_low.seed(60.0, RhythmType.SINUS), 98.0, 0.20)
    high_start.step(0.01, c_high.seed(60.0, RhythmType.SINUS), 98.0, 1.00)
    # Hold initial perfusion through the peripheral transit delay (~0.18 s) so beat #1 latches at upstroke.
    low_beat, high_beat = [], []
    for _ in range(20):
        low_beat.append(low_start.step(0.01, c_low.step(0.01, 60.0, RhythmType.SINUS), 98.0, 0.20)[0])
        high_beat.append(high_start.step(0.01, c_high.step(0.01, 60.0, RhythmType.SINUS), 98.0, 1.00)[0])
    # Raising perfusion mid-beat preserves the current beat's latched pleth amplitude.
    for _ in range(50):
        low_beat.append(low_start.step(0.01, c_low.step(0.01, 60.0, RhythmType.SINUS), 98.0, 1.00)[0])
        high_beat.append(high_start.step(0.01, c_high.step(0.01, 60.0, RhythmType.SINUS), 98.0, 1.00)[0])
    assert max(low_beat) == pytest.approx(0.20 * max(high_beat), rel=1e-6)
    # The next beat latches the updated perfusion at its upstroke.
    next_low, next_high = [], []
    for _ in range(100):
        next_low.append(low_start.step(0.01, c_low.step(0.01, 60.0, RhythmType.SINUS), 98.0, 1.00)[0])
        next_high.append(high_start.step(0.01, c_high.step(0.01, 60.0, RhythmType.SINUS), 98.0, 1.00)[0])
    assert max(next_low) == pytest.approx(max(next_high), rel=1e-6)


@pytest.mark.parametrize(
    ("case", "start_hr", "start_rhythm", "warmup_steps", "target_hr", "target_rhythm", "paced", "hr_bounds"),
    [
        ("agonal_recovery", 1.0, RhythmType.SINUS_BRADY, 1000, 80.0, RhythmType.SINUS, False, (70.0, 90.0)),
        ("pacing_capture_onset", 15.0, RhythmType.SINUS_BRADY, 150, 70.0, RhythmType.SINUS_BRADY, True, (50.0, 95.0)),
        ("zero_hr_flatline", 70.0, RhythmType.SINUS, 0, 0.0, RhythmType.SINUS, False, None),
    ],
)
def test_cardiac_cycle_rate_transitions(
    case, start_hr, start_rhythm, warmup_steps, target_hr, target_rhythm, paced, hr_bounds,
):
    """CardiacCycle rescales pending R-R intervals smoothly across agonal recovery and pacing
    capture onset, and flatlines ECG without stale QRS when hr drops to zero."""
    cycle = CardiacCycle(np.random.default_rng(7 if paced else 1))
    sample = cycle.seed(start_hr, start_rhythm)
    if case == "zero_hr_flatline":
        ecg = ECGMonitor(np.random.default_rng(1))
        ecg.step(0.01, sample)
        s_zero = cycle.step(0.01, target_hr, target_rhythm)
        assert not s_zero.organized
        assert max(abs(ecg.step(0.01, s_zero)) for _ in range(50)) <= 0.02
        return

    for _ in range(warmup_steps):
        cycle.step(0.01, start_hr, start_rhythm)
    max_hr = 0.0
    last_hr = 0.0
    for _ in range(300):
        sample = cycle.step(0.01, target_hr, target_rhythm, paced_capture=paced)
        last_hr = sample.display_hr
        max_hr = max(max_hr, last_hr)
    lo, hi = hr_bounds
    assert lo <= last_hr <= hi
    if paced:
        assert lo < max_hr < hi


@pytest.mark.invariant
def test_cardiac_cycle_subthreshold_hr_stays_disorganized_and_recovers():
    """HR in (0, 1e-3) stays disorganized without _restart() thrashing or phantom beats, then recovers cleanly."""
    for pre_seed in (False, True):
        cycle = CardiacCycle(np.random.default_rng(11))
        if pre_seed:
            cycle.seed(70.0, RhythmType.SINUS)
        for _ in range(50):
            sample = cycle.step(0.01, 5e-4, RhythmType.SINUS)
            assert not sample.organized
            assert not sample.beat_started
            assert sample.measured_hr == 0.0
            assert sample.display_hr == 0.0
            assert cycle._last_beat_events == []
        recovered = cycle.step(0.01, 60.0, RhythmType.SINUS)
        assert recovered.organized
        assert recovered.beat_started
        assert recovered.measured_hr == pytest.approx(60.0)


def test_spo2_cpr_invalidation_and_cold_vasoconstriction_dropout(engine_factory, advance_time):
    """CPR invalidates numeric SpO2, and 30 C hypothermia plus phenylephrine drops pleth."""
    cpr = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    cpr.set_rhythm("VFIB")
    cpr.set_chest_compressions(True)
    advance_time(cpr, 15.0, dt=0.5)
    assert not cpr.state.spo2_signal_valid
    assert cpr.state.spo2 == 0.0

    cold_vaso = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True, baseline_temp=30.0,
    )
    advance_time(cold_vaso, 5.0, dt=0.5)
    assert cold_vaso.state.spo2_signal_valid
    cold_vaso.give_drug_bolus("phenyl", 1000.0)
    advance_time(cold_vaso, 40.0, dt=1.0, monitors=False)
    advance_time(cold_vaso, 5.0, dt=0.5, monitors=True)
    assert not cold_vaso.state.spo2_signal_valid


@pytest.mark.clinical
def test_vasoconstriction_lengthens_spo2_transit_macleod_2005(engine_factory, advance_time):
    """Vasoconstriction lengthens lung-to-finger SpO2 transit delay (mild-hypothermia finger
    vasoconstriction in MacLeod 2005, extended here to phenylephrine), verified both on
    SpO2Monitor directly and end-to-end in SimulationEngine under phenylephrine vasoconstriction."""
    fast_mon, slow_mon = SpO2Monitor(), SpO2Monitor()
    c_fast, c_slow = CardiacCycle(np.random.default_rng(2)), CardiacCycle(np.random.default_rng(2))
    fast_mon.step(0.1, c_fast.seed(70.0, RhythmType.SINUS), 98.0, 1.0, delay_scale=1.0)
    slow_mon.step(0.1, c_slow.seed(70.0, RhythmType.SINUS), 98.0, 0.4, delay_scale=4.0)
    for _ in range(150):
        sf = c_fast.step(0.1, 70.0, RhythmType.SINUS)
        ss = c_slow.step(0.1, 70.0, RhythmType.SINUS)
        _, v_fast = fast_mon.step(0.1, sf, 75.0, 1.0, delay_scale=1.0)
        _, v_slow = slow_mon.step(0.1, ss, 75.0, 0.4, delay_scale=4.0)
    assert v_fast < v_slow - 6.0

    # Engine-level wiring: phenylephrine vasoconstriction delays display_spo2 drop after SaO2 fall.
    ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=True)
    vaso = copy.deepcopy(ctrl)
    vaso.set_drug_rate("phenyl", 200.0)
    advance_time(ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(vaso, 60.0, dt=1.0, monitors=False)
    advance_time(ctrl, 5.0, dt=0.5, monitors=True)
    advance_time(vaso, 5.0, dt=0.5, monitors=True)
    for eng in (ctrl, vaso):
        eng.resp.gas_transport.oxygen[1] *= 0.80
    advance_time(ctrl, 12.0, dt=0.5, monitors=True)
    advance_time(vaso, 12.0, dt=0.5, monitors=True)
    assert ctrl.state.spo2_signal_valid and vaso.state.spo2_signal_valid
    assert ctrl.state.display_spo2 < vaso.state.display_spo2 - 1.5


def test_hyperkalemia_ecg_keeps_upright_t_prolongs_pr_and_improves_with_calcium(engine_factory, advance_time):
    """Severe hyperkalemia widens QRS and prolongs PR without inverting the T wave;
    IV calcium lowers effective potassium rather than spiking T waves."""
    def sample_beat(potassium: float, hyperk_block: float) -> np.ndarray:
        cycle = CardiacCycle(np.random.default_rng(3))
        ecg = ECGMonitor(np.random.default_rng(4))
        s = cycle.seed(60.0, RhythmType.SINUS)
        trace = []
        for idx in range(1000):
            if idx:
                s = cycle.step(0.001, 60.0, RhythmType.SINUS)
            trace.append(ecg.step(0.001, s, potassium=potassium, hyperkalemia_block=hyperk_block))
        return np.array(trace)

    normal = sample_beat(4.0, 0.0)
    mild_k = sample_beat(6.8, 0.20)
    severe_k = sample_beat(8.5, 0.77)
    t_window = slice(180, 500)
    assert severe_k[t_window].max() > 0.30
    assert severe_k[t_window].min() > -0.15
    qrs_width_norm = int(np.sum(normal[:120] > 0.5 * normal[:120].max()))
    qrs_width_severe = int(np.sum(severe_k[:120] > 0.5 * severe_k[:120].max()))
    assert qrs_width_severe > 1.5 * qrs_width_norm
    p_norm_idx = int(np.argmax(normal[700:920]))
    p_mild_idx = int(np.argmax(mild_k[700:920]))
    assert p_mild_idx < p_norm_idx - 25

    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    eng.hemo.fluids.amounts["potassium"] = 7.8 * eng.hemo.fluids.ecf_l
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    eff_before = eng.hemo.effective_potassium
    eng.give_calcium_chloride(1000.0)
    advance_time(eng, 90.0, dt=1.0, monitors=False)
    assert eng.hemo.effective_potassium < eff_before - 0.5


@pytest.mark.clinical
def test_hypokalemia_and_hypocalcemia_ecg_morphology():
    """Hypokalemia (K < 3.5 mEq/L) flattens T waves, depresses ST, and adds an upright U wave
    (Surawicz 1957, 1967); hypocalcemia (iCa < 1.10 mmol/L) delays T-peak timing via isoelectric
    ST prolongation without widening the T wave (Surawicz 1967, calibrated within citrate-apheresis
    human QTc excursions in Laspina 2002); normal electrolytes stay invariant."""
    def sample_beat(*, potassium: float = 4.0, ionized_calcium: float = 1.18) -> np.ndarray:
        cycle = CardiacCycle(np.random.default_rng(11))
        ecg = ECGMonitor(np.random.default_rng(12))
        s = cycle.seed(60.0, RhythmType.SINUS)
        out = []
        for idx in range(1000):
            if idx:
                s = cycle.step(0.001, 60.0, RhythmType.SINUS)
            out.append(ecg.step(0.001, s, potassium=potassium, ionized_calcium=ionized_calcium))
        return np.array(out)

    normal = sample_beat(potassium=4.0, ionized_calcium=1.18)
    edge_norm = sample_beat(potassium=3.5, ionized_calcium=1.10)
    np.testing.assert_allclose(normal, edge_norm, atol=1e-12)

    hypok = sample_beat(potassium=2.4, ionized_calcium=1.18)
    # ST depression (80-120 ms), flattened T wave (~248 ms), and upright post-T U wave (~410-520 ms).
    assert float(np.mean(hypok[80:120])) < float(np.mean(normal[80:120])) - 0.03
    assert hypok[220:300].max() < normal[220:300].max() - 0.05
    assert hypok[400:540].max() > normal[400:540].max() + 0.04

    hypoca = sample_beat(potassium=4.0, ionized_calcium=0.70)
    t_idx_norm = 180 + int(np.argmax(normal[180:520]))
    t_idx_ca = 180 + int(np.argmax(hypoca[180:520]))
    assert t_idx_ca > t_idx_norm + 25
    assert hypoca[180:520].max() == pytest.approx(normal[180:520].max(), abs=0.02)
    t_width_norm = int(np.sum(normal[180:520] > 0.5 * normal[180:520].max()))
    t_width_ca = int(np.sum(hypoca[180:520] > 0.5 * hypoca[180:520].max()))
    assert abs(t_width_ca - t_width_norm) <= 4


@pytest.mark.invariant
def test_spo2_erlang_dt_invariance():
    """SpO2Monitor 4-stage Erlang transition is invariant to step size."""
    fine, coarse = SpO2Monitor(), SpO2Monitor()
    fine.step_raw(0.01, True, True, 0.0, 0.8, 1.0, 98.0, 1.0, 1.0)
    coarse.step_raw(0.01, True, True, 0.0, 0.8, 1.0, 98.0, 1.0, 1.0)
    for _ in range(2000):
        fine.step_raw(0.01, True, False, 0.4, 0.8, 1.0, 75.0, 1.0, 1.0)
    for _ in range(10):
        coarse.step_raw(2.0, True, False, 0.4, 0.8, 1.0, 75.0, 1.0, 1.0)
    assert fine._transit is not None and coarse._transit is not None
    assert fine._transit[3] == pytest.approx(coarse._transit[3], abs=1e-9)
    assert fine.display_saturation is not None and coarse.display_saturation is not None
    assert fine.display_saturation == pytest.approx(coarse.display_saturation, abs=0.15)


@pytest.mark.invariant
def test_ecg_vulnerable_window_invalidates_on_kwargs_and_matches_afib_uncached():
    """ECGMonitor.vulnerable_for_state matches T-wave vulnerability without waveform stepping,
    invalidates cached windows when electrolyte/pacing kwargs change, and agrees between cached
    and uncached paths across irregular AFib beats."""
    c_sinus = CardiacCycle(np.random.default_rng(5))
    ecg_sinus = ECGMonitor(np.random.default_rng(6))
    s0 = c_sinus.seed(60.0, RhythmType.SINUS)
    vuln_hits = 0
    for _ in range(1000):
        s0 = c_sinus.step(0.001, 60.0, RhythmType.SINUS)
        if ecg_sinus.vulnerable_for_state(s0):
            vuln_hits += 1
    assert 35 <= vuln_hits <= 130

    ecg_cached = ECGMonitor(np.random.default_rng(11))
    ecg_uncached = ECGMonitor(np.random.default_rng(12))
    cycle = CardiacCycle(np.random.default_rng(13))
    hypoca_diffs = 0
    for _ in range(100):
        s = cycle.step(0.01, 75.0, RhythmType.SINUS)
        ecg_cached.step(0.01, s)
        if ecg_cached.vulnerable_for_state(s, ionized_calcium=1.2) != ecg_cached.vulnerable_for_state(
            s, ionized_calcium=0.55,
        ):
            hypoca_diffs += 1
    assert hypoca_diffs > 0

    mismatches = 0
    for _ in range(1000):
        s = cycle.step(0.01, 110.0, RhythmType.AFIB)
        ecg_cached.step(0.01, s)
        if ecg_cached.vulnerable_for_state(s) != ecg_uncached.vulnerable_for_state(s):
            mismatches += 1
    assert mismatches == 0

    # Sudden mid-beat RR shrinkage keeps ECGMonitor.step and step_raw aligned with vulnerable_for_state.
    ecg_step = ECGMonitor(np.random.default_rng(14))
    ecg_raw = ECGMonitor(np.random.default_rng(15))
    ecg_ref = ECGMonitor(np.random.default_rng(16))
    cyc2 = CardiacCycle(np.random.default_rng(17))
    cyc2.seed(50.0, RhythmType.SINUS)
    for idx in range(200):
        hr = 50.0 if idx < 45 else 140.0
        s = cyc2.step(0.01, hr, RhythmType.SINUS)
        ecg_step.step(0.01, s)
        ecg_raw.step_raw(
            0.01, s.organized, s.beat_started, s.elapsed_s, s.rr_interval_s, s.rhythm_type,
            0.0, 0.0, 0.0, 4.0, 0.0, 0.0, False, (), previous_rr_s=s.previous_rr_s,
        )
        ref_v = ecg_ref.vulnerable_for_state(s)
        assert ecg_step.vulnerable_for_state(s) == ref_v
        assert ecg_raw.vulnerable_for_state(s) == ref_v


@pytest.mark.invariant
def test_ecg_pacing_spike_timing_for_ddd_and_aai_pr_prolongation():
    """DDD/DOO atrial spikes precede P-waves under hypermagnesemia and AAI 2:1 exit-block spikes keep uniform intervals."""
    ecg_ddd = ECGMonitor(np.random.default_rng(18))
    ecg_ddd._place_beats_raw(
        True, 0.8, RhythmType.SINUS, 0.0, 0.0, 4.0, 0.0, 0.45,
        paced_wide_qrs=True, pacing_spikes=(-0.230, -0.095), ionized_calcium=1.2,
    )
    p_center = min(w[2] for w in ecg_ddd._waves if -0.4 < w[2] < -0.05)
    a_spikes = [t for t in ecg_ddd._spike_times if -0.4 < t < -0.15]
    assert len(a_spikes) > 0 and all(s < p_center for s in a_spikes)

    ecg_aai = ECGMonitor(np.random.default_rng(19))
    ecg_aai._place_beats_raw(
        True, 2.0, RhythmType.SINUS, 0.0, 0.0, 4.0, 0.0, 0.45,
        paced_wide_qrs=False, pacing_spikes=(-0.210, 0.790), ionized_calcium=1.2, previous_rr_s=2.0,
    )
    sp = sorted(t for t in ecg_aai._spike_times if -0.5 < t < 2.5)
    diffs = [sp[i + 1] - sp[i] for i in range(len(sp) - 1)]
    assert len(diffs) >= 2 and all(d == pytest.approx(1.0, abs=1e-6) for d in diffs)


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.05, 0.01, 0.1])
def test_spo2_step_raw_and_step_light_agree_on_first_beat_delay_and_timer_thresholds(dt):
    """SpO2Monitor.step_raw and step_light agree on beat #1 peripheral delay (0.18 s),
    CardiacCycle 1.0 s beat boundary, and 2.5 s single-beat reacquisition threshold across dt."""
    # Beat #1 peripheral delay: _has_pulse stays False before 0.18 s and latches at/after 0.18 s.
    raw = SpO2Monitor()
    light_ev = SpO2Monitor()
    rr = 1.0
    n_delay = round(0.4 / dt)
    for idx in range(n_delay):
        t_end = (idx + 1) * dt
        started = idx == 0
        raw.step_raw(dt, True, started, t_end, rr, 1.0, 98.0, 1.0, 1.0)
        events = [(0.0, rr, 1.0)] if started else []
        light_ev.step_light(dt, True, t_end, rr, 1.0, 98.0, 1.0, 1.0, beat_events=events)
        expected_pulse = t_end + 1e-9 >= raw.peripheral_delay_s
        assert raw._has_pulse is expected_pulse
        assert light_ev._has_pulse is expected_pulse

    # Exact 1.0 s beat boundary on CardiacCycle at 60 bpm across dt.
    cyc = CardiacCycle(np.random.default_rng(21))
    cyc.seed(60.0, RhythmType.SINUS)
    n_1s = round(1.0 / dt)
    beat_hits = [cyc.step(dt, 60.0, RhythmType.SINUS).beat_started for _ in range(n_1s)]
    assert beat_hits[-1] is True and sum(beat_hits) == 1

    # 2.5 s single-beat fallback reacquisition threshold after signal loss agrees between step_raw and step_light.
    raw_t = SpO2Monitor()
    light_t = SpO2Monitor()
    raw_t.step_raw(dt, False, False, 0.0, 3.0, 0.0, 98.0, 0.0, 1.0)
    light_t.step_light(dt, False, 0.0, 3.0, 0.0, 98.0, 0.0, 1.0)
    n_25 = round(2.5 / dt)
    for idx in range(n_25):
        t_end = (idx + 1) * dt
        started = idx == 0
        raw_t.step_raw(dt, True, started, t_end, 3.0, 1.0, 98.0, 1.0, 1.0)
        light_t.step_light(dt, True, t_end, 3.0, 1.0, 98.0, 1.0, 1.0, beat_events=[(0.0, 3.0, 1.0)] if started else ())
        if idx < n_25 - 1:
            assert raw_t.signal_valid is False and light_t.signal_valid is False
        else:
            assert raw_t.signal_valid is True and light_t.signal_valid is True


@pytest.mark.invariant
def test_ecg_vulnerable_refreshes_mid_beat_electrolytes_and_sync_baselines_invalidates(engine_factory):
    """ECGMonitor.vulnerable() refreshes on mid-beat electrolyte changes; sync_monitor_baselines clears cache."""
    from anasim.core.projection import sync_monitor_baselines

    cycle = CardiacCycle(np.random.default_rng(22))
    ecg = ECGMonitor(np.random.default_rng(23))
    sample = cycle.seed(60.0, RhythmType.SINUS)
    ecg.step(0.01, sample, ionized_calcium=1.20)
    win_norm = ecg._vulnerable_window
    assert win_norm is not None

    # Advance mid-beat past the normocalcemic T-wave window into the hypocalcemic shifted window.
    target_t = win_norm[1] + 0.03
    while sample.elapsed_s < target_t:
        sample = cycle.step(0.01, 60.0, RhythmType.SINUS)
        ecg.step(0.01, sample, ionized_calcium=1.20)
    assert not sample.beat_started
    assert ecg.vulnerable_for_state(sample, ionized_calcium=1.20) is False

    # Same beat with acute hypocalcemia refreshes the cached vulnerable window immediately.
    ecg.step(0.01, sample, ionized_calcium=0.55)
    assert ecg._vulnerable_window is not None and ecg._vulnerable_window != win_norm
    assert ecg._vulnerable_window[0] <= sample.elapsed_s <= ecg._vulnerable_window[1]
    assert ecg.vulnerable_for_state(sample, ionized_calcium=0.55) is True

    # sync_monitor_baselines invalidates the cached ECG vulnerability window.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=24), start=True)
    eng.step(0.05)
    assert eng.ecg._vulnerable_window is not None
    sync_monitor_baselines(eng)
    assert eng.ecg._vulnerable_window is None
    assert eng.ecg._vulnerable_key is None
    assert eng.ecg._rhythm is None
