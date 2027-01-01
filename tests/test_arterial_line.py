import copy
import math
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig, SimulationState
from anasim.monitors.arterial import (
    NO_PULSE_TIMEOUT_S,
    ArterialLineMonitor,
    ArterialPressureSample,
    ArterialWaveformConfig,
    ArterialWaveformRenderer,
)
from anasim.monitors.cardiac_cycle import CardiacCycle


def _render_beat(*, age: float, map_value: float, hr: float, sv: float, dt: float = 0.0005):
    cycle = CardiacCycle(np.random.default_rng(1))
    renderer = ArterialWaveformRenderer(age=age)
    sample = cycle.seed(hr, RhythmType.SINUS)
    renderer.step(sample, map_value, sv)
    values = []
    steps = round((60.0 / hr) / dt)
    for _ in range(steps):
        sample = cycle.step(dt, hr, RhythmType.SINUS)
        values.append(renderer.step(sample, map_value, sv).pressure)
    return np.asarray(values), renderer


def _af_beats(hr: float, sv: float, map_value: float = 85.0, dt: float = 0.005):
    """Per-beat preceding R-R and pulse pressure over 60 s of AF, plus mean pressure."""
    cycle = CardiacCycle(np.random.default_rng(1))
    renderer = ArterialWaveformRenderer(age=40)
    monitor = ArterialLineMonitor()
    seeded = cycle.seed(hr, RhythmType.AFIB)
    monitor.seed(renderer.step(seeded, map_value, sv, static_pressure=10.0))
    beat_steps, pressures = [0], []
    for index in range(1, round(60.0 / dt)):
        sample = cycle.step(dt, hr, RhythmType.AFIB)
        if sample.beat_started:
            beat_steps.append(index)
        art_sample = renderer.step(sample, map_value, sv, dt=dt, static_pressure=10.0)
        pressures.append(art_sample.pressure)
        reading = monitor.step(dt, sample, art_sample)
        assert reading.systolic > reading.diastolic + 10.0
        assert reading.diastolic <= reading.mean <= reading.systolic
    trace = np.asarray(pressures)
    upstroke = round(renderer.config.electromechanical_delay_s / dt)
    preceding_rr, pulse_pressure = [], []
    for previous, start, end in zip(beat_steps[1:], beat_steps[2:], beat_steps[3:], strict=False):
        preceding_rr.append((start - previous) * dt)
        pulse_pressure.append(trace[start:end].max() - trace[start + upstroke])
    return np.asarray(preceding_rr), np.asarray(pulse_pressure), float(np.mean(trace)), monitor.reading.mean


def test_waveform_mean_and_pulse_pressure_match_su_targets():
    values, renderer = _render_beat(age=40, map_value=90.0, hr=75.0, sv=70.0)

    assert float(np.mean(values)) == pytest.approx(90.0, abs=0.02)
    assert float(np.ptp(values)) == pytest.approx(70.0 / renderer.compliance_at(90.0), abs=0.02)


@pytest.mark.clinical
def test_pulse_pressure_rises_with_age_after_40():
    """Fixed-MAP peripheral pulse pressure is flat through age 40, then widens quadratically
    (+4% at 50, +19% at 70, +30% at 80; McEniery 2005; Mitchell 2004)."""
    pulse = {age: np.ptp(_render_beat(age=age, map_value=90.0, hr=70.0, sv=70.0)[0]) for age in (25, 40, 50, 70, 80)}

    assert pulse[25] == pytest.approx(pulse[40])
    assert 1.01 < pulse[50] / pulse[40] < 1.06
    assert 1.14 < pulse[70] / pulse[40] < 1.24
    assert 1.25 < pulse[80] / pulse[40] < 1.35
    # Convex acceleration: decade rise 70->80 exceeds 40->50.
    assert (pulse[80] - pulse[70]) > 2.0 * (pulse[50] - pulse[40])

    for bad_val in (-0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="compliance_age_slope"):
            ArterialWaveformConfig(compliance_age_slope=bad_val)
        with pytest.raises(ValueError, match="compliance_age_quad"):
            ArterialWaveformConfig(compliance_age_quad=bad_val)


@pytest.mark.clinical
def test_obesity_and_chronic_hypertension_arterial_compliance(engine_factory):
    """Compliance scales sub-proportionally with BSA above BMI 25 (Zebekakis 2005) so obese SV widens PP,
    chronic hypertension above MAP 100 adds structural stiffening that persists when acute MAP falls
    (Reference Values for Arterial Stiffness' Collaboration 2010), and female arterial stiffening
    steepens after age 40."""
    eng_lean = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=45, weight=72.25, height=170, sex="male", baseline_map=90.0,
    )
    eng_obese = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=45, weight=110, height=170, sex="male", baseline_map=90.0,
    )

    # Compliance expands sub-proportionally to BSA above BMI 25 while obese SV widens pulse pressure.
    c_ratio = eng_obese.arterial_waveform.arterial_compliance / eng_lean.arterial_waveform.arterial_compliance
    bsa_ratio = eng_obese.patient.bsa / eng_lean.patient.bsa
    assert 1.0 < c_ratio < bsa_ratio
    pp_lean = eng_lean.state.sbp - eng_lean.state.dbp
    pp_obese = eng_obese.state.sbp - eng_obese.state.dbp
    assert pp_obese > pp_lean + 2.0

    for bad_exp in (-0.1, 0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="compliance_bmi_exponent"):
            ArterialWaveformConfig(compliance_bmi_exponent=bad_exp)

    # Normotensive patients (baseline_map <= 100) get no structural hypertension penalty.
    r_90 = ArterialWaveformRenderer(age=55, bsa=1.8, bmi=24.0, baseline_map=90.0)
    r_100 = ArterialWaveformRenderer(age=55, bsa=1.8, bmi=24.0, baseline_map=100.0)
    r_115 = ArterialWaveformRenderer(age=55, bsa=1.8, bmi=24.0, baseline_map=115.0)
    r_130 = ArterialWaveformRenderer(age=55, bsa=1.8, bmi=24.0, baseline_map=130.0)
    assert r_90.arterial_compliance == pytest.approx(r_100.arterial_compliance)
    assert r_130.arterial_compliance < r_115.arterial_compliance < r_100.arterial_compliance
    # Structural stiffening persists at matched anesthetized MAP (75 mmHg).
    assert r_115.compliance_at(75.0) < r_90.compliance_at(75.0)
    assert r_115.reference_pulse_pressure(75.0, 60.0, 70.0) > r_90.reference_pulse_pressure(75.0, 60.0, 70.0) + 2.0
    # Additive elastance: fractional chronic BP stiffening is smaller at age 75 than age 45 (Table 5-6).
    r45_n = ArterialWaveformRenderer(age=45, bsa=1.8, bmi=24.0, baseline_map=90.0)
    r45_h = ArterialWaveformRenderer(age=45, bsa=1.8, bmi=24.0, baseline_map=120.0)
    r75_n = ArterialWaveformRenderer(age=75, bsa=1.8, bmi=24.0, baseline_map=90.0)
    r75_h = ArterialWaveformRenderer(age=75, bsa=1.8, bmi=24.0, baseline_map=120.0)
    assert (r75_h.arterial_compliance / r75_n.arterial_compliance) > (
        r45_h.arterial_compliance / r45_n.arterial_compliance
    )

    # Post-40 female stiffening (McEniery 2005; Mitchell 2004; Franklin 1997; Zebekakis 2005):
    # equal at age <= 40, steeper stiffening above 40, and male matches sex=None default.
    r40_m = ArterialWaveformRenderer(age=40, bsa=1.8, bmi=24.0, baseline_map=90.0, sex="male")
    r40_f = ArterialWaveformRenderer(age=40, bsa=1.8, bmi=24.0, baseline_map=90.0, sex="female")
    r70_n = ArterialWaveformRenderer(age=70, bsa=1.8, bmi=24.0, baseline_map=90.0)
    r70_m = ArterialWaveformRenderer(age=70, bsa=1.8, bmi=24.0, baseline_map=90.0, sex="male")
    r70_f = ArterialWaveformRenderer(age=70, bsa=1.8, bmi=24.0, baseline_map=90.0, sex="female")
    assert r40_f.arterial_compliance == pytest.approx(r40_m.arterial_compliance, rel=1e-12)
    assert r70_m.arterial_compliance == pytest.approx(r70_n.arterial_compliance, rel=1e-12)
    assert r70_f.arterial_compliance < r70_m.arterial_compliance
    assert r70_f.reference_pulse_pressure(90.0, 70.0, 70.0) > r70_m.reference_pulse_pressure(90.0, 70.0, 70.0) + 2.0
    for bad_sex in ("other", True, 1):
        with pytest.raises(ValueError, match="sex"):
            ArterialWaveformRenderer(age=40, sex=bad_sex)  # type: ignore[arg-type]
    for bad_val in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="compliance_female_age_slope"):
            ArterialWaveformConfig(compliance_female_age_slope=bad_val)
        with pytest.raises(ValueError, match="compliance_female_age_max_add"):
            ArterialWaveformConfig(compliance_female_age_max_add=bad_val)


@pytest.mark.invariant
def test_nonnegative_constraint_preserves_map_in_extreme_state():
    values, _ = _render_beat(age=70, map_value=5.0, hr=70.0, sv=120.0)

    assert float(np.min(values)) >= 0.0
    assert float(np.mean(values)) == pytest.approx(5.0, abs=0.02)

    # Across consecutive beats at 100 Hz monitor resolution, zero diastolic
    # pressure must not drift upward.
    cycle = CardiacCycle(np.random.default_rng(1))
    renderer = ArterialWaveformRenderer(age=70)
    renderer.step(cycle.seed(70.0, RhythmType.SINUS), 5.0, 120.0, dt=0.01)
    multi = [
        renderer.step(cycle.step(0.01, 70.0, RhythmType.SINUS), 5.0, 120.0, dt=0.01).pressure
        for _ in range(round(5 * (60.0 / 70.0) / 0.01))
    ]
    assert float(np.min(multi)) >= 0.0
    assert float(np.mean(multi)) == pytest.approx(5.0, abs=0.05)


@pytest.mark.clinical
def test_af_pulse_pressure_follows_filling_time():
    """AF stroke volume rises with the preceding R-R (Hardman 1998), and its beat-to-beat
    variability grows with ventricular rate (Kerr 1998). Mean pressure stays at MAP."""
    _, slow_pp, slow_mean, _ = _af_beats(hr=80.0, sv=60.0)
    fast_rr, fast_pp, fast_mean, fast_mon_map = _af_beats(hr=140.0, sv=40.0)

    assert np.corrcoef(fast_rr, fast_pp)[0, 1] > 0.8
    assert np.std(fast_pp) / np.mean(fast_pp) > 2.0 * np.std(slow_pp) / np.mean(slow_pp)
    assert slow_mean == pytest.approx(85.0, abs=1.5)
    assert fast_mean == pytest.approx(85.0, abs=1.5)
    assert fast_mon_map == pytest.approx(85.0, abs=1.5)


@pytest.mark.invariant
def test_sudden_hr_acceleration_keeps_windkessel_pressure_bounded():
    """Sudden bradycardia-to-tachycardia transitions keep Windkessel pressure finite and bounded."""
    cycle = CardiacCycle(np.random.default_rng(1))
    renderer = ArterialWaveformRenderer(age=40)
    sample = cycle.seed(15.0, RhythmType.SINUS_BRADY)
    renderer.step(sample, 40.0, 60.0, dt=0.01, static_pressure=8.0)
    for _ in range(5):
        sample = cycle.step(0.01, 15.0, RhythmType.SINUS_BRADY)
        renderer.step(sample, 40.0, 60.0, dt=0.01, static_pressure=8.0)
    peak = 0.0
    for _ in range(300):
        sample = cycle.step(0.01, 150.0, RhythmType.SINUS)
        art = renderer.step(sample, 90.0, 70.0, dt=0.01, static_pressure=8.0)
        peak = max(peak, art.pressure)
    assert math.isfinite(peak) and peak < 250.0


@pytest.mark.invariant
def test_reference_pulse_pressure_matches_rendered_beat():
    """reference_pulse_pressure matches the steady-state rendered beat pulse pressure."""
    cycle = CardiacCycle(np.random.default_rng(1))
    renderer = ArterialWaveformRenderer(age=40)
    ref_sample = cycle.seed(75.0, RhythmType.SINUS)
    seeded = renderer.seed(ref_sample, 50.0, 45.0, static_pressure=12.0, pulse_pressure_factor=0.6)
    expected_pp = renderer.reference_pulse_pressure(
        50.0, 45.0, 75.0, pulse_pressure_factor=0.6, static_pressure=12.0,
    )
    assert seeded.systolic - seeded.diastolic == pytest.approx(expected_pp, abs=1e-6)
    dt = 0.001
    pressures = [
        renderer.step(
            cycle.step(dt, 75.0, RhythmType.SINUS), 50.0, 45.0,
            dt=dt, static_pressure=12.0, pulse_pressure_factor=0.6,
        ).pressure
        for _ in range(round((60.0 / 75.0) / dt))
    ]
    assert float(np.ptp(pressures)) == pytest.approx(expected_pp, abs=0.05)


def test_stopping_pea_compressions_runs_off_from_diastolic_baseline(engine_factory, advance_time):
    """Stopping PEA chest compressions runs off smoothly from the compression diastolic baseline."""
    pea = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    pea.hemo.sv_tone = 0.0
    pea.hemo.kin_sv = 0.0
    advance_time(pea, 30.0, dt=1.0, monitors=False)
    assert pea.state.cardiac_arrest
    pea.set_chest_compressions(True)
    advance_time(pea, 5.0, dt=0.5)
    assert pea.hemo.state.cpr_weight > 0.5
    dbp_before = pea.state.art_dbp
    pea.set_chest_compressions(False)
    pea.step(0.01)
    assert pea.state.art_pressure >= dbp_before - 5.0


def test_exsanguinated_cpr_generates_negligible_pulse(engine_factory, advance_time):
    """An empty heart generates negligible CPR pulse pressure and blanks arterial SBP."""
    empty = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    empty.hemo.add_volume(-4500.0)
    empty.set_rhythm("ASYSTOLE")
    advance_time(empty, 15.0, dt=1.0, monitors=False)
    empty.set_chest_compressions(True)
    advance_time(empty, 15.0, dt=0.5)
    assert empty.state.sbp - empty.state.dbp < 5.0
    assert math.isnan(empty.state.art_sbp)


@pytest.mark.invariant
@pytest.mark.parametrize("damping", [0.1, 2.0])
def test_filter_matches_continuous_second_order_system(damping):
    """Verify the optimized recurrence against an independent ODE solver."""
    monitor = ArterialLineMonitor()
    cycle = CardiacCycle(np.random.default_rng(7))
    cycle.seed(75.0, RhythmType.SINUS)
    start = ArterialPressureSample(90.0, 120.0, 70.0, 90.0)
    monitor.seed(start)
    monitor.step(0.01, cycle.step(0.01, 75.0, RhythmType.SINUS), start)
    # A changed line setting applies from the next step.
    monitor.damping_ratio = damping
    monitor.seed(start)
    reference = np.array([90.0, 0.0])
    omega = 2.0 * np.pi * monitor.natural_frequency_hz
    for index in range(100):
        dt = (0.01, 0.007, 0.003)[index % 3]
        pressure = 90 + 30 * np.sin(index / 9)
        solution = solve_ivp(
            lambda t, x, pressure=pressure: [x[1], omega**2 * (pressure - x[0]) - 2 * damping * omega * x[1]],
            (0.0, dt), reference, rtol=1e-10, atol=1e-10,
        )
        reference = solution.y[:, -1]
        reading = monitor.step(
            dt, cycle.step(dt, 75.0, RhythmType.SINUS),
            ArterialPressureSample(pressure, 120.0, 60.0, 90.0),
        )
        assert reading.pressure == pytest.approx(max(0.0, reference[0]), abs=1e-7)


def test_stopping_compressions_holds_then_clears_pulsatile_numerics(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.set_rhythm("VFIB")
    advance_time(engine, 15.0, dt=0.1)
    assert math.isnan(engine.state.art_sbp) and math.isnan(engine.state.art_dbp)

    engine.set_chest_compressions(True)
    advance_time(engine, 10.0, dt=0.1)
    cpr_sbp, cpr_dbp, cpr_map = engine.state.art_sbp, engine.state.art_dbp, engine.state.art_map
    assert 60.0 < cpr_sbp < 80.0 and 20.0 < cpr_dbp < 30.0

    # Stop mid-compression and verify SBP/DBP never equalize to static runoff pressure.
    engine.set_chest_compressions(False)
    for step in range(100):
        engine.step(0.1)
        elapsed = (step + 1) * 0.1
        state = engine.state
        assert state.art_map < cpr_map + 1.0
        if not math.isnan(state.art_sbp):
            assert state.art_dbp <= state.art_map <= state.art_sbp
        if elapsed < 2.5:
            assert state.art_sbp == pytest.approx(cpr_sbp)
            assert state.art_dbp == pytest.approx(cpr_dbp)
            assert state.art_map == pytest.approx(cpr_map)
        elif elapsed >= NO_PULSE_TIMEOUT_S + 0.1:
            assert math.isnan(state.art_sbp) and math.isnan(state.art_dbp)

    assert engine.state.art_map == pytest.approx(engine.hemo.state.mcfp, abs=0.5)
    assert engine.state.alarms["MAP"]["low"]

    engine.set_chest_compressions(True)
    for _ in range(6):
        engine.step(0.1)
        state = engine.state
        if not math.isnan(state.art_sbp):
            assert state.art_dbp <= state.art_map <= state.art_sbp
    assert engine.state.art_sbp > engine.state.art_dbp + 20.0


@pytest.mark.invariant
def test_pea_runoff_rejects_nonpulsatile_organized_cycles():
    cycle = CardiacCycle(np.random.default_rng(3))
    renderer = ArterialWaveformRenderer(age=50)
    monitor = ArterialLineMonitor()
    seeded = cycle.seed(75.0, RhythmType.SINUS)
    monitor.seed(renderer.step(seeded, 85.0, 70.0, dt=0.01, static_pressure=10.0))
    for _ in range(300):
        beat = cycle.step(0.01, 75.0, RhythmType.SINUS)
        monitor.advance(0.01, beat, renderer.step(beat, 85.0, 70.0, dt=0.01, static_pressure=10.0))
    last_sbp, last_dbp = monitor.reading.systolic, monitor.reading.diastolic
    assert last_sbp > last_dbp + 25.0

    # Advance to the next R wave so no pre-arrest upstroke remains in progress.
    while True:
        beat = cycle.step(0.01, 75.0, RhythmType.SINUS)
        if beat.beat_started:
            monitor.advance(0.01, beat, renderer.step(beat, 0.0, 0.0, dt=0.01, static_pressure=10.0))
            break
        monitor.advance(0.01, beat, renderer.step(beat, 85.0, 70.0, dt=0.01, static_pressure=10.0))
    held = monitor.reading

    pea_pressures = []
    for step in range(1500):
        beat = cycle.step(0.01, 75.0, RhythmType.SINUS)
        sample = renderer.step(beat, 0.0, 0.0, dt=0.01, static_pressure=10.0)
        pea_pressures.append(sample.pressure)
        reading = monitor.step(0.01, beat, sample)
        if not math.isnan(reading.systolic):
            assert (reading.systolic, reading.diastolic, reading.mean) == (held.systolic, held.diastolic, held.mean)
        if (step + 1) * 0.01 >= NO_PULSE_TIMEOUT_S + 0.8:
            assert math.isnan(reading.systolic) and math.isnan(reading.diastolic)

    assert float(np.max(np.diff(pea_pressures))) <= 1e-9
    assert pea_pressures[-1] == pytest.approx(10.0, abs=0.2)
    assert monitor.reading.mean == pytest.approx(10.0, abs=0.1)

    recovery_pressures = []
    for _ in range(100):
        beat = cycle.step(0.01, 75.0, RhythmType.SINUS)
        sample = renderer.step(beat, 85.0, 70.0, dt=0.01, static_pressure=10.0)
        recovery_pressures.append(sample.pressure)
        reading = monitor.step(0.01, beat, sample)
        if not math.isnan(reading.systolic):
            assert reading.diastolic <= reading.mean <= reading.systolic
    assert min(recovery_pressures) >= 10.0 - 0.1
    assert reading.systolic > reading.diastolic + 20.0


@pytest.mark.parametrize(("hr", "conduction_failure"), [(15.0, 0.0), (10.0, 0.0), (10.0, 0.95)])
def test_slow_and_agonal_pulsatile_rhythms_retain_numerics(hr, conduction_failure):
    cycle = CardiacCycle(np.random.default_rng(7))
    renderer = ArterialWaveformRenderer(age=40)
    monitor = ArterialLineMonitor()
    seeded = cycle.seed(hr, RhythmType.SINUS_BRADY)
    # 40 mL at MAP 90 mmHg gives ~27 mmHg pulse pressure in a 40-year-old.
    monitor.seed(renderer.step(seeded, 90.0, 40.0, static_pressure=10.0))

    steady_maps = []
    for step in range(4000):
        beat = cycle.step(0.01, hr, RhythmType.SINUS_BRADY, conduction_failure=conduction_failure)
        reading = monitor.step(0.01, beat, renderer.step(beat, 90.0, 40.0, dt=0.01, static_pressure=10.0))
        assert reading.systolic > reading.diastolic + 20.0
        assert reading.diastolic <= reading.mean <= reading.systolic
        if step >= 1500:
            steady_maps.append(reading.mean)

    if conduction_failure == 0.0:
        assert min(steady_maps) == pytest.approx(90.0, abs=0.2)
        assert max(steady_maps) == pytest.approx(90.0, abs=0.2)


def test_arrest_recovery_into_slow_rhythm_publishes_first_pulse_numerics():
    """Recovering from arrest into a 15 bpm rhythm publishes coherent numerics on the first pulse."""
    cycle = CardiacCycle(np.random.default_rng(7))
    renderer = ArterialWaveformRenderer(age=40)
    monitor = ArterialLineMonitor()
    asystole = cycle.seed(0.0, RhythmType.ASYSTOLE)
    monitor.seed(renderer.step(asystole, 0.0, 0.0, static_pressure=10.0))
    assert math.isnan(monitor.reading.systolic) and math.isnan(monitor.reading.diastolic)
    for _ in range(100):
        beat = cycle.step(0.01, 15.0, RhythmType.SINUS_BRADY)
        reading = monitor.step(0.01, beat, renderer.step(beat, 90.0, 40.0, dt=0.01, static_pressure=10.0))
        if not math.isnan(reading.systolic):
            assert reading.diastolic <= reading.mean <= reading.systolic
    assert reading.systolic > reading.diastolic + 20.0


def test_pulse_timeout_tracks_rate_changes_without_inheriting_pulseless_rr():
    # Sinus -> 10 bpm PEA must not inherit a 6 s hold window without a slow pulse.
    cycle = CardiacCycle(np.random.default_rng(1))
    renderer = ArterialWaveformRenderer(age=40)
    monitor = ArterialLineMonitor()
    monitor.seed(renderer.step(cycle.seed(75.0, RhythmType.SINUS), 90.0, 70.0, static_pressure=10.0))
    for _ in range(300):
        beat = cycle.step(0.01, 75.0, RhythmType.SINUS)
        monitor.advance(0.01, beat, renderer.step(beat, 90.0, 70.0, dt=0.01, static_pressure=10.0))

    blank_time = None
    for index in range(600):
        beat = cycle.step(0.01, 10.0, RhythmType.SINUS_BRADY)
        reading = monitor.step(0.01, beat, renderer.step(beat, 0.0, 0.0, dt=0.01, static_pressure=10.0))
        if math.isnan(reading.systolic) and blank_time is None:
            blank_time = (index + 1) * 0.01
    assert blank_time is not None and blank_time <= NO_PULSE_TIMEOUT_S + 0.8

    # 10 bpm pulsatile -> 180 bpm pulseless VT drops the hold window back to NO_PULSE_TIMEOUT_S.
    monitor.seed(renderer.step(cycle.seed(10.0, RhythmType.SINUS_BRADY), 90.0, 40.0, static_pressure=10.0))
    for _ in range(120):
        beat = cycle.step(0.01, 10.0, RhythmType.SINUS_BRADY)
        monitor.advance(0.01, beat, renderer.step(beat, 90.0, 40.0, dt=0.01, static_pressure=10.0))

    vt_blank_time = None
    for index in range(500):
        beat = cycle.step(0.01, 180.0, RhythmType.VTACH)
        reading = monitor.step(0.01, beat, renderer.step(beat, 0.0, 0.0, dt=0.01, static_pressure=10.0))
        if math.isnan(reading.systolic) and vt_blank_time is None:
            vt_blank_time = (index + 1) * 0.01
    assert vt_blank_time is not None and vt_blank_time <= NO_PULSE_TIMEOUT_S

    nonpulsatile = ArterialLineMonitor()
    vfib_sample = renderer.seed(cycle.seed(0.0, RhythmType.VFIB), 12.0, 0.0, static_pressure=12.0)
    seeded = nonpulsatile.seed(vfib_sample)
    assert math.isnan(seeded.systolic) and math.isnan(seeded.diastolic)
    assert seeded.mean == pytest.approx(12.0)


@pytest.mark.invariant
@pytest.mark.parametrize("static_pressure", [5.0, 12.0])
@pytest.mark.parametrize("method", ["seed", "step"])
def test_low_flow_pressure_falls_continuously_to_venous_pressure(static_pressure, method):
    cycle = CardiacCycle(np.random.default_rng(1))
    beat = cycle.seed(75.0, RhythmType.SINUS)
    pressures = []
    for mean in (90.0, static_pressure + 0.01, static_pressure, static_pressure - 0.01, 1.0, 0.0):
        renderer = ArterialWaveformRenderer(age=40)
        sample = getattr(renderer, method)(beat, mean, 0.8 * mean, static_pressure=static_pressure)
        assert sample.diastolic >= static_pressure
        if mean > 0.0:
            assert sample.systolic > sample.diastolic
        pressures.append(sample.mean)

    assert pressures[0] == pytest.approx(90.0)
    assert all(after <= before for before, after in pairwise(pressures))
    assert pressures[1] - pressures[3] <= 0.02 + 1e-9
    assert pressures[-1] == pytest.approx(static_pressure)


@pytest.mark.invariant
def test_arterial_static_pressure_continuous_at_zero_intrinsic_co():
    """arterial_static_pressure stays continuous across intrinsic_co = 0 vs 1e-12 at low pump flow."""
    from anasim.core.projection import arterial_static_pressure
    from anasim.physiology.hemodynamics import HemoState

    hs0 = HemoState(
        pump_flow=0.08, intrinsic_co=0.0, cpr_weight=0.0, svr=25.0, venous_pressure=12.0,
        map=13.08, nonpulsatile_map=12.0,
    )
    hs1 = HemoState(
        pump_flow=0.08, intrinsic_co=1e-12, cpr_weight=0.0, svr=25.0, venous_pressure=12.0,
        map=13.08, nonpulsatile_map=12.0,
    )
    assert arterial_static_pressure(hs0) == pytest.approx(arterial_static_pressure(hs1), abs=1e-9)


def test_surgical_steady_state_seeds_arterial_renderer_without_first_beat_overshoot(engine_factory):
    """The first live beats stay near the seeded surgical baseline."""
    engine = engine_factory(
        config=SimulationConfig(
            mode="steady_state", disturbance_profile="stim_sustained_surgery", dt=0.05, rng_seed=1
        ),
        start=True,
    )
    sbp_0 = engine.state.art_sbp
    peaks = []
    for _ in range(60):
        engine.step(0.05)
        peaks.append(engine.state.art_sbp)
    assert max(peaks) - sbp_0 < 8.0


@pytest.mark.invariant
def test_arterial_projection_clamps_hypotensive_bradycardia_map():
    """project_arterial keeps live state.map within [dbp, sbp] during hypotensive bradycardia."""
    from anasim.core.projection import project_arterial

    state = SimulationState()
    cycle0 = CardiacCycle(np.random.default_rng(7))
    renderer0 = ArterialWaveformRenderer(age=40)
    mon0 = ArterialLineMonitor()
    beat0 = cycle0.seed(32.0, RhythmType.SINUS_BRADY)
    # Seed waveform at a stale normotensive 90 mmHg while live hemodynamic state has dropped to 42 mmHg.
    art0 = renderer0.seed(beat0, 90.0, 65.0, static_pressure=10.0)
    read0 = mon0.seed(art0)
    state.map = 42.0
    state.hr = 32.0
    state.sv = 35.0
    project_arterial(state, art0, read0)
    assert state.dbp <= state.map <= state.sbp
    assert state.map == pytest.approx(42.0, abs=1e-6)


@pytest.mark.invariant
def test_extreme_tachycardia_monitors_stay_finite():
    """Arterial and SpO2 monitors stay finite at extreme tachycardia (350 bpm)."""
    from anasim.monitors.spo2 import SpO2Monitor

    cycle = CardiacCycle(np.random.default_rng(7))
    renderer = ArterialWaveformRenderer(age=40)
    spo2 = SpO2Monitor()
    beat = cycle.seed(350.0, RhythmType.VTACH)
    for _ in range(40):
        beat = cycle.step(0.02, 350.0, RhythmType.VTACH)
        art_s = renderer.step(beat, 65.0, 25.0, dt=0.02)
        pleth_v, spo2_v = spo2.step(0.02, beat, 96.0, 0.8)
        assert math.isfinite(art_s.pressure) and math.isfinite(art_s.mean)
        assert math.isfinite(pleth_v) and math.isfinite(spo2_v)


@pytest.mark.invariant
def test_arterial_monitor_rejects_monotonic_cpb_ramp_as_pulsatile_beat(engine_factory, advance_time):
    """Non-pulsatile CPB flow ramps do not trigger fake arterial beat detection or stall art_map."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=44), start=True)
    eng.start_cpb(blood_flow_l_min=2.0, sweep_gas_l_min=2.0)
    eng.set_cpb_cross_clamp(True)
    advance_time(eng, 5.0, dt=0.05)
    eng.set_ecmo_flow(5.5)
    for _ in range(200):
        eng.step(0.05)
        assert math.isnan(eng.state.art_sbp)
    assert abs(eng.state.art_map - eng.state.map) < 2.5


@pytest.mark.invariant
def test_light_to_full_arterial_resync_preserves_beating_heart_cpr_envelope(engine_factory, advance_time):
    """Resyncing from light mode during pseudo-PEA/low-CO CPR preserves the beating+CPR arterial envelope."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=45), start=True)
    eng.hemo.sv_tone = 0.25
    eng.set_chest_compressions(True)
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    assert eng.hemo.state.cpr_weight > 0.0 and eng.hemo.state.intrinsic_co > 0.0
    eng.step(0.05)
    assert math.isfinite(eng.state.art_pressure)
    assert eng.state.art_pressure >= min(eng.state.dbp, eng.hemo.state.cpr_dbp) - 10.0
    assert eng.state.art_pressure <= max(eng.state.sbp, eng.hemo.state.cpr_sbp) + 15.0


@pytest.mark.invariant
def test_arterial_renderer_static_floor_preserves_bp_order_and_mean_bound():
    """ArterialWaveformRenderer limits static-floor mean overshoot and preserves dbp <= map <= sbp."""
    renderer = ArterialWaveformRenderer(age=40)
    for mean_p, static_p in ((70.0, 70.0), (70.0, 68.0)):
        sbp, dbp = renderer.reference_pressures(mean_p, 50.0, 75.0, static_pressure=static_p)
        assert dbp <= mean_p <= sbp
        cycle = CardiacCycle(np.random.default_rng(1))
        renderer.seed(cycle.seed(75.0, RhythmType.SINUS), mean_p, 50.0, static_pressure=static_p)
        beat = [
            renderer.step(
                cycle.step(0.001, 75.0, RhythmType.SINUS), mean_p, 50.0,
                dt=0.001, static_pressure=static_p,
            ).pressure
            for _ in range(800)
        ]
        assert float(np.mean(beat)) <= mean_p + 0.15


@pytest.mark.invariant
def test_light_mode_cross_clamped_cpb_preserves_bp_order(engine_factory, advance_time):
    """Low-flow cross-clamped CPB preserves dbp <= map <= sbp in light mode across organized rhythms."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=46), start=True)
    base.give_drug_bolus("heparin", 25000.0)
    base.start_cpb(blood_flow_l_min=0.6, sweep_gas_l_min=2.0, prime_volume_ml=0.0)
    base.set_cpb_cross_clamp(True)
    for rhythm in ("SINUS", "VTACH"):
        cpb = copy.deepcopy(base)
        cpb.set_rhythm(rhythm)
        advance_time(cpb, 5.0, dt=0.5, monitors=False)
        assert cpb.state.dbp <= cpb.state.map + 1e-6 <= cpb.state.sbp + 1e-6


@pytest.mark.invariant
def test_arterial_monitor_mid_beat_seed_discards_partial_first_beat():
    """Seeding ArterialLineMonitor mid-beat discards the partial first beat when mid_beat=True
    and publishes the truncated beat when mid_beat=False."""
    renderer = ArterialWaveformRenderer(age=40)
    results = {}
    for mid_beat in (True, False):
        cycle = CardiacCycle(np.random.default_rng(11))
        beat = cycle.seed(70.0, RhythmType.SINUS)
        for _ in range(10):
            beat = cycle.step(0.01, 70.0, RhythmType.SINUS)
        assert beat.elapsed_s == pytest.approx(0.10, abs=1e-6)
        art = renderer.seed(beat, 85.0, 70.0, static_pressure=8.0)
        mon = ArterialLineMonitor()
        seeded = mon.seed(art, mid_beat=mid_beat)
        for _ in range(100):
            beat = cycle.step(0.01, 70.0, RhythmType.SINUS)
            art = renderer.step(beat, 85.0, 70.0, dt=0.01, static_pressure=8.0)
            reading = mon.step(0.01, beat, art)
            if beat.beat_started:
                break
        assert beat.beat_started
        results[mid_beat] = (seeded, reading, len(mon._recent_beats))

    seed_t, read_t, n_t = results[True]
    seed_f, read_f, n_f = results[False]
    assert n_t == 0
    assert read_t.mean == pytest.approx(seed_t.mean, abs=1e-9)
    assert read_t.systolic == pytest.approx(seed_t.systolic, abs=1e-9)
    assert n_f == 1
    assert read_f.mean > seed_f.mean + 0.5


@pytest.mark.invariant
def test_beating_heart_cpr_pressure_is_continuous_at_zero_weight(engine_factory):
    """physical_compression_pressures is continuous at cpr_weight -> 0+ with or without pump flow,
    and ArterialWaveformConfig / ArterialWaveformRenderer reject invalid ref pressure and sanitize NaN MAP."""
    from anasim.core.projection import physical_compression_pressures

    with pytest.raises(ValueError):
        ArterialWaveformConfig(compliance_pressure_ref_mmhg=0.0)
    cyc = CardiacCycle(np.random.default_rng(1)).seed(70.0, RhythmType.SINUS)
    assert ArterialWaveformRenderer(40.0).seed(cyc, math.nan, 70.0).pressure == 0.0

    cpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=74), start=True)
    hs = copy.copy(cpr.hemo.state)
    hs.compressions = True
    hs.map = 82.0
    hs.venous_pressure = 8.0
    hs.cpr_sbp = 65.0
    hs.cpr_dbp = 20.0
    for pump_flow in (0.0, 3.0):
        hs.pump_flow = pump_flow
        hs.cpr_weight = 0.0
        p0 = physical_compression_pressures(cpr, hs)
        hs.cpr_weight = 1e-6
        p_eps = physical_compression_pressures(cpr, hs)
        assert p0 is not None and p_eps is not None
        assert p0[3] is True and p_eps[3] is True
        assert p_eps[0] == pytest.approx(p0[0], abs=1e-3)
        assert p_eps[1] == pytest.approx(p0[1], abs=1e-3)
        assert p_eps[2] == pytest.approx(p0[2], abs=1e-3)


@pytest.mark.clinical
def test_aortic_stenosis_pulsus_parvus_et_tardus_waveform():
    """Severe aortic stenosis narrows pulse pressure and delays the systolic peak
    (pulsus parvus et tardus) at identical MAP, HR, and stroke volume."""
    dt = 0.001
    norm_vals, _ = _render_beat(age=70, map_value=90.0, hr=70.0, sv=75.0, dt=dt)
    norm_peak = float(np.argmax(norm_vals)) * dt
    cycle = CardiacCycle(np.random.default_rng(1))
    as_renderer = ArterialWaveformRenderer(age=70, aortic_stenosis=True)
    as_renderer.seed(cycle.seed(70.0, RhythmType.SINUS), 90.0, 75.0)
    as_vals = np.array([
        as_renderer.step(cycle.step(dt, 70.0, RhythmType.SINUS), 90.0, 75.0, dt=dt).pressure
        for _ in range(round((60.0 / 70.0) / dt))
    ])
    as_peak = float(np.argmax(as_vals)) * dt
    assert float(np.ptp(as_vals)) < float(np.ptp(norm_vals)) - 4.0
    assert as_peak > norm_peak + 0.025
    assert float(np.mean(as_vals)) == pytest.approx(90.0, abs=0.5)


@pytest.mark.clinical
@pytest.mark.invariant
def test_high_pressure_compliance_exponent_continuous_and_asymmetric():
    """High-pressure arterial stiffening leaves compliance bit-identical at MAP <= 93 mmHg,
    stays continuous at 93 mmHg, and steepens stiffening above 93 mmHg."""
    r_def = ArterialWaveformRenderer(age=55, bsa=1.8, bmi=24.0, baseline_map=90.0)
    r_sym = ArterialWaveformRenderer(
        age=55, bsa=1.8, bmi=24.0, baseline_map=90.0,
        config=ArterialWaveformConfig(compliance_high_pressure_exponent=0.5),
    )
    # Bit-identical below and at 93 mmHg; continuous across 93 mmHg.
    for p in (50.0, 70.0, 93.0):
        assert r_def.compliance_at(p) == r_sym.compliance_at(p)
    assert r_def.compliance_at(93.0 + 1e-6) == pytest.approx(r_def.compliance_at(93.0 - 1e-6), rel=1e-6)
    # Steeper stiffening (lower compliance -> wider pulse pressure) above 93 mmHg.
    assert r_def.compliance_at(125.0) < r_sym.compliance_at(125.0)
    assert r_def.reference_pulse_pressure(125.0, 70.0, 70.0) > r_sym.reference_pulse_pressure(125.0, 70.0, 70.0) + 2.0
    for bad_val in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="compliance_high_pressure_exponent"):
            ArterialWaveformConfig(compliance_high_pressure_exponent=bad_val)


@pytest.mark.invariant
def test_compliance_zero_high_exp_nan_clamping_and_hypertensive_waveform_mean_pp():
    """compliance_high_pressure_exponent=0.0 flattens high-pressure compliance, compliance_at
    sanitizes NaN/Inf and clamps extremes, and hypertensive MAP=145 mmHg waveform conserves mean
    with widened pulse pressure."""
    r_flat = ArterialWaveformRenderer(
        age=55, config=ArterialWaveformConfig(compliance_high_pressure_exponent=0.0),
    )
    assert r_flat.compliance_at(145.0) == pytest.approx(r_flat.arterial_compliance, rel=1e-12)
    assert r_flat.compliance_at(93.0) == pytest.approx(r_flat.arterial_compliance, rel=1e-12)

    r_def = ArterialWaveformRenderer(age=55)
    c_ref = r_def.compliance_at(93.0)
    assert r_def.compliance_at(math.nan) == pytest.approx(c_ref, rel=1e-12)
    assert r_def.compliance_at(math.inf) == pytest.approx(r_def.compliance_at(1000.0), rel=1e-12)
    assert r_def.compliance_at(-math.inf) == pytest.approx(r_def.compliance_at(20.0), rel=1e-12)
    assert r_def.compliance_at(5.0) == pytest.approx(r_def.compliance_at(20.0), rel=1e-12)
    assert r_def.compliance_at(5000.0) == pytest.approx(r_def.compliance_at(1000.0), rel=1e-12)

    # Hypertensive waveform (MAP 145 mmHg) conserves mean MAP and widens PP vs normotensive MAP 90 mmHg.
    vals_90, _ = _render_beat(age=55, map_value=90.0, hr=70.0, sv=75.0, dt=0.001)
    vals_145, _ = _render_beat(age=55, map_value=145.0, hr=70.0, sv=75.0, dt=0.001)
    assert float(np.mean(vals_145)) == pytest.approx(145.0, abs=0.5)
    assert float(np.ptp(vals_145)) > float(np.ptp(vals_90)) + 15.0
