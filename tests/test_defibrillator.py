import copy

import numpy as np
import pytest

from anasim.core.action_log import ACTION_SHOCK
from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.monitors.ecg import ECGMonitor
from anasim.physiology.resuscitation import (
    CHARGE_HOLD_S,
    CHARGE_TIME_S,
    Defibrillator,
    ShockResult,
    shock_outcome,
)


def _shock_rate(
    rhythm: RhythmType,
    energy_j: float = 200.0,
    *,
    bmi: float = 24.0,
    synced: bool = True,
    energy_failure: float = 0.0,
    antiarrhythmic: float = 0.0,
    perfusing: bool = True,
    temp_c: float = 37.0,
    hyperkalemia_block: float = 0.0,
    terminated: bool = False,
    trials: int = 600,
    seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    hits = sum(
        (
            outcome != rhythm
            if terminated
            else outcome == RhythmType.SINUS
        )
        for _ in range(trials)
        for outcome in (
            shock_outcome(
                rhythm,
                synchronized=synced,
                energy_failure=energy_failure,
                electrically_silent=False,
                vulnerable=False,
                antiarrhythmic=antiarrhythmic,
                rng=rng,
                perfusing=perfusing,
                temp_c=temp_c,
                hyperkalemia_block=hyperkalemia_block,
                energy_j=energy_j,
                bmi=bmi,
            ),
        )
    )
    return hits / trials


def test_charging_consumption_disarming_and_expiry_use_simulation_time():
    device = Defibrillator()
    device.charge(10)
    device.charge(11)  # Repeated requests do not restart or finish charging.
    assert device.status(10 + CHARGE_TIME_S - 0.01) == "charging"
    assert device.status(10 + CHARGE_TIME_S) == "ready"
    device.consume(16, False)
    assert device.status(16) == "idle"
    assert device.last_shock == (16, False)
    device.charge(20)
    device.waiting_for_r = True
    assert device.status(20 + CHARGE_TIME_S + CHARGE_HOLD_S) == "idle"
    assert not device.waiting_for_r
    device.charge(100)
    device.disarm()
    assert device.status(110) == "idle"


@pytest.mark.parametrize("rhythm", [RhythmType.SINUS, RhythmType.AFIB])
def test_r_on_t_risk_follows_rendered_t_wave_including_irregular_rr(rhythm, shock_succeeds):
    cycle = CardiacCycle(np.random.default_rng(1))
    ecg = ECGMonitor(np.random.default_rng(2))
    cycle.seed(80, rhythm)
    seen_vulnerable = seen_safe = False
    for _ in range(400):
        sample = cycle.step(0.01, 80, rhythm)
        ecg.step(0.01, sample)
        vulnerable = ecg.vulnerable_for_state(sample)
        outcome = shock_outcome(
            rhythm, synchronized=False, energy_failure=0, electrically_silent=False,
            vulnerable=vulnerable, antiarrhythmic=0, rng=shock_succeeds,
            energy_j=70.0,
        )
        if vulnerable:
            seen_vulnerable = True
            assert outcome == RhythmType.VFIB
        else:
            seen_safe = True
            assert outcome != RhythmType.VFIB
        if sample.beat_started:
            assert not vulnerable
    assert seen_vulnerable and seen_safe


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.01, 0.1, 1.0])
def test_sync_fires_on_next_r_at_waveform_resolution(engine_factory, advance_time, monkeypatch, dt):
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    engine.set_rhythm("SVT")
    engine.charge_defibrillator()
    advance_time(engine, 5.0, dt=1.0, monitors=False)
    # Start the next beat away from its R peak, with a stable known interval.
    sample = engine.cardiac_cycle.seed(180, RhythmType.SVT)
    engine.ecg.step(0.01, sample)
    sample = engine.cardiac_cycle.step(0.1, 180, RhythmType.SVT)
    engine.ecg.step(0.1, sample)
    requested = engine.state.time
    deliver = engine._deliver_shock
    phases = []

    def capture(time, *, synchronized):
        phases.append(engine.cardiac_cycle.current.elapsed_s)
        deliver(time, synchronized=synchronized)

    monkeypatch.setattr(engine, "_deliver_shock", capture)
    assert engine.defibrillate(synchronized=True) == ShockResult.PENDING
    assert not engine.actions.since_case(ACTION_SHOCK)
    advance_time(engine, 1.0, dt=dt, monitors=False)
    records = engine.actions.since_case(ACTION_SHOCK)
    assert len(records) == 1
    assert records[0].time == pytest.approx(requested + 60 / 180 - 0.1, abs=1e-8)
    assert len(phases) == 1 and 0 <= phases[0] < 0.01
    assert engine.defibrillator.status(engine.state.time) == "idle"


def test_pending_sync_can_be_cancelled_and_does_not_fire_on_vf_or_compressions(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    engine.charge_defibrillator()
    advance_time(engine, CHARGE_TIME_S - 0.5, dt=0.5, monitors=False)
    assert engine.defibrillate() == ShockResult.NOT_READY
    assert not engine.actions.since_case(ACTION_SHOCK)
    advance_time(engine, 0.5, dt=0.5, monitors=False)
    assert engine.defibrillate(synchronized=True) == ShockResult.PENDING
    engine.disarm_defibrillator()
    advance_time(engine, 1.0, dt=1.0, monitors=False)
    assert not engine.actions.since_case(ACTION_SHOCK)
    engine.charge_defibrillator()
    advance_time(engine, CHARGE_TIME_S, dt=0.5, monitors=False)
    assert engine.defibrillate(synchronized=True) == ShockResult.PENDING
    engine.set_rhythm("VFIB")
    engine.set_chest_compressions(True)
    advance_time(engine, 1.0, dt=1.0, monitors=False)
    assert not engine.actions.since_case(ACTION_SHOCK)
    assert engine.defibrillator.status(engine.state.time) == "ready"
    assert engine.defibrillate(synchronized=True) == ShockResult.NOT_DELIVERED


def test_synchronized_shocks_wait_for_r_waves_cannot_fire_twice_and_project_state(
    engine_factory, advance_time, shock_succeeds
):
    """Synchronized shocks across SVT/AFIB/VTACH ignore repeat trigger calls while pending,
    log 'synchronized', and immediately project post-shock HR and MAP on mid-step conversion."""
    engine = engine_factory(start=True)
    engine._shock_rng = shock_succeeds
    assert engine.defibrillate() == ShockResult.NOT_READY
    engine.set_rhythm("VFIB")
    engine.charge_defibrillator()
    advance_time(engine, CHARGE_TIME_S, dt=1.0, monitors=False)
    assert engine.defibrillate(synchronized=True) == ShockResult.NOT_DELIVERED
    assert engine.defibrillator.status(engine.state.time) == "ready"
    assert not engine.actions.since_case(ACTION_SHOCK)

    for rhythm in ("SVT", "AFIB", "VTACH"):
        engine.set_rhythm(rhythm)
        engine.charge_defibrillator()
        advance_time(engine, CHARGE_TIME_S, dt=1.0, monitors=False)
        requested = engine.state.time
        count = len(engine.actions.since_case(ACTION_SHOCK))
        assert engine.defibrillate(synchronized=True) == ShockResult.PENDING
        assert engine.defibrillate() == ShockResult.PENDING
        assert engine.hemo.rhythm_type != RhythmType.SINUS
        assert len(engine.actions.since_case(ACTION_SHOCK)) == count
        for _ in range(200):
            advance_time(engine, 0.01, dt=0.01, monitors=False)
            if engine.defibrillator.last_shock and engine.defibrillator.last_shock[0] > requested:
                break
        assert engine.hemo.rhythm_type == RhythmType.SINUS
        assert len(engine.actions.since_case(ACTION_SHOCK)) == count + 1
        assert requested <= engine.defibrillator.last_shock[0] <= requested + 2
        assert engine.defibrillate() == ShockResult.NOT_READY
    shocks = engine.actions.since_case(ACTION_SHOCK)
    assert [record.label for record in shocks] == ["synchronized"] * 3

    # Mid-step synchronized conversion projects post-shock HR and MAP immediately.
    svt = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    svt._shock_rng = shock_succeeds
    svt.set_rhythm("SVT")
    advance_time(svt, 5.0, dt=0.5, monitors=False)
    svt.charge_defibrillator()
    advance_time(svt, CHARGE_TIME_S, dt=0.5, monitors=False)
    assert svt.defibrillate(synchronized=True) == ShockResult.PENDING
    for _ in range(5):
        advance_time(svt, 0.5, dt=0.5, monitors=False)
        if svt.defibrillator.last_shock is not None:
            assert svt.hemo.rhythm_type == RhythmType.SINUS
            assert svt.state.hr == pytest.approx(svt.hemo.state.hr, abs=1e-6)
            assert svt.state.map == pytest.approx(svt.hemo.state.map, abs=1e-6)
            break
    assert svt.defibrillator.last_shock is not None


def test_selectable_shock_energy_charge_time_and_dial_disarm():
    """Selectable biphasic energies (50-360 J) scale charge time and disarm on energy change."""
    dev = Defibrillator()
    assert dev.charge_time_s(200.0) == pytest.approx(CHARGE_TIME_S)
    assert dev.charge_time_s(50.0) < dev.charge_time_s(200.0) < dev.charge_time_s(360.0)
    dev.charge(0.0, energy_j=100.0)
    t_100 = dev.charge_time_s(100.0)
    assert dev.status(t_100 - 0.05) == "charging" and dev.status(t_100 + 0.05) == "ready"
    dev.set_energy(360.0)
    assert dev.status(t_100 + 0.05) == "idle"  # Changing energy dial disarms an active charge.


@pytest.mark.clinical
def test_biphasic_energy_and_bmi_cardioversion_efficacy():
    """Biphasic conversion efficacy scales with energy and BMI across AFib, SVT, and VF
    (Mittal 1999; Mittal 2000; Stiell 2007; Glover 2008; Koster 2008; Stec 2011; Schmidt 2020)."""
    af_50 = _shock_rate(RhythmType.AFIB, 50.0)
    af_100 = _shock_rate(RhythmType.AFIB, 100.0)
    af_200 = _shock_rate(RhythmType.AFIB, 200.0)
    af_360 = _shock_rate(RhythmType.AFIB, 360.0)
    af_100_obese = _shock_rate(RhythmType.AFIB, 100.0, bmi=40.0)
    af_360_obese = _shock_rate(RhythmType.AFIB, 360.0, bmi=40.0)
    assert af_50 < af_100 < af_200 < af_360
    assert af_100_obese < af_100 - 0.08
    assert af_360_obese > af_100_obese + 0.25

    assert _shock_rate(RhythmType.SVT, 50.0) > af_50 + 0.20
    vf_200 = _shock_rate(RhythmType.VFIB, 200.0, synced=False)
    assert _shock_rate(RhythmType.VFIB, 50.0, synced=False) < 0.45
    assert 0.85 <= vf_200 <= 0.94


def test_reversible_causes_antiarrhythmics_and_vt_shock_efficacy():
    """Hypothermia and hyperkalemia suppress VF defibrillation, antiarrhythmics raise
    conversion probability without guaranteeing success, and unsynchronized VT shock efficacy ignores perfusion status."""
    assert _shock_rate(RhythmType.VFIB, 200.0, synced=False, temp_c=27.0, terminated=True) < 0.20
    assert _shock_rate(RhythmType.VFIB, 200.0, synced=False, hyperkalemia_block=0.85, terminated=True) < 0.25

    vf_200 = _shock_rate(RhythmType.VFIB, 200.0, synced=False)
    vf_200_aa = _shock_rate(RhythmType.VFIB, 200.0, synced=False, antiarrhythmic=1.0)
    assert vf_200 < vf_200_aa < 1.0
    vf_fine = _shock_rate(RhythmType.VFIB, 200.0, synced=False, energy_failure=1.0, terminated=True)
    vf_fine_aa = _shock_rate(
        RhythmType.VFIB, 200.0, synced=False, energy_failure=1.0, antiarrhythmic=1.0, terminated=True,
    )
    assert vf_fine < vf_fine_aa < 0.85
    assert _shock_rate(RhythmType.VFIB, 20.0, synced=False, antiarrhythmic=1.0, terminated=True) < 0.25

    vt_perf = _shock_rate(RhythmType.VTACH, 200.0, synced=False, perfusing=True, seed=7)
    vt_nonperf = _shock_rate(RhythmType.VTACH, 200.0, synced=False, perfusing=False, seed=7)
    assert vt_perf == vt_nonperf and vt_perf > 0.80


@pytest.mark.clinical
def test_r_on_t_upper_limit_of_vulnerability_gallagher_2008():
    """Gallagher 2008: unsynchronized T-wave VF induction is highest at sub-ULV energies
    (<100 J biphasic) and drops sharply at >=200 J above the upper limit of vulnerability."""
    def _r_on_t_rate(energy_j: float, n: int = 1000) -> float:
        rng = np.random.default_rng(11)
        vf = sum(
            shock_outcome(
                RhythmType.AFIB, synchronized=False, energy_failure=0.0, electrically_silent=False,
                vulnerable=True, antiarrhythmic=0.0, rng=rng, perfusing=True, energy_j=energy_j,
            ) == RhythmType.VFIB
            for _ in range(n)
        )
        return vf / n

    r_on_t_50 = _r_on_t_rate(50.0)
    r_on_t_200 = _r_on_t_rate(200.0)
    r_on_t_360 = _r_on_t_rate(360.0)
    assert r_on_t_50 > 0.10
    assert r_on_t_200 < 0.04 and r_on_t_360 <= r_on_t_200 + 0.015


def test_higher_shock_energy_increases_post_shock_stunning(engine_factory, advance_time, shock_succeeds):
    """Higher delivered biphasic shock energy develops greater post-shock myocardial stunning
    smoothly over seconds (without an instantaneous 0-ms drop) and logs energy."""
    low_e = engine_factory(start=True)
    high_e = engine_factory(start=True)
    low_e._shock_rng = shock_succeeds
    high_e._shock_rng = shock_succeeds
    low_e.charge_defibrillator(50.0)
    high_e.charge_defibrillator(360.0)
    advance_time(low_e, 7.0, dt=1.0, monitors=False)
    advance_time(high_e, 7.0, dt=1.0, monitors=False)
    pre_map = high_e.state.map
    assert low_e.defibrillate(synchronized=False) == ShockResult.DELIVERED
    assert high_e.defibrillate(synchronized=False) == ShockResult.DELIVERED
    # No instantaneous 0-ms pressure or contractility cliff on shock discharge.
    assert high_e.hemo.coronary.shock_stunning == 0.0
    assert high_e.state.map == pytest.approx(pre_map, abs=0.5)
    advance_time(low_e, 12.0, dt=0.5, monitors=False)
    advance_time(high_e, 12.0, dt=0.5, monitors=False)
    assert high_e.hemo.coronary.shock_stunning > low_e.hemo.coronary.shock_stunning * 3.0
    assert low_e.actions.since_case(ACTION_SHOCK)[0].amount == pytest.approx(50.0)
    assert high_e.actions.since_case(ACTION_SHOCK)[0].amount == pytest.approx(360.0)


@pytest.mark.invariant
def test_mid_step_sync_shock_conversion_refreshes_unpaced_pacing_spike(engine_factory, advance_time):
    """Mid-step synchronized cardioversion from VTach to Sinus under subthreshold VVI renders a pacing spike in the same step."""
    class _AlwaysConvertRng:
        def random(self):
            return 0.01

    unpaced = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=19), start=True)
    unpaced._shock_rng = _AlwaysConvertRng()
    unpaced.set_rhythm("VTACH")
    paced = copy.deepcopy(unpaced)
    paced.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=95.0, output_ma=20.0)
    for eng in (unpaced, paced):
        advance_time(eng, 5.0, dt=0.5, monitors=False)
        eng.charge_defibrillator(150.0)
        advance_time(eng, 6.0, dt=0.5, monitors=False)
        eng.output_buffer.clear()
        assert eng.defibrillate(synchronized=True) == ShockResult.PENDING
        eng.step(1.5)
        assert eng.hemo.rhythm_type == RhythmType.SINUS
    diffs = [
        p.ecg_voltage - u.ecg_voltage
        for p, u in zip(paced.output_buffer, unpaced.output_buffer, strict=True)
    ]
    assert max(diffs) > 1.0


@pytest.mark.invariant
def test_failed_sync_cardioversion_preserves_cardiac_cycle_phase(engine_factory, advance_time, monkeypatch):
    """A failed synchronized cardioversion preserves the live cardiac-cycle phase and R-R interval."""
    class _ShockFails:
        def random(self) -> float:
            return 0.999

    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.05, rng_seed=3), start=True)
    eng._shock_rng = _ShockFails()
    eng.set_rhythm("AFIB")
    eng.charge_defibrillator(20.0)
    advance_time(eng, 3.5, dt=0.05, monitors=False)  # Exceeds the 3.2 s charge time at 20 J.

    captured: list[tuple[float, float, float, float]] = []
    deliver = eng._deliver_shock

    def _capture(time: float, *, synchronized: bool) -> None:
        before = eng.cardiac_cycle.current
        deliver(time, synchronized=synchronized)
        after = eng.cardiac_cycle.current
        captured.append((before.phase, after.phase, before.rr_interval_s, after.rr_interval_s))

    monkeypatch.setattr(eng, "_deliver_shock", _capture)
    assert eng.defibrillate(synchronized=True) == ShockResult.PENDING
    for _ in range(200):
        advance_time(eng, 0.01, dt=0.01, monitors=False)
        if captured:
            break
    assert len(captured) == 1
    assert eng.defibrillator.last_shock is not None
    assert eng.hemo.rhythm_type == RhythmType.AFIB
    before_phase, after_phase, before_rr, after_rr = captured[0]
    assert before_phase > 0.0
    assert after_phase == pytest.approx(before_phase, abs=1e-9)
    assert after_rr == pytest.approx(before_rr, abs=1e-9)
