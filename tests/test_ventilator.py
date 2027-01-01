import copy
import itertools
import math
from dataclasses import asdict

import pytest
from scipy.integrate import solve_ivp

import anasim.machine.ventilator as ventilator
from anasim.core.projection import ventilator_delivers_positive_pressure
from anasim.core.runtime import step_simulation
from anasim.core.state import SimulationConfig
from anasim.machine.ventilator import (
    CIRCUIT_RESISTANCE,
    RISE_TIME,
    AnesthesiaVentilator,
    VentSettings,
)
from anasim.monitors.airway import AirwaySensor
from anasim.physiology.resp_mech import RespiratoryMechanics


def breaths(engine, seconds, dt=0.01):
    """Step the engine without waveform synthesis and return (kind, Ppeak, VTe) per breath."""
    started, count = [], engine.vent.breath_count
    for _ in range(round(seconds / dt)):
        step_simulation(engine, dt, update_monitors=False)
        engine.state.time = round(engine.state.time + dt, 9)
        if engine.vent.breath_count != count:
            count = engine.vent.breath_count
            spirometry = engine.vent.monitors
            started.append((engine.vent._breath.kind, spirometry.paw_peak, spirometry.tv_exp))
    return started


@pytest.mark.invariant
def test_rejected_ventilator_updates_preserve_settings_and_gas_flows(awake_engine):
    engine = awake_engine
    engine.set_fgf(1.0, 1.0, 0.0)
    settings = asdict(engine.vent.settings)
    gas_flows = (engine.circuit.fgf_o2, engine.circuit.fgf_air, engine.circuit.fgf_n2o)
    changes = dict(rr=18, vt=0.6, peep=8, ie="1:3", mode="PCV", fio2=0.5)
    invalid_changes = (
        {"ie": "invalid"},
        {"ie": "1:0"},
        {"vt": math.nan},
        {"fio2": math.inf},
        {"fio2": 0.10},
        {"rr": -1},
        {"rr": None},
        {"mode": "SIMV"},
        {"mode": None},
        {"t_insp": 0},
        {"p_max": 8},
        {"vt": -0.5},
        {"peep": -1},
        {"p_insp": -5},
        {"p_support": -3},
        {"unknown": 1},
    )
    for invalid in invalid_changes:
        with pytest.raises(ValueError):
            engine.set_vent_settings(**(changes | invalid))
        assert asdict(engine.vent.settings) == settings
        assert (engine.circuit.fgf_o2, engine.circuit.fgf_air, engine.circuit.fgf_n2o) == gas_flows

    engine.set_vent_settings(**changes)
    assert (engine.vent.settings.mode, engine.vent.settings.rr, engine.vent.settings.tv) == ("PCV", 18, 600)
    assert engine.circuit.fgf_o2 + engine.circuit.fgf_air == pytest.approx(2.0)
    assert (engine.circuit.fgf_o2 + 0.21 * engine.circuit.fgf_air) / 2.0 == pytest.approx(0.5)
    engine.set_vent_settings(rr=12, vt=0.5, peep=42, ie="1:2", mode="CPAP")
    assert engine.vent.settings.peep == 42 and engine.vent.settings.p_max >= 52

    for bad_call in (
        lambda: VentSettings(rr=200.0),
        lambda: VentSettings(tv=5000.0),
        lambda: VentSettings(peep=60.0),
        lambda: VentSettings(p_max=150.0),
        lambda: VentSettings(ie_ratio=20.0),
    ):
        with pytest.raises(ValueError):
            bad_call()

    # Lowercase mode strings are normalized before checking p_max > peep.
    with pytest.raises(ValueError):
        AnesthesiaVentilator().update_settings(mode="vcv", peep=25.0, p_max=20.0)


def test_bag_mask_ventilates_paralysis_only_through_an_airway(awake_engine, advance_time):
    engine = awake_engine
    engine.give_drug_bolus("Rocuronium", 0.8 * engine.patient.weight)
    engine.set_bag_mask_ventilation(True, rr=12.0, vt=0.6, p_max=20.0)
    advance_time(engine, 120.0, dt=0.25, monitors=False)
    # Residual contractions can move dead-space gas without effective ventilation.
    assert engine.state.mv < 0.5 * 12.0 * 0.6
    assert engine.resp.state.va < 0.1
    assert engine.resp.state.muscle_factor < 0.2
    assert engine.resp.state.drive_central > 0.95
    apneic_pao2 = engine.state.pao2

    engine.set_airway_mode("Mask")
    advance_time(engine, 60.0, dt=0.25, monitors=False)
    assert engine.state.mv > 5.0
    assert engine.state.vt > 400.0
    assert engine.state.pao2 > apneic_pao2 + 20.0
    # Machine spirometry reports the same bagged breaths that drive gas exchange.
    assert engine.vent.monitors.rr_total == pytest.approx(12.0)
    assert engine.vent.monitors.mv_exp == pytest.approx(engine.state.mv)


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["VCV", "MANUAL", "PCV"])
def test_breath_volumes_and_pressures_match_analytic_steady_state(mode, monkeypatch):
    """Exact single-compartment solutions with substantial trapped gas.

    VCV holds the delivered volume for its inspiratory pause; a bag breath is a
    half-sine flow whose pressure peaks before flow stops. Exhaled gas crosses
    the expiratory limb, which slows expiration and holds the Y-piece above PEEP.
    The nonlinear PEEP valve is tested separately.
    """
    monkeypatch.setattr(ventilator, "RISE_TIME", 0.0)
    monkeypatch.setattr(ventilator, "PEEP_VALVE", 0.0)
    compliance, resistance = 0.05, 30.0
    rr, tidal_volume, pressure = 20.0, 0.5, 15.0
    peep = 0.0 if mode == "MANUAL" else 5.0
    period = 60.0 / rr
    ti, te = period / 3.0, period * 2.0 / 3.0
    exhalation = math.exp(-te / ((resistance + CIRCUIT_RESISTANCE) * compliance))
    lung = RespiratoryMechanics(compliance=compliance, resistance=resistance)
    lung.viscoelastic_ratio = 0.0
    vent = AnesthesiaVentilator()
    vent.update_settings(rr=rr, tv=tidal_volume * 1000.0, peep=peep, ie="1:2",
                         mode="PCV" if mode == "PCV" else "VCV", p_insp=pressure)
    if mode in ("VCV", "MANUAL"):
        peak_volume = tidal_volume / (1.0 - exhalation)
        end_volume = peak_volume * exhalation
        # Integral of volume over inspiration; each flow pattern adds R x VT of pressure-time.
        volume_time = ti * (end_volume + tidal_volume / 2.0)
        if mode == "VCV":
            t_flow = ti * (1.0 - vent.settings.pause / 100.0)
            volume_time = t_flow * (end_volume + tidal_volume / 2.0) + (ti - t_flow) * peak_volume
            expected_peak = peep + peak_volume / compliance + resistance * tidal_volume / t_flow
        else:
            w = math.pi / ti
            theta = math.pi - math.atan(resistance * compliance * w)
            expected_peak = peep + (end_volume + tidal_volume / 2.0 * (1.0 - math.cos(theta))) / compliance + (
                resistance * tidal_volume / 2.0 * w * math.sin(theta)
            )
        inspiratory_area = volume_time / compliance + resistance * tidal_volume
        expected_plateau = math.nan if mode == "MANUAL" else peep + peak_volume / compliance
    else:
        filling = math.exp(-ti / (resistance * compliance))
        peak_volume = compliance * pressure * (1.0 - filling) / (1.0 - filling * exhalation)
        end_volume = peak_volume * exhalation
        expected_peak = peep + pressure
        expected_plateau = math.nan  # Short Ti and high resistance leave flow at end-inspiration.
        inspiratory_area = pressure * ti
    exhaled = peak_volume - end_volume
    expected_mean = peep + (inspiratory_area + CIRCUIT_RESISTANCE * exhaled) / period

    for _ in range(15):
        vent.step(7.0, lung, "bag" if mode == "MANUAL" else "vent", bag=(rr, tidal_volume))  # Steps span breaths.
    spirometry = vent.monitors
    assert spirometry.tv_exp == pytest.approx(exhaled * 1000.0, abs=1e-7)
    assert spirometry.auto_peep == pytest.approx(end_volume / compliance, abs=1e-8)
    assert spirometry.paw_peak == pytest.approx(expected_peak, abs=1e-8)
    assert spirometry.paw_plat == pytest.approx(expected_plateau, abs=1e-8, nan_ok=True)
    assert spirometry.paw_mean == pytest.approx(expected_mean, abs=1e-8)
    end_flow = end_volume / compliance / (resistance + CIRCUIT_RESISTANCE)
    assert spirometry.peep == pytest.approx(peep + CIRCUIT_RESISTANCE * end_flow, abs=1e-8)


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["VCV", "PCV"])
def test_viscoelastic_breaths_match_numerical_integration(mode, monkeypatch):
    """Exact segments with tissue stress relaxation agree with a fine numerical solution."""
    monkeypatch.setattr(ventilator, "PEEP_VALVE", 0.0)
    lung = RespiratoryMechanics(compliance=0.045, resistance=12.0)
    vent = AnesthesiaVentilator()
    vent.update_settings(rr=15.0, tv=500.0, peep=5.0, ie="1:2", mode=mode, p_insp=14.0, pause=20.0)
    for _ in range(20):
        vent.step(5.0, lung, "vent")  # 25 breaths

    elastance, tau = 1.0 / lung.compliance, lung.viscoelastic_tau
    e2 = lung.viscoelastic_ratio * elastance
    period = 4.0
    ti = period / 3.0
    t_flow = ti * 0.8
    flow = 0.5 / t_flow

    def rhs(t, x):
        phase = t % period
        if phase >= ti:
            vdot = -(elastance * x[0] + x[1]) / (lung.resistance + CIRCUIT_RESISTANCE)
        elif mode == "VCV":
            vdot = flow if phase < t_flow else 0.0
        else:
            drive = 14.0 * min(1.0, phase / ventilator.RISE_TIME)
            vdot = (drive - elastance * x[0] - x[1]) / lung.resistance
        return [vdot, e2 * vdot - x[1] / tau]

    split = t_flow if mode == "VCV" else ventilator.RISE_TIME
    bounds = [b for k in range(25) for b in (k * period, k * period + split, k * period + ti)]
    x = [0.0, 0.0]
    for start, end in zip(bounds, bounds[1:] + [25 * period], strict=True):
        x = solve_ivp(rhs, (start, end), x, method="DOP853", rtol=1e-11, atol=1e-13).y[:, -1]
    # Both end at the start of an inspiration.
    assert lung.volume == pytest.approx(x[0], abs=1e-7)
    assert lung.p2 == pytest.approx(x[1], abs=1e-7)


@pytest.mark.invariant
@pytest.mark.parametrize("compliance, resistance, rr", [(0.045, 12.0, 15.0), (0.02, 20.0, 20.0)])
def test_peep_valve_slows_early_exhalation_as_a_quadratic_drop(compliance, resistance, rr):
    """The linearized valve tracks a numerical solution with drop k Q^2 above PEEP.

    Early in exhalation the valve holds the airway well above PEEP, as Primus
    recordings show; with PEEP off it adds nothing.
    """
    peep, period = 5.0, 60.0 / rr
    ti = period / 3.0
    t_flow = ti * 0.8
    paws = {}
    for set_peep in (0.0, peep):
        lung = RespiratoryMechanics(compliance=compliance, resistance=resistance)
        vent = AnesthesiaVentilator()
        vent.update_settings(rr=rr, tv=500.0, peep=set_peep, ie="1:2", mode="VCV", pause=20.0, p_max=60.0)
        for _ in range(25):
            vent.step(period, lung, "vent")
        vent.step(ti + 0.1, lung, "vent")
        paws[set_peep] = vent.paw - set_peep

    elastance, tau = 1.0 / compliance, lung.viscoelastic_tau
    e2 = lung.viscoelastic_ratio * elastance
    r, k = resistance + CIRCUIT_RESISTANCE, ventilator.PEEP_VALVE

    def exhaled_flow(x):
        recoil = elastance * x[0] + x[1]
        return 2.0 * recoil / (r + math.sqrt(r * r + 4.0 * k * recoil))

    def rhs(t, x):
        phase = t % period
        vdot = -exhaled_flow(x) if phase >= ti else (0.5 / t_flow if phase < t_flow else 0.0)
        return [vdot, e2 * vdot - x[1] / tau]

    bounds = [b for n in range(25) for b in (n * period, n * period + t_flow, n * period + ti)]
    bounds += [25 * period, 25 * period + t_flow, 25 * period + ti, 25 * period + ti + 0.1]
    x = [0.0, 0.0]
    for start, end in itertools.pairwise(bounds):
        x = solve_ivp(rhs, (start, end), x, method="DOP853", rtol=1e-11, atol=1e-13).y[:, -1]
    q = exhaled_flow(x)
    assert lung.volume == pytest.approx(x[0], abs=1e-3)
    assert paws[peep] == pytest.approx(CIRCUIT_RESISTANCE * q + k * q * q, abs=0.05)
    assert paws[peep] > paws[0.0] + 1.0


@pytest.mark.clinical
def test_short_inspiratory_pause_overestimates_static_recoil():
    """Tissue stress relaxes during an end-inspiratory hold, so a longer pause
    measures a lower plateau, approaching static recoil (Jonson 1993)."""
    plateaus = {}
    for pause in (10.0, 50.0):
        lung = RespiratoryMechanics(compliance=0.05, resistance=10.0)
        vent = AnesthesiaVentilator()
        vent.update_settings(rr=12.0, tv=500.0, peep=5.0, ie="1:2", mode="VCV", pause=pause)
        for _ in range(10):
            vent.step(6.0, lung, "vent")
        plateaus[pause] = vent.monitors.paw_plat - vent.monitors.peep
    static = 0.5 / 0.05
    assert plateaus[10.0] > plateaus[50.0] > static
    # Measured compliance VT/(Pplat - PEEP) after the usual 10% pause is 5-15% low.
    assert 0.85 < static / plateaus[10.0] < 0.95


def test_pressure_support_follows_patient_triggers(awake_engine, advance_time):
    """Each patient effort triggers a breath that ends when flow falls to 25% of its peak."""
    engine = awake_engine
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(rr=0.0, vt=0.0, peep=8.0, ie="1:2", mode="CPAP", t_insp=0.2)
    engine.set_vent_power(True)
    advance_time(engine, 30.0, dt=0.5, monitors=False)
    cpap = engine.get_latest_state()
    unassisted_effort = engine.resp_mech.effort.amplitude
    unassisted_ti = engine.resp_mech.effort.ti
    # Unsupported: Ppeak comes from exhaling through the PEEP valve.
    assert cpap.vt > 400.0 and cpap.paw_peak < 12.0
    # Inspiration is the near-sinusoidal flow of quiet breathing, so it reverses
    # smoothly at the end of Ti instead of stopping abruptly. Gas left from the
    # last exhalation ends it slightly early through the inflation reflex.
    flows = []
    for _ in range(600):
        advance_time(engine, 0.01, dt=0.01, monitors=False)
        flows.append(engine.vent.flow)
    start = next(i for i in range(1, len(flows)) if flows[i - 1] <= 0.0 < flows[i])
    end = next(i for i in range(start, len(flows)) if flows[i] <= 0.0)
    ti, peak = (end - start) * 0.01, math.pi / 2.0 * sum(flows[start:end]) / (end - start)
    half_sine = [peak * math.sin(math.pi * (i - start) / (end - start)) for i in range(start, end)]
    effort = engine.resp_mech.effort
    assert ti == pytest.approx(min(effort.TI_FRACTION * effort.period, effort.TI_MAX), rel=0.05)
    assert max(abs(f - s) for f, s in zip(flows[start:end], half_sine, strict=True)) < 0.1 * peak

    engine.set_vent_settings(rr=0.0, vt=0.0, peep=8.0, ie="1:2", mode="PSV", p_support=10.0, t_insp=0.2)
    advance_time(engine, 30.0, dt=0.5, monitors=False)
    assert engine.state.rr == pytest.approx(engine.resp.state.rr, abs=0.5)
    # Support unloads the muscles and raises VT. An awake patient's inflation
    # reflex must not cap the assisted breath at their unassisted VT.
    assert engine.state.vt > 1.1 * cpap.vt
    assert engine.resp_mech.effort.amplitude < unassisted_effort
    assert engine.resp_mech.effort.ti < unassisted_ti
    assert engine.state.paw_peak == pytest.approx(18.0, abs=0.1)
    assert math.isnan(engine.state.paw_plat)

    peak = last = 0.0
    complete = False
    ratios = []
    for _ in range(1000):
        inspiring = engine.vent.inspiring
        advance_time(engine, 0.01, dt=0.01, monitors=False)
        if engine.vent.inspiring and not inspiring:
            complete = True
        if engine.vent.inspiring and complete:
            peak, last = max(peak, engine.vent.flow), engine.vent.flow
        elif inspiring and complete and peak > 0.0:
            ratios.append(last / peak)
            peak = 0.0
    assert ratios and all(0.25 <= ratio < 0.3 for ratio in ratios)


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.01, 0.1, 1.0])
def test_spontaneous_inflow_does_not_retain_the_expiratory_valve_load(dt):
    lung = RespiratoryMechanics()
    lung.effort.set_drive(30, 0.5)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode="CPAP", peep=5)
    for _ in range(round(12 / dt)):
        vent.step(dt, lung, "vent")
    checked = 0
    for _ in range(round(4 / dt)):
        vent.step(dt, lung, "vent", collect_samples=True)
        for _, _, paw, flow, _ in vent.samples:
            if flow > 0:
                # Before detection as well as afterward, inspired gas crosses
                # the inspiratory limb, not the loaded expiratory PEEP valve.
                assert paw == pytest.approx(5 - CIRCUIT_RESISTANCE * flow / 60, abs=0.05)
                checked += 1
    assert checked > 100


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.01, 0.1, 1.0])
def test_pressure_support_cycles_at_zero_flow_during_pressure_rise(dt):
    class ObservedVentilator(AnesthesiaVentilator):
        def _end_inspiration(self, segment, t):
            ends.append((self._active_breath.t, segment.flow(t)))
            super()._end_inspiration(segment, t)

    # Short, weak efforts reach an insensitive trigger late. If flow reverses
    # during pressurization, PSV must release pressure rather than keep rising.
    lung = RespiratoryMechanics()
    lung.effort.set_drive(60, 0.1)
    vent = ObservedVentilator()
    vent.update_settings(mode="PSV", rr=0, peep=5, p_support=1, trigger=20)
    ends: list[tuple[float, float]] = []
    for _ in range(round(5 / dt)):
        vent.step(dt, lung, "vent")
    assert len(ends) == 3
    for duration, flow in ends[1:]:
        assert 0.2 < duration < ventilator.RISE_TIME
        assert flow == pytest.approx(0.0, abs=1e-10)


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["VCV", "PCV"])
@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_mixed_breaths_use_all_expired_gas(awake_engine, advance_time, mode, dt):
    engine = awake_engine
    # Fix neural frequency while testing gas accounting, independent of CO2 feedback.
    engine.resp.hcvr_slope_baseline = 0.0
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(rr=6, vt=0.5, peep=5, ie="1:2", mode=mode, p_insp=12)
    engine.set_vent_power(True)
    advance_time(engine, 40.0, dt=dt, monitors=False)
    expired = 0.0
    mandatory_starts = 0
    previous = engine.vent._since_mandatory
    for _ in range(round(20 / dt)):
        engine.step(dt)
        expired += sum(max(0.0, -sample[1]) for sample in engine.vent.samples)
        mandatory_starts += engine.vent._since_mandatory < previous
        previous = engine.vent._since_mandatory
    assert mandatory_starts == 2  # Counting spontaneous breaths does not change mandatory timing.
    assert engine.state.rr == pytest.approx(12.0, abs=0.1)
    assert engine.state.mv == pytest.approx(expired * 3, rel=0.01)
    assert engine.state.va == pytest.approx(engine.state.mv - engine.state.rr * engine.resp.vd_deadspace, abs=0.01)

    # At 9/min some inflations start just as a spontaneous inspiration ends.
    # They join that breath, so no measured breath reports a near-zero VTe.
    engine.set_vent_settings(rr=9, vt=0.5, peep=5, ie="1:2", mode=mode, p_insp=12)
    started = breaths(engine, 60.0, dt)
    assert min(vte for _, _, vte in started) > 50.0


def test_inflation_ends_effort_at_tidal_volume_under_anesthesia_but_not_awake():
    durations = []
    for unconscious in (0.0, 1.0):
        lung = RespiratoryMechanics()
        lung.effort.unconscious = unconscious
        lung.effort.set_drive(12, 0.5)
        vent = AnesthesiaVentilator()
        vent.update_settings(mode="VCV", rr=12, tv=500, peep=5, ie="1:6", pause=10)
        for _ in range(100):
            vent.step(0.01, lung, "vent")
        durations.append(lung.effort.ti)
    assert durations[0] == pytest.approx(1.6)
    assert durations[1] < 0.7


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["SIMV-VC", "SIMV-PC", "SIMV-VG"])
@pytest.mark.parametrize("dt", [0.01, 0.1, 1.0])
def test_simv_early_triggers_preserve_the_set_mandatory_rate(mode, dt):
    lung = RespiratoryMechanics()
    lung.effort.set_drive(16.0, 0.5)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode=mode, rr=12, tv=500, peep=5, p_insp=10, p_support=5, t_insp=1)
    previous, mandatory, kinds = None, [], set()
    for i in range(round(150 / dt)):
        vent.step(dt, lung, "vent")
        if vent._breath is not previous:
            previous = vent._active_breath
            kinds.add(previous.kind)
            if previous.mandatory:
                mandatory.append((i + 1) * dt - previous.t)
    # A patient breathing faster than RR must not turn SIMV into assist-control.
    recent = mandatory[-10:]
    assert 60.0 * (len(recent) - 1) / (recent[-1] - recent[0]) == pytest.approx(12.0, abs=0.05)
    assert mandatory[1] < 5.0  # The first effort really did advance a mandatory breath.
    assert "PS" in kinds  # Compensation must leave room for supported spontaneous breaths.


@pytest.mark.invariant
def test_simv_effort_follows_delivered_pressure_and_recovers_when_assistance_stops(engine_factory, advance_time):
    endpoints = []
    for dt in (0.1, 1.0):
        engine = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
        engine.resp.hcvr_slope_baseline = 0.0
        engine.set_airway_mode("ETT")
        engine.set_vent_settings(mode="SIMV-PC", rr=12, vt=0.5, ie="1:2", peep=5,
                                 p_insp=5, p_support=0, t_insp=1.7)
        engine.set_vent_power(True)
        kinds = set()
        for _ in range(round(40 / dt)):
            advance_time(engine, dt, dt=dt, monitors=False)
            kinds.add(engine.vent._breath.kind)
        assert kinds == {"PC"}
        effort = engine.resp_mech.effort
        assert 2.0 < effort.support_pressure < 5.0
        endpoints.append((engine.state.vt, effort.ti, effort.amplitude, effort.support_pressure))
        support, amplitude = effort.support_pressure, effort.amplitude
        engine.set_vent_settings(mode="SIMV-PC", rr=12, vt=0.5, ie="1:2", peep=5,
                                 p_insp=10, p_support=0, t_insp=1.7)
        advance_time(engine, 20.0, dt=dt, monitors=False)
        assert effort.support_pressure > 1.5 * support
        assert effort.amplitude < amplitude
        engine.set_vent_power(False)
        advance_time(engine, 20.0, dt=dt, monitors=False)
        assert effort.support_pressure == pytest.approx(0.0, abs=1e-12)
        assert effort.ti == pytest.approx(1.6)
    assert endpoints[1][0] == pytest.approx(endpoints[0][0], abs=0.1)
    assert endpoints[1][1:] == pytest.approx(endpoints[0][1:], abs=0.01)

    # Configured PS must not alter effort when every breath is synchronized mandatory PC.
    ps_engine = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    ps_engine.resp.hcvr_slope_baseline = 0.0
    ps_engine.set_airway_mode("ETT")
    ps_engine.set_vent_settings(mode="SIMV-PC", rr=12, vt=0.5, ie="1:2", peep=5,
                                p_insp=5, p_support=20, t_insp=1.7)
    ps_engine.set_vent_power(True)
    advance_time(ps_engine, 40.0, dt=1.0, monitors=False)
    ps_effort = ps_engine.resp_mech.effort
    assert (ps_engine.state.vt, ps_effort.ti, ps_effort.amplitude, ps_effort.support_pressure) == pytest.approx(
        endpoints[1], abs=1e-7
    )


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["SIMV-VC", "SIMV-PC", "SIMV-VG"])
@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_awake_simv_synchronizes_existing_efforts_without_adding_a_second_tidal_volume(
    engine_factory, advance_time, mode, dt,
):
    # Start ventilation partway through the awake patient's respiratory cycle.
    # A narrow trigger window would split each later inspiration into PS
    # followed by a mandatory stroke, producing two pressure/flow peaks.
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
    advance_time(engine, 2.0, dt=dt, monitors=False)
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(mode=mode, rr=12, vt=0.5, ie="1:2", peep=5,
                             p_insp=15, p_support=5)
    engine.set_vent_power(True)
    advance_time(engine, 55.0, dt=dt, monitors=False)
    advance_time(engine, 5.0, dt=dt, monitors=True)
    expired = 0.0
    kinds = set()
    insp_hits = 0
    for _ in range(round(20 / dt)):
        engine.step(dt)
        expired += sum(max(0.0, -sample[1]) for sample in engine.vent.samples)
        b = engine.vent._breath
        kinds.add(b.kind)
        if b.inspiring and b.t > 0.5:
            insp_hits += 1
            assert engine.state.paw >= 4.5
            assert engine.state.flow >= -0.05
    assert insp_hits > 0
    assert kinds == {mode.removeprefix("SIMV-")}
    assert engine.state.rr == pytest.approx(12.0, abs=0.1)
    if mode != "SIMV-PC":
        assert engine.state.vt == pytest.approx(500.0, abs=30.0)
        assert engine.state.mv == pytest.approx(6.0, abs=0.3)
    assert engine.state.mv == pytest.approx(expired * 3.0, rel=0.02)
    assert 25.0 < engine.state.etco2 < 40.0

    if mode == "SIMV-VC" and dt == 0.1:
        engine.set_vent_settings(rr=6.0, vt=0.5, peep=5.0, ie="1:2", mode="SIMV-VC", p_support=5.0)
        advance_time(engine, 20.0, dt=0.1, monitors=False)
        started = breaths(engine, 60.0, dt=0.1)
        started_kinds = [kind for kind, _, _ in started]
        assert started_kinds.count("VC") == pytest.approx(6, abs=1)
        assert set(started_kinds) == {"VC", "PS"}
        assert engine.state.rr == pytest.approx(engine.resp.state.rr, abs=0.5)


@pytest.mark.parametrize("mode", ["SIMV-VC", "SIMV-PC", "SIMV-VG"])
def test_simv_handover_preserves_an_ongoing_supported_inspiration(engine_factory, advance_time, mode):
    engine = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True, baseline_rr=18.75
    )
    # An 8.75 s mandatory period opens its 5 s trigger window at 3.75 s,
    # during the supported breath that began near 3.2 s.
    engine.resp.hcvr_slope_baseline = 0.0
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(mode=mode, rr=60 / 8.75, vt=0.5, peep=5, ie="1:2",
                             p_insp=12, p_support=5, t_insp=1.7)
    engine.set_vent_power(True)
    handover_pressure = []
    previous, handovers = None, 0
    for _ in range(700):
        advance_time(engine, 0.01, dt=0.01, monitors=False)
        current = engine.vent._breath
        if current is not previous:
            if previous is not None and previous.kind == "PS" and current.mandatory:
                handovers += 1
            previous = current
        if 3.7 <= engine.state.time <= 3.9:
            handover_pressure.append(engine.state.paw)

    # The first complete synchronized breath includes gas from the patient's effort.
    assert handovers == 1
    assert engine.state.vt > 350.0
    if mode == "SIMV-VC":
        assert engine.state.vt <= 550.0  # Adding a second set VT overinflates this breath.
    else:
        assert engine.state.vt < 650.0
        assert min(handover_pressure) > 8.0  # Preserve pressure while changing controllers.


def test_volume_guarantee_restores_tidal_volume_three_cmh2o_per_breath(awake_engine, advance_time):
    """GE PCV-VG changes inspiratory pressure by at most 3 cmH2O per breath."""
    engine = awake_engine
    engine.set_airway_mode("ETT")
    engine.give_drug_bolus("Rocuronium", 0.8 * engine.patient.weight)
    engine.set_vent_settings(rr=12.0, vt=0.45, peep=5.0, ie="1:2", mode="PCV-VG")
    engine.set_vent_power(True)
    advance_time(engine, 120.0, dt=0.5, monitors=False)
    assert engine.state.vt == pytest.approx(450.0, rel=0.02)

    engine.resp_mech.reference_compliance /= 2.0
    started = breaths(engine, 60.0, dt=0.5)
    peaks = [peak for _, peak, _ in started]
    assert started[1][2] < 300.0
    assert max(b - a for a, b in itertools.pairwise(peaks)) <= 3.0 + 1e-9
    assert started[-1][2] == pytest.approx(450.0, rel=0.02)


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.01, 0.1, 1.0])
def test_vcv_pressure_limit_remains_active_during_the_pause(dt):
    lung = RespiratoryMechanics(compliance=0.03)
    lung.effort.set_drive(12, 0.5)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode="VCV", rr=12, tv=500, peep=5, ie="1:1", pause=60, p_max=18)
    samples = []
    for _ in range(round(3 / dt)):
        vent.step(dt, lung, "vent", collect_samples=True)
        samples.extend(vent.samples)
    # Flow delivery ends at 1 s; as muscle pressure relaxes during the pause,
    # the pressure limit releases gas rather than holding a rising Paw.
    elapsed, pause = 0.0, []
    for sample in samples:
        elapsed += sample[0]
        if 1 < elapsed < 2.5:
            pause.append(sample)
    assert max(s[2] for s in samples) <= 18 + 1e-9
    assert any(s[2] == pytest.approx(18) and s[3] < -1 for s in pause)
    assert sum(s[1] for s in samples) == pytest.approx(lung.volume, abs=1e-10)


@pytest.mark.invariant
@pytest.mark.parametrize("edit", [{"p_max": 20}, {"peep": 20}])
@pytest.mark.parametrize("dt", [0.01, 0.1, 1.0])
def test_volume_guarantee_rechecks_pressure_headroom_before_the_next_breath(edit, dt):
    lung = RespiratoryMechanics(compliance=0.02)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode="PCV-VG", rr=12, tv=500, peep=5, p_max=40)
    for _ in range(round(32 / dt)):
        vent.step(dt, lung, "vent")
    assert vent._vg_pressure is not None and vent._vg_pressure > 25
    vent.update_settings(**edit)  # Edit during expiration, after pressure adaptation.
    for _ in range(round(4 / dt)):
        vent.step(dt, lung, "vent")
    assert vent._active_breath.kind == "VG" and vent.inspiring
    assert vent.paw == pytest.approx(vent.settings.p_max - 5, abs=1e-9)
    assert vent._active_breath.target == pytest.approx(vent.settings.p_max - 5 - vent.settings.peep)


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.01, 0.1, 1.0])
def test_zero_bag_rate_allows_spontaneous_breathing_without_a_manual_stroke(dt):
    lung = RespiratoryMechanics()
    vent = AnesthesiaVentilator()
    vent.step(5, lung, "bag", bag=(0, 0.5))
    assert vent._breath is None and vent.flow == 0
    lung.effort.set_drive(12, 0.5)
    for _ in range(round(20 / dt)):
        vent.step(dt, lung, "bag", bag=(0, 0.5))
    assert vent._breath is None
    assert vent.monitors.rr_total == pytest.approx(12, abs=0.1)
    assert 450 < vent.monitors.tv_exp < 550


def test_kinked_tube_reaches_pmax_and_alarms_low_volume(awake_engine, advance_time):
    engine = awake_engine
    engine.set_airway_mode("ETT")
    engine.give_drug_bolus("Rocuronium", 0.8 * engine.patient.weight)
    engine.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV", p_max=30.0)
    engine.set_vent_power(True)
    advance_time(engine, 60.0, dt=0.1, monitors=False)
    assert engine.state.vt == pytest.approx(500.0, rel=0.01)
    assert "VTe" not in engine.state.alarms

    pit_base = engine.state.pit
    engine.set_airway_obstruction(1.0)
    engine.set_bronchospasm(1.0)
    advance_time(engine, 40.0, dt=0.1, monitors=False)
    assert engine.state.paw_peak == pytest.approx(30.0, abs=0.01)
    assert engine.state.pit <= pit_base + 1.5
    assert engine.state.vt < 450.0
    assert engine.vent.monitors.rr_total == 0.0
    assert engine.vent.pressure_limited
    assert engine.state.alarms["VTe"]["low"]


@pytest.mark.parametrize("mode", ["VCV", "PCV"])
def test_engine_uses_measured_tidal_volume_for_gas_exchange(awake_engine, advance_time, mode):
    engine = awake_engine
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode=mode, p_insp=15.0)
    engine.set_vent_power(True)
    engine.give_drug_bolus("Rocuronium", 0.8 * engine.patient.weight)
    engine.resp_mech.reference_compliance = 0.025
    advance_time(engine, 0.1, dt=0.1, monitors=False)
    assert engine.state.vt == engine.vent.monitors.tv_exp == 0.0
    # Waning efforts vary the first breaths until block is complete.
    advance_time(engine, 180.0, dt=0.5, monitors=False)
    measured_vt_l = engine.vent.monitors.tv_exp / 1000.0
    assert engine.resp.state.apnea
    assert engine.state.vt == pytest.approx(measured_vt_l * 1000.0)
    assert engine.state.mv == pytest.approx(measured_vt_l * 12.0)
    assert engine.state.va == pytest.approx(max(0.0, measured_vt_l - engine.resp.vd_deadspace) * 12.0)


@pytest.mark.clinical
def test_plateau_compliance_scales_with_lung_size_and_bmi(engine_factory, advance_time):
    """VT/(Pplat - PEEP) at PEEP 5 for a 170 cm, 70 kg man lies in the interquartile
    range of Dräger Primus recordings at PEEP 4-6 (VitalDB n=1013 cohort: 40.6-55.3 mL/cmH2O).
    It rises with lung size and falls with BMI (Pelosi 1998)."""

    def plateau_compliance(**patient):
        engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, **patient)
        advance_time(engine, 30.0, dt=0.1, monitors=False)
        s = engine.state
        return s.vt / (s.paw_plat - s.peep)

    typical = plateau_compliance()
    assert 40.6 < typical < 55.3
    assert plateau_compliance(sex="female", height=160, weight=56) < typical
    assert plateau_compliance(height=170, weight=90) < typical < plateau_compliance(height=190, weight=80)


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["VCV", "PCV", "PSV", "CPAP"])
def test_peep_changes_preserve_gas_volume_and_breath_timing_across_step_sizes(mode):
    endpoints = []
    for dt in (0.01, 0.1, 1.0):
        lung = RespiratoryMechanics()
        if mode in ("PSV", "CPAP"):
            lung.effort.set_drive(12, 0.5)
        vent = AnesthesiaVentilator()
        vent.update_settings(mode=mode, rr=12, tv=500, peep=5, p_insp=15, p_support=8)
        vent.step(0.5, lung, "vent", collect_samples=True)
        assert vent.inspiring
        pressure = vent.paw
        vent.update_settings(peep=15)
        vent.step(0.01, lung, "vent", collect_samples=True)
        # A setting edit must not translate the inspiratory pressure trace.
        assert abs(vent.paw - pressure) < 0.5
        assert lung.peep == 5
        for peep in (15, 0, 8):
            vent.update_settings(peep=peep)
            for _ in range(round(10 / dt)):
                before = vent.volume
                vent.step(dt, lung, "vent", collect_samples=True)
                assert vent.volume - before == pytest.approx(sum(row[1] for row in vent.samples), abs=1e-11)
                assert vent._peep() == lung.peep
            endpoints.append((dt, peep, vent.volume, lung.p2, vent.monitors.tv_exp, vent.breath_count))
    for i in range(3):
        reference = endpoints[i][2:]
        for j in (3, 6):
            assert endpoints[i + j][2:] == pytest.approx(reference, abs=1e-7)


def test_plateau_requires_settled_flow_and_relaxed_patient():
    plateaus = []
    for resistance in (5.0, 80.0):
        lung = RespiratoryMechanics(resistance=resistance)
        vent = AnesthesiaVentilator()
        vent.update_settings(mode="PCV", rr=6, peep=5, p_insp=15, ie="1:1")
        vent.step(30, lung, "vent")
        plateaus.append(vent.monitors.paw_plat)
        assert vent.monitors.paw_peak == pytest.approx(20)
    assert plateaus[0] == pytest.approx(20)
    assert math.isnan(plateaus[1])

    # A VCV pause stops flow, but ongoing inspiratory effort lowers Paw.
    lung = RespiratoryMechanics()
    lung.effort.set_drive(12, 0.5)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode="VCV", rr=12, peep=5, tv=300, ie="1:4", pause=20)
    vent.step(5.01, lung, "vent")
    assert math.isnan(vent.monitors.paw_plat)


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["SIMV-VC", "SIMV-PC", "SIMV-VG", "PSV", "CPAP"])
def test_untriggered_breaths_are_measured_without_receiving_support(mode):
    endpoints = []
    for dt in (0.01, 0.1, 1.0):
        lung = RespiratoryMechanics()
        lung.effort.set_drive(18, 0.25)
        vent = AnesthesiaVentilator()
        vent.update_settings(mode=mode, rr=3 if mode.startswith("SIMV") else 0,
                             peep=5, tv=500, p_insp=8, p_support=5, trigger=20, t_insp=0.5)
        max_paw = 0.0
        for step in range(round(58 / dt)):
            vent.step(dt, lung, "vent")
            assert vent._breath is None or vent._breath.kind != "PS"
            if step * dt >= 50.0:
                max_paw = max(max_paw, vent.paw)
        m = vent.monitors
        assert m.rr_total == pytest.approx(18, abs=0.1)
        assert 200 < m.tv_exp < 260
        assert vent.breath_count == 17
        if mode in ("PSV", "CPAP"):
            # Exhaling through the circuit raises Paw above PEEP even when untriggered.
            assert max_paw > 5.4
        endpoints.append((m.rr_total, m.tv_exp, m.mv_exp, lung.volume))
    for endpoint in endpoints[1:]:
        assert endpoint == pytest.approx(endpoints[0], abs=1e-7)


@pytest.mark.parametrize("mode", ["SIMV-VC", "SIMV-PC", "SIMV-VG"])
def test_simv_zero_rate_allows_only_patient_triggered_breaths(mode):
    lung = RespiratoryMechanics()
    vent = AnesthesiaVentilator()
    vent.update_settings(mode=mode, rr=0, tv=500, peep=5, p_support=8)
    vent.step(10, lung, "vent")
    assert vent._breath is None
    assert vent.flow == pytest.approx(0)
    assert vent.monitors.tv_exp == 0
    lung.effort.set_drive(18, 0.5)
    for _ in range(200):
        vent.step(0.1, lung, "vent")
        assert vent._breath is None or (vent._breath.kind == "PS" and not vent._breath.mandatory)
    assert vent.monitors.rr_total == pytest.approx(18, abs=0.1)
    assert vent.monitors.tv_exp > 400


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["SIMV-VC", "SIMV-PC", "SIMV-VG", "PSV"])
def test_sensitive_trigger_catches_first_effort_within_the_same_step(mode):
    endpoints = []
    for dt in (0.001, 0.01, 0.1, 1.0):
        lung = RespiratoryMechanics()
        lung.effort.set_drive(12, 0.5)
        vent = AnesthesiaVentilator()
        vent.update_settings(mode=mode, rr=0, peep=5, p_support=8, trigger=0.2)
        for _ in range(round(1 / dt)):
            vent.step(dt, lung, "vent")
        assert vent._breath is not None and vent._breath.kind == "PS"
        assert vent.paw == pytest.approx(13)
        endpoints.append((vent._breath.t, lung.volume, lung.p2, vent.flow))
    for endpoint in endpoints[1:]:
        assert endpoint == pytest.approx(endpoints[0], abs=1e-10)


@pytest.mark.invariant
def test_bag_pressure_limit_caps_manual_breaths_across_step_sizes():
    endpoints = []
    for dt in (0.01, 0.1, 1.0):
        lung = RespiratoryMechanics(resistance=50.0)
        vent = AnesthesiaVentilator()
        for _ in range(round(30 / dt)):
            vent.step(dt, lung, "bag", bag=(12.0, 0.5), bag_p_max=20.0)
        m = vent.monitors
        assert m.paw_peak == pytest.approx(20.0, abs=1e-6)
        assert 300.0 < m.tv_exp < 420.0
        assert vent.pressure_limited
        endpoints.append((m.paw_peak, m.tv_exp, m.mv_exp, lung.volume))
    for endpoint in endpoints[1:]:
        assert endpoint == pytest.approx(endpoints[0], abs=1e-7)

    lung = RespiratoryMechanics(resistance=50.0)
    vent = AnesthesiaVentilator()
    for _ in range(300):
        vent.step(0.1, lung, "bag", bag=(12.0, 0.5), bag_p_max=45.0)
    assert vent.monitors.paw_peak > 30.0
    assert vent.monitors.tv_exp == pytest.approx(500.0, rel=0.02)
    assert not vent.pressure_limited

    for bad in (-5.0, math.nan):
        with pytest.raises(ValueError):
            vent.step(0.1, lung, "bag", bag=(12.0, 0.5), bag_p_max=bad)


def test_apl_limits_manual_bagging_with_an_obstructed_airway(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1), start=True)
    engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
    engine.set_vent_power(False)
    engine.set_airway_mode("ETT")
    engine.set_airway_obstruction(0.9)
    engine.set_bag_mask_ventilation(True, rr=12.0, vt=0.5)
    advance_time(engine, 35.0, dt=0.1, monitors=False)
    assert engine.state.paw_peak == pytest.approx(0.0, abs=0.1)
    assert engine.state.vt < 5.0
    assert engine.state.rr == 0.0
    assert engine.state.alarms["RR"]["low"] is True

    engine.set_apl_valve(20.0)
    advance_time(engine, 35.0, dt=0.1, monitors=False)
    assert engine.state.paw_peak == pytest.approx(20.0, abs=0.1)
    assert 40.0 < engine.state.vt < 80.0
    assert engine.vent.pressure_limited

    engine.set_apl_valve(40.0)
    advance_time(engine, 30.0, dt=0.1, monitors=False)
    assert engine.state.paw_peak == pytest.approx(40.0, abs=0.1)
    assert 90.0 < engine.state.vt < 130.0
    pressurized_volume = engine.state.vt

    engine.set_apl_valve(0.0)
    advance_time(engine, 30.0, dt=0.1, monitors=False)
    assert engine.state.paw_peak == pytest.approx(0.0, abs=0.1)
    assert engine.state.vt < 0.5 * pressurized_volume

    engine.set_vent_settings(mode="PCV", rr=12.0, vt=0.5, peep=5.0, ie="1:2", p_insp=15.0)
    engine.set_vent_power(True)
    advance_time(engine, 30.0, dt=0.1, monitors=False)
    assert engine.state.peep == pytest.approx(5.0, abs=0.2)
    assert engine.state.paw_peak == pytest.approx(20.0, abs=0.2)


@pytest.mark.parametrize("mode,passive", [
    ("VCV", True), ("PCV", True), ("PCV-VG", True),
    ("VCV", False), ("PCV", False), ("PCV-VG", False),
    ("SIMV-VC", False), ("SIMV-PC", False), ("SIMV-VG", False),
    ("PSV", False), ("CPAP", False),
])
def test_displayed_waveforms_follow_mode_control_and_actual_gas_movement(awake_engine, advance_time, mode, passive):
    engine = awake_engine
    engine.resp.hcvr_slope_baseline = 0.0
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(mode=mode, rr=12, vt=0.5, ie="1:2", peep=5, p_insp=12, p_support=8)
    engine.set_vent_power(True)
    if passive:
        engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
    warmup_s = 60.0 if passive else 20.0
    advance_time(engine, warmup_s - 5.0, dt=0.5, monitors=False)
    advance_time(engine, 5.0, dt=0.5, monitors=True)

    start_volume, previous_flow = engine.state.volume, engine.state.flow
    integrated, positive_time, rises = 0.0, 0.0, []
    above = engine.state.capno_co2 > 15.0
    low, high, checked, washout_hits = 60.0, 0.0, 0, 0
    for _ in range(750):
        engine.step(0.01)
        state, breath = engine.state, engine.vent._breath
        integrated += 0.01 * (previous_flow + state.flow) / 120.0
        previous_flow = state.flow
        low, high = min(low, state.capno_co2), max(high, state.capno_co2)
        if state.capno_co2 > 15.0 and not above:
            rises.append(state.time)
        above = state.capno_co2 > 15.0
        positive_time = positive_time + 0.01 if state.flow > 0.5 else 0.0
        # Analyzer delay can leave CO2 at the start of inspiration, but a
        # sustained inflow must wash it back to the inspired baseline.
        if positive_time > 0.7:
            washout_hits += 1
            assert state.capno_co2 < 1.0
        if mode in ("PSV", "CPAP") or not breath.inspiring:
            continue
        if breath.kind == "VC" and 0.2 < breath.t < breath.flow_end - 0.08:
            assert state.flow == pytest.approx(60.0 * breath.target / breath.flow_end, abs=0.05)
            checked += 1
        elif breath.kind in ("PC", "VG") and breath.t > RISE_TIME + 0.2:
            assert state.paw == pytest.approx(breath.peep + breath.target, abs=0.05)
            if passive:
                assert state.flow > -0.05  # Passive pressure breaths fill until cycling.
            checked += 1
    assert washout_hits > 0
    assert low < 1.0 and high > 20.0
    assert len(rises) >= 2
    assert 60.0 * (len(rises) - 1) / (rises[-1] - rises[0]) == pytest.approx(engine.state.rr, abs=0.2)
    # The displayed flow and volume must describe the same gas movement.
    assert integrated == pytest.approx(engine.state.volume - start_volume, abs=0.005)
    if mode not in ("PSV", "CPAP"):
        assert checked > 100


@pytest.mark.parametrize("bagging", [False, True])
def test_closed_apl_traps_fresh_gas_and_depresses_circulation(engine_factory, advance_time, bagging):
    """Closing the APL valve traps continuous FGF and depresses MAP whether spontaneous or bagging."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    if bagging:
        engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
    engine.set_vent_power(False)
    engine.set_airway_mode("ETT")
    engine.set_fgf(10.0, 0.0)
    engine.set_apl_valve(70.0)
    base_map = engine.state.map
    if bagging:
        engine.set_bag_mask_ventilation(True, rr=12.0, vt=0.5)
    advance_time(engine, 45.0, dt=0.5, monitors=False)
    assert engine.state.map < 0.70 * base_map
    if bagging:
        assert engine.state.peep > 40.0
        assert engine.state.paw_peak > 65.0
        assert engine.state.alarms["Ppeak"]["high"] is True
    else:
        assert engine.state.peep > 45.0 and engine.state.paw_mean > 45.0
        engine.set_airway_mode("Mask")
        engine.set_mask_seal(0.5)
        advance_time(engine, 5.0, dt=0.5, monitors=False)
        assert engine.state.peep == pytest.approx(10.0, abs=0.5)

    engine.set_apl_valve(0.0)
    advance_time(engine, 10.0, dt=0.5, monitors=False)
    assert engine.state.peep == pytest.approx(0.0, abs=0.2 if bagging else 0.05)


def test_routine_apl_builds_peep_and_mask_leak_lowers_bag_paw_and_vt(engine_factory, advance_time):
    """Routine APL 20-25 cmH2O yields modest PEEP and full VT, while a loose mask lowers Paw and VT."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=1), start=True)
    engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
    engine.set_vent_power(False)
    engine.set_airway_mode("Mask")
    engine.set_fgf(10.0, 0.0)
    engine.set_bag_mask_ventilation(True, rr=12.0, vt=0.5, p_max=20.0)
    advance_time(engine, 40.0, dt=0.2, monitors=False)
    assert engine.state.peep < 2.0
    assert 10.0 < engine.state.paw_peak <= 20.5
    assert 450.0 < engine.state.vt < 550.0

    # Raising APL to 25 cmH2O builds ~5 cmH2O baseline PEEP while maintaining full VT.
    engine.set_apl_valve(25.0)
    advance_time(engine, 20.0, dt=0.2, monitors=False)
    assert 3.5 < engine.state.peep < 7.0
    assert 450.0 < engine.state.vt < 550.0

    # A 50% facemask leak with obstruction reduces displayed Paw and VT rather than dividing APL by seal.
    obs_tight = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=1), start=True)
    obs_tight.give_drug_bolus("roc", 0.8 * obs_tight.patient.weight)
    obs_tight.set_vent_power(False)
    obs_tight.set_airway_mode("Mask")
    obs_tight.set_fgf(10.0, 0.0)
    obs_tight.set_airway_obstruction(0.8)
    obs_tight.set_bag_mask_ventilation(True, rr=12.0, vt=0.5, p_max=20.0)
    obs_loose = copy.deepcopy(obs_tight)
    obs_loose.set_mask_seal(0.5)
    advance_time(obs_tight, 30.0, dt=0.2, monitors=False)
    advance_time(obs_loose, 30.0, dt=0.2, monitors=False)
    assert obs_tight.state.paw_peak == pytest.approx(20.0, abs=0.5)
    assert obs_loose.state.paw_peak <= 10.5
    assert obs_loose.state.vt < 0.65 * obs_tight.state.vt


def test_apl_controls_spontaneous_circuit_pressure(engine_factory, advance_time):
    """Spontaneous APL valve sets circuit CPAP/PEEP across both Mask and ETT."""
    engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    engine.set_airway_mode("Mask")
    engine.set_fgf(8.0, 0.0)
    engine.set_apl_valve(10.0)
    advance_time(engine, 15.0, dt=0.5, monitors=False)
    assert engine.state.peep == pytest.approx(10.0, abs=0.5)

    engine.set_airway_mode("ETT")
    engine.set_apl_valve(0.0)
    engine.set_bag_mask_settings(rr=12.0, vt=0.5)
    advance_time(engine, 15.0, dt=0.5, monitors=False)
    assert engine.state.peep == pytest.approx(0.0, abs=0.2)

    peeps = []
    for apl in (15.0, 20.0, 30.0):
        engine.set_apl_valve(apl)
        advance_time(engine, 15.0, dt=0.5, monitors=False)
        peeps.append(engine.state.peep)
    assert peeps[0] == pytest.approx(15.0, abs=0.5)
    assert peeps[1] == pytest.approx(20.0, abs=0.5)
    assert peeps[2] > 24.0


def test_pcv_vg_adapts_upward_across_facemask_leak(engine_factory, advance_time):
    """PCV-VG adapts inspiratory pressure upward across a facemask leak to restore target VT."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=1), start=True)
    base.give_drug_bolus("roc", 70.0)
    base.set_airway_mode("Mask")
    base.set_mask_seal(0.75)
    base.set_vent_power(True)
    delivered_vt = {}
    for mode in ("PCV", "PCV-VG"):
        model = copy.deepcopy(base)
        model.set_vent_settings(rr=12, vt=0.45, peep=5.0, ie="1:2", mode=mode, p_insp=12.0)
        advance_time(model, 45.0, dt=0.2, monitors=False)
        delivered_vt[mode] = model.state.vt
    assert delivered_vt["PCV-VG"] > delivered_vt["PCV"] + 30.0
    assert delivered_vt["PCV-VG"] == pytest.approx(450.0, abs=25.0)


@pytest.mark.invariant
def test_reservoir_depletion_caps_delivery_holds_vg_pressure_and_clamps_vacuum(
    engine_factory, advance_time,
):
    """Partially depleted reservoir caps VCV/PCV/PCV-VG, holds VG pressure without ratcheting,
    clamps negative Paw via relief valve, and accepts high fresh flow with an empty reservoir."""
    delivered = []
    for mode in ("VCV", "PCV", "PCV-VG"):
        lung = RespiratoryMechanics()
        vent = AnesthesiaVentilator()
        vent.update_settings(mode=mode, rr=12, tv=600, peep=5, p_insp=15)
        for _ in range(200):
            vent.step(0.1, lung, "vent", reservoir_volume=0.25)
        delivered.append(vent.monitors.tv_exp)
    assert delivered == pytest.approx([250.0, 250.0, 250.0], abs=2.0)

    # Depleted PCV-VG breath preserves _vg_pressure instead of ratcheting to ceiling.
    vg_lung = RespiratoryMechanics()
    vg_vent = AnesthesiaVentilator()
    vg_vent.update_settings(mode="PCV-VG", rr=12, tv=500, peep=5, p_max=35)
    for _ in range(100):
        vg_vent.step(0.1, vg_lung, "vent")
    vg_before = vg_vent._vg_pressure
    for _ in range(100):
        vg_vent.step(0.1, vg_lung, "vent", reservoir_volume=0.0)
    assert vg_vent._vg_pressure == pytest.approx(vg_before)

    # Empty circuit reservoir under zero fresh gas flow clamps negative spontaneous airway pressure via relief valve.
    starved = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    starved.set_airway_mode("ETT")
    starved.set_vent_settings(rr=0, vt=0.0, peep=0.0, ie="1:2", mode="CPAP")
    starved.set_vent_power(True)
    starved.set_fgf(0.0, 0.0, 0.0)
    starved.circuit.reservoir_volume = 0.0
    min_paw = 0.0
    for _ in range(60):
        advance_time(starved, 0.5, dt=0.5, monitors=False)
        min_paw = min(min_paw, starved.state.paw)
    assert -10.5 <= min_paw < -1.0

    # High fresh flow sustains VCV with an empty reservoir.
    lung = RespiratoryMechanics()
    vent2 = AnesthesiaVentilator()
    vent2.update_settings(mode="VCV", rr=12, tv=500, peep=5, ie="1:2")
    for _ in range(20):
        vent2.step(1.0, lung, "vent", bellows_fraction=0.0, reservoir_volume=0.0, fresh_flow_l_s=0.3)
    assert vent2.monitors.tv_exp > 350.0
    assert not math.isnan(vent2.monitors.paw_plat)


@pytest.mark.invariant
@pytest.mark.parametrize("case", ["vcv_engine_3_5", "vcv_unit_2_5", "spont_unit_2_5"])
def test_bradypnea_preserves_ventilation_without_apnea_wipeout(engine_factory, advance_time, case):
    """Low mandatory or spontaneous breathing rates retain ventilation readouts without premature apnea wipeout."""
    if case == "vcv_engine_3_5":
        slow_vent = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
        slow_vent.give_drug_bolus("roc", 70.0)
        slow_vent.set_vent_settings(rr=3.5, vt=0.55, peep=5.0, ie="1:2", mode="VCV")
        advance_time(slow_vent, 40.0, dt=0.5, monitors=False)
        va_samples = []
        for _ in range(40):
            advance_time(slow_vent, 0.5, dt=0.5, monitors=False)
            va_samples.append(slow_vent.state.va)
        assert min(va_samples) > 1.0
    elif case == "vcv_unit_2_5":
        lung = RespiratoryMechanics()
        vent = AnesthesiaVentilator()
        vent.update_settings(mode="VCV", rr=2.5, tv=600, peep=5, ie="1:2")
        for _ in range(90):
            vent.step(1.0, lung, "vent")
        assert vent.monitors.tv_exp > 500.0
        assert vent.monitors.rr_total == pytest.approx(2.5, abs=0.4)
    else:
        lung_b = RespiratoryMechanics()
        vent_b = AnesthesiaVentilator()
        vent_b.is_on = False
        for i in range(500):
            rr_spont = 12.0 if i < 100 else 2.5
            lung_b.effort.set_drive(rr_spont, 0.45)
            vent_b.step(0.1, lung_b, "spontaneous")
        assert vent_b.monitors.rr_total > 1.5 and vent_b.monitors.mv_exp > 0.5


@pytest.mark.invariant
def test_peep_drop_while_paralyzed_does_not_false_trigger_psv(engine_factory, advance_time):
    """Dropping PEEP during apnea on PSV does not false-trigger a pressure-support breath."""
    paralyzed = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=1), start=True)
    paralyzed.give_drug_bolus("roc", 70.0)
    paralyzed.vent.update_settings(mode="PSV", rr=0, peep=10.0, p_support=12.0, trigger=1.0)
    advance_time(paralyzed, 40.0, dt=0.5, monitors=False)
    breaths_0 = paralyzed.vent.breath_count
    paralyzed.vent.update_settings(mode="PSV", rr=0, peep=0.0, p_support=12.0, trigger=1.0)
    advance_time(paralyzed, 5.0, dt=0.2, monitors=False)
    assert paralyzed.vent.breath_count == breaths_0


@pytest.mark.invariant
def test_spontaneous_efforts_during_vcv_do_not_pump_phantom_frc(engine_factory, advance_time):
    """Spontaneous efforts during VCV do not pump phantom end-expiratory FRC growth."""
    vcv = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    vcv.set_airway_mode("ETT")
    vcv.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    vcv.set_vent_power(True)
    vcv.set_fgf(0.0, 8.0)
    pos_df = 0.0
    prev_frc = vcv.aeration.frc
    for _ in range(300):
        advance_time(vcv, 1.0, dt=1.0, monitors=False)
        df = vcv.aeration.frc - prev_frc
        if df > 0.0:
            pos_df += df
        prev_frc = vcv.aeration.frc
    assert pos_df / 5.0 < 0.15


@pytest.mark.invariant
def test_alveolar_ventilation_applies_dead_space_per_breath():
    """alveolar_ventilation subtracts dead space per breath rather than from pooled MV."""
    lung = RespiratoryMechanics(compliance=0.05, resistance=2.0)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode="VCV", rr=15.0, tv=80.0, peep=0.0, ie="1:2")
    # Alternate 4 s sub-dead-space breaths (80 mL) with 4 s deep breaths (600 mL).
    for _ in range(6):
        vent.update_settings(tv=80.0)
        vent.step(4.0, lung, "vent")
        vent.update_settings(tv=600.0)
        vent.step(4.0, lung, "vent")
    dead_space_l = 0.15
    pooled_va = vent.monitors.mv_exp - vent.monitors.rr_total * dead_space_l
    per_breath_va = vent.alveolar_ventilation(dead_space_l)
    # Sub-dead-space breaths contribute zero VA, so per-breath VA exceeds pooled MV - RR*Vd
    # and matches the deep-breath alveolar exchange rate (7.5/min * (0.60 - 0.15) L = 3.375 L/min).
    assert per_breath_va > pooled_va + 0.45
    assert per_breath_va == pytest.approx(60.0 * (0.60 - dead_space_l) / 8.0, abs=0.08)


@pytest.mark.invariant
def test_interposed_spontaneous_breaths_preserve_va_ppeak_and_etco2(engine_factory, advance_time):
    """Interposed spontaneous breaths on VCV never invert Pplat > Ppeak, drop VA, or fire LOW EtCO2."""
    mh = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        start=True,
    )
    mh.set_vent_settings(mode="VCV", rr=6.0, vt=0.6, peep=5.0, ie="1:2", p_max=50.0)
    mh.start_malignant_hyperthermia()
    advance_time(mh, 460.0, dt=1.0, monitors=False)
    advance_time(mh, 20.0, dt=1.0, monitors=True)
    assert mh.vent.monitors.rr_total > 6.5
    plat_hits = 0
    for _ in range(40):
        mh.step(0.5)
        assert mh.state.va > 1.0
        if not math.isnan(mh.state.paw_plat):
            plat_hits += 1
            assert mh.state.paw_peak >= mh.state.paw_plat - 0.1
        assert mh.state.alarms["EtCO2"]["high"] is True
        assert mh.state.alarms["EtCO2"]["low"] is False
    assert plat_hits > 0


@pytest.mark.invariant
def test_apnea_clears_stale_vte_and_obstructed_subthreshold_breaths_do_not_merge():
    """Apnea timeout clears stale pre-apnea VTe history, and severely obstructed sub-threshold
    spontaneous breaths do not accumulate across cycles into a phantom large VTe."""
    lung = RespiratoryMechanics()
    vent = AnesthesiaVentilator()
    lung.effort.set_drive(12.0, 0.5)
    for _ in range(40):
        vent.step(0.5, lung, "spontaneous")
    assert 400.0 < vent.monitors.tv_exp < 600.0

    lung.effort.set_drive(0.0, 0.0)
    for _ in range(50):
        vent.step(0.5, lung, "spontaneous")
    assert vent.monitors.rr_total == 0.0 and vent.monitors.tv_exp == 0.0

    lung.effort.set_drive(12.0, 0.5)
    max_vt = 0.0
    for _ in range(30):
        vent.step(0.5, lung, "spontaneous")
        max_vt = max(max_vt, vent.monitors.tv_exp)
    assert 350.0 < max_vt < 650.0

    obs_lung = RespiratoryMechanics(resistance=1200.0)
    obs_vent = AnesthesiaVentilator()
    obs_lung.effort.set_drive(18.0, 0.5)
    obs_max_vt = 0.0
    for _ in range(80):
        obs_vent.step(0.5, obs_lung, "spontaneous")
        obs_max_vt = max(obs_max_vt, obs_vent.monitors.tv_exp)
    assert obs_max_vt == 0.0


def test_manual_bag_squeeze_caps_ti_and_synchronizes_with_spontaneous_breathing(engine_factory, advance_time):
    """Slow manual rate caps squeeze duration at BAG_TI_MAX_S; open APL leaves spontaneous
    breathing unimpeded; active bagging synchronizes with spontaneous efforts without stacking."""
    lung = RespiratoryMechanics()
    vent = AnesthesiaVentilator()
    vent.step(0.1, lung, "bag", bag=(4.0, 0.5), bag_p_max=20.0)
    assert vent._breath is not None and vent._breath.ti == pytest.approx(ventilator.BAG_TI_MAX_S)

    # Open APL during spontaneous breathing neither clamps flow nor counts breaths as supported PPV.
    spont = engine_factory(config=SimulationConfig(mode="awake", dt=0.2, rng_seed=1), start=True)
    spont.set_airway_mode("ETT")
    spont.set_bag_mask_ventilation(True, rr=12.0, vt=0.5, p_max=0.0)
    advance_time(spont, 30.0, dt=0.2, monitors=False)
    assert spont.state.rr > 8.0 and spont.state.vt > 350.0
    assert spont.vent.monitors.mv_supported == 0.0

    # Active bagging synchronizes with spontaneous breaths without double-stacking volume,
    # and a small squeeze never pulls negative vacuum or starves a spontaneous patient.
    spont.set_apl_valve(15.0)
    advance_time(spont, 30.0, dt=0.2, monitors=False)
    assert 350.0 < spont.state.vt < 650.0

    spont.set_bag_mask_ventilation(True, rr=10.0, vt=0.25, p_max=20.0)
    min_paw = math.inf
    for _ in range(200):
        advance_time(spont, 0.05, dt=0.05, monitors=False)
        min_paw = min(min_paw, spont.vent.paw)
    assert min_paw >= -2.0
    assert spont.state.vt > 420.0 and spont.state.mv > 4.5


@pytest.mark.invariant
def test_manual_single_breath_timing_and_step_size_invariance(engine_factory, advance_time):
    """deliver_manual_breath delivers one pressurized breath without repeating, and repeated
    10 s manual breaths yield RR ~6.0 and dt-invariant MV across dt=0.2 vs 1.0 s."""
    manual_rrs = {}
    for dt in (0.2, 1.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
        eng.give_drug_bolus("roc", 70.0)
        eng.set_vent_power(False)
        eng.set_airway_mode("ETT")
        eng.set_apl_valve(20.0)
        eng.set_fgf(4.0, 0.0)
        advance_time(eng, 15.0, dt=dt, monitors=False)
        breaths_before = eng.vent.breath_count
        eng.deliver_manual_breath()
        advance_time(eng, 10.0, dt=dt, monitors=False)
        assert eng.bag_mask_active is False
        assert eng.vent.breath_count == breaths_before + 1
        assert eng.state.paw_peak >= 12.0
        assert abs(eng.state.rr - 6.0) < 0.8
        for _ in range(4):
            eng.deliver_manual_breath()
            advance_time(eng, 10.0, dt=dt, monitors=False)
        manual_rrs[dt] = (eng.state.rr, eng.state.mv)
        breaths_after = eng.vent.breath_count
        advance_time(eng, 10.0, dt=dt, monitors=False)
        assert eng.vent.breath_count == breaths_after
    assert abs(manual_rrs[0.2][0] - 6.0) < 0.8
    assert abs(manual_rrs[0.2][0] - manual_rrs[1.0][0]) < 0.5
    assert abs(manual_rrs[0.2][1] - manual_rrs[1.0][1]) < 0.3


def test_peep_transition_preserves_spontaneous_effort_and_reference(engine_factory, advance_time):
    """Changing CPAP PEEP preserves spontaneous breathing and clears effort reference drift."""
    spont = engine_factory(config=SimulationConfig(mode="awake", dt=0.1, rng_seed=1), start=True)
    spont.set_airway_mode("ETT")
    spont.set_vent_settings(mode="CPAP", rr=12, vt=0.5, peep=0.0, ie="1:2")
    spont.set_vent_power(True)
    advance_time(spont, 20.0, dt=0.1, monitors=False)
    spont.set_vent_settings(mode="CPAP", rr=12, vt=0.5, peep=10.0, ie="1:2")
    advance_time(spont, 20.0, dt=0.1, monitors=False)
    assert spont.state.rr > 8.0 and spont.state.vt > 350.0
    assert abs(spont.resp_mech.effort._reference_shift) < 1e-6


@pytest.mark.invariant
def test_vent_and_bag_are_mutually_exclusive(engine_factory):
    """Ventilator power and bag-mask are mutually exclusive."""
    mutex = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    mutex.set_airway_mode("ETT")
    mutex.set_vent_power(True)
    mutex.set_bag_mask_ventilation(True)
    assert not mutex.vent.is_on and mutex.bag_mask_active
    mutex.set_vent_power(True)
    assert mutex.vent.is_on and not mutex.bag_mask_active


@pytest.mark.invariant
def test_patient_effort_rapid_rr_surge_keeps_knots_monotonic():
    """Rapidly raising respiratory drive mid-breath keeps knots monotonic, time_to_break nonnegative, and pmus finite."""
    lung = RespiratoryMechanics()
    effort = lung.effort
    effort.set_drive(6.0, 0.5)
    effort.start(lung, 0.0)
    effort.advance(0.6, lung, 0.0)
    # Surge RR sharply mid-contraction so desired_period < ti + release.
    effort.set_drive(45.0, 0.4)
    for _ in range(40):
        effort.advance(0.05, lung, 0.0)
        assert list(effort._knots) == sorted(effort._knots)
        assert effort._knots[-1] <= effort.period + 1e-12
        assert effort.time_to_break() >= 0.0
        pressure, slope = effort.pmus()
        assert math.isfinite(pressure) and math.isfinite(slope)

    # Active bucking cough knots appended after ti + release must stay within period across dt sizes on RR surge.
    end_states = []
    for dt_s in (0.01, 0.25):
        lung_b = RespiratoryMechanics(compliance=0.05, resistance=9.0)
        lung_b.configure_airway_device("ETT", sex="male")
        eff_b = lung_b.effort
        eff_b.bucking = 0.85
        eff_b.set_drive(10.0, 0.5)
        eff_b.start(lung_b, 0.0)
        vent_b = AnesthesiaVentilator()
        for step_i in range(round(3.0 / dt_s)):
            if step_i * dt_s >= 0.50 - 1e-9:
                eff_b.set_drive(40.0, 0.45)
            vent_b.step(dt_s, lung_b, "spontaneous")
            assert list(eff_b._knots) == sorted(eff_b._knots)
            assert eff_b._knots[-1] <= eff_b.period + 1e-12
            assert eff_b.time_to_break() >= 0.0
        end_states.append((lung_b.volume, lung_b.p2, eff_b.clock))
    assert end_states[1] == pytest.approx(end_states[0], rel=1e-6, abs=1e-6)


@pytest.mark.invariant
def test_pmax_caps_pcv_and_psv_inspiratory_pressure(engine_factory, advance_time):
    """p_max caps delivered inspiratory pressure in PCV and PSV and sets pressure_limited when clipped."""
    pcv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    pcv.set_vent_settings(mode="PCV", rr=12, vt=0.5, p_insp=35.0, peep=5.0, p_max=25.0, ie="1:2")
    advance_time(pcv, 15.0, dt=0.1, monitors=False)
    assert 20.0 < pcv.state.paw_peak <= 26.0
    assert pcv.vent.pressure_limited is True

    psv = engine_factory(config=SimulationConfig(mode="awake", dt=0.1, rng_seed=1), start=True)
    psv.set_airway_mode("ETT")
    psv.set_vent_settings(mode="PSV", rr=0, vt=0.5, p_support=35.0, peep=5.0, p_max=25.0, ie="1:2")
    psv.set_vent_power(True)
    advance_time(psv, 20.0, dt=0.1, monitors=False)
    assert psv.state.rr > 5.0 and psv.state.vt > 200.0
    assert 20.0 < psv.state.paw_peak <= 26.0


def test_simv_unsupported_spontaneous_breaths_do_not_consume_bellows_drive_gas(engine_factory, advance_time):
    """SIMV with p_support=0 charges bellows drive gas only for mandatory breaths, not unsupported spontaneous breaths."""
    simv0 = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    simv0.set_airway_mode("ETT")
    simv0.set_fgf(1.0, 0.0, 0.0)
    simv0.set_pipeline_connected("o2", False)
    simv0.set_cylinder_valve("o2", True)
    simv0.set_ventilator_drive_gas("o2")
    simv_ps = copy.deepcopy(simv0)

    simv0.set_vent_settings(mode="SIMV-VC", rr=4, vt=0.5, peep=5.0, p_support=0.0, ie="1:2")
    simv0.set_vent_power(True)
    simv_ps.set_vent_settings(mode="SIMV-VC", rr=4, vt=0.5, peep=5.0, p_support=10.0, ie="1:2")
    simv_ps.set_vent_power(True)

    advance_time(simv0, 60.0, dt=0.5, monitors=False)
    advance_time(simv_ps, 60.0, dt=0.5, monitors=False)

    assert simv0.vent.monitors.rr_total > simv0.vent.monitors.rr_supported + 4.0
    assert simv0.state.mv > 4.5
    # Drive gas tracks mandatory MV (~2.0 L/min) plus compression rather than total MV (~6 L/min).
    assert 1.5 < simv0.circuit.gas_supply.last_drive_gas_l_min < 3.5
    assert simv_ps.circuit.gas_supply.last_drive_gas_l_min > simv0.circuit.gas_supply.last_drive_gas_l_min + 2.0
    assert simv_ps.state.o2_cylinder_l < simv0.state.o2_cylinder_l - 1.5


@pytest.mark.invariant
def test_simv_vc_low_rate_transitions_smoothly_without_peepi_cliff(engine_factory, advance_time):
    """SIMV-VC across MIN_DELIVERABLE_RR (0.0 -> 0.6/min) transitions smoothly without a PEEPi unloading cliff."""
    base = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=68, weight=65, height=170, copd_severity=0.8,
    )
    base.set_airway_mode("ETT")
    base.set_fgf(4.0, 6.0)
    base.set_vent_power(True)
    ptps = {}
    for rr in (0.0, 0.6):
        simv = copy.deepcopy(base)
        simv.set_vent_settings(mode="SIMV-VC", rr=rr, vt=0.5, peep=0.0, p_support=0.0, ie="1:2")
        advance_time(simv, 110.0, dt=1.0, monitors=False)
        ptp_total = 0.0
        for _ in range(30):
            advance_time(simv, 1.0, dt=1.0, monitors=False)
            ptp_total += simv.vent.muscle_pressure_area
        if rr > 0.0:
            assert simv.vent.monitors.rr_supported > 0.0
        assert simv.vent.monitors.auto_peep > 1.0
        ptps[rr] = ptp_total
    assert ptps[0.0] > 50.0
    assert abs(ptps[0.6] - ptps[0.0]) / max(1.0, ptps[0.0]) < 0.15


@pytest.mark.invariant
def test_low_flow_fgf_recovers_collapsed_peep_on_refill(engine_factory, advance_time):
    """Closed-circuit low-flow FGF (0.25 L/min) recovers collapsed PEEP once the reservoir refills."""
    low_fgf = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    low_fgf.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5.0, ie="1:2")
    low_fgf.set_fgf(0.0, 0.0, 0.0)
    low_fgf.circuit.reservoir_volume = 0.0
    advance_time(low_fgf, 15.0, dt=0.5, monitors=False)
    assert low_fgf.vent._peep_collapsed is True
    assert low_fgf.vent.pressure_limited is False
    low_fgf.set_fgf(0.25, 0.0, 0.0)
    low_fgf.circuit.reservoir_volume = 2.4
    advance_time(low_fgf, 6.0, dt=0.5, monitors=False)
    assert low_fgf.vent._peep_collapsed is False
    assert low_fgf.state.peep > 4.0


@pytest.mark.invariant
@pytest.mark.parametrize("case", ["midbreath_vcv_to_cpap", "paused_vcv_to_cpap", "vcv_to_pcv_vg_peep_step"])
def test_ventilator_mode_transitions_sync_monitors_and_preserve_volume(engine_factory, advance_time, case):
    """Running or paused VCV->CPAP clears stale Pplat/Cdyn, paused PEEP updates sync immediately,
    and VCV->PCV-VG upward PEEP step preserves target volume."""
    if case == "midbreath_vcv_to_cpap":
        sw = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=2), start=True)
        sw.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5.0, ie="1:2", pause=10.0)
        advance_time(sw, 6.2, dt=0.05, monitors=False)
        assert math.isfinite(sw.state.paw_plat)
        assert math.isfinite(sw.state.compliance_dyn)
        sw.set_vent_settings(mode="CPAP", rr=12, vt=0.5, peep=5.0, ie="1:2")
        advance_time(sw, 5.0, dt=0.05, monitors=False)
        assert math.isnan(sw.state.paw_plat)
        assert math.isnan(sw.state.compliance_dyn)
    elif case == "paused_vcv_to_cpap":
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=36), start=True)
        advance_time(eng, 10.0, dt=0.5, monitors=False)
        assert math.isfinite(eng.state.paw_plat) and math.isfinite(eng.state.compliance_dyn)
        eng.stop()
        eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.5, peep=12.0, ie="1:2")
        assert eng.state.peep == pytest.approx(12.0, abs=0.5)
        eng.set_vent_settings(mode="CPAP", rr=0.0, vt=0.0, peep=12.0, ie="1:2")
        assert math.isnan(eng.state.paw_plat) and math.isnan(eng.state.compliance_dyn)
    else:
        vg_lung = RespiratoryMechanics(compliance=0.05)
        vg_vent = AnesthesiaVentilator()
        vg_vent.update_settings(mode="VCV", rr=12, tv=500, peep=5, p_max=40)
        for _ in range(100):
            vg_vent.step(0.1, vg_lung, "vent")
        vg_vent.update_settings(mode="PCV-VG", rr=12, tv=500, peep=15, p_max=40)
        for _ in range(50):
            vg_vent.step(0.1, vg_lung, "vent")
        assert vg_vent._vg_pressure is not None and vg_vent._vg_pressure >= 9.0
        for _ in range(100):
            vg_vent.step(0.1, vg_lung, "vent")
        assert 440.0 <= vg_vent.monitors.tv_exp <= 560.0


@pytest.mark.invariant
def test_partial_seal_apl_cpap_is_step_size_invariant(engine_factory, advance_time):
    """Partial-seal APL CPAP agrees across dt=0.2 s and dt=2.0 s."""
    apl_by_dt = {}
    for dt in (0.2, 2.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=3), start=True)
        eng.give_drug_bolus("roc", 70.0)
        eng.set_vent_power(False)
        eng.set_airway_mode("Mask")
        eng.set_mask_seal(0.6)
        eng.set_apl_valve(20.0)
        eng.set_fgf(6.0, 0.0, 0.0)
        advance_time(eng, 16.0, dt=dt, monitors=False)
        apl_by_dt[dt] = eng._apl_pressure
    assert 10.0 < apl_by_dt[0.2] < 19.0
    assert abs(apl_by_dt[0.2] - apl_by_dt[2.0]) < 1.5


@pytest.mark.invariant
def test_first_mandatory_breath_starts_immediately_and_pcv_switch_clears_pressure_limit(
    engine_factory, advance_time,
):
    """First mandatory breath starts on step 1, and mid-inspiration VCV->PCV clears pressure_limited."""
    imm = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=4), start=True)
    advance_time(imm, 0.05, dt=0.05, monitors=False)
    assert imm.vent.inspiring and imm.vent.breath_count >= 1
    imm.set_vent_settings(mode="VCV", rr=12, vt=1.0, peep=5.0, ie="1:2", p_max=14.0)
    advance_time(imm, 5.25, dt=0.05, monitors=False)
    assert imm.vent.inspiring and imm.vent.pressure_limited
    imm.set_vent_settings(mode="PCV", rr=12, vt=0.5, p_insp=15.0, peep=5.0, ie="1:2")
    advance_time(imm, 0.05, dt=0.05, monitors=False)
    assert not imm.vent.pressure_limited


@pytest.mark.invariant
def test_pressure_control_gas_exchange_does_not_depend_on_step_size(engine_factory, advance_time):
    outputs = []
    for dt in (0.1, 1.0):
        engine = engine_factory(start=True)
        engine.set_airway_mode("ETT")
        engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="PCV", p_insp=15.0)
        engine.set_vent_power(True)
        engine.give_drug_bolus("Rocuronium", 0.8 * engine.patient.weight)
        advance_time(engine, 90.0, dt=dt, monitors=False)
        outputs.append(engine.state)
    fine, coarse = outputs
    assert coarse.vt == pytest.approx(fine.vt, abs=1e-4)
    assert coarse.va == pytest.approx(fine.va, abs=1e-3)
    assert coarse.pa_co2 == pytest.approx(fine.pa_co2, abs=0.1)
    assert coarse.pao2 == pytest.approx(fine.pao2, abs=1.0)


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("settings", "verify_idle_vt"),
    [
        (dict(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="PSV", p_insp=15.0, p_support=0.0), False),
        (dict(rr=0.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV"), False),
        (dict(rr=12.0, vt=0.0, peep=5.0, ie="1:2", mode="VCV"), False),
        (dict(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="PCV", p_insp=0.0), False),
        (dict(rr=12.0, vt=0.0, peep=5.0, ie="1:2", mode="PCV-VG"), True),
    ],
    ids=["psv_ps0", "vcv_rr0", "vcv_vt0", "pcv_pinsp0", "pcv_vg_vt0"],
)
def test_zero_delivery_ventilator_settings_report_no_positive_pressure_or_volume(
    engine_factory, advance_time, settings, verify_idle_vt,
):
    """Zero-delivery ventilator settings do not report positive pressure and PCV-VG vt=0 stays idle."""
    mode_cfg = "steady_state" if verify_idle_vt else "awake"
    dt = 0.1 if verify_idle_vt else 0.5
    eng = engine_factory(config=SimulationConfig(mode=mode_cfg, dt=dt, rng_seed=1), start=True)
    eng.set_airway_mode("ETT")
    eng.set_vent_settings(**settings)
    eng.set_vent_power(True)
    assert not ventilator_delivers_positive_pressure(eng)
    if verify_idle_vt:
        advance_time(eng, 20.0, dt=dt, monitors=False)
        assert eng.state.vt < 10.0


@pytest.mark.parametrize("mode", ["PCV-VG", "SIMV-VG"])
def test_volume_guarantee_adapts_within_narrow_pressure_ceiling(mode):
    """PCV-VG and SIMV-VG stay bounded within narrow p_max - peep headroom without latching."""
    lung = RespiratoryMechanics(compliance=0.025)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode=mode, rr=12, tv=500, peep=12, p_max=17)
    for _ in range(200):
        vent.step(0.1, lung, "vent")
    assert vent.monitors.paw_peak <= 17.0 + 1e-6
    assert vent.monitors.tv_exp > 0.0
    # Widening p_max lets VG pressure adapt upward smoothly toward target volume.
    vent.update_settings(p_max=40)
    for _ in range(600):
        vent.step(0.1, lung, "vent")
    assert vent.monitors.tv_exp > 450.0


def test_psv_backup_respects_o2_drive_loss_and_open_circuit_disconnect(engine_factory, advance_time):
    """PSV apnea backup delivers mandatory breaths once apnea confirms, halts when O2-only
    ventilator drive gas is lost, and drains the bellows on open circuit disconnect."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=35), start=True)
    eng.give_drug_bolus("roc", 70.0)
    eng.set_vent_settings(mode="PSV", rr=12.0, vt=0.5, peep=5.0, ie="1:2", p_support=8.0)
    eng.set_ventilator_drive_gas("o2_only")
    # Positive control: PSV apnea backup engages and delivers backup breaths when O2 drive is intact.
    advance_time(eng, 40.0, dt=0.5, monitors=False)
    assert eng.state.vt > 300.0 and eng.state.mv > 3.0

    # Cutting O2-only drive gas immediately stops backup delivery.
    eng.set_oxygen_supply_connected(False)
    advance_time(eng, 20.0, dt=0.5, monitors=False)
    assert eng.state.vt == 0.0 and eng.state.mv == 0.0

    # Open circuit disconnect drains bellows during PSV backup instead of sustaining normal VTe,
    # including at PEEP=0 where bellows drain depends solely on preserved backup strokes.
    eng.set_oxygen_supply_connected(True)
    eng.set_vent_settings(mode="PSV", rr=12.0, vt=0.5, peep=0.0, ie="1:2", p_support=8.0)
    advance_time(eng, 30.0, dt=0.5, monitors=False)
    assert eng.vent._backup
    eng.set_fgf(0.5, 0.0, 0.0)
    eng.circuit.reservoir_volume = 2.0
    res_before = eng.circuit.reservoir_volume
    eng.set_airway_mode("None")
    advance_time(eng, 20.0, dt=0.5, monitors=False)
    assert eng.vent._backup
    assert eng.state.vt == 0.0
    assert eng.state.vent_drive_gas_l_min > 4.0
    assert eng.circuit.reservoir_volume < res_before - 0.8


@pytest.mark.parametrize("mode", ["VCV", "PCV"])
def test_o2_flush_raises_airway_pressure_during_mechanical_inspiration(engine_factory, advance_time, mode):
    """Engaging the O2 flush valve during mechanical inspiration adds high flow to the closed
    inspiratory limb, spiking Paw up to Pmax and raising the Ppeak alarm, whereas flushing during
    expiration vents through the expiratory/scavenging valve without barotrauma."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=37), start=True)
    eng.set_vent_settings(mode=mode, rr=12.0, vt=0.5, p_insp=14.0, peep=5.0, ie="1:2", p_max=40.0)
    advance_time(eng, 5.0, dt=0.1, monitors=False)
    baseline_peak = eng.state.paw_peak
    assert baseline_peak < 25.0

    # Wait until the very start of an inspiratory phase, then trigger O2 flush.
    for _ in range(150):
        advance_time(eng, 0.05, dt=0.05, monitors=False)
        if eng.vent.inspiring and eng.vent._breath is not None and eng.vent._breath.t < 0.2:
            break
    assert eng.vent.inspiring
    eng.trigger_o2_flush()
    peak_seen = baseline_peak
    ppeak_alarm_seen = False
    for _ in range(18):
        advance_time(eng, 0.1, dt=0.1, monitors=False)
        peak_seen = max(peak_seen, eng.state.paw_peak)
        if "Ppeak" in eng.state.alarms and eng.state.alarms["Ppeak"]["high"]:
            ppeak_alarm_seen = True
    assert peak_seen >= 38.0
    assert ppeak_alarm_seen

    # Let the flush clear, then flush strictly during early expiration: no Ppeak spike.
    advance_time(eng, 6.0, dt=0.1, monitors=False)
    for _ in range(150):
        advance_time(eng, 0.05, dt=0.05, monitors=False)
        if not eng.vent.inspiring and eng.vent._breath is not None and eng.vent._breath.t < eng.vent._breath.ti + 0.5:
            break
    assert not eng.vent.inspiring
    eng.trigger_o2_flush(duration_s=0.6)
    exp_max_paw = 0.0
    for _ in range(6):
        advance_time(eng, 0.1, dt=0.1, monitors=False)
        exp_max_paw = max(exp_max_paw, eng.state.paw)
    assert exp_max_paw < 20.0


@pytest.mark.parametrize("mode", ["PCV-VG", "SIMV-VG"])
def test_o2_flush_does_not_corrupt_vg_adaptation(engine_factory, advance_time, mode):
    """O2 flush during PCV-VG or SIMV-VG neither inflates nor collapses post-flush tidal volume."""
    vg = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=38), start=True)
    vg.give_drug_bolus("roc", 70.0)
    vg.set_vent_settings(mode=mode, rr=12.0, vt=0.5, peep=5.0, ie="1:2", p_max=40.0)
    vg.trigger_o2_flush(duration_s=2.0)
    peak_flush_paw = 0.0
    for _ in range(25):
        advance_time(vg, 0.1, dt=0.1, monitors=False)
        peak_flush_paw = max(peak_flush_paw, vg.state.paw_peak)
    assert peak_flush_paw >= 30.0
    advance_time(vg, 22.5, dt=0.1, monitors=False)
    assert 430.0 <= vg.state.vt <= 570.0


@pytest.mark.invariant
def test_bag_mask_synchronization_avoids_stacking_across_step_sizes(engine_factory, advance_time):
    """Manual bag ventilation during spontaneous breathing avoids breath stacking across dt=0.05..0.5 s."""
    bag_vts = []
    for dt in (0.05, 0.5):
        bag = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=39), start=True)
        bag.set_airway_mode("ETT")
        bag.set_vent_power(False)
        bag.set_bag_mask_ventilation(True, rr=12.0, vt=0.5, p_max=20.0)
        advance_time(bag, 30.0, dt=dt, monitors=False)
        bag_vts.append(bag.state.vt)
    assert max(bag_vts) < 620.0
    assert abs(bag_vts[0] - bag_vts[1]) < 80.0


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["PCV-VG", "SIMV-VG"])
def test_volume_targeted_modes_prevent_vt_ratchet_during_cpr(engine_factory, advance_time, mode):
    """PCV-VG and SIMV-VG do not ratchet inspiratory pressure above safe volume limits during CPR."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=41), start=True)
    eng.set_airway_mode("ETT")
    eng.give_drug_bolus("roc", 70.0)
    eng.set_vent_settings(mode=mode, rr=10.0, vt=0.50, peep=5.0, ie="1:2", p_max=40.0)
    eng.set_rhythm("VFIB")
    eng.set_chest_compressions(True)
    max_vt = 0.0
    for _ in range(90):
        advance_time(eng, 0.5, dt=0.5, monitors=False)
        max_vt = max(max_vt, eng.state.vt)
    assert 250.0 < max_vt < 720.0


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["VCV", "SPONT", "CPAP", "PSV"])
def test_loose_mask_empty_bellows_room_air_entrainment_monotonic(engine_factory, advance_time, mode):
    """With empty bellows and spontaneous effort, looser mask seal entrains monotonically more
    room air across VCV, SPONT, CPAP, and PSV without phantom ventilator support."""
    base = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=42), start=True)
    base.set_airway_mode("Mask")
    base.set_fgf(0.0, 0.0, 0.0)
    base.circuit.reservoir_volume = 0.0
    if mode == "SPONT":
        base.set_vent_power(False)
    else:
        base.set_vent_settings(mode=mode, rr=12.0, vt=0.50, peep=5.0, ie="1:2", p_support=8.0)
        base.set_vent_power(True)
    vas = []
    for seal in (0.5, 0.7, 0.9):
        eng = copy.deepcopy(base)
        eng.set_mask_seal(seal)
        advance_time(eng, 25.0, dt=0.5, monitors=False)
        assert eng.vent.room_entrained_mv > 0.2
        assert eng.vent.monitors.mv_supported < 0.05
        vas.append(eng.state.va)
    assert vas[0] >= vas[1] - 0.05
    assert vas[1] >= vas[2] - 0.05
    assert vas[0] > vas[2] + 0.3


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["SPONT", "CPAP"])
def test_sealed_empty_bellows_spontaneous_effort_reports_zero_rr(engine_factory, advance_time, mode):
    """Sealed ETT with empty bellows and zero FGF cannot deliver breaths and reports RR = 0."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=43), start=True)
    eng.set_airway_mode("ETT")
    eng.set_fgf(0.0, 0.0, 0.0)
    eng.circuit.reservoir_volume = 0.0
    if mode == "SPONT":
        eng.set_vent_power(False)
    else:
        eng.set_vent_settings(mode=mode, rr=0.0, vt=0.50, peep=5.0, ie="1:2")
        eng.set_vent_power(True)
    advance_time(eng, 45.0, dt=0.5, monitors=False)
    assert eng.state.vt == 0.0
    assert eng.state.rr == 0.0


@pytest.mark.invariant
def test_airway_sensor_empty_batch_decays_smoothly():
    """Empty AirwaySensor.step_batch([]) decays smoothly toward zero rather than freezing."""
    sensor = AirwaySensor()
    for _ in range(20):
        sensor.step(0.01, 20.0, 0.5, 0.005)
    paw0, flow0, vol0 = sensor.reading
    (paw1, flow1, vol1), waves = sensor.step_batch(
        [], sealed=True, seal_scale=1.0, kept=1.0, substeps=10, substep_dt=0.01,
    )
    assert len(waves) == 10
    assert 0.0 <= paw1 < paw0 and 0.0 <= flow1 < flow0 and 0.0 <= vol1 < vol0


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["PSV", "SIMV-VC", "SIMV-PC", "SIMV-VG"])
def test_o2_flush_during_ps_breath_handles_flow_segment_dflow(engine_factory, advance_time, mode):
    """O2 flush handoff into FlowSegment during PS inspiration raises airway pressure above an
    unflushed PS baseline without crashing across PS-capable modes."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.05, rng_seed=44), start=True)
    eng.set_airway_mode("ETT")
    eng.set_vent_settings(mode=mode, rr=4.0, vt=0.5, peep=5.0, ie="1:2", p_insp=15.0, p_support=8.0)
    eng.set_vent_power(True)
    flushed = False
    peak_flush = peak_ctrl = 0.0
    for _ in range(200):
        advance_time(eng, 0.05, dt=0.05, monitors=False)
        b = eng.vent._breath
        if not flushed and b is not None and b.inspiring and b.kind == "PS":
            ctrl = copy.deepcopy(eng)
            eng.trigger_o2_flush(2.0)
            flushed = True
            for _ in range(50):
                advance_time(eng, 0.05, dt=0.05, monitors=False)
                advance_time(ctrl, 0.05, dt=0.05, monitors=False)
                peak_flush = max(peak_flush, eng.vent.paw)
                peak_ctrl = max(peak_ctrl, ctrl.vent.paw)
            break
    assert flushed
    assert math.isfinite(eng.state.paw_peak)
    assert peak_flush > peak_ctrl + 10.0


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["PCV", "PCV-VG", "SIMV-PC", "SIMV-VG"])
def test_copd_auto_peep_pressure_inspiration_unlimits_smoothly(engine_factory, advance_time, mode):
    """Pressure-driven inspiration against COPD auto-PEEP never freezes negative expiratory flow above lung recoil."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.01, rng_seed=45),
        start=True,
        copd_severity=1.0,
    )
    eng.give_drug_bolus("roc", 70.0)
    eng.set_vent_settings(mode=mode, rr=18.0, vt=0.55, peep=0.0, ie="1:2", p_insp=15.0)
    advance_time(eng, 30.0, dt=0.5, monitors=False)
    saw_insp = False
    saw_above_recoil = False
    for _ in range(400):
        advance_time(eng, 0.01, dt=0.01, monitors=False)
        b = eng.vent._breath
        if b is not None and b.inspiring and b.t <= 0.30:
            saw_insp = True
            recoil = eng.resp_mech.elastic_pressure + eng.resp_mech.p2
            if eng.vent.paw > recoil + 0.5:
                saw_above_recoil = True
                assert eng.vent.flow >= -0.5
    assert saw_insp and saw_above_recoil


@pytest.mark.invariant
def test_spontaneous_breathing_during_cpr_retains_ventilation_and_etco2(engine_factory, advance_time):
    """Spontaneous breaths during active compressions retain physiologic RR, VT, and valid EtCO2."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=46), start=True)
    eng.set_airway_mode("Mask")
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    eng.set_chest_compressions(True)
    advance_time(eng, 25.0, dt=0.5)
    assert 9.0 <= eng.state.rr <= 18.0
    assert eng.state.vt > 220.0
    assert eng.state.etco2_signal_valid
    assert eng.state.display_etco2 > 20.0
    assert eng.state.apnea_s < 10.0


@pytest.mark.invariant
def test_complete_obstruction_preserves_mean_paw_past_apnea_window(engine_factory, advance_time):
    """Attempted breaths under complete obstruction keep mean Paw above PEEP past 15 s."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=47), start=True)
    eng.set_airway_mode("Mask")
    eng.set_airway_obstruction(1.0)
    advance_time(eng, 20.0, dt=0.5, monitors=False)
    assert eng.state.paw_peak > 20.0
    assert eng.state.paw_mean > 10.0
    assert eng.vent.monitors.paw_mean_recent > 10.0


@pytest.mark.invariant
def test_obstructed_cpap_initializes_peep_immediately(engine_factory, advance_time):
    """CPAP against complete obstruction seeds Ppeak and Pmean to set PEEP immediately."""
    cpap = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=47), start=True)
    cpap.set_airway_mode("Mask")
    cpap.set_airway_obstruction(1.0)
    cpap.set_vent_settings(mode="CPAP", rr=12.0, vt=0.5, peep=15.0, ie="1:2")
    cpap.set_vent_power(True)
    advance_time(cpap, 1.0, dt=0.5, monitors=False)
    assert cpap.state.paw_peak == pytest.approx(15.0, abs=0.5)
    assert cpap.state.paw_mean == pytest.approx(15.0, abs=0.5)


@pytest.mark.invariant
def test_light_to_full_transition_seeds_airway_sensor_from_pre_step_baseline(engine_factory, advance_time):
    """First full step after light stepping seeds AirwaySensor without a pressure or flow spike."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=48), start=True)
    advance_time(eng, 18.0, dt=0.5, monitors=False)
    paw_before = eng.vent.paw
    flow_before = eng.vent.flow
    eng.step(0.05)
    assert abs(eng.state.paw - paw_before) < 2.5
    assert abs(eng.state.flow - flow_before) < 1.0


@pytest.mark.invariant
def test_disconnected_off_time_does_not_arm_immediate_psv_backup_on_power_on(engine_factory, advance_time):
    """PSV time spent disconnected while powered off does not trigger immediate apnea backup on power-on."""
    psv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=49), start=True)
    psv.set_vent_settings(mode="PSV", rr=12.0, vt=0.5, peep=5.0, p_insp=15.0, p_support=8.0, ie="1:2")
    psv.set_vent_power(False)
    psv.set_airway_mode("None")
    advance_time(psv, 30.0, dt=0.5, monitors=False)
    psv.set_vent_power(True)
    psv.set_airway_mode("ETT")
    psv.step(0.1)
    assert not psv.vent._backup and not psv.vent.inspiring


@pytest.mark.invariant
def test_pressure_limited_vcv_dt_invariance():
    """Pressure-limited VCV keeps dt-invariant VTe and Pplat."""
    results = []
    for dt in (0.05, 0.50):
        lung = RespiratoryMechanics(compliance=0.035, resistance=20.0)
        vent = AnesthesiaVentilator()
        vent.is_on = True
        vent.update_settings(mode="VCV", rr=14.0, tv=600.0, peep=5.0, p_max=22.0, pause=10.0)
        for _ in range(round(20.0 / dt)):
            vent.step(dt, lung, "vent")
        results.append((vent.monitors.tv_exp, vent.monitors.paw_plat))
    assert abs(results[0][0] - results[1][0]) < 1.0
    assert math.isfinite(results[0][1]) and math.isfinite(results[1][1])
    assert abs(results[0][1] - results[1][1]) < 0.2


def test_deliver_manual_breath_ignores_subfloor_apl_and_unsealed_mask(engine_factory, advance_time):
    """deliver_manual_breath ignores sub-deliverable APL (< 0.5 cmH2O) and unsealed masks,
    never credits passive FRC deflation as VTe/VA when 0 mL is inspired, scales/retains
    ETT VTe across APL 10-40 cmH2O, and avoids an APL 30->40 VTe drop on Mask+OPA."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.1, rng_seed=51), start=True)
    eng.set_airway_mode("Mask")
    before_n = len(eng.actions.records)
    for apl in (0.0, 0.2):
        eng.set_apl_valve(apl)
        eng.deliver_manual_breath()
        assert len(eng.actions.records) == before_n and not eng._manual_breath_requested
    eng.set_apl_valve(20.0)
    eng.set_mask_seal(0.0)
    eng.deliver_manual_breath()
    assert len(eng.actions.records) == before_n and not eng._manual_breath_requested

    # Equilibrated APL CPAP: 0 mL inspired on manual breath must credit 0 mL TVe / 0 VA.
    ap = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=52), start=True)
    ap.set_vent_power(False)
    ap.set_airway_mode("ETT")
    ap.give_drug_bolus("roc", 100.0)
    ap.set_apl_valve(20.0)
    ap.set_fgf(6.0, 0.0)
    advance_time(ap, 90.0, dt=0.5, monitors=False)
    pco2_pre = ap.state.pa_co2
    ap.deliver_manual_breath()
    advance_time(ap, 6.0, dt=0.25, monitors=False)
    assert ap.vent.monitors.tv_exp < 5.0
    assert ap.state.pa_co2 >= pco2_pre - 0.1

    # ETT manual breath rises from APL 10 to 20 cmH2O and retains full delivery at 30-40 cmH2O
    # (accounting for mild end-expiratory CPAP trapping above APL 20); Mask+OPA has no APL 30->40 TVe drop.
    paralyzed_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=53), start=True)
    paralyzed_base.set_vent_power(False)
    paralyzed_base.give_drug_bolus("roc", 100.0)
    paralyzed_base.set_apl_valve(0.0)

    ett_base = copy.deepcopy(paralyzed_base)
    ett_base.set_airway_mode("ETT")
    advance_time(ett_base, 30.0, dt=0.5, monitors=False)
    ett_tves = []
    for apl in (10.0, 20.0, 30.0, 40.0):
        m = copy.deepcopy(ett_base)
        m.set_apl_valve(apl)
        m.deliver_manual_breath()
        advance_time(m, 6.0, dt=0.25, monitors=False)
        ett_tves.append(m.vent.monitors.tv_exp)
    assert ett_tves[0] > 200.0
    assert ett_tves[1] > ett_tves[0] + 50.0
    assert ett_tves[2] > 350.0
    assert ett_tves[3] >= ett_tves[2] - 1.0

    mask_base = copy.deepcopy(paralyzed_base)
    mask_base.set_airway_mode("Mask")
    mask_base.set_oral_airway(True)
    advance_time(mask_base, 30.0, dt=0.5, monitors=False)
    mask_tves = []
    for apl in (30.0, 40.0):
        mm = copy.deepcopy(mask_base)
        mm.set_apl_valve(apl)
        mm.deliver_manual_breath()
        advance_time(mm, 6.0, dt=0.25, monitors=False)
        mask_tves.append(mm.vent.monitors.tv_exp)
    assert mask_tves[0] > 300.0
    assert mask_tves[1] >= mask_tves[0] - 1.0


@pytest.mark.invariant
def test_rohrer_sine_segment_and_passive_expiration_match_numerical_ode():
    """SineSegment area/dpaw and passive Rohrer ETT expiration match high-order numerical integration."""
    sine_lung = RespiratoryMechanics(compliance=0.05, resistance=8.5)
    sine_lung.configure_airway_device("ETT", sex="female")
    seg = sine_lung.sine_segment(0.55, 1.4, 0.15, (1.5, -0.8))
    t_span = 0.9
    n_q = 2000
    h_q = t_span / n_q
    quad_area = h_q * (
        0.5 * (seg.paw(0.0) + seg.paw(t_span))
        + sum(seg.paw(i * h_q) for i in range(1, n_q))
    )
    assert seg.area(t_span) == pytest.approx(quad_area, rel=1e-6)
    eps = 1e-6
    num_dpaw = (seg.paw(0.4 + eps) - seg.paw(0.4 - eps)) / (2.0 * eps)
    assert seg.dpaw(0.4) == pytest.approx(num_dpaw, rel=1e-6)

    # Single passive expiration from V0 = 0.50 L at PEEP 0 (pure ETT Rohrer + CIRCUIT_RESISTANCE) vs DOP853.
    lung_ode = RespiratoryMechanics(compliance=0.05, resistance=7.5)
    lung_ode.configure_airway_device("ETT", sex="female")
    lung_ode.volume = 0.50
    lung_ode.p2 = 1.2
    vent_ode = AnesthesiaVentilator()
    vent_ode.is_on = True
    vent_ode.update_settings(mode="CPAP", rr=0.0, peep=0.0, p_support=0.0)
    for _ in range(20):
        vent_ode.step(0.1, lung_ode, "vent")

    e1 = 1.0 / lung_ode.compliance
    e2 = lung_ode.viscoelastic_ratio * e1
    tau2 = lung_ode.viscoelastic_tau
    r_lin = lung_ode.resistance + CIRCUIT_RESISTANCE
    k2_e = lung_ode.tube_k2_exp

    def rhs(_t, y):
        v, p2 = y
        recoil = e1 * v + p2
        if recoil >= 0.0:
            q = 2.0 * recoil / (r_lin + math.sqrt(r_lin * r_lin + 4.0 * k2_e * recoil))
            flow = -q
        else:
            flow = -recoil / r_lin
        return [flow, e2 * flow - p2 / tau2]

    sol = solve_ivp(rhs, (0.0, 2.0), [0.50, 1.2], method="DOP853", rtol=1e-10, atol=1e-12)
    assert lung_ode.volume == pytest.approx(float(sol.y[0, -1]), abs=8e-4)
    assert lung_ode.p2 == pytest.approx(float(sol.y[1, -1]), abs=1.5e-2)


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["VCV", "PCV"])
def test_rohrer_device_resistance_is_dt_invariant(mode):
    """Rohrer quadratic ETT resistance stays dt-invariant across VCV and PCV."""
    endpoints = []
    for dt in (0.01, 0.1, 1.0):
        lung = RespiratoryMechanics(compliance=0.048, resistance=8.0)
        lung.configure_airway_device("ETT", sex="female")
        vent = AnesthesiaVentilator()
        vent.is_on = True
        vent.update_settings(mode=mode, rr=12.0, tv=520.0, peep=0.0, p_insp=14.0, ie="1:2", pause=10.0)
        for _ in range(round(20.0 / dt)):
            vent.step(dt, lung, "vent")
        endpoints.append((lung.volume, lung.p2, vent.monitors.tv_exp, vent.monitors.paw_peak))
    for ep in endpoints[1:]:
        assert ep == pytest.approx(endpoints[0], abs=1e-7)


@pytest.mark.clinical
def test_sga_lowers_inspiratory_pip_and_resistance_relative_to_ett_berry_1999(
    patient_factory, engine_factory, advance_time,
):
    """Paralyzed square-wave VCV yields lower PIP and inspiratory resistance on SGA than ETT (Berry 1999)."""
    p_m = patient_factory(age=40, weight=70, height=175, sex="male")
    p_f = patient_factory(age=40, weight=62, height=163, sex="female")
    assert p_f.device_rohrer_k2("ETT")[0] > p_m.device_rohrer_k2("ETT")[0]
    assert p_m.airway_resistance(0.45, "SGA") < p_m.airway_resistance(0.45, "ETT") - 2.5

    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    base.give_drug_bolus("roc", 0.9 * base.patient.weight)
    advance_time(base, 30.0, dt=0.5, monitors=False)
    pips: dict[str, list[float]] = {"SGA": [], "ETT": []}
    for dev in ("SGA", "ETT"):
        for vt_ml_kg, rr_iso in ((5.0, 21.0), (10.0, 11.0), (15.0, 7.5)):
            eng = copy.deepcopy(base)
            eng.set_airway_mode(dev)
            eng.set_vent_settings(
                mode="VCV", rr=rr_iso, vt=(vt_ml_kg * eng.patient.weight) / 1000.0,
                peep=5.0, ie="1:2", pause=10.0, p_max=50.0,
            )
            eng.set_vent_power(True)
            advance_time(eng, 20.0, dt=0.5, monitors=False)
            pips[dev].append(eng.state.paw_peak)
    for pip_sga, pip_ett in zip(pips["SGA"], pips["ETT"], strict=True):
        assert pip_ett > pip_sga + 1.5

    # SGA glottic expiratory braking (4.0 cmH2O/(L/s)) must apply in both passive and driven expiratory paths.
    exp_vols = []
    for glottic_r in (0.0, 4.0):
        lung_sga = RespiratoryMechanics(compliance=0.05, resistance=6.0)
        lung_sga.configure_airway_device("SGA", sex="male")
        lung_sga.glottic_exp_resistance = glottic_r
        lung_sga.volume = 0.50
        vent_sga = AnesthesiaVentilator()
        vent_sga.is_on = True
        vent_sga.update_settings(mode="PCV", rr=12.0, tv=500.0, peep=5.0, p_insp=10.0, ie="1:2")
        # Direct driven expiratory segment (pressure below elastic recoil) plus passive expiration.
        seg = vent_sga._driven_segment(lung_sga, (0.0, 0.0), (0.0, 0.0))
        v_driven, _ = seg.state(0.25)
        vent_sga.step(0.25, lung_sga, "spontaneous", spontaneous_peep=5.0)
        exp_vols.append((v_driven, lung_sga.volume))
    assert exp_vols[1][0] > exp_vols[0][0] + 0.03
    assert exp_vols[1][1] > exp_vols[0][1] + 0.02


@pytest.mark.invariant
def test_emergence_bucking_produces_expiratory_cough_surges_across_step_sizes():
    """Active bucking appends dt-invariant expiratory cough pulses without reducing inspiratory PTP."""
    results = []
    for buck in (0.0, 0.85):
        by_dt = []
        for dt in (0.01, 0.1, 0.5):
            lung = RespiratoryMechanics(compliance=0.05, resistance=9.0)
            lung.configure_airway_device("ETT", sex="male")
            lung.effort.bucking = buck
            lung.effort.set_drive(14.0, 0.48)
            vent = AnesthesiaVentilator()
            vent.is_on = True
            vent.update_settings(mode="CPAP", rr=0.0, peep=5.0, p_support=0.0)
            ptp_insp = 0.0
            alv_area = 0.0
            min_flow = 0.0
            for _ in range(round(15.0 / dt)):
                vent.step(dt, lung, "vent", collect_samples=(dt == 0.1))
                ptp_insp += vent.muscle_pressure_area
                alv_area += vent.alveolar_pressure_area
                if dt == 0.1 and vent.samples:
                    min_flow = min(min_flow, *(s[3] for s in vent.samples))
            by_dt.append((lung.volume, lung.p2, ptp_insp, alv_area, min_flow))
        for row in by_dt[1:]:
            assert row[:3] == pytest.approx(by_dt[0][:3], rel=1e-7, abs=1e-7)
            assert row[3] == pytest.approx(by_dt[0][3], rel=1e-5, abs=1e-4)
        results.append(by_dt[1])
    quiet, bucking = results
    assert bucking[2] == pytest.approx(quiet[2], rel=0.03)  # Inspiratory PTP preserved (>= 0)
    assert bucking[3] > quiet[3] + 2.5  # Cough raises intrathoracic alveolar pressure-time integral
    assert bucking[4] < quiet[4] - 12.0  # Forceful expiratory cough flow surge

    # In PSV, releasing a negative expiratory cough must not auto-trigger phantom breaths.
    psv_results = []
    for buck in (0.0, 0.85):
        lung_psv = RespiratoryMechanics(compliance=0.05, resistance=9.0)
        lung_psv.configure_airway_device("ETT", sex="male")
        lung_psv.effort.bucking = buck
        lung_psv.effort.set_drive(14.0, 0.48)
        vent_psv = AnesthesiaVentilator()
        vent_psv.is_on = True
        vent_psv.update_settings(mode="PSV", rr=0.0, tv=500.0, peep=5.0, p_support=6.0, ie="1:2", p_max=40.0)
        for _ in range(400):
            vent_psv.step(0.05, lung_psv, "vent")
        psv_results.append((vent_psv.monitors.rr_total, vent_psv.monitors.tv_exp))
    assert psv_results[1][0] == pytest.approx(psv_results[0][0], abs=0.5)
    assert psv_results[1][1] == pytest.approx(psv_results[0][1], rel=0.08)

    # Spontaneous cough alveolar_pressure_area stays continuous across PEEP = 0 -> 0.01 cmH2O.
    areas = []
    for peep_val in (0.0, 0.01):
        lung_c = RespiratoryMechanics(compliance=0.05, resistance=9.0)
        lung_c.configure_airway_device("ETT", sex="male")
        lung_c.effort.bucking = 0.85
        lung_c.effort.set_drive(14.0, 0.48)
        vent_c = AnesthesiaVentilator()
        area_tot = 0.0
        for _ in range(120):
            vent_c.step(0.05, lung_c, "spontaneous", spontaneous_peep=peep_val)
            area_tot += vent_c.alveolar_pressure_area
        areas.append(area_tot)
    assert areas[1] >= areas[0] - 0.1 and areas[1] > 1.5


@pytest.mark.invariant
@pytest.mark.parametrize("device", ["ETT", "SGA", "Mask", "FONA"])
def test_patient_airway_resistance_matches_runtime_across_devices(engine_factory, advance_time, device):
    """Patient.airway_resistance(..., device) matches live runtime resistance at 0.38 L/s."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    eng.set_airway_mode(device)
    advance_time(eng, 0.1, dt=0.1, monitors=False)
    r_runtime = eng.resp_mech.resistance + eng.resp_mech.tube_k2_insp * 0.38
    assert eng.patient.airway_resistance(0.38, device) == pytest.approx(r_runtime, abs=1e-6)


@pytest.mark.clinical
def test_ards_parenchymal_injury_prolongs_viscoelastic_tau_without_affecting_normal_lungs(engine_factory, advance_time):
    """Parenchymal ARDS shunt prolongs viscoelastic tau2 (~1.95x; Eissa 1991), slowing end-inspiratory
    pause stress relaxation and elevating measured Pplat relative to matched chest-wall stiffness alone."""
    cw_only = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    cw_only.aeration.chest_wall_stiffness = 1.8
    ards = copy.deepcopy(cw_only)
    ards.aeration.extra_shunt = 0.35
    for eng in (cw_only, ards):
        eng.set_vent_settings(rr=12.0, vt=0.5, peep=10.0, ie="1:2", mode="VCV", pause=30.0)
        advance_time(eng, 15.0, dt=0.1, monitors=False)
    assert ards.resp_mech.viscoelastic_tau > cw_only.resp_mech.viscoelastic_tau * 1.7
    assert ards.resp_mech.viscoelastic_ratio == pytest.approx(cw_only.resp_mech.viscoelastic_ratio, abs=1e-9)
    # Slower pause stress relaxation leaves higher plateau pressure and larger residual viscoelastic recoil.
    assert ards.state.paw_plat > cw_only.state.paw_plat + 0.25
    assert ards.resp_mech.p2 < cw_only.resp_mech.p2 - 0.10

    # Paused set_ards_shunt() and stop_events() update viscoelastic_tau immediately.
    paused = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=False)
    tau_base = paused.resp_mech.viscoelastic_tau
    paused.set_ards_shunt(0.35)
    assert paused.resp_mech.viscoelastic_tau > tau_base * 1.7
    paused.stop_events()
    assert paused.resp_mech.viscoelastic_tau == pytest.approx(tau_base, abs=1e-6)


@pytest.mark.invariant
def test_prolonged_apnea_clamps_adaptive_knots_without_nan_or_blowup():
    """Prolonged apnea (>60 s) with quadratic Rohrer tube resistance stays finite through genuine
    expiratory flow and resumes mechanical ventilation cleanly."""
    lung = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    lung.configure_airway_device("ETT", sex="male")
    vent = AnesthesiaVentilator()
    vent.is_on = False
    for _ in range(180):
        vent.step(1.0, lung, "spontaneous")
        assert math.isfinite(lung.volume) and math.isfinite(lung.p2)
    # Driven Rohrer expiration past 60 s must drive negative expiratory flow without 0 * inf NaN.
    lung.volume = 0.50
    vent.step(5.0, lung, "spontaneous", spontaneous_peep=0.0, collect_samples=True)
    assert vent.samples and min(sample[3] for sample in vent.samples) < -0.1
    assert math.isfinite(lung.volume) and math.isfinite(lung.p2)
    vent.is_on = True
    for _ in range(120):
        vent.step(0.05, lung, "vent")
    assert math.isfinite(lung.volume)
    assert vent.breath_count >= 1
    assert vent.monitors.tv_exp > 100.0
    assert vent.monitors.paw_peak > 10.0


@pytest.mark.invariant
def test_disconnected_apnea_dt_invariance_and_obstructive_spontaneous_past_60s(engine_factory):
    """Disconnected apnea is dt-invariant across APNEA_S and alarm onset without substep spin, and
    disconnected obstructive spontaneous breathing beyond 60 s keeps cyclic knots without dt drift."""
    # 1. Disconnected obstructive apnea stays dt-invariant on _since_exhalation without substep spin.
    v_fine, v_coarse = AnesthesiaVentilator(), AnesthesiaVentilator()
    l_fine = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    l_coarse = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    for lung in (l_fine, l_coarse):
        lung.bronchospasm = 0.75
        lung.effort.set_drive(0.0, 0.0)
    for _ in range(2000):
        v_fine.step(0.01, l_fine, None)
    for _ in range(20):
        v_coarse.step(1.0, l_coarse, None)
    assert v_fine._since_exhalation == pytest.approx(20.0, abs=1e-9)
    assert v_coarse._since_exhalation == pytest.approx(20.0, abs=1e-9)
    assert v_fine._since_measured == pytest.approx(v_coarse._since_measured, abs=1e-9)

    # 2. Ventilator APNEA_S (15 s) clearing matches across dt=0.01 s and dt=1.0 s despite float sum drift.
    for dt in (0.01, 1.0):
        vent = AnesthesiaVentilator()
        lung = RespiratoryMechanics(compliance=0.05, resistance=8.0)
        vent.is_on = True
        vent.update_settings(mode="CPAP", rr=0.0, peep=5.0, p_support=0.0)
        lung.effort.set_drive(12.0, 0.45)
        for _ in range(100):
            vent.step(0.1, lung, "vent")
        vent._since_measured = 0.0
        vent._since_breath = 0.0
        lung.effort.set_drive(0.0, 0.0)
        for _ in range(round((ventilator.APNEA_S - 1.0) / dt)):
            vent.step(dt, lung, "vent")
        assert vent.monitors.rr_total > 0.0
        for _ in range(round(1.0 / dt)):
            vent.step(dt, lung, "vent")
        assert vent.monitors.rr_total == 0.0

    # 3. Engine-level disconnected Apnea alarm timing matches across dt=0.01 s and dt=1.0 s.
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    base.give_drug_bolus("roc", 70.0)
    base.set_airway_mode("None")
    for _ in range(20):
        base.step(1.0)
    assert "Apnea" not in base.state.alarms
    eng_fine = copy.deepcopy(base)
    eng_coarse = copy.deepcopy(base)
    for _ in range(100):
        eng_fine.step(0.01)
    eng_coarse.step(1.0)
    assert eng_fine.vent._since_exhalation == pytest.approx(eng_coarse.vent._since_exhalation, abs=1e-6)
    assert "Apnea" in eng_fine.state.alarms and "Apnea" in eng_coarse.state.alarms

    # 4. Disconnected obstructive spontaneous breathing past 60 s stays cyclic and dt-invariant.
    l_obs_f = RespiratoryMechanics(compliance=0.05, resistance=14.0)
    l_obs_c = RespiratoryMechanics(compliance=0.05, resistance=14.0)
    for lung in (l_obs_f, l_obs_c):
        lung.bronchospasm = 0.75
        lung.effort.set_drive(14.0, 0.45)
    v_obs_f, v_obs_c = AnesthesiaVentilator(), AnesthesiaVentilator()
    for _ in range(round(90.0 / 0.05)):
        v_obs_f.step(0.05, l_obs_f, None)
    for _ in range(round(90.0 / 0.5)):
        v_obs_c.step(0.5, l_obs_c, None)
    assert l_obs_f.volume == pytest.approx(l_obs_c.volume, abs=1e-5)
    assert l_obs_f.p2 == pytest.approx(l_obs_c.p2, abs=1e-4)
    assert v_obs_f._since_exhalation < l_obs_f.effort.period
    assert v_obs_f._expiratory_clock(l_obs_f) < l_obs_f.effort.period


@pytest.mark.invariant
def test_settled_single_manual_breath_appends_to_recent_with_prior_breaths():
    """A settled single manual breath is appended to _recent even when prior breaths exist."""
    lung = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    vent = AnesthesiaVentilator()
    vent.is_on = False
    for _ in range(2):
        vent.step(0.1, lung, "spontaneous", bag=(12.0, 0.45), bag_p_max=35.0, trigger_manual_breath=True)
        for _ in range(30):
            vent.step(0.1, lung, "spontaneous", bag=(12.0, 0.45), bag_p_max=35.0)
    assert len(vent._recent) >= 1
    prior_tv = vent.monitors.tv_exp

    vent.step(0.1, lung, "spontaneous", bag=(12.0, 0.75), bag_p_max=35.0, trigger_manual_breath=True)
    for _ in range(60):
        vent.step(0.1, lung, "spontaneous", bag=(12.0, 0.75), bag_p_max=35.0)
    assert vent._manual_settled is True
    assert vent._recent_provisional is True
    assert vent._recent[-1][1] * 1000.0 == pytest.approx(750.0, abs=10.0)
    assert vent.monitors.tv_exp > prior_tv + 150.0


@pytest.mark.invariant
def test_cpr_segment_sga_rohrer_directional_resistance_and_extreme_bounds():
    """_cpr_segment on SGA applies Rohrer and directional glottic/collapse resistances without
    inverting tidal volume sign, and extreme flow/dt inputs stay bounded and finite."""
    def _cpr_flows(*, glottic_r: float = 0.0, collapse_r: float = 0.0, base_r: float = 6.0, zero_k2: bool = False):
        lung = RespiratoryMechanics(compliance=0.05, resistance=base_r)
        lung.reference_resistance = 6.0
        lung.collapse_resistance = collapse_r
        lung.configure_airway_device("SGA", sex="male")
        lung.glottic_exp_resistance = glottic_r
        if zero_k2:
            lung.tube_k2_insp = 0.0
            lung.tube_k2_exp = 0.0
        vent = AnesthesiaVentilator()
        vent.is_on = True
        vent.update_settings(mode="CPAP", rr=0.0, peep=5.0, p_support=0.0)
        vent._cpr_active = True
        vent._cpr_rate = 110.0
        vent._cpr_depth_cm = 5.5
        vent._cpr_recoil = 1.0
        vent._source = "vent"
        vent._cpr_clock = 0.08  # compression outflow
        q_out = vent._segment(lung, (0.0, 0.0)).flow(0.0)
        vent._driven_rohrer = None
        vent._cpr_lin = None
        vent._cpr_clock = 0.35  # recoil inflow
        lung.volume = -0.05
        q_in = vent._segment(lung, (0.0, 0.0)).flow(0.0)
        return q_out, q_in

    q_out_k2, q_in_k2 = _cpr_flows(zero_k2=False)
    q_out_0, q_in_0 = _cpr_flows(zero_k2=True)
    assert q_out_0 < q_out_k2 < 0.0
    assert 0.0 < q_in_k2 < q_in_0

    q_out_glot, q_in_glot = _cpr_flows(glottic_r=4.0)
    assert q_out_k2 < q_out_glot < 0.0
    assert q_in_glot == pytest.approx(q_in_k2, abs=1e-12)

    q_out_col0, q_in_col0 = _cpr_flows(base_r=14.0, collapse_r=0.0)
    q_out_col8, q_in_col8 = _cpr_flows(base_r=14.0, collapse_r=8.0)
    assert q_out_col8 < q_out_col0 < 0.0
    assert q_in_col8 == pytest.approx(q_in_col0, abs=1e-12)

    # Driven-inspiration (_cpr_driven) branch in PCV also applies SGA Rohrer and directional glottic resistance.
    def _cpr_driven_flow(*, glottic_r: float = 0.0, zero_k2: bool = False, cpr_clock: float, p_insp: float, vol: float):
        lung = RespiratoryMechanics(compliance=0.05, resistance=6.0)
        lung.configure_airway_device("SGA", sex="male")
        lung.glottic_exp_resistance = glottic_r
        if zero_k2:
            lung.tube_k2_insp = 0.0
            lung.tube_k2_exp = 0.0
        vent = AnesthesiaVentilator()
        vent.is_on = True
        vent.update_settings(mode="PCV", rr=12.0, tv=500.0, peep=5.0, p_insp=p_insp, ie="1:2")
        vent.step(0.2, lung, "vent", cpr_active=True)
        lung.volume = vol
        lung.p2 = 0.0
        vent._driven_rohrer = None
        vent._cpr_lin = None
        vent._cpr_clock = cpr_clock
        return vent._segment(lung, (0.0, 0.0)).flow(0.0)

    q_drv_in_k2 = _cpr_driven_flow(cpr_clock=0.35, p_insp=18.0, vol=0.0)
    q_drv_in_0 = _cpr_driven_flow(zero_k2=True, cpr_clock=0.35, p_insp=18.0, vol=0.0)
    q_drv_in_glot = _cpr_driven_flow(glottic_r=4.0, cpr_clock=0.35, p_insp=18.0, vol=0.0)
    assert 0.0 < q_drv_in_k2 < q_drv_in_0
    assert q_drv_in_glot == pytest.approx(q_drv_in_k2, abs=1e-12)

    q_drv_out_k2 = _cpr_driven_flow(cpr_clock=0.08, p_insp=5.0, vol=0.45)
    q_drv_out_0 = _cpr_driven_flow(zero_k2=True, cpr_clock=0.08, p_insp=5.0, vol=0.45)
    q_drv_out_glot = _cpr_driven_flow(glottic_r=4.0, cpr_clock=0.08, p_insp=5.0, vol=0.45)
    assert q_drv_out_0 < q_drv_out_k2 < q_drv_out_glot < 0.0

    # Full VCV+CPR stepping with SGA keeps positive delivered/exhaled tidal volume.
    lung_sga = RespiratoryMechanics(compliance=0.05, resistance=6.0)
    lung_sga.configure_airway_device("SGA", sex="male")
    lung_sga.glottic_exp_resistance = 4.0
    vent_sga = AnesthesiaVentilator()
    vent_sga.is_on = True
    vent_sga.update_settings(mode="VCV", rr=10.0, tv=500.0, peep=5.0, ie="1:2")
    for _ in range(120):
        vent_sga.step(0.1, lung_sga, "vent", cpr_active=True)
    assert vent_sga.monitors.tv_exp > 300.0

    # Extreme finite flows and huge dt stay clamped and finite.
    lung_ext = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    vent_ext = AnesthesiaVentilator()
    vent_ext.is_on = True
    vent_ext.step(
        1e9, lung_ext, "bag",
        fresh_flow_l_s=1e308, o2_flush_l_s=1e308,
        effort_cap=1e308, reservoir_volume=1e308, collect_samples=True,
    )
    assert vent_ext._fresh_flow_l_s == pytest.approx(ventilator.MAX_FLOW_L_S)
    assert vent_ext._o2_flush_l_s == pytest.approx(ventilator.MAX_FLOW_L_S)
    assert vent_ext._effort_cap == pytest.approx(ventilator.MAX_EFFORT_CAP_CMH2O)
    assert math.isfinite(lung_ext.volume) and math.isfinite(lung_ext.p2)
    assert math.isfinite(vent_ext.monitors.paw_peak) and math.isfinite(vent_ext.monitors.tv_exp)


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("mode", "extra", "effort"),
    [
        ("VCV", {"tv": 500.0}, (13.0, 0.25)),
        ("PCV", {"p_insp": 12.0}, (11.0, 0.30)),
        ("PCV-VG", {"tv": 500.0}, (11.0, 0.30)),
        ("SIMV-PC", {"p_insp": 14.0, "trigger": 4.0}, (14.0, 0.12)),
        ("SIMV-VG", {"tv": 500.0, "trigger": 4.0}, (11.0, 0.10)),
    ],
)
def test_upgraded_early_expiring_spont_breath_retains_mandatory_support_accounting(mode, extra, effort):
    """Upgrading a small early-expiring spontaneous breath to any mandatory mode sets inspiring=True
    and preserves it across pressure-ramp recoil so support_area and supported_vte stay intact."""
    lung = RespiratoryMechanics(compliance=0.055, resistance=8.0)
    vent = AnesthesiaVentilator()
    vent.is_on = True
    vent.update_settings(mode=mode, rr=12.0, peep=5.0, ie="1:2", **extra)
    lung.effort.set_drive(*effort)
    for _ in range(90):
        vent.step(1.0, lung, "vent")
    assert vent.monitors.mv_exp > 4.0
    assert vent.monitors.mv_supported / vent.monitors.mv_exp > 0.90


@pytest.mark.invariant
def test_zero_flow_subatmospheric_vc_hold_terminates_and_cpr_pause_clears_pmax_latch():
    """Zero-flow VCV hold at p2 < 0 terminates without looping, and pressure-limited CPR pauses recover full Vt once compressions stop."""
    lung = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    lung.p2 = -5.0
    vent = AnesthesiaVentilator()
    vent.is_on = True
    vent.update_settings(mode="VCV", rr=12.0, tv=500.0, peep=5.0, ie="1:2", p_max=40.0)
    vent.step(1.0, lung, "vent", reservoir_volume=0.0, fresh_flow_l_s=0.0)
    assert math.isfinite(lung.volume) and math.isfinite(lung.p2)
    assert math.isfinite(vent.monitors.paw_peak)

    # CPR pause with p_max set stays finite, limits inspiration, and recovers full Vt once compressions stop.
    lung_cpr = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    vent_cpr = AnesthesiaVentilator()
    vent_cpr.is_on = True
    vent_cpr.update_settings(mode="VCV", rr=12.0, tv=500.0, peep=5.0, ie="1:2", p_max=35.0, pause=20.0)
    for _ in range(60):
        vent_cpr.step(0.1, lung_cpr, "vent", cpr_active=True)
    assert math.isfinite(vent_cpr.monitors.paw_peak) and vent_cpr.monitors.paw_peak >= 35.0
    for _ in range(120):
        vent_cpr.step(0.1, lung_cpr, "vent", cpr_active=False)
    assert vent_cpr.monitors.tv_exp > 450.0 and vent_cpr.monitors.paw_peak < 25.0


@pytest.mark.invariant
def test_simv_interrupted_expiration_preserves_true_vte_and_alarms_smoothly(engine_factory):
    """Spontaneous interruption of a mandatory SIMV expiration preserves measured expired volume
    without a 75% jump, suppresses false low-VTe alarms when auto-PEEP is low and inspiration was
    full, and still alarms on air trapping (high auto-PEEP) or inspiratory leak."""
    from anasim.core.monitors import _compute_alarm_values
    from anasim.machine.ventilator import MeasuredBreath

    lung = RespiratoryMechanics(compliance=0.05, resistance=8.0)
    vent = AnesthesiaVentilator()
    vent.is_on = True
    vent.update_settings(mode="SIMV-VC", rr=12.0, tv=500.0, peep=5.0, t_insp=1.0)
    vent._source = "vent"

    # Synthetic 500 mL mandatory breath with 125 mL retained: no jump across 374.99 -> 375.00 mL.
    for exp_l in (0.37499, 0.375, 0.400):
        vent._measured = MeasuredBreath(
            kind="VC", mandatory=True, t=2.0, inspiring=False,
            inspired=0.500, expired=exp_l, paw_peak=20.0, area=20.0,
        )
        lung.volume = 0.125
        vent._finish(lung, interrupted_by_spont=True)
        assert vent.monitors.tv_exp_mandatory == pytest.approx(exp_l * 1000.0, abs=1e-6)
        assert vent.monitors.tv_insp_mandatory == pytest.approx(500.0, abs=1e-6)
        assert vent.monitors.mandatory_exp_interrupted is True

    # Healthy tachypneic interrupted breath (auto_peep_mandatory < 2.5, full Vt inspired) does not nuisance-alarm.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=71), start=True)
    eng.vent.update_settings(mode="SIMV-VC", rr=12.0, tv=500.0, peep=5.0, t_insp=1.0)
    eng.vent.monitors.tv_exp_mandatory = 380.0
    eng.vent.monitors.tv_insp_mandatory = 500.0
    eng.vent.monitors.mandatory_exp_interrupted = True
    eng.vent.monitors.auto_peep_mandatory = 0.8
    eng.vent.monitors.auto_peep = 0.8
    vals_ok = _compute_alarm_values(
        eng, sealed=True, loc_val=1.0, mac_sevo=1.0, bypass_silence=False,
        update_bis_latch=False, vent_active=True,
    )
    assert vals_ok["VTe"] is None

    # Severe air trapping on the mandatory breath (auto_peep_mandatory >= 2.5) evaluates true expired volume
    # even if a subsequent spontaneous breath lowers live auto_peep below 2.5.
    eng.vent.monitors.auto_peep_mandatory = 4.0
    eng.vent.monitors.auto_peep = 1.5
    vals_trap = _compute_alarm_values(
        eng, sealed=True, loc_val=1.0, mac_sevo=1.0, bypass_silence=False,
        update_bis_latch=False, vent_active=True,
    )
    assert vals_trap["VTe"] is not None and vals_trap["VTe"] == pytest.approx(76.0, abs=0.5)

    # True inspiratory under-delivery still flags low VTe even when auto_peep_mandatory is low.
    eng.vent.monitors.auto_peep_mandatory = 0.5
    eng.vent.monitors.auto_peep = 0.5
    eng.vent.monitors.tv_insp_mandatory = 350.0
    vals_leak = _compute_alarm_values(
        eng, sealed=True, loc_val=1.0, mac_sevo=1.0, bypass_silence=False,
        update_bis_latch=False, vent_active=True,
    )
    assert vals_leak["VTe"] is not None and vals_leak["VTe"] == pytest.approx(70.0, abs=0.5)

    # Full consecutive SIMV-VC breath sequence with elevated resistance and fast spontaneous breaths:
    # intervening spontaneous breaths lowering live auto_peep must not reset the low-VTe alarm timer.
    simv_lung = RespiratoryMechanics(compliance=0.05, resistance=16.0)
    simv_lung.effort.set_drive(20.0, 0.35)
    simv_vent = AnesthesiaVentilator()
    simv_vent.is_on = True
    simv_vent.update_settings(mode="SIMV-VC", tv=500.0, rr=10.0, peep=5.0, t_insp=1.6, p_support=5.0)
    simv_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=72), start=True)
    simv_eng.vent = simv_vent
    simv_eng.resp_mech = simv_lung
    low_vte_fired = False
    saw_lower_live_auto_peep = False
    for _ in range(1200):  # 60 s at 0.05 s
        simv_vent.step(0.05, simv_lung, "vent")
        vals = _compute_alarm_values(
            simv_eng, sealed=True, loc_val=1.0, mac_sevo=1.0, bypass_silence=False,
            update_bis_latch=False, vent_active=True,
        )
        if simv_vent.monitors.auto_peep_mandatory >= 2.5 and simv_vent.monitors.auto_peep < 2.5:
            saw_lower_live_auto_peep = True
        active = simv_eng.alarms.update(vals, 0.05)
        if any("VTe" in name for name in active):
            low_vte_fired = True
            break
    assert saw_lower_live_auto_peep is True
    assert low_vte_fired is True


@pytest.mark.invariant
def test_ventilator_cpr_elapsed_resets_when_cpr_stops():
    """AnesthesiaVentilator._cpr_elapsed resets to 0.0 as soon as cpr_active turns off."""
    lung = RespiratoryMechanics()
    vent = AnesthesiaVentilator()
    vent.is_on = True
    vent.update_settings(mode="VCV", tv=500.0, rr=10.0, peep=5.0, ie_ratio=0.5)
    for _ in range(20):
        vent.step(0.1, lung, "vent", cpr_active=True, cpr_rate=110.0)
    assert vent._cpr_elapsed > 1.5
    vent.step(0.1, lung, "vent", cpr_active=False, cpr_rate=110.0)
    assert vent._cpr_elapsed == 0.0


@pytest.mark.invariant
def test_stationary_limit_hold_does_not_infinite_loop():
    """Stationary paw_hold == cap with dpaw_hold == 0.0 terminates cleanly in MANUAL and VC holds."""
    # Reproducer 1: bag and spontaneous-triggered manual breaths with spontaneous_peep == bag_p_max and empty reservoir.
    for mode, trigger_manual in (("bag", False), ("spontaneous", True)):
        lung = RespiratoryMechanics(compliance=0.05, resistance=10.0)
        lung.volume = 0.0
        lung.p2 = 0.0
        vent = AnesthesiaVentilator()
        vent.step(
            2.0,
            lung,
            mode,
            bag=(12.0, 0.5),
            bag_p_max=10.0,
            spontaneous_peep=10.0,
            reservoir_volume=0.0,
            trigger_manual_breath=trigger_manual,
        )
        assert math.isfinite(lung.volume) and math.isfinite(lung.p2)
        assert math.isfinite(vent.paw) and math.isfinite(vent.flow)

    # Reproducer 2: VC inspiratory pause where recoil == p_max - peep and lung.p2 == 0.0.
    lung_vc = RespiratoryMechanics(compliance=0.05, resistance=10.0)
    lung_vc.viscoelastic_ratio = 0.0
    vent_vc = AnesthesiaVentilator()
    vent_vc.is_on = True
    vent_vc.update_settings(mode="VCV", rr=12.0, tv=500.0, peep=5.0, p_max=15.0, ie="1:2", pause=20.0)
    # Start a VC breath and jump straight into its inspiratory pause at exact recoil == p_max - peep.
    vent_vc.step(0.01, lung_vc, "vent")
    assert vent_vc._breath is not None and vent_vc._breath.kind == "VC"
    vent_vc._breath.t = vent_vc._breath.flow_end
    vent_vc._breath.delivered = True
    vent_vc._breath.limited = True
    lung_vc.volume = (vent_vc.settings.p_max - vent_vc.settings.peep) * lung_vc.compliance
    lung_vc.p2 = 0.0
    vent_vc.step(2.0, lung_vc, "vent")
    assert math.isfinite(lung_vc.volume) and math.isfinite(lung_vc.p2)
    assert math.isfinite(vent_vc.paw) and math.isfinite(vent_vc.flow)
    assert not vent_vc.inspiring
