
import copy
import math
from itertools import pairwise

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.monitors.capno import Capnograph, EtCO2Readout, step_capno_batch
from anasim.monitors.nibp import NIBPMonitor


class _FixedRng:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


def _cuff_cycle(rng, true_map, true_sys, true_dia, rhythm=RhythmType.SINUS):
    monitor = NIBPMonitor(rng=rng)
    monitor.trigger()
    t = 0.0
    while monitor.is_cycling:
        t += 0.5
        monitor.step(
            0.5, t, true_map=true_map, true_sys=true_sys, true_dia=true_dia, rhythm_type=rhythm
        )
    return monitor.latest_reading


class TestNIBP:
    @pytest.mark.invariant
    def test_cuff_cycle_timing_does_not_depend_on_step_size(self):
        def _run(dt: float):
            monitor = NIBPMonitor(rng=_FixedRng(0.99))
            monitor.trigger()
            time = 0.0
            while monitor.is_cycling:
                time += dt
                pressure = monitor.step(dt, time, 90.0, 120.0, 75.0, RhythmType.SINUS)
                assert 0.0 <= pressure <= 160.0
            return monitor.latest_reading

        ref = _run(0.01)
        assert ref.timestamp is not None and 5.0 < ref.timestamp < 30.0
        assert ref.map == 90.0
        for dt in (0.1, 0.5, 1.0, 15.0):
            reading = _run(dt)
            assert reading.timestamp == pytest.approx(ref.timestamp)
            assert reading.map == 90.0

    def test_cuff_reads_on_its_interval_and_tracks_map(self, engine_factory):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", dt=0.5, rng_seed=123),
            start=True,
        )
        assert engine.nibp.interval == pytest.approx(300.0)
        engine.set_nibp_interval(60.0)
        readings = []
        last_timestamp = engine.state.nibp_timestamp
        for _ in range(140):
            engine.step(1.0)
            if engine.state.nibp_timestamp != last_timestamp:
                last_timestamp = engine.state.nibp_timestamp
                readings.append((engine.state.time, engine.state.nibp_map, engine.state.map))

        assert len(readings) >= 3
        assert np.diff([time for time, _, _ in readings]) == pytest.approx(60.0, abs=2.0)
        for _, nibp_map, true_map in readings:
            assert nibp_map == pytest.approx(true_map, abs=5.0)

    def test_cuff_fails_or_overreads_in_shock_and_gives_nothing_in_arrest(self):
        failed = _cuff_cycle(_FixedRng(0.0), true_map=35.0, true_sys=55.0, true_dia=25.0)
        assert failed.timestamp is None

        reading = _cuff_cycle(_FixedRng(0.99), true_map=40.0, true_sys=60.0, true_dia=30.0)
        assert reading.timestamp is not None
        assert reading.map > 40.0
        assert reading.systolic > 60.0

        arrest = _cuff_cycle(np.random.default_rng(0), 0.0, 0.0, 0.0, rhythm=RhythmType.ASYSTOLE)
        assert arrest.timestamp is None

    @pytest.mark.invariant
    def test_shock_boundary_is_continuous(self):
        """Crossing MAP 60 mmHg does not step-jump NIBP bias or failure rate."""
        above = [
            _cuff_cycle(_FixedRng(q), true_map=60.0, true_sys=85.0, true_dia=48.0)
            for q in np.linspace(0.05, 0.95, 19)
        ]
        below = [
            _cuff_cycle(_FixedRng(q), true_map=59.9, true_sys=84.9, true_dia=47.9)
            for q in np.linspace(0.05, 0.95, 19)
        ]
        assert all(r.timestamp is not None for r in above)
        assert all(r.timestamp is not None for r in below)
        assert abs(np.mean([r.map for r in above]) - np.mean([r.map for r in below])) < 0.5

    def test_vf_during_deflation_invalidates_cuff_reading(self):
        """VF during cuff deflation fails even if sinus returns on the final step."""
        mon = NIBPMonitor(rng=np.random.default_rng(1))
        mon.trigger()
        t = 0.0
        while mon.is_cycling:
            t += 0.5
            rhythm = RhythmType.VFIB if t < 10.8 else RhythmType.SINUS
            p_map, p_sys, p_dia = (8.0, 8.0, 8.0) if rhythm == RhythmType.VFIB else (80.0, 105.0, 65.0)
            mon.step(0.5, t, p_map, p_sys, p_dia, rhythm)
        assert mon.measurement_failed and mon.latest_reading.timestamp is None
        mon.reset()
        assert mon.measurement_failed is False
        assert mon.failed_timestamp is None

    def test_afib_oscillometric_scatter_and_pressure_ordering(self):
        """AFib exhibits oscillometric scatter, occasional retry failure, and DBP <= MAP <= SBP."""
        rng = np.random.default_rng(7)
        afib_maps = []
        afib_failures = 0
        for _ in range(40):
            m = NIBPMonitor(rng=rng)
            m.trigger()
            t = 0.0
            while m.is_cycling:
                t += 0.5
                m.step(0.5, t, 85.0, 115.0, 70.0, RhythmType.AFIB)
            if m.measurement_failed:
                afib_failures += 1
            else:
                r = m.latest_reading
                assert r.diastolic <= r.map <= r.systolic
                afib_maps.append(r.map)
        assert afib_failures >= 1
        assert np.std(afib_maps) > 1.5

        # Narrow pulse pressure under AFib still preserves DBP <= MAP <= SBP.
        narrow = NIBPMonitor(rng=np.random.default_rng(42))
        t = 0.0
        valid = 0
        for _ in range(40):
            narrow.trigger()
            for _ in range(20):
                t += 1.0
                narrow.step(1.0, t, 64.0, 72.0, 60.0, RhythmType.AFIB)
            if not narrow.measurement_failed:
                valid += 1
                r = narrow.latest_reading
                assert r.diastolic <= r.map <= r.systolic
            t += 5.0
        assert valid >= 20


class TestCapnography:
    def test_obstruction_keeps_impedance_effort_and_expires_end_tidal_reading(self, awake_engine, advance_time):
        engine = awake_engine
        engine.set_airway_mode("ETT")
        advance_time(engine, 30.0, dt=0.5, monitors=True)
        last_endpoint = engine.state.display_etco2
        assert engine.state.etco2_signal_valid and last_endpoint > 20.0

        engine.set_airway_obstruction(1.0)
        engine.step(0.1)
        assert engine.state.capno_co2 == 0.0
        assert engine.state.etco2_signal_valid
        assert engine.state.display_etco2 == last_endpoint
        advance_time(engine, 16.0, dt=0.1, monitors=True)
        assert not engine.state.etco2_signal_valid and engine.state.display_etco2 == 0.0

        engine.set_airway_mode("None")
        engine.step(0.1)
        assert engine.state.rr > 8.0
        assert engine.state.vt == engine.state.mv == engine.state.va == 0.0
        effort_before_block = engine.resp_mech.effort.amplitude
        engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
        advance_time(engine, 120.0, dt=2.0, monitors=False)
        engine.step(0.5)
        # Residual diaphragm contractions are physically capped by remaining muscle capacity.
        assert engine.resp.state.muscle_factor < 0.2
        assert engine.resp_mech.effort.amplitude < effort_before_block
        assert engine.resp_mech.effort.amplitude <= engine.resp_mech.effort.muscle.available_pressure + 0.1
        assert engine.state.vt == engine.state.mv == engine.state.va == 0.0
        assert not engine.state.etco2_signal_valid

    def test_patient_effort_during_exhalation_notches_the_plateau(self):
        """A curare cleft draws fresh gas past the port without latching a false low EtCO2."""
        def exhale(capno, notch, readout=None):
            trace = []
            for k in range(150):
                volume = -0.004
                if notch and 50 <= k < 55:
                    volume = 0.006  # 30 mL drawn in over 0.1 s
                elif notch and 55 <= k < 62:
                    volume = -0.0043  # Breathed out again, so the drawn-in gas returns first
                co2 = capno.step(0.02, volume, 38.0)
                if readout is not None:
                    readout.update(
                        0.02, capno.exhaling, co2, inhaled_l=capno._inhaled,
                        dead_space_l=capno.dead_space, breath_index=capno.breath_index,
                    )
                trace.append(co2)
            return trace

        smooth = exhale(Capnograph(0.15), notch=False)
        notched_capno = Capnograph(0.15)
        readout = EtCO2Readout()
        notched_capno.step(0.5, 0.5, 38.0)
        readout.update(
            0.5, notched_capno.exhaling, notched_capno.co2, inhaled_l=notched_capno._inhaled,
            dead_space_l=notched_capno.dead_space, breath_index=notched_capno.breath_index,
        )
        notched = exhale(notched_capno, notch=True, readout=readout)
        notched_capno.step(0.5, 0.5, 38.0)
        readout.update(
            0.5, notched_capno.exhaling, notched_capno.co2, inhaled_l=notched_capno._inhaled,
            dead_space_l=notched_capno.dead_space, breath_index=notched_capno.breath_index,
        )
        # Phase I holds inspired gas until the dead space empties, then the plateau rises to end-tidal.
        assert smooth[5] < 1.0 and smooth[-1] == pytest.approx(38.0, abs=1.5)
        dip = max(a - b for a, b in zip(smooth, notched, strict=True))
        assert dip > 10.0
        assert notched[-1] == pytest.approx(smooth[-1], abs=1.0)
        assert readout.value == pytest.approx(38.0, abs=1.5)

    @staticmethod
    def _capnogram_rate(engine, seconds=20.0, dt=0.1):
        """Rate from intervals between CO2 rises, without partial-window count bias."""
        rises = []
        above = engine.state.capno_co2 > 15.0
        for _ in range(int(seconds / dt)):
            engine.step(dt)
            now = engine.state.capno_co2 > 15.0
            if now and not above:
                rises.append(engine.state.time)
            above = now
        return 60.0 / np.mean(np.diff(rises)) if len(rises) >= 2 else 0.0

    def test_changing_tidal_volumes_preserves_the_current_co2_endpoint(self):
        capno = Capnograph(0.15)
        peaks = []
        for volume in (0.5, 1.0, 0.5, 1.0):
            for _ in range(150):
                capno.step(0.01, volume / 150, 38.0)
            expired = []
            for i in range(350):
                change = -volume * (np.exp(-i * 0.01 / 0.6) - np.exp(-(i + 1) * 0.01 / 0.6))
                expired.append(capno.step(0.01, change, 38.0))
            peaks.append(max(expired))
        assert peaks == pytest.approx([38.0] * 4, abs=0.5)

        capno = Capnograph(0.15)
        capno.step(0.1, 0.5, 40.0)
        for _ in range(30):
            capno.step(0.1, -0.015, 40.0)
        for _ in range(200):
            capno.step(0.1, -0.0001, 40.0)
        assert capno.co2 < 2.0
        for _ in range(15):
            resumed = capno.step(0.1, -0.015, 40.0)
        assert resumed == pytest.approx(40.0, abs=0.5)

    @pytest.mark.parametrize(("mode", "p_insp"), [("VCV", 0.0), ("PSV", 10.0), ("CPAP", 0.0)])
    def test_capnogram_follows_spontaneous_breaths_over_backup_and_after_stop(
        self, engine_factory, advance_time, mode, p_insp
    ):
        engine = engine_factory(config=SimulationConfig(mode="awake"), start=True)
        engine.set_airway_mode("ETT")
        advance_time(engine, 5.0, dt=0.1, monitors=True)

        engine.set_vent_settings(rr=6.0, vt=0.5, peep=5.0, ie="1:2", mode=mode, p_insp=p_insp)
        engine.set_vent_power(True)
        advance_time(engine, 2.0, dt=0.1, monitors=True)
        assert engine.state.rr > 8.0

        capno_rr = self._capnogram_rate(engine)
        assert capno_rr == pytest.approx(engine.state.rr, abs=2.0)
        assert abs(capno_rr - 6.0) > 1.5

        engine.set_vent_power(False)
        assert self._capnogram_rate(engine) == pytest.approx(engine.state.rr, abs=2.0)

    def test_psv_apnea_backup_restores_ventilation_and_capnography(self, awake_engine, advance_time):
        engine = awake_engine
        engine.set_airway_mode("ETT")
        # This pressure and duration provide adequate ventilation for the backup scenario.
        engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="PSV", p_insp=10.0, t_insp=1.7)
        engine.set_vent_power(True)
        engine.give_drug_bolus("Rocuronium", 0.8 * engine.patient.weight)
        advance_time(engine, 130.0, dt=2.0, monitors=False)
        advance_time(engine, 20.0, dt=0.5, monitors=True)
        assert engine.resp.state.apnea
        assert engine.state.mv > 5.0
        assert engine.state.etco2_signal_valid
        assert engine.state.display_etco2 == pytest.approx(engine.state.etco2, abs=2.0)
        assert self._capnogram_rate(engine) == pytest.approx(12.0, abs=1.0)

        engine.set_airway_mode("None")
        engine.step(0.1)
        assert engine.state.capno_co2 == 0.0
        assert not engine.etco2_readout.awaiting_first_breath
        assert not engine.state.etco2_signal_valid
        assert engine.state.alarms["EtCO2"]["low"]
        engine.set_airway_mode("ETT")
        engine.step(0.1)
        assert not engine.state.etco2_signal_valid  # A fresh exhalation is required.
        advance_time(engine, engine.vent.apnea_backup_s + 10.0, dt=0.1, monitors=True)
        assert engine.state.etco2_signal_valid

    def test_first_breath_capnography_after_apneic_intubation(self, engine_factory, advance_time):
        """Breath 1 after apneic intubation immediately produces a capnogram and valid EtCO2."""
        engine = engine_factory(config=SimulationConfig(mode="awake", dt=0.1, rng_seed=1), start=True)
        engine.give_drug_bolus("propofol", 200.0)
        engine.give_drug_bolus("roc", 70.0)
        advance_time(engine, 90.0, dt=2.0, monitors=False)

        engine.set_airway_mode("ETT")
        engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        engine.set_vent_power(True)

        peak_capno = 0.0
        for _ in range(50):
            engine.step(0.1)
            peak_capno = max(peak_capno, engine.state.capno_co2)
        assert peak_capno > 20.0
        advance_time(engine, 15.0, dt=0.5)
        assert engine.state.etco2_signal_valid and engine.state.display_etco2 > 25.0

    def test_partial_obstruction_preserves_alveolar_etco2_endpoint(self, engine_factory, advance_time):
        """Partial airway narrowing preserves the alveolar EtCO2 ceiling."""
        narrowed = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
        narrowed.set_airway_obstruction(0.45)
        narrowed.set_vent_settings(rr=8, vt=0.65, peep=5.0, ie="1:3", mode="VCV")
        advance_time(narrowed, 45.0, dt=0.5)
        assert narrowed.airway_status.patency < 0.70
        assert narrowed.state.display_etco2 == pytest.approx(narrowed.resp.state.etco2, abs=2.5)

    def test_apnea_holds_gas_fractions_before_blanking_and_alarming(self, engine_factory, advance_time):
        """Sustained apnea holds last exhaled gas fractions before washing capno_co2 to 0, zeroing VT/RR/MV, and alarming."""
        apneic = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=1),
            start=True,
        )
        apneic.give_drug_bolus("roc", 80.0)
        apneic.set_vent_power(False)
        # Allow passive exhalation from PEEP 5 to APL 0 (~3.8 s) to finish before checking apnea hold.
        advance_time(apneic, 4.0, dt=0.5)
        sevo_0, o2_0 = apneic.state.et_sevo, apneic.state.et_o2
        assert sevo_0 > 1.0 and o2_0 > 25.0
        apneic.pk_sevo.state.p_alv = 0.001
        advance_time(apneic, 5.0, dt=0.5)
        assert apneic.state.etco2_signal_valid
        assert apneic.state.et_sevo == pytest.approx(sevo_0, rel=1e-4)
        assert apneic.state.et_o2 == pytest.approx(o2_0, rel=1e-4)
        advance_time(apneic, 6.0, dt=0.5)
        assert apneic.state.capno_co2 == 0.0
        advance_time(apneic, 6.0, dt=0.5)
        assert apneic.state.vt == apneic.state.rr == apneic.state.mv == 0.0
        assert not apneic.state.etco2_signal_valid
        assert apneic.state.et_sevo == apneic.state.et_o2 == apneic.state.et_mac == 0.0
        assert apneic.state.alarms["EtCO2"]["low"]

    def test_slow_vcv_rate_keeps_etco2_valid(self, engine_factory, advance_time):
        """Slow VCV (RR 3.5/min, 17.1 s period) does not blank EtCO2 or fire false LOW EtCO2."""
        slow = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
        slow.set_vent_settings(mode="VCV", rr=3.5, vt=0.65, peep=5.0, ie="1:2")
        advance_time(slow, 60.0, dt=0.5)
        for _ in range(60):
            slow.step(0.5)
            assert slow.state.etco2_signal_valid
            assert slow.state.display_etco2 > 30.0
            assert "EtCO2" not in slow.state.alarms

    @pytest.mark.invariant
    def test_arrest_etco2_washout_is_monotonic_and_preserves_et_gases(self, engine_factory):
        """No-flow EtCO2 washout declines monotonically while keeping live end-tidal O2 and sevoflurane."""
        washout = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=1),
            start=True,
        )
        washout.set_rhythm("ASYSTOLE")
        readings = []
        for _ in range(360):
            washout.step(0.5)
            if washout.state.etco2_signal_valid:
                readings.append(washout.state.display_etco2)
        assert readings and readings[0] > 30.0 and readings[-1] < 5.0
        for prev, curr in pairwise(readings):
            assert curr <= prev + 1e-6
        assert washout.etco2_readout.gas_valid
        assert washout.state.et_o2 > 50.0
        assert washout.state.et_sevo > 0.5

    def test_cpr_couples_to_airway_waveforms_and_clears_on_disconnect(self, engine_factory, advance_time):
        """110/min CPR mechanically couples into Paw, Flow, and CO2 when sealed, produces passive
        ripples with apnea timeout when the ventilator is off, and clears on disconnect."""
        cpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=1), start=True)
        cpr.set_rhythm("ASYSTOLE")
        cpr.set_chest_compressions(True)
        advance_time(cpr, 40.0, dt=0.2)
        cpr.output_buffer.clear()
        advance_time(cpr, 5.0, dt=0.2)
        samples = list(cpr.output_buffer)
        paws = [s.paw for s in samples]
        flows = [s.flow for s in samples]
        co2s = [s.capno_co2 for s in samples]
        assert max(paws) > 35.0 and cpr.state.paw_peak > 35.0
        assert math.isnan(cpr.state.paw_plat)
        assert max(flows) > 15.0 and min(flows) < -35.0
        assert 15.0 <= cpr.state.display_etco2 <= 25.0
        assert cpr.state.display_etco2 == pytest.approx(cpr.state.etco2, abs=5.5)
        plateau = [c for c in co2s if c > 4.0]
        assert max(plateau) - min(plateau) > 5.0

        # Apneic CPR shows passive compression Paw/Flow/CO2 ripples without fake breaths or EtCO2 lock.
        cpr.set_vent_power(False)
        advance_time(cpr, 25.0, dt=0.2)
        cpr.output_buffer.clear()
        advance_time(cpr, 3.0, dt=0.2)
        apneic = list(cpr.output_buffer)
        assert max(s.paw for s in apneic) > 1.0 and min(s.paw for s in apneic) < 0.0
        assert max(s.flow for s in apneic) > 3.0 and min(s.flow for s in apneic) < -8.0
        assert max(s.capno_co2 for s in apneic) < 10.0
        assert cpr.state.rr == 0.0 and cpr.state.mv == 0.0
        assert not cpr.state.etco2_signal_valid

        # Disconnecting removes Y-piece compression signals completely.
        cpr.set_airway_mode("None")
        advance_time(cpr, 1.0, dt=0.2)
        cpr.output_buffer.clear()
        advance_time(cpr, 2.0, dt=0.2)
        disc = list(cpr.output_buffer)
        assert all(abs(s.paw) < 0.05 and abs(s.flow) < 0.2 and s.capno_co2 == 0.0 for s in disc)

    def test_zero_co2_cycles_and_idle_airway_interrupt_expire_gas_validity(self):
        """Unsampled zero-CO2 cycles do not set gas_valid, and idle-airway interrupts expire latched readings."""
        empty_ro = EtCO2Readout()
        empty_ro.update(0.5, False, 0.0, inhaled_l=0.4, dead_space_l=0.15, breath_index=1)
        assert not empty_ro.gas_valid

        ro = EtCO2Readout()
        for _ in range(10):
            for _ in range(15):
                ro.update(0.1, True, 18.0, inhaled_l=0.0, dead_space_l=0.15, breath_index=0)
            for _ in range(10):
                ro.update(0.1, False, 0.0, inhaled_l=0.08, dead_space_l=0.15, breath_index=0)
        assert ro.valid and ro.value == pytest.approx(18.0)

        for _ in range(300):
            ro.interrupt(0.1, disconnected=False, idle_airway=True)
        assert not ro.valid and not ro.gas_valid

    def test_shallow_breathing_stays_valid_while_apneic_cpr_ripples_expire(self):
        """Shallow breaths following a full breath latch EtCO2, while apneic CPR ripples expire."""
        ro_sh = EtCO2Readout()
        for _ in range(10):
            ro_sh.update(0.1, False, 0.0, inhaled_l=0.45, dead_space_l=0.15, breath_index=1)
        for _ in range(15):
            ro_sh.update(0.1, True, 38.0, inhaled_l=0.0, dead_space_l=0.15, breath_index=1)
        ro_sh.update(0.1, False, 0.0, inhaled_l=0.0, dead_space_l=0.15, breath_index=1)  # end_pause
        for _ in range(10):
            for _ in range(10):
                ro_sh.update(0.1, False, 0.0, inhaled_l=0.08, dead_space_l=0.15, breath_index=1)
            for _ in range(15):
                ro_sh.update(0.1, True, 22.0, inhaled_l=0.0, dead_space_l=0.15, breath_index=1)
        assert ro_sh.valid and ro_sh.value == pytest.approx(22.0)

        ro_cpr = EtCO2Readout()
        for _ in range(10):
            ro_cpr.update(0.1, False, 0.0, inhaled_l=0.45, dead_space_l=0.15, breath_index=1)
        for _ in range(15):
            ro_cpr.update(0.1, True, 38.0, inhaled_l=0.0, dead_space_l=0.15, breath_index=1)
        for _ in range(100):
            ro_cpr.update(0.3, True, 2.5, inhaled_l=0.0, dead_space_l=0.15, breath_index=1, cpr_oscillating=True)
            ro_cpr.update(0.3, False, 0.0, inhaled_l=0.03, dead_space_l=0.15, breath_index=1, cpr_oscillating=True)
        assert not ro_cpr.valid


@pytest.mark.invariant
def test_paused_poor_mask_seal_clears_capno_immediately(engine_factory, advance_time):
    """Setting mask seal below 0.05 while paused clears capnography validity and et_sevo immediately."""
    sync_e = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=2),
        start=True,
    )
    sync_e.set_airway_mode("Mask")
    sync_e.set_mask_seal(1.0)
    advance_time(sync_e, 15.0, dt=0.5)
    sync_e.stop()
    sync_e.set_mask_seal(0.02)
    assert not sync_e.state.etco2_signal_valid and sync_e.state.et_sevo == 0.0


@pytest.mark.invariant
def test_apneic_setter_preserves_zero_et_gas(engine_factory, advance_time):
    """An apneic no-op setter does not resurrect expired end-tidal gas readings."""
    sync_e = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=2),
        start=True,
    )
    sync_e.set_airway_mode("ETT")
    sync_e.set_vent_power(False)
    advance_time(sync_e, 25.0, dt=0.5)
    assert sync_e.state.et_sevo == 0.0
    sync_e.set_bronchospasm(0.0)
    assert sync_e.state.et_sevo == 0.0 and sync_e.state.et_o2 == 0.0


@pytest.mark.clinical
def test_yaron_1996_and_blanch_1999_obstructive_capnogram_slope():
    """Time-based Phase III steepening calibrated to Yaron 1996 (acute asthma ~2.0x control)
    and bounded above using Blanch 1999 (volumetric capnography in severe ALI/ARDS, ~3-4x)."""
    def _slope(obstruction: float) -> float:
        cap = Capnograph(0.15)
        for _ in range(100):
            cap.step(0.01, 0.005, 40.0)
        vals = [cap.step(0.01, -0.003, 40.0, obstruction=obstruction) for _ in range(180)]
        return (vals[175] - vals[120]) / 0.55

    normal = _slope(0.0)
    moderate = _slope(0.5)
    severe = _slope(1.0)
    assert 2.0 < normal < 10.0
    assert 1.8 <= moderate / normal <= 3.5
    assert 3.0 <= severe / normal <= 5.5


def test_capnography_handles_slow_rr_and_abrupt_co2_drop():
    """Slow breathing (RR 2-5/min) stays valid during active exhalation without false blanking,
    while full-volume abrupt EtCO2 drops update immediately and isolated shallow breaths are filtered."""
    ro = EtCO2Readout()
    ro.seed(38.0)
    # 1. Slow breathing at RR = 3/min (period 20 s): valid throughout the breath cycle.
    for cycle_i in range(3):
        for _ in range(150):  # 15 s inspiration / pause
            ro.update(0.1, exhaling=False, co2=0.0, inhaled_l=0.5, dead_space_l=0.15, expected_period_s=20.0)
        for step_i in range(50):  # 5 s exhalation rising to 38 mmHg
            co2 = 38.0 * min(1.0, (step_i + 1) / 25.0)
            ro.update(0.1, exhaling=True, co2=co2, inhaled_l=0.5, dead_space_l=0.15, expected_period_s=20.0)
        assert ro.valid, f"Signal blanked at slow RR cycle {cycle_i}"
        assert ro.value == pytest.approx(38.0, abs=1.0)

    # 2. Isolated shallow breath is filtered, whereas a full-VT abrupt CO2 drop updates immediately.
    ro.update(0.1, exhaling=False, co2=0.0, inhaled_l=0.08, dead_space_l=0.15, expected_period_s=5.0)
    for _ in range(5):
        ro.update(0.1, exhaling=True, co2=10.0, inhaled_l=0.08, dead_space_l=0.15, expected_period_s=5.0)
    ro.update(0.1, exhaling=False, co2=0.0, inhaled_l=0.08, dead_space_l=0.15, expected_period_s=5.0)
    assert ro.value > 30.0  # Shallow artifact rejected.

    ro.update(0.1, exhaling=False, co2=0.0, inhaled_l=0.50, dead_space_l=0.15, expected_period_s=5.0)
    for _ in range(25):
        ro.update(0.1, exhaling=True, co2=14.0, inhaled_l=0.50, dead_space_l=0.15, expected_period_s=5.0)
    ro.update(0.1, exhaling=False, co2=0.0, inhaled_l=0.50, dead_space_l=0.15, expected_period_s=5.0)
    assert ro.value == pytest.approx(14.0, abs=1.0)

    # 3. Multiple rapid shallow interposed breaths (< dead space) do not overwrite a recent full-breath EtCO2 peak.
    ro.seed(52.0)
    for _ in range(10):
        ro.update(0.1, exhaling=False, co2=0.0, inhaled_l=0.50, dead_space_l=0.15, expected_period_s=10.0)
    for _ in range(25):
        ro.update(0.1, exhaling=True, co2=52.0, inhaled_l=0.50, dead_space_l=0.15, expected_period_s=10.0)
    for _ in range(3):
        for _ in range(5):
            ro.update(0.1, exhaling=False, co2=0.0, inhaled_l=0.09, dead_space_l=0.15, expected_period_s=10.0)
        for _ in range(5):
            ro.update(0.1, exhaling=True, co2=11.0, inhaled_l=0.09, dead_space_l=0.15, expected_period_s=10.0)
    assert ro.valid and ro.value == pytest.approx(52.0, abs=1.0)


@pytest.mark.invariant
def test_light_to_full_mid_breath_resync_preserves_capno_and_apnea_timer(engine_factory, advance_time):
    """Transitioning from light stepping to full stepping mid-breath preserves EtCO2 validity and apnea timer."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=14), start=True)
    advance_time(eng, 17.5, dt=0.5, monitors=False)
    max_apnea = 0.0
    for _ in range(60):
        eng.step(0.1)
        max_apnea = max(max_apnea, eng.state.apnea_s)
        assert eng.state.etco2_signal_valid
    assert max_apnea < 8.0

    # Airway replacement after light stepping clears cached _light_breath_state so no ghost capno replays.
    eng2 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=15), start=True)
    advance_time(eng2, 3.5, dt=0.5, monitors=False)
    eng2.set_airway_mode("None")
    eng2.set_airway_mode("ETT")
    eng2.step(0.1)
    assert eng2.state.capno_co2 == 0.0 and not eng2.state.etco2_signal_valid


def test_nibp_regular_vvi_paced_afib_avoids_afib_oscillometric_scatter(engine_factory, advance_time):
    """Regularly captured VVI pacing during AFib produces consistent NIBP readings without AFib scatter."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", arterial_line_enabled=False, dt=0.5, rng_seed=16),
        start=True,
    )
    eng.set_rhythm("AFIB")
    unpaced = copy.deepcopy(eng)
    eng.set_pacing(mode="vvi", route="epicardial", rate_bpm=130.0, output_ma=15.0)

    paced_errs: list[float] = []
    unpaced_errs: list[float] = []
    paced_fails = 0
    unpaced_fails = 0
    for _ in range(8):
        eng.measure_nibp()
        unpaced.measure_nibp()
        advance_time(eng, 16.0, dt=2.0, monitors=True)
        advance_time(unpaced, 16.0, dt=2.0, monitors=True)
        assert not eng.nibp.is_cycling and not unpaced.nibp.is_cycling
        if eng.state.nibp_measurement_failed:
            paced_fails += 1
        else:
            paced_errs.append(eng.state.nibp_map - eng.state.map)
        if unpaced.state.nibp_measurement_failed:
            unpaced_fails += 1
        else:
            unpaced_errs.append(unpaced.state.nibp_map - unpaced.state.map)

    assert eng.hemo.state.paced_capture is True
    assert paced_fails == 0 and len(paced_errs) == 8
    assert max(abs(err) for err in paced_errs) < 2.0
    assert float(np.std(paced_errs)) < 1.2
    assert unpaced_fails >= 1 or (
        float(np.std(unpaced_errs)) > float(np.std(paced_errs)) + 1.5
        and max(abs(err) for err in unpaced_errs) > 3.0
    )


@pytest.mark.invariant
def test_nibp_and_capno_nonfinite_guards_and_light_breath_index_resync(engine_factory, advance_time):
    """NIBP and step_capno_batch sanitize non-finite inputs, and light-to-full resync keeps breath_index aligned."""
    nibp = NIBPMonitor(rng=np.random.default_rng(1))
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

    sync_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=46), start=True)
    advance_time(sync_eng, 12.0, dt=0.5, monitors=False)
    sync_eng.step(0.1)
    assert sync_eng.capno.breath_index == sync_eng.etco2_readout._last_breath_index
    assert sync_eng.state.display_etco2 > 30.0


@pytest.mark.invariant
def test_capno_batch_gas_expiry_parity_subpicosecond_exhale_and_esophageal_cpr_resync(engine_factory, advance_time):
    """step_capno_batch matches single-step gas timeout expiry, active sub-picosecond exhalation
    keeps exhaling True, and light-to-full resync preserves esophageal and CPR capnography."""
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
    eng_es.set_esophageal_intubation(True)
    eng_ref = copy.deepcopy(eng_es)
    advance_time(eng_es, 20.0, dt=0.5, monitors=False)
    advance_time(eng_ref, 20.0, dt=0.5, monitors=True)
    eng_es.step(0.5)
    eng_ref.step(0.5)
    assert eng_es.state.etco2_signal_valid is True
    assert eng_es.state.display_etco2 == pytest.approx(eng_ref.state.display_etco2, abs=0.3)

    # Light-vs-full parity for active CPR capnography.
    cpr_l = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=49), start=True)
    cpr_l.set_rhythm("VFIB")
    cpr_l.set_chest_compressions(True)
    cpr_f = copy.deepcopy(cpr_l)
    advance_time(cpr_l, 25.0, dt=0.5, monitors=False)
    advance_time(cpr_f, 25.0, dt=0.5, monitors=True)
    assert cpr_l.state.display_etco2 == pytest.approx(cpr_f.state.display_etco2, abs=1.0)
    assert abs(cpr_l.state.apnea_s - cpr_f.state.apnea_s) < 1.0


@pytest.mark.invariant
def test_capno_sub_deadspace_washout_and_obstructive_phase_ii_batch_parity():
    """Capnograph.step and step_capno_batch match across sub-dead-space reversals and obstructive Phase II widening."""
    # 1. Exact step vs step_capno_batch parity across exhalation, tiny 2 mL puff, 45 mL curare cleft, and re-exhalation.
    schedule = (
        [(0.01, 0.005)] * 100   # 0.50 L inspiration
        + [(0.01, -0.004)] * 70  # 0.28 L exhalation onto plateau
        + [(0.01, 0.001)] * 2    # 2 mL micro-reversal (smooth port wash, non-zero sample)
        + [(0.01, -0.003)] * 20  # resume plateau
        + [(0.01, 0.003)] * 15   # 45 mL curare-cleft effort (< 150 mL dead space)
        + [(0.01, -0.004)] * 45  # finish exhalation back to plateau
    )
    for obst in (0.0, 0.75):
        c_step = Capnograph(0.15)
        r_step = EtCO2Readout()
        c_batch = Capnograph(0.15)
        r_batch = EtCO2Readout()
        step_vals = []
        batch_vals = []
        for dt_s, dv in schedule:
            val = c_step.step(dt_s, dv, 38.0, obstruction=obst)
            r_step.update(dt_s, exhaling=c_step.exhaling, co2=val, inhaled_l=c_step.inhaled_l,
                          dead_space_l=c_step.dead_space, breath_index=c_step.breath_index)
            step_vals.append(val)
            b_out = step_capno_batch(
                c_batch, r_batch, [(dt_s, dv, 0.0, 0.0, 0.0)],
                dt=dt_s, substeps=1, port_share=1.0, end_tidal=38.0, obstruction=obst,
            )
            batch_vals.append(b_out[0])
        assert batch_vals == pytest.approx(step_vals, abs=1e-11)
        assert r_batch.value == pytest.approx(r_step.value, abs=1e-11)

    # 2. Obstructive Phase II widening prolongs 10-90% capnogram upstroke ("shark-fin" rounding).
    rise_times = []
    for obst in (0.0, 0.85):
        cap = Capnograph(0.15)
        for _ in range(100):
            cap.step(0.01, 0.005, 40.0, obstruction=obst)
        trace = [cap.step(0.01, -0.0025, 40.0, obstruction=obst) for _ in range(200)]
        hi = max(trace)
        t10 = next(i * 0.01 for i, v in enumerate(trace) if v >= 0.10 * hi)
        t90 = next(i * 0.01 for i, v in enumerate(trace) if v >= 0.90 * hi)
        rise_times.append(t90 - t10)
    assert rise_times[1] > rise_times[0] + 0.12


@pytest.mark.invariant
@pytest.mark.parametrize("obstruction", [0.0, 0.6])
@pytest.mark.parametrize("cpr_oscillating", [False, True])
@pytest.mark.parametrize("accept_decaying", [False, True])
def test_step_capno_batch_matches_single_step_across_modes(
    obstruction: float, cpr_oscillating: bool, accept_decaying: bool,
):
    """Multi-substep step_capno_batch matches Capnograph.step + EtCO2Readout.update across modes and clefts."""
    breath_samples: list[tuple[float, float]] = (
        [(0.01, 0.55 / 150.0)] * 150      # 1.5 s inspiration (0.55 L)
        + [(0.01, -0.35 / 140.0)] * 140   # 1.4 s exhalation part 1
        + [(0.01, 0.04 / 10.0)] * 10      # 0.1 s sub-dead-space cleft
        + [(0.01, -0.24 / 120.0)] * 120   # 1.2 s re-exhalation
        + [(0.01, 0.0)] * 80              # 0.8 s expiratory pause
        + [(0.01, 0.50 / 100.0)] * 100    # second breath inspiration
        + [(0.01, -0.50 / 100.0)] * 100   # second breath exhalation
    )
    et_gases = (0.45, 1.8, 0.0, 0.9)
    end_tidal = 0.0 if accept_decaying else 38.0

    ref_capno, ref_readout = Capnograph(0.15), EtCO2Readout()
    batch_capno, batch_readout = Capnograph(0.15), EtCO2Readout()

    chunk_size = 100
    for start in range(0, len(breath_samples), chunk_size):
        chunk = breath_samples[start : start + chunk_size]
        ref_waves: list[float] = []
        for d, dv in chunk:
            val = ref_capno.step(
                d, dv, end_tidal, obstruction=obstruction, cpr_oscillating=cpr_oscillating,
            )
            ref_readout.update(
                d, ref_capno.exhaling, val,
                inhaled_l=ref_capno._inhaled,
                exhaled_l=ref_capno._exhaled_alveolar,
                dead_space_l=ref_capno.dead_space,
                breath_index=ref_capno.breath_index,
                et_gases=et_gases,
                expected_period_s=5.0,
                cpr_oscillating=cpr_oscillating,
                accept_decaying=accept_decaying,
            )
            ref_waves.append(val)

        batch_waves = step_capno_batch(
            batch_capno,
            batch_readout,
            chunk,
            dt=len(chunk) * 0.01,
            substeps=len(chunk),
            port_share=1.0,
            end_tidal=end_tidal,
            obstruction=obstruction,
            et_gases=et_gases,
            expected_period_s=5.0,
            cpr_oscillating=cpr_oscillating,
            accept_decaying=accept_decaying,
            coalesce=False,
            emit_waves=True,
        )
        assert batch_waves == pytest.approx(ref_waves, abs=1e-12)
        assert batch_capno.co2 == pytest.approx(ref_capno.co2, abs=1e-12)
        assert batch_capno.breath_index == ref_capno.breath_index
        assert batch_capno.exhaling == ref_capno.exhaling
        assert batch_readout.value == pytest.approx(ref_readout.value, abs=1e-12)
        assert batch_readout.et_gases == ref_readout.et_gases
        assert batch_readout.valid == ref_readout.valid
        assert batch_readout.gas_valid == ref_readout.gas_valid
        assert batch_readout._latched == ref_readout._latched
        assert batch_readout._breath_was_full == ref_readout._breath_was_full


@pytest.fixture(scope="module")
def _cos_base_engine():
    from anasim.core import runtime as runtime_core
    from anasim.patient.patient import Patient
    from tests.conftest import _build_engine

    eng = _build_engine(
        Patient(age=40, weight=70, height=170, sex="male"),
        SimulationConfig(mode="steady_state", dt=0.01, rng_seed=21),
    )
    eng.start()
    eng.give_drug_bolus("roc", 0.9 * eng.patient.weight)
    eng.set_vent_settings(mode="VCV", rr=8.0, vt=0.50, peep=5.0, ie="1:3", pause=20.0)
    eng.set_vent_power(True)
    for _ in range(60):
        runtime_core.step_simulation(eng, 0.5, update_monitors=False)
        eng.state.time = round(eng.state.time + 0.5, 9)
    for _ in range(150):
        eng.step(0.05)
    return eng


@pytest.mark.clinical
def test_cardiogenic_oscillations_match_tusman_2009_and_vanish_in_vfib(_cos_base_engine, advance_time):
    """Late-expiratory cardiogenic flow/pressure oscillations match Tusman 2009 (~2 L/min, ~0.9 cmH2O p-p),
    keep zero-mean volume displacement, and vanish in pulseless VFIB."""
    eng = copy.deepcopy(_cos_base_engine)
    late_exp_flows = []
    late_exp_paws = []
    late_exp_cos_vols = []
    ihold_paws = []
    onset_flows = []
    vol0, prev_f = eng.state.volume, eng.state.flow
    was_inspiring = eng.vent.inspiring
    integrated_v = 0.0
    for _ in range(1500):
        eng.step(0.01)
        b = eng.vent._breath
        f = eng.state.flow
        integrated_v += 0.01 * 0.5 * (prev_f + f) / 60.0
        prev_f = f
        if eng.vent.inspiring and not was_inspiring:
            onset_flows.append(f)
        was_inspiring = eng.vent.inspiring
        if not eng.vent.inspiring and eng.vent._since_exhalation > 3.8:
            late_exp_flows.append(f)
            late_exp_paws.append(eng.state.paw)
            late_exp_cos_vols.append(eng._cos_prev_vol_l)
        elif b is not None and b.inspiring and b.kind == "VC" and b.t > b.flow_end + 0.12:
            ihold_paws.append(eng.state.paw)

    assert integrated_v == pytest.approx(eng.state.volume - vol0, abs=0.002)
    assert abs(sum(late_exp_cos_vols) / len(late_exp_cos_vols)) < 0.001
    assert max(abs(v) for v in late_exp_cos_vols) < 0.006
    assert onset_flows and max(onset_flows) < 28.0

    cos_flow_pp = max(late_exp_flows) - min(late_exp_flows)
    cos_paw_exp_pp = max(late_exp_paws) - min(late_exp_paws)
    cos_paw_ihold_pp = max(ihold_paws) - min(ihold_paws)
    assert 0.9 < cos_flow_pp < 2.6
    assert 0.5 < cos_paw_exp_pp < 1.3
    assert 0.5 < cos_paw_ihold_pp < 1.3

    sinus_diffs = [late_exp_flows[i + 1] - late_exp_flows[i] for i in range(len(late_exp_flows) - 1)]
    sinus_reversals = sum(
        1 for i in range(len(sinus_diffs) - 1) if sinus_diffs[i] * sinus_diffs[i + 1] < -1e-9
    )
    assert sinus_reversals >= 4

    eng.set_rhythm("VFIB")
    advance_time(eng, 8.0, dt=0.25, monitors=True)
    arrest_flows = []
    for _ in range(75):
        eng.step(0.1)
        if not eng.vent.inspiring and eng.vent._since_exhalation > 4.2:
            arrest_flows.append(eng.state.flow)
    assert len(arrest_flows) >= 5
    assert all(arrest_flows[i + 1] >= arrest_flows[i] - 1e-7 for i in range(len(arrest_flows) - 1))


@pytest.mark.invariant
def test_cardiogenic_oscillations_preserve_light_parity_mask_seal_and_esophageal_reset(
    _cos_base_engine, advance_time,
):
    """Monitor-only COS preserves physiological parity against update_monitors=False,
    remains active at partial mask seal (0.80), and zeroes immediately on esophageal intubation."""
    eng = copy.deepcopy(_cos_base_engine)
    eng_light = copy.deepcopy(eng)
    mask_eng = copy.deepcopy(eng)
    esoph_eng = copy.deepcopy(eng)

    advance_time(eng, 7.5, dt=0.1, monitors=True)
    advance_time(eng_light, 7.5, dt=0.1, monitors=False)
    assert eng.state.pa_co2 == pytest.approx(eng_light.state.pa_co2, abs=1e-11)
    assert eng.state.pao2 == pytest.approx(eng_light.state.pao2, abs=1e-11)
    assert eng.state.map == pytest.approx(eng_light.state.map, abs=1e-11)

    mask_eng.set_airway_mode("Mask")
    mask_eng.set_mask_seal(0.80)
    advance_time(mask_eng, 8.0, dt=0.25, monitors=True)
    mask_flows = []
    for _ in range(75):
        mask_eng.step(0.1)
        if not mask_eng.vent.inspiring and mask_eng.vent._since_exhalation > 3.8:
            mask_flows.append(mask_eng.state.flow)
    assert max(mask_flows) - min(mask_flows) > 0.4

    esoph_eng._cos_prev_vol_l = 0.0025
    esoph_eng._cos_co2_frac = 0.06
    esoph_eng.set_esophageal_intubation(True)
    assert esoph_eng._cos_prev_vol_l == 0.0
    assert esoph_eng._cos_co2_frac == 0.0
    esoph_eng.step(0.01)
    assert esoph_eng._cos_prev_vol_l == 0.0
    assert esoph_eng._cos_co2_frac == 0.0


def test_late_phase_iii_curare_cleft_rebounds_cleanly_to_plateau():
    """A sub-dead-space late Phase III diaphragmatic cleft dips crisply and rebounds back to EtCO2."""
    capno = Capnograph(0.15)
    dt = 0.01
    cleft_trace = []
    for breath in range(2):
        for _ in range(120):
            capno.step(dt, 0.50 / 120.0, 38.0)
        for _ in range(20):
            capno.step(dt, 0.0, 38.0)
        v_rem = 0.50
        for k in range(460):
            tk = k * dt
            if breath == 1 and 2.20 <= tk < 2.60:
                q = (0.055 * math.pi / (2.0 * 0.40)) * math.sin(math.pi * (tk - 2.20) / 0.40)
                dv = q * dt
                v_rem += dv
            else:
                dv = -(v_rem / 0.65) * dt
                v_rem = max(0.0, v_rem + dv)
            val = capno.step(dt, dv, 38.0)
            if breath == 1:
                cleft_trace.append(val)
    pre_cleft = max(cleft_trace[150:220])
    cleft_nadir = min(cleft_trace[220:360])
    rebound_peak = max(cleft_trace[340:])
    assert pre_cleft > 36.0
    assert cleft_nadir < 10.0
    assert rebound_peak > 36.0
    # After cleft gas finishes re-exhaling, cleft mode clears automatically instead of latching.
    assert capno._cleft_reentry_rem == 0.0

    # Sustained shallow breathing (VT <= dead_space, Ti = 0.9 s) does not latch cleft mode.
    shallow = Capnograph(0.15)
    for _ in range(100):
        shallow.step(dt, 0.005, 38.0, obstruction=0.7)
    for _ in range(150):
        shallow.step(dt, -0.003, 38.0, obstruction=0.7)
    for _ in range(3):
        for _ in range(90):  # 0.9 s shallow inspiration of 90 mL (< 150 mL dead space)
            shallow.step(dt, 0.001, 38.0, obstruction=0.7)
        for _ in range(120):
            shallow.step(dt, -0.00075, 38.0, obstruction=0.7)
            assert shallow._cleft_reentry_rem == 0.0


@pytest.mark.clinical
def test_closure_and_pregnancy_phase_iii_slope_and_pregnancy_aet_gradient(engine_factory, advance_time):
    """Dependent small-airway closure steepens Phase III reversibly with PEEP (Verscheure 2016),
    and term pregnancy steepens Phase III while narrowing the (a-ET)PCO2 gap (Bhavani-Shankar 1992)."""
    lean = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True)
    lean.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    advance_time(lean, 60.0, dt=5.0, monitors=False)
    assert lean.airway_status.capno_obstruction < 0.01

    obese = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        start=True, weight=122.0, height=170.0,
    )
    obese.set_vent_settings(rr=12.0, vt=0.5, peep=0.0, ie="1:2", mode="VCV")
    advance_time(obese, 150.0, dt=5.0, monitors=False)
    zeep_obs = obese.airway_status.capno_obstruction
    assert zeep_obs > 0.10
    obese.set_vent_settings(rr=12.0, vt=0.5, peep=10.0, ie="1:2", mode="VCV")
    advance_time(obese, 90.0, dt=5.0, monitors=False)
    assert obese.airway_status.capno_obstruction < 0.02

    ctrl_f = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        start=True, sex="female", weight=65.0, height=165.0,
    )
    preg = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        start=True, sex="female", weight=78.0, height=165.0,
        gestational_age_weeks=38.0, position="left_lateral",
    )
    for eng in (ctrl_f, preg):
        eng.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        advance_time(eng, 120.0, dt=5.0, monitors=False)
    assert preg.airway_status.capno_obstruction > 0.10
    assert (preg.state.pa_co2 - preg.state.etco2) < (ctrl_f.state.pa_co2 - ctrl_f.state.etco2) - 1.5


@pytest.mark.invariant
def test_cardiogenic_oscillations_vanish_under_complete_obstruction(engine_factory, advance_time):
    """Cardiogenic oscillations vanish when airway_status.patency == 0.0."""
    cos_open = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=72), start=True)
    cos_open.set_airway_mode("Mask")
    cos_open.set_vent_power(False)
    cos_open.set_apl_valve(5.0)
    cos_occ = copy.deepcopy(cos_open)
    cos_occ.set_airway_obstruction(1.0)
    advance_time(cos_open, 3.0, dt=0.25, monitors=True)
    advance_time(cos_occ, 3.0, dt=0.25, monitors=True)
    assert cos_open.airway_status.patency > 0.5
    assert cos_occ.airway_status.patency == 0.0
    open_flows = [s.flow for s in list(cos_open.output_buffer)[-100:]]
    occ_flows = [s.flow for s in list(cos_occ.output_buffer)[-100:]]
    assert max(open_flows) - min(open_flows) > 0.2
    assert max(occ_flows) - min(occ_flows) < 1e-6


@pytest.mark.invariant
def test_capnograph_does_not_latch_curare_cleft_reentry_after_prolonged_apnea():
    """Curare-cleft re-entry latches after a brief pause (<= 1.5 s) but not after prolonged apnea (> 1.5 s)."""
    def _run_scalar(pause_s: float) -> float:
        cap = Capnograph(0.15)
        cap.step(1.0, 0.50, 40.0, 0.0)
        cap.step(1.0, -0.30, 40.0, 0.0)
        cap.step(0.2, 0.05, 40.0, 0.0)
        cap.step(pause_s, 0.0, 40.0, 0.0)
        cap.step(0.05, -0.02, 40.0, 0.0)
        return cap._cleft_reentry_rem

    def _run_batch(pause_s: float) -> float:
        cap = Capnograph(0.15)
        readout = EtCO2Readout()
        segments = [
            (1.0, 0.50, 0.0, 0.0, 0.0),
            (1.0, -0.30, 0.0, 0.0, 0.0),
            (0.2, 0.05, 0.0, 0.0, 0.0),
            (pause_s, 0.0, 0.0, 0.0, 0.0),
            (0.05, -0.02, 0.0, 0.0, 0.0),
        ]
        step_capno_batch(
            cap, readout, segments, dt=sum(s[0] for s in segments),
            substeps=1, end_tidal=40.0, obstruction=0.0, port_share=1.0,
        )
        return cap._cleft_reentry_rem

    assert _run_scalar(0.5) > 0.0
    assert _run_scalar(2.0) == 0.0
    assert _run_batch(0.5) > 0.0
    assert _run_batch(2.0) == 0.0


@pytest.mark.invariant
def test_spo2_reacquisition_parity_etco2_seed_nan_and_batch_has_exh_vol_false_parity():
    """SpO2Monitor.step_raw matches step_light across dt > _reacquire_s, EtCO2Readout.seed
    sanitizes non-finite values, and step_capno_batch matches EtCO2Readout.update when _has_exh_vol=False."""
    from anasim.monitors.spo2 import SpO2Monitor

    # 1. SpO2Monitor.step_raw vs step_light exact parity when dt=0.10 straddles _reacquire_s=0.04.
    s_raw, s_light = SpO2Monitor(), SpO2Monitor()
    for mon in (s_raw, s_light):
        mon.signal_valid = True
        mon.display_saturation = 85.0
        mon._transit = [98.0, 98.0, 98.0, 98.0]
        mon._reacquire_s = 0.04
    _, disp_raw = s_raw.step_raw(0.10, True, False, 0.3, 0.85, 1.0, 98.0, 0.9, 1.0)
    disp_light = s_light.step_light(0.10, True, 0.3, 0.85, 1.0, 98.0, 0.9, 1.0)
    assert disp_raw == pytest.approx(disp_light, abs=1e-12)
    assert s_raw._reacquire_s == 0.0 and s_light._reacquire_s == 0.0

    # 2. EtCO2Readout.seed sanitizes NaN / Inf / negative values cleanly.
    for bad in (math.nan, -math.inf, -5.0):
        ro_bad = EtCO2Readout()
        ro_bad.seed(bad)
        assert math.isfinite(ro_bad.value) and ro_bad.value == 0.0
        assert ro_bad.valid is False
        assert not ro_bad._recent_peaks
    ro_inf = EtCO2Readout()
    ro_inf.seed(math.inf)
    assert math.isfinite(ro_inf.value) and ro_inf.value == pytest.approx(200.0)

    # 3. step_capno_batch parity with EtCO2Readout.update when _has_exh_vol=False (both end-pause and breath-index transitions).
    for transition in ("end_pause", "new_breath"):
        c_ref, r_ref = Capnograph(0.15), EtCO2Readout()
        c_bat, r_bat = Capnograph(0.15), EtCO2Readout()
        for cap, ro in ((c_ref, r_ref), (c_bat, r_bat)):
            ro.seed(40.0)
            ro._last_full_breath_clock = 0.0
            ro._last_breath_index = cap.breath_index
            ro._exhaling = True
            ro._breath_was_full = True
            ro._had_shallow_insp = False
            ro._peak = 22.0
            ro._latched = False
            ro._has_exh_vol = False
            ro._exh_max_l = 0.0
        if transition == "end_pause":
            seg = (0.1, 0.0, 0.0, 0.0, 0.0)
            val = c_ref.step(0.1, 0.0, 22.0, 0.0)
            r_ref.update(
                0.1, c_ref.exhaling, val, inhaled_l=c_ref.inhaled_l,
                exhaled_l=None, dead_space_l=c_ref.dead_space, breath_index=c_ref.breath_index,
            )
            step_capno_batch(
                c_bat, r_bat, [seg], dt=0.1, substeps=1, port_share=1.0, end_tidal=22.0,
            )
        else:
            # Force a breath_index change via > dead_space inspiration so breath_idx != r_last_breath_idx fires.
            seg = (0.5, 0.40, 0.0, 0.0, 0.0)
            val = c_ref.step(0.5, 0.40, 22.0, 0.0)
            r_ref.update(
                0.5, c_ref.exhaling, val, inhaled_l=c_ref.inhaled_l,
                exhaled_l=None, dead_space_l=c_ref.dead_space, breath_index=c_ref.breath_index,
            )
            step_capno_batch(
                c_bat, r_bat, [seg], dt=0.5, substeps=1, port_share=1.0, end_tidal=22.0,
            )
        assert r_bat.value == pytest.approx(22.0, abs=1e-9)
        assert r_bat.value == pytest.approx(r_ref.value, abs=1e-9)
