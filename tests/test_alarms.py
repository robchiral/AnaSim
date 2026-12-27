import copy

import pytest

from anasim.core.enums import RhythmType
from anasim.core.monitors import display_int, display_tenths, refresh_instant_alarms
from anasim.core.state import SimulationConfig
from anasim.monitors.alarms import AlarmSystem, extreme_low_limit


@pytest.mark.invariant
def test_alarm_needs_a_continuous_violation_for_its_delay():
    alarms = AlarmSystem(delays={"HR": 2.0})
    sounded = ["HR" in alarms.update({"HR": hr}, dt=1.0) for hr in (30, 100, 30, 30)]
    assert sounded == [False, False, False, True]

    # A missing or invalid signal interrupts the continuous violation.
    for missing in ({}, {"HR": None}):
        assert alarms.update(missing, dt=1.0) == {}
        assert alarms.update({"HR": 30}, dt=1.0) == {}
        assert "HR" in alarms.update({"HR": 30}, dt=1.0)

    # The delay is in seconds, whatever the update interval.
    alarms = AlarmSystem(delays={"HR": 2.0})
    sounded = ["HR" in alarms.update({"HR": 30}, dt=0.5) for _ in range(4)]
    assert sounded == [False, False, False, True]


@pytest.mark.invariant
@pytest.mark.parametrize("mutation", ["setitem", "ior"])
def test_alarm_system_in_place_delay_mutation_takes_effect_immediately(mutation):
    """Mutating AlarmSystem.delays via [] or |= invalidates cached rule delays immediately."""
    alarms = AlarmSystem(delays={"MAP": 30.0})
    assert "MAP" not in alarms.update({"MAP": 50.0}, dt=5.0)
    if mutation == "setitem":
        alarms.delays["MAP"] = 0.0
    else:
        alarms.delays |= {"MAP": 0.0}
    assert alarms.update({"MAP": 50.0}, dt=0.5)["MAP"]["low"] is True


@pytest.mark.invariant
def test_alarm_zero_dt_preserves_accumulated_violation_timer():
    """Zero-dt alarm evaluation preserves an accumulated violation timer without resetting it."""
    alarms = AlarmSystem(delays={"HR": 10.0})
    assert "HR" not in alarms.update({"HR": 35.0}, dt=6.0)
    assert "HR" not in alarms.update({"HR": 35.0}, dt=0.0)
    assert alarms.update({"HR": 35.0}, dt=4.5)["HR"]["low"] is True


def test_pea_arrest_alarms_without_arterial_line(engine_factory, advance_time):
    """Pulseless arrest without an arterial line triggers low SpO2 and MAP alarms."""
    engine = engine_factory(
        config=SimulationConfig(mode="awake", arterial_line_enabled=False, rng_seed=1),
        start=True,
    )
    engine.set_airway_mode("ETT")
    engine.set_vent_power(True)
    engine.set_fgf(6.0, 0.0)
    engine.hemo.sv_tone = 0.0
    engine.hemo.kin_sv = 0.0
    advance_time(engine, 20.0, dt=0.5)
    engine.nibp.trigger()
    advance_time(engine, 25.0, dt=0.5)

    assert engine.state.alarms["MAP"]["low"] is True
    assert engine.state.alarms["SpO2"]["low"] is True


@pytest.mark.invariant
def test_integer_channel_alarms_match_rounded_monitor_numerics(engine_factory):
    """Monitor alarms evaluate rounded integer display values so numerics at the limit do not alarm."""
    engine = engine_factory(
        config=SimulationConfig(mode="awake", arterial_line_enabled=False, rng_seed=1),
        start=True,
    )
    engine.step(0.1)

    # Integrated step_monitors applies display_int rounding to fractional pressures.
    engine.state.nibp_map = 59.6
    engine.step(0.1)
    assert "MAP" not in engine.state.alarms
    engine.state.nibp_map = 59.4
    engine.step(0.1)
    assert engine.state.alarms["MAP"]["low"] is True


def test_pregnancy_adapts_low_etco2_alarm_limit(engine_factory, advance_time):
    """Term pregnancy lowers EtCO2_min so gravid normocapnia (~31 mmHg) does not alarm."""
    gravid = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True,
        sex="female",
        gestational_age_weeks=39.0,
    )
    assert gravid.alarms.thresholds["EtCO2_min"] <= 26.0
    advance_time(gravid, 15.0, dt=1.0)
    assert gravid.state.display_etco2 < 30.0
    assert "EtCO2" not in gravid.state.alarms


def test_apnea_triggers_low_rr_and_impedance_apnea_alarms_after_delays(engine_factory, advance_time):
    """Drug-induced apnea without an airway waits for the RR delay, then raises thoracic-impedance Apnea."""
    apneic = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    advance_time(apneic, 5.0, dt=0.5)
    assert apneic.state.apnea_s == 0.0
    apneic.give_drug_bolus("propofol", 200.0)
    apneic.give_drug_bolus("remi", 150.0)
    bolus_time = apneic.state.time
    while apneic.state.rr >= 5.0 and apneic.state.time - bolus_time < 60.0:
        advance_time(apneic, 0.5, dt=0.5)
    assert apneic.state.rr < 5.0 and "RR" not in apneic.state.alarms
    advance_time(apneic, 10.0, dt=0.5)
    assert "RR" not in apneic.state.alarms
    advance_time(apneic, 10.0, dt=0.5)
    assert apneic.state.rr == 0.0 and apneic.state.alarms["RR"]["low"] is True

    remaining_s = max(0.0, 90.0 - (apneic.state.time - bolus_time))
    advance_time(apneic, remaining_s, dt=0.5)
    assert apneic.resp.state.effort_rr < 1.0
    assert apneic.state.apnea_s > 20.0 and apneic.state.alarms["Apnea"]["high"] is True


@pytest.mark.parametrize(
    ("case", "expect_alarm"),
    [
        ("obstructed_vcv", True),
        ("low_pmax_vcv", True),
        ("loose_mask_vcv", False),
        ("bag_mask_low_apl", False),
        ("empty_bellows_pcv_vg", False),
    ],
)
def test_ppeak_alarm_cases(engine_factory, advance_time, case, expect_alarm):
    """Ppeak alarms on pressure-limited VCV (default and lowered p_max) and clears on PCV,
    while loose-mask leak, low bag-mask APL, and empty-bellows PCV-VG do not false-alarm."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    if case == "obstructed_vcv":
        engine.set_airway_obstruction(1.0)
        advance_time(engine, 10.0, dt=0.2)
    elif case == "low_pmax_vcv":
        engine.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5.0, ie="1:2", p_max=30.0)
        engine.set_airway_obstruction(1.0)
        advance_time(engine, 10.0, dt=0.2)
    elif case == "loose_mask_vcv":
        engine.set_airway_mode("Mask")
        engine.set_mask_seal(0.5)
        engine.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5.0, ie="1:2", p_max=40.0)
        engine.set_airway_obstruction(1.0)
        advance_time(engine, 10.0, dt=0.2)
    elif case == "bag_mask_low_apl":
        engine.set_vent_power(False)
        engine.set_bag_mask_settings(rr=12.0, vt=0.8, p_max=20.0)
        engine.set_bag_mask_ventilation(True)
        engine.set_airway_obstruction(0.95)
        advance_time(engine, 10.0, dt=0.2)
        assert engine.vent.pressure_limited is True
    else:
        engine.set_vent_settings(mode="PCV-VG", rr=12, vt=0.5, peep=5.0, ie="1:2", p_max=40.0)
        engine.set_fgf(0.0, 0.0, 0.0)
        engine.circuit.reservoir_volume = 0.0
        advance_time(engine, 15.0, dt=0.5)

    if expect_alarm:
        assert engine.state.alarms["Ppeak"]["high"] is True
    else:
        assert "Ppeak" not in engine.state.alarms

    if case == "obstructed_vcv":
        engine.set_airway_obstruction(0.0)
        engine.set_vent_settings(mode="PCV", rr=12, vt=0.5, p_insp=12.0, peep=5.0, ie="1:2")
        advance_time(engine, 6.0, dt=0.2)
        assert "Ppeak" not in engine.state.alarms


def test_temperature_threshold_alarms(engine_factory):
    """Hyperthermia and hypothermia values trigger high and low Temp alarms."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    engine.state.temp_c = 39.2
    engine.step(0.5)
    assert engine.state.alarms["Temp"]["high"] is True

    engine.state.temp_c = 34.5
    engine.step(0.5)
    assert engine.state.alarms["Temp"]["low"] is True


def test_lethal_rhythm_alarms_and_st_blanking(engine_factory, advance_time):
    """VFIB and asystole trigger lethal rhythm alarms and blank displayed ST depression."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    engine.set_rhythm("VFIB")
    advance_time(engine, 58.0, dt=1.0, monitors=False)
    advance_time(engine, 2.0, dt=1.0, monitors=True)
    assert engine.state.alarms["VFIB"]["high"] is True
    assert engine.state.st_depression_mv == 0.0
    assert engine.hemo.coronary.st_depression_mv > 0.1

    engine.set_rhythm("ASYSTOLE")
    engine.step(1.0)
    assert engine.state.alarms["Asystole"]["high"] is True
    assert engine.state.st_depression_mv == 0.0


def test_pea_raises_extreme_pressure_alarm_without_naming_arrest(engine_factory):
    """PEA alarms on the measured pressure, since a monitor with an organized ECG cannot diagnose arrest."""
    pea = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    pea.hemo.coronary.injury = 0.99
    pea.hemo.add_volume(-2500.0)
    for _ in range(30):
        pea.step(1.0)
        if pea.state.cardiac_arrest:
            break
    pea.step(1.0)
    assert pea.state.cardiac_arrest is True
    assert "Arrest" not in pea.state.alarms
    assert pea.state.alarms["MAP"]["low"] is True and pea.state.alarms["MAPExtreme"]["low"] is True


def test_extreme_low_alarms_follow_adjusted_limits_and_skip_failed_cuff_cycles(engine_factory):
    """Extreme HR and MAP limits sit below the low limit (floored at 40 unless the low limit is
    lower), require a valid reading, and CPB bypass_alarm_mode silences Asystole but not MAPExtreme."""
    assert [extreme_low_limit("HR", limit) for limit in (90.0, 45.0, 30.0)] == [70.0, 40.0, 30.0]
    assert [extreme_low_limit("MAP", limit) for limit in (75.0, 60.0, 45.0, 30.0)] == [65.0, 50.0, 40.0, 30.0]

    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    engine.state.art_map, engine.state.display_hr = 52.0, 42.0
    refresh_instant_alarms(engine)
    assert "MAP" in engine.state.alarms and "MAPExtreme" not in engine.state.alarms
    assert "HR" in engine.state.alarms and "HRExtreme" not in engine.state.alarms
    engine.state.art_map, engine.state.display_hr = 48.0, 39.0
    refresh_instant_alarms(engine)
    assert "MAPExtreme" in engine.state.alarms and "HRExtreme" in engine.state.alarms

    cuff = engine_factory(
        config=SimulationConfig(mode="steady_state", arterial_line_enabled=False, rng_seed=1), start=True,
    )
    cuff.state.nibp_map = 35.0
    refresh_instant_alarms(cuff)
    assert "MAPExtreme" in cuff.state.alarms
    cuff.state.nibp_measurement_failed, cuff.state.map = True, 20.0
    refresh_instant_alarms(cuff)
    assert "MAP" in cuff.state.alarms and "MAPExtreme" not in cuff.state.alarms

    cpb = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, bypass_alarm_mode=True)
    cpb.set_rhythm("ASYSTOLE")
    cpb.state.art_map = 42.0
    refresh_instant_alarms(cpb)
    assert "Asystole" not in cpb.state.alarms and "MAPExtreme" in cpb.state.alarms


def test_disconnect_fires_vte_without_room_air_fio2_alarm(engine_factory, advance_time):
    """Disconnecting the airway raises VTe LOW while suppressing a room-air FiO2 LOW alarm."""
    disc = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    disc.set_airway_mode("None")
    advance_time(disc, 1.0, dt=0.5)
    assert "FiO2" not in disc.state.alarms
    advance_time(disc, 11.0, dt=0.5)
    assert disc.state.alarms["VTe"]["low"] is True
    assert "FiO2" not in disc.state.alarms


def test_pcv_to_vcv_mode_switch_avoids_spurious_vte_alarm(engine_factory, advance_time):
    """Switching from PCV to VCV at matched volume does not trigger a VTe alarm."""
    switched = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    switched.set_vent_settings(mode="PCV", rr=12, vt=0.5, p_insp=14.0, peep=5.0, ie="1:2")
    advance_time(switched, 12.0, dt=0.5)
    switched.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5.0, ie="1:2")
    advance_time(switched, 12.0, dt=0.5)
    assert "VTe" not in switched.state.alarms


def test_separate_pipeline_and_cylinder_supply_alarms(engine_factory):
    """Pipeline, backup cylinder, and total O2 loss raise separate alarms."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    engine.step(0.5)
    assert "O2Pipeline" not in engine.state.alarms
    assert "O2Cylinder" not in engine.state.alarms
    assert "AirPipeline" not in engine.state.alarms

    # Wall O2 failure with backup E-cylinder open clears O2Supply while keeping O2Pipeline active.
    engine.set_pipeline_connected("o2", False)
    engine.step(0.5)
    assert engine.state.alarms["O2Supply"]["low"] is True
    assert engine.state.alarms["O2Pipeline"]["low"] is True
    assert "O2Cylinder" not in engine.state.alarms

    engine.set_cylinder_valve("o2", True)
    engine.step(0.5)
    assert "O2Supply" not in engine.state.alarms
    assert engine.state.alarms["O2Pipeline"]["low"] is True
    assert "O2Cylinder" not in engine.state.alarms

    # Low open backup cylinder (< 500 psig) raises O2Cylinder without yet triggering O2Supply.
    engine.replace_cylinder("o2", 0.20)
    engine.step(0.5)
    assert engine.state.o2_cylinder_psig < 500.0
    assert engine.state.alarms["O2Cylinder"]["low"] is True
    assert "O2Supply" not in engine.state.alarms

    # Disconnecting Air and N2O pipelines raises their respective pipeline alarms.
    engine.set_pipeline_connected("air", False)
    engine.set_pipeline_connected("n2o", False)
    engine.step(0.5)
    assert engine.state.alarms["AirPipeline"]["low"] is True
    assert engine.state.alarms["N2OPipeline"]["low"] is True

    # Reconnecting wall O2 clears O2Pipeline and O2Supply even after closing the backup cylinder.
    engine.set_cylinder_valve("o2", False)
    engine.set_oxygen_supply_connected(True)
    engine.step(0.5)
    assert "O2Pipeline" not in engine.state.alarms
    assert "O2Supply" not in engine.state.alarms


def test_nibp_failure_map_alarm_rules(engine_factory, advance_time):
    """Normotensive AFib and bypass-silenced CPB cuff failures avoid false MAP LOW alarms,
    while hypotensive NIBP failure without an arterial line raises MAP LOW."""
    # Normotensive AFib cuff retry failure does not raise false MAP LOW alarm.
    eng = engine_factory(config=SimulationConfig(mode="awake", arterial_line_enabled=False, rng_seed=1), start=True)
    eng.set_rhythm(RhythmType.AFIB)
    eng.nibp.reset()
    eng.nibp.measurement_failed = True
    eng.nibp.failed_timestamp = eng.state.time
    advance_time(eng, 15.0, dt=0.5)
    assert eng.state.nibp_measurement_failed is True
    assert "MAP" not in eng.state.alarms

    # Positive control: hypotensive NIBP failure without arterial line raises MAP LOW.
    hypo = engine_factory(config=SimulationConfig(mode="awake", arterial_line_enabled=False, rng_seed=1), start=True)
    hypo.hemo.add_volume(-2200.0)
    hypo.nibp.reset()
    hypo.nibp.measurement_failed = True
    hypo.nibp.failed_timestamp = hypo.state.time
    advance_time(hypo, 15.0, dt=0.5)
    assert hypo.state.nibp_measurement_failed is True
    assert hypo.state.alarms["MAP"]["low"] is True

    # Non-pulsatile CPB with bypass_alarm_mode=True and no arterial line does not false-alarm MAP LOW.
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", arterial_line_enabled=False, rng_seed=1), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, bypass_alarm_mode=True)
    cpb.nibp.reset()
    cpb.nibp.measurement_failed = True
    cpb.nibp.failed_timestamp = cpb.state.time
    advance_time(cpb, 15.0, dt=0.5)
    assert cpb.state.nibp_measurement_failed is True
    assert "MAP" not in cpb.state.alarms


@pytest.mark.parametrize(
    ("mode", "vent_kwargs", "duration_s"),
    [
        pytest.param("CPAP", {"rr": 12.0, "vt": 0.5, "peep": 5.0, "ie": "1:2", "p_support": 5.0}, 25.0, id="cpap_apnea"),
        pytest.param("PSV", {"rr": 0.0, "vt": 0.5, "peep": 5.0, "ie": "1:2", "p_support": 8.0}, 25.0, id="psv_zero_backup"),
        pytest.param("PCV", {"rr": 12.0, "vt": 0.5, "p_insp": 0.0, "peep": 5.0, "ie": "1:2"}, 25.0, id="pcv_zero_pinsp"),
        pytest.param("VCV", {"rr": 3.0, "vt": 0.5, "peep": 5.0, "ie": "1:2"}, 75.0, id="vcv_bradypneic_rr"),
    ],
)
def test_ventilator_low_rr_alarm_fires_for_non_delivering_and_bradypneic_settings(
    engine_factory, advance_time, mode, vent_kwargs, duration_s,
):
    """Non-delivering ventilator modes during apnea and subthreshold mandatory RR trigger RR LOW."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
    eng.give_drug_bolus("roc", 70.0)
    eng.set_vent_settings(mode=mode, **vent_kwargs)
    advance_time(eng, duration_s, dt=0.5, monitors=True)
    assert eng.state.alarms["RR"]["low"] is True


@pytest.mark.invariant
def test_zero_delay_startup_alarm_fires_at_t0(engine_factory):
    """A patient starting hypotensive immediately activates the 0-delay MAP low alarm at t=0."""
    cfg = SimulationConfig(mode="awake", dt=0.5, rng_seed=39)
    hypo_init = engine_factory(config=cfg, start=False, baseline_map=50.0)
    assert hypo_init.state.alarms["MAP"]["low"] is True


def test_empty_dialed_vaporizer_keeps_bis_high_alarm_active(engine_factory):
    """An empty vaporizer with a nonzero dial setting keeps the BIS high awareness alarm active."""
    vap = engine_factory(
        config=SimulationConfig(mode="awake", sevoflurane_enabled=True, dt=0.5, rng_seed=40),
        start=True,
    )
    vap.set_airway_mode("ETT")
    vap.set_vaporizer(2.0)
    vap.vaporizer.state.level = 0.0
    vap._bis_anesthetized = True
    vap.step(0.5)
    assert vap.state.alarms["BIS"]["high"] is True


def test_st_depression_alarm_requires_sustained_violation():
    """ST depression alarms only after 60 s sustained >0.10 mV, clears when resolved, and resets on None."""
    alarms = AlarmSystem()
    assert "ST" not in alarms.update({"ST": 0.09}, dt=65.0)
    assert "ST" not in alarms.update({"ST": 0.15}, dt=55.0)
    assert "ST" not in alarms.update({"ST": None}, dt=1.0)
    assert "ST" not in alarms.update({"ST": 0.15}, dt=55.0)
    assert alarms.update({"ST": 0.15}, dt=5.0)["ST"]["high"] is True
    assert "ST" not in alarms.update({"ST": None}, dt=1.0)
    assert alarms.update({"ST": 0.15}, dt=60.0)["ST"]["high"] is True
    assert "ST" not in alarms.update({"ST": 0.05}, dt=1.0)


def test_awake_mask_fio2_arming_and_hypoxic_alarm(engine_factory, advance_time):
    """Awake facemask connection avoids false FiO2 LOW during room-air wash-in while alarming on O2 loss."""
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=42), start=True)
    awake.set_airway_mode("Mask")
    for _ in range(30):
        awake.step(0.5)
        assert "FiO2" not in awake.state.alarms
    assert awake._fio2_armed is True

    # Once armed, dropping inspired O2 below 25% alarms promptly.
    awake.set_fgf(0.0, 10.0)
    advance_time(awake, 60.0, dt=1.0, monitors=True)
    assert awake.state.alarms["FiO2"]["low"] is True

    # Connecting a mask with no O2 supply still triggers FiO2 LOW immediately.
    no_o2 = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=43), start=True)
    no_o2.set_oxygen_supply_connected(False)
    no_o2.set_airway_mode("Mask")
    no_o2.step(0.5)
    assert no_o2.state.alarms["FiO2"]["low"] is True


@pytest.mark.invariant
def test_drive_gas_loss_triggers_rr_and_vte_low_alarms(engine_factory, advance_time):
    """Ventilator drive-gas loss zeroes delivered VTe and triggers both RR and VTe low alarms."""
    drive = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=44), start=True)
    drive.give_drug_bolus("roc", 70.0)
    drive.set_ventilator_drive_gas("o2_only")
    drive.set_oxygen_supply_connected(False)
    advance_time(drive, 25.0, dt=0.5, monitors=True)
    assert drive.state.vt == 0.0
    assert drive.state.alarms["RR"]["low"] is True
    assert drive.state.alarms["VTe"]["low"] is True


def test_capnography_apnea_alarm_counts_seconds_since_the_last_detected_breath(engine_factory, advance_time):
    """Stopping ventilation raises the high-priority apnea alarm after the 20 s apnea time; breaths clear it."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=45), start=True)
    eng.give_drug_bolus("roc", 70.0)
    advance_time(eng, 10.0, dt=0.5)
    assert eng.state.apnea_s < 6.0 and "Apnea" not in eng.state.alarms
    eng.set_vent_power(False)
    advance_time(eng, 15.0, dt=0.5)
    assert 10.0 < eng.state.apnea_s < 20.0 and "Apnea" not in eng.state.alarms
    advance_time(eng, 10.0, dt=0.5)
    assert eng.state.apnea_s > 20.0 and eng.state.alarms["Apnea"]["high"] is True

    # The apnea time is an adjustable limit.
    eng.alarms.set_limits({"Apnea_max": 40.0})
    eng.step(0.5)
    assert "Apnea" not in eng.state.alarms
    eng.set_vent_power(True)
    advance_time(eng, 12.0, dt=0.5)
    assert eng.state.apnea_s < 8.0 and "Apnea" not in eng.state.alarms


@pytest.mark.invariant
def test_alarm_limits_are_validated_before_they_apply():
    """Adjusted limits stay inside clinical bounds and keep low limits below high limits."""
    alarms = AlarmSystem()
    thresholds = alarms.set_limits({"HR_min": 50, "HR_max": 110, "ST_max": 0.15})
    assert thresholds["HR_min"] == 50.0 and thresholds["ST_max"] == 0.15
    assert "HR" in alarms.update({"HR": 48}, dt=1.0)
    for bad, message in (
        ({"HR_min": 120}, "below the high limit"),
        ({"SpO2_min": 20}, "between"),
        ({"Bogus_max": 1}, "Unknown alarm limit"),
        ({"MAP_min": float("nan")}, "finite"),
        ({"MAP_min": True}, "finite"),
        ({}, "non-empty"),
    ):
        with pytest.raises(ValueError, match=message):
            alarms.set_limits(bad)
    assert alarms.thresholds["HR_min"] == 50.0, "a rejected change leaves every limit unchanged"


@pytest.mark.invariant
def test_paused_airway_and_neuraxial_transitions_update_apnea_timer_and_alarm(engine_factory, advance_time):
    """Paused disconnect or clearing high spinal refreshes apnea_s and clears stale Apnea alarms immediately."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=47), start=True)
    eng.set_airway_mode("Mask")
    eng.set_mask_seal(0.0)
    eng.set_vent_power(True)
    advance_time(eng, 25.0, dt=0.5)
    assert eng.state.apnea_s >= 20.0 and eng.state.alarms["Apnea"]["high"] is True
    eng.stop()
    eng.set_vent_power(False)
    eng.set_airway_mode("None")
    assert eng.state.apnea_s == 0.0
    assert "Apnea" not in eng.state.alarms

    hs = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=48), start=True)
    hs.trigger_high_spinal()
    advance_time(hs, 120.0, dt=2.0, monitors=False)
    advance_time(hs, 35.0, dt=1.0, monitors=True)
    assert hs.state.apnea_s >= 20.0 and hs.state.alarms["Apnea"]["high"] is True
    hs.stop()
    hs.stop_neuraxial()
    assert hs.state.apnea_s == 0.0
    assert "Apnea" not in hs.state.alarms


def test_psv_apnea_backup_raises_and_clears_apnea_backup_alarm(engine_factory, advance_time):
    """PSV apnea backup mode raises the instant ApneaBackup alarm and clears on switching away."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    eng.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="PSV", p_support=10.0, p_insp=15.0)
    advance_time(eng, 30.0, dt=0.5, monitors=True)
    assert eng.vent._backup is True
    assert eng.state.alarms["ApneaBackup"]["low"] is True
    eng.set_vent_settings(rr=0.0, vt=0.5, peep=5.0, ie="1:2", mode="PSV", p_support=10.0, p_insp=15.0)
    advance_time(eng, 1.0, dt=0.5, monitors=True)
    assert eng.vent._backup is False
    assert "ApneaBackup" not in eng.state.alarms
    eng.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    advance_time(eng, 2.0, dt=0.5, monitors=True)
    assert "ApneaBackup" not in eng.state.alarms


@pytest.mark.invariant
def test_display_int_and_display_tenths_match_js_half_up_rounding():
    """display_int uses display_tenths (half-up) so Python alarms match JS Math.round(_num(x, 1))."""
    for n in range(0, 301):
        val = n + 0.45
        assert display_int(val) == n + 1
    assert display_tenths(35.95) == 36.0
    assert display_tenths(36.05) == 36.1
    assert display_tenths(35.94) == 35.9
    assert display_tenths(38.05) == pytest.approx(38.1, abs=1e-9)


@pytest.mark.invariant
def test_psv_bradypnea_raises_rr_low_and_apnea_backup_matches_light_monitors(engine_factory, advance_time):
    """Non-apneic PSV bradypnea raises RR LOW, and light/full monitors agree on ApneaBackup on disconnect."""
    psv = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=71), start=True, baseline_rr=7.0,
    )
    psv.set_airway_mode("ETT")
    psv.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="PSV", p_insp=10.0)
    psv.set_vent_power(True)
    psv.alarms.set_limits({"RR_min": 10.0})
    advance_time(psv, 18.0, dt=0.5, monitors=True)
    assert psv.vent._backup is False
    assert psv.state.rr < 10.0
    assert psv.state.alarms["RR"]["low"] is True

    ab_full = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=73), start=True)
    ab_full.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="PSV", p_insp=14.0)
    advance_time(ab_full, 25.0, dt=0.5, monitors=True)
    assert ab_full.vent._backup is True
    ab_light = copy.deepcopy(ab_full)
    ab_full.set_airway_mode("None")
    ab_light.set_airway_mode("None")
    advance_time(ab_full, 0.5, dt=0.5, monitors=True)
    advance_time(ab_light, 0.5, dt=0.5, monitors=False)
    assert ("ApneaBackup" in ab_light.state.alarms) == ("ApneaBackup" in ab_full.state.alarms)
    assert "ApneaBackup" in ab_light.state.alarms


@pytest.mark.invariant
def test_st_max_threshold_rounding_prevents_ieee754_false_alarm(engine_factory):
    """ST_max limit rounding prevents 1-ULP IEEE-754 false alarms at exact thresholds like 3 * 0.1 mV."""
    from anasim.core.monitors import _compute_alarm_values

    st_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=88), start=True)
    for raw_lim, expected in ((3 * 0.1, 0.3), (0.1 + 0.01, 0.11), (0.2 + 0.01, 0.21)):
        st_eng.alarms.set_limits({"ST_max": raw_lim})
        assert st_eng.alarms.thresholds["ST_max"] == expected
        st_eng.state.st_depression_mv = expected
        vals = _compute_alarm_values(
            st_eng, sealed=True, loc_val=1.0, mac_sevo=1.0, vent_active=True, bypass_silence=False,
        )
        assert vals["ST"] == expected
        active = st_eng.alarms.update(vals, 60.0)
        assert "ST" not in active
        st_eng.state.st_depression_mv = expected + 0.02
        vals_hi = _compute_alarm_values(
            st_eng, sealed=True, loc_val=1.0, mac_sevo=1.0, vent_active=True, bypass_silence=False,
        )
        assert st_eng.alarms.update(vals_hi, 60.0).get("ST", {}).get("high") is True
