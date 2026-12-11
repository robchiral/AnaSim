import pytest

from anasim.core.enums import RhythmType
from anasim.core.monitors import display_tenths
from anasim.core.state import SimulationConfig
from anasim.monitors.alarms import AlarmSystem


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
    assert "EtCO2" not in gravid.state.alarms


def test_apnea_triggers_low_rr_alarm_after_delay(engine_factory, advance_time):
    """Drug-induced apnea waits for the configured alarm delay before raising RR LOW."""
    apneic = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    apneic.give_drug_bolus("propofol", 200.0)
    apneic.give_drug_bolus("remi", 150.0)
    while apneic.state.rr >= 5.0 and apneic.state.time < 60.0:
        advance_time(apneic, 0.5, dt=0.5)
    assert apneic.state.rr < 5.0 and "RR" not in apneic.state.alarms
    advance_time(apneic, 10.0, dt=0.5)
    assert "RR" not in apneic.state.alarms
    advance_time(apneic, 10.0, dt=0.5)
    assert apneic.state.rr == 0.0 and apneic.state.alarms["RR"]["low"] is True


@pytest.mark.parametrize(
    ("case", "expect_alarm"),
    [
        ("obstructed_vcv", True),
        ("low_pmax_vcv", True),
        ("loose_mask_vcv", True),
        ("bag_mask_low_apl", False),
        ("empty_bellows_pcv_vg", False),
    ],
)
def test_ppeak_alarm_cases(engine_factory, advance_time, case, expect_alarm):
    """Ppeak alarms on pressure-limited VCV (default, lowered p_max, loose mask) and clears on PCV,
    while low bag-mask APL and empty-bellows PCV-VG do not false-alarm."""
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


def test_temperature_lethal_rhythm_alarms_and_st_blanking(engine_factory, advance_time):
    """Temp, PEA Arrest, and lethal rhythms alarm accurately, and ST blanks in VF/asystole."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    engine.state.temp_c = 39.2
    engine.step(0.5)
    assert engine.state.alarms["Temp"]["high"] is True

    engine.state.temp_c = 34.5
    engine.step(0.5)
    assert engine.state.alarms["Temp"]["low"] is True

    engine.set_rhythm("VFIB")
    advance_time(engine, 60.0, dt=1.0)
    assert engine.state.alarms["VFIB"]["high"] is True
    assert engine.state.st_depression_mv == 0.0
    assert engine.hemo.coronary.st_depression_mv > 0.1

    engine.set_rhythm("ASYSTOLE")
    engine.step(1.0)
    assert engine.state.alarms["Asystole"]["high"] is True
    assert engine.state.st_depression_mv == 0.0

    # PEA Arrest alarm toggles on the exact step cardiac_arrest changes (no 1-step lag).
    pea = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    pea.hemo.coronary.injury = 0.99
    pea.hemo.add_volume(-2500.0)
    for _ in range(30):
        pea.step(1.0)
        assert ("Arrest" in pea.state.alarms) == pea.state.cardiac_arrest
        if pea.state.cardiac_arrest:
            break
    assert pea.state.cardiac_arrest is True and pea.state.alarms["Arrest"]["high"] is True


def test_vte_disconnect_room_air_fio2_and_mode_switch_alarms(engine_factory, advance_time):
    """AirwayType.NONE disconnect fires VTe without false room-air FiO2 LOW, and PCV->VCV stays quiet."""
    disc = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    disc.set_airway_mode("None")
    advance_time(disc, 1.0, dt=0.5)
    assert "FiO2" not in disc.state.alarms
    advance_time(disc, 11.0, dt=0.5)
    assert disc.state.alarms["VTe"]["low"] is True
    assert "FiO2" not in disc.state.alarms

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


def test_display_tenths_and_nibp_afib_bypass_silence(engine_factory, advance_time):
    """display_tenths matches JS toFixed(1), and normotensive AFib or bypass_silence NIBP
    failures avoid false MAP LOW alarms while hypotensive NIBP failures do alarm."""
    assert display_tenths(35.95) == 36.0
    assert display_tenths(36.05) == 36.1
    assert display_tenths(35.94) == 35.9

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


def test_cpap_and_psv_zero_backup_keep_rr_alarm_active(engine_factory, advance_time):
    """Apnea in CPAP or PSV with backup RR = 0 triggers the RR low alarm."""
    for mode, rr, ps in (("CPAP", 12.0, 5.0), ("PSV", 0.0, 8.0)):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
        eng.give_drug_bolus("roc", 70.0)
        eng.set_vent_settings(mode=mode, rr=rr, vt=0.5, peep=5.0, ie="1:2", p_support=ps)
        advance_time(eng, 25.0, dt=0.5, monitors=True)
        assert eng.state.alarms["RR"]["low"] is True


def test_alarm_system_in_place_delay_mutation_takes_effect_immediately():
    """Mutating AlarmSystem.delays in place invalidates cached rule delays immediately."""
    from anasim.monitors.alarms import AlarmSystem

    alarms = AlarmSystem(delays={"MAP": 30.0})
    assert "MAP" not in alarms.update({"MAP": 50.0}, dt=5.0)
    alarms.delays["MAP"] = 0.0
    assert alarms.update({"MAP": 50.0}, dt=0.5)["MAP"]["low"] is True


def test_zero_delay_startup_alarm_fires_at_t0(engine_factory):
    """A patient starting hypotensive immediately activates the 0-delay MAP low alarm at t=0."""
    cfg = SimulationConfig(mode="awake", dt=0.5, rng_seed=39)
    hypo_init = engine_factory(config=cfg, start=False, baseline_map=50.0)
    assert hypo_init.state.alarms["MAP"]["low"] is True


def test_alarm_zero_dt_timer_empty_vaporizer_bis_subthreshold_rr_and_airway_decay(
    engine_factory, advance_time,
):
    """Zero-dt alarm evaluation preserves accumulated violation timers, an empty dialed vaporizer
    keeps the BIS high awareness alarm active, sub-threshold VCV/PCV enables the RR low alarm,
    and AirwaySensor.step_batch([]) decays smoothly toward zero."""
    from anasim.monitors.airway import AirwaySensor
    from anasim.monitors.alarms import AlarmSystem

    alarms = AlarmSystem(delays={"HR": 10.0})
    assert "HR" not in alarms.update({"HR": 35.0}, dt=6.0)
    assert "HR" not in alarms.update({"HR": 35.0}, dt=0.0)
    assert alarms.update({"HR": 35.0}, dt=4.5)["HR"]["low"] is True

    # Empty vaporizer with setting > 0 still maintains the BIS high alarm when the patient lightens.
    vap = engine_factory(
        config=SimulationConfig(mode="awake", sevoflurane_enabled=True, dt=0.5, rng_seed=40),
        start=True,
    )
    vap.set_airway_mode("ETT")
    vap.set_vaporizer(2.0)
    vap.vaporizer.state.level = 0.0
    vap._bis_anesthetized = True
    vap.alarms.update({"BIS": 90.0}, dt=15.0)
    vap.step(0.5)
    assert vap.state.alarms.get("BIS", {}).get("high") is True

    # Sub-threshold PCV (p_insp=0) during apnea keeps the RR low alarm active.
    rr_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=41), start=True)
    rr_eng.give_drug_bolus("roc", 70.0)
    rr_eng.set_vent_settings(mode="PCV", rr=12.0, vt=0.5, p_insp=0.0, peep=5.0, ie="1:2")
    advance_time(rr_eng, 25.0, dt=0.5, monitors=True)
    assert rr_eng.state.alarms["RR"]["low"] is True

    # Empty AirwaySensor batch decays smoothly toward zero rather than freezing.
    sensor = AirwaySensor()
    for _ in range(20):
        sensor.step(0.01, 20.0, 0.5, 0.005)
    paw0, flow0, vol0 = sensor.reading
    (paw1, flow1, vol1), waves = sensor.step_batch(
        [], sealed=True, seal_scale=1.0, kept=1.0, substeps=10, substep_dt=0.01,
    )
    assert len(waves) == 10
    assert 0.0 <= paw1 < paw0 and 0.0 <= flow1 < flow0 and 0.0 <= vol1 < vol0


def test_st_alarm_delay_and_awake_mask_fio2_arming(engine_factory, advance_time):
    """ST depression alarms only after 60 s sustained >1.0 mm, silences on non-analyzable rhythms,
    and awake facemask connection avoids false FiO2 LOW during room-air wash-in while still alarming
    when O2 supply is missing or drops later."""
    from anasim.monitors.alarms import AlarmSystem

    alarms = AlarmSystem()
    assert alarms.thresholds["ST_max"] == pytest.approx(0.10)
    assert alarms.delays["ST"] == 60
    assert "ST" not in alarms.update({"ST": 0.15}, dt=55.0)
    assert alarms.update({"ST": 0.15}, dt=5.0)["ST"]["high"] is True
    assert "ST" not in alarms.update({"ST": 0.05}, dt=1.0)
    assert "ST" not in alarms.update({"ST": None}, dt=65.0)

    # Awake facemask with default 2 L/min O2 washes out room air without a nuisance FiO2 LOW alarm.
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=42), start=True)
    awake.set_airway_mode("Mask")
    for _ in range(30):
        awake.step(0.5)
        assert "FiO2" not in awake.state.alarms
    assert awake._fio2_armed is True

    # Once armed, dropping inspired O2 below 25% alarms promptly.
    awake.set_fgf(0.0, 10.0)
    advance_time(awake, 60.0, dt=1.0, monitors=True)
    assert awake.state.alarms.get("FiO2", {}).get("low") is True

    # Connecting a mask with no O2 supply still triggers FiO2 LOW immediately.
    no_o2 = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=43), start=True)
    no_o2.set_oxygen_supply_connected(False)
    no_o2.set_airway_mode("Mask")
    no_o2.step(0.5)
    assert no_o2.state.alarms.get("FiO2", {}).get("low") is True
