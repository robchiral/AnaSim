import copy
from itertools import pairwise

import pytest

from anasim.core.state import SimulationConfig
from anasim.machine.ventilator import AnesthesiaVentilator
from anasim.physiology.fatigue import RespiratoryFatigue
from anasim.physiology.resp_mech import RespiratoryMechanics


def _endurance_minutes(
    p_fraction: float,
    duty: float,
    period_s: float = 5.0,
    dt: float = 0.1,
    max_minutes: float = 75.0,
    muscle: RespiratoryFatigue | None = None,
) -> float:
    """Minutes of square-wave breathing until three consecutive breaths miss the target pressure."""
    muscle = muscle or RespiratoryFatigue()
    target = p_fraction * muscle.MAX_PRESSURE
    failed_breaths = 0
    breath_failed = was_inspiring = False
    for i in range(round(max_minutes * 60.0 / dt)):
        t = i * dt
        inspiring = t % period_s < duty * period_s - 1e-12
        if was_inspiring and not inspiring:
            failed_breaths = failed_breaths + 1 if breath_failed else 0
            if failed_breaths == 3:
                return t / 60.0
            breath_failed = False
        if inspiring:
            pressure = min(target, muscle.available_pressure)
            breath_failed = breath_failed or pressure < target - 1e-6
        else:
            pressure = 0.0
        muscle.step(dt, pressure * dt)
        was_inspiring = inspiring
    return max_minutes


def _rest(muscle: RespiratoryFatigue, seconds: int) -> None:
    remaining = float(seconds)
    while remaining > 0.0:
        dt = min(60.0, remaining)
        muscle.step(dt, 0.0)
        remaining -= dt


@pytest.mark.clinical
def test_subthreshold_load_and_paralysis_do_not_fatigue():
    # Bellemare and Grassino 1982: TTdi below about 0.15 is sustained for over 45 min.
    muscle = RespiratoryFatigue()
    assert _endurance_minutes(0.28, 0.50, max_minutes=60.0, muscle=muscle) == 60.0
    assert muscle.fatigue < 0.001

    paralyzed = RespiratoryFatigue()
    paralyzed.muscle_strength = 0.0
    for _ in range(600):
        paralyzed.step(1.0, 20.0)
    assert paralyzed.fatigue == 0.0 and paralyzed.available_pressure == 0.0


@pytest.mark.clinical
def test_endurance_time_tracks_bellemare_tension_time_scaling():
    """Bellemare and Grassino 1982: endurance above the threshold falls steeply
    with TTdi = (Pdi / Pdi,max) * (Ti / Ttot); their regression is
    Tlim = 0.1 * TTdi^-3.6 min.
    """
    # Pooled regression gives 32.8 min at TTdi 0.20, between the two duty cycles:
    # about 45 min at 0.4 Pmax, Ti/Ttot 0.5 (p. 1193; Fig. 6) and 13-14 min at
    # 0.8 Pmax, Ti/Ttot 0.25 (Fig. 3).
    assert 40.0 < _endurance_minutes(0.40, 0.50) < 60.0
    assert 9.5 < _endurance_minutes(0.80, 0.25) < 16.0
    assert 12.0 < _endurance_minutes(0.50, 0.50) < 20.0  # Regression 14.7 min
    assert 5.5 < _endurance_minutes(0.60, 0.50) < 9.5    # Regression 7.6 min
    assert 1.5 < _endurance_minutes(0.80, 0.50) < 3.2    # Fig. 6: 1-3 min (regression 2.7 min)
    assert 1.3 < _endurance_minutes(0.75, 0.60) < 2.5    # Regression 1.8 min (Fig. 2B trace 1.1 min)


@pytest.mark.invariant
def test_endurance_and_recovery_are_step_size_invariant():
    """Endurance time, loading fatigue, and 1-h recovery agree across step sizes."""
    outcomes = {}
    for dt in (0.02, 0.1, 0.5):
        endurance = _endurance_minutes(0.60, 0.50, dt=dt)
        muscle = RespiratoryFatigue()
        for _ in range(round(300.0 / dt)):
            muscle.step(dt, 30.0 * dt)
        loaded = muscle.fatigue
        for _ in range(round(3600.0 / dt)):
            muscle.step(dt, 0.0)
        recovered = muscle.fatigue
        outcomes[dt] = (endurance, loaded, recovered)

    ref_endurance, ref_loaded, ref_recovered = outcomes[0.02]
    assert 5.5 < ref_endurance < 9.5
    assert 0.20 < ref_loaded < 0.45
    assert 0.04 < ref_recovered < 0.15
    assert ref_recovered < 0.4 * ref_loaded
    for dt in (0.1, 0.5):
        endurance, loaded, recovered = outcomes[dt]
        assert endurance == pytest.approx(ref_endurance, abs=0.15)
        assert loaded == pytest.approx(ref_loaded, abs=0.001)
        assert recovered == pytest.approx(ref_recovered, abs=0.001)


@pytest.mark.clinical
def test_recovery_has_fast_and_persistent_phases():
    """Aubier 1981, Laghi 1995, and Travaline 1997: high-frequency fatigue resolves
    within 10-15 min, leaving about 20-25% Pdi,max loss at 30 min, 13-17% at 3 h
    (Travaline 1997), and a small 24-h low-frequency deficit (Laghi 1995; complete
    by 20-25 h in Travaline 1997).
    """
    muscle = RespiratoryFatigue()
    # Laghi 1995: 30 min of resistive breathing at 60% Pmax, duty 0.5, 15 breaths/min.
    for i in range(18000):
        target = 60.0 if (i * 0.1) % 4.0 < 2.0 else 0.0
        muscle.step(0.1, min(target, muscle.available_pressure) * 0.1)
    assert muscle.available_pressure < 40.0

    _rest(muscle, 60)
    assert muscle.fatigue > 0.5

    _rest(muscle, 14 * 60)
    # Aubier 1981: 100-Hz capacity recovers within 10-15 min while low-frequency fatigue persists.
    assert muscle.fast_fatigue < 0.05 and muscle.slow_fatigue > 0.5

    _rest(muscle, 15 * 60)
    # Travaline 1997: twitch-occlusion Pdi,max is 75 ± 6% (mean ± SE) of baseline at 30 min.
    assert 75.0 <= muscle.available_pressure <= 85.0
    at_30_min = muscle.fatigue

    _rest(muscle, 30 * 60)
    # Laghi 1995 and Travaline 1997: little recovery between 30 min and 1 h.
    assert muscle.fatigue > 0.9 * at_30_min

    _rest(muscle, 2 * 3600)
    # Travaline 1997: Pdi,max recovers to 87 ± 8% (mean ± SE) by 2-3 h.
    assert 80.0 <= muscle.available_pressure <= 90.0

    _rest(muscle, 21 * 3600)
    # Laghi 1995: small low-frequency deficit remaining at 24 h.
    assert 0.03 < muscle.fatigue < 0.08


@pytest.mark.clinical
def test_fifteen_minute_rest_restores_repeat_endurance():
    """Rohrbach 2003: after a run to failure at about 67% MIP (duty 0.5, 18 breaths/min),
    15 min of rest leaves persistent twitch depression yet restores nearly full repeat
    endurance.
    """
    muscle = RespiratoryFatigue()
    first = _endurance_minutes(0.67, 0.50, period_s=60.0 / 18.0, dt=0.05, muscle=muscle)
    slow_after_first = muscle.slow_fatigue
    assert 3.0 < first < 9.0

    _rest(muscle, 900)
    assert muscle.fast_fatigue < 0.03
    assert 0.08 < muscle.fatigue < 0.15

    second = _endurance_minutes(0.67, 0.50, period_s=60.0 / 18.0, dt=0.05, muscle=muscle)
    assert 0.7 * first < second < first
    assert muscle.slow_fatigue > 1.4 * slow_after_first


@pytest.mark.invariant
def test_hypoxia_limits_endurance_and_prevents_recovery_without_supply():
    """Hypoxia impairs endurance, blocks recovery at zero O2 supply, and raises sustainable load threshold."""
    fatigues = []
    for oxygen in (1.0, 0.5):
        muscle = RespiratoryFatigue()
        muscle.oxygen_fraction = oxygen
        for _ in range(600):
            muscle.step(1.0, 15.0)
        fatigues.append(muscle.fatigue)
    assert fatigues[0] == 0.0 and fatigues[1] > 0.2
    muscle.oxygen_fraction = 0.0
    before = muscle.fatigue
    _rest(muscle, 600)
    assert muscle.fatigue >= before

    hypoxic = RespiratoryFatigue(max_pressure=80.0)
    normoxic = RespiratoryFatigue(max_pressure=80.0)
    for model in (hypoxic, normoxic):
        model.fast_fatigue = 0.45
        model.slow_fatigue = 0.30
    hypoxic.oxygen_fraction = 0.25
    normoxic.oxygen_fraction = 1.0
    f0 = hypoxic.fatigue
    # Load 8 cmH2O (ratio 0.10): below normoxic sustainable (0.15) but above hypoxic sustainable (0.0375).
    for _ in range(120):
        hypoxic.step(1.0, 8.0)
        normoxic.step(1.0, 8.0)
    assert hypoxic.fatigue >= f0 - 1e-6
    assert normoxic.fatigue < f0 - 0.04


def test_measured_muscle_pressure_drives_fatigue_and_assistance_unloads_it():
    fatigues = []
    for support in (False, True):
        lung = RespiratoryMechanics(compliance=0.01, resistance=30)
        lung.effort.set_drive(30, 1.0)
        vent = AnesthesiaVentilator()
        vent.update_settings(mode="PCV", rr=30, peep=5, p_insp=40, ie="1:1")
        for _ in range(600):
            vent.step(1, lung, "vent" if support else "spontaneous")
        assert 0 <= lung.effort.amplitude <= lung.effort.muscle.available_pressure + 0.2
        fatigues.append(lung.effort.muscle.fatigue)
    # Partial assistance reduces work, but does not fully rest these muscles.
    assert fatigues[0] > 0.2 and fatigues[1] < 0.85 * fatigues[0]


@pytest.mark.clinical
def test_ventilator_modes_unload_effort_in_leung_order(engine_factory, advance_time):
    """Leung 1997: PSV progressively unloads PTP/min; SIMV unloads less than matched PSV
    unless combined with pressure support, and controlled ventilation unloads >75%.
    """
    # Listed from least to most support.
    modes = {
        "cpap": dict(mode="CPAP", rr=0, vt=0.0),
        "simv40": dict(mode="SIMV-VC", rr=6, vt=0.60, p_support=0.0),
        "ps40": dict(mode="PSV", rr=0, vt=0.0, p_support=6.8),
        "ps60": dict(mode="PSV", rr=0, vt=0.0, p_support=10.1),
        "simv40_ps10": dict(mode="SIMV-VC", rr=6, vt=0.60, p_support=10.0),
        "vcv": dict(mode="VCV", rr=17, vt=0.60),
    }
    ptp_per_min = {}
    base = engine_factory(start=True, age=68, weight=65, height=170, copd_severity=2 / 3)
    base.set_airway_mode("ETT")
    base.set_fgf(4.0, 6.0)
    base.resp_mech.reference_compliance = 1.0 / 23.5
    for name, settings in modes.items():
        # Table 1: 8 of 11 patients had COPD; mean resistance was 18.0 cmH2O/(L/s).
        engine = copy.deepcopy(base)
        engine.set_vent_settings(peep=0.0, ie="1:2", **settings)
        engine.set_vent_power(True)
        advance_time(engine, 120.0, dt=1.0, monitors=False)
        ptp_per_min[name] = 0.0
        for _ in range(60):
            advance_time(engine, 1.0, dt=1.0, monitors=False)
            ptp_per_min[name] += engine.vent.muscle_pressure_area

    assert all(less > more for less, more in pairwise(ptp_per_min.values()))
    assert 0.30 * ptp_per_min["cpap"] < ptp_per_min["ps60"] < 0.50 * ptp_per_min["cpap"]
    assert ptp_per_min["vcv"] < 0.25 * ptp_per_min["cpap"]


@pytest.mark.clinical
def test_intrinsic_peep_limits_psv_unloading_like_jubran_1995(engine_factory, advance_time):
    """Jubran 1995 (COPD PS 5 -> 20 cmH2O: PTP/min falls ~59%) and Brochard 1989:
    non-unloadable intrinsic PEEP threshold load prevents complete PTP abolition at high PSV.
    """
    base = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=68, weight=70.0, height=170.0, sex="male", copd_severity=0.8,
    )
    base.set_airway_mode("ETT")
    base.set_fgf(4.0, 6.0)
    base.resp_mech.reference_compliance = 0.0433
    base.set_bronchospasm(0.35)
    base.set_vent_power(True)
    ptps = {}
    for ps in (5.0, 20.0):
        eng = copy.deepcopy(base)
        eng.set_vent_settings(mode="PSV", rr=0, vt=0.0, peep=0.0, p_support=ps, ie="1:2")
        advance_time(eng, 240.0, dt=1.0, monitors=False)
        assert eng.vent.monitors.auto_peep > 2.0
        ptp = 0.0
        for _ in range(60):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            ptp += eng.vent.muscle_pressure_area
        ptps[ps] = ptp
    reduction = 1.0 - ptps[20.0] / ptps[5.0]
    assert 0.42 <= reduction <= 0.68


def test_obstructed_breathing_fatigues_and_pressure_support_restores_acute_capacity(awake_engine, advance_time):
    engine = awake_engine
    engine.set_airway_mode("ETT")
    engine.set_fgf(10.0, 0.0)
    engine.set_vent_settings(rr=0.0, vt=0.0, peep=0.0, ie="1:2", mode="CPAP")
    engine.set_vent_power(True)
    advance_time(engine, 60.0, dt=1.0, monitors=False)

    engine.set_airway_obstruction(0.62)
    advance_time(engine, 1500.0, dt=5.0, monitors=False)  # 25 min obstructed hypercapnic effort on O2
    muscle = engine.resp_mech.effort.muscle
    tired = muscle.fatigue
    assert muscle.load > 0.15 and tired > 0.07
    assert engine.state.tof > 99.0 and engine.resp.state.drive_central >= 1.0

    engine.set_airway_obstruction(0.0)
    engine.set_vent_settings(rr=0.0, vt=0.0, peep=5.0, p_support=12.0, ie="1:2", mode="PSV")
    advance_time(engine, 900.0, dt=5.0, monitors=False)  # 15 min PSV rescue
    assert muscle.load < 0.05
    assert muscle.fast_fatigue < 0.01
    assert 0.01 < muscle.fatigue < 0.4 * tired

    # Muscle fatigue reduces unconnected spontaneous breathing without altering TOF or central drive.
    engine.set_vent_power(False)
    engine.set_airway_mode("None")
    advance_time(engine, 1.0, dt=1.0, monitors=False)
    baseline_vt = engine.resp.state.effort_vt
    baseline_drive = engine.resp.state.drive_central
    muscle.fast_fatigue = muscle.slow_fatigue = 0.6
    advance_time(engine, 0.01, dt=0.01, monitors=False)
    assert engine.resp.state.effort_vt < 0.5 * baseline_vt
    assert engine.resp.state.drive_central == pytest.approx(baseline_drive, rel=0.01)
    assert engine.state.tof > 99.0


@pytest.mark.invariant
def test_seeded_fatigue_does_not_recover_under_severe_obstruction(engine_factory, advance_time):
    """Seeded acute fatigue under fixed 85% obstruction on 100% O2 does not recover while the load persists."""
    obs = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    obs.set_airway_mode("ETT")
    obs.set_fgf(10.0, 0.0)
    obs.set_airway_obstruction(0.85)
    advance_time(obs, 120.0, dt=2.0, monitors=False)
    assert obs.state.sao2 > 95.0
    assert obs.resp_mech.effort.muscle.load > RespiratoryFatigue.SUSTAINABLE_LOAD
    obs.resp_mech.effort.muscle.fast_fatigue = 0.50
    advance_time(obs, 120.0, dt=2.0, monitors=False)
    assert obs.resp_mech.effort.muscle.fast_fatigue >= 0.50


def test_partial_nmba_increases_respiratory_muscle_load(engine_factory, advance_time):
    """Partial neuromuscular blockade raises relative respiratory muscle load vs time-matched control."""
    nmba = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    nmba.set_airway_mode("ETT")
    nmba.set_fgf(10.0, 0.0)
    nmba.set_airway_obstruction(0.45)
    advance_time(nmba, 30.0, dt=1.0, monitors=False)
    ctrl = copy.deepcopy(nmba)
    nmba.give_drug_bolus("rocuronium", 22.0)
    advance_time(nmba, 120.0, dt=1.0, monitors=False)
    advance_time(ctrl, 120.0, dt=1.0, monitors=False)
    assert nmba.state.tof < 90.0
    assert nmba.resp_mech.effort.muscle.load > ctrl.resp_mech.effort.muscle.load * 1.10


@pytest.mark.clinical
def test_baseline_pimax_scales_with_age_sex_and_hfref_and_limits_endurance(patient_factory, engine_factory):
    """García-Río 2007 (FRC PImax 94.8 +/- 13.3 cmH2O at 20-40 yr to 70.4 +/- 6.1 at 80-84 yr),
    Evans and Whitelaw 2009 / Lista-Paz 2023 (sex and age scaling), and Hughes 1999 (HFrEF):
    older, female, and HFrEF patients have lower baseline PImax and fatigue faster at matched load.
    """
    young_m = patient_factory(age=30, sex="male")
    young_f = patient_factory(age=30, sex="female")
    elder_m = patient_factory(age=80, sex="male")
    elder_f = patient_factory(age=80, sex="female")
    hfref_m = patient_factory(age=65, sex="male", heart_failure="hfref")
    ctrl_m = patient_factory(age=65, sex="male", heart_failure="none")

    assert young_m.max_inspiratory_pressure() > young_f.max_inspiratory_pressure()
    assert young_m.max_inspiratory_pressure() > elder_m.max_inspiratory_pressure()
    assert young_f.max_inspiratory_pressure() > elder_f.max_inspiratory_pressure()
    assert hfref_m.max_inspiratory_pressure() < ctrl_m.max_inspiratory_pressure()
    # Mixed male/female averages track García-Río 2007 FRC measurements (94.8 at 20-40 yr, 70.4 at 80-84 yr).
    mean_30 = 0.5 * (young_m.max_inspiratory_pressure() + young_f.max_inspiratory_pressure())
    mean_80 = 0.5 * (elder_m.max_inspiratory_pressure() + elder_f.max_inspiratory_pressure())
    assert 85.0 <= mean_30 <= 105.0
    assert 62.0 <= mean_80 <= 78.0

    # Engine wires patient PImax into RespiratoryFatigue, so an identical absolute load fatigues
    # an older female faster than a younger male.
    eng_young = engine_factory(age=30, sex="male", start=True)
    eng_elder = engine_factory(age=80, sex="female", start=True)
    m_young = eng_young.resp_mech.effort.muscle
    m_elder = eng_elder.resp_mech.effort.muscle
    assert m_elder.max_pressure == pytest.approx(elder_f.max_inspiratory_pressure())
    for _ in range(600):
        m_young.step(1.0, 20.0)
        m_elder.step(1.0, 20.0)
    assert m_elder.fatigue > m_young.fatigue + 0.15


@pytest.mark.invariant
def test_respiratory_fatigue_snaps_to_exact_zero_after_rest():
    """RespiratoryFatigue load and fast/slow fatigue states decay to exact 0.0 during prolonged rest/paralysis."""
    fat = RespiratoryFatigue(70.0)
    for _ in range(300):
        fat.step(1.0, 20.0, load_scale=1.0)
    assert fat.load > 0.1
    for _ in range(3600):
        fat.step(1.0, 0.0, load_scale=1.0)
    assert fat.load == 0.0
    for _ in range(600):
        fat.step(3600.0, 0.0, load_scale=1.0)
    assert fat.fast_fatigue == 0.0 and fat.slow_fatigue == 0.0 and fat.fatigue == 0.0
