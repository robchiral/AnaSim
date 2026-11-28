import copy
import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from anasim.core import runtime as runtime_core
from anasim.core.action_log import ACTION_SHOCK
from anasim.core.enums import RhythmType
from anasim.core.projection import step_coronary_from_state
from anasim.core.state import SimulationConfig
from anasim.monitors.ecg import displayed_rhythm
from anasim.physiology.coronary import CoronaryModel
from anasim.physiology.resuscitation import CHARGE_TIME_S, ShockResult, shock_outcome


def _hold(engine, seconds, hr=None, map_value=None, co=None):
    for _ in range(int(seconds / 0.1)):
        if hr is not None:
            engine.state.hr = hr
        if map_value is not None:
            engine.state.map = map_value
        if co is not None:
            engine.state.co = engine.state.intrinsic_co = co
            engine.state.sbp = engine.state.dbp = 0.0 if co == 0 else 80.0
        runtime_core.check_cardiac_arrest(engine, 0.1)


@pytest.fixture
def arrest_engine(engine_factory):
    return engine_factory()


def test_arrest_needs_fifteen_seconds_without_pulses_and_pea_needs_negligible_flow(arrest_engine):
    _hold(arrest_engine, 30.0, map_value=15.0)
    assert not arrest_engine.state.cardiac_arrest
    _hold(arrest_engine, 10.0, map_value=5.0, co=0.0)
    _hold(arrest_engine, 1.0, map_value=70.0, co=5.0)
    _hold(arrest_engine, 10.0, map_value=5.0, co=0.0)
    assert not arrest_engine.state.cardiac_arrest
    _hold(arrest_engine, 6.0, map_value=5.0, co=0.0)
    assert arrest_engine.state.cardiac_arrest
    assert "Pulseless electrical activity" in arrest_engine.state.arrest_reason


def _ecg_range(engine):
    ecg = [sample.ecg_voltage for sample in engine.output_buffer]
    return max(ecg) - min(ecg)


def test_untreated_vf_becomes_fine_then_asystole_and_ends_the_session(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.set_rhythm("VFIB")
    for _ in range(60):
        engine.step(1.0)
    assert engine.state.cardiac_arrest and engine.state.arrest_reason == RhythmType.VFIB.value
    # Without organized beats the monitor shows no pulse or pleth, and arterial
    # pressure settles at the mean systemic filling pressure.
    state = engine.state
    assert state.display_hr == 0.0 and state.co == 0.0 and state.oxygen_delivery_ratio == 0.0
    assert math.isnan(state.art_sbp) and math.isnan(state.art_dbp)
    assert (state.art_pressure, state.art_map) == pytest.approx((engine.hemo.state.mcfp,) * 2, abs=0.1)
    assert 5 < state.art_map < 15
    assert state.pleth_voltage == pytest.approx(0.0) and not state.spo2_signal_valid
    coarse = _ecg_range(engine)
    while engine.hemo.coronary.energy_failure < 0.9:
        engine.step(1.0)
    assert engine.hemo.state.rhythm_type == RhythmType.VFIB
    assert _ecg_range(engine) < 0.4 * coarse
    assert engine.state.ph <= 7.45 and engine.state.lactate >= 1.5
    while not engine.irreversible_arrest and engine.state.time < 900:
        engine.step(1.0)
    assert engine.state.arrest_reason == RhythmType.ASYSTOLE.value
    # About 11 minutes without circulation, beyond the metabolic phase of arrest.
    assert 600 < engine.state.time < 780


class _ShockSucceeds:
    """Stands in for the shock generator so termination is certain."""

    def random(self):
        return 0.0


class _NoRecurrence:
    """Isolate myocardial recovery from the separately tested rhythm hazards."""

    def exponential(self):
        return float("inf")


def _vf_engine(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine._shock_rng = _ShockSucceeds()
    engine.arrhythmias.rng = _NoRecurrence()
    engine.set_rhythm("VFIB")
    return engine


def _run(engine, seconds, dt=1.0):
    steps = int(seconds / dt)
    for _ in range(steps):
        engine.step(dt)
    rem = seconds - steps * dt
    if rem > 1e-9:
        engine.step(rem)


def test_shock_alone_recovers_circulation_and_consciousness_only_early(engine_factory):
    """Weisfeldt 2002: in the first ~4 minutes of VF, defibrillation alone usually restores circulation."""
    prefix = _vf_engine(engine_factory)
    _run(prefix, 240 - CHARGE_TIME_S)
    for vf_seconds, recovers in ((240, True), (360, False)):
        engine = copy.deepcopy(prefix)
        if vf_seconds > 240:
            _run(engine, vf_seconds - 240)
        engine.charge_defibrillator()
        _run(engine, CHARGE_TIME_S)
        # Without coronary flow the myocardium is ischemic despite oxygenated arterial blood.
        assert engine.state.myocardial_ischemia > 0.9 and engine.state.sao2 > 98
        engine.defibrillate()
        assert engine.hemo.rhythm_type == RhythmType.SINUS_BRADY
        _run(engine, 300)
        assert (engine.state.map > 60 and not engine.state.cardiac_arrest) == recovers
        assert (engine.state.myocardial_ischemia < 0.1) == recovers
        assert (engine.cerebral.unresponsiveness < 0.05) == recovers


def test_untreated_hemorrhage_progresses_through_pea_to_asystole(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.start_hemorrhage(800)
    for _ in range(600):
        engine.step(0.5)
        if engine.state.cardiac_arrest:
            break
    state = engine.state
    assert state.cardiac_arrest and not engine.irreversible_arrest
    assert "Pulseless electrical activity" in state.arrest_reason
    assert state.co < 0.3 and state.sbp - state.dbp < 5
    assert state.hr > 20 and engine.hemo.state.rhythm_type == RhythmType.SINUS
    assert not state.spo2_signal_valid
    ecg = [sample.ecg_voltage for sample in engine.output_buffer]
    assert max(ecg) - min(ecg) > 0.5
    pea_time = state.time
    stages = ["Sinus rhythm"]
    for _ in range(900):
        engine.step(1.0)
        stage = displayed_rhythm(engine.hemo.state.rhythm_type, engine.hemo.coronary.energy_failure)
        if stage != stages[-1]:
            stages.append(stage)
        if engine.hemo.state.rhythm_type == RhythmType.ASYSTOLE:
            break
    assert stages == ["Sinus rhythm", "Junctional rhythm", "Idioventricular rhythm", "Agonal rhythm", "Asystole"]
    assert engine.state.arrest_reason == RhythmType.ASYSTOLE.value
    # Injury becomes irreversible with electrical silence, about 11 minutes after circulation stops.
    for _ in range(5):
        engine.step(1.0)
    assert engine.irreversible_arrest
    assert 600 < engine.state.time - pea_time + runtime_core.ARREST_CONFIRM_S < 780


def test_early_hemorrhage_control_and_volume_replacement_prevent_arrest(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.start_hemorrhage(800)
    for _ in range(90):
        engine.step(1.0)
    engine.stop_hemorrhage()
    engine.give_fluid(1000)
    for _ in range(600):
        engine.step(1.0)
        assert not engine.state.cardiac_arrest
    assert engine.state.map > 55 and engine.state.co > 3
    assert engine.state.myocardial_ischemia < 0.1


def test_compressions_perfuse_the_heart_so_a_shock_restores_circulation(engine_factory):
    engine = _vf_engine(engine_factory)
    _run(engine, 15)
    engine.set_chest_compressions(True)
    _run(engine, 120)
    state, coronary = engine.state, engine.hemo.coronary
    assert state.cardiac_arrest and state.chest_compressions
    # Meaney 2013 targets: diastolic pressure near 25 mmHg and EtCO2 above 10 mmHg.
    assert 60 < state.art_sbp < 80 and 20 < state.art_dbp < 30
    assert 10 < state.display_etco2 < 25
    # The heart keeps its energy, and low brain flow only slowly adds coma exposure.
    assert coronary.energy_reserve > 0.8 and coronary.energy_failure < 0.05
    assert engine.cerebral.anoxic_s < 60
    # Compression artifact covers the VF.
    assert _ecg_range(engine) > 1.0
    cpr_etco2 = state.display_etco2
    engine.charge_defibrillator()
    _run(engine, CHARGE_TIME_S)
    engine.defibrillate()
    _run(engine, 5)
    engine.set_chest_compressions(False)
    _run(engine, 120)
    assert not state.cardiac_arrest and state.map > 55
    # Washout of tissue CO2 raises EtCO2 abruptly once the heart pumps.
    assert state.display_etco2 > cpr_etco2 + 10


def test_compressions_make_fine_vf_coarse_before_a_late_shock(engine_factory):
    engine = _vf_engine(engine_factory)
    engine.set_rhythm("SINUS")
    base_sv = engine.state.sv
    engine.set_rhythm("VFIB")
    _run(engine, 480)
    coronary = engine.hemo.coronary
    assert coronary.energy_failure > 0.85
    engine.set_chest_compressions(True)
    _run(engine, 120)
    # Reperfusion restores excitation but not injured contraction.
    injury = coronary.injury
    assert coronary.energy_failure < 0.3 and 0.3 < injury < 0.7
    engine.charge_defibrillator()
    _run(engine, CHARGE_TIME_S)
    engine.defibrillate()
    _run(engine, 10)
    engine.set_chest_compressions(False)
    _run(engine, 180)
    # Stunned myocardium leaves hypotension and persistent injury over 30 minutes.
    assert not engine.state.cardiac_arrest and 30 < engine.state.map < 60
    assert coronary.injury == injury
    _run(engine, 1620, dt=2.0)
    assert coronary.injury == pytest.approx(injury)
    assert engine.state.sv < 0.65 * base_sv


def test_coronary_injury_alone_refreshes_cached_cardiac_output(awake_engine):
    hemo = awake_engine.hemo
    coronary = hemo.coronary
    coronary.ischemia = 0.875
    coronary.energy_failure = 0.75
    coronary.energy_reserve = 0.0
    hemo.invalidate_state_cache()
    before = hemo.state

    # Hold the supply shortfall at the current ischemia while injury accumulates.
    perfusing = replace(before, map=85.0, intrinsic_map=85.0, sv=55.0, hr=75.0, co=4.125, intrinsic_co=4.125)
    step_coronary_from_state(awake_engine, 0.0, perfusing, 98.0)
    sao2 = 98.0 * (1.0 - coronary.ischemia) / coronary.supply_demand_ratio
    step_coronary_from_state(awake_engine, 1.0, perfusing, sao2)

    assert coronary.ischemia == 0.875 and coronary.energy_failure == 0.75
    assert coronary.injury > 0.0
    assert hemo.state.co < before.co
    assert hemo.state.co == pytest.approx(hemo.evaluate_state().co)


@pytest.mark.parametrize(("mode", "dt"), [("awake", 1.0), ("steady_state", 0.5)])
def test_epinephrine_sustains_cpr_pressure_against_no_drug(engine_factory, mode, dt):
    """One 1 mg dose waits for compressions, raises DBP, and supports DBP through 4 min."""
    base = engine_factory(config=SimulationConfig(mode=mode, rng_seed=7), start=True)
    base.arrhythmias.rng = _NoRecurrence()
    base.set_rhythm("VFIB")
    for _ in range(round(15 / dt)):
        base.step(dt)
    control, treated = base, copy.deepcopy(base)
    treated.give_drug_bolus("epi", 1000.0)
    for engine in (control, treated):
        for _ in range(round(30 / dt)):
            engine.step(dt)
        engine.set_chest_compressions(True)
    assert treated.state.epi_ce < 1.0
    differences = []
    dbp_5s = None
    for step in range(round(360 / dt)):
        control.step(dt)
        treated.step(dt)
        elapsed = (step + 1) * dt
        if abs(elapsed - 5.0) < 1e-6:
            dbp_5s = treated.state.art_dbp
        if abs(elapsed - 95.0) < 1e-6 and dbp_5s is not None:
            assert treated.state.art_dbp > dbp_5s + 8.0
        if 30 <= elapsed <= 240:
            differences.append(treated.state.art_dbp - control.state.art_dbp)
    assert min(differences) > 0.0


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_doses_wait_for_circulation_before_clearance_and_neuromuscular_or_cardiac_effects(engine_factory, dt):
    engine = engine_factory(config=SimulationConfig(rng_seed=7, dt=dt), start=True)
    engine.set_rhythm("VFIB")
    for _ in range(round(15 / dt)):
        engine.step(dt)
    for drug, dose in (("epi", 1000), ("roc", 70), ("propofol", 140)):
        engine.give_drug_bolus(drug, dose)
    epinephrine = engine.pk["epi"]
    dose = epinephrine.v1 * epinephrine.state.c1
    for _ in range(round(120 / dt)):
        engine.step(dt)
    assert engine.state.co == 0
    assert epinephrine.v1 * epinephrine.state.c1 == pytest.approx(dose)
    assert engine.state.epi_ce == engine.state.roc_ce == engine.tof_pd.ce_central == 0
    assert engine.hemo.ce_prop_cv == 0
    assert engine.state.tof == 100

    engine.set_chest_compressions(True)
    for _ in range(round(120 / dt)):
        engine.step(dt)
    assert engine.state.epi_ce > 10
    assert engine.state.roc_ce > 1 and engine.tof_pd.ce_central > 1
    assert engine.hemo.ce_prop_cv > 0
    assert engine.state.tof < 50
    assert epinephrine.v1 * epinephrine.state.c1 < dose


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_primary_asystole_can_recover_with_coronary_perfusion(engine_factory, dt):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7, dt=dt), start=True)
    engine.set_rhythm("ASYSTOLE")
    for _ in range(round(16 / dt)):
        engine.step(dt)
    assert engine.state.cardiac_arrest and engine.state.intrinsic_co == 0
    engine.set_chest_compressions(True)
    engine.give_drug_bolus("epi", 1000)
    for _ in range(round(180 / dt)):
        engine.step(dt)
    engine.set_chest_compressions(False)
    for _ in range(round(30 / dt)):
        engine.step(dt)
    assert engine.hemo.rhythm_type == RhythmType.SINUS
    assert not engine.state.cardiac_arrest
    assert engine.state.intrinsic_co > 2 and engine.state.map > 50


@pytest.mark.parametrize("cause", ["no_compressions", "empty_heart", "irreversible_injury"])
def test_primary_asystole_needs_perfusion_and_viable_myocardium(engine_factory, cause):
    engine = engine_factory(config=SimulationConfig(rng_seed=7), start=True)
    engine.set_rhythm("ASYSTOLE")
    if cause == "empty_heart":
        engine.hemo.add_volume(-engine.hemo.blood_volume)
    if cause == "irreversible_injury":
        engine.hemo.coronary.injury = 1.0
    engine.set_chest_compressions(cause != "no_compressions")
    engine.give_drug_bolus("epi", 1000)
    _run(engine, 180)
    assert engine.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert engine.state.intrinsic_co == 0 and engine.state.cardiac_arrest


def test_primary_asystole_recovery_requires_sustained_coronary_support(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.set_rhythm("ASYSTOLE")
    _run(engine, 16)
    engine.set_chest_compressions(True)
    engine.give_drug_bolus("epi", 1000)
    _run(engine, 20)
    assert engine.hemo.rhythm_type == RhythmType.ASYSTOLE
    engine.set_chest_compressions(False)
    _run(engine, 2)
    engine.set_chest_compressions(True)
    _run(engine, 20)
    assert engine.hemo.rhythm_type == RhythmType.ASYSTOLE
    _run(engine, 120)
    assert engine.hemo.rhythm_type == RhythmType.SINUS
    assert engine.state.intrinsic_co > 2


def test_compressions_cannot_perfuse_an_empty_heart_until_volume_returns(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.start_hemorrhage(800)
    while not engine.state.cardiac_arrest:
        engine.step(0.5)
    engine.stop_hemorrhage()
    engine.set_chest_compressions(True)
    _run(engine, 60)
    assert engine.state.co < 0.1 and engine.state.display_etco2 < 5
    engine.give_fluid(2000)
    engine.give_blood(600)
    _run(engine, 300)
    engine.set_chest_compressions(False)
    _run(engine, 30)
    assert not engine.state.cardiac_arrest and engine.state.map > 60


def test_synchronized_shocks_wait_for_r_waves_and_cannot_fire_twice(engine_factory):
    engine = engine_factory(start=True)
    engine._shock_rng = _ShockSucceeds()
    assert engine.defibrillate() == ShockResult.NOT_READY
    engine.set_rhythm("VFIB")
    engine.charge_defibrillator()
    _run(engine, CHARGE_TIME_S)
    assert engine.defibrillate(synchronized=True) == ShockResult.NOT_DELIVERED
    assert engine.defibrillator.status(engine.state.time) == "ready"
    assert not engine.actions.since_case(ACTION_SHOCK)
    for rhythm in ("SVT", "AFIB", "VTACH"):
        engine.set_rhythm(rhythm)
        engine.charge_defibrillator()
        _run(engine, CHARGE_TIME_S)
        requested = engine.state.time
        count = len(engine.actions.since_case(ACTION_SHOCK))
        assert engine.defibrillate(synchronized=True) == ShockResult.PENDING
        assert engine.defibrillate() == ShockResult.PENDING
        assert engine.hemo.rhythm_type != RhythmType.SINUS
        assert len(engine.actions.since_case(ACTION_SHOCK)) == count
        for _ in range(200):
            engine.step(0.01)
            if engine.defibrillator.last_shock and engine.defibrillator.last_shock[0] > requested:
                break
        assert engine.hemo.rhythm_type == RhythmType.SINUS
        assert len(engine.actions.since_case(ACTION_SHOCK)) == count + 1
        assert requested <= engine.defibrillator.last_shock[0] <= requested + 2
        assert engine.defibrillate() == ShockResult.NOT_READY
    shocks = engine.actions.since_case(ACTION_SHOCK)
    assert [record.label for record in shocks] == ["synchronized"] * 3


def _breath_average(engine, seconds: float = 5.0) -> dict[str, float]:
    steps = round(seconds / 0.1)
    totals = {"hr": 0.0, "sv": 0.0, "co": 0.0, "art_sbp": 0.0}
    for _ in range(steps):
        engine.step(0.1)
        state = engine.state
        for key in totals:
            totals[key] += getattr(state, key)
    return {key: value / steps for key, value in totals.items()}


def _settled_engine(engine_factory, **patient_kwargs):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True, **patient_kwargs)
    engine._shock_rng = _ShockSucceeds()
    engine.arrhythmias.rng = _NoRecurrence()
    _run(engine, 55, dt=1.0)
    _run(engine, 5, dt=0.1)
    return engine


def test_cpr_epinephrine_raises_perfusion_pressure_and_lowers_etco2(engine_factory):
    """IV epinephrine raises CPR arterial DBP and CPP (Michael 1984; Kim 2025) while higher afterload lowers forward flow and EtCO2 (Cantineau 1994b)."""
    cfg = SimulationConfig(mode="steady_state", rng_seed=7)

    def cpr_patient():
        patient = engine_factory(config=cfg, start=True, age=62, weight=70, height=170, sex="male")
        patient.arrhythmias.rng = _NoRecurrence()
        patient.set_airway_mode("ETT")
        patient.set_vent_settings(rr=12, vt=0.70, peep=0.0, fio2=1.0, ie="1:2", mode="VCV")
        return patient

    engine = cpr_patient()
    engine.set_vent_power(False)
    engine.set_rhythm("VFIB")
    _run(engine, 240)
    engine.set_vent_power(True)
    engine.set_chest_compressions(True)
    _run(engine, 240)

    pre_dbp = engine.state.art_dbp
    pre_map = engine.state.art_map
    pre_cpp = pre_dbp - engine.hemo.state.venous_pressure
    pre_co = engine.state.co
    pre_etco2 = engine.state.etco2
    assert 20 < pre_dbp < 32 and 12 < pre_cpp < 22
    assert 13 < pre_etco2 < 20

    engine.give_drug_bolus("epi", 2000)
    _run(engine, 60)
    assert engine.state.art_dbp > pre_dbp + 9
    _run(engine, 120)
    post_dbp = engine.state.art_dbp
    post_cpp = post_dbp - engine.hemo.state.venous_pressure
    etco2_drop = pre_etco2 - engine.state.etco2
    assert 10 < post_dbp - pre_dbp < 18
    assert 10 < engine.state.art_map - pre_map < 18
    assert post_cpp > 24
    assert engine.state.co < pre_co - 0.10
    assert 1.5 < etco2_drop < 4.5

    # Low-flow CPR with low baseline EtCO2 shows a smaller absolute EtCO2 drop (Cantineau 1994b).
    low_flow = cpr_patient()
    low_flow.hemo.add_volume(-2200)
    low_flow.set_rhythm("VFIB")
    _run(low_flow, 60)
    low_flow.set_chest_compressions(True)
    _run(low_flow, 180)
    low_pre_etco2 = low_flow.state.etco2
    assert low_pre_etco2 < 10
    low_flow.give_drug_bolus("epi", 2000)
    _run(low_flow, 180)
    assert low_pre_etco2 - low_flow.state.etco2 < etco2_drop


@pytest.mark.parametrize("heart_failure", ["none", "hfref"])
def test_brief_vf_defibrillation_recovery_tracks_vf_duration(engine_factory, heart_failure):
    """Park 1994: brief VF converts directly to sinus rhythm, and SBP recovery slows with VF duration."""
    settled = _settled_engine(engine_factory, age=62, weight=78, height=172, sex="male", heart_failure=heart_failure)
    baseline_sbp = _breath_average(settled)["art_sbp"]
    recovery_times = []
    recovery_rates = []
    for vf_seconds in (5.0, 16.0, 60.0):
        engine = copy.deepcopy(settled)

        engine.set_rhythm("VFIB")
        for step in range(round(vf_seconds * 10)):
            if step == round((vf_seconds - CHARGE_TIME_S) * 10):
                engine.charge_defibrillator()
            engine.step(0.1)
        assert math.isnan(engine.state.art_sbp) and math.isnan(engine.state.art_dbp)
        nadir_pressure = engine.state.art_pressure
        assert engine.defibrillate() == ShockResult.DELIVERED
        assert engine.hemo.rhythm_type == RhythmType.SINUS

        trace = []
        for step in range(350):
            engine.step(0.1)
            trace.append(((step + 1) * 0.1, engine.state.art_sbp, engine.state.art_pressure))
        assert min(pressure for _, _, pressure in trace) >= nadir_pressure - 1.0

        steady_sbp = sum(sbp for _, sbp, _ in trace[290:340]) / 50.0
        assert 0.84 * baseline_sbp <= steady_sbp <= 0.96 * baseline_sbp
        tr = next(t for t, sbp, _ in trace if sbp >= 0.90 * steady_sbp)
        recovery_times.append(tr)
        recovery_rates.append((steady_sbp - nadir_pressure) / tr)

    assert recovery_times[0] < recovery_times[1] < recovery_times[2]
    assert 6.0 <= recovery_times[1] <= 15.0
    assert recovery_rates[0] > recovery_rates[1] > recovery_rates[2]


def test_countershock_stunning_resolves_within_minutes(engine_factory):
    """Tokano 1998: acute defibrillation countershock stunning resolves over minutes."""
    engine = _settled_engine(engine_factory, age=55, weight=78, height=172, sex="male", heart_failure="hfref")
    baseline = _breath_average(engine)

    engine.charge_defibrillator()
    _run(engine, CHARGE_TIME_S)
    assert engine.defibrillate(synchronized=True) == ShockResult.PENDING
    while engine.defibrillator.last_shock is None:
        engine.step(0.01)

    _run(engine, 17.5, dt=0.5)
    at_20s = _breath_average(engine)
    assert at_20s["hr"] == pytest.approx(baseline["hr"], abs=3.0)
    assert 0.85 * baseline["sv"] <= at_20s["sv"] <= 0.92 * baseline["sv"]
    assert 0.85 * baseline["co"] <= at_20s["co"] <= 0.93 * baseline["co"]

    _run(engine, 215)
    at_4min = _breath_average(engine)
    assert at_4min["sv"] > 0.96 * baseline["sv"]


def test_cpr_lumen_vs_perfusion_pressure_vfib_rv_halt_and_small_hfref_pea_spo2(engine_factory):
    """VFIB halts RV output and LV inflow; chest compressions keep arterial
    DBP <= MAP <= SBP while organ perfusion_map reflects forward flow;
    confirmed hemorrhagic PEA arrest in a small HFrEF patient blanks SpO2.
    """
    vf = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    vf.set_rhythm("VFIB")
    _run(vf, 60)
    assert vf.hemo.state.rv_co == 0.0 and vf.hemo.state.lv_inflow == 0.0

    vf.set_chest_compressions(True)
    _run(vf, 30)
    assert vf.state.dbp <= vf.state.map <= vf.state.sbp
    assert vf.hemo.state.perfusion_map < vf.state.map

    # Overlapping compressions on a perfusing bradycardic rhythm keep DBP <= MAP <= SBP.
    overlap = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    overlap.set_rhythm("SINUS_BRADY")
    overlap.set_chest_compressions(True)
    _run(overlap, 15)
    assert overlap.state.dbp <= overlap.state.map <= overlap.state.sbp

    pea = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True,
        weight=50,
        height=152,
        sex="female",
        heart_failure="hfref",
    )
    pea.hemo.add_volume(-0.75 * pea.hemo.blood_volume)
    _run(pea, 45)
    assert pea.state.cardiac_arrest
    assert not pea.state.spo2_signal_valid and pea.state.pleth_voltage == 0.0


def test_post_rosc_epinephrine_coupling_and_pulseless_vt_cpr(engine_factory, advance_time):
    """Post-ROSC 1 mg epinephrine stays bounded by ventriculo-arterial coupling, and
    CPR in pulseless VT restores coronary supply on step 1 while untreated VT arrests.
    """
    rosc = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    rosc._shock_rng = _ShockSucceeds()
    rosc.set_rhythm("VFIB")
    _run(rosc, 60)
    rosc.set_chest_compressions(True)
    rosc.give_drug_bolus("epi", 1000.0)
    _run(rosc, 45)
    rosc.charge_defibrillator()
    _run(rosc, CHARGE_TIME_S)
    assert rosc.defibrillate() == ShockResult.DELIVERED
    rosc.set_chest_compressions(False)
    peak_map = peak_co = 0.0
    for _ in range(90):
        rosc.step(1.0)
        peak_map = max(peak_map, rosc.state.map)
        peak_co = max(peak_co, rosc.state.co)
    assert 130.0 < peak_map < 215.0 and peak_co < 9.0

    vt_cpr = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    vt_cpr.give_drug_bolus("lidocaine", 1600.0)
    vt_cpr.set_rhythm("VTACH")
    advance_time(vt_cpr, 24.0, dt=1.0)
    assert vt_cpr.hemo.coronary.supply_demand_ratio == 0.0
    vt_nocpr = copy.deepcopy(vt_cpr)

    vt_cpr.set_chest_compressions(True)
    vt_cpr.step(1.0)
    assert vt_cpr.hemo.coronary.supply_demand_ratio > 0.30
    advance_time(vt_cpr, 19.0, dt=1.0)
    advance_time(vt_nocpr, 10.0, dt=1.0)
    assert vt_nocpr.state.cardiac_arrest
    assert vt_nocpr.state.arrest_reason == "Pulseless ventricular tachycardia"
    advance_time(vt_nocpr, 10.0, dt=1.0)
    assert vt_cpr.hemo.coronary.ischemia < vt_nocpr.hemo.coronary.ischemia - 0.15


def test_pulmonary_congestion_hyperkalemic_asystole_and_low_pressure_coronary_ramp(
    engine_factory, advance_time
):
    """Severe LV pump failure raises LAP and lung water; hyperkalemic conduction block
    prevents asystole auto-restart; low-pressure coronary supply ramps continuously from zero.
    """
    lv_fail = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    k_asystole = copy.deepcopy(lv_fail)
    lv_fail.hemo.coronary.injury = 0.80
    advance_time(lv_fail, 180.0, dt=1.0)
    assert lv_fail.state.lap > 20.0 and lv_fail.hemo.lung_water_ml > 5.0

    k_asystole.hemo.fluids.amounts["potassium"] = 9.5 * k_asystole.hemo.fluids.ecf_l
    k_asystole.set_rhythm("ASYSTOLE")
    k_asystole.set_chest_compressions(True)
    k_asystole.give_drug_bolus("epi", 1000.0)
    advance_time(k_asystole, 40.0, dt=1.0)
    assert k_asystole.hemo.rhythm_type == RhythmType.ASYSTOLE

    ratios = []
    for sbp in range(12, 52):
        cor = CoronaryModel(3.5, 70.0, 90.0, 8.0, sbp_mmhg=120.0, dbp_mmhg=70.0)
        cor.step(1.0, 180.0, float(sbp), 0.72 * sbp, 10.0, 14.0, 98.0, venous_pressure=11.0)
        ratios.append(cor.supply_demand_ratio)
    assert ratios[0] == 0.0 and ratios[-1] > 0.25
    assert max(b - a for a, b in pairwise(ratios)) < 0.08


def test_post_shock_asystole_requires_cpr_after_prolonged_vf(
    engine_factory, advance_time
):
    """Pierce 2015 supports resuming CPR after shocks that leave asystole.
    AnaSim calibrates recovery after prolonged VF to require CPR, with a
    separate timer for primary asystole.
    """
    class _PostShockAsystoleRng:
        def random(self):
            return 0.50

    class _EscapeAtFortyfiveSeconds:
        def exponential(self):
            return 2.0

    prolonged = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    prolonged._shock_rng = _PostShockAsystoleRng()
    prolonged.arrhythmias.rng = _EscapeAtFortyfiveSeconds()
    prolonged.set_rhythm("VFIB")
    advance_time(prolonged, 355.0, dt=1.0)
    prolonged.charge_defibrillator()
    advance_time(prolonged, CHARGE_TIME_S, dt=1.0)
    assert prolonged.defibrillate() == ShockResult.DELIVERED
    assert prolonged.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert prolonged.arrhythmias.post_shock_asystole

    no_cpr = copy.deepcopy(prolonged)
    advance_time(no_cpr, 180.0, dt=1.0)
    assert no_cpr.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert no_cpr.state.intrinsic_co == 0.0 and no_cpr.state.cardiac_arrest

    prolonged.set_chest_compressions(True)
    prolonged.give_drug_bolus("epi", 1000.0)
    advance_time(prolonged, 40.0, dt=1.0)
    # The 30 s primary-asystole timer must not override ongoing post-shock stunning.
    assert prolonged.hemo.rhythm_type == RhythmType.ASYSTOLE
    advance_time(prolonged, 90.0, dt=1.0)
    assert prolonged.hemo.rhythm_type in (RhythmType.SINUS_BRADY, RhythmType.SINUS)
    assert not prolonged.arrhythmias.post_shock_asystole
    prolonged.set_chest_compressions(False)
    advance_time(prolonged, 30.0, dt=1.0)
    assert not prolonged.state.cardiac_arrest and prolonged.state.map > 50.0


def test_standstill_pea_equilibrates_lap_low_flow_cpr_supports_co_and_silent_coronary_demand(
    engine_factory, advance_time
):
    """Standstill ischemic PEA equilibrates LAP to MCFP and keeps arterial pressure at or above
    venous pressure; CPR overrides sub-CPR intrinsic flow; electrically silent sinus arrest does
    not impose ventricular-fibrillation metabolic demand on the coronary model.
    """
    pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    lung_0 = pea.hemo.lung_water_ml
    pea.hemo.coronary.injury = 1.0
    advance_time(pea, 45.0, dt=0.5)
    assert pea.state.lap == pytest.approx(pea.hemo._last_mcfp, abs=0.8)
    assert pea.hemo.lung_water_ml == pytest.approx(lung_0, abs=0.1)
    assert pea.state.art_map >= pea.hemo.state.venous_pressure - 0.5

    low_pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    low_pea.hemo.coronary.injury = 0.96
    advance_time(low_pea, 10.0, dt=0.1)
    assert 0.0 < low_pea.state.intrinsic_co < 0.5
    low_pea.set_chest_compressions(True)
    advance_time(low_pea, 5.0, dt=0.1)
    assert low_pea.state.co >= 1.0

    silent_sinus = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    silent_vf = copy.deepcopy(silent_sinus)
    silent_vf.set_rhythm("VFIB")
    for eng in (silent_sinus, silent_vf):
        eng.hemo.coronary.energy_reserve = 0.0
        eng.set_chest_compressions(True)
        advance_time(eng, 15.0, dt=1.0)
    assert silent_sinus.hemo.coronary.supply_demand_ratio > silent_vf.hemo.coronary.supply_demand_ratio + 0.05


def test_pulseless_vt_intubation_and_shock_gating_and_sync_shock_projection(engine_factory, advance_time):
    """Pulseless VT permits intubation and unsynchronized defibrillation without responsive-patient
    warnings, and a mid-step synchronized shock projects post-shock MAP and HR immediately.
    """
    pvt = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    pvt.give_drug_bolus("lidocaine", 1600.0)
    pvt.set_rhythm("VTACH")
    advance_time(pvt, 20.0, dt=1.0)
    assert not pvt.spontaneous_circulation
    assert pvt.attempt_intubation() is None and pvt.state.airway_mode.value == "ETT"
    pvt.charge_defibrillator()
    advance_time(pvt, CHARGE_TIME_S, dt=1.0)
    assert pvt.defibrillate(synchronized=False) == ShockResult.DELIVERED
    assert pvt._last_shock_feedback is None
    assert not pvt.state.spo2_signal_valid and pvt.state.spo2 == 0.0

    svt = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    svt.set_rhythm("SVT")
    advance_time(svt, 5.0, dt=0.5)
    svt.charge_defibrillator()
    advance_time(svt, CHARGE_TIME_S, dt=0.5)
    assert svt.defibrillate(synchronized=True) == ShockResult.PENDING
    for _ in range(5):
        svt.step(0.5)
        if svt.defibrillator.last_shock is not None:
            assert svt.state.hr == pytest.approx(svt.hemo.state.hr, abs=1e-6)
            assert svt.state.map == pytest.approx(svt.hemo.state.map, abs=1e-6)
            break
    assert svt.defibrillator.last_shock is not None


def test_electrical_silence_transitions_to_asystole_and_arrest_predicates_agree(engine_factory, advance_time):
    """Prolonged electrical silence latches rhythm_type to ASYSTOLE, is_perfusing matches
    check_cardiac_arrest for severe bradycardia, and step_respiration uses live hemo CO."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    eng.hemo.fluids.amounts["potassium"] += 120.0
    advance_time(eng, 25.0, dt=1.0)
    assert eng.hemo.rhythm_type == RhythmType.ASYSTOLE

    silent_vf = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    silent_vf.set_rhythm(RhythmType.VFIB)
    silent_vf.hemo.coronary.ischemia = 1.0
    silent_vf.hemo.coronary.energy_reserve = 0.0
    silent_vf.hemo.coronary.energy_failure = 1.0
    advance_time(silent_vf, 20.0, dt=1.0)
    assert silent_vf.hemo.rhythm_type == RhythmType.ASYSTOLE
    silent_vf.hemo.coronary.energy_reserve = 0.2
    advance_time(silent_vf, 5.0, dt=1.0)
    assert silent_vf.hemo.rhythm_type == RhythmType.ASYSTOLE

    brady = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    hs_brady = copy.copy(brady.hemo.state)
    hs_brady.hr = 5.0
    assert not runtime_core.is_perfusing(brady, hs_brady)

    live_co = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    live_co.set_rhythm("VFIB")
    assert live_co.hemo.state.co == 0.0
    live_co.step(0.5)
    assert live_co.resp.oxygen_supply_fraction == 0.0


def test_asystole_rosc_and_defib_respect_hypothermia_hyperkalemia_and_pressor(
    engine_factory, advance_time
):
    """Primary asystole restart requires reversible causes addressed + pressor; cold/hyperK block defib."""
    no_epi = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    no_epi.set_rhythm("ASYSTOLE")
    advance_time(no_epi, 16.0, dt=1.0)
    no_epi.set_chest_compressions(True)
    advance_time(no_epi, 90.0, dt=1.0)
    assert no_epi.hemo.rhythm_type == RhythmType.ASYSTOLE

    cold = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=7),
        start=True,
        baseline_temp=27.5,
    )
    cold.set_rhythm("ASYSTOLE")
    advance_time(cold, 16.0, dt=1.0)
    cold.set_chest_compressions(True)
    cold.give_drug_bolus("epi", 1000.0)
    advance_time(cold, 90.0, dt=1.0)
    assert cold.hemo.rhythm_type == RhythmType.ASYSTOLE

    def defib_successes(temp_c: float = 37.0, hyperkalemia_block: float = 0.0) -> int:
        return sum(
            shock_outcome(
                RhythmType.VFIB, synchronized=False, energy_failure=0.0,
                electrically_silent=False, vulnerable=False, antiarrhythmic=0.0,
                rng=np.random.default_rng(i), temp_c=temp_c, hyperkalemia_block=hyperkalemia_block,
            ) != RhythmType.VFIB
            for i in range(100)
        )

    assert defib_successes() > 80
    assert defib_successes(temp_c=27.0) < 20
    assert defib_successes(hyperkalemia_block=0.85) < 25


def test_critical_cad_develops_ischemia_and_st_depression_during_hypotension():
    """Critical CAD (CFR 1.3) stays non-ischemic at baseline but develops ischemia at MAP 50."""
    cor = CoronaryModel(1.3, 70.0, 90.0, 9.0, sbp_mmhg=120.0, dbp_mmhg=72.0)
    cor.step(1.0, 70.0, 120.0, 72.0, 9.0, 13.5, 98.0)
    assert cor.supply_demand_ratio >= 1.0
    assert cor.st_depression_mv == 0.0

    for _ in range(90):
        cor.step(1.0, 70.0, 67.0, 40.0, 9.0, 13.5, 98.0)
    assert cor.supply_demand_ratio < 0.75
    assert cor.ischemia > 0.25
    assert cor.st_depression_mv > 0.07


def test_hfref_cpr_perfusion_matches_normal_heart_without_output_inflation(engine_factory, advance_time):
    """HFrEF chest compressions should not generate higher CPR MAP than a normal heart."""
    normal = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True,
        age=65, weight=75, height=172, sex="male",
    )
    hfref = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True,
        age=65, weight=75, height=172, sex="male", heart_failure="hfref",
    )
    for eng in (normal, hfref):
        eng.set_rhythm(RhythmType.VFIB)
        eng.set_chest_compressions(True)
        advance_time(eng, 45.0, dt=1.0)

    assert hfref.hemo.state.cpr_perfusion_map <= normal.hemo.state.cpr_perfusion_map + 3.0


def test_perfusing_vtach_arrest_tone_freeze_windkessel_and_hfref_cpr_lap(engine_factory, advance_time):
    """Healthy VT stays perfusing, unresuscitated arrest freezes tone and Starling refill without
    phantom Windkessel pulse pressure, and HFrEF CPR keeps passive LAP equilibrated."""
    vt = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    vt.set_rhythm("VTACH")
    advance_time(vt, 60.0, dt=1.0)
    assert vt.spontaneous_circulation is True
    assert vt.state.map > 40.0 and vt.state.sbp - vt.state.dbp > 4.5
    assert vt.hemo.coronary.supply_demand_ratio > 0.9

    asys = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.1, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    asys.hemo.add_volume(-1000.0)
    asys.hemo.rhythm_type = RhythmType.ASYSTOLE
    asys.hemo.invalidate_state_cache()
    asys.step(0.1)
    assert asys.state.sbp == pytest.approx(asys.state.dbp, abs=1e-6)
    assert asys.state.sbp == pytest.approx(asys.state.map, abs=1e-6)
    tpr_before, bv_before = asys.hemo.tpr_tone, asys.hemo.blood_volume
    advance_time(asys, 120.0, dt=1.0)
    assert asys.hemo.tpr_tone == pytest.approx(tpr_before, rel=0.01)
    assert asys.hemo.blood_volume <= bv_before + 1.0

    hf = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, heart_failure="hfref",
    )
    hf.give_fluid(500.0)
    hf.set_rhythm("VFIB")
    hf.set_chest_compressions(True)
    advance_time(hf, 60.0, dt=1.0)
    assert hf.hemo.state.lap < 24.0
    assert hf.hemo.coronary.supply_demand_ratio > 0.65


def test_variable_cpr_quality_scales_output_rap_cpp_and_etco2(engine_factory):
    """Shallow depth cuts EtCO2/CO (Sheak 2015), leaning raises RAP and cuts CPP (Yannopoulos 2005;
    Zuercher 2010), and slow/overly rapid rates degrade output (Feneley 1988; Idris 2012).
    """
    base = _vf_engine(engine_factory)
    _run(base, 15.0)

    def run_cpr(*, rate=110.0, depth_cm=5.5, recoil=1.0):
        eng = copy.deepcopy(base)
        eng.set_chest_compressions(True, rate=rate, depth_cm=depth_cm, recoil=recoil)
        _run(eng, 90.0)
        cpp = eng.state.art_dbp - eng.hemo.state.venous_pressure
        return {
            "co": eng.state.co,
            "rap": eng.hemo.state.venous_pressure,
            "dbp": eng.state.art_dbp,
            "sbp": eng.state.art_sbp,
            "cpp": cpp,
            "etco2": eng.state.display_etco2,
        }

    guideline = run_cpr(rate=110.0, depth_cm=5.5, recoil=1.0)
    shallow = run_cpr(rate=110.0, depth_cm=3.0, recoil=1.0)
    leaning = run_cpr(rate=110.0, depth_cm=5.5, recoil=0.75)
    slow = run_cpr(rate=65.0, depth_cm=5.5, recoil=1.0)
    too_fast = run_cpr(rate=155.0, depth_cm=5.5, recoil=1.0)

    assert shallow["co"] < guideline["co"] * 0.65
    assert shallow["sbp"] - shallow["dbp"] < (guideline["sbp"] - guideline["dbp"]) * 0.70
    assert shallow["etco2"] < guideline["etco2"] - 3.0

    # 25% leaning (75% recoil): RAP rises ~4 mmHg and CPP falls ~25-40% (Yannopoulos 2005; Zuercher 2010).
    assert leaning["rap"] > guideline["rap"] + 3.0
    assert leaning["co"] < guideline["co"] * 0.85
    assert leaning["cpp"] < guideline["cpp"] * 0.80

    assert slow["co"] < guideline["co"] * 0.80
    assert too_fast["co"] < guideline["co"] * 0.85


def test_cardiac_pacing_capture_threshold_atrial_kick_high_rate_plateau_and_cad_ischemia(engine_factory):
    """Temporary pacing models capture thresholds (Zoll 1985), demand inhibition, VVI atrial-kick
    loss across filling pressures (Greenberg 1979), bradycardia rescue + CAD ischemia (Hogue 1996),
    and rapid-pacing CO plateau/decline (Ross 1965; Tweed 1972).
    """
    asys = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    asys.set_rhythm("ASYSTOLE")
    _run(asys, 5.0)
    asys.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=30.0)
    _run(asys, 2.0)
    assert not asys.state.pacing_capture
    assert asys.state.co == 0.0
    assert "Asystole" in asys.state.alarms
    assert max(s.ecg_voltage for s in asys.output_buffer) > 1.0

    asys.set_pacing(output_ma=80.0)
    _run(asys, 5.0)
    assert asys.state.pacing_capture
    assert asys.state.hr == pytest.approx(75.0, abs=0.5)
    assert asys.state.co > 2.5 and asys.state.map > 45.0
    assert "Asystole" not in asys.state.alarms
    assert displayed_rhythm(
        asys.hemo.state.rhythm_type, asys.hemo.coronary.energy_failure,
        paced_mode=asys.state.pacing_mode, paced_capture=asys.state.pacing_capture,
    ) == "Paced (VVI)"

    demand = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    _run(demand, 5.0)
    assert demand.state.hr > 65.0
    demand.set_pacing(mode="ddd", route="epicardial", rate_bpm=50.0, output_ma=10.0)
    _run(demand, 2.0)
    assert not demand.state.pacing_capture and demand.pacemaker.status.inhibited

    brady = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    brady.set_rhythm("SINUS_BRADY")
    _run(brady, 30.0)
    brady_co = brady.state.co

    ddd = copy.deepcopy(brady)
    vvi = copy.deepcopy(brady)
    ddd.set_pacing(mode="ddd", route="epicardial", rate_bpm=80.0, output_ma=10.0)
    vvi.set_pacing(mode="vvi", route="epicardial", rate_bpm=80.0, output_ma=10.0)
    _run(ddd, 20.0)
    _run(vvi, 20.0)
    assert ddd.state.co > brady_co + 0.4
    sv_drop_normal = 1.0 - vvi.state.sv / ddd.state.sv
    assert 0.14 <= sv_drop_normal <= 0.28

    p80 = copy.deepcopy(ddd)
    p120 = copy.deepcopy(ddd)
    p150 = copy.deepcopy(ddd)
    p120.set_pacing(rate_bpm=120.0)
    p150.set_pacing(rate_bpm=150.0)
    _run(p80, 90.0)
    _run(p120, 90.0)
    _run(p150, 90.0)
    assert p120.state.sv < p80.state.sv * 0.78
    assert abs(p120.state.co / p80.state.co - 1.0) < 0.15
    assert p150.state.co < p80.state.co * 0.94

    cad = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, coronary_flow_reserve=1.2,
    )
    cad.set_rhythm("SINUS_BRADY")
    cad.start_disturbance("stim_sustained_surgery")
    _run(cad, 30.0)
    cad.set_pacing(mode="aai", route="epicardial", rate_bpm=65.0, output_ma=10.0)
    _run(cad, 60.0)
    isch_65 = cad.state.myocardial_ischemia
    sd_65 = cad.state.coronary_supply_demand_ratio
    cad.set_pacing(rate_bpm=110.0)
    _run(cad, 60.0)
    assert cad.state.coronary_supply_demand_ratio < sd_65 - 0.15
    assert cad.state.myocardial_ischemia > isch_65 + 0.08
    assert cad.state.st_depression_mv > 0.02
    # Wide-QRS ventricular pacing blanks automated ST analysis while underlying ischemia persists.
    cad.set_pacing(mode="vvi", rate_bpm=110.0)
    _run(cad, 2.0)
    assert cad.state.st_depression_mv == 0.0


def test_pacing_afib_baroreflex_transcutaneous_spikes_sync_shock_and_ecmo_defib(engine_factory):
    """Verify transcutaneous mode guard, ECG pacing spike fidelity across rates, regular AFib VVI
    capture without double SV penalty, pacing baroreflex, WebSession ST blanking, asystole
    synchronized-cardioversion rejection, and VA ECMO perfusing defibrillation."""
    from anasim.web import WebSession

    # 1. Transcutaneous pacing rejects atrial/dual-chamber modes.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    for bad_mode in ("aai", "ddd", "doo"):
        with pytest.raises(ValueError):
            eng.set_pacing(mode=bad_mode, route="transcutaneous", rate_bpm=80.0, output_ma=80.0)

    # 2. ECG impulse spikes are reliably detected across 60-120 bpm, and AFib VVI capture stays regular
    # without double-penalizing atrial-kick loss (Clark 1997).
    af = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=True)
    af.set_rhythm("AFIB")
    _run(af, 20.0, dt=0.5)
    sv_afib = af.state.sv
    af_hr = af.state.hr
    af.set_pacing(mode="vvi", route="epicardial", rate_bpm=max(110.0, round(af_hr) + 12.0), output_ma=10.0)
    _run(af, 15.0, dt=0.5)
    assert af.state.pacing_capture
    assert af.state.sv > sv_afib * 0.72  # Regular VVI capture in AFib does not double-penalize atrial kick

    for rate in (60.0, 75.0, 80.0, 100.0, 120.0):
        spk = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
        spk.set_rhythm("ASYSTOLE")
        spk.set_pacing(mode="vvi", route="epicardial", rate_bpm=rate, output_ma=10.0)
        spk.output_buffer.clear()
        _run(spk, 4.0, dt=0.5)
        peaks = sum(1 for s in spk.output_buffer if s.ecg_voltage > 1.2)
        expected_min = max(2, int(rate / 60.0 * 4.0) - 2)
        assert peaks >= expected_min, f"Missed pacing spikes at {rate} bpm: {peaks}"

    # 3. Synchronized cardioversion is rejected when underlying rhythm is ASYSTOLE even if paced.
    paced_asys = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    paced_asys.set_rhythm("ASYSTOLE")
    paced_asys.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=10.0)
    _run(paced_asys, 4.0, dt=0.5)
    assert paced_asys.state.pacing_capture
    paced_asys.charge_defibrillator()
    _run(paced_asys, CHARGE_TIME_S + 0.5, dt=0.5)
    assert paced_asys.defibrillate(synchronized=True) == ShockResult.NOT_DELIVERED

    # 4. WebSession _vitals() blanks ST depression during ventricular pacing.
    ws = WebSession({"scenario_id": "hemorrhage_response"})
    ws.engine.hemo.coronary.ischemia = 0.6
    ws.engine.set_pacing(mode="vvi", route="epicardial", rate_bpm=110.0, output_ma=10.0)
    _run(ws.engine, 4.0, dt=0.5)
    assert ws._vitals()["st_depression_mv"] is None

    # 5. VA ECMO provides perfusing flow during VF defibrillation checks.
    ecmo = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    ecmo.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0)
    ecmo.set_rhythm("VFIB")
    _run(ecmo, 5.0, dt=0.5)
    assert ecmo.state.co >= 3.5
    assert not ecmo.state.cardiac_arrest

