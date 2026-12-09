import copy
import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from anasim.core import runtime as runtime_core
from anasim.core.enums import RhythmType
from anasim.core.projection import step_coronary_from_state
from anasim.core.state import SimulationConfig
from anasim.monitors.ecg import displayed_rhythm
from anasim.physiology.coronary import CoronaryModel
from anasim.physiology.pacing import CardiacPacemaker
from anasim.physiology.resuscitation import (
    CHARGE_TIME_S,
    ShockResult,
    compression_pressures,
    compression_quality_factors,
)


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
    assert engine.state.ph <= 7.45 and engine.lactate.concentration >= 1.5
    assert engine.state.lactate == pytest.approx(engine.lactate.arterial_concentration)
    while not engine.irreversible_arrest and engine.state.time < 900:
        engine.step(1.0)
    assert engine.state.arrest_reason == RhythmType.ASYSTOLE.value
    # About 11 minutes without circulation, beyond the metabolic phase of arrest.
    assert 600 < engine.state.time < 780


class _NoRecurrence:
    """Isolate myocardial recovery from the separately tested rhythm hazards."""

    def exponential(self):
        return float("inf")


def _vf_engine(engine_factory, shock_rng):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine._shock_rng = shock_rng
    engine.arrhythmias.rng = _NoRecurrence()
    engine.set_rhythm("VFIB")
    return engine


def _run(engine, seconds, dt=1.0, *, monitors: bool = True):
    steps = int(seconds / dt)
    for _ in range(steps):
        if monitors:
            engine.step(dt)
        elif dt > 0 and engine.running:
            runtime_core.step_simulation(engine, dt, update_monitors=False)
            engine.state.time = round(engine.state.time + dt, 9)
    rem = seconds - steps * dt
    if rem > 1e-9:
        if monitors:
            engine.step(rem)
        elif engine.running:
            runtime_core.step_simulation(engine, rem, update_monitors=False)
            engine.state.time = round(engine.state.time + rem, 9)


@pytest.mark.clinical
def test_shock_alone_recovers_circulation_and_consciousness_only_early(engine_factory, shock_succeeds):
    """Weisfeldt and Becker 2002: in the first ~4 minutes of VF, defibrillation alone usually restores circulation."""
    prefix = _vf_engine(engine_factory, shock_succeeds)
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


def test_compressions_perfuse_the_heart_so_a_shock_restores_circulation(engine_factory, shock_succeeds):
    engine = _vf_engine(engine_factory, shock_succeeds)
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


def test_compressions_make_fine_vf_coarse_before_a_late_shock(engine_factory, shock_succeeds):
    engine = _vf_engine(engine_factory, shock_succeeds)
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
    for drug, dose in (("epi", 1000), ("roc", 70), ("propofol", 140), ("amiodarone", 300.0)):
        engine.give_drug_bolus(drug, dose)
    epinephrine = engine.pk["epi"]
    dose = epinephrine.v1 * epinephrine.state.c1
    for _ in range(round(120 / dt)):
        engine.step(dt)
    assert engine.state.co == 0
    assert epinephrine.v1 * epinephrine.state.c1 == pytest.approx(dose)
    assert engine.state.epi_ce == engine.state.roc_ce == engine.tof_pd.ce_central == 0
    assert engine.state.amiodarone_ce == 0
    assert engine.hemo.ce_prop_cv == 0
    assert engine.state.tof == 100

    engine.set_chest_compressions(True)
    for _ in range(round(120 / dt)):
        engine.step(dt)
    assert engine.state.epi_ce > 10
    assert engine.state.roc_ce > 1 and engine.tof_pd.ce_central > 1
    assert engine.state.amiodarone_ce > 1.0 and math.isfinite(engine.state.amiodarone_ce)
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


@pytest.mark.parametrize(
    "cause",
    ["no_compressions", "empty_heart", "irreversible_injury", "hyperkalemia", "no_epi", "hypothermia"],
)
def test_primary_asystole_needs_perfusion_and_viable_myocardium(engine_factory, cause):
    patient_kw = {"baseline_temp": 27.5} if cause == "hypothermia" else {}
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=7), start=True, **patient_kw,
    )
    engine.set_rhythm("ASYSTOLE")
    if cause == "empty_heart":
        engine.hemo.add_volume(-engine.hemo.blood_volume)
    elif cause == "irreversible_injury":
        engine.hemo.coronary.injury = 1.0
    elif cause == "hyperkalemia":
        engine.hemo.fluids.amounts["potassium"] = 10.5 * engine.hemo.fluids.ecf_l
    _run(engine, 16)
    engine.set_chest_compressions(cause != "no_compressions")
    if cause != "no_epi":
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


def _breath_average(engine, seconds: float = 5.0) -> dict[str, float]:
    steps = round(seconds / 0.1)
    totals = {"hr": 0.0, "sv": 0.0, "co": 0.0, "art_sbp": 0.0}
    for _ in range(steps):
        engine.step(0.1)
        state = engine.state
        for key in totals:
            totals[key] += getattr(state, key)
    return {key: value / steps for key, value in totals.items()}


def _settled_engine(engine_factory, shock_rng, **patient_kwargs):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True, **patient_kwargs)
    engine._shock_rng = shock_rng
    engine.arrhythmias.rng = _NoRecurrence()
    _run(engine, 55, dt=1.0)
    _run(engine, 5, dt=0.1)
    return engine


@pytest.mark.clinical
def test_cpr_epinephrine_raises_perfusion_pressure_and_lowers_etco2(engine_factory):
    """IV epinephrine raises CPR arterial DBP and CPP (canine Michael 1984; Kim 2025) while higher afterload lowers forward flow and EtCO2 (Cantineau 1994b)."""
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


@pytest.mark.clinical
@pytest.mark.parametrize("heart_failure", ["none", "hfref"])
def test_brief_vf_defibrillation_recovery_tracks_vf_duration(engine_factory, heart_failure, shock_succeeds):
    """Park 1994: brief VF converts directly to sinus rhythm, and SBP recovery slows with VF duration."""
    settled = _settled_engine(
        engine_factory, shock_succeeds, age=62, weight=78, height=172, sex="male", heart_failure=heart_failure,
    )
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


@pytest.mark.clinical
def test_countershock_stunning_resolves_within_minutes(engine_factory, shock_succeeds):
    """Tokano 1998: acute defibrillation countershock stunning resolves over minutes."""
    engine = _settled_engine(engine_factory, shock_succeeds, age=55, weight=78, height=172, sex="male", heart_failure="hfref")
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


def test_post_rosc_epinephrine_coupling_and_pulseless_vt_cpr(engine_factory, advance_time, shock_succeeds):
    """Post-ROSC 1 mg epinephrine stays bounded by ventriculo-arterial coupling, and
    CPR in pulseless VT restores coronary supply on step 1 while untreated VT arrests.
    """
    rosc = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    rosc._shock_rng = shock_succeeds
    rosc.set_rhythm("VFIB")
    _run(rosc, 60, monitors=False)
    rosc.set_chest_compressions(True)
    rosc.give_drug_bolus("epi", 1000.0)
    _run(rosc, 45, monitors=False)
    rosc.charge_defibrillator()
    _run(rosc, CHARGE_TIME_S, monitors=False)
    assert rosc.defibrillate() == ShockResult.DELIVERED
    rosc.set_chest_compressions(False)
    peak_map = peak_co = 0.0
    for _ in range(90):
        advance_time(rosc, 1.0, dt=1.0, monitors=False)
        peak_map = max(peak_map, rosc.state.map)
        peak_co = max(peak_co, rosc.state.co)
    assert 130.0 < peak_map < 215.0 and peak_co < 9.0

    vt_cpr = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    vt_cpr.give_drug_bolus("lidocaine", 1600.0)
    vt_cpr.set_rhythm("VTACH")
    advance_time(vt_cpr, 24.0, dt=1.0, monitors=False)
    assert vt_cpr.hemo.coronary.supply_demand_ratio == 0.0
    vt_nocpr = copy.deepcopy(vt_cpr)

    vt_cpr.set_chest_compressions(True)
    advance_time(vt_cpr, 1.0, dt=1.0, monitors=False)
    assert vt_cpr.hemo.coronary.supply_demand_ratio > 0.30
    advance_time(vt_cpr, 19.0, dt=1.0, monitors=False)
    advance_time(vt_nocpr, 12.0, dt=1.0, monitors=False)
    assert vt_nocpr.state.cardiac_arrest
    assert vt_nocpr.state.arrest_reason == "Pulseless ventricular tachycardia"
    advance_time(vt_nocpr, 8.0, dt=1.0, monitors=False)
    assert vt_cpr.hemo.coronary.ischemia < vt_nocpr.hemo.coronary.ischemia - 0.15


def test_pulmonary_congestion_and_low_pressure_coronary_ramp(engine_factory, advance_time):
    """Severe LV pump failure raises LAP and lung water; low-pressure coronary supply
    ramps continuously from zero."""
    lv_fail = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    lv_fail.hemo.coronary.injury = 0.80
    advance_time(lv_fail, 180.0, dt=1.0)
    assert lv_fail.state.lap > 20.0 and lv_fail.hemo.lung_water_ml > 5.0

    ratios = []
    for sbp in range(12, 52):
        cor = CoronaryModel(3.5, 70.0, 90.0, 8.0, sbp_mmhg=120.0, dbp_mmhg=70.0)
        cor.step(1.0, 180.0, float(sbp), 0.72 * sbp, 10.0, 14.0, 98.0, venous_pressure=11.0)
        ratios.append(cor.supply_demand_ratio)
    assert ratios[0] == 0.0 and ratios[-1] > 0.25
    assert max(b - a for a, b in pairwise(ratios)) < 0.08


@pytest.mark.clinical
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


def test_pulseless_vt_intubation_and_shock_gating(engine_factory, advance_time):
    """Pulseless VT permits intubation and unsynchronized defibrillation without
    responsive-patient warnings."""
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
    phantom Windkessel pulse pressure (settling SBP to venous pressure), and HFrEF CPR keeps
    passive LAP equilibrated."""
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
    asys.set_rhythm("ASYSTOLE")
    assert asys.state.dbp <= asys.state.map <= asys.state.sbp
    assert asys.state.sbp == pytest.approx(asys.hemo.state.venous_pressure)

    asys.hemo.add_volume(-1000.0)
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


@pytest.mark.clinical
def test_variable_cpr_quality_scales_output_rap_cpp_and_etco2(engine_factory, shock_succeeds):
    """Shallow depth cuts EtCO2/CO (Sheak 2015), leaning raises RAP and cuts CPP (porcine
    Yannopoulos 2005; Zuercher 2010), and slow/overly rapid rates degrade output (canine Feneley 1988; Meaney 2013).
    """
    base = _vf_engine(engine_factory, shock_succeeds)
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

    # 25% leaning (75% recoil): RAP rises ~4 mmHg and CPP falls ~25-40% (porcine Yannopoulos 2005; Zuercher 2010).
    assert leaning["rap"] > guideline["rap"] + 3.0
    assert leaning["co"] < guideline["co"] * 0.85
    assert leaning["cpp"] < guideline["cpp"] * 0.80

    assert slow["co"] < guideline["co"] * 0.80
    assert too_fast["co"] < guideline["co"] * 0.85


def test_cpr_leaning_monotonicity_across_recoil():
    """CPR forward output and coronary perfusion pressure increase monotonically across recoil [0, 1]."""
    prev_co = -math.inf
    prev_cpp = -math.inf
    for rec in (0.0, 0.25, 0.5, 0.75, 1.0):
        co_f, filling_f, _ = compression_quality_factors(110.0, 5.5, rec)
        leaning_rap = (1.0 - rec) * 14.0
        sbp, dbp = compression_pressures(
            28.0 * co_f, 10.0 + leaning_rap, filling_factor=filling_f, leaning_rap=leaning_rap,
        )
        cpp = dbp - (10.0 + leaning_rap)
        assert sbp >= dbp
        assert co_f >= prev_co - 1e-9
        assert cpp >= prev_cpp - 1e-9
        prev_co, prev_cpp = co_f, cpp


@pytest.mark.clinical
def test_cpr_ventilation_vcv_and_pcv_mechanics(engine_factory, advance_time):
    """Coupled CPR mechanics reproduce mode-specific Ppeak/VT responses under PCV and VCV
    (bench manikin Neumamm 2021; human cadaver Orlob 2021)."""
    base_pcv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7), start=True)
    base_pcv.set_rhythm("ASYSTOLE")
    base_pcv.set_vent_settings(mode="PCV", rr=10, vt=0.60, peep=0.0, ie="1:5", p_insp=16.0, p_max=100.0)
    advance_time(base_pcv, 30.0, dt=0.2)
    pcv_ppeak_0, pcv_vt_0 = base_pcv.state.paw_peak, base_pcv.state.vt
    cpr_pcv = copy.deepcopy(base_pcv)
    cpr_pcv.set_chest_compressions(True)
    advance_time(cpr_pcv, 30.0, dt=0.2)
    assert cpr_pcv.state.paw_peak > pcv_ppeak_0 + 10.0
    assert cpr_pcv.state.vt < 0.90 * pcv_vt_0

    vcv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7), start=True)
    vcv.set_rhythm("ASYSTOLE")
    vcv.set_vent_settings(mode="VCV", rr=12, vt=0.50, peep=5.0, ie="1:2", p_max=40.0)
    vcv.set_chest_compressions(True)
    advance_time(vcv, 30.0, dt=0.2)
    assert vcv.vent.pressure_limited
    vcv.set_vent_settings(mode="VCV", rr=12, vt=0.50, peep=5.0, ie="1:2", p_max=60.0)
    advance_time(vcv, 20.0, dt=0.2)
    assert not vcv.vent.pressure_limited
    assert 450.0 < vcv.state.vt < 560.0


@pytest.mark.clinical
def test_cpr_peep_airway_closure_obesity_and_thoracic_distension(engine_factory, advance_time):
    """PEEP-dependent airway closure, obesity closing pressure, and thoracic distension
    recoil timing during CPR (Grieco 2019; Lesimple 2022)."""
    def cpr_exp_metrics(peep: float, vt: float = 0.50, bronch: float = 0.0, **patient_kw):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7),
            start=True,
            **patient_kw,
        )
        if bronch > 0.0:
            eng.set_bronchospasm(bronch)
        eng.set_rhythm("ASYSTOLE")
        eng.set_vent_settings(mode="VCV", rr=10, vt=vt, peep=peep, ie="1:5", p_max=65.0)
        eng.set_chest_compressions(True)
        advance_time(eng, 40.0, dt=0.2)
        eng.output_buffer.clear()
        advance_time(eng, 6.0, dt=0.2)
        buf = list(eng.output_buffer)
        i_vmax = max(range(len(buf)), key=lambda i: buf[i].volume)
        late = [buf[(i_vmax + k) % len(buf)] for k in range(250, 450)]
        exp_dpaw = max(x.paw for x in late) - peep
        co2s = [buf[(i_vmax + k) % len(buf)].capno_co2 for k in range(30, 480)]
        pks = [
            co2s[i] for i in range(1, len(co2s) - 1)
            if co2s[i] >= co2s[i - 1] and co2s[i] > co2s[i + 1] and co2s[i] > 2.0
        ]
        trs = [
            co2s[i] for i in range(1, len(co2s) - 1)
            if co2s[i] <= co2s[i - 1] and co2s[i] < co2s[i + 1] and co2s[i] > 0.3
        ]
        aois = [(p - t) / p for p, t in zip(pks, trs, strict=False) if p > 2.0]
        aoi = sum(aois) / len(aois) if aois else 0.0
        # Time from peak lung inflation until expiratory flow first turns positive (recoil).
        t_pos = next(
            (k * 0.01 for k in range(10, 480) if buf[(i_vmax + k) % len(buf)].flow > 0.5),
            5.0,
        )
        return exp_dpaw, aoi, eng.state.display_etco2, eng.state.etco2, t_pos

    dpaw_0, aoi_0, disp_0, et_0, _ = cpr_exp_metrics(0.0)
    dpaw_5, aoi_5, disp_5, et_5, _ = cpr_exp_metrics(5.0)
    dpaw_10, aoi_10, disp_10, et_10, _ = cpr_exp_metrics(10.0)
    assert dpaw_0 < dpaw_5 < dpaw_10
    assert aoi_0 < aoi_5
    assert aoi_10 > aoi_0 + 0.15
    for disp, true_et in ((disp_0, et_0), (disp_5, et_5), (disp_10, et_10)):
        assert disp == pytest.approx(true_et, abs=3.5)

    # Obesity raises airway closing pressure, causing closure at PEEP 5 that opens at PEEP 10.
    dpaw_ob5, aoi_ob5, _, _, _ = cpr_exp_metrics(5.0, weight=110, height=170)
    dpaw_ob10, aoi_ob10, _, _, _ = cpr_exp_metrics(10.0, weight=110, height=170)
    assert dpaw_ob5 < dpaw_5 - 2.0
    assert dpaw_ob10 > dpaw_ob5 + 3.0 and aoi_ob10 > aoi_ob5 + 0.15

    # Thoracic distension (larger VT or longer RC time constant) delays recoil oscillations.
    _, _, _, _, t_pos_small = cpr_exp_metrics(5.0, vt=0.35)
    _, _, _, _, t_pos_large = cpr_exp_metrics(5.0, vt=0.85)
    _, _, _, _, t_pos_slow = cpr_exp_metrics(5.0, vt=0.65, bronch=0.45)
    assert t_pos_large > t_pos_small + 0.35
    assert t_pos_slow > t_pos_large + 0.8


def test_cpr_psv_recoil_auto_triggering(engine_factory, advance_time):
    """PSV chest-recoil auto-triggering stops when flow trigger is raised above recoil flow."""
    psv_low = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7), start=True)
    psv_low.set_rhythm("ASYSTOLE")
    psv_low.set_vent_settings(mode="PSV", rr=10, vt=0.50, ie="1:2", p_support=8.0, p_insp=15.0, peep=5.0, trigger=3.0)
    psv_low.set_chest_compressions(True)
    advance_time(psv_low, 30.0, dt=0.2)
    assert psv_low.state.rr > 40.0

    psv_high = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7), start=True)
    psv_high.set_rhythm("ASYSTOLE")
    psv_high.set_vent_settings(mode="PSV", rr=10, vt=0.50, ie="1:2", p_support=8.0, p_insp=15.0, peep=5.0, trigger=20.0)
    psv_high.set_chest_compressions(True)
    advance_time(psv_high, 40.0, dt=0.2)
    assert psv_high.state.rr == pytest.approx(10.0, abs=1.5)
    assert psv_high.state.etco2_signal_valid


def test_cpr_ventilation_step_size_invariance(engine_factory, advance_time):
    """Coupled VCV ventilation and CPR hemodynamics agree across dt=0.1 s and dt=1.0 s."""
    results = []
    for dt in (0.1, 1.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=7), start=True)
        eng.set_rhythm("ASYSTOLE")
        eng.set_vent_settings(mode="VCV", rr=12, vt=0.50, peep=5.0, ie="1:2", p_max=40.0)
        eng.set_chest_compressions(True)
        advance_time(eng, 40.0, dt=dt)
        results.append((eng.state.vt, eng.state.paw_peak, eng.state.display_etco2, eng.state.art_dbp))
    for a, b in zip(*results, strict=True):
        assert a == pytest.approx(b, abs=0.5)


@pytest.mark.clinical
def test_cardiac_pacing_capture_threshold_atrial_kick_high_rate_plateau_and_cad_ischemia(engine_factory):
    """Temporary pacing models capture thresholds (Zoll 1985), demand inhibition, VVI atrial-kick
    loss at normal filling pressure (Greenberg 1979), bradycardia rescue + CAD ischemia (Hogue 1996),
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


def test_pacing_mode_guards_afib_capture_ecg_spikes_asystole_sync_and_st_blanking(engine_factory):
    """Verify transcutaneous mode guard, regular AFib VVI capture without double SV penalty,
    ECG pacing spike fidelity across 60-120 bpm, asystole synchronized-cardioversion rejection,
    and WebSession ST blanking during ventricular pacing."""
    from anasim.web import WebSession

    # 1. Transcutaneous pacing rejects atrial/dual-chamber modes.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    for bad_mode in ("aai", "ddd", "doo"):
        with pytest.raises(ValueError):
            eng.set_pacing(mode=bad_mode, route="transcutaneous", rate_bpm=80.0, output_ma=80.0)

    # 2. Regular AFib VVI capture avoids double-penalizing atrial-kick loss (Clark 1997).
    af = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=True)
    af.set_rhythm("AFIB")
    _run(af, 20.0, dt=0.5)
    sv_afib = af.state.sv
    af_hr = af.state.hr
    af.set_pacing(mode="vvi", route="epicardial", rate_bpm=max(110.0, round(af_hr) + 12.0), output_ma=10.0)
    _run(af, 15.0, dt=0.5)
    assert af.state.pacing_capture
    assert af.state.sv > sv_afib * 0.72

    # 3. ECG impulse spikes are reliably detected across 60-120 bpm.
    for rate in (60.0, 75.0, 80.0, 100.0, 120.0):
        spk = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
        spk.set_rhythm("ASYSTOLE")
        spk.set_pacing(mode="vvi", route="epicardial", rate_bpm=rate, output_ma=10.0)
        spk.output_buffer.clear()
        _run(spk, 4.0, dt=0.5)
        peaks = sum(1 for s in spk.output_buffer if s.ecg_voltage > 1.2)
        expected_min = max(2, int(rate / 60.0 * 4.0) - 2)
        assert peaks >= expected_min, f"Missed pacing spikes at {rate} bpm: {peaks}"

    # 4. Captured paced asystole supports synchronized shock on paced R-waves (keeping
    # underlying asystole), while unpaced asystole rejects synchronized cardioversion.
    paced_asys = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    paced_asys.set_rhythm("ASYSTOLE")
    paced_asys.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=10.0)
    _run(paced_asys, 4.0, dt=0.5)
    assert paced_asys.state.pacing_capture
    paced_asys.charge_defibrillator()
    _run(paced_asys, CHARGE_TIME_S + 0.5, dt=0.5)
    assert paced_asys.defibrillate(synchronized=True) == ShockResult.PENDING
    _run(paced_asys, 1.5, dt=0.1)
    assert paced_asys.defibrillator.status(paced_asys.state.time) != "waiting_for_r"
    assert paced_asys.hemo.rhythm_type == RhythmType.ASYSTOLE
    # Without capture, synchronized cardioversion is rejected on asystole.
    paced_asys.set_pacing(mode="off")
    paced_asys.charge_defibrillator()
    _run(paced_asys, CHARGE_TIME_S + 0.5, dt=0.5)
    assert paced_asys.defibrillate(synchronized=True) == ShockResult.NOT_DELIVERED

    # 5. WebSession _vitals() blanks ST depression during ventricular pacing.
    ws = WebSession({"scenario_id": "hemorrhage_response"})
    ws.engine.hemo.coronary.ischemia = 0.6
    ws.engine.set_pacing(mode="vvi", route="epicardial", rate_bpm=110.0, output_ma=10.0)
    _run(ws.engine, 4.0, dt=0.5)
    assert ws._vitals()["st_depression_mv"] is None


def test_pacing_rhythm_guards_and_zero_flow_hemorrhage_pause(engine_factory):
    """Pacing rejects VT/SVT and AAI asystole, restricts DOO overdrive to sinus, applies
    transcutaneous discomfort hysteresis, and active hemorrhage pauses during zero-flow arrest."""
    pm = CardiacPacemaker()
    pm.configure(mode="vvi", route="epicardial", rate_bpm=90.0, output_ma=15.0)
    assert not pm.evaluate(intrinsic_rhythm=RhythmType.VTACH, intrinsic_hr=170.0).captured
    assert not pm.evaluate(intrinsic_rhythm=RhythmType.SVT, intrinsic_hr=170.0).captured

    pm.configure(mode="aai", route="epicardial", rate_bpm=80.0, output_ma=15.0)
    assert not pm.evaluate(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0).captured

    pm.configure(mode="doo", route="epicardial", rate_bpm=90.0, output_ma=15.0)
    assert pm.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=60.0).av_synchrony
    assert not pm.evaluate(intrinsic_rhythm=RhythmType.AFIB, intrinsic_hr=80.0).av_synchrony

    # Transcutaneous discomfort hysteresis prevents chatter on awake VVI pacing.
    tc = CardiacPacemaker()
    tc.configure(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=100.0)
    s1 = tc.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=72.0, stimulus_tolerance=0.0)
    assert s1.captured and s1.discomfort_stress > 0.0
    s2 = tc.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=76.0, stimulus_tolerance=0.0)
    assert s2.discomfort_stress > 0.0  # Hysteresis holds through small HR jitter

    # Zero-flow cardiac arrest halts active hemorrhage blood loss smoothly.
    hem = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    hem.start_hemorrhage(300.0)
    hem.set_rhythm("ASYSTOLE")
    out0 = hem.hemo.total_blood_out_ml
    _run(hem, 10.0, dt=1.0)
    assert hem.hemo.total_blood_out_ml == pytest.approx(out0, abs=1e-6)


def test_transcutaneous_vvi_pacing_and_competition_vf_step_size_invariance(engine_factory):
    """Awake transcutaneous VVI pacing stays dt-consistent without step-rate chatter, and
    asynchronous pacing R-on-T competition VF firing rate is dt-invariant."""
    cap_fracs = []
    for dt in (0.1, 1.0):
        pe = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
        pe.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=120.0)
        caps = []
        for _ in range(round(60.0 / dt)):
            pe.step(dt)
            caps.append(bool(pe.state.pacing_capture))
        transitions = sum(1 for a, b in pairwise(caps) if a != b)
        assert transitions < 20
        cap_fracs.append(sum(caps) / len(caps))
    assert abs(cap_fracs[0] - cap_fracs[1]) < 0.12

    vf_counts = []
    for dt in (0.1, 2.0):
        hits = 0
        for seed in range(40):
            pm = CardiacPacemaker(bmi=24.0)
            pm.configure(mode="voo", route="epicardial", rate_bpm=60.0, output_ma=10.0)
            pm.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=70.0, ischemia=0.8)
            rng = np.random.default_rng(seed)
            for _ in range(round(120.0 / dt)):
                if pm.step_competition_vf(dt, rng):
                    hits += 1
                    break
        vf_counts.append(hits)
    assert abs(vf_counts[0] - vf_counts[1]) <= 8


def test_cpr_leaning_rap_clamp_and_paused_rhythm_disturbance_sync(engine_factory):
    """CPR leaning RAP stays bounded, paused set_rhythm syncs HR/SpO2/alarms, and stop_disturbance clears dist_*."""
    cpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=12), start=True)
    cpr.set_rhythm("VFIB")
    cpr_good = copy.deepcopy(cpr)
    cpr.set_chest_compressions(True, rate=110.0, depth_cm=5.5, recoil=0.0)
    cpr_good.set_chest_compressions(True, rate=110.0, depth_cm=5.5, recoil=1.0)
    _run(cpr, 10.0, dt=0.5)
    _run(cpr_good, 10.0, dt=0.5)
    assert cpr.hemo.state.venous_pressure <= cpr.state.dbp + 2.0
    assert cpr.state.map >= 5.0
    assert cpr.cerebral.last_cbf_ratio < cpr_good.cerebral.last_cbf_ratio * 0.55

    paused = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=False)
    paused.set_rhythm("VFIB")
    assert paused.state.display_hr == 0.0
    assert not paused.state.spo2_signal_valid
    assert "VFIB" in paused.state.alarms
    paused.set_rhythm("SINUS")
    assert paused.state.display_hr > 30.0
    assert "VFIB" not in paused.state.alarms

    paused.start_disturbance("stim_sustained_surgery")
    paused.start()
    _run(paused, 10.0, dt=0.5)
    paused.stop()
    assert paused.hemo.dist_hr > 0.0 or paused.hemo.dist_svr > 0.0
    paused.stop_disturbance()
    assert paused.hemo.dist_hr == 0.0 and paused.hemo.dist_svr == 0.0 and paused.hemo.dist_sv == 0.0


@pytest.mark.clinical
def test_pacemaker_hypothermic_erp_competition_exit_block_and_asystole_recovery(engine_factory):
    """Hypothermia lowers max capture rate (isolated rabbit hearts Dietrichs 2020; porcine Kudlicka 2015),
    DOO exposes competition risk, AAI fails in AV block, 2:1 exit block emits extra spike, and pacing recovers primary asystole."""
    pm = CardiacPacemaker()
    pm.configure(mode="vvi", route="epicardial", rate_bpm=140.0, output_ma=15.0)
    normo = pm.evaluate(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, temp_c=37.0)
    hypo = pm.evaluate(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, temp_c=28.0)
    assert normo.captured and hypo.captured
    assert hypo.paced_hr < normo.paced_hr - 15.0

    pm.configure(mode="doo", route="epicardial", rate_bpm=60.0, output_ma=15.0)
    assert pm.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=80.0, ischemia=0.8).async_competition is True
    pm.configure(mode="aai", route="epicardial", rate_bpm=80.0, output_ma=15.0)
    assert not pm.evaluate(intrinsic_rhythm=RhythmType.SINUS_BRADY, intrinsic_hr=40.0, hyperkalemia_block=0.85).captured

    pm_eb = CardiacPacemaker()
    pm_eb.configure(mode="vvi", route="epicardial", rate_bpm=180.0, output_ma=15.0)
    eb_st = pm_eb.evaluate(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, temp_c=26.0)
    assert eb_st.captured and eb_st.capture_ratio >= 2
    assert len(pm_eb.spike_offsets_s()) == eb_st.capture_ratio

    paced_asy = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    paced_asy.set_rhythm("ASYSTOLE")
    _run(paced_asy, 16.0, dt=0.5)
    paced_asy.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=15.0)
    paced_asy.give_drug_bolus("epi", 1000.0)
    _run(paced_asy, 90.0, dt=0.5)
    assert paced_asy.hemo.rhythm_type == RhythmType.SINUS
    assert paced_asy.state.intrinsic_co > 2.0

    pm_lat = CardiacPacemaker()
    pm_lat.configure(mode="vvi", route="epicardial", rate_bpm=70.0, output_ma=15.0)
    assert pm_lat.evaluate(
        intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, cardioplegia_arrest=True,
    ).delivering_spikes
    st_rec = pm_lat.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=80.0, cardioplegia_arrest=False)
    assert not st_rec.delivering_spikes and st_rec.inhibited


@pytest.mark.invariant
def test_ecpr_perfusion_pressure_and_co_rise_smoothly_across_va_ecmo_flow(engine_factory):
    """ECPR perfusion pressure and total CO rise smoothly without a cliff as VA-ECMO flow crosses cpr_co."""
    from itertools import pairwise

    ecpr_rows = []
    for flow in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5):
        e = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5), start=True)
        e.set_rhythm("VFIB")
        e.set_chest_compressions(True)
        if flow > 0.0:
            e.start_va_ecmo(blood_flow_l_min=flow, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
        _run(e, 5.0, dt=0.5)
        hs = e.hemo.state
        perf_map = hs.cpr_perfusion_map if hs.cpr_weight > 0.0 else e.state.map
        ecpr_rows.append((e.state.co, perf_map, e.state.map))
    for (co0, p0, m0), (co1, p1, m1) in pairwise(ecpr_rows):
        assert co1 >= co0 - 0.05
        assert p1 >= p0 - 0.5
        assert m1 >= m0 - 2.5
    assert ecpr_rows[-1][0] > ecpr_rows[0][0] + 1.5
    assert ecpr_rows[-1][1] > ecpr_rows[0][1] + 5.0
    assert ecpr_rows[-1][2] > ecpr_rows[0][2] + 5.0


@pytest.mark.clinical
def test_hughes_1975_metabolic_acid_base_pacing_threshold():
    """Canine data in Hughes 1975: metabolic acidosis and alkalosis (BE +-15 mEq/L) raise pacing threshold symmetrically."""
    pacer = CardiacPacemaker(bmi=24.0)
    pacer.configure(mode="vvi", route="epicardial", rate_bpm=70.0, output_ma=10.0)
    th_0 = pacer.capture_threshold_ma(base_excess=0.0)
    th_acid = pacer.capture_threshold_ma(base_excess=-15.0)
    th_alk = pacer.capture_threshold_ma(base_excess=+15.0)
    assert th_acid == pytest.approx(th_alk, rel=1e-6)
    assert th_acid == pytest.approx(th_0 * 1.40, rel=0.02)


@pytest.mark.clinical
def test_cpr_hyperventilation_lowers_cpp_aufderheide_2004_and_tan_2017(engine_factory):
    """Porcine Aufderheide 2004 (hyperventilation raises intrathoracic/RA pressure and cuts CPP)
    and porcine Tan 2017 (auto-triggering raises airway pressure and lowers AoP/CPP): excessive
    PPV during chest compressions raises RAP and reduces CPP."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=9), start=True)
    base.set_rhythm("VFIB")
    base.set_chest_compressions(True, rate=110.0, depth_cm=5.5, recoil=1.0)

    low_rr = copy.deepcopy(base)
    low_rr.set_vent_settings(rr=10.0, vt=0.5, peep=0.0, ie="1:2", mode="VCV")
    low_rr.set_vent_power(True)

    high_rr = copy.deepcopy(base)
    high_rr.set_vent_settings(rr=30.0, vt=0.65, peep=10.0, ie="1:1", mode="VCV")
    high_rr.set_vent_power(True)

    _run(low_rr, 60.0, dt=0.5, monitors=False)
    _run(high_rr, 60.0, dt=0.5, monitors=False)
    assert high_rr.hemo.state.venous_pressure > low_rr.hemo.state.venous_pressure + 2.0
    cpp_low = low_rr.state.dbp - low_rr.hemo.state.venous_pressure
    cpp_high = high_rr.state.dbp - high_rr.hemo.state.venous_pressure
    assert cpp_high < cpp_low - 3.0
    assert high_rr.hemo.coronary.supply_demand_ratio < low_rr.hemo.coronary.supply_demand_ratio


def test_transcutaneous_vvi_pacing_captures_without_discomfort_oscillation(engine_factory, advance_time):
    """Transcutaneous VVI pacing captures reliably near the set rate without oscillating
    beat-to-beat against the awake discomfort surge."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=41), start=True)
    eng.set_rhythm("SINUS_BRADY")
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    eng.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=80.0)
    hrs = []
    for _ in range(20):
        advance_time(eng, 0.5, dt=0.5, monitors=False)
        hrs.append(eng.state.hr)
    assert eng.state.pacing_capture and hrs[-1] >= 70.0
    assert max(abs(b - a) for a, b in pairwise(hrs[4:])) < 15.0


def test_stopping_cpr_decays_intrathoracic_pressure_smoothly(engine_factory, advance_time):
    """Stopping chest compressions decays CPR intrathoracic pressure smoothly rather than
    snapping instantaneously to baseline on the first off-compression step."""
    cpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=42), start=True)
    cpr.set_vent_settings(rr=24.0, vt=0.60, peep=10.0, ie="1:1", mode="VCV")
    cpr.set_rhythm("VFIB")
    cpr.set_chest_compressions(True)
    advance_time(cpr, 30.0, dt=0.5, monitors=False)
    rap_on = cpr.hemo.state.venous_pressure

    # Compare resuming CPR after a brief 0.5 s pause vs a 30 s pause (at zero vent PEEP so
    # residual CPR ITP memory is isolated): brief pause retains most of the elevated CPR RAP,
    # whereas 30 s off decays it substantially toward baseline.
    cpr_brief = copy.deepcopy(cpr)
    cpr_long = copy.deepcopy(cpr)
    for eng, pause_s in ((cpr_brief, 0.5), (cpr_long, 30.0)):
        eng.set_vent_power(False)
        eng.set_chest_compressions(False)
        advance_time(eng, pause_s, dt=0.5, monitors=False)
        eng.set_chest_compressions(True)
        advance_time(eng, 0.2, dt=0.2, monitors=False)
    assert cpr_long.hemo.state.venous_pressure + 1.5 < cpr_brief.hemo.state.venous_pressure < rap_on


@pytest.mark.clinical
def test_cpr_rap_monotonic_with_peep_and_deep_hypothermic_coronary_floor(engine_factory, advance_time):
    """High PEEP raises CPR right-atrial pressure monotonically, and deep hypothermia (15 C)
    preserves myocardial energy reserve down to the 17% metabolic floor (canine Chitwood 1979)."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=43), start=True)
    base.set_rhythm("VFIB")
    base.set_chest_compressions(True, rate=110.0, depth_cm=5.5, recoil=0.75)
    raps = []
    for peep in (0.0, 8.0, 16.0):
        eng = copy.deepcopy(base)
        eng.set_vent_settings(mode="VCV", rr=10.0, vt=0.50, peep=peep, ie="1:2")
        advance_time(eng, 25.0, dt=0.5, monitors=False)
        raps.append(eng.hemo.state.venous_pressure)
    assert raps[0] < raps[1] < raps[2]

    cor_norm = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    cor_cold = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    cor_deep = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    for _ in range(180):
        cor_norm.step(1.0, 0.0, 10.0, 10.0, 10.0, 13.5, 98.0, temp_c=37.0, cardioplegia_arrest=True, aortic_cross_clamp=True)
        cor_cold.step(1.0, 0.0, 10.0, 10.0, 10.0, 13.5, 98.0, temp_c=24.0, cardioplegia_arrest=True, aortic_cross_clamp=True)
        cor_deep.step(1.0, 0.0, 10.0, 10.0, 10.0, 13.5, 98.0, temp_c=15.0, cardioplegia_arrest=True, aortic_cross_clamp=True)
    assert cor_deep.energy_reserve > cor_cold.energy_reserve > cor_norm.energy_reserve
