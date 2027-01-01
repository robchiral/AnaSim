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


def test_untreated_vf_becomes_fine_then_asystole_and_ends_the_session(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.set_rhythm("VFIB")
    advance_time(engine, 50.0, dt=1.0, monitors=False)
    engine.output_buffer.clear()
    advance_time(engine, 10.0, dt=1.0, monitors=True)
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
        advance_time(engine, 1.0, dt=1.0, monitors=False)
    engine.output_buffer.clear()
    advance_time(engine, 5.0, dt=1.0, monitors=True)
    assert engine.hemo.state.rhythm_type == RhythmType.VFIB
    assert _ecg_range(engine) < 0.4 * coarse
    assert 7.30 <= engine.state.ph <= 7.45 and engine.lactate.concentration >= 1.5
    assert engine.state.lactate == pytest.approx(engine.lactate.arterial_concentration)
    while not engine.irreversible_arrest and engine.state.time < 900:
        advance_time(engine, 1.0, dt=1.0, monitors=False)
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


@pytest.mark.clinical
def test_shock_alone_recovers_circulation_and_consciousness_only_early(
    engine_factory, advance_time, shock_succeeds,
):
    """Weisfeldt and Becker 2002: in the first ~4 minutes of VF, defibrillation alone usually restores circulation."""
    prefix = _vf_engine(engine_factory, shock_succeeds)
    advance_time(prefix, 240 - CHARGE_TIME_S, dt=1.0, monitors=False)
    for vf_seconds, recovers in ((240, True), (360, False)):
        engine = copy.deepcopy(prefix)
        if vf_seconds > 240:
            advance_time(engine, vf_seconds - 240, dt=1.0, monitors=False)
        engine.charge_defibrillator()
        advance_time(engine, CHARGE_TIME_S, dt=1.0, monitors=False)
        # Without coronary flow the myocardium is ischemic despite oxygenated arterial blood.
        assert engine.state.myocardial_ischemia > 0.9 and engine.state.sao2 > 98
        engine.defibrillate()
        assert engine.hemo.rhythm_type == RhythmType.SINUS_BRADY
        advance_time(engine, 300, dt=1.0, monitors=False)
        assert (engine.state.map > 60 and not engine.state.cardiac_arrest) == recovers
        assert (engine.state.myocardial_ischemia < 0.1) == recovers
        assert (engine.cerebral.unresponsiveness < 0.05) == recovers


def test_untreated_hemorrhage_progresses_through_pea_to_asystole(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.start_hemorrhage(800)
    for _ in range(600):
        advance_time(engine, 0.5, dt=0.5, monitors=False)
        if engine.state.cardiac_arrest:
            break
    engine.output_buffer.clear()
    advance_time(engine, 2.0, dt=0.5, monitors=True)
    state = engine.state
    assert state.cardiac_arrest and not engine.irreversible_arrest
    assert "Pulseless electrical activity" in state.arrest_reason
    assert state.co < 0.3 and state.sbp - state.dbp < 5
    assert state.hr > 20 and engine.hemo.state.rhythm_type == RhythmType.SINUS
    assert not state.spo2_signal_valid
    ecg = [sample.ecg_voltage for sample in engine.output_buffer]
    assert max(ecg) - min(ecg) > 0.5
    pea_time = state.time - 2.0
    stages = ["Sinus rhythm"]
    for _ in range(900):
        advance_time(engine, 1.0, dt=1.0, monitors=False)
        stage = displayed_rhythm(engine.hemo.state.rhythm_type, engine.hemo.coronary.energy_failure)
        if stage != stages[-1]:
            stages.append(stage)
        if engine.hemo.state.rhythm_type == RhythmType.ASYSTOLE:
            break
    assert stages == ["Sinus rhythm", "Junctional rhythm", "Idioventricular rhythm", "Agonal rhythm", "Asystole"]
    assert engine.state.arrest_reason == RhythmType.ASYSTOLE.value
    # Injury becomes irreversible with electrical silence, about 11 minutes after circulation stops.
    advance_time(engine, 5.0, dt=1.0, monitors=False)
    assert engine.irreversible_arrest
    assert 600 < engine.state.time - pea_time + runtime_core.ARREST_CONFIRM_S < 780


def test_early_hemorrhage_control_and_volume_replacement_prevent_arrest(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.start_hemorrhage(800)
    advance_time(engine, 90.0, dt=1.0, monitors=False)
    engine.stop_hemorrhage()
    engine.give_fluid(1000)
    for _ in range(600):
        advance_time(engine, 1.0, dt=1.0, monitors=False)
        assert not engine.state.cardiac_arrest
    assert engine.state.map > 55 and engine.state.co > 3
    assert engine.state.myocardial_ischemia < 0.1


@pytest.mark.clinical
def test_compressions_perfuse_the_heart_so_a_shock_restores_circulation(
    engine_factory, advance_time, shock_succeeds,
):
    """Meaney 2013: chest compressions maintain coronary diastolic pressure near 25 mmHg
    and EtCO2 above 10 mmHg, preserving myocardial energy so a shock restores circulation
    with an abrupt post-ROSC EtCO2 rise."""
    engine = _vf_engine(engine_factory, shock_succeeds)
    advance_time(engine, 15, dt=1.0, monitors=False)
    engine.set_chest_compressions(True)
    advance_time(engine, 105, dt=1.0, monitors=False)
    engine.output_buffer.clear()
    advance_time(engine, 15, dt=1.0, monitors=True)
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
    advance_time(engine, CHARGE_TIME_S, dt=1.0, monitors=False)
    engine.defibrillate()
    advance_time(engine, 5, dt=1.0, monitors=False)
    engine.set_chest_compressions(False)
    advance_time(engine, 105, dt=1.0, monitors=False)
    advance_time(engine, 15, dt=1.0, monitors=True)
    assert not state.cardiac_arrest and state.map > 55
    # Washout of tissue CO2 raises EtCO2 abruptly once the heart pumps.
    assert state.display_etco2 > cpr_etco2 + 10


def test_compressions_make_fine_vf_coarse_before_late_shock_and_tiva_worsens_post_rosc(
    engine_factory, advance_time, shock_succeeds,
):
    """CPR reperfuses fine VF to enable late-shock ROSC with persistent stunning/injury, while
    continuing full-dose TIVA through arrest worsens post-ROSC hypotension vs stopped TIVA."""
    base = _vf_engine(engine_factory, shock_succeeds)
    base.set_rhythm("SINUS")
    base_sv = base.state.sv

    stopped = copy.deepcopy(base)
    stopped.set_drug_rate("propofol", 0.0)
    stopped.set_drug_rate("remi", 0.0)
    continued = copy.deepcopy(base)

    for eng in (stopped, continued):
        eng.set_rhythm("VFIB")
        advance_time(eng, 480, dt=2.0, monitors=False)
        assert eng.hemo.coronary.energy_failure > 0.85
        eng.set_chest_compressions(True)
        advance_time(eng, 120, dt=1.0, monitors=False)
        assert eng.hemo.coronary.energy_failure < 0.3
        assert 0.3 < eng.hemo.coronary.injury < 0.7
        eng.charge_defibrillator()
        advance_time(eng, CHARGE_TIME_S, dt=1.0, monitors=False)
        assert eng.defibrillate() == ShockResult.DELIVERED
        advance_time(eng, 10, dt=1.0, monitors=False)
        eng.set_chest_compressions(False)
        advance_time(eng, 1, dt=1.0, monitors=False)
        assert not eng.state.cardiac_arrest
        assert eng.state.co > 1.0 and eng.state.map > 20.0
        advance_time(eng, 179, dt=1.0, monitors=False)

    assert not stopped.state.cardiac_arrest and 30 < stopped.state.map < 60
    assert continued.state.map < 55.0
    assert continued.hemo.coronary.injury > 0.3

    # Stopping TIVA separates post-ROSC MAP once propofol clears past the 10-min mark.
    for eng in (stopped, continued):
        advance_time(eng, 420, dt=5.0, monitors=False)
    assert continued.state.map < stopped.state.map - 1.0

    # Persistent myocardial injury keeps SV depressed over 30 minutes on the stopped-TIVA arm.
    injury = stopped.hemo.coronary.injury
    advance_time(stopped, 1200, dt=5.0, monitors=False)
    assert stopped.hemo.coronary.injury == pytest.approx(injury)
    assert stopped.state.sv < 0.65 * base_sv


@pytest.mark.invariant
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
def test_epinephrine_sustains_cpr_pressure_against_no_drug(engine_factory, advance_time, mode, dt):
    """One 1 mg dose waits for compressions, raises DBP, and supports DBP through 4 min."""
    base = engine_factory(config=SimulationConfig(mode=mode, rng_seed=7), start=True)
    base.arrhythmias.rng = _NoRecurrence()
    base.set_rhythm("VFIB")
    advance_time(base, 15.0, dt=dt, monitors=False)
    control, treated = base, copy.deepcopy(base)
    treated.give_drug_bolus("epi", 1000.0)
    for engine in (control, treated):
        advance_time(engine, 30.0, dt=dt, monitors=False)
        engine.set_chest_compressions(True)
    assert treated.state.epi_ce < 1.0
    differences = []
    dbp_5s = None
    for step in range(round(240 / dt)):
        advance_time(control, dt, dt=dt, monitors=False)
        advance_time(treated, dt, dt=dt, monitors=False)
        elapsed = (step + 1) * dt
        if abs(elapsed - 5.0) < 1e-6:
            dbp_5s = treated.state.art_dbp
        if abs(elapsed - 95.0) < 1e-6 and dbp_5s is not None:
            assert treated.state.art_dbp > dbp_5s + 8.0
        if 30 <= elapsed <= 240:
            differences.append(treated.state.art_dbp - control.state.art_dbp)
    assert min(differences) > 0.0


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_doses_wait_for_circulation_before_clearance_and_neuromuscular_or_cardiac_effects(
    engine_factory, advance_time, dt,
):
    engine = engine_factory(config=SimulationConfig(rng_seed=7, dt=dt), start=True)
    engine.set_rhythm("VFIB")
    advance_time(engine, 15.0, dt=dt, monitors=False)
    for drug, dose in (("epi", 1000), ("roc", 70), ("propofol", 140), ("amiodarone", 300.0), ("lidocaine", 100.0)):
        engine.give_drug_bolus(drug, dose)
    epinephrine = engine.pk["epi"]
    dose = epinephrine.v1 * epinephrine.state.c1
    advance_time(engine, 120.0, dt=dt, monitors=False)
    assert engine.state.co == 0
    assert epinephrine.v1 * epinephrine.state.c1 == pytest.approx(dose)
    assert engine.state.epi_ce == engine.state.roc_ce == engine.tof_pd.ce_central == 0
    assert engine.state.amiodarone_ce == 0
    assert engine.pk["lidocaine"].state.ce_cv == 0
    assert engine.hemo.ce_prop_cv == 0
    assert engine.state.tof == 100

    engine.set_chest_compressions(True)
    advance_time(engine, 120.0, dt=dt, monitors=False)
    assert engine.state.epi_ce > 10
    assert engine.state.roc_ce > 1 and engine.tof_pd.ce_central > 1
    assert engine.state.amiodarone_ce > 1.0 and math.isfinite(engine.state.amiodarone_ce)
    assert engine.pk["lidocaine"].state.ce_cv > 0.5
    assert engine.hemo.ce_prop_cv > 0
    assert engine.state.tof < 50
    assert epinephrine.v1 * epinephrine.state.c1 < dose


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_primary_asystole_can_recover_with_coronary_perfusion(engine_factory, advance_time, dt):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7, dt=dt), start=True)
    engine.set_rhythm("ASYSTOLE")
    advance_time(engine, 16.0, dt=dt, monitors=False)
    assert engine.state.cardiac_arrest and engine.state.intrinsic_co == 0
    engine.set_chest_compressions(True)
    engine.give_drug_bolus("epi", 1000)
    advance_time(engine, 180.0, dt=dt, monitors=False)
    engine.set_chest_compressions(False)
    advance_time(engine, 30.0, dt=dt, monitors=False)
    assert engine.hemo.rhythm_type == RhythmType.SINUS
    assert not engine.state.cardiac_arrest
    assert engine.state.intrinsic_co > 2 and engine.state.map > 50


@pytest.mark.parametrize(
    "cause",
    ["no_compressions", "empty_heart", "irreversible_injury", "hyperkalemia", "no_epi", "hypothermia"],
)
def test_primary_asystole_needs_perfusion_and_viable_myocardium(engine_factory, advance_time, cause):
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
    advance_time(engine, 16, dt=1.0, monitors=False)
    engine.set_chest_compressions(cause != "no_compressions")
    if cause != "no_epi":
        engine.give_drug_bolus("epi", 1000)
    advance_time(engine, 180, dt=1.0, monitors=False)
    assert engine.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert engine.state.intrinsic_co == 0 and engine.state.cardiac_arrest


def test_primary_asystole_recovery_requires_sustained_coronary_support(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.set_rhythm("ASYSTOLE")
    advance_time(engine, 16, dt=1.0, monitors=False)
    engine.set_chest_compressions(True)
    engine.give_drug_bolus("epi", 1000)
    advance_time(engine, 20, dt=1.0, monitors=False)
    assert engine.hemo.rhythm_type == RhythmType.ASYSTOLE
    engine.set_chest_compressions(False)
    advance_time(engine, 2, dt=1.0, monitors=False)
    engine.set_chest_compressions(True)
    advance_time(engine, 20, dt=1.0, monitors=False)
    assert engine.hemo.rhythm_type == RhythmType.ASYSTOLE
    advance_time(engine, 120, dt=1.0, monitors=False)
    assert engine.hemo.rhythm_type == RhythmType.SINUS
    assert engine.state.intrinsic_co > 2


def test_compressions_cannot_perfuse_an_empty_heart_until_volume_returns(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    engine.start_hemorrhage(800)
    while not engine.state.cardiac_arrest:
        advance_time(engine, 0.5, dt=0.5, monitors=False)
    engine.stop_hemorrhage()
    engine.set_chest_compressions(True)
    advance_time(engine, 50, dt=1.0, monitors=False)
    advance_time(engine, 10, dt=1.0, monitors=True)
    assert engine.state.co < 0.1 and engine.state.display_etco2 < 5
    engine.give_fluid(2000)
    engine.give_blood(600)
    advance_time(engine, 300, dt=1.0, monitors=False)
    engine.set_chest_compressions(False)
    advance_time(engine, 30, dt=1.0, monitors=False)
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


def _settled_engine(engine_factory, advance_time, shock_rng, **patient_kwargs):
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True, **patient_kwargs)
    engine._shock_rng = shock_rng
    engine.arrhythmias.rng = _NoRecurrence()
    advance_time(engine, 55, dt=1.0, monitors=False)
    advance_time(engine, 5, dt=0.1, monitors=True)
    return engine


@pytest.mark.clinical
def test_cpr_epinephrine_raises_perfusion_pressure_and_lowers_etco2(engine_factory, advance_time):
    """IV epinephrine raises CPR arterial DBP and CPP (canine Michael 1984; Kim 2025) while higher afterload lowers forward flow and EtCO2 (Cantineau 1994b)."""
    cfg = SimulationConfig(mode="steady_state", rng_seed=7)

    def cpr_patient():
        patient = engine_factory(config=cfg, start=True, age=62, weight=70, height=170, sex="male")
        patient.arrhythmias.rng = _NoRecurrence()
        patient.set_airway_mode("ETT")
        patient.set_vent_settings(rr=12, vt=0.70, peep=0.0, fio2=1.0, ie="1:2", mode="VCV")
        return patient

    base_patient = cpr_patient()
    engine = copy.deepcopy(base_patient)
    engine.set_vent_power(False)
    engine.set_rhythm("VFIB")
    advance_time(engine, 240, dt=1.0, monitors=False)
    engine.set_vent_power(True)
    engine.set_chest_compressions(True)
    advance_time(engine, 230, dt=1.0, monitors=False)
    advance_time(engine, 10, dt=1.0, monitors=True)

    pre_dbp = engine.state.art_dbp
    pre_map = engine.state.art_map
    pre_cpp = pre_dbp - engine.hemo.state.venous_pressure
    pre_co = engine.state.co
    pre_etco2 = engine.state.etco2
    assert 20 < pre_dbp < 32 and 12 < pre_cpp < 22
    assert 13 < pre_etco2 < 20

    engine.give_drug_bolus("epi", 2000)
    advance_time(engine, 50, dt=1.0, monitors=False)
    advance_time(engine, 10, dt=1.0, monitors=True)
    assert engine.state.art_dbp > pre_dbp + 9
    advance_time(engine, 110, dt=1.0, monitors=False)
    advance_time(engine, 10, dt=1.0, monitors=True)
    post_dbp = engine.state.art_dbp
    post_cpp = post_dbp - engine.hemo.state.venous_pressure
    etco2_drop = pre_etco2 - engine.state.etco2
    assert 10 < post_dbp - pre_dbp < 18
    assert 10 < engine.state.art_map - pre_map < 22
    assert post_cpp > 24
    assert engine.state.co < pre_co - 0.10
    assert 1.5 < etco2_drop < 4.5

    # Low-flow CPR with low baseline EtCO2 shows a smaller absolute EtCO2 drop (Cantineau 1994b).
    low_flow = base_patient
    low_flow.hemo.add_volume(-2200)
    low_flow.set_rhythm("VFIB")
    advance_time(low_flow, 60, dt=1.0, monitors=False)
    low_flow.set_chest_compressions(True)
    advance_time(low_flow, 180, dt=1.0, monitors=False)
    low_pre_etco2 = low_flow.state.etco2
    assert low_pre_etco2 < 10
    low_flow.give_drug_bolus("epi", 2000)
    advance_time(low_flow, 180, dt=1.0, monitors=False)
    assert low_pre_etco2 - low_flow.state.etco2 < etco2_drop


@pytest.mark.clinical
@pytest.mark.parametrize("heart_failure", ["none", "hfref"])
def test_brief_vf_defibrillation_recovery_tracks_vf_duration(
    engine_factory, advance_time, heart_failure, shock_succeeds,
):
    """Park 1994: brief VF converts directly to sinus rhythm, and SBP recovery slows with VF duration."""
    settled = _settled_engine(
        engine_factory, advance_time, shock_succeeds,
        age=62, weight=78, height=172, sex="male", heart_failure=heart_failure,
    )
    baseline_sbp = _breath_average(settled)["art_sbp"]
    recovery_times = []
    recovery_rates = []
    for vf_seconds in (5.0, 16.0, 60.0):
        engine = copy.deepcopy(settled)

        engine.set_rhythm("VFIB")
        charge_at = vf_seconds - CHARGE_TIME_S
        if charge_at > 0.0:
            advance_time(engine, charge_at, dt=0.5, monitors=False)
        engine.charge_defibrillator()
        if CHARGE_TIME_S > 2.0:
            advance_time(engine, CHARGE_TIME_S - 2.0, dt=0.5, monitors=False)
        for _ in range(20):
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
def test_countershock_stunning_resolves_within_minutes(engine_factory, advance_time, shock_succeeds):
    """Tokano 1998: acute defibrillation countershock stunning resolves over minutes."""
    engine = _settled_engine(
        engine_factory, advance_time, shock_succeeds,
        age=55, weight=78, height=172, sex="male", heart_failure="hfref",
    )
    baseline = _breath_average(engine)

    engine.charge_defibrillator()
    advance_time(engine, CHARGE_TIME_S, dt=1.0, monitors=False)
    assert engine.defibrillate(synchronized=True) == ShockResult.PENDING
    while engine.defibrillator.last_shock is None:
        advance_time(engine, 0.01, dt=0.01, monitors=False)

    advance_time(engine, 15.0, dt=0.5, monitors=False)
    advance_time(engine, 2.5, dt=0.5, monitors=True)
    at_20s = _breath_average(engine)
    assert at_20s["hr"] == pytest.approx(baseline["hr"], abs=3.0)
    assert 0.85 * baseline["sv"] <= at_20s["sv"] <= 0.92 * baseline["sv"]
    assert 0.85 * baseline["co"] <= at_20s["co"] <= 0.93 * baseline["co"]

    advance_time(engine, 215, dt=1.0, monitors=False)
    at_4min = _breath_average(engine)
    assert at_4min["sv"] > 0.96 * baseline["sv"]


@pytest.mark.invariant
def test_vfib_rv_halt_and_cpr_lumen_vs_perfusion_pressure(engine_factory, advance_time):
    """VFIB halts RV output and LV inflow, and chest compressions keep DBP <= MAP <= SBP
    while organ perfusion_map reflects forward flow (including overlap on bradycardia)."""
    vf = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    overlap = copy.deepcopy(vf)
    vf.set_rhythm("VFIB")
    advance_time(vf, 60, dt=1.0, monitors=False)
    assert vf.hemo.state.rv_co == 0.0 and vf.hemo.state.lv_inflow == 0.0

    vf.set_chest_compressions(True)
    advance_time(vf, 30, dt=1.0, monitors=False)
    assert vf.state.dbp <= vf.state.map <= vf.state.sbp
    assert vf.hemo.state.perfusion_map < vf.state.map

    overlap.set_rhythm("SINUS_BRADY")
    overlap.set_chest_compressions(True)
    advance_time(overlap, 15, dt=1.0, monitors=False)
    assert overlap.state.dbp <= overlap.state.map <= overlap.state.sbp


def test_small_hfref_hemorrhagic_pea_blanks_spo2(engine_factory, advance_time):
    """Confirmed hemorrhagic PEA arrest in a small HFrEF patient blanks SpO2 pleth."""
    pea = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True,
        weight=50,
        height=152,
        sex="female",
        heart_failure="hfref",
    )
    pea.hemo.add_volume(-0.75 * pea.hemo.blood_volume)
    advance_time(pea, 40, dt=1.0, monitors=False)
    advance_time(pea, 5, dt=1.0, monitors=True)
    assert pea.state.cardiac_arrest
    assert not pea.state.spo2_signal_valid and pea.state.pleth_voltage == 0.0


def test_post_rosc_epinephrine_stays_bounded_by_va_coupling(engine_factory, advance_time, shock_succeeds):
    """Post-ROSC 1 mg epinephrine stays bounded by ventriculo-arterial coupling."""
    rosc = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
    rosc._shock_rng = shock_succeeds
    rosc.set_rhythm("VFIB")
    advance_time(rosc, 60, dt=1.0, monitors=False)
    rosc.set_chest_compressions(True)
    rosc.give_drug_bolus("epi", 1000.0)
    advance_time(rosc, 45, dt=1.0, monitors=False)
    rosc.charge_defibrillator()
    advance_time(rosc, CHARGE_TIME_S, dt=1.0, monitors=False)
    assert rosc.defibrillate() == ShockResult.DELIVERED
    rosc.set_chest_compressions(False)
    peak_map = peak_co = 0.0
    for _ in range(90):
        advance_time(rosc, 1.0, dt=1.0, monitors=False)
        peak_map = max(peak_map, rosc.state.map)
        peak_co = max(peak_co, rosc.state.co)
    assert 130.0 < peak_map < 215.0 and peak_co < 9.0


def test_pulseless_vt_cpr_restores_coronary_supply(engine_factory, advance_time):
    """CPR in pulseless VT restores coronary supply on step 1 while untreated pulseless VT arrests."""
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


def test_severe_lv_pump_failure_raises_lap_and_lung_water(engine_factory, advance_time):
    """Severe LV pump failure raises LAP and extravascular lung water."""
    lv_fail = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    lv_fail.hemo.coronary.injury = 0.80
    advance_time(lv_fail, 180.0, dt=1.0, monitors=False)
    assert lv_fail.state.lap > 20.0 and lv_fail.hemo.lung_water_ml > 5.0


@pytest.mark.invariant
def test_low_pressure_coronary_supply_ramps_continuously():
    """Low-pressure coronary supply-demand ratio ramps continuously from zero without a step jump."""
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
    advance_time(prolonged, 355.0, dt=1.0, monitors=False)
    prolonged.charge_defibrillator()
    advance_time(prolonged, CHARGE_TIME_S, dt=1.0, monitors=False)
    assert prolonged.defibrillate() == ShockResult.DELIVERED
    assert prolonged.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert prolonged.arrhythmias.post_shock_asystole

    no_cpr = copy.deepcopy(prolonged)
    advance_time(no_cpr, 180.0, dt=1.0, monitors=False)
    assert no_cpr.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert no_cpr.state.intrinsic_co == 0.0 and no_cpr.state.cardiac_arrest

    prolonged.set_chest_compressions(True)
    prolonged.give_drug_bolus("epi", 1000.0)
    advance_time(prolonged, 40.0, dt=1.0, monitors=False)
    # The 30 s primary-asystole timer must not override ongoing post-shock stunning.
    assert prolonged.hemo.rhythm_type == RhythmType.ASYSTOLE
    advance_time(prolonged, 90.0, dt=1.0, monitors=False)
    assert prolonged.hemo.rhythm_type in (RhythmType.SINUS_BRADY, RhythmType.SINUS)
    assert not prolonged.arrhythmias.post_shock_asystole
    prolonged.set_chest_compressions(False)
    advance_time(prolonged, 30.0, dt=1.0, monitors=False)
    assert not prolonged.state.cardiac_arrest and prolonged.state.map > 50.0


def test_standstill_pea_equilibrates_lap_and_arterial_pressure(engine_factory, advance_time):
    """Standstill ischemic PEA equilibrates LAP to MCFP and keeps arterial pressure at or above venous pressure."""
    pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    lung_0 = pea.hemo.lung_water_ml
    pea.hemo.coronary.injury = 1.0
    advance_time(pea, 40.0, dt=1.0, monitors=False)
    advance_time(pea, 5.0, dt=0.5, monitors=True)
    assert pea.state.lap == pytest.approx(pea.hemo._last_mcfp, abs=0.8)
    assert pea.hemo.lung_water_ml == pytest.approx(lung_0, abs=0.1)
    assert pea.state.art_map >= pea.hemo.state.venous_pressure - 0.5


def test_cpr_overrides_sub_cpr_intrinsic_flow(engine_factory, advance_time):
    """Chest compressions override sub-CPR intrinsic cardiac output."""
    low_pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    low_pea.hemo.coronary.injury = 0.96
    advance_time(low_pea, 10.0, dt=0.1, monitors=False)
    assert 0.0 < low_pea.state.intrinsic_co < 0.5
    low_pea.set_chest_compressions(True)
    advance_time(low_pea, 5.0, dt=0.1, monitors=False)
    assert low_pea.state.co >= 1.0


@pytest.mark.invariant
def test_silent_sinus_arrest_has_lower_coronary_demand_than_vfib(engine_factory, advance_time):
    """Electrically silent sinus arrest imposes lower metabolic demand on the coronary model than VFIB."""
    silent_sinus = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    silent_vf = copy.deepcopy(silent_sinus)
    silent_vf.set_rhythm("VFIB")
    for eng in (silent_sinus, silent_vf):
        eng.hemo.coronary.energy_reserve = 0.0
        eng.set_chest_compressions(True)
        advance_time(eng, 15.0, dt=1.0, monitors=False)
    assert silent_sinus.hemo.coronary.supply_demand_ratio > silent_vf.hemo.coronary.supply_demand_ratio + 0.05


def test_pulseless_vt_intubation_and_shock_gating(engine_factory, advance_time):
    """Pulseless VT permits intubation and unsynchronized defibrillation without
    responsive-patient warnings."""
    pvt = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    pvt.give_drug_bolus("lidocaine", 1600.0)
    pvt.set_rhythm("VTACH")
    advance_time(pvt, 15.0, dt=1.0, monitors=False)
    advance_time(pvt, 5.0, dt=1.0, monitors=True)
    assert not pvt.spontaneous_circulation
    assert pvt.attempt_intubation() is None and pvt.state.airway_mode.value == "ETT"
    pvt.charge_defibrillator()
    advance_time(pvt, CHARGE_TIME_S, dt=1.0, monitors=False)
    assert pvt.defibrillate(synchronized=False) == ShockResult.DELIVERED
    assert pvt._last_shock_feedback is None
    assert not pvt.state.spo2_signal_valid and pvt.state.spo2 == 0.0


@pytest.mark.invariant
def test_electrical_silence_latches_asystole(engine_factory, advance_time):
    """Prolonged electrical silence from hyperkalemia or exhausted VFIB latches rhythm_type to ASYSTOLE."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    silent_vf = copy.deepcopy(eng)
    eng.hemo.fluids.amounts["potassium"] += 120.0
    advance_time(eng, 25.0, dt=1.0, monitors=False)
    assert eng.hemo.rhythm_type == RhythmType.ASYSTOLE

    silent_vf.set_rhythm(RhythmType.VFIB)
    silent_vf.hemo.coronary.ischemia = 1.0
    silent_vf.hemo.coronary.energy_reserve = 0.0
    silent_vf.hemo.coronary.energy_failure = 1.0
    advance_time(silent_vf, 20.0, dt=1.0, monitors=False)
    assert silent_vf.hemo.rhythm_type == RhythmType.ASYSTOLE
    silent_vf.hemo.coronary.energy_reserve = 0.2
    advance_time(silent_vf, 5.0, dt=1.0, monitors=False)
    assert silent_vf.hemo.rhythm_type == RhythmType.ASYSTOLE


@pytest.mark.invariant
def test_arrest_predicates_agree_and_respiration_uses_live_co(engine_factory, advance_time):
    """is_perfusing agrees with arrest detection for severe bradycardia and respiration uses live hemo CO."""
    brady = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    hs_brady = copy.copy(brady.hemo.state)
    hs_brady.hr = 5.0
    assert not runtime_core.is_perfusing(brady, hs_brady)

    live_co = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    live_co.set_rhythm("VFIB")
    assert live_co.hemo.state.co == 0.0
    advance_time(live_co, 0.5, dt=0.5, monitors=False)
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
        advance_time(eng, 45.0, dt=1.0, monitors=False)

    assert hfref.hemo.state.cpr_perfusion_map > 15.0
    assert normal.hemo.state.cpr_perfusion_map - 5.0 <= hfref.hemo.state.cpr_perfusion_map <= normal.hemo.state.cpr_perfusion_map + 3.0


def test_healthy_vtach_remains_perfusing(engine_factory, advance_time):
    """Healthy ventricular tachycardia preserves spontaneous circulation and coronary supply."""
    vt = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    vt.set_rhythm("VTACH")
    advance_time(vt, 60.0, dt=1.0, monitors=False)
    assert vt.spontaneous_circulation is True
    assert vt.state.map > 40.0 and vt.state.sbp - vt.state.dbp > 4.5
    assert vt.hemo.coronary.supply_demand_ratio > 0.9


@pytest.mark.invariant
def test_unresuscitated_arrest_freezes_tone_and_windkessel_pulse_pressure(engine_factory, advance_time):
    """Unresuscitated asystole collapses Windkessel pulse pressure to venous pressure and freezes tone and refill."""
    asys = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.1, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    asys.set_rhythm("ASYSTOLE")
    assert asys.state.dbp <= asys.state.map <= asys.state.sbp
    assert asys.state.sbp == pytest.approx(asys.hemo.state.venous_pressure)

    asys.hemo.add_volume(-1000.0)
    asys.hemo.invalidate_state_cache()
    advance_time(asys, 0.1, dt=0.1, monitors=False)
    assert asys.state.sbp == pytest.approx(asys.state.dbp, abs=1e-6)
    assert asys.state.sbp == pytest.approx(asys.state.map, abs=1e-6)
    tpr_before, bv_before = asys.hemo.tpr_tone, asys.hemo.blood_volume
    advance_time(asys, 120.0, dt=1.0, monitors=False)
    assert asys.hemo.tpr_tone == pytest.approx(tpr_before, rel=0.01)
    assert asys.hemo.blood_volume <= bv_before + 1.0


def test_hfref_cpr_keeps_passive_lap_equilibrated(engine_factory, advance_time):
    """HFrEF during VFIB CPR keeps passive LAP equilibrated without severe coronary supply collapse."""
    hf = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, heart_failure="hfref",
    )
    hf.give_fluid(500.0)
    hf.set_rhythm("VFIB")
    hf.set_chest_compressions(True)
    advance_time(hf, 60.0, dt=1.0, monitors=False)
    assert hf.hemo.state.lap < 24.0
    assert hf.hemo.coronary.supply_demand_ratio > 0.65


@pytest.mark.clinical
def test_variable_cpr_quality_scales_output_rap_cpp_and_etco2(engine_factory, advance_time, shock_succeeds):
    """Shallow depth cuts EtCO2/CO (Sheak 2015), leaning raises RAP and cuts CPP (porcine
    Yannopoulos 2005; Zuercher 2010), and slow/overly rapid rates degrade output (canine Feneley 1988; Meaney 2013).
    """
    base = _vf_engine(engine_factory, shock_succeeds)
    advance_time(base, 15.0, dt=1.0, monitors=False)

    def run_cpr(*, rate=110.0, depth_cm=5.5, recoil=1.0):
        eng = copy.deepcopy(base)
        eng.set_chest_compressions(True, rate=rate, depth_cm=depth_cm, recoil=recoil)
        advance_time(eng, 80.0, dt=1.0, monitors=False)
        advance_time(eng, 10.0, dt=1.0, monitors=True)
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


@pytest.mark.invariant
def test_cpr_leaning_monotonicity_across_recoil():
    """CPR forward output and coronary perfusion pressure increase monotonically across recoil [0, 1]."""
    prev_co = -math.inf
    prev_cpp = -math.inf
    for rec in (0.0, 0.25, 0.5, 0.75, 1.0):
        co_f, pulse_f, leaning_rap = compression_quality_factors(110.0, 5.5, rec)
        sbp, dbp = compression_pressures(
            28.0 * co_f, 10.0 + leaning_rap, pulse_scale=pulse_f, leaning_rap=leaning_rap,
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
    advance_time(base_pcv, 30.0, dt=0.2, monitors=False)
    pcv_ppeak_0, pcv_vt_0 = base_pcv.state.paw_peak, base_pcv.state.vt
    cpr_pcv = copy.deepcopy(base_pcv)
    cpr_pcv.set_chest_compressions(True)
    advance_time(cpr_pcv, 30.0, dt=0.2, monitors=False)
    assert cpr_pcv.state.paw_peak > pcv_ppeak_0 + 10.0
    assert cpr_pcv.state.vt < 0.90 * pcv_vt_0

    vcv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7), start=True)
    vcv.set_rhythm("ASYSTOLE")
    vcv.set_vent_settings(mode="VCV", rr=12, vt=0.50, peep=5.0, ie="1:2", p_max=40.0)
    vcv.set_chest_compressions(True)
    advance_time(vcv, 30.0, dt=0.2, monitors=False)
    assert vcv.vent.pressure_limited
    vcv.set_vent_settings(mode="VCV", rr=12, vt=0.50, peep=5.0, ie="1:2", p_max=60.0)
    advance_time(vcv, 20.0, dt=0.2, monitors=False)
    assert not vcv.vent.pressure_limited
    assert 450.0 < vcv.state.vt < 560.0


@pytest.mark.clinical
def test_cpr_peep_airway_closure_obesity_and_thoracic_distension(engine_factory, advance_time):
    """PEEP-dependent airway closure, obesity closing pressure, and thoracic distension
    recoil timing during CPR (Grieco 2019a; Lesimple 2022)."""
    base_std = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7), start=True)
    base_obese = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.2, rng_seed=7), start=True, weight=110, height=170,
    )

    def cpr_exp_metrics(peep: float, vt: float = 0.50, bronch: float = 0.0, *, obese: bool = False):
        eng = copy.deepcopy(base_obese if obese else base_std)
        if bronch > 0.0:
            eng.set_bronchospasm(bronch)
        eng.set_rhythm("ASYSTOLE")
        eng.set_vent_settings(mode="VCV", rr=10, vt=vt, peep=peep, ie="1:5", p_max=65.0)
        eng.set_chest_compressions(True)
        advance_time(eng, 36.0, dt=1.0, monitors=False)
        advance_time(eng, 4.0, dt=0.2, monitors=True)
        eng.output_buffer.clear()
        advance_time(eng, 6.0, dt=0.2, monitors=True)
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
    dpaw_ob5, aoi_ob5, _, _, _ = cpr_exp_metrics(5.0, obese=True)
    dpaw_ob10, aoi_ob10, _, _, _ = cpr_exp_metrics(10.0, obese=True)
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
    psv_high = copy.deepcopy(psv_low)
    psv_low.set_vent_settings(mode="PSV", rr=10, vt=0.50, ie="1:2", p_support=8.0, p_insp=15.0, peep=5.0, trigger=3.0)
    psv_low.set_chest_compressions(True)
    advance_time(psv_low, 30.0, dt=0.2, monitors=False)
    assert psv_low.state.rr > 40.0

    psv_high.set_vent_settings(mode="PSV", rr=10, vt=0.50, ie="1:2", p_support=8.0, p_insp=15.0, peep=5.0, trigger=20.0)
    psv_high.set_chest_compressions(True)
    advance_time(psv_high, 30.0, dt=0.2, monitors=False)
    advance_time(psv_high, 10.0, dt=0.2, monitors=True)
    assert psv_high.state.rr == pytest.approx(10.0, abs=1.5)
    assert psv_high.state.etco2_signal_valid


@pytest.mark.invariant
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
def test_transcutaneous_pacing_capture_threshold_and_demand_inhibition(engine_factory, advance_time):
    """Temporary pacing models capture thresholds (Zoll 1985) and demand inhibition above set rate."""
    asys = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    asys.set_rhythm("ASYSTOLE")
    advance_time(asys, 5.0, dt=1.0)
    asys.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=30.0)
    advance_time(asys, 2.0, dt=1.0)
    assert not asys.state.pacing_capture
    assert asys.state.co == 0.0
    assert "Asystole" in asys.state.alarms
    assert max(s.ecg_voltage for s in asys.output_buffer) > 1.0

    asys.set_pacing(output_ma=80.0)
    advance_time(asys, 5.0, dt=1.0)
    assert asys.state.pacing_capture
    assert asys.state.hr == pytest.approx(75.0, abs=0.5)
    assert asys.state.co > 2.5 and asys.state.map > 45.0
    assert "Asystole" not in asys.state.alarms
    assert displayed_rhythm(
        asys.hemo.state.rhythm_type, asys.hemo.coronary.energy_failure,
        paced_mode=asys.state.pacing_mode, paced_capture=asys.state.pacing_capture,
    ) == "Paced (VVI)"

    demand = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    advance_time(demand, 5.0, dt=1.0, monitors=False)
    assert demand.state.hr > 65.0
    demand.set_pacing(mode="ddd", route="epicardial", rate_bpm=50.0, output_ma=10.0)
    advance_time(demand, 2.0, dt=1.0, monitors=False)
    assert not demand.state.pacing_capture and demand.pacemaker.status.inhibited


@pytest.mark.clinical
def test_vvi_atrial_kick_loss_and_rapid_pacing_co_plateau(engine_factory, advance_time):
    """VVI pacing loses atrial kick at normal filling pressure (Greenberg 1979) and rapid pacing
    plateaus then declines cardiac output (Ross 1965; Tweed 1972)."""
    brady = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    brady.set_rhythm("SINUS_BRADY")
    advance_time(brady, 30.0, dt=1.0, monitors=False)
    brady_co = brady.state.co

    ddd = copy.deepcopy(brady)
    vvi = copy.deepcopy(brady)
    ddd.set_pacing(mode="ddd", route="epicardial", rate_bpm=80.0, output_ma=10.0)
    vvi.set_pacing(mode="vvi", route="epicardial", rate_bpm=80.0, output_ma=10.0)
    advance_time(ddd, 20.0, dt=1.0, monitors=False)
    advance_time(vvi, 20.0, dt=1.0, monitors=False)
    assert ddd.state.co > brady_co + 0.4
    sv_drop_normal = 1.0 - vvi.state.sv / ddd.state.sv
    assert 0.14 <= sv_drop_normal <= 0.28

    p80 = copy.deepcopy(ddd)
    p120 = copy.deepcopy(ddd)
    p150 = copy.deepcopy(ddd)
    p120.set_pacing(rate_bpm=120.0)
    p150.set_pacing(rate_bpm=150.0)
    advance_time(p80, 90.0, dt=1.0, monitors=False)
    advance_time(p120, 90.0, dt=1.0, monitors=False)
    advance_time(p150, 90.0, dt=1.0, monitors=False)
    assert p120.state.sv < p80.state.sv * 0.78
    assert abs(p120.state.co / p80.state.co - 1.0) < 0.15
    assert p150.state.co < p80.state.co * 0.94


@pytest.mark.clinical
def test_pacing_induced_cad_ischemia_and_wide_qrs_st_blanking(engine_factory, advance_time):
    """Rapid atrial pacing precipitates demand ischemia in CAD (Hogue 1996), and wide-QRS VVI
    blanks automated ST-segment display."""
    cad = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, coronary_flow_reserve=1.2,
    )
    cad.set_rhythm("SINUS_BRADY")
    cad.start_disturbance("stim_sustained_surgery")
    advance_time(cad, 30.0, dt=1.0, monitors=False)
    cad.set_pacing(mode="aai", route="epicardial", rate_bpm=65.0, output_ma=10.0)
    advance_time(cad, 60.0, dt=1.0, monitors=False)
    isch_65 = cad.state.myocardial_ischemia
    sd_65 = cad.state.coronary_supply_demand_ratio
    cad.set_pacing(rate_bpm=110.0)
    advance_time(cad, 60.0, dt=1.0, monitors=False)
    assert cad.state.coronary_supply_demand_ratio < sd_65 - 0.15
    assert cad.state.myocardial_ischemia > isch_65 + 0.08
    assert cad.state.st_depression_mv > 0.02
    cad.set_pacing(mode="vvi", rate_bpm=110.0)
    advance_time(cad, 2.0, dt=1.0, monitors=False)
    assert cad.state.st_depression_mv == 0.0


@pytest.mark.clinical
def test_afib_vvi_capture_avoids_double_atrial_kick_penalty(engine_factory, advance_time):
    """Regular AFib VVI capture avoids double-penalizing atrial-kick loss (Clark 1997)."""
    af = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=True)
    af.set_rhythm("AFIB")
    advance_time(af, 20.0, dt=0.5, monitors=False)
    sv_afib = af.state.sv
    af_hr = af.state.hr
    af.set_pacing(mode="vvi", route="epicardial", rate_bpm=max(110.0, round(af_hr) + 12.0), output_ma=10.0)
    advance_time(af, 15.0, dt=0.5, monitors=False)
    assert af.state.pacing_capture
    assert af.state.sv > sv_afib * 0.72


def test_ecg_pacing_spikes_detected_across_rates(engine_factory, advance_time):
    """ECG pacing impulse spikes are reliably rendered across 60 to 120 bpm."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    base.set_rhythm("ASYSTOLE")
    for rate in (60.0, 75.0, 80.0, 100.0, 120.0):
        spk = copy.deepcopy(base)
        spk.set_pacing(mode="vvi", route="epicardial", rate_bpm=rate, output_ma=10.0)
        spk.output_buffer.clear()
        advance_time(spk, 4.0, dt=0.5)
        peaks = sum(1 for s in spk.output_buffer if s.ecg_voltage > 1.2)
        expected_min = max(2, int(rate / 60.0 * 4.0) - 2)
        assert peaks >= expected_min, f"Missed pacing spikes at {rate} bpm: {peaks}"


@pytest.mark.invariant
def test_paced_asystole_sync_shock_and_unpaced_rejection(engine_factory, advance_time):
    """Captured paced asystole supports synchronized shocks on paced R-waves while unpaced asystole rejects sync."""
    paced_asys = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    paced_asys.set_rhythm("ASYSTOLE")
    paced_asys.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=10.0)
    advance_time(paced_asys, 4.0, dt=0.5, monitors=False)
    assert paced_asys.state.pacing_capture
    paced_asys.charge_defibrillator()
    advance_time(paced_asys, CHARGE_TIME_S + 0.5, dt=0.5, monitors=False)
    assert paced_asys.defibrillate(synchronized=True) == ShockResult.PENDING
    advance_time(paced_asys, 1.5, dt=0.1, monitors=False)
    assert paced_asys.defibrillator.status(paced_asys.state.time) != "waiting_for_r"
    assert paced_asys.hemo.rhythm_type == RhythmType.ASYSTOLE

    paced_asys.set_pacing(mode="off")
    paced_asys.charge_defibrillator()
    advance_time(paced_asys, CHARGE_TIME_S + 0.5, dt=0.5, monitors=False)
    assert paced_asys.defibrillate(synchronized=True) == ShockResult.NOT_DELIVERED


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("case", "cfg_kw", "eval_kw", "expected"),
    [
        ("vvi_rejects_vtach", dict(mode="vvi", route="epicardial", rate_bpm=90.0, output_ma=15.0),
         dict(intrinsic_rhythm=RhythmType.VTACH, intrinsic_hr=170.0), dict(captured=False)),
        ("vvi_rejects_svt", dict(mode="vvi", route="epicardial", rate_bpm=90.0, output_ma=15.0),
         dict(intrinsic_rhythm=RhythmType.SVT, intrinsic_hr=170.0), dict(captured=False)),
        ("aai_rejects_asystole", dict(mode="aai", route="epicardial", rate_bpm=80.0, output_ma=15.0),
         dict(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0), dict(captured=False)),
        ("aai_fails_hyperkalemic_av_block", dict(mode="aai", route="epicardial", rate_bpm=80.0, output_ma=15.0),
         dict(intrinsic_rhythm=RhythmType.SINUS_BRADY, intrinsic_hr=40.0, hyperkalemia_block=0.85),
         dict(captured=False)),
        ("doo_av_sync_sinus", dict(mode="doo", route="epicardial", rate_bpm=90.0, output_ma=15.0),
         dict(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=60.0), dict(captured=True, av_synchrony=True)),
        ("doo_no_av_sync_afib", dict(mode="doo", route="epicardial", rate_bpm=90.0, output_ma=15.0),
         dict(intrinsic_rhythm=RhythmType.AFIB, intrinsic_hr=80.0), dict(av_synchrony=False)),
        ("doo_ischemic_competition", dict(mode="doo", route="epicardial", rate_bpm=60.0, output_ma=15.0),
         dict(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=80.0, ischemia=0.8), dict(async_competition=True)),
        ("ddd_hyperkalemia_atrial_standstill", dict(mode="ddd", route="epicardial", rate_bpm=70.0, output_ma=10.0),
         dict(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=45.0, hyperkalemia_block=0.80),
         dict(captured=True, av_synchrony=False)),
        ("doo_hyperkalemia_atrial_standstill", dict(mode="doo", route="epicardial", rate_bpm=70.0, output_ma=10.0),
         dict(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=45.0, hyperkalemia_block=0.80),
         dict(captured=True, av_synchrony=False)),
    ],
)
def test_pacemaker_capture_and_synchrony_guards(case, cfg_kw, eval_kw, expected):
    """CardiacPacemaker enforces rhythm, AV-block, hyperkalemic atrial-standstill, and competition guards."""
    pm = CardiacPacemaker()
    pm.configure(**cfg_kw)
    st = pm.evaluate(**eval_kw)
    for field, val in expected.items():
        assert getattr(st, field) is val


@pytest.mark.invariant
def test_pacemaker_cardioplegia_inhibit_and_afib_exit_block_offsets():
    """VVI emits spikes during cardioplegia then inhibits on sinus recovery; DDD AFib exit-block
    spike offsets follow upper tracking rate."""
    pm_lat = CardiacPacemaker()
    pm_lat.configure(mode="vvi", route="epicardial", rate_bpm=70.0, output_ma=15.0)
    assert pm_lat.evaluate(
        intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, cardioplegia_arrest=True,
    ).delivering_spikes
    st_rec = pm_lat.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=80.0, cardioplegia_arrest=False)
    assert not st_rec.delivering_spikes and st_rec.inhibited

    pm_afib = CardiacPacemaker()
    pm_afib.configure(route="epicardial", mode="ddd", rate_bpm=70.0, output_ma=10.0, upper_tracking_rate_bpm=130.0)
    pm_afib.evaluate(intrinsic_rhythm=RhythmType.AFIB, intrinsic_hr=60.0, temp_c=25.0)
    offs = pm_afib.spike_offsets_s()
    assert len(offs) == 2
    assert (offs[1] - offs[0]) == pytest.approx(60.0 / 130.0, abs=1e-6)


@pytest.mark.invariant
def test_pacemaker_transcutaneous_mode_validation_and_discomfort_decay(engine_factory, advance_time):
    """Transcutaneous pacing rejects atrial/dual modes, applies discomfort hysteresis across small
    HR jitter, decays discomfort when switched off, and clears immediately on dt=None."""
    from anasim.core.runtime import evaluate_and_apply_pacemaker

    tc = CardiacPacemaker()
    tc.configure(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=100.0)
    s1 = tc.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=72.0, stimulus_tolerance=0.0)
    assert s1.captured and s1.discomfort_stress > 0.0
    s2 = tc.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=76.0, stimulus_tolerance=0.0)
    assert s2.discomfort_stress > 0.0

    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=59), start=True)
    for bad_mode in ("aai", "ddd", "doo"):
        with pytest.raises(ValueError):
            eng.set_pacing(mode=bad_mode, route="transcutaneous", rate_bpm=80.0, output_ma=80.0)

    eng.set_pacing(mode="vvi", rate_bpm=90.0, output_ma=40.0, route="transcutaneous")
    advance_time(eng, 30.0, dt=1.0, monitors=False)
    before = eng.pacemaker._smoothed_discomfort
    assert before > 0.20

    eng.set_pacing(mode="off")
    for _ in range(5):
        evaluate_and_apply_pacemaker(eng, dt=1.0, base_excess=0.0)
    after = eng.pacemaker._smoothed_discomfort
    assert 0.0 < after < before - 0.02

    evaluate_and_apply_pacemaker(eng, dt=None, base_excess=0.0)
    assert eng.pacemaker._smoothed_discomfort == 0.0


@pytest.mark.invariant
def test_zero_flow_arrest_pauses_active_hemorrhage(engine_factory, advance_time):
    """Zero-flow cardiac arrest halts active hemorrhage blood loss."""
    hem = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    hem.start_hemorrhage(300.0)
    hem.set_rhythm("ASYSTOLE")
    out0 = hem.hemo.total_blood_out_ml
    advance_time(hem, 10.0, dt=1.0, monitors=False)
    assert hem.hemo.total_blood_out_ml == pytest.approx(out0, abs=1e-6)


@pytest.mark.invariant
def test_transcutaneous_vvi_pacing_stability_and_step_size_invariance(engine_factory, advance_time):
    """Awake transcutaneous VVI pacing stays dt-consistent without step-rate chatter and captures
    bradycardia reliably without oscillating against the awake discomfort surge."""
    cap_fracs = []
    for dt in (0.1, 1.0):
        pe = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
        pe.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=120.0)
        caps = []
        for _ in range(round(60.0 / dt)):
            advance_time(pe, dt, dt=dt, monitors=False)
            caps.append(bool(pe.state.pacing_capture))
        transitions = sum(1 for a, b in pairwise(caps) if a != b)
        assert transitions < 20
        cap_fracs.append(sum(caps) / len(caps))
    assert abs(cap_fracs[0] - cap_fracs[1]) < 0.12

    brady = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=41), start=True)
    brady.set_rhythm("SINUS_BRADY")
    advance_time(brady, 10.0, dt=0.5, monitors=False)
    brady.set_pacing(mode="vvi", route="transcutaneous", rate_bpm=75.0, output_ma=80.0)
    hrs = []
    for _ in range(20):
        advance_time(brady, 0.5, dt=0.5, monitors=False)
        hrs.append(brady.state.hr)
    assert brady.state.pacing_capture and hrs[-1] >= 70.0
    assert max(abs(b - a) for a, b in pairwise(hrs[4:])) < 15.0


@pytest.mark.invariant
def test_async_pacing_competition_vf_step_size_invariance():
    """Asynchronous pacing R-on-T competition VF firing rate is invariant across dt=0.1 s and dt=2.0 s."""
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


@pytest.mark.invariant
def test_cpr_leaning_rap_remains_bounded_and_cuts_cbf(engine_factory, advance_time):
    """Complete CPR leaning keeps venous pressure bounded relative to DBP while cutting cerebral blood flow."""
    cpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=12), start=True)
    cpr.set_rhythm("VFIB")
    cpr_good = copy.deepcopy(cpr)
    cpr.set_chest_compressions(True, rate=110.0, depth_cm=5.5, recoil=0.0)
    cpr_good.set_chest_compressions(True, rate=110.0, depth_cm=5.5, recoil=1.0)
    advance_time(cpr, 10.0, dt=0.5, monitors=False)
    advance_time(cpr_good, 10.0, dt=0.5, monitors=False)
    assert cpr.hemo.state.venous_pressure <= cpr.state.dbp + 2.0
    assert cpr.state.map >= 5.0
    assert cpr.cerebral.last_cbf_ratio < cpr_good.cerebral.last_cbf_ratio * 0.55


@pytest.mark.invariant
def test_paused_rhythm_and_stop_disturbance_sync_state(engine_factory, advance_time):
    """Paused set_rhythm updates HR, SpO2, and alarms immediately, and stop_disturbance clears dist_* terms."""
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
    advance_time(paused, 10.0, dt=0.5, monitors=False)
    paused.stop()
    assert paused.hemo.dist_hr > 0.0 or paused.hemo.dist_svr > 0.0
    paused.stop_disturbance()
    assert paused.hemo.dist_hr == 0.0 and paused.hemo.dist_svr == 0.0 and paused.hemo.dist_sv == 0.0


@pytest.mark.clinical
def test_pacemaker_hypothermic_erp_and_exit_block():
    """Hypothermia lowers max ventricular capture rate (isolated rabbit hearts Dietrichs 2020;
    porcine Kudlicka 2015) and produces 2:1 exit block with extra pacing spikes."""
    pm = CardiacPacemaker()
    pm.configure(mode="vvi", route="epicardial", rate_bpm=140.0, output_ma=15.0)
    normo = pm.evaluate(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, temp_c=37.0)
    hypo = pm.evaluate(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, temp_c=28.0)
    assert normo.captured and hypo.captured
    assert hypo.paced_hr < normo.paced_hr - 15.0

    pm_eb = CardiacPacemaker()
    pm_eb.configure(mode="vvi", route="epicardial", rate_bpm=180.0, output_ma=15.0)
    eb_st = pm_eb.evaluate(intrinsic_rhythm=RhythmType.ASYSTOLE, intrinsic_hr=0.0, temp_c=26.0)
    assert eb_st.captured and eb_st.capture_ratio >= 2
    assert len(pm_eb.spike_offsets_s()) == eb_st.capture_ratio


def test_epicardial_pacing_recovers_primary_asystole(engine_factory, advance_time):
    """Epicardial VVI pacing with epinephrine restores coronary perfusion and recovers primary asystole."""
    paced_asy = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    paced_asy.set_rhythm("ASYSTOLE")
    advance_time(paced_asy, 16.0, dt=0.5, monitors=False)
    paced_asy.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=15.0)
    paced_asy.give_drug_bolus("epi", 1000.0)
    advance_time(paced_asy, 90.0, dt=0.5, monitors=False)
    assert paced_asy.hemo.rhythm_type == RhythmType.SINUS
    assert paced_asy.state.intrinsic_co > 2.0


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
def test_cpr_hyperventilation_lowers_cpp_aufderheide_2004_and_tan_2017(engine_factory, advance_time):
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

    advance_time(low_rr, 60.0, dt=0.5, monitors=False)
    advance_time(high_rr, 60.0, dt=0.5, monitors=False)
    assert high_rr.hemo.state.venous_pressure > low_rr.hemo.state.venous_pressure + 2.0
    cpp_low = low_rr.state.dbp - low_rr.hemo.state.venous_pressure
    cpp_high = high_rr.state.dbp - high_rr.hemo.state.venous_pressure
    assert cpp_high < cpp_low - 3.0
    assert high_rr.hemo.coronary.supply_demand_ratio < low_rr.hemo.coronary.supply_demand_ratio


@pytest.mark.invariant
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


@pytest.mark.invariant
def test_cpr_rap_rises_monotonically_with_peep(engine_factory, advance_time):
    """High PEEP raises CPR right-atrial pressure monotonically while preserving RAP <= DBP <= MAP."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=43), start=True)
    base.set_rhythm("VFIB")
    base.set_chest_compressions(True, rate=110.0, depth_cm=5.5, recoil=0.75)
    raps, dbps, maps = [], [], []
    for peep in (0.0, 8.0, 16.0, 20.0):
        eng = copy.deepcopy(base)
        eng.set_vent_settings(mode="VCV", rr=10.0, vt=0.50, peep=peep, ie="1:2")
        advance_time(eng, 25.0, dt=0.5, monitors=False)
        raps.append(eng.hemo.state.venous_pressure)
        dbps.append(eng.state.dbp)
        maps.append(eng.state.map)
        assert eng.hemo.state.venous_pressure <= eng.state.dbp <= eng.state.map
    assert raps[0] < raps[1] < raps[2] <= raps[3]
    assert maps[3] <= maps[0] + 1.0


@pytest.mark.clinical
def test_deep_hypothermia_preserves_myocardial_energy_floor():
    """Deep hypothermia (15 C) preserves myocardial energy reserve down to the 17% metabolic floor (canine Chitwood 1979)."""
    cor_norm = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    cor_cold = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    cor_deep = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    for _ in range(180):
        cor_norm.step(1.0, 0.0, 10.0, 10.0, 10.0, 13.5, 98.0, temp_c=37.0, cardioplegia_arrest=True, aortic_cross_clamp=True)
        cor_cold.step(1.0, 0.0, 10.0, 10.0, 10.0, 13.5, 98.0, temp_c=24.0, cardioplegia_arrest=True, aortic_cross_clamp=True)
        cor_deep.step(1.0, 0.0, 10.0, 10.0, 10.0, 13.5, 98.0, temp_c=15.0, cardioplegia_arrest=True, aortic_cross_clamp=True)
    assert cor_deep.energy_reserve > cor_cold.energy_reserve > cor_norm.energy_reserve


def test_toxic_asystole_recovery_preserved_after_post_shock_silence(engine_factory, advance_time):
    """Toxic electrical silence developing during post-shock asystole preserves toxic-asystole
    recovery so reversing toxicity with CPR restores sinus rhythm without epinephrine."""
    class _PostShockAsystoleRng:
        def random(self):
            return 0.75

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=44), start=True)
    eng._shock_rng = _PostShockAsystoleRng()
    eng.arrhythmias.rng = _NoRecurrence()
    eng.set_rhythm("VFIB")
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    eng.charge_defibrillator()
    advance_time(eng, CHARGE_TIME_S, dt=0.5, monitors=False)
    assert eng.defibrillate() == ShockResult.DELIVERED
    assert eng.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert eng.arrhythmias.post_shock_asystole

    # Severe bupivacaine LAST during post-shock asystole reaches full Na+ block while perfused by CPR.
    eng.set_chest_compressions(True)
    eng.trigger_last_crisis("bupivacaine", 350.0)
    advance_time(eng, 45.0, dt=0.5, monitors=False)
    assert eng.hemo.sodium_block >= 0.99
    assert not eng.arrhythmias.post_shock_asystole

    # Clearing toxicity during CPR restores sinus rhythm without requiring epinephrine.
    eng.stop_last_crisis()
    advance_time(eng, 60.0, dt=0.5, monitors=False)
    assert eng.state.epi_ce == 0.0
    assert eng.hemo.rhythm_type == RhythmType.SINUS
    assert eng.state.co > 2.0


@pytest.mark.clinical
@pytest.mark.parametrize("mode", ["VCV", "PCV", "BAG"])
def test_cpr_capnography_retains_breath_history_across_modes(engine_factory, mode):
    """CPR chest-compression oscillations do not wipe EtCO2Readout breath history or latch
    false near-zero EtCO2 peaks during VCV, PCV, or BAG ventilation (Leturiondo 2018)."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=45), start=True)
    eng.set_airway_mode("ETT")
    if mode == "BAG":
        eng.set_vent_power(False)
        eng.set_bag_mask_ventilation(True, rr=10.0, vt=0.5, p_max=45.0)
    elif mode == "VCV":
        eng.set_vent_settings(10.0, 0.5, 5.0, "1:2", mode="VCV")
    else:
        eng.set_vent_settings(10.0, 0.5, 5.0, "1:2", mode="PCV", p_insp=15.0)
    eng.set_rhythm("VFIB")
    eng.set_chest_compressions(True)
    min_et = 999.0
    max_consec = 0
    for step in range(120):
        eng.step(0.25)
        if step >= 32:
            min_et = min(min_et, eng.etco2_readout.value)
        max_consec = max(max_consec, eng.etco2_readout.consecutive_breaths_above(10.0))
    assert min_et > 10.0
    assert max_consec >= 4


@pytest.mark.invariant
def test_afib_vvi_pacing_stop_preserves_smooth_sv_transition(engine_factory, advance_time):
    """Disabling VVI pacing during atrial fibrillation avoids a sudden stroke-volume cliff."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=47), start=True)
    eng.set_rhythm("AFIB")
    advance_time(eng, 15.0, dt=0.25, monitors=False)
    eng.set_pacing(mode="vvi", route="epicardial", rate_bpm=140.0, output_ma=10.0)
    advance_time(eng, 10.0, dt=0.25, monitors=False)
    assert eng.state.pacing_capture
    sv_paced = eng.hemo.state.sv
    eng.set_pacing(mode="off")
    advance_time(eng, 0.25, dt=0.25, monitors=False)
    assert abs(eng.hemo.state.sv - sv_paced) < 8.0


@pytest.mark.invariant
def test_pacing_loss_of_capture_and_vasoconstricted_shock_arrest(engine_factory, advance_time):
    """Abrupt VTach during pacing drops SV immediately without holding the paced smoothing tail,
    and vasoconstricted pulseless shock flags cardiac arrest."""
    paced = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=48), start=True)
    paced.set_pacing(mode="ddd", route="epicardial", rate_bpm=90.0, output_ma=10.0)
    advance_time(paced, 10.0, dt=0.5, monitors=False)
    assert paced.state.pacing_capture
    sv_sinus = paced.state.sv
    paced.set_rhythm("VTACH")
    advance_time(paced, 0.5, dt=0.5, monitors=False)
    assert not paced.state.pacing_capture
    assert paced.state.sv < sv_sinus * 0.65
    assert paced.state.map < 55.0

    from anasim.core.runtime import _is_pulseless

    shock = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, maintenance_fluid_ml_hr=0.0, rng_seed=49),
        start=True,
    )
    shock.hemo.add_volume(-2300.0)
    advance_time(shock, 25.0, dt=0.5, monitors=False)
    assert 0.30 < shock.state.intrinsic_co <= 0.50
    assert shock.state.co > 0.30 and shock.state.map < 10.0 and (shock.state.sbp - shock.state.dbp) < 2.5
    assert _is_pulseless(shock, shock.hemo.state) is True
    advance_time(shock, 15.0, dt=0.5, monitors=False)
    assert shock.state.cardiac_arrest is True


@pytest.mark.invariant
def test_beating_heart_compressions_preserve_cad_hemodynamics(engine_factory, advance_time):
    """Compressions over a beating heart keep cpr_weight == 0, venous pressure at RAP, and CAD supply intact."""
    cad = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=50),
        start=True, coronary_flow_reserve=1.5,
    )
    advance_time(cad, 10.0, dt=0.5, monitors=False)
    cad_ctrl = copy.deepcopy(cad)
    cad.set_chest_compressions(True, recoil=0.2)
    advance_time(cad, 5.0, dt=0.5, monitors=False)
    advance_time(cad_ctrl, 5.0, dt=0.5, monitors=False)
    assert cad.hemo.state.cpr_weight == 0.0
    assert cad.hemo.state.venous_pressure == pytest.approx(cad.hemo.state.rap, abs=1e-6)
    assert cad.hemo.coronary.supply_demand_ratio == pytest.approx(
        cad_ctrl.hemo.coronary.supply_demand_ratio, abs=0.05,
    )


@pytest.mark.clinical
def test_crossley_2011_reade_2007_pacing_r_on_t_vulnerability_and_afib_utr():
    """Crossley 2011 / Reade 2007: asynchronous R-on-T VF scales with myocardial vulnerability
    and temporary DDD tracks AFib up to UTR (130 bpm)."""
    p = CardiacPacemaker()

    rng_h = np.random.default_rng(1)
    rng_i = np.random.default_rng(1)
    p.configure(route="epicardial", mode="VOO", rate_bpm=80.0, output_ma=10.0)
    p.evaluate(intrinsic_rhythm=RhythmType.SINUS, intrinsic_hr=72.0)
    vf_healthy = sum(p.step_competition_vf(1.0, rng_h, vulnerability=0.0) for _ in range(2000))
    vf_ischemic = sum(p.step_competition_vf(1.0, rng_i, vulnerability=0.9) for _ in range(2000))
    assert vf_ischemic >= 5
    assert vf_ischemic > max(1, vf_healthy) * 5

    p.configure(route="epicardial", mode="DDD", rate_bpm=70.0, output_ma=10.0, upper_tracking_rate_bpm=130.0)
    st_afib = p.evaluate(intrinsic_rhythm=RhythmType.AFIB, intrinsic_hr=85.0)
    assert st_afib.captured is True
    assert st_afib.afib_tracked is True
    assert st_afib.paced_hr == pytest.approx(130.0, abs=1.0)


def test_coronary_elevated_lap_worsens_type2_mi():
    """Elevated LAP reduces subendocardial perfusion reserve relative to normal LAP, and sustained
    severe demand ischemia depletes myocardial energy reserve."""
    cor_norm_lap = CoronaryModel(reserve=1.4, hr=70.0, map_mmhg=90.0, lap=8.0)
    cor_high_lap = CoronaryModel(reserve=1.4, hr=70.0, map_mmhg=90.0, lap=22.0)
    for step_idx in range(180):
        cor_norm_lap.step(
            dt=5.0, hr=135.0, sbp=85.0, dbp=42.0, lap=8.0,
            hb=9.0, saturation=92.0, hypoxia=0.1,
        )
        cor_high_lap.step(
            dt=5.0, hr=135.0, sbp=85.0, dbp=42.0, lap=22.0,
            hb=9.0, saturation=92.0, hypoxia=0.1,
        )
        if step_idx == 29:
            assert cor_high_lap.energy_reserve < cor_norm_lap.energy_reserve - 0.015
    assert cor_high_lap.energy_reserve < 0.85


@pytest.mark.invariant
def test_beating_heart_cpr_continuity_and_thermal_cerebral_blending(engine_factory, advance_time):
    """Beating-heart CPR does not inflate arterial MAP, _thermal_perfusion_weight varies smoothly
    across CO = 0.30 L/min, and cerebral perfusion pressure transitions continuously at cpr_weight -> 0+."""
    from anasim.core.runtime import _thermal_perfusion_weight

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=54), start=True)
    advance_time(eng, 5.0, dt=0.05)
    map_base = eng.state.art_map
    eng.set_chest_compressions(True)
    advance_time(eng, 5.0, dt=0.05)
    assert abs(eng.state.art_map - map_base) < 6.0

    # _thermal_perfusion_weight is continuous across the CO = 0.30 L/min pulseless boundary.
    t_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=55), start=True)
    base_hs = t_eng.hemo.state
    t_eng.hemo._cached_state = replace(base_hs, hr=80.0, map=35.0, co=0.301, sv=301.0 / 80.0)
    w_hi = _thermal_perfusion_weight(t_eng)
    t_eng.hemo._cached_state = replace(base_hs, hr=80.0, map=35.0, co=0.300, sv=300.0 / 80.0)
    w_lo = _thermal_perfusion_weight(t_eng)
    assert abs(w_hi - w_lo) < 0.05

    # Cerebral perfusion stays continuous across small positive vs zero cpr_weight during low-CO CPR.
    c0 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=56), start=True)
    c0.hemo.coronary.injury = 0.45
    advance_time(c0, 10.0, dt=0.5, monitors=False)
    c1 = copy.deepcopy(c0)
    c1.set_chest_compressions(True)
    advance_time(c0, 0.5, dt=0.5, monitors=False)
    advance_time(c1, 0.5, dt=0.5, monitors=False)
    assert c0.hemo.state.cpr_weight == 0.0
    assert 0.0 < c1.hemo.state.cpr_weight < 0.25
    assert abs(c1.cerebral.last_cbf_ratio - c0.cerebral.last_cbf_ratio) < 0.10


@pytest.mark.invariant
def test_pea_to_vf_logs_circulation_lost_once_and_ddd_tracks_av_block(engine_factory, advance_time):
    """Brief PEA degenerating into VF logs ACTION_CIRCULATION_LOST once, and DDD epicardial
    pacing P-tracks elevated atrial rates through severe AV block."""
    from anasim.core.action_log import ACTION_CIRCULATION_LOST

    pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=6), start=True)
    pea.hemo.blood_volume = 1200.0
    pea.hemo.invalidate_state_cache()
    advance_time(pea, 5.0, dt=0.5, monitors=False)
    assert not pea.state.cardiac_arrest
    pea.set_rhythm("VFIB")
    lost_n = sum(1 for r in pea.actions.records if r.action == ACTION_CIRCULATION_LOST)
    assert lost_n == 1

    ddd = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=58), start=True)
    ddd.hemo._rhythm_type = RhythmType.SINUS
    ddd.hemo.dist_hr = 30.0
    ddd.hemo._adenosine_av_block = 0.95
    ddd.set_pacing(mode="ddd", route="epicardial", rate_bpm=55.0, output_ma=10.0)
    assert ddd.pacemaker.status.captured and ddd.pacemaker.status.paced_hr > 65.0


@pytest.mark.invariant
def test_elective_va_ecmo_lv_vent_does_not_log_false_rosc_while_ecpr_does(engine_factory, advance_time):
    """Elective VA-ECMO + LV venting without prior arrest never logs ACTION_CIRCULATION_RESTORED or
    arms the post-ROSC epinephrine warning, while true ECPR still records mechanical and native ROSC."""
    from anasim.core.action_log import (
        ACTION_CIRCULATION_LOST,
        ACTION_CIRCULATION_RESTORED,
    )
    from anasim.core.clinical_actions import check_drug_administration

    elective = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=74), start=True)
    elective.start_va_ecmo(blood_flow_l_min=6.0, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
    elective.set_ecmo_lv_vent(2.0)
    advance_time(elective, 15.0, dt=0.5, monitors=False)
    elective.set_ecmo_lv_vent(0.0)
    advance_time(elective, 10.0, dt=0.5, monitors=False)
    assert not any(r.action == ACTION_CIRCULATION_LOST for r in elective.actions.records)
    assert not any(r.action == ACTION_CIRCULATION_RESTORED for r in elective.actions.records)
    assert elective._last_rosc_time == -math.inf
    fb = check_drug_administration(elective, "epi", amount=1000.0)
    assert fb is None or fb.code != "epinephrine_after_rosc"

    # True ECPR: arrest -> mechanical VA-ECMO restoration -> native ROSC.
    ecpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=75), start=True)
    ecpr.set_rhythm("ASYSTOLE")
    advance_time(ecpr, 20.0, dt=0.5, monitors=False)
    assert ecpr.state.cardiac_arrest is True
    ecpr.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(ecpr, 2.0, dt=0.5, monitors=False)
    restored_mech = [r for r in ecpr.actions.records if r.action == ACTION_CIRCULATION_RESTORED]
    assert len(restored_mech) == 1 and restored_mech[0].label == "mechanical"
    ecpr.set_rhythm("SINUS")
    advance_time(ecpr, 2.0, dt=0.5, monitors=False)
    restored_all = [r for r in ecpr.actions.records if r.action == ACTION_CIRCULATION_RESTORED]
    assert len(restored_all) == 2 and restored_all[-1].label == ""

    # Native ROSC is also logged if mechanical flow falls below 2.0 L/min as native rhythm recovers.
    ecpr_wean = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=76), start=True)
    ecpr_wean.set_rhythm("ASYSTOLE")
    advance_time(ecpr_wean, 20.0, dt=0.5, monitors=False)
    ecpr_wean.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(ecpr_wean, 2.0, dt=0.5, monitors=False)
    ecpr_wean.set_ecmo_flow(1.0)
    ecpr_wean.hemo.rhythm_type = RhythmType.SINUS
    advance_time(ecpr_wean, 1.0, dt=0.5, monitors=False)
    restored_wean = [r for r in ecpr_wean.actions.records if r.action == ACTION_CIRCULATION_RESTORED]
    assert len(restored_wean) == 2 and restored_wean[-1].label == "" and not ecpr_wean._awaiting_native_rosc
