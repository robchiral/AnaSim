"""Integrated adult clinical workflows and published/VitalDB benchmark replays; comments cite each bound's source."""

import copy
import itertools
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.physiology.disturbances import PROFILE_SPECS
from anasim.scenarios.oxygen_supply import create_oxygen_supply_failure

ADULT: dict[str, Any] = dict(age=45, weight=75, height=172, sex="male", baseline_map=95, baseline_hr=75)
OLDER: dict[str, Any] = dict(age=70, weight=72, height=168, sex="male", baseline_map=105, baseline_hr=70)
ELDERLY: dict[str, Any] = dict(age=75, weight=60, height=162, sex="male", baseline_map=106, baseline_hr=70)


def _stop_tiva(engine) -> None:
    engine.set_drug_rate("propofol", 0.0)
    engine.set_drug_rate("remi", 0.0)


def _first_time(engine, seconds, predicate, *, advance_time, monitors: bool = True):
    for elapsed in range(seconds + 1):
        if predicate(engine):
            return elapsed
        advance_time(engine, 1.0, dt=1.0, monitors=monitors)
    return None


def _ventilate(engine):
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(rr=12, vt=0.45, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    engine.set_fgf(1.0, 1.0)


def _run(engine_factory, advance_time, patient, events, seconds, *, dt: float = 1.0):
    """Awake MAP and HR, then MAP, HR, and SBP after each second."""
    engine = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1),
        start=True,
        **patient,
    )
    engine.set_airway_mode("Mask")
    engine.set_fgf(6.0, 0.0)
    advance_time(engine, 60.0, dt=dt, monitors=False)
    awake = engine.state.map, engine.state.hr
    pending, trace = sorted(events, key=lambda event: event[0]), []
    second = 0
    step_int = max(1, round(dt))
    while second < seconds:
        while pending and pending[0][0] <= second:
            pending.pop(0)[1](engine)
        step_s = min(step_int, seconds - second)
        if pending and second + step_s > pending[0][0]:
            step_s = max(1, round(pending[0][0]) - second)
        advance_time(engine, float(step_s), dt=float(step_s), monitors=False)
        sample = (engine.state.map, engine.state.hr, engine.state.sbp)
        trace.extend([sample] * step_s)
        second += step_s
    return awake, np.array(trace)


def _balanced(engine_factory, advance_time, patient, propofol, fentanyl, vaporizer):
    """Fentanyl, then propofol 2 min later; sevoflurane from 1.5 min after propofol."""
    weight = patient["weight"]
    return _run(
        engine_factory,
        advance_time,
        patient,
        [
            (0, lambda e: e.give_drug_bolus("fentanyl", fentanyl * weight)),
            (120, lambda e: e.give_drug_bolus("propofol", propofol * weight)),
            (130, lambda e: e.give_drug_bolus("roc", 0.6 * weight)),
            (210, lambda e: (_ventilate(e), e.set_vaporizer(vaporizer))),
        ],
        300,
    )


def _fall(awake, value):
    return 100.0 * (1.0 - value / awake)


def test_induction_reaches_hypnosis_and_neuromuscular_block(awake_engine, advance_time):
    """Label doses should reach BIS 40-60 and intubating block on time."""
    engine = awake_engine
    engine.set_airway_mode("Mask")
    advance_time(engine, 5.0, dt=0.1, monitors=False)

    # Propofol prescribing information: 2-2.5 mg/kg for induction in healthy adults.
    engine.give_drug_bolus("Propofol", 2.0 * engine.patient.weight)
    hypnosis_time = _first_time(
        engine, 120, lambda e: e.state.bis <= 60.0, advance_time=advance_time, monitors=False,
    )

    assert hypnosis_time is not None
    assert engine.state.map >= 60.0

    # Label: 0.6 mg/kg reaches intubating block (>=80% in median 1.0 min, range 0.4-6; deep block <5% TOF by 90 s).
    engine.give_drug_bolus("Rocuronium", 0.6 * engine.patient.weight)
    block_time = _first_time(
        engine, 90, lambda e: e.state.tof < 5.0, advance_time=advance_time, monitors=False,
    )

    assert block_time is not None
    assert 24 <= block_time <= 90


@pytest.mark.parametrize("maint_type", ["tiva", "balanced"])
@pytest.mark.parametrize("tci_enabled", [False, True], ids=["manual", "tci"])
def test_maintenance_requires_explicit_vasopressor_treatment(engine_factory, advance_time, maint_type, tci_enabled):
    """Maintenance holds depth without automatically treating hypotension."""
    engine = engine_factory(
        config=SimulationConfig(
            mode="steady_state",
            maint_type=maint_type,
            tci_enabled=tci_enabled,
            rng_seed=123,
        ),
        start=True,
    )
    # Hidden settling must not consume visible case time or totals.
    assert engine.state.time == 0.0
    assert engine.state.fluid_in_ml == engine.state.urine_out_ml == 0.0
    assert engine.state.temp_c == pytest.approx(37.0)
    assert engine.state.nibp_map == pytest.approx(engine.state.map, abs=1e-3)
    assert engine.get_drug_state("nore") == {"rate": 0.0, "target": 0.0, "is_tci": False}
    if maint_type == "balanced":
        assert engine.state.fi_sevo > 0.0
        assert 0.8 <= engine.state.mac_sevo <= 1.05
    bis_values = []
    map_values = []
    spontaneous_effort = []

    for _ in range(301):
        bis_values.append(engine.state.bis)
        map_values.append(engine.state.map)
        spontaneous_effort.append(engine.resp.state.effort_rr)
        advance_time(engine, 1.0, dt=1.0, monitors=False)

    # Ventilation to PaCO2 about 41 mmHg is below the apneic threshold,
    # 4-5 mmHg under the anesthetized resting PaCO2 (Hickey 1971).
    assert max(spontaneous_effort) == 0.0

    # NICE gives BIS 40-60 as the target range during general anesthesia.
    assert min(bis_values) >= 40.0
    assert max(bis_values) <= 60.0
    # Compare whole 5 s ventilator cycles, preserving respiratory MAP variation.
    cycle_maps = [sum(map_values[i:i + 5]) / 5.0 for i in range(0, 300, 5)]
    assert max(cycle_maps) - min(cycle_maps) < 5.0
    assert engine.get_drug_state("nore")["rate"] == 0.0
    # Unstimulated maintenance settles at least 20% below baseline, as
    # before incision (VitalDB TIVA median 29%; Ebert 1995: 0.83 MAC
    # sevoflurane lowered MAP 29%); the learner treats it.
    assert 50.0 <= min(map_values) <= max(map_values) < 0.8 * engine.patient.baseline_map
    engine.set_drug_rate("nore", 5.0)
    advance_time(engine, 200.0, dt=2.0, monitors=False)
    assert engine.state.map >= max(65.0, max(map_values))
    assert engine.get_drug_state("nore")["rate"] == pytest.approx(5.0)


def test_tiva_emergence_recovers_ventilation_and_wakefulness(anesthetized_engine, advance_time):
    """TIVA washout should recover breathing and wakefulness within 20 minutes."""
    engine = anesthetized_engine
    assert 40.0 <= engine.state.bis <= 60.0
    shunt = engine.aeration.shunt_fraction

    _stop_tiva(engine)
    ventilation_time = None
    bis_70_time = None
    bis_80_time = None

    for step_idx in range(601):
        elapsed = step_idx * 2
        # Withdraw controlled breaths once hypnosis clears and effort
        # returns, then assess unassisted ventilation through the ETT.
        if engine.state.bis > 70.0 and engine.resp.state.mv > 1.0:
            engine.set_vent_power(False)
        if engine.resp.state.mv > 3.0 and ventilation_time is None:
            ventilation_time = elapsed
        if engine.state.bis > 70.0 and bis_70_time is None:
            bis_70_time = elapsed
        if engine.state.bis > 80.0 and bis_80_time is None:
            bis_80_time = elapsed
        if ventilation_time is not None and bis_70_time is not None and bis_80_time is not None:
            break
        advance_time(engine, 2.0, dt=2.0, monitors=False)

    # Published propofol-remifentanil recovery studies report spontaneous
    # respiration and eye opening in roughly 4-15 minutes, depending on dose.
    assert ventilation_time is not None and 180 <= ventilation_time <= 900
    assert bis_70_time is not None and 180 <= bis_70_time <= 900
    assert bis_80_time is not None and bis_80_time <= 1200
    # Atelectasis from induction persists after emergence (Benoît 2002).
    assert engine.aeration.shunt_fraction >= shunt


def test_class_iii_hemorrhage_and_blood_rescue(anesthetized_engine, advance_time):
    """A 30-40% loss should cause shock; hemostasis and blood should restore pressure."""
    engine = anesthetized_engine
    initial_volume = engine.hemo.blood_volume
    initial_v1 = engine.pk["propofol"].v1
    initial_cp = engine.state.propofol_cp
    baseline_hr = engine.state.hr

    engine.start_hemorrhage(500.0)
    advance_time(engine, 180.0, dt=2.0, monitors=False)
    engine.stop_hemorrhage()

    loss_fraction = (initial_volume - engine.hemo.blood_volume) / initial_volume
    shock_map = engine.state.map
    assert 0.30 <= loss_fraction <= 0.40
    # Propofol and remifentanil blunt the tachycardia.
    assert engine.state.hr > baseline_hr + 5.0
    assert engine.state.sbp < 90.0
    assert shock_map >= 20.0
    # Propofol's central volume exceeds blood volume, so it loses the shed volume.
    assert initial_v1 - engine.pk["propofol"].v1 == pytest.approx(
        (initial_volume - engine.hemo.blood_volume) / 1000.0, rel=0.05
    )
    # Lower clearance raises exposure (porcine Johnson 2003); shed blood also removes drug.
    assert engine.state.propofol_cp > initial_cp

    engine.give_blood(600.0)
    engine.give_fluid(500.0)
    advance_time(engine, 600.0, dt=2.0, monitors=False)

    # The European major-bleeding guideline uses SBP 80-90 mmHg as the
    # restricted-resuscitation target until bleeding is controlled.
    assert engine.state.map >= 60.0
    assert engine.state.map > shock_map + 30.0
    assert engine.state.sbp >= 80.0


@pytest.mark.clinical
def test_stepwise_blood_loss_matches_awake_response_johnson_2014(engine_factory, advance_time):
    """Johnson 2014: awake men bled 1 L (17%) in 333 mL steps at ~41 mL/min keep MAP within 2%
    with HR +14%, SV -20%, and TPR +8%."""
    engine = engine_factory(start=True, age=32, height=185, weight=91, baseline_hr=59, baseline_map=91)
    engine.set_continuous_fluid_rate(0.0)
    advance_time(engine, 60.0, dt=5.0, monitors=False)
    before = engine.state.map, engine.state.hr, engine.state.sv, engine.state.svr
    for _ in range(3):
        engine.start_hemorrhage(41.0)
        advance_time(engine, 333.0 / 41.0 * 60.0, dt=5.0, monitors=False)
        engine.stop_hemorrhage()
        advance_time(engine, 300.0, dt=5.0, monitors=False)
    map_change, hr_change, sv_change, svr_change = (
        now / then - 1.0 for now, then in zip(
            (engine.state.map, engine.state.hr, engine.state.sv, engine.state.svr), before, strict=True,
        )
    )
    assert abs(map_change) < 0.05
    assert 0.08 < hr_change < 0.22
    assert -0.26 < sv_change < -0.14
    assert 0.03 < svr_change < 0.13


@pytest.mark.clinical
def test_stepwise_blood_loss_under_volatile_n2o_pizov_2012(engine_factory, advance_time):
    """Pizov 2012 (n=118): 20% ECBV withdrawal under volatile (~0.4 MAC) + 50% N2O leaves HR nearly flat."""
    pizov = engine_factory(start=True, age=60, height=172, weight=77, baseline_hr=73, baseline_map=88)
    pizov.set_continuous_fluid_rate(0.0)
    pizov.set_airway_mode("ETT")
    pizov.set_vent_settings(mode="VCV", rr=10.0, vt=0.55, peep=5.0, ie="1:2")
    pizov.set_vent_power(True)
    pizov.set_fgf(2.0, 0.0, 2.0)
    pizov.set_vaporizer(0.8)
    pizov.give_drug_bolus("fentanyl", 1.5 * 77.0)
    advance_time(pizov, 900.0, dt=10.0, monitors=False)
    pizov_hr0, pizov_map0 = pizov.state.hr, pizov.state.map
    pizov_step = 0.02 * pizov.hemo.blood_volume
    for _ in range(10):
        pizov.start_hemorrhage(pizov_step / 3.0)
        advance_time(pizov, 180.0, dt=10.0, monitors=False)
        pizov.stop_hemorrhage()
    assert abs(pizov.state.hr - pizov_hr0) <= 6.0
    assert pizov.state.map < pizov_map0 - 5.0


@pytest.mark.clinical
def test_stepwise_blood_loss_under_sevoflurane_kungys_2009(engine_factory, advance_time):
    """Kungys 2009 (n=25): 15% EBV withdrawal under sevoflurane + fentanyl keeps HR flat while CO falls."""
    kungys = engine_factory(start=True, age=59, height=176, weight=93, baseline_hr=72, baseline_map=88)
    kungys.set_continuous_fluid_rate(0.0)
    kungys.set_airway_mode("ETT")
    kungys.set_vent_settings(mode="VCV", rr=12.0, vt=0.65, peep=5.0, ie="1:2")
    kungys.set_vent_power(True)
    kungys.set_fgf(2.0, 2.0, 0.0)
    kungys.set_vaporizer(2.0)
    kungys.give_drug_bolus("fentanyl", 150.0)
    kungys.give_drug_bolus("roc", 93.0)
    kungys.set_drug_rate("roc", 10.0)
    advance_time(kungys, 900.0, dt=10.0, monitors=False)
    kungys_hr0, kungys_co0 = kungys.state.hr, kungys.state.co
    kungys_step = 0.05 * kungys.hemo.blood_volume
    for _ in range(3):
        kungys.start_hemorrhage(kungys_step / 5.0)
        advance_time(kungys, 300.0, dt=10.0, monitors=False)
        kungys.stop_hemorrhage()
        advance_time(kungys, 300.0, dt=10.0, monitors=False)
    assert -6.0 <= kungys.state.hr - kungys_hr0 <= 3.0
    assert 0.72 * kungys_co0 < kungys.state.co < 0.94 * kungys_co0


@pytest.mark.clinical
def test_stepwise_blood_loss_under_tiva_ebert_1992_sellgren_1994(engine_factory, advance_time):
    """Propofol baroreflex blunting (Ebert 1992; Sellgren 1994) applied to propofol-remifentanil
    TIVA hemorrhage: HR stays flat through 20% EBV loss and rises modestly at 30% EBV loss."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    engine.set_continuous_fluid_rate(0.0)
    advance_time(engine, 30.0, dt=5.0, monitors=False)
    baseline_hr, baseline_map = engine.state.hr, engine.state.map
    step_ml = 0.1 * engine.hemo.blood_volume
    hr_at_20 = 0.0
    for step_idx in range(3):
        engine.start_hemorrhage(step_ml / 4.0)
        advance_time(engine, 240.0, dt=10.0, monitors=False)
        engine.stop_hemorrhage()
        advance_time(engine, 1560.0, dt=10.0, monitors=False)
        if step_idx == 1:
            hr_at_20 = engine.state.hr
    assert abs(hr_at_20 - baseline_hr) <= 4.0
    assert 1.04 * baseline_hr < engine.state.hr < 1.25 * baseline_hr
    assert 0.65 * baseline_map < engine.state.map < 0.9 * baseline_map


@pytest.mark.clinical
def test_age_blunts_reflex_tachycardia(engine_factory, advance_time):
    """Older adults have a smaller compensatory HR rise (Laitinen 2004)."""
    rises = {}
    for age in (30, 68):
        engine = engine_factory(start=True, age=age)
        engine.set_continuous_fluid_rate(0.0)
        advance_time(engine, 30.0, dt=2.0, monitors=False)
        baseline_hr, initial_volume = engine.state.hr, engine.hemo.blood_volume
        engine.start_hemorrhage(100.0)
        while engine.hemo.blood_volume > 0.8 * initial_volume:
            advance_time(engine, 2.0, dt=2.0, monitors=False)
        engine.stop_hemorrhage()
        advance_time(engine, 300.0, dt=2.0, monitors=False)
        rises[age] = engine.state.hr - baseline_hr

    assert rises[30] > 5.0
    assert 0.6 < rises[68] / rises[30] < 0.9


@pytest.mark.clinical
def test_awake_hemorrhage_follows_atls_classes(awake_engine, advance_time):
    """ATLS / Xiang 2018 / Reisner 2018: SBP stays normal with modest HR
    (<100 bpm) at 20% blood loss, rises into tachycardic compensation (100-135 bpm)
    by 35-45% loss, and falls below 90 mmHg in severe hemorrhage."""
    engine = awake_engine
    baseline_map = engine.state.map
    initial_volume = engine.hemo.blood_volume
    engine.start_hemorrhage(100.0)

    def bleed_to(loss_fraction):
        while engine.hemo.blood_volume > (1.0 - loss_fraction) * initial_volume:
            advance_time(engine, 2.0, dt=2.0, monitors=False)
        return engine.state.sbp, engine.state.map, engine.state.hr

    sbp, map_val, hr_20 = bleed_to(0.20)
    assert sbp >= 100.0
    assert map_val >= 0.85 * baseline_map
    assert hr_20 < 100.0
    sbp, _, hr = bleed_to(0.45)
    assert sbp < 90.0
    assert 100.0 < hr < 140.0


def test_septic_shock_and_guideline_resuscitation(anesthetized_engine, advance_time):
    """Sepsis should produce warm shock that fluid and norepinephrine reverse."""
    engine = anesthetized_engine
    baseline_svr = engine.state.svr
    baseline_milrinone_clearance = engine.pk["milri"].cl1
    baseline_fentanyl_clearance = engine.pk["fentanyl"].cl1

    engine.start_sepsis()
    advance_time(engine, 600.0, dt=2.0, monitors=False)

    assert engine.state.hr > 90.0
    assert engine.state.map < 65.0
    assert engine.state.svr < baseline_svr * 0.75
    # Hypotension slows renal milrinone clearance while flow-limited
    # hepatic fentanyl clearance follows the raised cardiac output.
    assert engine.pk["milri"].cl1 < 0.9 * baseline_milrinone_clearance
    assert engine.pk["fentanyl"].cl1 > baseline_fentanyl_clearance

    # Surviving Sepsis Campaign: 30 mL/kg crystalloid, norepinephrine first,
    # and an initial MAP target of 65 mmHg.
    engine.give_fluid(30.0 * engine.patient.weight)
    engine.set_drug_rate("nore", 15.0)
    advance_time(engine, 900.0, dt=2.0, monitors=False)

    assert engine.state.map >= 65.0


@pytest.mark.clinical
def test_anaphylaxis_plasma_escape_hemoconcentration_and_colloid_recovery(engine_factory, advance_time):
    """Fisher 1986 (n = 22, Table 3): plasma escape during anaphylaxis causes
    up to ~35% blood-volume loss within 10 min without red-cell loss,
    raising Hb sharply until source control and volume replacement restore it.
    """
    untreated = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="tiva", rng_seed=1, maintenance_fluid_ml_hr=0.0
        ),
        start=True,
        age=45,
        weight=70,
        height=170,
        baseline_hb=14.0,
    )
    treated = copy.deepcopy(untreated)
    advance_time(untreated, 30.0, dt=2.0, monitors=False)
    model = untreated.hemo
    bv0 = model.blood_volume
    rbc0 = model.red_cell_volume_ml
    uop0 = model.total_urine_out_ml
    osm0 = model.total_osmotic_plasma_shift_ml
    untreated.start_anaphylaxis()
    advance_time(untreated, 600.0, dt=2.0, monitors=False)

    bv_loss_frac = 1.0 - model.blood_volume / bv0
    assert 0.18 <= bv_loss_frac <= 0.35
    assert model.red_cell_volume_ml == pytest.approx(rbc0, rel=1e-6)
    assert untreated.state.hb_g_dl > 17.0
    assert untreated.state.map < 55.0
    assert (
        model.blood_volume + model.total_third_space_ml + model.lung_water_ml
        + model.crystalloid.interstitial_ml + (model.total_urine_out_ml - uop0)
        - (model.total_osmotic_plasma_shift_ml - osm0)
    ) == pytest.approx(bv0, abs=1e-3)

    # Prolonged untreated shock approaches a <=40% BV0 ceiling over 60 min without unbounded drain.
    advance_time(untreated, 3000.0, dt=10.0, monitors=False)
    assert 0.20 <= 1.0 - model.blood_volume / bv0 <= 0.42
    assert untreated.state.hb_g_dl < 25.0

    treated.fluid_infusion_rate_ml_min = 250.0
    treated.start_anaphylaxis()
    advance_time(treated, 180.0, dt=2.0, monitors=False)
    hb_hemoconcentrated = treated.state.hb_g_dl
    assert hb_hemoconcentrated > 14.5

    treated.give_drug_bolus("epi", 100.0)
    treated.set_drug_rate("epi", 8.0)
    treated.give_fluid(1000.0)
    advance_time(treated, 300.0, dt=2.0, monitors=False)
    treated.stop_anaphylaxis()
    treated.give_albumin(1500.0)
    advance_time(treated, 900.0, dt=2.0, monitors=False)

    assert treated.state.map >= 65.0
    assert 13.3 <= treated.state.hb_g_dl < hb_hemoconcentrated - 0.3


@pytest.mark.clinical
@pytest.mark.parametrize("heart_failure", ["none", "hfref"])
def test_septic_shock_norepinephrine_preload_output_and_weaning(engine_factory, advance_time, heart_failure):
    """Hamzaoui 2010 (n = 105), Carelli 2026 (n = 30), and Persichini 2012
    (n = 16): norepinephrine restores septic MAP while raising MCFP, RAP,
    SV, and CI without adding tachycardia, and weaning reverses each change.
    """
    engine = engine_factory(
        config=SimulationConfig(
            mode="steady_state",
            maint_type="tiva",
            rng_seed=1,
            maintenance_fluid_ml_hr=300.0,
        ),
        start=True,
        age=65,
        weight=75,
        height=172,
        sex="male",
        heart_failure=heart_failure,
    )
    engine.set_vent_settings(mode="VCV", vt=0.45, rr=20, peep=6, ie="1:2")
    engine.start_sepsis()
    advance_time(engine, 900.0, dt=2.0, monitors=False)

    bsa = engine.patient.bsa
    pre_map = engine.state.map
    pre_hr = engine.state.hr
    pre_ci = engine.state.co / bsa
    pre_sv = engine.state.sv
    pre_mcfp = engine.hemo.state.mcfp
    pre_rap = engine.hemo.state.rap
    assert pre_map < 62.0

    engine.set_drug_rate("nore", 0.24 * 75.0)
    advance_time(engine, 600.0, dt=2.0, monitors=False)
    mid_map = engine.state.map
    mid_hr = engine.state.hr
    mid_ci = engine.state.co / bsa
    mid_sv = engine.state.sv
    mid_mcfp = engine.hemo.state.mcfp
    mid_rap = engine.hemo.state.rap

    assert mid_map >= 65.0
    assert mid_mcfp > pre_mcfp + 0.8
    assert mid_rap > pre_rap + 0.2
    assert mid_sv > pre_sv + 4.0
    assert mid_ci > pre_ci * 1.08
    assert mid_hr <= pre_hr + 2.0

    # Carelli 2026: doubling NE raises MAP, CVP, and SV even in reduced LVEF.
    engine.set_drug_rate("nore", 0.50 * 75.0)
    advance_time(engine, 600.0, dt=2.0, monitors=False)
    hi_map = engine.state.map
    hi_ci = engine.state.co / bsa
    hi_sv = engine.state.sv
    hi_mcfp = engine.hemo.state.mcfp
    hi_rap = engine.hemo.state.rap
    assert hi_map > mid_map + 8.0
    assert hi_mcfp > mid_mcfp + 0.3
    assert hi_rap > mid_rap + 0.1
    assert hi_sv > mid_sv
    assert hi_ci >= mid_ci

    # Persichini 2012: weaning NE reduces MAP, MCFP, RAP, and CI together.
    engine.set_drug_rate("nore", 0.19 * 75.0)
    advance_time(engine, 600.0, dt=2.0, monitors=False)
    assert engine.state.map < hi_map - 10.0
    assert engine.hemo.state.mcfp < hi_mcfp - 0.5
    assert engine.hemo.state.rap < hi_rap - 0.15
    assert engine.state.co / bsa < hi_ci


@pytest.mark.clinical
def test_septic_shock_preserves_partial_catecholamine_chronotropy(engine_factory, advance_time):
    """Hernández 2013 (n = 20): dobutamine 5 mcg/kg/min still increases HR and
    CI in septic shock despite beta-adrenoceptor hyporesponsiveness.
    """
    dobu = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="tiva", rng_seed=1, maintenance_fluid_ml_hr=300.0
        ),
        start=True,
        age=65,
        weight=75,
        height=172,
        sex="male",
    )
    dobu.start_sepsis()
    dobu.set_drug_rate("nore", 0.20 * 75.0)
    advance_time(dobu, 600.0, dt=2.0, monitors=False)
    bsa = dobu.patient.bsa
    pre_hr, pre_ci = dobu.state.hr, dobu.state.co / bsa

    dobu.set_drug_rate("dobu", 5.0)
    advance_time(dobu, 900.0, dt=2.0, monitors=False)
    assert dobu.state.hr > pre_hr + 4.0
    assert dobu.state.co / bsa > pre_ci * 1.12


def test_fluid_overload_floods_lungs_and_peep_reaerates(anesthetized_engine, advance_time):
    """Massive crystalloid raises LAP into the edema range; PEEP helps oxygenation."""
    engine = anesthetized_engine
    base_plat = engine.state.paw_plat
    # FiO2 about 0.55, where added shunt shows in P/F.
    engine.set_fgf(1.0, 1.0)

    # A healthy heart tolerates 3 L (43 mL/kg) without alveolar flooding.
    engine.give_fluid(3000.0)
    advance_time(engine, 1800.0, dt=5.0, monitors=False)
    assert engine.state.lung_water < 3.0  # Below the modeled flooding threshold.
    assert engine.aeration.flooded == 0.0
    well_filled_pf = engine.state.pao2 / engine.state.fio2

    engine.give_fluid(5000.0)
    advance_time(engine, 3600.0, dt=5.0, monitors=False)

    # Pulmonary edema: EVLWI above 10 mL/kg (normal about 7).
    assert engine.state.lap > 20.0
    assert engine.state.lung_water > 3.0
    edema_pao2 = engine.state.pao2
    assert edema_pao2 / engine.state.fio2 < 0.75 * well_filled_pf
    assert engine.state.paw_plat > base_plat + 0.5  # Flooded alveoli stiffen the lung.

    # Canine oleic-acid edema (Malo 1984): PEEP re-aerates flooded alveoli without removing lung water.
    engine.vent.update_settings(peep=13.0)
    advance_time(engine, 300.0, dt=2.0, monitors=False)
    assert engine.state.pao2 > 1.2 * edema_pao2
    assert engine.state.lung_water > 3.0


@pytest.mark.clinical
def test_anaphylaxis_and_epinephrine_rescue(anesthetized_engine, advance_time):
    """ANZAAG and ANZCA 2022 guides epinephrine and rapid crystalloid dosing.

    Brown 2004, p. 151: SBP exceeded 90 mmHg within five minutes in all
    hypotensive sting reactions except one with cannula extravasation.
    """
    dt = 1.0
    engine = anesthetized_engine
    baseline_sbp = engine.state.sbp
    baseline_gap = engine.state.paw_peak - engine.state.paw_plat
    baseline_mv = engine.state.mv

    engine.start_anaphylaxis()
    advance_time(engine, 120.0, dt, monitors=False)

    assert engine.state.sbp <= baseline_sbp * 0.70
    assert engine.state.map < 65.0
    assert engine.state.bronchospasm >= 0.9
    # Bronchospasm widens the resistive Ppeak - Pplat gap and cuts alveolar
    # ventilation, while volume-controlled breaths keep exhaled MV.
    gap = engine.state.paw_peak - engine.state.paw_plat
    assert gap > 2.0 * baseline_gap
    assert engine.state.mv == pytest.approx(baseline_mv, rel=0.05)
    obstructed_va = engine.state.va

    engine.fluid_infusion_rate_ml_min = 500.0
    engine.give_drug_bolus("epi", 100.0)
    engine.give_fluid(1000.0)
    epi_rate = 6.0
    engine.set_drug_rate("epi", epi_rate)
    peak_map = 0.0
    sbp_recovery_s = None
    for minute in range(1, 7):
        for sample in range(round(60 / dt)):
            advance_time(engine, dt, dt=dt, monitors=False)
            peak_map = max(peak_map, engine.state.map)
            if sbp_recovery_s is None and engine.state.sbp > 90.0:
                sbp_recovery_s = (minute - 1) * 60.0 + (sample + 1) * dt
        if engine.state.map < 65.0:
            engine.give_drug_bolus("epi", 50.0)
            epi_rate += 2.0
            engine.set_drug_rate("epi", epi_rate)
            if minute % 2 == 0:
                engine.give_fluid(1000.0)
    advance_time(engine, 60.0, dt, monitors=False)

    assert sbp_recovery_s is not None and sbp_recovery_s <= 300.0
    assert peak_map < 130.0
    assert engine.state.map >= 65.0
    assert engine.state.bronchospasm < 0.5
    assert engine.state.paw_peak - engine.state.paw_plat < gap - 2.0
    assert engine.state.va > obstructed_va + 1.0


def test_oxygen_analyzer_warns_before_desaturation_and_backup_recovers(engine_factory, advance_time):
    """Inspired oxygen should warn first on low-flow carrier gas, then recover on backup O2."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva"))
    scenario = create_oxygen_supply_failure()
    scenario.prepare(engine)
    engine.start()

    assert engine.state.fio2 == pytest.approx(engine.circuit.composition.fio2)
    assert 0.34 <= engine.circuit.composition.fio2 <= 0.42
    assert engine.state.et_o2 < 40.0
    assert engine.state.pao2 < 230.0
    assert engine.state.spo2 >= 94.0

    engine.set_oxygen_supply_connected(False)
    advance_time(engine, 0.5, dt=0.5, monitors=True)
    assert engine.state.alarms["O2Supply"]["low"] is True
    warning_time = _first_time(
        engine,
        240,
        lambda e: e.circuit.composition.fio2 < 0.30,
        advance_time=advance_time,
        monitors=True,
    )

    # Association of Anaesthetists guidance requires continuous inspired
    # oxygen analysis with a low-concentration alarm during anesthesia.
    assert warning_time is not None
    assert engine.state.spo2 >= 94.0
    alarm_time = _first_time(
        engine,
        300,
        lambda e: "FiO2" in e.state.alarms,
        advance_time=advance_time,
        monitors=True,
    )
    assert alarm_time is not None
    assert engine.state.spo2 >= 94.0

    engine.set_oxygen_supply_connected(True)
    engine.set_fgf(10.0, 0.0, 0.0)
    recovery_time = _first_time(
        engine,
        120,
        lambda e: e.circuit.composition.fio2 >= 0.85,
        advance_time=advance_time,
        monitors=True,
    )

    assert recovery_time is not None
    assert "O2Supply" not in engine.state.alarms
    assert engine.state.spo2 >= 94.0


def test_propofol_remifentanil_respiratory_depression_and_bag_mask_rescue(awake_engine, advance_time):
    """Bag-mask ventilation should reverse opioid-hypnotic gas-exchange failure."""
    engine = awake_engine
    engine.set_airway_mode("Mask")
    engine.set_fgf(0.0, 6.0)
    advance_time(engine, 30.0, dt=1.0, monitors=False)

    baseline_mv = engine.state.mv
    baseline_spo2 = engine.state.sao2
    baseline_co2 = engine.state.pa_co2
    engine.give_drug_bolus("Propofol", 2.0 * engine.patient.weight)
    engine.give_drug_bolus("Remifentanil", 100.0)

    min_mv = baseline_mv
    for _ in range(120):
        advance_time(engine, 1.0, dt=1.0, monitors=False)
        min_mv = min(min_mv, engine.state.mv)

    rescue_co2 = engine.state.pa_co2
    rescue_o2 = engine.state.pao2
    rescue_spo2 = engine.state.sao2
    assert min_mv < 1.0
    assert rescue_co2 > baseline_co2 + 5.0
    assert rescue_spo2 < baseline_spo2 - 10.0

    engine.set_bag_mask_ventilation(True, rr=12.0, vt=0.55, p_max=20.0)
    advance_time(engine, 120.0, dt=1.0, monitors=False)

    assert engine.state.mv > 5.0
    assert engine.state.pa_co2 < baseline_co2 + 0.5 * (rescue_co2 - baseline_co2)
    assert engine.state.pao2 > rescue_o2 + 5.0
    assert engine.state.sao2 > rescue_spo2 + 5.0


@pytest.mark.clinical
def test_ongoing_surgery_keeps_tiva_pressure_raised(engine_factory, advance_time):
    """VitalDB TIVA (validation/vitaldb/results/vitaldb_tiva.md): in untreated
    patients, MAP rose 11.0 mmHg (95% CI 9.5 to 12.7, n=182) from the 10 minutes
    before incision to surgery and stayed raised. Typical values: age 55,
    pre-induction MAP 101 and HR 74, propofol and remifentanil near 4.
    """
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", tci_enabled=True, rng_seed=1), start=True,
        age=55, weight=62, height=162, sex="female", baseline_map=101, baseline_hr=74,
    )
    base.enable_tci("propofol", 4.0, mode="plasma")
    base.enable_tci("remi", 4.0, mode="plasma")
    advance_time(base, 900.0, dt=2.0, monitors=False)
    before = base.state.map
    changes: dict[bool, list[float]] = {}
    for surgery in (False, True):
        engine = copy.deepcopy(base) if not surgery else base
        if surgery:
            engine.start_disturbance("stim_sustained_surgery")
        changes[surgery] = []
        for _ in range(2):
            advance_time(engine, 900.0, dt=2.0, monitors=False)
            changes[surgery].append(engine.state.map - before)
    assert all(abs(change) < 2.0 for change in changes[False])
    assert all(7.0 < change < 16.5 for change in changes[True])


@pytest.fixture(scope="module")
def _albertin_base_engine():
    """Shared 900 s propofol 3.4 mcg/mL TCI baseline for Albertin 2005 remifentanil pressor tests."""
    from anasim.core import runtime as runtime_core

    base = SimulationEngine(
        Patient(age=53, weight=67, height=166, sex="female"),
        SimulationConfig(mode="steady_state", tci_enabled=True, rng_seed=5),
    )
    base.start()
    base.give_drug_bolus("roc", 67.0)
    base.set_drug_rate("roc", 10.0)
    base.enable_tci("propofol", 3.4)
    base.enable_tci("remi", 0.0)
    for _ in range(180):
        runtime_core.step_simulation(base, 5.0, update_monitors=False)
        base.state.time = round(base.state.time + 5.0, 9)
    return base


@pytest.mark.clinical
@pytest.mark.parametrize(("profile", "ce50", "seconds"), [
    ("stim_intubation_pulse", 5.0, 300.0),
    ("stim_sustained_surgery", 2.1, 300.0),
])
def test_remifentanil_blunts_the_pressor_response(
    _albertin_base_engine, advance_time, monkeypatch, profile, ce50, seconds,
):
    """Albertin 2005: at propofol 3.4 mcg/mL (BIS 40-50), remifentanil blocked a
    15% HR or MAP rise in half of patients at 5.0 ng/mL for intubation and
    2.1 ng/mL for skin incision. Blocking movement takes far less (Bouillon 2004a).
    Surgery's unblocked tone is calibrated separately and removed here.
    """
    monkeypatch.setitem(PROFILE_SPECS, profile, replace(PROFILE_SPECS[profile], tonic_svr_fraction=0.0))

    def peak_map_rise(remi_target: float) -> float:
        engine = copy.deepcopy(_albertin_base_engine)
        if remi_target > 0.0:
            engine.enable_tci("remi", remi_target)
            advance_time(engine, 360.0, dt=5.0, monitors=False)
        baseline = engine.state.map
        engine.set_auto_laryngospasm(False)
        engine.start_disturbance(profile)
        peak = 0.0
        for _ in range(round(seconds / 0.5)):
            advance_time(engine, 0.5, dt=0.5, monitors=False)
            peak = max(peak, engine.state.map / baseline - 1.0)
        return peak

    propofol_only = peak_map_rise(0.0)
    at_ce50 = peak_map_rise(ce50)
    assert propofol_only > 0.15
    assert 0.3 * propofol_only < at_ce50 < 0.7 * propofol_only


@pytest.mark.clinical
@pytest.mark.parametrize(("sevo", "fentanyl", "low", "high"), [
    (0.71, 0.0, 25.0, None),  # Far below MAC-BAR: all patients responded
    (4.15, 0.0, 10.0, 20.0),  # MAC-BAR
    (1.78, 1.0, 10.0, 20.0),
    (0.71, 3.0, 10.0, 20.0),
    (6.26, 0.0, None, 15.0),  # MAC-BAR95
])
def test_sevoflurane_fentanyl_incision_response(engine_factory, advance_time, sevo, fentanyl, low, high):
    """Katoh 1999a: in patients aged 20-50, end-tidal sevoflurane blocked a
    >15% HR or MAP rise within 5 minutes of incision in half of patients at
    4.15%, 1.78% with fentanyl 1 ng/mL, and 0.71% with 3 ng/mL, and in 95%
    at 6.26% alone.
    """
    engine = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="balanced", tci_enabled=bool(fentanyl), rng_seed=1,
        ),
        start=True, age=42, weight=57, height=160, sex="female",
    )
    engine.give_drug_bolus("roc", 60.0)
    engine.set_drug_rate("roc", 10.0)
    if fentanyl:
        engine.disable_tci("remi")
    engine.infusion_rates["fentanyl"] = 0.0
    for pk_model in (engine.pk["fentanyl"], engine.pump_pk.get("fentanyl")):
        if pk_model is not None:
            pk_model.set_state_vector(pk_model.state_vector() * 0.0)
    if fentanyl:
        engine.enable_tci("fentanyl", fentanyl, mode="plasma")
    engine.set_fgf(3.0, 3.0, 0.0)
    vaporizer = min(8.0, max(0.0, sevo + 1.5 * (sevo - engine.state.et_sevo)))
    for minute in range(36):
        engine.set_vaporizer(vaporizer)
        advance_time(engine, 60.0, dt=10.0, monitors=False)
        vaporizer = min(8.0, max(0.0, vaporizer + 1.4 * (sevo - engine.state.et_sevo)))
        if (
            minute >= 14
            and abs(engine.state.et_sevo - sevo) < 0.03
            and abs(engine.hemo.ce_sevo * engine.pk_sevo.mac_age - sevo) < 0.35
            and (not fentanyl or abs(engine.state.fentanyl_ce - fentanyl) < 0.03 * fentanyl)
        ):
            break
    assert engine.state.et_sevo == pytest.approx(sevo, abs=0.05)
    hr, pressure = engine.state.hr, engine.state.map
    engine.start_disturbance("stim_sustained_surgery")
    rise = 0.0
    for _ in range(150):
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        rise = max(rise, 100.0 * (engine.state.hr / hr - 1.0), 100.0 * (engine.state.map / pressure - 1.0))
    assert low is None or rise > low
    assert high is None or rise < high


@pytest.mark.clinical
def test_atrial_fibrillation_then_sinus_bradycardia(engine_factory, advance_time):
    """AF: beats stay irregular, but the HR and ART numerics average recent beats.

    An irregular R-R sequence alone lowers CO about 15% at the same rate (Clark 1997),
    on top of the lost atrial kick, so AF at about 110 bpm should not raise CO or MAP.
    In sinus bradycardia, SV varies little with atrial rate (Hogue 1996), so switching
    from AF to sinus bradycardia lowers CO; awake, reflex vasoconstriction limits the fall in MAP.
    """
    engine = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=7, arterial_line_enabled=True), start=True
    )
    advance_time(engine, 30.0, dt=1.0, monitors=False)
    baseline_map, baseline_co, baseline_svr = engine.state.map, engine.hemo.state.co, engine.hemo.state.svr

    engine.set_rhythm("AFIB")
    advance_time(engine, 25.0, dt=1.0, monitors=False)
    advance_time(engine, 5.0, dt=0.5, monitors=True)
    shown = []
    art = []
    for _ in range(600):
        advance_time(engine, 0.1, dt=0.1, monitors=True)
        shown.append(engine.state.display_hr)
        art.append((engine.state.art_sbp, engine.state.art_map - engine.state.map))

    rate = engine.hemo.state.hr
    each_second = shown[::10]
    assert max(shown) > min(shown)
    assert max(abs(value - rate) for value in shown) < 0.2 * rate
    assert max(abs(b - a) for a, b in itertools.pairwise(each_second)) < 15.0
    art_sbp, art_map_error = zip(*art, strict=True)
    assert max(art_sbp) - min(art_sbp) < 8.0
    assert max(abs(error) for error in art_map_error) < 5.0
    assert engine.hemo.state.co < baseline_co
    assert engine.state.map < baseline_map

    engine.set_rhythm("SINUS_BRADY")
    advance_time(engine, 50.0, dt=2.0, monitors=False)
    advance_time(engine, 10.0, dt=0.5, monitors=True)
    assert engine.state.display_hr == pytest.approx(50.0, abs=1.0)
    assert engine.hemo.state.svr > 1.05 * baseline_svr
    assert 0.75 * baseline_map < engine.state.map < 0.9 * baseline_map


@pytest.mark.clinical
def test_propofol_fentanyl_sevoflurane_induction_intubation_and_incision(engine_factory, advance_time):
    """The typical VitalDB bolus induction with sevoflurane (n=136 in
    validation/vitaldb/results/vitaldb_sevo.md): age 55, 63 kg, fentanyl
    1.4 mcg/kg, then propofol 1.8 mg/kg, end-tidal sevoflurane about 1.6%
    before incision and 1.9% during surgery, incision at 24 min. Recorded
    medians (IQR): MAP -17% (-25 to -6) at 1-2 min, -15% (-25 to -5) at
    2-5 min, lowest reading -29% (-36 to -20) in the first 10 min, -27%
    (-32 to -18) before incision; 1-2 min, 10-min lowest, and pre-incision
    bounds stay within those IQRs, while the 2-5 min bound widens (-3% to 26%)
    for the 330 s intubation surge.
    In untreated cases, the highest reading in the 10 min after incision was
    9.5 mmHg above the mean before it (IQR 7 to 27).
    """
    patient: dict[str, Any] = dict(age=55, weight=63, height=163, sex="female", baseline_map=98, baseline_hr=74)
    weight = patient["weight"]
    awake, trace = _run(
        engine_factory,
        advance_time,
        patient,
        [
            (0, lambda e: e.give_drug_bolus("fentanyl", 1.4 * weight)),
            (120, lambda e: e.give_drug_bolus("propofol", 1.8 * weight)),
            (150, lambda e: e.give_drug_bolus("roc", 0.6 * weight)),
            (220, lambda e: (_ventilate(e), e.set_vaporizer(2.5))),
            (330, lambda e: e.start_disturbance("stim_intubation_pulse")),
            (1560, lambda e: (e.start_disturbance("stim_sustained_surgery"), e.set_vaporizer(3.0))),
        ],
        3120,
        dt=2.0,
    )
    falls = 100.0 * (1.0 - trace[:, 0] / awake[0])
    assert 9.0 <= falls[180:240].mean() <= 25.0
    assert -3.0 <= falls[240:420].mean() <= 26.0
    assert 20.0 <= max(falls[k - 40:k].mean() for k in range(180, 720, 150)) <= 35.0
    assert 19.0 <= falls[960:1560].mean() <= 32.0
    assert 58.0 <= trace[960:1560, 1].mean() <= 73.0
    pre_intubation = trace[329]
    # 35-45 s peak after 1.4 mcg/kg fentanyl + 1.8 mg/kg propofol (Billard 1994;
    # Guignard 2000; Ebert 1995): 1-min MAP/HR rises stay smaller (~28 mmHg / 14 bpm).
    assert 15.0 <= trace[330:450, 0].max() - pre_intubation[0] <= 38.0
    assert 10.0 <= trace[330:450, 1].max() - pre_intubation[1] <= 28.0
    assert 7.0 <= trace[1560:2160, 0].max() - trace[1559, 0] <= 27.0
    assert 9.0 <= falls[2460:3120].mean() <= 26.0
    assert 63.0 <= trace[2460:3120, 1].mean() <= 81.0


@pytest.mark.clinical
def test_older_patient_falls_further(engine_factory, advance_time):
    """Hino 2019: patients aged 76 given propofol 1.2 mg/kg fell further than
    those aged 29 given 2.0 mg/kg.
    """
    adult, adult_trace = _balanced(engine_factory, advance_time, ADULT, 2.0, 1.5, 2.0)
    older, older_trace = _balanced(engine_factory, advance_time, OLDER, 1.5, 1.0, 1.5)
    adult_fall = _fall(adult[0], adult_trace[180:300, 0].min())
    older_fall = _fall(older[0], older_trace[180:300, 0].min())
    assert 25.0 <= older_fall <= 45.0
    assert older_fall > adult_fall


@pytest.mark.clinical
def test_tiva_induction_intubation_and_maintenance(engine_factory, advance_time):
    """Remifentanil effect-site 3 ng/mL, then propofol effect-site 4 mcg/mL;
    intubation 3 min after propofol starts, ending at pre-incision (15 min
    after propofol). Recorded VitalDB
    TIVA medians (n=511 in validation/vitaldb/results/vitaldb_tiva.md): -18%
    at 1-2 min, -22% at 2-5 min, lowest reading -33% in the first 10 min,
    -29% over the 10 min before incision. Remifentanil 3 ng/mL leaves most of
    the intubation response (Albertin 2005: 5 ng/mL blocked a 15% rise in half
    of patients at propofol 3.4 mcg/mL).
    """
    awake, trace = _run(
        engine_factory,
        advance_time,
        ADULT,
        [
            (0, lambda e: e.enable_tci("remi", 3.0)),
            (60, lambda e: e.enable_tci("propofol", 4.0)),
            (130, lambda e: e.give_drug_bolus("roc", 0.6 * ADULT["weight"])),
            (150, _ventilate),
            (240, lambda e: e.start_disturbance("stim_intubation_pulse")),
        ],
        960,
    )
    assert 8.0 <= _fall(awake[0], trace[120:180, 0].mean()) <= 24.0
    assert 13.0 <= _fall(awake[0], trace[180:360, 0].mean()) <= 29.0
    assert 24.0 <= _fall(awake[0], trace[60:660, 0].min()) <= 38.0
    before_incision = trace[360:960].mean(axis=0)
    assert 19.0 <= _fall(awake[0], before_incision[0]) <= 34.0
    assert 55.0 <= before_incision[1] <= 70.0
    assert 10.0 <= trace[240:360, 0].max() - trace[239, 0] <= 25.0
    assert 5.0 <= trace[240:360, 1].max() - trace[239, 1] <= 25.0


@pytest.mark.clinical
def test_tiva_induction_in_an_older_patient(engine_factory, advance_time):
    """VitalDB TIVA patients aged 70 and over (n=85 in
    validation/vitaldb/results/vitaldb_tiva.md) received the same weight-based
    delivery as younger patients: remifentanil 1.1 mcg/kg over 3 min, then
    propofol 1.3 mg/kg, 240 mcg/kg/min from 2 to 5 min, and 150 after. Recorded
    medians (IQR) of cuff MAP change: -17% (-24 to -6) at 1-2 min, -26% (-32 to
    -16) at 2-5 min, lowest reading -37% (-45 to -26) in the first 10 min, -32%
    (-39 to -24) before incision at 15 min. The 1-2 min and 2-5 min slices lead
    by 20 s, while the lowest-reading rolling window and pre-incision window use
    a 40 s cuff lead.
    """
    weight = ELDERLY["weight"]
    awake, trace = _run(
        engine_factory,
        advance_time,
        ELDERLY,
        [
            (0, lambda e: e.set_drug_rate("remi", 0.37)),
            (180, lambda e: (e.give_drug_bolus("propofol", 1.3 * weight), e.set_drug_rate("remi", 0.13))),
            (250, lambda e: e.give_drug_bolus("roc", 0.6 * weight)),
            (270, _ventilate),
            (300, lambda e: e.set_drug_rate("propofol", 240.0)),
            (420, lambda e: e.start_disturbance("stim_intubation_pulse")),
            (480, lambda e: e.set_drug_rate("propofol", 150.0)),
        ],
        1080,
    )
    assert 7.0 <= _fall(awake[0], trace[220:300, 0].mean()) <= 26.0
    assert 16.0 <= _fall(awake[0], trace[280:480, 0].mean()) <= 34.0
    assert 30.0 <= max(_fall(awake[0], trace[k - 40:k, 0].mean()) for k in range(220, 781)) <= 46.0
    assert 27.0 <= _fall(awake[0], trace[440:1080, 0].mean()) <= 42.0


@pytest.mark.clinical
@pytest.mark.parametrize(
    ("age", "weight", "n2o_l", "o2_l", "bolus_mg", "maint_sevo", "duration_s", "prop_bounds", "sevo_bounds"),
    [
        pytest.param(59.0, 73.0, 4.0, 2.0, 167.0, 2.0, 180, (0.16, 0.36), (0.04, 0.22), id="thwaites_1997"),
        pytest.param(77.0, 70.0, 3.0, 3.0, 180.0, 1.5, 360, (0.24, 0.45), (0.10, 0.30), id="kirkbride_2001"),
    ],
)
def test_propofol_vs_sevoflurane_induction_benchmarks(
    engine_factory, advance_time, age, weight, n2o_l, o2_l, bolus_mg, maint_sevo, duration_s, prop_bounds, sevo_bounds,
):
    """Thwaites 1997 (n=102, age ~59, 66.7% N2O): 8% sevoflurane induction dropped MAP less than
    propofol 167 mg (infused here over 60 s vs 57 s in the study) at the 3-min endpoint (-7.7% vs -21.8%).
    Kirkbride 2001 (n=45 elderly >75 yr, 50% N2O): 6-min MAP drop was 34 +/- 7% (SD) with propofol
    versus 21 +/- 6% with 8% sevoflurane."""
    base = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True, age=age, weight=weight, height=170.0, sex="female",
        baseline_map=105.0, baseline_hr=76.0,
    )
    map0 = base.state.map
    base.set_airway_mode("ETT")
    base.set_vent_settings(rr=12, vt=0.5, peep=0.0, ie="1:2", mode="VCV")
    base.set_vent_power(True)
    base.set_fgf(o2_l, 0.0, n2o_l)

    eng_p = copy.deepcopy(base)
    eng_p.set_drug_rate("propofol", bolus_mg * 1000.0 / weight)
    advance_time(eng_p, 60.0, dt=2.0, monitors=False)
    eng_p.set_drug_rate("propofol", 0.0)
    eng_p.set_vaporizer(maint_sevo)
    advance_time(eng_p, float(duration_s - 60), dt=5.0, monitors=False)
    prop_drop = (map0 - eng_p.state.map) / map0

    eng_s = base
    eng_s.set_vaporizer(8.0)
    advance_time(eng_s, 120.0, dt=5.0, monitors=False)
    eng_s.set_vaporizer(maint_sevo)
    advance_time(eng_s, float(duration_s - 120), dt=5.0, monitors=False)
    sevo_drop = (map0 - eng_s.state.map) / map0

    assert prop_bounds[0] <= prop_drop <= prop_bounds[1]
    assert sevo_bounds[0] <= sevo_drop <= sevo_bounds[1]
    assert prop_drop - sevo_drop >= 0.08


@pytest.mark.clinical
def test_reich_2005_and_schonberger_2022_elderly_propofol_vs_etomidate(engine_factory, advance_time):
    """Reich 2005 (n=4,096): severe post-induction hypotension rises with age >= 50 (OR 2.25)
    and propofol vs etomidate (OR 3.94).
    Schonberger 2022 (N=319,948 >= 65 yr, mean age 73): MAP fell 31.0 +/- 17.9 mmHg (NIBP) and
    37.0 +/- 20.8 mmHg (IBP), deepened per +1 mg/kg propofol, and was attenuated by etomidate."""
    def _prep(age: float):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
            start=True, age=age, weight=75.0, height=170.0, sex="male",
            baseline_map=95.0, baseline_hr=72.0,
        )
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(2.0, 2.0, 0.0)
        return eng

    def _run_from(base_eng, *, agent: str, dose_mg_kg: float) -> tuple[float, float]:
        eng = copy.deepcopy(base_eng)
        m0 = eng.state.map
        eng.give_drug_bolus("fentanyl", 1.5 * 75.0)
        eng.give_drug_bolus(agent, dose_mg_kg * 75.0)
        min_0_5 = min_5_10 = m0
        for step_idx in range(1, 121):
            advance_time(eng, 5.0, dt=5.0, monitors=False)
            if step_idx <= 60:
                min_0_5 = min(min_0_5, eng.state.map)
            else:
                min_5_10 = min(min_5_10, eng.state.map)
        return m0 - min_0_5, m0 - min_5_10

    eld_base = _prep(73.0)
    eld_17_early, eld_17_late = _run_from(eld_base, agent="propofol", dose_mg_kg=1.7)
    _, eld_25_late = _run_from(eld_base, agent="propofol", dose_mg_kg=2.5)
    _, eld_eto_late = _run_from(eld_base, agent="etomidate", dose_mg_kg=0.25)
    _, yng_17_late = _run_from(_prep(35.0), agent="propofol", dose_mg_kg=1.7)

    assert 20.0 <= eld_17_late <= 45.0
    assert eld_17_late >= eld_17_early
    assert eld_25_late > eld_17_late + 2.0
    assert eld_17_late > yng_17_late + 4.0
    assert eld_eto_late < 15.0 and eld_eto_late < 0.45 * eld_17_late
