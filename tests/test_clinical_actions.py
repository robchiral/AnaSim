"""Learner checks must give feedback without hiding physiological consequences."""

import json

import pytest

from anasim.core.action_log import ACTION_AIRWAY, ACTION_INTUBATION_ATTEMPT
from anasim.core.clinical_actions import (
    check_drug_administration,
    check_intubation,
    check_oral_airway,
    check_shock,
)
from anasim.core.enums import RhythmType
from anasim.core.projection import cardiovascular_hypnotic_ce, loss_of_response
from anasim.core.state import SimulationConfig
from anasim.web import WebSession


def command(session, name, **args):
    return json.loads(session.command(name, json.dumps(args)))


@pytest.mark.parametrize("dt", [0.1, 0.5])
def test_awake_intubation_fails_with_feedback_and_a_pressor_response(dt, advance_time):
    session = WebSession({"mode": "awake"})
    engine = session.engine
    engine.start()
    command(session, "airway", mode="Mask")
    command(session, "bag_mask", active=True)
    before = engine.state.hr, engine.state.map
    result = command(session, "airway", mode="ETT")
    feedback = result["feedback"]
    assert feedback["level"] == "blocked" and feedback["code"] == "awake_intubation"
    assert "tube not placed" in feedback["message"]
    assert engine.state.airway_mode.value == "Mask" and engine.bag_mask_active
    assert engine.actions.records[-1].action == ACTION_INTUBATION_ATTEMPT
    assert engine.actions.records[-1].label == "failed"
    assert not any(r.action == ACTION_AIRWAY and r.label == "ETT" for r in engine.actions.records)
    advance_time(engine, 30, dt=dt)
    assert engine.state.hr > before[0] + 20 and engine.state.map > before[1] + 20
    # An aborted attempt stops at gagging/resistance, before laryngeal passage.
    assert engine.state.laryngospasm == 0
    assert session.snapshot()["controls"]["clinical_feedback"] == feedback
    command(session, "dismiss_feedback")
    assert session.snapshot()["controls"]["clinical_feedback"] is None

    # A corrective airway action also clears stale failed-placement feedback without erasing stimulus onset.
    fresh = WebSession({})
    command(fresh, "airway", mode="ETT")
    assert fresh.snapshot()["controls"]["clinical_feedback"]["level"] == "blocked"
    cleared = command(fresh, "airway", mode="Mask")
    assert cleared == {"feedback": None}
    assert fresh.snapshot()["controls"]["clinical_feedback"] is None
    assert fresh.engine.intubation_start_time is not None


def test_anesthetized_intubation_needs_no_muscle_block_and_starts_only_once(advance_time):
    session = WebSession({"mode": "awake", "tci_enabled": True})
    engine = session.engine
    engine.start()
    command(session, "airway", mode="Mask")
    command(session, "bag_mask", active=True)
    command(session, "drug_target", key="propofol", target=4)
    command(session, "drug_target", key="remi", target=4)
    advance_time(engine, 300, dt=2.0)
    assert engine.state.tof == engine.state.twitch == 100
    assert engine.state.loc > 0.9 and engine.state.tol > 0.9
    assert command(session, "airway", mode="ETT") is None
    assert engine.state.airway_mode.value == "ETT" and not engine.bag_mask_active
    started = engine.intubation_start_time
    advance_time(engine, 10, dt=1.0)
    command(session, "airway", mode="ETT")
    assert engine.intubation_start_time == started
    assert len([r for r in engine.actions.records if r.action == ACTION_INTUBATION_ATTEMPT]) == 1


def test_awake_paralysis_does_not_supply_hypnosis_or_block_the_pressor_response(advance_time):
    session = WebSession({"mode": "awake"})
    engine = session.engine
    engine.start()
    command(session, "airway", mode="Mask")
    command(session, "bag_mask", active=True)
    result = command(session, "drug_bolus", key="ROC", amount=56)
    assert result["feedback"]["code"] == "awake_neuromuscular_block"
    assert result["medication"]["key"] == "roc"
    advance_time(engine, 120, dt=1.0)
    assert engine.state.tof < 1 and engine.state.loc == 0
    result = command(session, "airway", mode="ETT")
    assert result["feedback"]["code"] == "intubation_awareness"
    assert engine.state.airway_mode.value == "ETT"
    before = engine.state.hr
    command(session, "vent_power", on=True)
    advance_time(engine, 30, dt=0.5)
    assert engine.state.hr > before + 20
    assert engine.state.loc == 0


@pytest.mark.parametrize("name,args", [
    ("drug_rate", {"key": "roc", "rate": 10}),
    ("drug_target", {"key": "roc", "target": 3}),
])
def test_awake_block_warning_covers_infusions_and_tci(name, args):
    session = WebSession({"tci_enabled": True})
    result = command(session, name, **args)
    assert result["feedback"]["code"] == "awake_neuromuscular_block"
    assert result["medication"]["key"] == "roc"
    assert command(session, name, **{**args, "rate" if name == "drug_rate" else "target": 0}).get("feedback") is None


@pytest.mark.parametrize("hypnotic,amount", [
    ("propofol", 150), ("etomidate", 20), ("ketamine", 70), ("midazolam", 15),
])
def test_induction_bolus_before_block_does_not_trigger_a_premature_awareness_warning(hypnotic, amount):
    session = WebSession({})
    command(session, "drug_bolus", key=hypnotic, amount=amount)
    result = command(session, "drug_bolus", key="roc", amount=42)
    assert "feedback" not in result
    assert result["medication"]["key"] == "roc"
    # Pending induction is not permission to instrument an awake, reactive airway.
    attempted = command(session, "airway", mode="ETT")
    assert attempted["feedback"]["code"] == "awake_intubation"


def test_small_hypnotic_dose_does_not_silence_an_awake_paralysis_warning():
    session = WebSession({})
    command(session, "drug_bolus", key="propofol", amount=5)
    result = command(session, "drug_bolus", key="roc", amount=42)
    assert result["feedback"]["code"] == "awake_neuromuscular_block"


def test_light_sedation_non_hypnotics_and_laryngospasm_block_intubation(engine_factory, advance_time):
    """Light propofol, lidocaine alone, light ketamine, and severe laryngospasm all block intubation."""
    light = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    light.give_drug_bolus("propofol", 50.0)
    advance_time(light, 45.0, dt=0.5)
    fb_prop = check_intubation(light)
    assert fb_prop is not None and fb_prop.blocked and fb_prop.code == "awake_intubation"

    lidocaine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    lidocaine.give_drug_bolus("lidocaine", 120.0)
    advance_time(lidocaine, 180.0, dt=2.0)
    assert lidocaine.state.loc == 0.0 and lidocaine.state.tol >= 0.1
    fb_lido = check_intubation(lidocaine)
    assert fb_lido is not None and fb_lido.blocked and fb_lido.code == "awake_intubation"

    ket = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    ket.give_drug_bolus("ketamine", 30.0)
    advance_time(ket, 60.0, dt=1.0)
    fb_ket = check_intubation(ket)
    assert fb_ket is not None and fb_ket.blocked

    spasm = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    spasm.give_drug_bolus("propofol", 140.0)
    advance_time(spasm, 45.0, dt=0.5)
    spasm.laryngospasm_severity = 0.85
    fb_spasm = check_intubation(spasm)
    assert fb_spasm is not None and fb_spasm.blocked and fb_spasm.code == "laryngospasm_blocked"


@pytest.mark.parametrize("ce", [1.8, 2.2, 3.0])
def test_borderline_hypnosis_and_partial_airway_reflex_suppression_do_not_generate_advisories(ce):
    session = WebSession({})
    engine = session.engine
    engine.pk["propofol"].state.ce = engine.pk["propofol"].state.ce_response = ce
    assert command(session, "airway", mode="ETT") is None
    assert 0.1 < loss_of_response(engine) < 0.9
    assert command(session, "drug_bolus", key="roc", amount=42).get("feedback") is None


def test_ventilation_changes_and_extubation_without_a_hazard_give_no_feedback():
    session = WebSession({})
    engine = session.engine
    # Setting up assistance while disconnected, and switching between bag and ventilator.
    assert command(session, "bag_mask", active=True) is None
    assert command(session, "vent_power", on=True) is None
    assert command(session, "airway", mode="Mask") is None
    # Slow spontaneous breathing is not apnea.
    engine.resp.state.rr, engine.resp.state.vt = 5.0, 150.0
    assert not engine.resp.state.apnea
    assert command(session, "vent_power", on=False) is None
    command(session, "bag_mask", active=True)
    assert command(session, "bag_mask", active=False) is None
    # Tube removal after recovery.
    engine.set_airway_mode("ETT")  # Fixture connection; no learner intubation.
    assert command(session, "airway", mode="Mask") is None


def test_airway_removal_and_stopping_ventilation_use_unassisted_breathing(advance_web_session):
    session = WebSession({"mode": "steady_state"})
    engine = session.engine
    # The displayed RR/VT come from the ventilator despite absent spontaneous drive.
    assert engine.state.rr > 6 and engine.state.vt > 300
    stopped = command(session, "vent_power", on=False)
    assert stopped["feedback"]["code"] == "ventilation_stopped"
    removed = command(session, "airway", mode="Mask")
    assert removed["feedback"]["code"] == "unsafe_airway_removal"
    assert engine.state.airway_mode.value == "Mask" and not engine.vent.is_on

    command(session, "apl", cmh2o=20)
    command(session, "bag_mask", active=True)
    disconnected = command(session, "airway", mode="None")
    assert disconnected["feedback"]["code"] == "ventilation_stopped"
    assert not engine.bag_mask_active

    # Removing an airway on spontaneous CPAP does not emit a false ventilation_stopped warning.
    cpap = WebSession({"mode": "steady_state"})
    command(cpap, "vent", mode="CPAP", peep=5)
    res_rm = command(cpap, "airway", mode="None")
    assert res_rm is None or res_rm.get("feedback") is None or res_rm["feedback"]["code"] != "ventilation_stopped"

    # Paralyzed VCV -> CPAP and bag APL/p_max -> 0 emit ventilation_stopped; CPAP power-off stays silent.
    par = WebSession({"mode": "steady_state"})
    par.engine.give_drug_bolus("roc", 70.0)
    advance_web_session(par, 30)
    res_cpap = command(par, "vent", mode="CPAP", peep=5)
    assert res_cpap["feedback"]["code"] == "ventilation_stopped"
    res_off = command(par, "vent_power", on=False)
    assert res_off is None or res_off.get("feedback") is None or res_off["feedback"]["code"] != "ventilation_stopped"

    command(par, "apl", cmh2o=20)
    command(par, "bag_mask", active=True)
    assert command(par, "apl", cmh2o=0)["feedback"]["code"] == "ventilation_stopped"
    command(par, "apl", cmh2o=20)
    assert command(par, "bag_settings", rr=12, tv=500, p_max=0)["feedback"]["code"] == "ventilation_stopped"

    # Switching ETT -> SGA while paralyzed preserves unsafe_airway_removal feedback.
    sga = WebSession({"mode": "steady_state"})
    sga.engine.give_drug_bolus("roc", 70.0)
    advance_web_session(sga, 30)
    assert command(sga, "airway", mode="SGA")["feedback"]["code"] == "unsafe_airway_removal"


def test_intubation_uses_unscaled_cardiovascular_hypnotic_ce(engine_factory):
    """check_intubation evaluates cardiovascular_hypnotic_ce without BIS age_factor or EEG ceiling artifacts."""
    young = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=20, weight=65, height=165, sex="female",
    )
    young.pk["etomidate"].state.ce = 0.255
    young.pk["succinylcholine"].state.ce = 5.0
    young.step(0.01)
    assert young.state.hypnotic_ce > 1.75
    assert cardiovascular_hypnotic_ce(young) < 1.65
    feedback = check_intubation(young)
    assert feedback is not None and feedback.code == "intubation_awareness"

    mid = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=40, weight=70, height=175, sex="male",
    )
    mid.pk["midazolam"].state.ce = 400.0
    mid.pk["succinylcholine"].state.ce = 5.0
    mid.step(0.01)
    assert mid.state.hypnotic_ce < 1.5
    assert cardiovascular_hypnotic_ce(mid) > 3.0
    assert check_intubation(mid) is None


def test_drug_administration_arrest_exemption_and_succinylcholine_contraindications(engine_factory):
    """Arrest exempts awake NMBA warning; succinylcholine warns in MH and hyperkalemia."""
    arrest = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    arrest.set_rhythm("VFIB")
    arrest.step(0.5)
    assert check_drug_administration(arrest, "succinylcholine") is None

    mh = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True)
    mh.start_malignant_hyperthermia()
    fb_mh = check_drug_administration(mh, "succinylcholine")
    assert fb_mh is not None and fb_mh.code == "succinylcholine_in_mh"

    hyperk = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    hyperk.state.potassium = 6.2
    fb_k = check_drug_administration(hyperk, "succinylcholine")
    assert fb_k is not None and fb_k.code == "succinylcholine_in_hyperkalemia"


def test_sub_mac_volatile_blocks_unparalyzed_intubation_and_light_sedation_warns_awareness(
    engine_factory,
):
    """Kimura 1994 (n=86, MAC_EI = 4.52% = 2.86x MAC): 0.45 MAC sevoflurane blocks unparalyzed
    intubation whereas deep volatile anesthesia (>= 1.6 MAC) permits placement; light sedation
    with paralysis warns of awareness."""
    sevo = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    sevo.pk_sevo.state.p_brain = sevo.pk_sevo.state.p_alv = 0.45 * sevo.pk_sevo.mac_age / 100.0
    sevo.pk_sevo.state.mac = 0.45
    sevo.state.mac_sevo = sevo.state.mac = 0.45
    fb = check_intubation(sevo)
    assert fb is not None and fb.blocked and fb.code == "awake_intubation"

    sevo.pk_sevo.state.p_brain = sevo.pk_sevo.state.p_alv = 1.6 * sevo.pk_sevo.mac_age / 100.0
    sevo.pk_sevo.state.mac = 1.6
    sevo.state.mac_sevo = sevo.state.mac = 1.6
    assert check_intubation(sevo) is None

    light_par = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    light_par.pk["propofol"].state.ce = light_par.pk["propofol"].state.ce_response = 1.9
    light_par.pk["succinylcholine"].state.ce = 5.0
    light_par.step(0.01)
    assert 0.1 < loss_of_response(light_par) < 0.5
    fb_par = check_intubation(light_par)
    assert fb_par is not None and not fb_par.blocked and fb_par.code == "intubation_awareness"


def test_check_shock_warns_awake_va_ecmo_vf_and_oral_airway_allows_deep_coma(engine_factory, advance_time):
    """Awake VA ECMO patient in VF retains perfused cortex and gets an awake-shock warning;
    deep non-drug coma (severe hypercapnia or low cortical function) accepts an oral airway without gagging."""
    va = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    va.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
    va.set_rhythm(RhythmType.VFIB)
    advance_time(va, 10.0, dt=0.5, monitors=False)
    fb_shock = check_shock(va)
    assert fb_shock is not None and fb_shock.code == "shock_while_responsive"

    coma = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    assert check_oral_airway(coma) is not None
    coma.cerebral.co2_narcosis = 0.95
    assert check_oral_airway(coma) is None

    anoxic = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    assert check_oral_airway(anoxic) is not None
    anoxic.cerebral.cortical_injury = 0.90
    assert check_oral_airway(anoxic) is None


def test_unsync_shock_perfusing_stacked_shocks_rosc_reset_and_mask_seal_zero_warning(engine_factory, advance_time):
    """Unsynchronized shock on anesthetized perfusing organized rhythm warns; ROSC resets
    stacked_shocks; dropping mask seal to 0% during apnea warns ventilation_stopped."""
    # 1. Anesthetized perfusing sinus/AFib/SVT gets unsync_shock_perfusing warning (non-blocking).
    perf = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    for rhythm in (RhythmType.SINUS, RhythmType.AFIB, RhythmType.SVT):
        perf.set_rhythm(rhythm)
        fb = check_shock(perf, synchronized=False)
        assert fb is not None and not fb.blocked and fb.code == "unsync_shock_perfusing"
        assert check_shock(perf, synchronized=True) is None

    # 2. ROSC resets stacked_shocks window so re-arrest shock < 60 s later is not penalized.
    arr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    arr.set_rhythm(RhythmType.VFIB)
    advance_time(arr, 20.0, dt=0.5, monitors=False)
    arr.actions.record(arr.state.time, "shock", label="unsynchronized", amount=200.0)
    # Achieve ROSC
    arr.set_rhythm(RhythmType.SINUS)
    advance_time(arr, 5.0, dt=0.5, monitors=False)
    assert arr._last_rosc_time > 0.0
    # Re-arrest 10 s later: shock must not be flagged as stacked.
    arr.set_rhythm(RhythmType.VFIB)
    advance_time(arr, 10.0, dt=0.5, monitors=False)
    assert check_shock(arr, synchronized=False) is None

    # 3. Dropping mask seal to 0% while apneic triggers ventilation_stopped via WebSession.
    s = WebSession({"mode": "steady_state"})
    s.apply_command("airway", {"mode": "Mask"})
    s.apply_command("mask_seal", {"percent": 100})
    s.apply_command("vent_power", {"on": True})
    res = s.apply_command("mask_seal", {"percent": 0})
    assert res is not None and res["feedback"]["code"] == "ventilation_stopped"


def test_unsync_shock_expanded_rhythms_brief_rosc_last_pending_and_zero_vent_ppv(engine_factory, advance_time):
    """Cover unsync_shock_perfusing on SINUS_BRADY/perfusing VT/paced ASYSTOLE, brief-ROSC stacked_shocks
    reset before 15 s arrest confirmation, LAST warnings while pending, and zero-delivery PTX gating."""
    # 1. SINUS_BRADY, perfusing VT, and paced-captured ASYSTOLE warn on unsynchronized shock.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=True)
    eng.set_rhythm(RhythmType.SINUS_BRADY)
    fb_brady = check_shock(eng, synchronized=False)
    assert fb_brady is not None and fb_brady.code == "unsync_shock_perfusing"

    eng.set_rhythm(RhythmType.ASYSTOLE)
    eng.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=10.0)
    assert eng.hemo.state.rhythm_type == RhythmType.SINUS
    fb_paced = check_shock(eng, synchronized=False)
    assert fb_paced is not None and fb_paced.code == "unsync_shock_perfusing"
    eng.set_pacing(mode="off")

    eng.set_rhythm(RhythmType.VTACH)
    eng.hemo.state.intrinsic_co = max(eng.hemo.state.intrinsic_co, 3.0)
    assert eng.spontaneous_circulation
    fb_vt = check_shock(eng, synchronized=False)
    assert fb_vt is not None and fb_vt.code == "unsync_shock_perfusing"

    # 2. Brief ROSC (<15 s arrest, before state.cardiac_arrest latches) still updates _last_rosc_time.
    rosc = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
    rosc.set_rhythm(RhythmType.VFIB)
    advance_time(rosc, 4.0, dt=0.5, monitors=False)
    assert not rosc.state.cardiac_arrest and rosc._pulseless_s > 0.0
    rosc.actions.record(rosc.state.time, "shock", label="unsynchronized", amount=200.0)
    rosc.set_rhythm(RhythmType.SINUS)
    advance_time(rosc, 2.0, dt=0.5, monitors=False)
    assert rosc._last_rosc_time > 0.0
    rosc.set_rhythm(RhythmType.VFIB)
    advance_time(rosc, 20.0, dt=0.5, monitors=False)
    assert check_shock(rosc, synchronized=False) is None

    # 3. LAST contraindication checks fire immediately while _last_crisis_pending is True (paused).
    last_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=False)
    last_eng.trigger_last_crisis("bupivacaine", 75.0)
    assert last_eng._last_crisis_pending and not last_eng.toxicity.active
    fb_last = check_drug_administration(last_eng, "vaso", amount=2.0)
    assert fb_last is not None and fb_last.code == "vasopressin_in_last"

    # 4. Zero-delivery ventilator settings (PCV p_insp=0) do not expand a pneumothorax like active PPV.
    import copy

    v_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    ppv_eng = copy.deepcopy(v_eng)
    v_eng.set_vent_settings(rr=12.0, vt=0.5, peep=0.0, ie="1:2", mode="PCV", p_insp=0.0)
    v_eng.start_pneumothorax(severity=1.0, initial_volume_l=0.4)
    ppv_eng.start_pneumothorax(severity=1.0, initial_volume_l=0.4)
    vol0 = v_eng.pneumothorax.total_volume_l
    advance_time(v_eng, 10.0, dt=0.5, monitors=False)
    advance_time(ppv_eng, 10.0, dt=0.5, monitors=False)
    assert v_eng.pneumothorax.total_volume_l <= vol0 + 0.01
    assert ppv_eng.pneumothorax.total_volume_l > v_eng.pneumothorax.total_volume_l + 0.05

    # 5. Flumazenil-reversed midazolam restores awake_neuromuscular_block warning.
    flum_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=2), start=True)
    flum_eng.give_drug_bolus("midazolam", 10.0)
    advance_time(flum_eng, 90.0, dt=0.5, monitors=False)
    flum_eng.give_drug_bolus("flumazenil", 1.0)
    advance_time(flum_eng, 60.0, dt=0.5, monitors=False)
    fb_nmb = check_drug_administration(flum_eng, "roc", amount=50.0)
    assert fb_nmb is not None and fb_nmb.code == "awake_neuromuscular_block"

    # 6. Induction-level TCI propofol counts as induction in progress, and ECMO ventilation
    # withdrawal requires both effective blood flow (>= 1.5 L/min) and sweep gas (>= 0.5 L/min).
    from anasim.core.clinical_actions import check_ventilation_withdrawal

    tci_eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=3), start=True)
    tci_eng.set_drug_target("propofol", 4.0)
    assert check_drug_administration(tci_eng, "roc", amount=50.0) is None

    ecmo_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
    ecmo_eng.give_drug_bolus("roc", 70.0)
    advance_time(ecmo_eng, 30.0, dt=0.5, monitors=False)
    ecmo_eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0)
    fb_nosweep = check_ventilation_withdrawal(ecmo_eng)
    assert fb_nosweep is not None and fb_nosweep.code == "ventilation_stopped"
    ecmo_eng.set_ecmo_sweep(3.0)
    assert check_ventilation_withdrawal(ecmo_eng) is None
