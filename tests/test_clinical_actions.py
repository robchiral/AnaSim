"""Learner checks must give feedback without hiding physiological consequences."""

import copy
import json

import pytest

from anasim.core.action_log import ACTION_AIRWAY, ACTION_INTUBATION_ATTEMPT
from anasim.core.clinical_actions import (
    check_airway_removal,
    check_drug_administration,
    check_extracorporeal_start,
    check_extracorporeal_stop,
    check_intubation,
    check_oral_airway,
    check_sga_placement,
    check_shock,
    check_sugammadex_dose,
    check_ventilation_withdrawal,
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
    advance_time(engine, 30, dt=dt, monitors=False)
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
    advance_time(engine, 300, dt=2.0, monitors=False)
    assert engine.state.tof == engine.state.twitch == 100
    assert engine.state.loc > 0.9 and engine.state.tol > 0.9
    assert command(session, "airway", mode="ETT") is None
    assert engine.state.airway_mode.value == "ETT" and not engine.bag_mask_active
    started = engine.intubation_start_time
    advance_time(engine, 10, dt=1.0, monitors=False)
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
    advance_time(engine, 120, dt=1.0, monitors=False)
    assert engine.state.tof < 1 and engine.state.loc == 0
    result = command(session, "airway", mode="ETT")
    assert result["feedback"]["code"] == "intubation_awareness"
    assert engine.state.airway_mode.value == "ETT"
    before = engine.state.hr
    command(session, "vent_power", on=True)
    advance_time(engine, 30, dt=0.5, monitors=False)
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
    advance_time(light, 45.0, dt=0.5, monitors=False)
    fb_prop = check_intubation(light)
    assert fb_prop is not None and fb_prop.blocked and fb_prop.code == "awake_intubation"

    lidocaine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    lidocaine.give_drug_bolus("lidocaine", 120.0)
    advance_time(lidocaine, 180.0, dt=2.0, monitors=False)
    assert lidocaine.state.loc == 0.0 and lidocaine.state.tol >= 0.1
    fb_lido = check_intubation(lidocaine)
    assert fb_lido is not None and fb_lido.blocked and fb_lido.code == "awake_intubation"

    ket = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    ket.give_drug_bolus("ketamine", 30.0)
    advance_time(ket, 60.0, dt=1.0, monitors=False)
    fb_ket = check_intubation(ket)
    assert fb_ket is not None and fb_ket.blocked and fb_ket.code == "awake_intubation"

    spasm = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    spasm.give_drug_bolus("propofol", 140.0)
    advance_time(spasm, 45.0, dt=0.5, monitors=False)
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

    # Removing a mask on spontaneous CPAP does not emit a false ventilation_stopped warning.
    cpap = WebSession({"mode": "steady_state"})
    command(cpap, "airway", mode="Mask")
    command(cpap, "vent", mode="CPAP", peep=5)
    res_rm = command(cpap, "airway", mode="None")
    assert res_rm is None

    # Paralyzed VCV -> CPAP and bag APL/p_max -> 0 emit ventilation_stopped; CPAP power-off stays silent.
    par = WebSession({"mode": "steady_state"})
    par.engine.give_drug_bolus("roc", 70.0)
    advance_web_session(par, 30)
    sga = copy.deepcopy(par)
    res_cpap = command(par, "vent", mode="CPAP", peep=5)
    assert res_cpap["feedback"]["code"] == "ventilation_stopped"
    res_off = command(par, "vent_power", on=False)
    assert res_off == {"feedback": None}

    command(par, "apl", cmh2o=20)
    command(par, "bag_mask", active=True)
    assert command(par, "apl", cmh2o=0)["feedback"]["code"] == "ventilation_stopped"
    command(par, "apl", cmh2o=20)
    assert command(par, "bag_settings", rr=12, tv=500, p_max=0)["feedback"]["code"] == "ventilation_stopped"

    # Switching ETT -> SGA while paralyzed preserves unsafe_airway_removal feedback.
    assert command(sga, "airway", mode="SGA")["feedback"]["code"] == "unsafe_airway_removal"


def test_intubation_uses_unscaled_cardiovascular_hypnotic_ce(engine_factory):
    """check_intubation evaluates cardiovascular_hypnotic_ce without BIS EEG-curve or ceiling artifacts."""
    young = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=20, weight=65, height=165, sex="female",
    )
    young.pk["etomidate"].state.ce = 0.255
    young.pk["succinylcholine"].state.ce = 5.0
    young.step(0.01)
    assert young.state.hypnotic_ce < cardiovascular_hypnotic_ce(young) < 1.65
    feedback = check_intubation(young)
    assert feedback is not None and feedback.code == "intubation_awareness"

    # Straddle ce_floor = 0.55 * bis.c50 so reading BIS-ceilinged state.hypnotic_ce
    # would falsely flag awake_intubation while cardiovascular_hypnotic_ce passes
    # sustained-hypnosis gating (blocked only by intact unparalyzed airway reflexes).
    mid_straddle = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=25, weight=70, height=175, sex="male",
    )
    mid_straddle.pk["midazolam"].state.ce = 350.0
    mid_straddle.step(0.01)
    ce_floor = 0.55 * float(mid_straddle.bis.c50)
    assert mid_straddle.state.hypnotic_ce < ce_floor < cardiovascular_hypnotic_ce(mid_straddle)
    fb_straddle = check_intubation(mid_straddle)
    assert fb_straddle is not None and fb_straddle.code == "airway_reflexes_intact"

    mid = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=40, weight=70, height=175, sex="male",
    )
    mid.pk["midazolam"].state.ce = 400.0
    mid.pk["succinylcholine"].state.ce = 5.0
    mid.step(0.01)
    assert mid.state.hypnotic_ce < 2.2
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
    """0.45 MAC sevoflurane blocks unparalyzed intubation (Kimura 1994: n=86, MAC_EI = 4.52%),
    whereas AnaSim's deep-volatile gate (>= 1.6 MAC) permits placement and light sedation with
    paralysis warns of awareness."""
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


def test_awake_va_ecmo_vf_warns_shock_while_responsive(engine_factory, advance_time):
    """An awake VA-ECMO patient in VF retains a perfused cortex and triggers a shock_while_responsive warning."""
    va = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    va.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
    va.set_rhythm(RhythmType.VFIB)
    advance_time(va, 10.0, dt=0.5, monitors=False)
    fb_shock = check_shock(va)
    assert fb_shock is not None and fb_shock.code == "shock_while_responsive"


def test_oral_airway_allowed_in_deep_non_drug_coma(engine_factory):
    """Deep non-drug coma from severe hypercapnia or cortical injury accepts an oral airway without gagging."""
    coma = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    fb_coma = check_oral_airway(coma)
    assert fb_coma is not None and fb_coma.blocked and fb_coma.code == "awake_opa"
    coma.cerebral.co2_narcosis = 0.95
    assert check_oral_airway(coma) is None

    anoxic = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    fb_anoxic = check_oral_airway(anoxic)
    assert fb_anoxic is not None and fb_anoxic.blocked and fb_anoxic.code == "awake_opa"
    anoxic.cerebral.cortical_injury = 0.90
    assert check_oral_airway(anoxic) is None


def test_unsync_shock_warns_on_perfusing_rhythms(engine_factory):
    """Unsynchronized shock on any anesthetized perfusing rhythm warns, while synchronized cardioversion is permitted."""
    perf = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    for rhythm in (RhythmType.SINUS, RhythmType.AFIB, RhythmType.SVT, RhythmType.SINUS_BRADY):
        perf.set_rhythm(rhythm)
        fb = check_shock(perf, synchronized=False)
        assert fb is not None and not fb.blocked and fb.code == "unsync_shock_perfusing"
        assert check_shock(perf, synchronized=True) is None

    perf.set_rhythm(RhythmType.ASYSTOLE)
    perf.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=10.0)
    assert perf.hemo.state.rhythm_type == RhythmType.SINUS
    fb_paced = check_shock(perf, synchronized=False)
    assert fb_paced is not None and not fb_paced.blocked and fb_paced.code == "unsync_shock_perfusing"
    perf.set_pacing(mode="off")

    perf.set_rhythm(RhythmType.VTACH)
    perf.hemo.state.intrinsic_co = max(perf.hemo.state.intrinsic_co, 3.0)
    assert perf.spontaneous_circulation
    fb_vt = check_shock(perf, synchronized=False)
    assert fb_vt is not None and not fb_vt.blocked and fb_vt.code == "unsync_shock_perfusing"


@pytest.mark.parametrize("arrest_s", [4.0, 20.0], ids=["brief_pre_latch", "confirmed_arrest"])
def test_rosc_resets_stacked_shock_window(engine_factory, advance_time, arrest_s):
    """ROSC after either brief (<15 s) or confirmed (>=15 s) VF arrest resets the stacked-shock window."""
    arr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    arr.set_rhythm(RhythmType.VFIB)
    advance_time(arr, arrest_s, dt=0.5, monitors=False)
    if arrest_s < 15.0:
        assert not arr.state.cardiac_arrest and arr._pulseless_s > 0.0
    else:
        assert arr.state.cardiac_arrest
    arr.actions.record(arr.state.time, "shock", label="unsynchronized", amount=200.0)
    arr.set_rhythm(RhythmType.SINUS)
    advance_time(arr, 5.0, dt=0.5, monitors=False)
    assert arr._last_rosc_time > 0.0
    arr.set_rhythm(RhythmType.VFIB)
    advance_time(arr, 20.0, dt=0.5, monitors=False)
    assert check_shock(arr, synchronized=False) is None


def test_dropping_mask_seal_to_zero_while_apneic_warns_ventilation_stopped():
    """Dropping mask seal to 0% during apnea triggers ventilation_stopped via WebSession."""
    s = WebSession({"mode": "steady_state"})
    s.apply_command("airway", {"mode": "Mask"})
    s.apply_command("mask_seal", {"percent": 100})
    s.apply_command("vent_power", {"on": True})
    res = s.apply_command("mask_seal", {"percent": 0})
    assert res is not None and res["feedback"]["code"] == "ventilation_stopped"


def test_last_contraindications_fire_while_pending_paused(engine_factory):
    """LAST drug contraindication checks fire immediately while _last_crisis_pending is True while paused."""
    last_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=False)
    last_eng.trigger_last_crisis("bupivacaine", 75.0)
    assert last_eng._last_crisis_pending and not last_eng.toxicity.active
    fb_last = check_drug_administration(last_eng, "vaso", amount=2.0)
    assert fb_last is not None and fb_last.code == "vasopressin_in_last"


def test_flumazenil_reversal_restores_awake_nmba_warning(engine_factory, advance_time):
    """Reversing midazolam with flumazenil restores the awake_neuromuscular_block warning."""
    flum_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=2), start=True)
    flum_eng.give_drug_bolus("midazolam", 10.0)
    advance_time(flum_eng, 90.0, dt=0.5, monitors=False)
    flum_eng.give_drug_bolus("flumazenil", 1.0)
    advance_time(flum_eng, 60.0, dt=0.5, monitors=False)
    fb_nmb = check_drug_administration(flum_eng, "roc", amount=50.0)
    assert fb_nmb is not None and fb_nmb.code == "awake_neuromuscular_block"


def test_induction_tci_propofol_exempts_awake_nmba_warning(engine_factory):
    """Starting an induction-level propofol TCI target counts as induction in progress for NMBA checks."""
    tci_eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=3), start=True)
    tci_eng.set_drug_target("propofol", 4.0)
    assert check_drug_administration(tci_eng, "roc", amount=50.0) is None


def test_ecmo_ventilation_withdrawal_requires_sweep_gas(engine_factory, advance_time):
    """ECMO exempts ventilation withdrawal only once sweep gas is active alongside blood flow."""
    ecmo_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
    ecmo_eng.give_drug_bolus("roc", 70.0)
    advance_time(ecmo_eng, 30.0, dt=0.5, monitors=False)
    ecmo_eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0)
    fb_nosweep = check_ventilation_withdrawal(ecmo_eng)
    assert fb_nosweep is not None and fb_nosweep.code == "ventilation_stopped"
    ecmo_eng.set_ecmo_sweep(3.0)
    assert check_ventilation_withdrawal(ecmo_eng) is None


@pytest.mark.parametrize("weakness_cause", ["succinylcholine", "dantrolene", "hypermagnesemia"])
def test_sugammadex_feedback_ignores_non_rocuronium_weakness(engine_factory, advance_time, weakness_cause):
    """Sugammadex dose feedback evaluates rocuronium-specific block, tracking infusion exposure
    while ignoring twitch depression caused by succinylcholine, dantrolene, or hypermagnesemia."""
    nmba = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=5), start=True)
    nmba.set_drug_rate("roc", 0.5)
    advance_time(nmba, 1.0, dt=1.0, monitors=False)
    nmba.set_drug_rate("roc", 0.0)
    advance_time(nmba, 30.0, dt=1.0, monitors=False)
    if weakness_cause == "succinylcholine":
        nmba.give_drug_bolus("succinylcholine", 100.0)
        advance_time(nmba, 60.0, dt=1.0, monitors=False)
    elif weakness_cause == "dantrolene":
        nmba.give_drug_bolus("dantrolene", 2.5 * nmba.patient.weight)
        advance_time(nmba, 300.0, dt=2.0, monitors=False)
    else:
        nmba.give_magnesium_sulfate(16.0)
        advance_time(nmba, 120.0, dt=2.0, monitors=False)
    assert nmba.state.twitch < 85.0
    fb_sug = check_sugammadex_dose(nmba, 2.0)
    assert fb_sug is not None and fb_sug.code == "sugammadex_unnecessary"


@pytest.mark.parametrize("arrest_mode", ["asystole", "pea"])
def test_epinephrine_after_rosc_warns_after_nonshockable_arrest(engine_factory, advance_time, arrest_mode):
    """Arrest-dose epinephrine after ROSC warns following both asystole and PEA arrest."""
    rosc = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=6), start=True)
    if arrest_mode == "asystole":
        rosc.set_rhythm("ASYSTOLE")
        advance_time(rosc, 20.0, dt=1.0, monitors=False)
        assert rosc.state.cardiac_arrest
        rosc.set_rhythm("SINUS")
    else:
        loss_ml = 0.85 * rosc.hemo.blood_volume_0
        rosc.hemo.add_volume(-loss_ml)
        advance_time(rosc, 40.0, dt=1.0, monitors=False)
        assert rosc.state.cardiac_arrest and rosc.state.rhythm_type == RhythmType.SINUS
        rosc.hemo.add_volume(loss_ml)
    advance_time(rosc, 10.0, dt=1.0, monitors=False)
    assert not rosc.state.cardiac_arrest
    fb_epi = check_drug_administration(rosc, "epi", amount=1000.0)
    assert fb_epi is not None and fb_epi.code == "epinephrine_after_rosc"


def test_mild_hypothermia_does_not_bypass_awake_airway_guards(engine_factory):
    """Mild hypothermia (33.5 °C) in an awake unparalyzed patient still blocks intubation and SGA."""
    cold = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1))
    cold.state.temp_c = 33.5
    fb_ett = check_intubation(cold)
    fb_sga = check_sga_placement(cold)
    assert fb_ett is not None and fb_ett.blocked and fb_ett.code == "awake_intubation"
    assert fb_sga is not None and fb_sga.blocked and fb_sga.code == "awake_sga"


def test_sugammadex_during_rocuronium_onset_is_not_flagged_as_recovered(advance_web_session):
    """Giving sugammadex while rocuronium is still in early onset does not emit an unnecessary-dose warning."""
    session = WebSession({"mode": "steady_state", "practice_mode": "guided"})
    session.apply_command("drug_bolus", {"key": "roc", "amount": 1.2 * session.engine.patient.weight})
    advance_web_session(session, 10.0)
    assert session.engine.state.twitch >= 90.0 and session.engine.state.tof >= 90.0
    result = session.apply_command("sugammadex", {"mg_per_kg": 16.0})
    assert not result.get("feedback")


def test_sugammadex_dose_selection_feedback():
    """Low, excessive, and post-recovery sugammadex doses emit separate dose-selection advisories."""
    low = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "guided"})
    fb_low = json.loads(low.command("sugammadex", '{"mg_per_kg": 2}')).get("feedback")
    assert fb_low is not None and fb_low["code"] == "sugammadex_dose_low"

    high = WebSession({"scenario_id": "emergence_tiva", "practice_mode": "guided"})
    fb_high = json.loads(high.command("sugammadex", '{"mg_per_kg": 16}')).get("feedback")
    assert fb_high is not None and fb_high["code"] == "sugammadex_dose_high"

    extra = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "guided"})
    extra.engine.config.dt = 0.5
    extra.command("run", '{"running": true}')
    extra.command("speed", '{"value": 20}')
    extra.command("sugammadex", '{"mg_per_kg": 4}')
    for _ in range(60):
        extra.advance(0.25)
        if extra.engine.state.tof >= 95.0:
            break
    fb_extra = json.loads(extra.command("sugammadex", '{"mg_per_kg": 6}')).get("feedback")
    assert fb_extra is not None and fb_extra["code"] == "sugammadex_unnecessary"


def test_cpb_low_act_and_protamine_on_bypass_blocks(engine_factory, advance_time):
    """Starting CPB below therapeutic ACT blocks, protamine during CPB/ECMO blocks,
    and stopping CPB while cross-clamped blocks (while un-clamped residual cardioplegia warns)."""
    ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=11), start=True)
    hep = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=11), start=True)
    hep.give_drug_bolus("heparin", 300.0 * hep.patient.weight)
    advance_time(ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(hep, 60.0, dt=1.0, monitors=False)

    block_low = check_extracorporeal_start(ctrl, "cpb")
    assert block_low is not None and block_low.code == "cpb_low_act" and block_low.blocked
    assert check_extracorporeal_start(hep, "cpb") is None

    hep.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=0.0)
    block_cpb = check_drug_administration(hep, "protamine")
    assert block_cpb is not None and block_cpb.code == "protamine_on_bypass" and block_cpb.blocked
    hep.set_cpb_cross_clamp(True)
    block_clamp = check_extracorporeal_stop(hep)
    assert block_clamp is not None and block_clamp.code == "cpb_stop_while_clamped" and block_clamp.blocked
    hep.set_cpb_cross_clamp(False)
    hep.extracorporeal.cardioplegia.protection = 0.5
    warn_prot = check_extracorporeal_stop(hep)
    assert warn_prot is not None and warn_prot.code == "cpb_stop_while_clamped" and not warn_prot.blocked
    hep.extracorporeal.cardioplegia.protection = 0.0
    assert check_extracorporeal_stop(hep) is None
    hep.start_vv_ecmo(blood_flow_l_min=4.0, prime_volume_ml=0.0)
    block_vv = check_drug_administration(hep, "protamine")
    assert block_vv is not None and block_vv.code == "protamine_on_bypass" and block_vv.blocked
    hep.start_va_ecmo(blood_flow_l_min=4.0, prime_volume_ml=0.0)
    block_va = check_drug_administration(hep, "protamine")
    assert block_va is not None and block_va.code == "protamine_on_bypass" and block_va.blocked
    hep.stop_extracorporeal(reinfuse=False)
    assert check_drug_administration(hep, "protamine") is None


def test_bicarbonate_clinical_safety_warnings(engine_factory):
    """Non-blocking warnings fire when giving NaHCO3 during alkalemia or severe hypernatremia."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1))
    assert check_drug_administration(eng, "sodium_bicarbonate") is None

    eng.state.ph = 7.55
    fb_alk = check_drug_administration(eng, "sodium_bicarbonate")
    assert fb_alk is not None and fb_alk.code == "bicarbonate_in_alkalemia" and not fb_alk.blocked

    eng.state.ph = 7.38
    eng.state.sodium = 158.0
    fb_na = check_drug_administration(eng, "sodium_bicarbonate")
    assert fb_na is not None and fb_na.code == "bicarbonate_in_hypernatremia" and not fb_na.blocked


def test_insulin_hypoglycemia_and_hypokalemia_warnings(engine_factory):
    """Non-blocking warnings fire when giving insulin during hypoglycemia or hypokalemia."""
    eng = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=185.0)
    assert check_drug_administration(eng, "insulin") is None

    hypo = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=58.0)
    fb_hypo = check_drug_administration(hypo, "insulin")
    assert fb_hypo is not None and fb_hypo.code == "insulin_in_hypoglycemia" and not fb_hypo.blocked

    eng.state.potassium = 3.1
    fb_k = check_drug_administration(eng, "insulin")
    assert fb_k is not None and fb_k.code == "insulin_in_hypokalemia" and not fb_k.blocked


def test_last_contraindicated_drug_warnings_and_weight_based_epi_limit(engine_factory, advance_time):
    """Active LAST flags all ASRA contraindicated drugs and enforces the 1 mcg/kg epinephrine limit."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=7), start=True)
    eng.set_airway_mode("ETT")
    eng.set_fgf(10.0, 0.0, 0.0)
    eng.set_vent_power(True)
    eng.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(eng, 40.0, dt=1.0, monitors=False)
    assert eng.toxicity.active

    for key, amt, code in (
        ("vaso", 40.0, "vasopressin_in_last"),
        ("esmolol", 30.0, "beta_blocker_in_last"),
        ("labetalol", 10.0, "beta_blocker_in_last"),
        ("flumazenil", 0.2, "flumazenil_in_last"),
        ("epi", 1000.0, "high_dose_epi_in_last"),
        ("propofol", 100.0, "propofol_in_last_cv"),
        ("lidocaine", 50.0, "lidocaine_in_last"),
        ("bupivacaine", 50.0, "lidocaine_in_last"),
        ("ropivacaine", 50.0, "lidocaine_in_last"),
    ):
        fb = check_drug_administration(eng, key, amount=amt)
        assert fb is not None and fb.code == code
    assert check_drug_administration(eng, "epi", amount=50.0) is None

    # For a 50 kg patient, 50 mcg (1 mcg/kg) is allowed while 100 mcg (2 mcg/kg) warns.
    small = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=19),
        start=True, weight=50.0, height=160.0, sex="female",
    )
    small.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(small, 20.0, dt=1.0, monitors=False)
    assert check_drug_administration(small, "epi", amount=50.0) is None
    fb_high = check_drug_administration(small, "epi", amount=100.0)
    assert fb_high is not None and fb_high.code == "high_dose_epi_in_last"


def test_magnesium_warns_in_severe_renal_impairment(engine_factory):
    """Magnesium sulfate warns when renal function is severely impaired."""
    ckd = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, renal_function=0.2)
    fb_mg = check_drug_administration(ckd, "magnesium_sulfate", amount=4.0)
    assert fb_mg is not None and fb_mg.code == "magnesium_in_renal_impairment"


def test_cumulative_max_dose_ceilings_block(engine_factory, advance_time):
    """Cumulative ceilings block further methylene blue (>7 mg/kg), dantrolene (>10 mg/kg),
    tranexamic acid (>50 mg/kg, max 4 g), and 20% lipid emulsion (>12 mL/kg)."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    w = eng.patient.weight

    eng.give_drug_bolus("methylene_blue", 1.5 * w)
    assert check_drug_administration(eng, "methylene_blue", amount=2.0 * w) is None
    fb_mb = check_drug_administration(eng, "methylene_blue", amount=6.0 * w)
    assert fb_mb is not None and fb_mb.code == "methylene_blue_max_dose" and fb_mb.blocked

    eng.give_drug_bolus("dantrolene", 7.5 * w)
    assert check_drug_administration(eng, "dantrolene", amount=2.5 * w) is None
    fb_dant = check_drug_administration(eng, "dantrolene", amount=3.0 * w)
    assert fb_dant is not None and fb_dant.code == "dantrolene_max_dose" and fb_dant.blocked

    eng.give_drug_bolus("txa", 2000.0)
    assert check_drug_administration(eng, "txa", amount=1000.0) is None
    fb_txa = check_drug_administration(eng, "txa", amount=2000.0)
    assert fb_txa is not None and fb_txa.code == "txa_max_dose" and fb_txa.blocked
    eng.give_drug_bolus("txa", 1450.0)
    eng.set_drug_rate("txa", 2000.0)
    advance_time(eng, 100.0, dt=5.0, monitors=False)
    fb_txa_rate = check_drug_administration(eng, "txa")
    assert fb_txa_rate is not None and fb_txa_rate.code == "txa_max_dose" and fb_txa_rate.blocked

    eng.give_lipid_emulsion(10.0 * w)
    assert check_drug_administration(eng, "lipid", amount=1.5 * w) is None
    fb_lip = check_drug_administration(eng, "lipid", amount=3.0 * w)
    assert fb_lip is not None and fb_lip.code == "lipid_max_dose" and fb_lip.blocked

    # Every drug's max_c1 allows at least a full single max_bolus on a 50 kg elderly patient,
    # while repeated massive boluses block at the validated plasma ceiling.
    from anasim.core.drug_registry import DRUG_REGISTRY

    small = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=2),
        start=True, age=85, weight=50.0, height=150.0, sex="female",
    )
    for spec in DRUG_REGISTRY:
        if spec.max_c1 is not None and spec.allow_bolus:
            fb_single = check_drug_administration(small, spec.key, amount=spec.max_bolus)
            codes = {i.code for i in fb_single.all_items()} if fb_single is not None else set()
            assert "drug_model_ceiling" not in codes, f"{spec.key} max_bolus exceeds max_c1 on 50 kg patient"

    eng.give_drug_bolus("propofol", 500.0)
    eng.give_drug_bolus("propofol", 500.0)
    eng.give_drug_bolus("propofol", 500.0)
    fb_ceil = check_drug_administration(eng, "propofol", amount=500.0)
    assert fb_ceil is not None and fb_ceil.code == "drug_model_ceiling" and fb_ceil.blocked


def test_efona_responsiveness_checks_stimulation_and_removal_feedback(engine_factory, advance_time):
    """eFONA blocks non-emergent awake placement, warns on inadequate hypnosis in emergencies or
    paralysis with a strong pressor/BIS surge, attenuates under deep anesthesia, produces no surge
    in cardiac arrest, and blocks intraoperative surgical-airway removal."""
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    # A prior routine Grade I intubation does not turn a recovered awake patient into an airway emergency.
    awake.airway_crisis.laryngoscopy_attempts = 1
    hr0, map0 = awake.state.hr, awake.state.map
    fb_awake = awake.perform_fona()
    assert fb_awake is not None and fb_awake.blocked and fb_awake.code == "awake_fona"
    assert awake.state.airway_mode.value == "None"
    assert not awake.airway_crisis.fona_performed
    advance_time(awake, 40.0, dt=0.5, monitors=False)
    assert abs(awake.state.hr - hr0) < 2.0 and abs(awake.state.map - map0) < 2.0

    # Awake CICO emergency is not blocked, warns of awareness, and elicits strong pressor/BIS surge.
    cico_awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    cico_awake.set_difficult_airway("severe_cico")
    cico_ctrl = copy.deepcopy(cico_awake)
    fb_cico = cico_awake.perform_fona()
    assert fb_cico is not None and not fb_cico.blocked and fb_cico.code == "fona_awareness"
    assert cico_awake.state.airway_mode.value == "FONA"
    peak_dhr = peak_dmap = peak_dbis = 0.0
    for _ in range(90):
        advance_time(cico_awake, 0.5, dt=0.5, monitors=False)
        advance_time(cico_ctrl, 0.5, dt=0.5, monitors=False)
        peak_dhr = max(peak_dhr, cico_awake.state.hr - cico_ctrl.state.hr)
        peak_dmap = max(peak_dmap, cico_awake.state.map - cico_ctrl.state.map)
        peak_dbis = max(peak_dbis, cico_awake.state.bis - cico_ctrl.state.bis)
    assert peak_dhr > 25.0 and peak_dmap > 25.0 and peak_dbis > 4.0

    # Paralyzed without hypnosis emits fona_awareness with strong unblunted pressor surge.
    par = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    par.give_drug_bolus("roc", 60.0)
    advance_time(par, 90.0, dt=0.5, monitors=False)
    par_ctrl = copy.deepcopy(par)
    fb_par = par.perform_fona()
    assert fb_par is not None and not fb_par.blocked and fb_par.code == "fona_awareness"
    advance_time(par, 35.0, dt=0.5, monitors=False)
    advance_time(par_ctrl, 35.0, dt=0.5, monitors=False)
    assert par.state.hr - par_ctrl.state.hr > 25.0 and par.state.map - par_ctrl.state.map > 25.0

    # Deep TIVA without airway crisis warns unnecessary_fona with attenuated pressor response;
    # intraoperative eFONA removal is blocked.
    deep = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=1), start=True)
    deep.set_airway_mode("Mask")
    deep.set_fgf(8.0, 0.0)
    deep.set_vent_settings(rr=12, vt=0.5, peep=5, ie="1:2", mode="VCV")
    deep.set_vent_power(True)
    deep.enable_tci("propofol", 4.0)
    deep.enable_tci("remi", 4.0)
    advance_time(deep, 200.0, dt=0.5, monitors=False)
    deep_ctrl = copy.deepcopy(deep)
    fb_unnec = deep.perform_fona()
    assert fb_unnec is not None and not fb_unnec.blocked and fb_unnec.code == "unnecessary_fona"
    advance_time(deep, 35.0, dt=0.5, monitors=False)
    advance_time(deep_ctrl, 35.0, dt=0.5, monitors=False)
    assert 5.0 < deep.state.hr - deep_ctrl.state.hr < 22.0
    assert 5.0 < deep.state.map - deep_ctrl.state.map < 25.0
    fb_rem = check_airway_removal(deep)
    assert fb_rem is not None and fb_rem.blocked and fb_rem.code == "fona_removal_blocked"

    # Cardiac arrest produces zero pressor surge on eFONA.
    arrest = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    arrest.set_rhythm("ASYSTOLE")
    advance_time(arrest, 25.0, dt=0.5, monitors=False)
    arrest.perform_fona()
    advance_time(arrest, 35.0, dt=0.5, monitors=False)
    assert arrest.state.hr == 0.0 and arrest.state.map < 20.0


def test_concurrent_drug_and_blocked_neuraxial_safety_warnings(engine_factory):
    """Concurrent drug warnings are preserved across clinical_actions/web, while a blocked neuraxial
    action reports only its blocking code without logging unadministered drug warnings."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=21), start=True)
    eng.malignant_hyperthermia.active = True
    eng.state.potassium = 6.2
    fb_sux = check_drug_administration(eng, "succinylcholine", amount=100.0)
    assert fb_sux is not None
    codes = {item.code for item in fb_sux.all_items()}
    assert {"succinylcholine_in_mh", "succinylcholine_in_hyperkalemia", "awake_neuromuscular_block"} <= codes

    hypo_eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=21), start=True, baseline_glucose=55.0,
    )
    hypo_eng.state.potassium = 3.0
    fb_ins = check_drug_administration(hypo_eng, "insulin", amount=5.0)
    assert fb_ins is not None and {i.code for i in fb_ins.all_items()} == {
        "insulin_in_hypoglycemia", "insulin_in_hypokalemia",
    }
    eng.state.ph = 7.56
    eng.state.sodium = 160.0
    fb_bic = check_drug_administration(eng, "sodium_bicarbonate", amount=50.0)
    assert fb_bic is not None and {i.code for i in fb_bic.all_items()} == {
        "bicarbonate_in_alkalemia", "bicarbonate_in_hypernatremia",
    }

    sess = WebSession({"scenario_id": "last_crisis", "practice_mode": "guided"})
    sess.engine.trigger_last_crisis("bupivacaine", 60.0)
    sess.engine.state.heparin_u_ml = 1.0
    res_sp = command(sess, "neuraxial_spinal", drug="lidocaine", dose_mg=50.0, baricity="hyperbaric")
    assert res_sp["feedback"]["code"] == "neuraxial_coagulopathy"
    assert res_sp["feedback"]["level"] == "blocked"
    assert "ASRA" in res_sp["feedback"]["message"]
    assert sess.case_run is not None
    safety_codes = {s["code"] for s in sess.case_run.safety}
    assert "neuraxial_coagulopathy" in safety_codes
    assert "lidocaine_in_last" not in safety_codes


def test_age_and_weight_scaled_safety_thresholds(engine_factory):
    """Propofol TCI/intubation thresholds scale with age and LAST CV propofol ceiling scales with weight."""
    old = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=22),
        start=True, age=85, weight=50.0, height=155.0, sex="female",
    )
    old.set_drug_target("propofol", 2.5)
    assert check_drug_administration(old, "roc", amount=35.0) is None
    old.pk["propofol"].state.ce = old.pk["propofol"].state.ce_response = 1.55
    assert check_intubation(old) is None

    old.trigger_last_crisis("bupivacaine", 50.0)
    old.toxicity.conduction_block = 0.40
    fb_last_prop = check_drug_administration(old, "propofol", amount=49.0)
    assert fb_last_prop is not None and fb_last_prop.code == "propofol_in_last_cv"
    obese = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=23),
        start=True, age=40, weight=180.0, height=180.0, sex="male",
    )
    obese.trigger_last_crisis("bupivacaine", 90.0)
    obese.toxicity.conduction_block = 0.40
    assert check_drug_administration(obese, "propofol", amount=50.0) is None


def test_sugammadex_sux_wording_independent_intubation_note_and_blocked_laryngospasm(
    engine_factory, advance_time,
):
    """Sugammadex during succinylcholine/Phase II fade does not claim complete recovery,
    independent mode keeps intubation_note on attempt >3, and blocked awake intubation never spasms."""
    sux = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=24), start=True)
    sux.give_drug_bolus("roc", 2.0)
    advance_time(sux, 30.0, dt=1.0, monitors=False)
    sux.give_drug_bolus("succinylcholine", 100.0)
    advance_time(sux, 60.0, dt=1.0, monitors=False)
    fb_sug = check_sugammadex_dose(sux, 2.0)
    assert fb_sug is not None and fb_sug.code == "sugammadex_unnecessary"
    assert "recovery is already complete" not in fb_sug.message.lower()
    assert "succinylcholine" in fb_sug.message.lower()

    sux._pk_succinylcholine.state.ce = 0.0
    sux._pk_succinylcholine.phase2_exposure = 42.0  # Phase II fade with T1 >= 90%, TOF < 90%
    fb_p2 = check_sugammadex_dose(sux, 2.0)
    assert fb_p2 is not None and fb_p2.code == "sugammadex_unnecessary"
    assert "recovery is already complete" not in fb_p2.message.lower()
    assert "succinylcholine" in fb_p2.message.lower()

    ind = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    ind.engine.airway_crisis.laryngoscopy_attempts = 3
    res_vl = command(ind, "airway", mode="ETT", technique="vl")
    assert res_vl is not None and res_vl["feedback"]["code"] == "intubation_note"
    assert ind.case_run is not None
    assert "repeated_laryngoscopy" in {s["code"] for s in ind.case_run.safety}

    sp = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=25), start=True)
    sp.give_drug_bolus("propofol", 55.0)
    advance_time(sp, 35.0, dt=0.5, monitors=False)
    fb_blk = sp.attempt_intubation("dl")
    assert fb_blk is not None and fb_blk.blocked
    advance_time(sp, 15.0, dt=0.5, monitors=False)
    assert sp.state.laryngospasm == 0.0


@pytest.mark.clinical
def test_non_paralyzed_intubation_requires_airway_reflex_suppression(engine_factory, advance_time):
    """Erhan 2003, Woods and Allam 2005: etomidate or ketamine alone (or etomidate with routine fentanyl)
    does not suppress laryngeal reflexes enough for non-paralyzed tracheal intubation, whereas
    propofol or adequate neuromuscular blockade allows intubation."""
    for drug, dose in (("etomidate", 21.0), ("ketamine", 140.0)):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True, age=40.0, weight=70.0, height=170.0, sex="male",
        )
        eng.give_drug_bolus(drug, dose)
        advance_time(eng, 60.0, dt=1.0, monitors=False)
        fb = check_intubation(eng)
        assert fb is not None and fb.blocked and fb.code == "airway_reflexes_intact"

    etom_fent = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=170.0, sex="male",
    )
    etom_fent.give_drug_bolus("fentanyl", 140.0)
    advance_time(etom_fent, 120.0, dt=1.0, monitors=False)
    etom_fent.give_drug_bolus("etomidate", 21.0)
    advance_time(etom_fent, 60.0, dt=1.0, monitors=False)
    fb_ef = check_intubation(etom_fent)
    assert fb_ef is not None and fb_ef.blocked and fb_ef.code == "airway_reflexes_intact"

    etom_roc = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=170.0, sex="male",
    )
    etom_roc.give_drug_bolus("etomidate", 21.0)
    etom_roc.give_drug_bolus("roc", 42.0)
    advance_time(etom_roc, 90.0, dt=1.0, monitors=False)
    assert check_intubation(etom_roc) is None

    prop = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=170.0, sex="male",
    )
    prop.give_drug_bolus("fentanyl", 140.0)
    advance_time(prop, 120.0, dt=1.0, monitors=False)
    prop.give_drug_bolus("propofol", 175.0)
    advance_time(prop, 60.0, dt=1.0, monitors=False)
    assert check_intubation(prop) is None


def test_reverse_order_protamine_bypass_and_direct_fona_removal_guards(engine_factory, advance_time):
    """Pre-started protamine blocks extracorporeal start across CPB/VA/VV, pre-started lipid warns,
    and direct attempt_intubation / attempt_sga cannot silently overwrite an active FONA airway."""
    from anasim.core.state import AirwayType

    for mode in ("cpb", "va_ecmo", "vv_ecmo"):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=31), start=True)
        eng.give_drug_bolus("heparin", 25000.0)
        advance_time(eng, 10.0, dt=1.0, monitors=False)
        eng.set_drug_rate("protamine", 30.0)
        fb = check_extracorporeal_start(eng, mode=mode)
        assert fb is not None and fb.blocked and fb.code == "protamine_on_bypass"

    lip = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=32), start=True)
    lip.give_drug_bolus("heparin", 25000.0)
    advance_time(lip, 10.0, dt=1.0, monitors=False)
    lip.set_lipid_infusion(15.0)
    fb_lip = check_extracorporeal_start(lip, mode="cpb")
    assert fb_lip is not None and not fb_lip.blocked and fb_lip.code == "lipid_on_extracorporeal"

    fona = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=33), start=True)
    fona.perform_fona()
    assert fona.state.airway_mode == AirwayType.FONA
    fb_int = fona.attempt_intubation("dl")
    fb_sga = fona.attempt_sga()
    assert fb_int is not None and fb_int.blocked and fb_int.code == "fona_removal_blocked"
    assert fb_sga is not None and fb_sga.blocked and fb_sga.code == "fona_removal_blocked"
    assert fona.state.airway_mode == AirwayType.FONA


@pytest.mark.invariant
def test_continuous_txa_and_lipid_infusions_autostop_at_cumulative_ceilings(advance_time):
    """Continuous TXA and 20% lipid infusions auto-stop cleanly when reaching their cumulative ceilings."""
    s_auto = WebSession({"age": 40, "weight": 70, "height": 170, "sex": "male", "mode": "awake"})
    s_auto.engine.start()
    s_auto.engine.toxicity.add_lipid(700.0)
    command(s_auto, "drug_bolus", key="txa", amount=2000)
    command(s_auto, "drug_bolus", key="txa", amount=1450)
    command(s_auto, "drug_rate", key="txa", rate=2000)
    command(s_auto, "lipid_rate", ml_min=200)
    advance_time(s_auto.engine, 150.0, dt=5.0, monitors=False)
    assert s_auto.engine.lipid_infusion_ml_min == 0.0
    assert s_auto.engine.toxicity.total_lipid_ml == pytest.approx(12.0 * 70.0, abs=1.0)
    assert s_auto.engine.infusion_rates["txa"] == 0.0
    assert s_auto.engine.txa_total_mg == pytest.approx(3500.0, abs=5.0)
