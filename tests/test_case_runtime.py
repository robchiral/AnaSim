"""Case events and debriefs must work independently of instructional progression."""

import json

import numpy as np
import pytest

from anasim.core.action_log import (
    ACTION_COAG_PANEL,
    ACTION_DRUG_BOLUS,
    ACTION_FLUID,
    ACTION_OXYGEN_SUPPLY,
    ACTION_PACING,
    ActionRecord,
)
from anasim.core.clinical_actions import ActionFeedback
from anasim.monitors.neuromuscular import TwitchReading
from anasim.scenarios import SCENARIO_REGISTRY
from anasim.scenarios.base import patient_stable, require_map_at_least
from anasim.scenarios.runtime import _describe
from anasim.web import EVENT_COMMANDS, WebSession


def command(session, name, /, **args):
    return json.loads(session.command(name, json.dumps(args)))


@pytest.mark.parametrize("spec", SCENARIO_REGISTRY, ids=lambda s: s.id)
def test_independent_cases_send_no_guide_text_and_end_with_a_debrief(spec):
    session = WebSession({"scenario_id": spec.id, "practice_mode": "independent"})
    state = session.snapshot()["scenario"]
    assert state["mode"] == "independent" and state["briefing"]
    assert not {"instruction", "title", "index", "status", "met", "target_tab", "outcomes"} & state.keys()
    assert state["hint"] is state["debrief"] is None
    with pytest.raises(ValueError, match="guided"):
        command(session, "scenario_next")
    result = command(session, "case_finish")["debrief"]
    assert len(result["outcomes"]) >= 3


@pytest.mark.parametrize("mode", ["guided", "independent"])
@pytest.mark.parametrize("case,event", [
    ("hemorrhage_response", "hemorrhage"),
    ("sepsis_response", "sepsis"),
    ("anaphylaxis_response", "anaphylaxis"),
    ("malignant_hyperthermia", "malignant_hyperthermia"),
    ("oxygen_supply_failure", "oxygen_supply"),
])
def test_crises_start_once_on_the_case_clock_without_clicking_steps(mode, case, event, advance_web_session):
    session = WebSession({"scenario_id": case, "practice_mode": mode})
    session.engine.config.dt = 0.5
    assert session.case_run is not None
    assert session.snapshot()["scenario"]["actions"] == []
    if event == "malignant_hyperthermia":
        # MH starts pre-established on low-flow maintenance with visible signs and seeded trends.
        assert session.case_run.fired == {"malignant_hyperthermia"}
        assert session.engine.malignant_hyperthermia.active
        assert session.engine.state.display_etco2 > 45.0 and session.engine.state.muscle_rigidity
        assert json.loads(session.info())["trends"][0]["time"] < 0.0
        observations = session.snapshot()["scenario"]["observations"]
        assert len(observations) == 1 and observations[0]["time"] == pytest.approx(0, abs=0.01)
        advance_web_session(session, 60)
        assert session.snapshot()["scenario"]["observations"] == observations
        return

    assert not session.case_run.fired
    if event == "sepsis":
        assert session.engine.state.temp_c > 38.0 and session.engine.state.lactate >= 2.0
        assert json.loads(session.info())["trends"][0]["time"] < 0.0
        advance_web_session(session, 16)
        assert session.case_run.fired == {"sepsis_decompensation"}
        first_obs = session.snapshot()["scenario"]["observations"]
        assert len(first_obs) == 1 and first_obs[0]["time"] == pytest.approx(15, abs=0.51)
        advance_web_session(session, 74)
        assert session.case_run.fired == {"sepsis_decompensation", "sepsis_hypotension"}
        observations = session.snapshot()["scenario"]["observations"]
        assert len(observations) == 2 and observations[1]["time"] > observations[0]["time"]
        assert session.engine.state.map < 65
        assert session.engine.state.monitored_blood_pressure(True)[2] < 65
        advance_web_session(session, 30)
        assert session.snapshot()["scenario"]["observations"] == observations
    elif event == "anaphylaxis":
        advance_web_session(session, 20)
        assert session.case_run.fired == {"anaphylaxis_onset"}
        assert session.snapshot()["scenario"]["observations"] == []
        advance_web_session(session, 35)
        assert session.case_run.fired == {"anaphylaxis_onset", "anaphylaxis"}
        observations = session.snapshot()["scenario"]["observations"]
        assert len(observations) == 1 and observations[0]["time"] > 30
        advance_web_session(session, 35)
        assert session.snapshot()["scenario"]["observations"] == observations
        assert session.engine.state.map < 65
        assert session.engine.state.monitored_blood_pressure(True)[2] < 65
        assert session.engine.state.alarms.get("Ppeak", {}).get("high") is True
        assert session.engine.state.alarms.get("MAP", {}).get("low") is True
    else:
        if event == "hemorrhage":
            assert 500.0 <= session.engine.state.blood_out_ml <= 850.0
            assert session.engine.state.map > 65.0
            assert json.loads(session.info())["trends"][0]["time"] < 0.0
        onset = 20 if event == "hemorrhage" else 30
        advance_web_session(session, onset + 1)
        assert session.case_run.fired == {event}
        observations = session.snapshot()["scenario"]["observations"]
        assert len(observations) == 1 and observations[0]["time"] == pytest.approx(onset, abs=0.51)
        advance_web_session(session, 59)
        assert session.snapshot()["scenario"]["observations"] == observations


def test_anaphylaxis_recovery_requires_current_pressure_and_cuff_reassessment(advance_web_session):
    session = WebSession({"scenario_id": "anaphylaxis_response", "arterial_line_enabled": False})
    session.engine.config.dt = 0.5
    advance_web_session(session, 41)
    command(session, "scenario_next")
    command(session, "drug_bolus", key="epi", amount=100)
    command(session, "fgf", o2=10, air=0, n2o=0)
    command(session, "scenario_next")
    command(session, "fluid", kind="crystalloid", volume_ml=1000)
    command(session, "scenario_next")
    command(session, "case_action", action="stop_trigger")
    assert session.engine.state.map < 65
    state = session.snapshot()["scenario"]
    assert state["id"] == "STABILIZE" and not state["met"]
    assert session.engine.state.monitored_blood_pressure(False)[2] >= 65
    assert "reassess blood pressure" in state["status"].lower()
    command(session, "scenario_next")
    assert not session.snapshot()["scenario"]["complete"]

    command(session, "drug_rate", key="epi", rate=6)
    max_sbp = 0.0
    for _ in range(20):
        advance_web_session(session, 2)
        max_sbp = max(max_sbp, session.engine.state.sbp)
        if session.engine.anaphylaxis.severity >= 0.35:
            assert not session.snapshot()["scenario"]["met"]
    assert max_sbp < 260.0
    advance_web_session(session, 160)
    assert session.engine.state.map >= 65
    status = session.snapshot()["scenario"]["status"]
    assert "measure blood pressure again" in status.lower()
    command(session, "scenario_next")
    assert not session.snapshot()["scenario"]["complete"]
    command(session, "nibp")
    advance_web_session(session, 12)
    assert session.snapshot()["scenario"]["met"]
    command(session, "scenario_next")
    state = session.snapshot()["scenario"]
    assert state["complete"]
    assert all(outcome["achieved"] for outcome in state["debrief"]["outcomes"])


def test_early_crisis_treatment_and_timeline_entries_without_following_the_guide(advance_web_session):
    session = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    session.engine.config.dt = 0.5
    advance_web_session(session, 42)
    command(session, "drug_bolus", key="epi", amount=100)
    command(session, "fluid", kind="crystalloid", volume_ml=1000)
    command(session, "fluid", kind="saline", volume_ml=500)
    command(session, "calcium_chloride", mg=1000)
    command(session, "blood_gas")
    command(session, "case_action", action="stop_trigger")
    report = command(session, "case_finish")["debrief"]
    outcomes = {o["id"]: o["achieved"] for o in report["outcomes"]}
    assert outcomes["epinephrine"] and outcomes["volume"] and outcomes["source"]
    timeline = [item["text"] for item in report["timeline"]]
    assert any("1000 mL" in text and "ringer" in text.lower() for text in timeline)
    assert any("500 mL" in text and "saline" in text.lower() for text in timeline)
    assert any("Calcium chloride" in text and "1000 mg" in text for text in timeline)
    assert any("blood gas" in text.lower() for text in timeline)
    doses = [r for r in session.engine.actions.since_case(ACTION_DRUG_BOLUS) if r.label == "epi"]
    assert len(doses) == 1 and doses[0].amount == 100


def test_manual_breath_and_o2_flush_appear_accurately_in_case_timeline():
    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"})
    command(session, "airway", mode="Mask")
    command(session, "apl", cmh2o=20)
    command(session, "bag_breath")
    command(session, "o2_flush")
    report = command(session, "case_finish")["debrief"]
    timeline = [item["text"] for item in report["timeline"]]
    assert any("Manual breath" in text for text in timeline)
    assert any("flush" in text.lower() and ("o₂" in text.lower() or "o2" in text.lower()) for text in timeline)
    assert not any("bag ventilation stopped" in text.lower() for text in timeline)


def test_position_change_and_action_records_format_for_debrief_timeline():
    """Patient positioning logs in the debrief timeline and _describe formats blood products, labs, O2, and pacing."""
    session = WebSession({
        "scenario_id": "hemorrhage_response",
        "practice_mode": "independent",
        "sex": "female",
        "gestational_age_weeks": 39.0,
    })
    command(session, "position", position="left_lateral")
    debrief = command(session, "case_finish")["debrief"]
    assert any("left lateral" in item["text"].lower() for item in debrief["timeline"])

    cases = (
        (ActionRecord(10.0, ACTION_FLUID, "ffp", 500.0), ("500 mL", "FFP")),
        (ActionRecord(10.0, ACTION_FLUID, "platelets", 250.0), ("250 mL", "platelets")),
        (ActionRecord(10.0, ACTION_FLUID, "cryoprecipitate", 100.0), ("100 mL", "cryoprecipitate")),
        (ActionRecord(10.0, ACTION_FLUID, "cardioplegia_buckberg", 1000.0), ("1000 mL", "cardioplegia")),
        (ActionRecord(10.0, ACTION_COAG_PANEL, "coag_panel", 1.4), ("coagulation panel", "1.40")),
        (ActionRecord(10.0, ACTION_OXYGEN_SUPPLY, "cylinder_open", 1900.0), ("cylinder", "1900")),
        (ActionRecord(10.0, ACTION_OXYGEN_SUPPLY, "o2_cylinder_open", 0.0), ("oxygen supply", "o2_cylinder_open")),
        (ActionRecord(10.0, ACTION_PACING, "vvi:transcutaneous", 80.0), ("pacing", "vvi", "80/min")),
    )
    for rec, expected_tokens in cases:
        desc = _describe(rec)
        assert isinstance(desc, str)
        lower_desc = desc.lower()
        for token in expected_tokens:
            assert token.lower() in lower_desc, f"{token!r} missing from {desc!r}"


def test_feedback_and_hints_across_independent_and_guided_modes():
    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"})
    hint = command(session, "case_hint")["hint"]
    assert hint and session.snapshot()["scenario"]["hint"] == hint
    failed = command(session, "airway", mode="ETT")
    assert failed["feedback"]["level"] == "blocked"
    command(session, "dismiss_feedback")
    dose = command(session, "drug_bolus", key="roc", amount=42)
    assert "medication" in dose and "feedback" not in dose
    assert session.snapshot()["controls"]["clinical_feedback"] is None
    report = command(session, "case_finish")["debrief"]
    assert [event["code"] for event in report["safety_events"]] == ["awake_intubation", "awake_neuromuscular_block"]
    assert any("Rocuronium" in item["text"] for item in report["timeline"])
    assert len(report["learning_points"]) <= 3
    assert report["hints_used"] == 1
    assert any(event["kind"] == "hint" for event in report["timeline"])

    guided = WebSession({"scenario_id": "induction_tiva"})
    assert command(guided, "drug_bolus", key="roc", amount=42)["feedback"]["level"] == "warning"
    guided_report = command(guided, "case_finish")["debrief"]
    assert guided_report["safety_events"][0]["code"] == "awake_neuromuscular_block"

    laryngospasm = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"})
    laryngospasm.engine.laryngospasm_severity = 0.9
    fb_resp = command(laryngospasm, "airway", mode="ETT")
    assert fb_resp["feedback"]["code"] == "laryngospasm_blocked"
    spasm_report = command(laryngospasm, "case_finish")["debrief"]
    assert any("laryngospasm" in note.lower() for note in spasm_report["learning_points"])


def test_case_end_freezes_the_report_and_rejects_further_treatment(tmp_path, advance_web_session):
    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"}, recordings_dir=str(tmp_path))
    session.engine.config.dt = 0.5
    command(session, "record", active=True)
    advance_web_session(session, 2)
    report = command(session, "case_finish")["debrief"]
    snap = session.snapshot()
    assert snap["ended"] and not snap["running"] and not snap["recording"]
    assert snap["download"] and snap["scenario"]["debrief"] == report
    commands: list[tuple[str, dict[str, object]]] = [
        ("drug_bolus", {"key": "propofol", "amount": 50}), ("run", {"running": True}),
        ("record", {"active": True}), ("case_hint", {}),
    ]
    for name, args in commands:
        with pytest.raises(ValueError, match="ended"):
            command(session, name, **args)
    ended_at = session.engine.state.time
    session.step(0.2)
    assert session.engine.state.time == ended_at == report["duration"]
    assert command(session, "case_finish")["debrief"] == report

    # Internal CaseRun methods also ignore post-finish ticks, transitions, safety logs, and actions.
    cr = session.case_run
    assert cr is not None
    t_before = cr.elapsed
    hypo_before = cr.hypotension_s
    hypox_before = cr.hypoxemia_s
    safety_before = len(cr.safety)
    session.engine.state.map = 30.0
    session.engine.state.sao2 = 70.0
    cr.before_step()
    cr.observe(10.0)
    cr.record_transition("extubation")
    cr.record_safety(ActionFeedback("test_warn", "test", False))
    assert cr.elapsed == t_before
    assert cr.hypotension_s == hypo_before and cr.hypoxemia_s == hypox_before
    assert len(cr.safety) == safety_before
    assert cr.request_hint() == ""
    assert all(not a["enabled"] for a in cr.snapshot()["actions"])
    with pytest.raises(ValueError, match="ended"):
        cr.act("nonexistent_or_ended")


def test_instructor_commands_cannot_change_a_case_and_case_actions_require_the_event():
    session = WebSession({"scenario_id": "hemorrhage_response", "practice_mode": "independent"})
    event_args: dict[str, dict[str, object]] = {
        "hemorrhage": {"active": True},
        "anaphylaxis": {"active": True},
        "sepsis": {"active": True},
        "malignant_hyperthermia": {"active": True},
        "protamine_reaction": {"active": True},
        "difficult_airway": {"profile": "none"},
        "esophageal_intubation": {"active": True},
        "pneumothorax": {"active": True},
        "pneumoperitoneum": {"active": True},
        "pulmonary_embolism": {"active": True},
        "venous_air_embolism": {"active": True},
        "high_spinal": {"active": True},
        "neuraxial_clear": {},
        "last_crisis": {"active": True},
        "methemoglobinemia": {"active": True},
        "stop_events": {},
        "rhythm": {"name": "VFIB"},
        "obstruction": {"percent": 50},
        "bronchospasm": {"percent": 50},
        "auto_laryngospasm": {"enabled": False},
        "ards_shunt": {"percent": 20},
        "disturbance": {"active": False},
        "disturbance_profile": {"profile": None},
        "oxygen_supply": {"connected": False},
        "gas_pipeline": {"gas": "o2", "connected": False},
    }
    assert set(event_args) == set(EVENT_COMMANDS)
    for name in sorted(EVENT_COMMANDS):
        with pytest.raises(ValueError, match="controlled by the case"):
            command(session, name, **event_args[name])
    with pytest.raises(ValueError, match="not currently available"):
        command(session, "case_action", action="hemostasis")


def test_debrief_metrics_and_true_physiology_bypass_stale_monitors():
    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"})
    run = session.case_run
    assert run is not None
    session.engine.state.map, session.engine.state.sao2 = 55, 85
    session.engine.state.time = 2
    run.observe(2, force=True)
    session.engine.state.map, session.engine.state.sao2 = 75, 98
    session.engine.state.time = 5
    run.observe(3, force=True)
    report = command(session, "case_finish")["debrief"]
    assert report["duration"] == 5
    assert report["physiology"] == {"lowest_map": 55, "lowest_spo2": 85, "hypotension_s": 2, "hypoxemia_s": 2}

    stale = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"})
    stale.engine.state.map = 55
    stale.engine.state.display_spo2 = 98
    stale.engine.state.nibp_map = 90
    stale_report = command(stale, "case_finish")["debrief"]
    stability = next(o for o in stale_report["outcomes"] if o["id"] == "stability")
    assert not stability["achieved"] and stale_report["physiology"]["lowest_map"] == 55


def test_independent_induction_completes_without_a_walkthrough_or_mandatory_paralysis(advance_web_session):
    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent", "tci_enabled": True})
    session.engine.config.dt = 0.5
    command(session, "airway", mode="Mask")
    command(session, "fgf", o2=10, air=0, n2o=0)
    advance_web_session(session, 240)
    command(session, "drug_target", key="propofol", target=4)
    command(session, "drug_target", key="remi", target=4)
    command(session, "bag_mask", active=True)
    advance_web_session(session, 300)
    command(session, "airway", mode="ETT")
    command(session, "vent_power", on=True)
    command(session, "drug_rate", key="nore", rate=6)
    advance_web_session(session, 60)
    assert session.engine.state.tof == session.engine.state.twitch == 100
    report = command(session, "case_finish")["debrief"]
    assert all(outcome["achieved"] for outcome in report["outcomes"])
    assert report["safety_events"] == [] and report["hints_used"] == 0


def test_cardiac_arrest_ends_the_case_with_a_debrief():
    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"})
    session.engine.start()
    session.engine.state.cardiac_arrest = True
    session.engine.state.arrest_reason = "No effective circulation"
    session.engine.hemo.coronary.injury = 1.0
    session.step(0.1)
    snap = session.snapshot()
    assert snap["ended"] and not snap["running"]
    assert snap["scenario"]["debrief"]["reason"] == "cardiac_arrest"


def test_cardiac_arrest_rosc_without_epinephrine_fails_epinephrine_debrief():
    """Three shocks without epinephrine achieve ROSC on shock 3 but fail the epinephrine debrief outcome."""
    ca = WebSession({"scenario_id": "cardiac_arrest", "practice_mode": "independent"})
    ce = ca.engine
    ce._shock_rng = np.random.default_rng(0)
    ce.arrhythmias.rng = np.random.default_rng(0)
    assert ca.case_run is not None and ca.scenario is not None
    ce.start()
    for _ in range(32):
        ca.case_run.before_step()
        ce.step(1.0)
        ca.case_run.observe(1.0)
    ce.set_chest_compressions(True)
    for _ in range(3):
        command(ca, "charge_defibrillator")
        for _ in range(5):
            ce.step(1.0)
        command(ca, "shock", synchronized=False)
    ce.set_chest_compressions(False)
    for _ in range(5):
        ce.step(1.0)
        ca.case_run.observe(1.0)
    debrief = command(ca, "case_finish")["debrief"]
    outcomes = {o["id"]: o["achieved"] for o in debrief["outcomes"]}
    assert outcomes["rosc"] is True and outcomes["epinephrine"] is False


def test_cardiac_arrest_stacked_vs_spaced_shocks_safety_event(advance_web_session):
    """Stacking unsynchronized shocks in cardiac arrest logs stacked_shocks; spacing >= 60 s does not."""
    ca_stack = WebSession({"scenario_id": "cardiac_arrest", "practice_mode": "independent"})
    ca_stack.engine.config.dt = 0.5
    ca_stack.engine._shock_rng = np.random.default_rng(0)
    ca_stack.engine.arrhythmias.rng = np.random.default_rng(0)
    advance_web_session(ca_stack, 32.0)
    command(ca_stack, "compressions", active=True)
    for _ in range(2):
        command(ca_stack, "charge_defibrillator")
        advance_web_session(ca_stack, 5.0)
        command(ca_stack, "shock", synchronized=False)
    debrief_stack = command(ca_stack, "case_finish")["debrief"]
    assert any(ev["code"] == "stacked_shocks" for ev in debrief_stack["safety_events"])

    ca_paced = WebSession({"scenario_id": "cardiac_arrest", "practice_mode": "independent"})
    ca_paced.engine.config.dt = 0.5
    ca_paced.engine._shock_rng = np.random.default_rng(0)
    ca_paced.engine.arrhythmias.rng = np.random.default_rng(0)
    advance_web_session(ca_paced, 32.0)
    command(ca_paced, "compressions", active=True)
    command(ca_paced, "charge_defibrillator")
    advance_web_session(ca_paced, 5.0)
    command(ca_paced, "shock", synchronized=False)
    advance_web_session(ca_paced, 65.0)
    command(ca_paced, "charge_defibrillator")
    advance_web_session(ca_paced, 5.0)
    command(ca_paced, "shock", synchronized=False)
    debrief_paced = command(ca_paced, "case_finish")["debrief"]
    assert not any(ev["code"] == "stacked_shocks" for ev in debrief_paced["safety_events"])


def test_oxygen_supply_recovery_milestone_ignores_pre_failure_o2_and_persists():
    """Pre-failure high O2 earns no recovery credit; post-backup O2 recovery milestone persists."""
    ox = WebSession({"scenario_id": "oxygen_supply_failure", "practice_mode": "independent"})
    assert ox.case_run is not None
    ox.engine.start()
    ox.engine.set_fgf(10.0, 0.0, 0.0)
    for _ in range(5):
        ox.case_run.before_step()
        ox.engine.step(1.0)
        ox.case_run.observe(1.0, force=True)
    assert ox.engine.circuit.composition.fio2 > 0.40 and "oxygen" not in ox.case_run.achieved_at
    for _ in range(30):
        ox.case_run.before_step()
        ox.engine.step(1.0)
        ox.case_run.observe(1.0, force=True)
    assert not ox.engine.circuit.oxygen_supply_connected and "oxygen" not in ox.case_run.achieved_at
    ox.engine.set_oxygen_supply_connected(True)
    ox.engine.circuit.composition.fio2, ox.engine.state.sao2 = 0.55, 98.0
    ox.case_run.observe(force=True)
    assert "oxygen" in ox.case_run.achieved_at
    ox.engine.circuit.composition.fio2 = 0.35
    ox.case_run.observe(force=True)
    assert "oxygen" in ox.case_run.achieved_at


def test_sepsis_debrief_does_not_precredit_vasopressor_at_t0():
    """Ending sepsis_response at t=0 must not pre-credit the vasopressor outcome."""
    fresh = WebSession({"scenario_id": "sepsis_response"})
    debrief0 = command(fresh, "case_finish")["debrief"]
    vaso_t0 = next(o for o in debrief0["outcomes"] if o["id"] == "vasopressor")
    assert vaso_t0["achieved"] is False


def test_earlier_readiness_does_not_mask_residual_block_at_actual_tube_removal():
    session = WebSession({"scenario_id": "emergence_tiva", "practice_mode": "independent"})
    engine, run = session.engine, session.case_run
    assert run is not None
    engine.state.display_bis, engine.state.display_spo2 = 90, 98
    engine.state.rr, engine.state.vt = 12, 500
    engine.resp.state.rr, engine.resp.state.apnea = 12, False
    engine.state.tof = engine.state.twitch = 100
    engine.nmb.reading = TwitchReading(0, "tof", (1, 1, 1, 1), 4, 100, 100, False)
    engine.set_vent_power(False)
    run.observe(force=True)
    assert "readiness" not in run.achieved_at
    # Actual residual block is still present in the underlying PK/PD models.
    command(session, "airway", mode="Mask")
    engine.state.tof = engine.state.twitch = 100
    run.observe(force=True)
    report = command(session, "case_finish")["debrief"]
    outcomes = {o["id"]: o["achieved"] for o in report["outcomes"]}
    assert not outcomes["block"] and not outcomes["readiness"]
    assert report["safety_events"][0]["code"] == "unsafe_airway_removal"


def test_independent_emergence_hint_advances_past_extubation_step(advance_web_session):
    """In independent mode, case_hint advances from TOF confirmation to extubation readiness and then post-extubation care."""
    session = WebSession({"scenario_id": "emergence_tiva", "practice_mode": "independent"})
    engine = session.engine
    engine.config.dt = 1.0
    initial_hint = command(session, "case_hint")["hint"]
    assert "neuromuscular" in initial_hint.lower()

    engine.set_drug_rate("propofol", 0)
    engine.set_drug_rate("remi", 0)
    command(session, "sugammadex", mg_per_kg=4)
    advance_web_session(session, 900)
    command(session, "nmb_mode", mode="tof")
    command(session, "nmb_measure")
    advance_web_session(session, 5)
    pre_extub_hint = command(session, "case_hint")["hint"]
    assert pre_extub_hint and pre_extub_hint != initial_hint
    assert "neuromuscular" not in pre_extub_hint.lower()
    assert "ventilation" in pre_extub_hint.lower() or "tube" in pre_extub_hint.lower()

    engine.set_vent_power(False)
    advance_web_session(session, 120)
    command(session, "airway", mode="Mask")
    command(session, "fgf", o2=8, air=0, n2o=0)
    post_extub_hint = command(session, "case_hint")["hint"]
    assert post_extub_hint and post_extub_hint != pre_extub_hint and post_extub_hint != initial_hint
    assert "removing the tube" not in post_extub_hint.lower()
    assert "end the case" in post_extub_hint.lower() or "recovery" in post_extub_hint.lower()

    premature = WebSession({"scenario_id": "emergence_tiva", "practice_mode": "independent"})
    premature_initial = command(premature, "case_hint")["hint"]
    premature.engine.set_drug_rate("propofol", 0)
    premature.engine.set_drug_rate("remi", 0)
    premature.engine.set_vent_power(False)
    command(premature, "airway", mode="Mask")
    premature_hint = command(premature, "case_hint")["hint"]
    assert premature_hint and premature_hint != premature_initial
    assert "before extubation" not in premature_hint.lower()
    assert "spontaneous breathing" in premature_hint.lower()


@pytest.mark.parametrize(
    ("rhythm", "map_mmhg", "expect_hypotension"),
    [
        ("VFIB", 72.0, True),
        ("SINUS", 82.0, False),
    ],
    ids=["vfib-cpr", "post-rosc-sinus-cpr"],
)
def test_compressions_hypotension_accrual_depends_on_spontaneous_circulation(
    rhythm, map_mmhg, expect_hypotension
):
    """VFIB chest compressions accrue hypotension and fail stability/MAP checks;
    continuing guideline post-shock CPR after ROSC with MAP >= 65 does not."""
    session = WebSession({"scenario_id": "cardiac_arrest", "practice_mode": "independent"})
    assert session.case_run is not None
    engine = session.engine
    engine.set_rhythm(rhythm)
    engine.set_chest_compressions(True)
    engine.state.art_map = engine.state.map = map_mmhg
    engine.state.sao2 = 98.0
    engine._pulseless_s = 0.0
    if expect_hypotension:
        assert not require_map_at_least(65)(engine)[0]
        assert not patient_stable(engine)
    session.case_run.observe(120.0, force=True)
    if expect_hypotension:
        assert session.case_run.hypotension_s >= 120.0
    else:
        assert session.case_run.hypotension_s == 0.0


def test_independent_hints_unlock_on_early_treatment_and_never_spoil_silent_onset(advance_web_session):
    """Early treatment unlocks real hints, while silent-onset scenarios withhold diagnosis before onset."""
    esoph = WebSession({"scenario_id": "esophageal_intubation", "practice_mode": "independent"})
    command(esoph, "airway", mode="Mask")
    assert "watch the monitors" not in command(esoph, "case_hint")["hint"].lower()

    ptx = WebSession({"scenario_id": "tension_pneumothorax", "practice_mode": "independent"})
    ptx.engine.config.dt = 0.5
    assert "watch the monitors" in command(ptx, "case_hint")["hint"].lower()
    advance_web_session(ptx, 11.0)
    command(ptx, "chest_decompress")
    assert "watch the monitors" not in command(ptx, "case_hint")["hint"].lower()

    for scen_id in (
        "anaphylaxis_response",
        "high_spinal",
        "last_crisis",
        "venous_air_embolism",
        "pulmonary_embolism",
        "tension_pneumothorax",
    ):
        sess = WebSession({"scenario_id": scen_id, "practice_mode": "independent"})
        assert sess.case_run is not None
        onset = min(ev.at for ev in sess.case_run.scenario.events)
        sess.engine.config.dt = 0.5
        advance_web_session(sess, onset + 1.0)
        assert sess.case_run.fired
        assert not sess.case_run.observations
        assert sess.case_run.request_hint() == "Watch the monitors as the case progresses."


def test_no_scenario_precredits_outcomes_at_t0_and_sga_rescue_limits_attempts():
    """Ending any scenario immediately at t=0 awards zero outcomes, while rescuing failed_laryngoscopy
    with an SGA without excessive laryngoscopy achieves limit_attempts."""
    for spec in SCENARIO_REGISTRY:
        sess = WebSession({"scenario_id": spec.id, "practice_mode": "independent"})
        debrief = command(sess, "case_finish")["debrief"]
        assert [o["id"] for o in debrief["outcomes"] if o["achieved"]] == [], spec.id

    fl = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    command(fl, "airway", mode="SGA")
    debrief = command(fl, "case_finish")["debrief"]
    outcomes = {o["id"]: o["achieved"] for o in debrief["outcomes"]}
    assert outcomes["limit_attempts"] is True


def test_case_hint_boundaries_and_early_treatment_unlock(advance_web_session):
    """Exact onset boundaries withhold diagnosis hints, early treatment unlocks case actions,
    and failed_laryngoscopy post-cue hint instructs intubation without spoiling Grade III."""
    ox = WebSession({"scenario_id": "oxygen_supply_failure", "practice_mode": "independent"})
    assert ox.case_run is not None
    ox.engine.state.time = ox.case_run.started_at + 30.0
    assert ox.case_run.request_hint() == "Watch the monitors as the case progresses."

    an = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    an.engine.config.dt = 0.5
    advance_web_session(an, 17.0)
    assert an.snapshot()["scenario"]["actions"] == []
    command(an, "drug_bolus", key="epi", amount=50)
    assert any(a["id"] == "stop_trigger" for a in an.snapshot()["scenario"]["actions"])

    fl = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    fl.engine.config.dt = 0.5
    advance_web_session(fl, 2.0)
    hint = command(fl, "case_hint")["hint"].lower()
    assert "attempt tracheal intubation" in hint
    assert "failed laryngoscopy" not in hint and "vl" not in hint


def test_cardiac_arrest_ecpr_timing_and_pre_shock_epinephrine_scoring(advance_web_session):
    """Late VA ECMO without CPR does not credit compressions <= 60 s and marks epinephrine exempt;
    epinephrine given before the first shock does not earn the persistent-VF epinephrine milestone."""
    ecpr = WebSession({"scenario_id": "cardiac_arrest", "practice_mode": "independent"})
    ecpr.engine.config.dt = 0.5
    advance_web_session(ecpr, 31.0)
    advance_web_session(ecpr, 72.0)  # 73 s after arrest onset without compressions
    command(
        ecpr, "extracorporeal_start",
        mode="va_ecmo", blood_flow=4.5, sweep_gas=4.0, sweep_fio2=1.0,
    )
    advance_web_session(ecpr, 5.0)
    debrief_ecpr = command(ecpr, "case_finish")["debrief"]
    outcomes_ecpr = {o["id"]: (o["achieved"], o["exempt"]) for o in debrief_ecpr["outcomes"]}
    assert outcomes_ecpr["compressions"] == (False, False)
    assert outcomes_ecpr["epinephrine"] == (False, True)
    assert outcomes_ecpr["rosc"] == (True, False)
    assert not any("epinephrine" in pt.lower() for pt in debrief_ecpr["learning_points"])

    early = WebSession({"scenario_id": "cardiac_arrest", "practice_mode": "independent"})
    early.engine.config.dt = 0.5
    early.engine._shock_rng = np.random.default_rng(0)
    early.engine.arrhythmias.rng = np.random.default_rng(0)
    advance_web_session(early, 31.0)
    command(early, "compressions", active=True)
    command(early, "drug_bolus", key="epi", amount=1000)
    for _ in range(3):
        command(early, "charge_defibrillator")
        advance_web_session(early, 5.0)
        command(early, "shock", synchronized=False)
        advance_web_session(early, 2.0)
    command(early, "compressions", active=False)
    advance_web_session(early, 5.0)
    debrief_early = command(early, "case_finish")["debrief"]
    outcomes_early = {o["id"]: (o["achieved"], o["exempt"]) for o in debrief_early["outcomes"]}
    assert outcomes_early["epinephrine"] == (False, False)
