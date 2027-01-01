"""Case events and debriefs must work independently of instructional progression."""

import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from anasim.core.action_log import (
    ACTION_COAG_PANEL,
    ACTION_DRUG_BOLUS,
    ACTION_FLUID,
    ACTION_GLUCOSE,
    ACTION_OXYGEN_SUPPLY,
    ACTION_PACING,
    ActionRecord,
)
from anasim.core.clinical_actions import ActionFeedback
from anasim.monitors.neuromuscular import TwitchReading
from anasim.physiology.hemodynamics import RhythmType
from anasim.scenarios import SCENARIO_REGISTRY
from anasim.scenarios.base import patient_stable, require_map_at_least
from anasim.scenarios.runtime import SAFETY_REVIEW, _describe
from anasim.web import EVENT_COMMANDS, WebSession


def command(session, name, /, **args):
    return json.loads(session.command(name, json.dumps(args)))


@pytest.fixture(scope="module")
def _cardiac_arrest_post_onset_base():
    """Shared independent cardiac-arrest session advanced past VF onset (t=31 s)."""
    from anasim.core import runtime as runtime_core

    base = WebSession({"scenario_id": "cardiac_arrest", "practice_mode": "independent"})
    assert base.case_run is not None
    base.engine.config.dt = 0.5
    base.engine._shock_rng = np.random.default_rng(0)
    base.engine.arrhythmias.rng = np.random.default_rng(0)
    base.engine.start()
    for _ in range(31):
        base.case_run.before_step()
        runtime_core.step_simulation(base.engine, 1.0, update_monitors=False)
        base.engine.state.time = round(base.engine.state.time + 1.0, 9)
        base.case_run.observe(1.0)
    base.engine.stop()
    assert base.case_run.fired == {"ventricular_fibrillation"}
    assert base.engine.state.rhythm_type == RhythmType.VFIB
    return base


@pytest.mark.invariant
@pytest.mark.parametrize("spec", SCENARIO_REGISTRY, ids=lambda s: s.id)
def test_independent_cases_send_no_guide_text_and_end_with_a_debrief(spec):
    session = WebSession({"scenario_id": spec.id, "practice_mode": "independent"})
    assert session.scenario is not None and session.case_run is not None
    state = session.snapshot()["scenario"]
    assert state["mode"] == "independent" and state["briefing"]
    assert not {"instruction", "title", "index", "status", "met", "target_tab", "outcomes"} & state.keys()
    assert state["hint"] is state["debrief"] is None
    with pytest.raises(ValueError, match="guided"):
        command(session, "scenario_next")

    hint = command(session, "case_hint")["hint"]
    assert session.snapshot()["scenario"]["hint"] == hint
    if not session.scenario.events or session.case_run.observations:
        assert hint and hint != "Watch the monitors as the case progresses."
    else:
        assert hint == "Watch the monitors as the case progresses."

    result = command(session, "case_finish")["debrief"]
    assert result["hints_used"] == 1
    assert len(result["outcomes"]) >= 3
    assert [o["id"] for o in result["outcomes"] if o["achieved"]] == [], spec.id


@pytest.mark.parametrize("mode", ["guided", "independent"])
@pytest.mark.parametrize("case,event", [
    ("hemorrhage_response", "hemorrhage"),
    ("sepsis_response", "sepsis"),
    ("anaphylaxis_response", "anaphylaxis"),
    ("malignant_hyperthermia", "malignant_hyperthermia"),
    ("oxygen_supply_failure", "oxygen_supply"),
])
def test_crises_start_once_on_the_case_clock_without_clicking_steps(mode, case, event, advance_case):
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
        observations = list(session.snapshot()["scenario"]["observations"])
        assert len(observations) == 1 and observations[0]["time"] == pytest.approx(0, abs=0.01)
        advance_case(session, 60.0, dt=2.0)
        assert session.snapshot()["scenario"]["observations"] == observations
        return

    assert not session.case_run.fired
    if event == "sepsis":
        assert session.engine.state.temp_c > 38.0 and session.engine.state.lactate >= 2.0
        assert json.loads(session.info())["trends"][0]["time"] < 0.0
        advance_case(session, 16.0, dt=1.0)
        assert session.case_run.fired == {"sepsis_decompensation"}
        first_obs = list(session.snapshot()["scenario"]["observations"])
        assert len(first_obs) == 1 and first_obs[0]["time"] == pytest.approx(15, abs=1.01)
        advance_case(session, 69.0, dt=1.0)
        advance_case(session, 5.0, dt=0.5, monitors=True)
        assert session.case_run.fired == {"sepsis_decompensation", "sepsis_hypotension"}
        observations = list(session.snapshot()["scenario"]["observations"])
        assert len(observations) == 2 and observations[1]["time"] > observations[0]["time"]
        assert session.engine.state.map < 65
        assert session.engine.state.monitored_blood_pressure(True)[2] < 65
        advance_case(session, 30.0, dt=2.0)
        assert session.snapshot()["scenario"]["observations"] == observations
    elif event == "anaphylaxis":
        advance_case(session, 20.0, dt=1.0)
        assert session.case_run.fired == {"anaphylaxis_onset"}
        assert session.snapshot()["scenario"]["observations"] == []
        advance_case(session, 35.0, dt=1.0)
        assert session.case_run.fired == {"anaphylaxis_onset", "anaphylaxis"}
        observations = list(session.snapshot()["scenario"]["observations"])
        assert len(observations) == 1 and observations[0]["time"] > 30
        advance_case(session, 25.0, dt=1.0)
        advance_case(session, 10.0, dt=0.5, monitors=True)
        assert session.snapshot()["scenario"]["observations"] == observations
        assert session.engine.state.map < 65
        assert session.engine.state.monitored_blood_pressure(True)[2] < 65
        assert session.engine.state.alarms["Ppeak"]["high"] is True
        assert session.engine.state.alarms["MAP"]["low"] is True
    else:
        if event == "hemorrhage":
            assert 500.0 <= session.engine.state.blood_out_ml <= 850.0
            assert session.engine.state.map > 65.0
            assert json.loads(session.info())["trends"][0]["time"] < 0.0
        onset = 20 if event == "hemorrhage" else 30
        advance_case(session, onset + 1.0, dt=1.0)
        assert session.case_run.fired == {event}
        observations = list(session.snapshot()["scenario"]["observations"])
        assert len(observations) == 1 and observations[0]["time"] == pytest.approx(onset, abs=1.01)
        advance_case(session, 59.0, dt=2.0)
        assert session.snapshot()["scenario"]["observations"] == observations


@pytest.mark.parametrize("mode", ["guided", "independent"])
@pytest.mark.parametrize(
    ("case", "advance_s", "expected_fired", "expected_obs"),
    [
        ("cardiac_arrest", 35.0, {"ventricular_fibrillation"}, 1),
        ("failed_laryngoscopy", 5.0, {"anterior_ready"}, 1),
        ("esophageal_intubation", 20.0, {"esoph_cue"}, 1),
        ("tension_pneumothorax", 80.0, {"ptx_onset", "ptx_cue"}, 1),
        ("venous_air_embolism", 75.0, {"vae_onset", "vae_cue"}, 1),
        ("pulmonary_embolism", 65.0, {"pe_onset", "pe_cue"}, 1),
        ("high_spinal", 105.0, {"accidental_intrathecal", "high_spinal_onset", "apnea_loc_cue"}, 2),
        ("last_crisis", 40.0, {"intravascular_bupivacaine", "last_crisis_onset"}, 1),
        ("right_mainstem_intubation", 90.0, {"lap_insufflation", "mainstem_cue"}, 1),
        ("olv_hypoxemia", 10.0, {"olv_cue"}, 1),
        ("cardiac_tamponade", 10.0, {"tamponade_cue"}, 1),
    ],
)
def test_remaining_timed_crises_fire_once_without_clicking_steps(
    mode, case, advance_s, expected_fired, expected_obs, advance_case,
):
    """Remaining timed-event crises fire their scheduled events and cues once without step clicks."""
    session = WebSession({"scenario_id": case, "practice_mode": mode})
    assert session.case_run is not None
    assert not session.case_run.fired
    advance_case(session, advance_s, dt=1.0)
    assert session.case_run.fired == expected_fired
    observations = list(session.snapshot()["scenario"]["observations"])
    assert len(observations) == expected_obs
    advance_case(session, 30.0, dt=1.0)
    assert session.snapshot()["scenario"]["observations"] == observations


def test_anaphylaxis_recovery_requires_current_pressure_and_cuff_reassessment(advance_web_session, advance_case):
    session = WebSession({"scenario_id": "anaphylaxis_response", "arterial_line_enabled": False})
    session.engine.config.dt = 0.5
    advance_case(session, 41.0, dt=1.0)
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
        advance_case(session, 2.0, dt=1.0)
        max_sbp = max(max_sbp, session.engine.state.sbp)
        if session.engine.anaphylaxis.severity >= 0.35:
            assert not session.snapshot()["scenario"]["met"]
    assert max_sbp < 260.0
    advance_case(session, 160.0, dt=2.0)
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


def test_early_crisis_treatment_and_timeline_entries_without_following_the_guide(advance_case):
    session = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    session.engine.config.dt = 0.5
    advance_case(session, 42.0, dt=1.0)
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


def test_manual_breath_o2_flush_and_position_appear_accurately_in_case_timeline():
    session = WebSession({
        "scenario_id": "induction_tiva",
        "practice_mode": "independent",
        "sex": "female",
        "gestational_age_weeks": 39.0,
    })
    command(session, "airway", mode="Mask")
    command(session, "apl", cmh2o=20)
    command(session, "bag_breath")
    command(session, "o2_flush")
    command(session, "position", position="left_lateral")
    report = command(session, "case_finish")["debrief"]
    timeline = [item["text"] for item in report["timeline"]]
    assert any("Manual breath" in text for text in timeline)
    assert any("flush" in text.lower() and ("o₂" in text.lower() or "o2" in text.lower()) for text in timeline)
    assert any("left lateral" in text.lower() for text in timeline)
    assert not any("bag ventilation stopped" in text.lower() for text in timeline)


def test_action_record_descriptions_format_for_debrief_timeline():
    """_describe formats blood products, dextrose, labs, O2 supply, and pacing action records."""
    cases = (
        (ActionRecord(10.0, ACTION_FLUID, "ffp", 500.0), ("500 mL", "FFP")),
        (ActionRecord(10.0, ACTION_FLUID, "platelets", 250.0), ("250 mL", "platelets")),
        (ActionRecord(10.0, ACTION_FLUID, "cryoprecipitate", 100.0), ("100 mL", "cryoprecipitate")),
        (ActionRecord(10.0, ACTION_FLUID, "cardioplegia_buckberg", 1000.0), ("1000 mL", "cardioplegia")),
        (ActionRecord(10.0, ACTION_FLUID, "d5w", 250.0), ("D5W", "250")),
        (ActionRecord(12.0, ACTION_FLUID, "d10w", 100.0), ("D10W", "100")),
        (ActionRecord(14.0, ACTION_FLUID, "d50w", 50.0), ("D50W", "50")),
        (ActionRecord(16.0, ACTION_GLUCOSE, "poc", 185.0), ("glucose", "185")),
        (ActionRecord(12.0, ACTION_DRUG_BOLUS, "sodium_bicarbonate", 50.0), ("bicarbonate", "50")),
        (ActionRecord(10.0, ACTION_COAG_PANEL, "coag_panel", 1.4), ("coagulation panel", "1.40")),
        (ActionRecord(10.0, ACTION_OXYGEN_SUPPLY, "cylinder_open", 1900.0), ("cylinder", "1900")),
        (ActionRecord(10.0, ACTION_OXYGEN_SUPPLY, "o2_cylinder_open", 0.0), ("oxygen supply", "o2_cylinder_open")),
        (ActionRecord(10.0, ACTION_PACING, "vvi:transcutaneous", 80.0), ("pacing", "vvi", "80/min")),
        (ActionRecord(10.0, ACTION_DRUG_BOLUS, "albuterol", 4.0), ("albuterol", "4 puffs")),
        (ActionRecord(12.0, "extracorporeal", "lv_vent", 1.5), ("lv vent", "1.5")),
    )
    for rec, expected_tokens in cases:
        desc = _describe(rec)
        assert isinstance(desc, str)
        lower_desc = desc.lower()
        for token in expected_tokens:
            assert token.lower() in lower_desc, f"{token!r} missing from {desc!r}"


def test_feedback_and_hints_across_independent_and_guided_modes():
    """Blocked feedback is shown in independent mode while warnings are suppressed in-session but recorded in debrief;
    guided mode surfaces warnings immediately and records them in debrief."""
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
    assert [event["blocked"] for event in report["safety_events"]] == [True, False]
    assert sum(1 for item in report["timeline"] if item["kind"] == "safety") == 2
    assert any("Rocuronium" in item["text"] for item in report["timeline"])
    assert 2 <= len(report["learning_points"]) <= 3
    assert report["hints_used"] == 1
    assert any(event["kind"] == "hint" for event in report["timeline"])

    guided = WebSession({"scenario_id": "induction_tiva"})
    assert command(guided, "drug_bolus", key="roc", amount=42)["feedback"]["level"] == "warning"
    guided_report = command(guided, "case_finish")["debrief"]
    assert guided_report["safety_events"][0]["code"] == "awake_neuromuscular_block"
    assert guided_report["safety_events"][0]["blocked"] is False


@pytest.mark.invariant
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


@pytest.mark.invariant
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
        "right_mainstem": {"active": True},
        "cardiac_tamponade": {"active": True},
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
        "vent_drive": {"mode": "electric"},
    }
    assert set(event_args) == set(EVENT_COMMANDS)
    eng = session.engine

    def _event_state() -> tuple[object, ...]:
        return (
            eng.state.rhythm_type,
            eng.active_hemorrhage,
            eng.hemorrhage_rate_ml_min,
            eng.anaphylaxis.active,
            eng.sepsis.active,
            eng.malignant_hyperthermia.active,
            eng.pneumothorax.active,
            eng.pneumoperitoneum.active,
            eng.embolism.pe_active,
            eng.embolism.vae_active,
            eng.neuraxial.active,
            eng.toxicity.active,
            eng.methemoglobin.active,
            eng.airway_crisis.difficult_profile,
            eng.state.esophageal_intubation,
            eng.state.airway_obstruction,
            eng.state.bronchospasm,
            eng.auto_laryngospasm_enabled,
            eng.aeration.extra_shunt,
            eng.disturbance_active,
            eng.disturbance_profile,
            eng.circuit.oxygen_supply_connected,
            eng.state.o2_pipeline_psig,
            eng.circuit.gas_supply.drive_gas_mode,
        )

    def _stable_snapshot() -> dict[str, object]:
        return {
            k: v for k, v in session.snapshot().items()
            if k not in {"waves", "loop", "trends"}
        }

    snap_before = copy.deepcopy(_stable_snapshot())
    actions_before = len(eng.actions.records)
    flags_before = _event_state()
    for name in sorted(EVENT_COMMANDS):
        with pytest.raises(ValueError, match="controlled by the case"):
            command(session, name, **event_args[name])
    with pytest.raises(ValueError, match="not currently available"):
        command(session, "case_action", action="hemostasis")
    assert _stable_snapshot() == snap_before
    assert len(eng.actions.records) == actions_before
    assert _event_state() == flags_before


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


def test_independent_induction_completes_without_a_walkthrough_or_mandatory_paralysis(advance_case):
    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent", "tci_enabled": True})
    session.engine.config.dt = 0.5
    command(session, "airway", mode="Mask")
    command(session, "fgf", o2=10, air=0, n2o=0)
    advance_case(session, 240.0, dt=2.0)
    command(session, "drug_target", key="propofol", target=4)
    command(session, "drug_target", key="remi", target=4)
    command(session, "bag_mask", active=True)
    advance_case(session, 300.0, dt=2.0)
    command(session, "airway", mode="ETT")
    command(session, "vent_power", on=True)
    command(session, "drug_rate", key="nore", rate=6)
    advance_case(session, 60.0, dt=2.0)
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


def test_cardiac_arrest_rosc_without_epinephrine_fails_epinephrine_debrief(
    _cardiac_arrest_post_onset_base, advance_case,
):
    """A dose after the successful shock is late even when the clock has not advanced."""
    base = copy.deepcopy(_cardiac_arrest_post_onset_base)
    ce = base.engine
    command(base, "compressions", active=True)
    for _ in range(3):
        command(base, "charge_defibrillator")
        advance_case(base, 5.0, dt=1.0)
        command(base, "shock", synchronized=False)
    command(base, "compressions", active=False)
    assert ce.spontaneous_circulation
    for delay in (None, 0, 5):
        ca = copy.deepcopy(base)
        advance_case(ca, 5.0 if delay is None else delay, dt=1.0)
        if delay is not None:
            command(ca, "drug_bolus", key="epi", amount=1000)
        debrief = command(ca, "case_finish")["debrief"]
        outcomes = {o["id"]: o["achieved"] for o in debrief["outcomes"]}
        assert outcomes["rosc"] is True and outcomes["epinephrine"] is False
        assert any(ev["code"] == "epinephrine_after_rosc" for ev in debrief["safety_events"]) == (delay is not None)


def test_last_cancelled_infusions_do_not_count_as_treatment(advance_case):
    session = WebSession({"scenario_id": "last_crisis", "practice_mode": "independent"})
    advance_case(session, 10.0, dt=1.0)
    command(session, "run", running=False)
    command(session, "fluid", kind="lipid", volume_ml=100.0)
    for rate in (15.0, 0.0):
        command(session, "lipid_rate", ml_min=rate)
    for rate in (5.0, 0.0):
        command(session, "drug_rate", key="midazolam", rate=rate)
    assert session.engine.toxicity.total_lipid_ml == 0.0
    assert session.case_run is not None and "lipid_rescue" not in session.case_run.achieved_at
    advance_case(session, 30.0, dt=1.0)
    assert session.engine.toxicity.total_lipid_ml > 0.0
    assert session.engine.state.convulsions
    debrief = command(session, "case_finish")["debrief"]
    outcomes = {o["id"]: o["achieved"] for o in debrief["outcomes"]}
    assert not outcomes["seizure_control"]
    assert not outcomes["lipid_rescue"]


def test_last_paralysis_does_not_count_as_seizure_control(advance_case):
    session = WebSession({"scenario_id": "last_crisis", "practice_mode": "independent"})
    advance_case(session, 12.0, dt=1.0)
    command(session, "drug_bolus", key="roc", amount=1.2 * session.engine.patient.weight)
    command(session, "drug_rate", key="midazolam", rate=5.0)
    command(session, "airway", mode="Mask")
    command(session, "bag_mask", active=True)
    advance_case(session, 40.0, dt=1.0)
    assert not session.engine.state.convulsions
    assert session.engine.toxicity.seizure_activity > 0.8
    debrief = command(session, "case_finish")["debrief"]
    assert not next(o["achieved"] for o in debrief["outcomes"] if o["id"] == "seizure_control")


def test_cardiac_arrest_stacked_vs_spaced_shocks_safety_event(_cardiac_arrest_post_onset_base, advance_case):
    """Stacking unsynchronized shocks in cardiac arrest logs stacked_shocks; spacing >= 60 s does not."""
    base = copy.deepcopy(_cardiac_arrest_post_onset_base)
    command(base, "compressions", active=True)
    command(base, "charge_defibrillator")
    advance_case(base, 5.0, dt=1.0)
    command(base, "shock", synchronized=False)

    ca_stack = copy.deepcopy(base)
    command(ca_stack, "charge_defibrillator")
    advance_case(ca_stack, 5.0, dt=1.0)
    command(ca_stack, "shock", synchronized=False)
    debrief_stack = command(ca_stack, "case_finish")["debrief"]
    assert any(ev["code"] == "stacked_shocks" for ev in debrief_stack["safety_events"])

    ca_paced = copy.deepcopy(base)
    advance_case(ca_paced, 65.0, dt=2.0)
    command(ca_paced, "charge_defibrillator")
    advance_case(ca_paced, 5.0, dt=1.0)
    command(ca_paced, "shock", synchronized=False)
    debrief_paced = command(ca_paced, "case_finish")["debrief"]
    assert not any(ev["code"] == "stacked_shocks" for ev in debrief_paced["safety_events"])


def test_oxygen_supply_recovery_milestone_ignores_pre_failure_o2_and_persists(advance_case):
    """Pre-failure high O2 earns no recovery credit; post-backup O2 recovery milestone persists."""
    ox = WebSession({"scenario_id": "oxygen_supply_failure", "practice_mode": "independent"})
    assert ox.case_run is not None
    ox.engine.set_fgf(10.0, 0.0, 0.0)
    advance_case(ox, 5.0, dt=1.0, force=True)
    assert ox.engine.circuit.composition.fio2 > 0.40 and "oxygen" not in ox.case_run.achieved_at
    advance_case(ox, 30.0, dt=1.0, force=True)
    assert not ox.engine.circuit.oxygen_supply_connected and "oxygen" not in ox.case_run.achieved_at
    ox.engine.set_oxygen_supply_connected(True)
    ox.engine.circuit.composition.fio2, ox.engine.state.sao2 = 0.55, 98.0
    # Toggling a milestone on and off at zero elapsed time does not latch credit.
    ox.case_run.observe(force=True)
    assert "oxygen" in ox.case_run.achieved_at
    ox.engine.circuit.composition.fio2 = 0.35
    ox.case_run.observe(force=True)
    assert "oxygen" not in ox.case_run.achieved_at
    # Advancing positive time while met latches the milestone permanently.
    ox.engine.circuit.composition.fio2, ox.engine.state.sao2 = 0.55, 98.0
    ox.case_run.observe(1.0, force=True)
    assert "oxygen" in ox.case_run.achieved_at
    ox.engine.circuit.composition.fio2 = 0.35
    ox.case_run.observe(force=True)
    assert "oxygen" in ox.case_run.achieved_at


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


def test_independent_emergence_hint_advances_past_extubation_step(advance_case, advance_web_session):
    """In independent mode, case_hint advances from TOF confirmation to extubation readiness and then post-extubation care."""
    session = WebSession({"scenario_id": "emergence_tiva", "practice_mode": "independent"})
    assert session.case_run is not None
    engine = session.engine
    engine.config.dt = 1.0
    command(session, "nmb_repeat", seconds=0)
    initial_hint = command(session, "case_hint")["hint"]
    assert "neuromuscular" in initial_hint.lower()

    engine.set_drug_rate("propofol", 0)
    engine.set_drug_rate("remi", 0)
    command(session, "sugammadex", mg_per_kg=4)
    advance_case(
        session, 900.0, dt=5.0,
        until=lambda s: s.engine.state.loc < 0.15 and s.engine.state.tof >= 95.0,
    )
    command(session, "nmb_mode", mode="tof")
    command(session, "nmb_measure")
    advance_web_session(session, 5)
    pre_extub_hint = command(session, "case_hint")["hint"]
    assert pre_extub_hint and pre_extub_hint != initial_hint
    assert "neuromuscular" not in pre_extub_hint.lower()
    assert "ventilation" in pre_extub_hint.lower() or "tube" in pre_extub_hint.lower()

    engine.set_vent_power(False)
    advance_case(session, 120.0, dt=5.0)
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


def test_independent_hints_unlock_after_early_treatment(advance_case):
    """Acting early before crisis cues unlocks substantive independent-mode hints."""
    esoph = WebSession({"scenario_id": "esophageal_intubation", "practice_mode": "independent"})
    command(esoph, "airway", mode="Mask")
    assert "watch the monitors" not in command(esoph, "case_hint")["hint"].lower()

    ptx = WebSession({"scenario_id": "tension_pneumothorax", "practice_mode": "independent"})
    ptx.engine.config.dt = 0.5
    assert "watch the monitors" in command(ptx, "case_hint")["hint"].lower()
    advance_case(ptx, 11.0, dt=1.0)
    command(ptx, "chest_decompress")
    assert "watch the monitors" not in command(ptx, "case_hint")["hint"].lower()


@pytest.mark.parametrize(
    "scen_id",
    [
        "anaphylaxis_response",
        "high_spinal",
        "last_crisis",
        "venous_air_embolism",
        "pulmonary_embolism",
        "tension_pneumothorax",
        "right_mainstem_intubation",
    ],
)
def test_silent_onset_scenarios_withhold_diagnosis_hints_before_observation(scen_id, advance_case):
    """Silent-onset scenarios withhold diagnosis hints after physiological onset until a cue fires."""
    sess = WebSession({"scenario_id": scen_id, "practice_mode": "independent"})
    assert sess.case_run is not None
    onset = min(ev.at for ev in sess.case_run.scenario.events)
    sess.engine.config.dt = 0.5
    advance_case(sess, onset + 1.0, dt=1.0)
    assert sess.case_run.fired
    assert not sess.case_run.observations
    assert sess.case_run.request_hint() == "Watch the monitors as the case progresses."


def test_failed_laryngoscopy_sga_rescue_credits_limit_attempts():
    """Rescuing failed_laryngoscopy with an SGA without excessive laryngoscopy achieves limit_attempts."""
    fl = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    command(fl, "airway", mode="SGA")
    debrief = command(fl, "case_finish")["debrief"]
    outcomes = {o["id"]: o["achieved"] for o in debrief["outcomes"]}
    assert outcomes["limit_attempts"] is True


def test_oxygen_supply_failure_withholds_hint_at_exact_onset_boundary():
    """Exact event onset boundary withholds diagnosis hints until the event fires."""
    ox = WebSession({"scenario_id": "oxygen_supply_failure", "practice_mode": "independent"})
    assert ox.case_run is not None
    ox.engine.state.time = ox.case_run.started_at + 30.0
    assert ox.case_run.request_hint() == "Watch the monitors as the case progresses."


def test_early_epinephrine_unlocks_anaphylaxis_case_action(advance_case):
    """Giving epinephrine before anaphylaxis becomes visibly cued unlocks the stop_trigger case action."""
    an = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    an.engine.config.dt = 0.5
    advance_case(an, 17.0, dt=1.0)
    assert an.snapshot()["scenario"]["actions"] == []
    command(an, "drug_bolus", key="epi", amount=50)
    assert any(a["id"] == "stop_trigger" for a in an.snapshot()["scenario"]["actions"])


def test_failed_laryngoscopy_hint_instructs_intubation_without_spoiling_grade(advance_case):
    """Post-cue failed_laryngoscopy hint prompts intubation without revealing Grade III or VL."""
    fl = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    fl.engine.config.dt = 0.5
    advance_case(fl, 2.0, dt=1.0)
    hint = command(fl, "case_hint")["hint"].lower()
    assert "attempt tracheal intubation" in hint
    assert "failed laryngoscopy" not in hint and "vl" not in hint


def test_cardiac_arrest_late_ecpr_denies_compressions_and_exempts_epinephrine(
    _cardiac_arrest_post_onset_base, advance_case,
):
    """Late VA ECMO without CPR does not credit compressions <= 60 s and marks epinephrine exempt."""
    ecpr = copy.deepcopy(_cardiac_arrest_post_onset_base)
    advance_case(ecpr, 72.0, dt=2.0)  # 73 s after arrest onset without compressions
    command(
        ecpr, "extracorporeal_start",
        mode="va_ecmo", blood_flow=4.5, sweep_gas=4.0, sweep_fio2=1.0,
    )
    advance_case(ecpr, 5.0, dt=1.0)
    debrief_ecpr = command(ecpr, "case_finish")["debrief"]
    outcomes_ecpr = {o["id"]: (o["achieved"], o["exempt"]) for o in debrief_ecpr["outcomes"]}
    assert outcomes_ecpr["compressions"] == (False, False)
    assert outcomes_ecpr["epinephrine"] == (False, True)
    assert outcomes_ecpr["rosc"] == (True, False)
    assert not any("epinephrine" in pt.lower() for pt in debrief_ecpr["learning_points"])


def test_cardiac_arrest_pre_shock_epinephrine_does_not_earn_persistent_vf_credit(
    _cardiac_arrest_post_onset_base, advance_case,
):
    """Epinephrine given before the first shock does not earn the persistent-VF epinephrine milestone."""
    early = copy.deepcopy(_cardiac_arrest_post_onset_base)
    command(early, "compressions", active=True)
    command(early, "drug_bolus", key="epi", amount=1000)
    for _ in range(3):
        command(early, "charge_defibrillator")
        advance_case(early, 5.0, dt=1.0)
        command(early, "shock", synchronized=False)
        advance_case(early, 2.0, dt=1.0)
    command(early, "compressions", active=False)
    advance_case(early, 5.0, dt=1.0)
    debrief_early = command(early, "case_finish")["debrief"]
    outcomes_early = {o["id"]: (o["achieved"], o["exempt"]) for o in debrief_early["outcomes"]}
    assert outcomes_early["epinephrine"] == (False, False)


def test_failed_laryngoscopy_independent_accepts_sugammadex_wakeup(advance_case):
    """Independent failed-laryngoscopy pathway follows the wake-up option in Apfelbaum 2022 (ASA difficult airway guideline): reverses block at 4 mg/kg sugammadex without safety flags and accepts 16 mg/kg reversal plus wake-up as a valid resolution."""
    base = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    assert base.case_run is not None
    base.engine.config.dt = 1.0
    command(base, "run", running=True)
    command(base, "airway", mode="ETT", technique="dl")
    command(base, "oral_airway", placed=True)
    command(base, "two_hand_mask", active=True)
    command(base, "drug_rate", key="propofol", rate=0)

    # Verify 4 mg/kg reverses neuromuscular block cleanly without safety flags.
    low_dose = copy.deepcopy(base)
    assert low_dose.case_run is not None
    command(low_dose, "sugammadex", mg_per_kg=4)
    advance_case(
        low_dose, 360.0, dt=2.0,
        until=lambda s: s.engine.state.tof >= 95.0,
    )
    assert low_dose.engine.state.tof >= 95.0
    assert low_dose.case_run.safety == []

    # Verify 16 mg/kg completes the full wake-up pathway to spontaneous ventilation and all outcomes.
    session = base
    assert session.case_run is not None
    command(session, "sugammadex", mg_per_kg=16)
    advance_case(
        session, 1000.0, dt=2.0,
        until=lambda s: s.engine.state.tof >= 95.0 and s.engine.state.display_bis > 72.0,
    )
    command(session, "bag_mask", active=False)
    min_vt_ml = 5.0 * session.engine.patient.predicted_body_weight()
    advance_case(
        session, 800.0, dt=2.0,
        until=lambda s: (
            s.engine.state.display_bis > 80.0
            and s.engine.state.loc < 0.20
            and not s.engine.resp.state.apnea
            and s.engine.resp.state.rr > 8.0
            and s.engine.resp.state.vt >= min_vt_ml
            and s.engine.state.tof >= 95.0
        ),
    )
    debrief = command(session, "case_finish")["debrief"]
    unmet = [o["id"] for o in debrief["outcomes"] if not o["achieved"]]
    assert unmet == []
    assert debrief["safety_events"] == []


def test_esophageal_reintubation_while_paused_requires_sustained_capnography(advance_case):
    """Reintubating while paused invalidates stale capnography and requires 7 consecutive breaths > 7.5 mmHg."""
    session = WebSession({"scenario_id": "esophageal_intubation", "practice_mode": "independent"})
    session.engine.config.dt = 0.5
    assert session.case_run is not None and session.scenario is not None
    command(session, "airway", mode="ETT", technique="vl")
    eng = session.engine
    assert not eng.state.esophageal_intubation
    assert not eng.state.etco2_signal_valid
    assert eng.state.display_etco2 == 0.0
    assert eng.etco2_readout.consecutive_breaths_above(7.5) == 0
    outcomes = {o.id: o.check(eng) for o in session.scenario.outcomes}
    assert outcomes["tracheal_capnography"] is False
    assert outcomes["oxygenation_restored"] is False

    advance_case(session, 15.0, dt=0.5, monitors=True)
    assert 1 <= eng.etco2_readout.consecutive_breaths_above(7.5) < 7
    outcomes_mid = {o.id: o.check(eng) for o in session.scenario.outcomes}
    assert outcomes_mid["tracheal_capnography"] is False

    advance_case(session, 30.0, dt=0.5, monitors=True)
    breaths = eng.etco2_readout.consecutive_breaths_above(7.5)
    assert breaths >= 7
    session.apply_command("vent", {"peep": 8.0})
    session.apply_command("drug_bolus", {"key": "heparin", "amount": 1000.0})
    assert eng.etco2_readout.consecutive_breaths_above(7.5) == breaths
    outcomes_end = {o.id: o.check(eng) for o in session.scenario.outcomes}
    assert outcomes_end["tracheal_capnography"] is True
    assert outcomes_end["oxygenation_restored"] is True


def test_independent_mh_case_supports_treatment_and_counts_weight_based_dantrolene(advance_case):
    session = WebSession({"scenario_id": "malignant_hyperthermia", "practice_mode": "independent", "weight": 100})
    assert session.case_run is not None and session.scenario is not None
    session.engine.config.dt = 1.0
    info = json.loads(session.info())
    assert next(d for d in info["drugs"] if d["key"] == "dantrolene")["default_bolus"] == 250
    command(session, "run", running=True)
    with pytest.raises(ValueError, match="controlled by the case"):
        command(session, "malignant_hyperthermia", active=False)
    actions: list[tuple[str, dict[str, object]]] = [
        ("vaporizer", {"percent": 0}), ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ("vent", {"rr": 28}), ("drug_rate", {"key": "propofol", "rate": 100}),
        ("drug_bolus", {"key": "dantrolene", "amount": 250}),
        ("bair_hugger", {"target_c": 0}),
    ]
    for name, args in actions:
        command(session, name, **args)
    advance_case(
        session, 500.0, dt=2.0,
        until=lambda s: all(o.check(s.engine) for o in s.scenario.outcomes),
    )
    assert session.snapshot()["controls"]["dantrolene_total_mg"] == 250
    report = command(session, "case_finish")["debrief"]
    assert all(o["achieved"] for o in report["outcomes"])
    assert any("Dantrolene 250 mg" in item["text"] for item in report["timeline"])


def test_untreated_mh_case_earns_no_treatment_credit(advance_case):
    """Spontaneous hyperpnea raises minute ventilation above 10 L/min without earning untreated MH treatment outcomes."""
    session = WebSession({"scenario_id": "malignant_hyperthermia", "practice_mode": "independent"})
    assert session.case_run is not None
    session.engine.config.dt = 1.0
    command(session, "run", running=True)
    advance_case(session, 550.0, dt=2.0)
    late_mvs = []
    for _ in range(25):
        advance_case(session, 2.0, dt=2.0)
        assert not session.engine.resp.state.apnea
        late_mvs.append(session.engine.state.mv)
    assert min(late_mvs) > 10
    report = command(session, "case_finish")["debrief"]
    assert not any(o["achieved"] for o in report["outcomes"] if o["id"] != "stability")


def test_mh_case_post_onset_succinylcholine_fails_triggers_and_logs_warning():
    """Giving succinylcholine after MH crisis onset fails the triggers outcome and logs a safety event."""
    session = WebSession({"scenario_id": "malignant_hyperthermia", "practice_mode": "independent"})
    assert session.case_run is not None
    session.engine.config.dt = 0.5
    command(session, "run", running=True)
    session.step(0.1)
    command(session, "vaporizer", percent=0)
    command(session, "drug_bolus", key="succinylcholine", amount=100)

    report = command(session, "case_finish")["debrief"]
    outcomes = {o["id"]: o["achieved"] for o in report["outcomes"]}
    assert outcomes["triggers"] is False
    assert any(event["code"] == "succinylcholine_in_mh" for event in report["safety_events"])


def test_case_run_record_safety_preserves_composite_feedback():
    """CaseRun.record_safety records every component inside a combined ActionFeedback."""
    from anasim.core.clinical_actions import combine_feedback

    session = WebSession({"scenario_id": "induction_tiva", "practice_mode": "independent"})
    assert session.case_run is not None
    combo = combine_feedback(
        ActionFeedback(code="first_issue", message="First", blocked=False),
        ActionFeedback(code="second_issue", message="Second", blocked=False),
    )
    assert combo is not None
    session.case_run.record_safety(combo)
    assert {"first_issue", "second_issue"} <= {s["code"] for s in session.case_run.safety}


def test_stopping_cpb_while_clamped_keeps_asystole_and_denies_weaning_credit(advance_case):
    """Attempting to stop CPB while cross-clamped and cardioplegia-arrested is blocked, keeps bypass
    and asystole intact, denies weaning outcomes, and records the block in the debrief."""
    sess = WebSession({"scenario_id": "cpb_weaning", "practice_mode": "guided"})
    assert sess.case_run is not None
    res = sess.apply_command("extracorporeal_stop", {"reinfuse": False})
    assert res is not None and res["feedback"]["code"] == "cpb_stop_while_clamped"
    assert res["feedback"]["level"] == "blocked"
    assert sess.engine.extracorporeal.is_cpb is True
    assert sess.engine.state.rhythm_type == RhythmType.ASYSTOLE

    advance_case(sess, 6.0, dt=0.5)
    debrief = sess.apply_command("case_finish", {})["debrief"]
    assert [o["id"] for o in debrief["outcomes"] if o["achieved"]] == []
    assert any(ev["code"] == "cpb_stop_while_clamped" and ev["blocked"] is True for ev in debrief["safety_events"])


def test_independent_mode_intubation_note_auto_feedback_and_early_non_milestone_hints(
    advance_time, advance_web_session,
):
    """Independent mode retains intubation_note and logs repeated_laryngoscopy, runtime
    compatibility warnings never leak to timeline or clear blocked banners in independent mode,
    guided runtime rules combine, pacing mA titration does not duplicate penalties, and early
    non-milestone treatment advances CaseRun.request_hint()."""
    ind = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    ind.engine.airway_crisis.laryngoscopy_attempts = 3
    res_vl = command(ind, "airway", mode="ETT", technique="vl")
    assert res_vl is not None and res_vl["feedback"]["code"] == "intubation_note"
    assert ind.case_run is not None
    assert "repeated_laryngoscopy" in {s["code"] for s in ind.case_run.safety}

    # Independent exam mode: non-blocked runtime transition neither leaks to timeline nor clears blocked banner.
    s_ind = WebSession({"scenario_id": "tension_pneumothorax", "practice_mode": "independent"})
    command(s_ind, "run", running=True)
    command(s_ind, "fgf", o2=2.0, air=0.0, n2o=2.0)
    s_ind._clinical_feedback = {
        "code": "cpb_low_act",
        "level": "blocked",
        "message": "Blocked action",
        "time": s_ind.engine.state.time,
    }
    s_ind.engine.start_pneumothorax(severity=0.7, initial_volume_l=0.4)
    advance_web_session(s_ind, 2.0)
    assert s_ind._clinical_feedback is not None and s_ind._clinical_feedback["code"] == "cpb_low_act"
    assert not any("Nitrous oxide" in entry["text"] for entry in s_ind._timeline)

    # Guided mode: simultaneous runtime rules combine in the banner without overwriting each other.
    s_gui = WebSession({"scenario_id": "hemorrhage_response", "practice_mode": "guided"})
    command(s_gui, "run", running=True)
    s_gui.engine.set_drug_rate("furosemide", 40.0)
    fb_mod = s_gui.engine.glucose._fluids
    fb_mod.amounts["potassium"] = 3.0 * fb_mod.ecf_l
    s_gui.engine.hemo.blood_volume *= 0.80
    advance_web_session(s_gui, 2.0)
    assert s_gui._clinical_feedback is not None
    assert "hypokalemia" in s_gui._clinical_feedback["message"].lower()
    assert "hypovolemia" in s_gui._clinical_feedback["message"].lower()

    # Titrating transcutaneous pacing mA upward does not duplicate awake_transcutaneous_pacing penalties.
    s_pace = WebSession({"scenario_id": "induction_tiva", "practice_mode": "guided"})
    command(s_pace, "pacing", mode="vvi", route="transcutaneous", rate_bpm=80, output_ma=40)
    command(s_pace, "pacing", output_ma=50)
    command(s_pace, "pacing", output_ma=60)
    command(s_pace, "pacing", output_ma=70)
    assert s_pace.case_run is not None
    awake_hits = [ev for ev in s_pace.case_run.safety if ev["code"] == "awake_transcutaneous_pacing"]
    assert len(awake_hits) == 1

    # Early non-milestone treatment advances CaseRun.request_hint() past waiting text.
    last_sess = WebSession({"scenario_id": "last_crisis", "practice_mode": "independent"})
    assert last_sess.case_run is not None
    last_sess.engine.start()
    for step_idx in range(17):
        last_sess.case_run.before_step()
        advance_time(last_sess.engine, 2.0, dt=2.0, monitors=False)
        last_sess.case_run.observe(2.0, force=True)
        if step_idx == 2:
            last_sess.engine.give_drug_bolus("midazolam", 10.0)
        if step_idx == 14:
            assert last_sess.case_run.observations == []
            assert last_sess.case_run.request_hint() == "Watch the monitors as the case progresses."
    assert last_sess.case_run.observations == []
    assert "seizure_control" in last_sess.case_run.achieved_at
    assert last_sess.case_run.request_hint() != "Watch the monitors as the case progresses."

    ana_sess = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    assert ana_sess.case_run is not None
    ana_sess.engine.start()
    for _ in range(10):
        ana_sess.case_run.before_step()
        advance_time(ana_sess.engine, 2.0, dt=2.0, monitors=False)
        ana_sess.case_run.observe(2.0)
    assert ana_sess.case_run.observations == []
    assert ana_sess.case_run.request_hint() == "Watch the monitors as the case progresses."
    ana_sess.engine.stop_anaphylaxis()
    ana_sess.case_run.observe(force=True)
    assert ana_sess.case_run.observations == []
    assert not ana_sess.case_run.used_actions
    assert "source" in ana_sess.case_run.achieved_at
    assert ana_sess.case_run.request_hint() != "Watch the monitors as the case progresses."


@pytest.mark.invariant
def test_safety_review_covers_all_feedback_codes():
    """Every non-informational ActionFeedback code in anasim/ maps to SAFETY_REVIEW, with no orphan keys."""
    informational_only = {"intubation_note", "failed_laryngoscopy", "sga_failed"}
    package_root = Path(__file__).resolve().parents[1] / "anasim"
    feedback_codes: set[str] = set()
    for path in sorted(package_root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"ActionFeedback", "_DrugHazardRule", "CompatibilityRule"}
            ):
                continue
            code_node = None
            if node.args:
                code_node = node.args[0]
            else:
                for kw in node.keywords:
                    if kw.arg == "code":
                        code_node = kw.value
                        break
            if isinstance(code_node, ast.Constant) and isinstance(code_node.value, str):
                feedback_codes.add(code_node.value)
            elif isinstance(code_node, ast.BoolOp) and isinstance(code_node.op, ast.Or):
                for val in code_node.values:
                    if isinstance(val, ast.Constant) and isinstance(val.value, str):
                        feedback_codes.add(val.value)
            elif isinstance(code_node, ast.Attribute) and code_node.attr == "code":
                continue
            else:
                raise AssertionError(
                    f"Unhandled ActionFeedback code expression in {path}:{node.lineno}: "
                    f"{ast.unparse(code_node) if code_node else None}"
                )
    assert feedback_codes - informational_only == set(SAFETY_REVIEW)
