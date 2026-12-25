"""Anaphylaxis response scenario."""

from anasim.core.action_log import ACTION_EVENT_START, ACTION_INFUSION_RATE

from .base import (
    CRISIS_BRIEFING,
    CaseAction,
    CaseEvent,
    CaseOutcome,
    CrisisPhase,
    Requirement,
    Scenario,
    ScenarioStep,
    action_taken_in_case,
    bolus_given_in_case,
    create_observe_step,
    crisis_outcomes,
    equilibrate_maintenance_fio2,
    infusion_delivered,
    infusion_running,
    infusion_set_in_case,
    require_all,
    require_crisis_resolved_with_map,
    require_fluid_bolus,
    require_oxygen_flow,
    require_tracheal_ventilation,
)

_ANAPHYLAXIS_ONSET_S = 15.0


def _epinephrine_instruction(engine) -> str:
    if engine.config.maint_type == "balanced" or engine.circuit.vaporizer_on:
        anesthetic_line = (
            "If hypotension persists, turn off the volatile agent and vasodilating infusions, "
            "and consider midazolam for amnesia."
        )
    else:
        anesthetic_line = (
            "If hypotension persists, reduce or pause vasodilating infusions such as propofol, "
            "and consider midazolam for amnesia."
        )
    return (
        "Sudden hypotension with rising airway pressure suggests anaphylaxis (check <b>Chest</b> "
        "and <b>Pulse & skin</b> in Exam & labs for wheezing and urticaria). "
        "Call for help, pause surgery, and select <b>Stop suspected trigger</b>.<br><br>"
        "Give <b>epinephrine 50-100 mcg IV</b> for severe shock/bronchospasm (10-50 mcg if milder), "
        "repeat or start an infusion as needed, and set <b>100% O₂</b> (O₂ 10 L/min, air and N₂O 0 L/min).<br><br>"
        f"<i>{anesthetic_line}</i>"
    )


def _require_bronchospasm_improved(engine) -> tuple[bool, str]:
    improved = engine.state.bronchospasm < 0.5
    return improved, "" if improved else "Continue treating bronchospasm and reassess airway pressure"


def _require_epinephrine_started() -> Requirement:
    """Check that epinephrine was bolused or delivered by infusion after anaphylaxis began."""
    def check(engine) -> tuple[bool, str]:
        if bolus_given_in_case(engine, "epi", event_name="anaphylaxis"):
            return True, ""
        rates = engine.actions.since_event("anaphylaxis", ACTION_INFUSION_RATE, labels=("epi",))
        if infusion_delivered(rates, engine.state.time):
            return True, ""
        if infusion_running(engine, "epi") and not infusion_set_in_case(engine, "epi", event_name="anaphylaxis"):
            return False, "Adjust the infusion rate"
        return False, "Give epinephrine (bolus or infusion)"
    return check


def create_anaphylaxis_scenario() -> Scenario:
    baseline_map = 90.0
    baseline_ppeak = 18.0
    phase = CrisisPhase()

    def prepare(engine) -> None:
        nonlocal baseline_map, baseline_ppeak
        phase.reset()
        # Deliver 1000 mL crystalloid over ~4 min so rapid resuscitation alongside
        # IV epinephrine boluses avoids extreme overshoot hypertension.
        engine.fluid_infusion_rate_ml_min = 250.0
        # Start on realistic air/O2 maintenance (~40% FiO2) so severe bronchospasm
        # produces both high airway pressures and visible desaturation unless treated.
        equilibrate_maintenance_fio2(engine, target_fio2=0.40, min_air_l_min=1.4, air_vo2_factor=5.0)
        baseline_map = float(engine.state.map)
        baseline_ppeak = float(engine.state.paw_peak)
        # Set high-pressure alarm ~15 cmH2O above baseline (as in routine OR setup)
        # so severe anaphylactic bronchospasm triggers a visible Ppeak alarm.
        engine.alarms.thresholds["Ppeak_max"] = min(40, max(34, round(baseline_ppeak + 14)))

    def start(engine) -> None:
        phase.mark_started()
        engine.anaphylaxis.onset_rate = 1.0 / 45.0
        engine.start_anaphylaxis()

    def crisis_apparent(engine) -> bool:
        if not phase.started:
            return False
        if engine.anaphylaxis.severity >= 0.90:
            return True
        if engine.anaphylaxis.severity < 0.55:
            return False
        return (
            engine.state.map < min(68.0, baseline_map - 20.0)
            or engine.state.paw_peak >= baseline_ppeak + 6.0
        )

    def stop_trigger(engine) -> None:
        phase.mark_visible()
        engine.stop_anaphylaxis()

    def _require_crisis_subsided(engine) -> tuple[bool, str]:
        subsided = engine.anaphylaxis.severity < 0.35
        return subsided, "" if subsided else "Continue support while anaphylaxis subsides"

    epinephrine = _require_epinephrine_started()
    fluids = require_fluid_bolus(
        1000.0,
        labels=("crystalloid", "plasmalyte", "saline", "colloid"),
        fail_prefix="Start fluid resuscitation",
        event_name="anaphylaxis",
    )
    steps = [
        create_observe_step(
            "anaphylaxis",
            check=lambda _engine: (phase.visible, ""),
        ),
        ScenarioStep(
            id="EPINEPHRINE",
            title="Give epinephrine",
            instruction=_epinephrine_instruction,
            check_requirements=require_all(
                epinephrine,
                require_oxygen_flow(),
                require_tracheal_ventilation,
            ),
            target_tab="Medications",
        ),
        ScenarioStep(
            id="FLUIDS",
            title="Give fluids",
            instruction=(
                "Give a rapid <b>1000 mL crystalloid bolus</b> alongside epinephrine. "
                "Reassess and repeat as needed; capillary leak often requires large volumes."
            ),
            check_requirements=fluids,
            target_tab="Circulation",
        ),
        ScenarioStep(
            id="STABILIZE",
            title="Stabilize and reassess",
            instruction=(
                "Confirm <b>Stop suspected trigger</b> is selected, and repeat epinephrine and fluids until "
                "<b>MAP ≥ 65 mmHg</b> and airway pressure improves.<br><br>"
                "<i>For refractory cases, add albuterol, vasopressin or norepinephrine (glucagon if on beta-blockers), "
                "and secondary H1/H2 blockers plus hydrocortisone. Draw tryptase at 1-3 h and baseline > 24 h later.</i>"
            ),
            check_requirements=require_all(
                require_crisis_resolved_with_map("anaphylaxis", fail_crisis="Stop the suspected trigger"),
                _require_bronchospasm_improved,
                _require_crisis_subsided,
            ),
        ),
    ]

    return Scenario(
        id="anaphylaxis_response",
        name="Anaphylaxis response",
        briefing=CRISIS_BRIEFING,
        setup_engine=prepare,
        steps=steps,
        events=(
            CaseEvent("anaphylaxis_onset", _ANAPHYLAXIS_ONSET_S, "", start),
            CaseEvent(
                "anaphylaxis", _ANAPHYLAXIS_ONSET_S,
                "Shortly after starting an intraoperative antibiotic infusion, blood pressure falls and airway pressure rises.",
                phase.mark_visible,
                when=crisis_apparent,
            ),
        ),
        actions=(CaseAction(
            "stop_trigger", "Stop suspected trigger",
            stop_trigger,
            lambda engine: engine.anaphylaxis.active and (
                phase.visible or crisis_apparent(engine) or epinephrine(engine)[0]
            ),
            completed_label="Suspected trigger stopped",
        ),),
        outcomes=(
            CaseOutcome("epinephrine", "Epinephrine started", lambda engine: epinephrine(engine)[0],
                        "Give epinephrine promptly for severe perioperative anaphylaxis.", milestone=True),
            CaseOutcome("bronchospasm", "Bronchospasm improved",
                        lambda engine: (
                            action_taken_in_case(engine, ACTION_EVENT_START, "anaphylaxis")
                            and (phase.visible or crisis_apparent(engine) or not engine.anaphylaxis.active)
                            and _require_bronchospasm_improved(engine)[0]
                        ),
                        "Reassess airway pressure and ventilation after treating bronchospasm."),
            *crisis_outcomes("anaphylaxis", fluids),
        ),
    )
