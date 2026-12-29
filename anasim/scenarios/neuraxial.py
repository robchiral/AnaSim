"""High / total spinal anesthesia crisis scenario."""

import math

from anasim.core.action_log import (
    ACTION_EVENT_START,
    ACTION_FLUID,
)
from anasim.core.projection import (
    assisted_positive_pressure,
    circuit_connected,
    effective_mask_seal,
    is_esophageal_intubation,
    loss_of_response,
)
from anasim.core.state import AirwayType

from .base import (
    CaseEvent,
    CaseOutcome,
    Scenario,
    ScenarioStep,
    action_taken_in_case,
    create_observe_step,
    drug_given_since_event,
    effective_assisted_ventilation,
    format_unmet_int,
    monitor_value,
    patient_stable,
    require_map_at_least,
    require_oxygen_flow,
    require_oxygenation,
    setup_epidural_topup,
)


def _trigger_high_spinal(engine) -> None:
    engine.trigger_high_spinal()


def _high_spinal_onset_reached(engine) -> bool:
    return (
        action_taken_in_case(engine, ACTION_EVENT_START, "high_spinal")
        and (
            engine.neuraxial.sensory_level >= 19.0
            or engine.state.map < 72.0
            or engine.state.hr < 58.0
        )
    )


def _vasoactive_given(engine) -> bool:
    return drug_given_since_event(
        engine,
        "high_spinal",
        bolus_labels=("atropine", "glyco", "ephedrine", "epi", "nore", "vaso"),
        infusion_labels=("nore", "epi", "vaso"),
        min_bolus_amounts={
            "atropine": 0.1,
            "glyco": 0.1,
            "ephedrine": 2.5,
            "epi": 1.0,
            "nore": 1.0,
            "vaso": 0.2,
        },
        min_infusion_amounts={"nore": 0.5, "epi": 0.5, "vaso": 0.005},
        min_active_rates={"nore": 1.0, "epi": 1.0, "vaso": 0.01},
    )


def _fluid_given(engine) -> bool:
    return (
        sum(
            r.amount
            for r in engine.actions.since_event(
                "high_spinal", ACTION_FLUID, labels=("crystalloid", "plasmalyte", "saline", "colloid", "blood"),
            )
        )
        >= 500.0
    )


def _airway_supported(engine) -> bool:
    s = engine.state
    return (
        s.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA)
        and effective_assisted_ventilation(engine)
    )


def _preload_supported(engine) -> bool:
    return _fluid_given(engine) and (
        engine.patient.pregnancy.supine_output_loss <= 0.0 or engine.hemo.position == "left_lateral"
    )


def create_high_spinal() -> Scenario:
    observe_done = False

    def prepare(engine) -> None:
        nonlocal observe_done
        observe_done = False
        setup_epidural_topup(engine)

    def mark_observed(_engine) -> None:
        nonlocal observe_done
        observe_done = True

    def _resus_instruction(engine) -> str:
        pos_note = (
            "set <b>Position to Left lateral</b> in Machine, "
            if engine.patient.pregnancy.supine_output_loss > 0.0
            else ""
        )
        return (
            "Ascending block with hypotension and bradycardia after an epidural top-up indicates "
            f"<b>high / total spinal</b>. Call for help, {pos_note}apply <b>Facemask</b> with <b>100% O₂</b> "
            "(O₂ ≥ 6 L/min, air and N₂O 0 L/min) in Machine, and give a <b>≥ 500 mL IV fluid bolus</b> "
            "in Circulation.<br><br>"
            "<i>Track ascent with <b>Neuraxial</b> in Exam & labs (or <b>Check block level</b> in Drugs). "
            "Restoring preload counters sympathectomy pooling and reflex bradycardia.</i>"
        )

    def check_o2_fluid(engine) -> tuple[bool, str]:
        missing = []
        if engine.patient.pregnancy.supine_output_loss > 0.0 and engine.hemo.position != "left_lateral":
            missing.append("Set Position to Left lateral in Machine")
        if not _fluid_given(engine):
            missing.append("Give ≥ 500 mL resuscitation fluid bolus in Circulation")
        if (
            not circuit_connected(engine)
            or is_esophageal_intubation(engine)
            or (engine.state.airway_mode == AirwayType.MASK and effective_mask_seal(engine) <= 0.1)
        ):
            missing.append("Connect sealed Facemask or tracheal airway in Machine")
        o2_ok, o2_msg = require_oxygen_flow(6.0)(engine)
        if not o2_ok:
            missing.append(o2_msg)
        return not missing, "; ".join(missing)

    def check_observe_high_spinal(engine) -> tuple[bool, str]:
        nonlocal observe_done
        if not observe_done and (
            _high_spinal_onset_reached(engine)
            or _vasoactive_given(engine)
            or _fluid_given(engine)
        ):
            observe_done = True
        return observe_done, ""

    def check_vasoactive(engine) -> tuple[bool, str]:
        met = _vasoactive_given(engine)
        return met, "" if met else "Give epinephrine, atropine, or ephedrine for bradycardia/hypotension"

    def check_assist_vent(engine) -> tuple[bool, str]:
        if _airway_supported(engine):
            return True, ""
        missing = []
        if is_esophageal_intubation(engine) or not (circuit_connected(engine) and assisted_positive_pressure(engine)):
            missing.append("Start 100% O₂ bag-mask ventilation")
        nx_unconc = engine.neuraxial.unconsciousness
        drug_lor = loss_of_response(engine, include_non_drug=False, dex_sedation=False)
        if (not math.isfinite(nx_unconc) or nx_unconc < 0.8) and (not math.isfinite(drug_lor) or drug_lor < 0.5):
            missing.append("Support ventilation and give cardiostable amnesia/induction for early intubation, or bridge until loss of consciousness")
        return not missing, "; ".join(missing)

    def check_airway(engine) -> tuple[bool, str]:
        if _airway_supported(engine):
            return True, ""
        s = engine.state
        if (
            s.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA)
            and not s.esophageal_intubation
            and assisted_positive_pressure(engine)
        ):
            return False, "Deliver effective assisted breaths through the secured airway"
        return False, "Secure airway (Tracheal tube preferred, or rescue SGA) and start ventilation"

    def check_stable(engine) -> tuple[bool, str]:
        missing = []
        if not _airway_supported(engine):
            missing.append("Maintain controlled ventilation")
        map_ok, map_msg = require_map_at_least(65.0)(engine)
        if not map_ok:
            missing.append(map_msg)
        hr_val = monitor_value(engine, "hr")
        if not math.isfinite(hr_val) or hr_val < 55.0:
            missing.append(f"HR: {format_unmet_int(hr_val, low=55.0)}/55+ bpm")
        elif not math.isfinite(engine.state.hr) or engine.state.hr < 55.0:
            missing.append("Reassess heart rate")
        spo2_ok, spo2_msg = require_oxygenation(94.0)(engine)
        if not spo2_ok:
            missing.append(spo2_msg)
        if not missing and not patient_stable(engine):
            missing.append("Reassess oxygenation and perfusion")
        return not missing, "; ".join(missing)

    return Scenario(
        id="high_spinal",
        name="High / total spinal anesthesia",
        briefing=(
            "Awake patient with an indwelling epidural catheter receiving a surgical top-up bolus "
            "(15 mL of 0.5% bupivacaine) after unrecognized intrathecal catheter migration. "
            "Watch closely for ascending block height (use Neuraxial in Exam & labs), hemodynamic collapse, "
            "and respiratory compromise."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="accidental_intrathecal",
                at=2.0,
                cue="",
                apply=_trigger_high_spinal,
            ),
            CaseEvent(
                id="high_spinal_onset",
                at=20.0,
                when=_high_spinal_onset_reached,
                cue=(
                    "Shortly after the epidural top-up, the block climbs past T4: the patient reports hand tingling, "
                    "difficulty taking a deep breath, and dizziness as blood pressure and heart rate fall."
                ),
                apply=mark_observed,
            ),
            CaseEvent(
                id="apnea_loc_cue",
                at=60.0,
                when=lambda e: e.neuraxial.sensory_level >= 27.0 and e.neuraxial.respiratory_muscle_strength < 0.55,
                cue=(
                    "The block has ascended past C4: speech is lost, diaphragmatic effort is failing, "
                    "and hypotension with bradycardia is deepening."
                ),
                apply=lambda _e: None,
            ),
        ),
        steps=[
            create_observe_step("high_spinal", check=check_observe_high_spinal),
            ScenarioStep(
                id="FLUID_O2",
                title="Support oxygenation and preload",
                instruction=_resus_instruction,
                check_requirements=check_o2_fluid,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="VASOACTIVE",
                title="Treat hypotension and bradycardia",
                instruction=(
                    "Give <b>epinephrine</b> early (10-50 mcg IV, escalating promptly if severe bradycardia "
                    "or hypotension persists), alongside <b>atropine</b> (0.5-1 mg) and <b>ephedrine</b> (10-25 mg).<br><br>"
                    "<i>Avoid phenylephrine monotherapy when bradycardic because reflex vagal slowing can precipitate "
                    "asystole. Prompt epinephrine prevents progression to cardiac arrest.</i>"
                ),
                check_requirements=check_vasoactive,
                target_tab="Medications",
            ),
            ScenarioStep(
                id="ASSIST_VENTILATION",
                title="Assist ventilation and prepare airway control",
                instruction=(
                    "Select <b>Start bag ventilation</b> in Machine on 100% O₂ as breathing weakens.<br><br>"
                    "<i>Do not wait passively for brainstem coma if ventilation is failing: give a cardiostable "
                    "induction dose (<b>etomidate</b> or <b>ketamine</b>) with a neuromuscular blocker "
                    "(<b>rocuronium</b> or <b>succinylcholine</b>) to intubate early, or continue bag-mask "
                    "support if unconsciousness has already developed.</i>"
                ),
                check_requirements=check_assist_vent,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="SECURE_AIRWAY",
                title="Secure the airway and ventilate",
                instruction=(
                    "Place a <b>Tracheal tube</b> (preferred over an SGA for aspiration protection) and start "
                    "mechanical ventilation.<br><br>"
                    "<i>Provide amnesia if awake; avoid large propofol doses that worsen sympathectomy hypotension.</i>"
                ),
                check_requirements=check_airway,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="STABILIZE_SPINAL",
                title="Stabilize hemodynamics and oxygenation",
                instruction=(
                    "Titrate vasopressor support and ventilation until <b>MAP ≥ 65 mmHg</b>, "
                    "<b>HR ≥ 55 bpm</b>, and <b>SpO₂ ≥ 94%</b>."
                ),
                check_requirements=check_stable,
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="fluid_resuscitation",
                label="Restored venous preload with ≥ 500 mL IV fluid",
                check=_preload_supported,
                review="Rapid IV fluid loading (plus left uterine displacement in pregnancy) restores preload and attenuates reflex bradycardia.",
                milestone=True,
            ),
            CaseOutcome(
                id="vasoactive_support",
                label="Treated bradycardia and hypotension with vasoactive drugs",
                check=_vasoactive_given,
                review="Use early epinephrine alongside atropine and ephedrine for high-spinal hypotension and bradycardia.",
                milestone=True,
            ),
            CaseOutcome(
                id="airway_secured",
                label="Secured airway and established controlled ventilation",
                check=_airway_supported,
                review="Phrenic paralysis (C3–C5) and total spinal require immediate oxygenation, airway control, and mechanical ventilation.",
                milestone=True,
            ),
            CaseOutcome(
                id="stabilized",
                label="Stabilized circulation and oxygenation (MAP ≥ 65, HR ≥ 55, SpO₂ ≥ 94%)",
                check=lambda e: _airway_supported(e) and patient_stable(e) and e.state.hr >= 55.0,
                review="Maintain perfusion (MAP ≥ 65 mmHg, HR ≥ 55 bpm) and oxygenation until the neuraxial block regresses.",
            ),
        ),
    )
