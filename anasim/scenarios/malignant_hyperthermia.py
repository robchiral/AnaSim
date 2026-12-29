"""Malignant hyperthermia during sevoflurane anesthesia."""

import math
import weakref
from dataclasses import replace

from anasim.core.action_log import ACTION_DRUG_BOLUS, ACTION_EVENT_START
from anasim.core.monitors import display_int
from anasim.core.projection import ventilator_delivers_positive_pressure
from anasim.core.utils import clamp01
from anasim.machine.ventilator import VentSettings
from anasim.physiology.malignant_hyperthermia import dantrolene_inhibition

from .base import (
    CaseEvent,
    CaseOutcome,
    Scenario,
    ScenarioStep,
    action_taken_in_case,
    check_etco2_range,
    format_unmet_int,
    normocapnia_bounds,
    preroll_scenario,
    require_all,
    require_infusion_started,
    require_map_at_least,
    require_oxygen_flow,
    require_oxygenation,
    require_tracheal_ventilation,
    stability_outcome,
)

_MH_PREROLL_S = 210.0


def _require_dantrolene(engine) -> tuple[bool, str]:
    doses = engine.actions.since_event("malignant_hyperthermia", ACTION_DRUG_BOLUS, labels=("dantrolene",))
    given, target = sum(dose.amount for dose in doses), 2.5 * engine.patient.weight
    if given >= target - 0.1:
        return True, ""
    if given > 0.0:
        shown_target = int(display_int(target))
        return False, f"Dantrolene: {format_unmet_int(given, low=shown_target)}/{shown_target} mg given"
    return False, "Give dantrolene 2.5 mg/kg IV"


def _require_vaporizer_off(engine) -> tuple[bool, str]:
    if engine.circuit.vaporizer_on and engine.circuit.vaporizer_setting > 1e-6:
        return False, "Turn off sevoflurane"
    ec = engine.extracorporeal
    if ec.is_active and ec.state.sweep_sevo_percent > 1e-6:
        return False, "Turn off sevoflurane in the oxygenator sweep gas"
    return True, ""


def _triggers_avoided(engine) -> bool:
    sux_post = engine.actions.since_event("malignant_hyperthermia", ACTION_DRUG_BOLUS, labels=("succinylcholine",))
    return _require_vaporizer_off(engine)[0] and not sux_post


def _require_controlled(engine) -> tuple[bool, str]:
    sev = engine.malignant_hyperthermia.severity
    met = math.isfinite(sev) and sev < 0.05
    if met:
        return True, ""
    sux_cp = engine.pk.peek("succinylcholine").state.c1
    inhibition = dantrolene_inhibition(engine.pk_sevo.state.mac, sux_cp, engine.state.dantrolene_ce)
    doses = engine.actions.since_event("malignant_hyperthermia", ACTION_DRUG_BOLUS, labels=("dantrolene",))
    given = sum(dose.amount for dose in doses)
    recent_full_dose = (
        bool(doses)
        and given >= 2.5 * engine.patient.weight - 0.1
        and (engine.state.time - doses[-1].time <= 90.0)
    )
    if (inhibition >= 0.30 or recent_full_dose) and _require_vaporizer_off(engine)[0] and sux_cp <= 0.01:
        return False, "MH resolving; continue monitoring EtCO₂, HR, and rigidity"
    return False, "Signs of MH persist; repeat dantrolene"


def _require_temperature_managed(engine) -> tuple[bool, str]:
    state = engine.state
    messages = []
    if not math.isfinite(state.temp_c):
        messages.append("Temperature: --/<38.0 °C")
    elif state.temp_c >= 38.0:
        messages.append(f"Temperature: {state.temp_c:.1f}/<38.0 °C")
    elif state.surface_cooling:
        messages.append("Stop surface cooling")
    if state.bair_hugger_target > 0.0:
        messages.append("Turn off the forced-air warmer")
    return not messages, ", ".join(messages)


def _mh_normocapnia_bounds(engine) -> tuple[int, int]:
    return normocapnia_bounds(engine, baseline_low=30.0)


def _require_etco2_normal(engine) -> tuple[bool, str]:
    return check_etco2_range(engine, *_mh_normocapnia_bounds(engine))


def _stabilize_instruction(engine) -> str:
    low, high = _mh_normocapnia_bounds(engine)
    return (
        f"Wean ventilation toward <b>EtCO₂ {low}-{high} mmHg</b> and turn off the <b>forced-air warmer</b>. "
        "Use <b>surface cooling</b> if temperature exceeds <b>38.5-39 °C</b>, and stop cooling below <b>38.0 °C</b>.<br><br>"
        "<i>Draw an ABG and coag panel in Exam & labs to follow K⁺ and coagulation, and track CK and urine output (≥ 1-2 mL/kg/hr). "
        "Treat hyperkalemia with calcium and insulin/glucose; avoid calcium channel blockers (including nicardipine and clevidipine) during MH or with dantrolene, "
        "and arrange ≥ 24 h ICU monitoring.</i>"
    )


def create_malignant_hyperthermia() -> Scenario:
    onset_by_engine: weakref.WeakKeyDictionary[object, tuple[VentSettings, float]] = weakref.WeakKeyDictionary()
    last_onset: tuple[VentSettings, float] | None = None

    def capture_baseline(engine) -> None:
        nonlocal last_onset
        if engine.state.bair_hugger_target <= 0.0:
            engine.set_bair_hugger(38.0)
        # Routine low-flow air/oxygen maintenance so high-flow 100% O2 is required for washout.
        engine.set_fgf(1.0, 1.0, 0.0)
        baseline = (replace(engine.vent.settings), float(engine.state.mv))
        onset_by_engine[engine] = baseline
        last_onset = baseline
        engine.start_malignant_hyperthermia()
        preroll_scenario(engine, _MH_PREROLL_S, dt=2.0, settle_s=15.0, sample_interval_s=5.0)

    def start(engine) -> None:
        if engine not in onset_by_engine:
            capture_baseline(engine)
        if engine.malignant_hyperthermia.active:
            engine.actions.record(engine.state.time, ACTION_EVENT_START, label="malignant_hyperthermia")
        else:
            engine.start_malignant_hyperthermia()

    def ventilation(engine) -> tuple[bool, str]:
        baseline = onset_by_engine.get(engine, last_onset)
        before = baseline[0] if baseline is not None else None
        onset_mv = baseline[1] if baseline is not None else 0.0
        settings = engine.vent.settings
        mode = settings.mode
        increased = before is not None and (
            (mode != "CPAP" and settings.rr > before.rr)
            or (mode in ("VCV", "PCV-VG", "SIMV-VC", "SIMV-VG") and settings.tv > before.tv)
            or (mode in ("PCV", "SIMV-PC") and settings.p_insp > before.p_insp)
            or (mode in ("PSV", "SIMV-VC", "SIMV-PC", "SIMV-VG") and settings.p_support > before.p_support)
        )
        if not (ventilator_delivers_positive_pressure(engine) and increased):
            return False, "Increase the ventilator rate, tidal volume, or support pressure"
        copd_taper = clamp01((engine.patient.copd_severity - 0.3) / 0.4)
        bmi_taper = clamp01((engine.patient.bmi - 34.0) / 8.0)
        cap = 15.0 - 2.0 * max(copd_taper, bmi_taper)
        target = min(2.0 * onset_mv, min(15.0, max(cap, onset_mv + 2.0)))
        mv = engine.state.mv
        met = math.isfinite(mv) and mv >= target
        if met:
            return True, ""
        shown_target = round(target, 1)
        if not math.isfinite(mv):
            return False, f"Minute ventilation: --/{shown_target:.1f}+ L/min"
        shown_mv = min(math.floor(mv * 10.0) / 10.0, max(0.0, round(shown_target - 0.1, 1)))
        return False, f"Minute ventilation: {shown_mv:.1f}/{shown_target:.1f}+ L/min"

    propofol = require_infusion_started(
        "propofol", "remimazolam", "midazolam", "ketamine",
        fail_message="Start propofol (or non-triggering TIVA)",
        event_name="malignant_hyperthermia",
    )
    oxygen = require_oxygen_flow(10.0)
    controlled = require_all(_require_dantrolene, _require_controlled)
    return Scenario(
        id="malignant_hyperthermia",
        name="Malignant hyperthermia",
        setup_engine=capture_baseline,
        briefing=(
            "Forty minutes into sevoflurane anesthesia for surgery. "
            "Monitor the patient and manage any deterioration."
        ),
        events=(CaseEvent(
            "malignant_hyperthermia", 0.0,
            "EtCO₂ has risen despite unchanged ventilator settings, with tachycardia and muscle rigidity.",
            start,
        ),),
        steps=[
            ScenarioStep(
                id="STOP_TRIGGERS",
                title="Stop triggers and hyperventilate",
                instruction=(
                    "Call for help, the MH cart, and the <b>MHAUS Hotline (1-800-644-9737)</b>, and pause surgery.<br><br>"
                    "Turn off <b>sevoflurane</b> (avoid succinylcholine), set <b>100% O₂</b> (10 L/min, air and N₂O 0), "
                    "and increase ventilation to <b>2-3 times baseline</b>.<br><br>"
                    "<i>Do not delay dantrolene while setting up TIVA or swapping the machine; add charcoal filters if available.</i>"
                ),
                check_requirements=require_all(
                    _require_vaporizer_off, oxygen,
                    require_tracheal_ventilation, ventilation,
                ),
                target_tab="Machine",
            ),
            ScenarioStep(
                id="DANTROLENE",
                title="Give dantrolene and transition anesthesia",
                instruction=(
                    "Give <b>dantrolene 2.5 mg/kg IV</b> rapidly (175 mg for 70 kg), repeating <b>1-2.5 mg/kg "
                    "every 5-10 min</b> until EtCO₂, HR, and rigidity improve. Start non-triggering anesthesia "
                    "(<b>propofol</b>, midazolam, or ketamine) in Drugs as hemodynamics allow.<br><br>"
                    "<i>Ryanodex mixes 250 mg in 5 mL; conventional 20 mg vials need 60 mL sterile water each "
                    "and extra hands to mix. Reconsider the diagnosis if > 10 mg/kg is ineffective.</i>"
                ),
                check_requirements=_require_dantrolene,
                target_tab="Medications",
            ),
            ScenarioStep(
                id="STABILIZE",
                title="Stabilize and reassess",
                instruction=_stabilize_instruction,
                check_requirements=require_all(
                    _require_vaporizer_off,
                    propofol,
                    controlled,
                    _require_etco2_normal,
                    _require_temperature_managed,
                    require_map_at_least(),
                    require_oxygenation(),
                ),
                target_tab="Machine",
            ),
        ],
        outcomes=(
            CaseOutcome("triggers", "Triggering agents stopped and avoided", _triggers_avoided,
                        "Stop volatile anesthetics and avoid succinylcholine."),
            CaseOutcome(
                "oxygen", "High-flow oxygen given",
                lambda engine: (
                    action_taken_in_case(engine, ACTION_EVENT_START, "malignant_hyperthermia")
                    and oxygen(engine)[0]
                ),
                "Give 100% oxygen at high flow to wash out the volatile agent.", milestone=True,
            ),
            CaseOutcome(
                "ventilation", "Ventilation increased",
                lambda engine: (
                    action_taken_in_case(engine, ACTION_EVENT_START, "malignant_hyperthermia")
                    and ventilation(engine)[0]
                ),
                "Increase minute ventilation to 2-3 times baseline and follow EtCO₂.", milestone=True,
            ),
            CaseOutcome("anesthesia", "Trigger-free IV anesthesia started", lambda engine: propofol(engine)[0],
                        "Maintain anesthesia with propofol or another non-triggering IV anesthetic after stopping the volatile agent."),
            CaseOutcome("dantrolene", "Dantrolene given", lambda engine: _require_dantrolene(engine)[0],
                        "Give dantrolene 2.5 mg/kg IV promptly and repeat until signs improve.", milestone=True),
            CaseOutcome("controlled", "Hypermetabolism controlled", lambda engine: controlled(engine)[0],
                        "Repeat dantrolene until EtCO₂, HR, and rigidity improve."),
            stability_outcome(
                "Reassess oxygenation and blood pressure while treating the crisis.",
                when=lambda engine: (
                    _triggers_avoided(engine) or _require_dantrolene(engine)[0] or controlled(engine)[0]
                ),
            ),
        ),
    )
