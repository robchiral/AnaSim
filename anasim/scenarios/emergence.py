"""Emergence scenarios after balanced anesthesia or TIVA."""

import math
from typing import Literal

from anasim.core.action_log import (
    ACTION_AIRWAY,
    ACTION_CASE_START,
    ACTION_DRUG_BOLUS,
    ACTION_FGF,
    ACTION_INFUSION_RATE,
    ACTION_TCI_TARGET,
    ACTION_VAPORIZER,
)
from anasim.core.clinical_actions import developing_neuromuscular_block
from anasim.core.monitors import display_int
from anasim.core.projection import (
    assisted_positive_pressure,
    effective_mask_seal,
    loss_of_response,
    skeletal_muscle_n2o_mac,
    skeletal_muscle_sevo_mac,
    sync_pk_state,
)
from anasim.core.state import AirwayType
from anasim.patient.pk_models import rocuronium_adjusted_weight

from .base import (
    CaseOutcome,
    ControlTab,
    Requirement,
    Scenario,
    ScenarioStep,
    action_taken_in_case,
    check_etco2_range,
    format_unmet_int,
    infusion_running,
    join_messages,
    monitor_value,
    neuromuscular_response,
    normocapnia_bounds,
    preroll_scenario,
    require_all,
    require_infusions_stopped,
    require_map_at_least,
    require_oxygen_flow,
    stability_outcome,
)

# Rocuronium 0.6 mg/kg at induction leaves a TOF count of 2 at the start.
# Sevoflurane potentiates rocuronium and slows recovery (Kleijn 2011; Lowry 1998).
ROCURONIUM_DOSE_MG_KG = 0.6
ROCURONIUM_MINUTES = {"balanced": 40, "tiva": 30}


def _prepare_emergence(maint_type: Literal["balanced", "tiva"], minutes: int):
    """Taper maintenance into late surgical closure and seed residual rocuronium block."""
    def prepare(engine) -> None:
        # Taper anesthetics and ease respiratory rate slightly as during skin closure so
        # emergence starts near upper maintenance depth (BIS ~55-57) with mid-normocapnic EtCO2.
        closure_rr = max(8.0, round(engine.vent.settings.rr * 0.88, 1))
        engine.vent.update_settings(rr=closure_rr)
        if maint_type == "balanced":
            engine.set_fgf(1.0, 1.0, 0.0)
            engine.set_vaporizer(round(engine.vaporizer.state.setting * 0.62, 2))
            preroll_scenario(engine, 480.0, dt=5.0, settle_s=15.0, sample_interval_s=10.0)
        else:
            engine.set_fgf(1.0, 1.0, 0.0)
            if engine.config.tci_enabled:
                engine.set_drug_target("propofol", round(engine.get_drug_state("propofol")["target"] * 0.85, 2))
                engine.set_drug_target("remi", round(engine.get_drug_state("remi")["target"] * 0.60, 2))
            else:
                engine.infusion_rates["propofol"] *= 0.58
                engine.infusion_rates["remi"] *= 0.60
            preroll_scenario(engine, 480.0, dt=5.0, settle_s=15.0, sample_interval_s=10.0)

        roc, tof = engine.pk["roc"], engine.tof_pd
        mac_sevo, mac_n2o = skeletal_muscle_sevo_mac(engine), skeletal_muscle_n2o_mac(engine)
        roc.state.c1 += ROCURONIUM_DOSE_MG_KG * rocuronium_adjusted_weight(engine.patient) / roc.v1
        for _ in range(minutes * 12):
            roc.step(5.0, 0.0)
            tof.step_volatile_equilibration(5.0, mac_sevo, mac_n2o)
            tof.step_recovery(5.0, roc, tof.nmj_mac_sevo, tof.nmj_mac_n2o)
        sync_pk_state(engine)
    return prepare


def _assess_instruction_for(is_balanced: bool):
    def instruction(engine) -> str:
        low, high = normocapnia_bounds(engine)
        if is_balanced:
            analgesia_note = (
                "Confirm surgery is finished, keep the patient warm, and verify adequate "
                "multimodal or opioid analgesia (such as fentanyl or hydromorphone) before emergence."
            )
        else:
            analgesia_note = (
                "Before stopping remifentanil, confirm surgery is finished, keep the patient warm, "
                "and give longer-acting analgesia because remifentanil wears off quickly."
            )
        return (
            f"Confirm adequate closure depth (<b>BIS 40-65</b> or unresponsive on <b>Exam & labs → Neuro</b>), "
            f"<b>MAP ≥ 65 mmHg</b>, and <b>EtCO₂ {low}-{high} mmHg</b>; "
            f"adjust vasopressors and ventilation as needed.<br><br><i>{analgesia_note}</i>"
        )
    return instruction


def _require_pre_emergence_depth(engine) -> tuple[bool, str]:
    """Allow closure-lightened surgical depth (BIS 40-65 or clinical unresponsiveness)."""
    bis = monitor_value(engine, "bis")
    ga_loc = loss_of_response(engine, dex_sedation=False)
    if math.isfinite(bis) and 40.0 <= bis <= 65.0 and ga_loc >= 0.20:
        return True, ""
    if ga_loc >= 0.85 and (not math.isfinite(bis) or bis >= 35.0):
        return True, ""
    shown_bis = format_unmet_int(bis, low=40.0, high=65.0)
    return False, f"BIS: {shown_bis}/40-65"


def _require_normocapnia(engine) -> tuple[bool, str]:
    return check_etco2_range(engine, *normocapnia_bounds(engine))


def _require_agents_stopped_balanced() -> Requirement:
    """Check that the volatile agent is stopped and fresh gas flow is high 100% O₂."""
    o2_check = require_oxygen_flow(6.0)

    def check(engine) -> tuple[bool, str]:
        gas_off = not engine.circuit.vaporizer_on or engine.circuit.vaporizer_setting < 0.1
        o2_ok, o2_msg = o2_check(engine)
        vaporizer_records = engine.actions.since_case(ACTION_VAPORIZER)
        vaporizer_stopped = any(record.amount < 0.1 for record in vaporizer_records)
        flow_changed = action_taken_in_case(engine, ACTION_FGF)
        if gas_off and o2_ok and vaporizer_stopped and flow_changed:
            return True, ""
        msgs = []
        if not gas_off or not vaporizer_stopped:
            msgs.append("Turn off sevoflurane")
        if not o2_ok:
            msgs.append(o2_msg)
        elif not flow_changed:
            msgs.append("Set high 100% O₂ flow (≥ 6 L/min, air and N₂O 0 L/min)")
        return False, join_messages(msgs)
    return check


def _require_awakening(engine) -> tuple[bool, str]:
    """Check that the patient is emerging (arousing or BIS > 70) and breathing spontaneously."""
    bis = monitor_value(engine, "bis")
    rr = engine.resp.state.rr
    ga_loc = loss_of_response(engine, dex_sedation=False)
    emerging = (math.isfinite(bis) and bis > 70.0) or (math.isfinite(ga_loc) and ga_loc < 0.85)
    msgs = []
    if not emerging:
        msgs.append(f"Awaiting emergence (BIS: {format_unmet_int(bis, low=70)}/70+ or check Neuro exam)")
    if not (math.isfinite(rr) and rr > 6 and not engine.resp.state.apnea):
        msgs.append(f"Spontaneous RR: {format_unmet_int(rr, low=6)}/6+")
    return not msgs, join_messages(msgs)


def _nmb_validity_window(engine) -> tuple[float, float | None]:
    """Return (case_start_time, last_nmb_dose_or_stop_time) for TOF recovery checks."""
    case_start_time = 0.0
    last_nmb_time: float | None = None
    infusion_active = False
    for record in engine.actions.records:
        if record.action == ACTION_CASE_START:
            case_start_time = max(case_start_time, record.time)
        elif record.action == ACTION_DRUG_BOLUS and record.label in ("roc", "succinylcholine"):
            if record.amount > 0.0:
                last_nmb_time = record.time if last_nmb_time is None else max(last_nmb_time, record.time)
        elif (
            record.action in (ACTION_INFUSION_RATE, ACTION_TCI_TARGET)
            and record.label in ("roc", "succinylcholine")
        ):
            if record.amount > 0.0:
                infusion_active = True
                last_nmb_time = record.time if last_nmb_time is None else max(last_nmb_time, record.time)
            elif infusion_active or record.time >= case_start_time - 1e-9:
                infusion_active = False
                last_nmb_time = record.time if last_nmb_time is None else max(last_nmb_time, record.time)
    if infusion_running(engine, "roc"):
        return case_start_time, float("inf")
    return case_start_time, last_nmb_time


def _check_block_recovery(engine, *, require_recent: bool) -> tuple[bool, str]:
    """Require quantitative recovery and a valid TOF measurement."""
    reading = engine.nmb.reading
    case_start_time, last_nmb_time = _nmb_validity_window(engine)
    train_start = (
        reading.started_at
        if (reading is not None and reading.started_at is not None)
        else (reading.time if reading is not None else math.nan)
    )
    if (
        reading is None
        or reading.mode != "tof"
        or not math.isfinite(reading.time)
        or not math.isfinite(train_start)
        or not math.isfinite(engine.state.time)
        or reading.time < case_start_time - 1e-9
        or (last_nmb_time is not None and train_start <= last_nmb_time + 1e-9)
        or (require_recent and engine.state.time - reading.time > 60.0)
    ):
        return False, "Measure TOF and confirm a ratio of at least 90%"
    if reading.low_signal:
        return False, "Confirm a reliable measured TOF ratio of at least 90%"
    if reading.ratio is None:
        return False, f"Measured TOF count: {reading.count}/4; assess reversal"
    if not math.isfinite(reading.ratio) or reading.ratio < 90.0:
        return False, f"Measured TOF ratio: {format_unmet_int(reading.ratio, low=90.0)}%/90%+; assess reversal"
    if developing_neuromuscular_block(engine):
        return False, "Neuromuscular blockade is developing; wait for recovery and re-measure TOF"
    label, response = neuromuscular_response(engine)
    if not math.isfinite(response) or response < 90.0:
        return False, f"{label}: {format_unmet_int(response, low=90.0)}%/90%+; assess reversal"
    return True, ""


def _require_block_recovery(engine) -> tuple[bool, str]:
    return _check_block_recovery(engine, require_recent=True)


def _require_confirmed_block_recovery(engine) -> tuple[bool, str]:
    return _check_block_recovery(engine, require_recent=False)


def _check_spontaneous_recovery(
    engine,
    *,
    require_block: bool,
    pre_extubation: bool,
) -> tuple[bool, str]:
    """Check wakefulness past Stage II, unassisted spontaneous ventilation, oxygenation, and optional block recovery."""
    resp = engine.resp.state
    rr = engine.state.rr
    breathing = math.isfinite(rr) and math.isfinite(resp.rr) and rr > 8 and resp.rr > 8 and not resp.apnea
    minimum_vt = 5.0 * engine.patient.predicted_body_weight()
    volume_ok = math.isfinite(engine.state.vt) and engine.state.vt > minimum_vt
    spo2 = monitor_value(engine, "spo2")
    oxygenated = engine.state.spo2_signal_valid and math.isfinite(spo2) and spo2 >= 94.0
    loc = loss_of_response(engine, dex_sedation=False) if engine._pk_dexmedetomidine.state.ce_response > 0.0 else engine.state.loc
    awake = math.isfinite(loc) and loc < 0.20
    msgs = []
    if not awake:
        if pre_extubation:
            msgs.append(
                "Patient still unconscious (check Neuro exam)"
                if (not math.isfinite(loc) or loc >= 0.85)
                else "Continue anesthetic washout (Stage II risk; check Neuro exam)"
            )
        else:
            msgs.append("Continue monitoring wakefulness (check Neuro exam)")
    if not breathing:
        shown_rr = min(rr, resp.rr) if (math.isfinite(rr) and math.isfinite(resp.rr)) else math.nan
        msgs.append(f"Spontaneous RR: {format_unmet_int(shown_rr, low=8)}/8+")
    if not volume_ok:
        shown_min_vt = int(display_int(minimum_vt))
        msgs.append(f"VTe: {format_unmet_int(engine.state.vt, low=shown_min_vt)}/{shown_min_vt}+ mL")
    if require_block:
        block_recovered, block_message = _require_confirmed_block_recovery(engine)
        if not block_recovered:
            msgs.append(block_message)
    if not oxygenated:
        msgs.append(
            f"SpO₂: {format_unmet_int(spo2, low=94.0)}%/94%+"
            if engine.state.spo2_signal_valid
            else "Awaiting valid SpO₂"
        )
    if assisted_positive_pressure(engine) or engine.bag_mask_active:
        msgs.append("Stop assisted ventilation")
    return not msgs, join_messages(msgs)


def _require_extubation_readiness(engine) -> tuple[bool, str]:
    """Check clinical wakefulness past Stage II, measured breathing, oxygenation, and block recovery."""
    return _check_spontaneous_recovery(engine, require_block=True, pre_extubation=True)


def _require_recovery_breathing(engine) -> tuple[bool, str]:
    """Check post-extubation wakefulness, unassisted spontaneous ventilation, and oxygenation."""
    return _check_spontaneous_recovery(engine, require_block=False, pre_extubation=False)


def _require_tube_removed(engine) -> tuple[bool, str]:
    """Require tube removal during this case."""
    extubated = engine.state.airway_mode in (AirwayType.MASK, AirwayType.NONE)
    airway_action = action_taken_in_case(
        engine, ACTION_AIRWAY, AirwayType.MASK.value, AirwayType.NONE.value,
    )
    met = extubated and airway_action
    return met, "" if met else "Select Facemask or Disconnected"


def _extubated_and_breathing(engine) -> bool:
    loc = loss_of_response(engine, dex_sedation=False) if engine._pk_dexmedetomidine.state.ce_response > 0.0 else engine.state.loc
    return (
        engine.state.airway_mode in (AirwayType.MASK, AirwayType.NONE)
        and not engine.resp.state.apnea
        and not (assisted_positive_pressure(engine) or engine.bag_mask_active)
        and math.isfinite(loc)
        and loc < 0.20
    )


# Readiness counts at the moment of tube removal, not at an earlier favorable moment.
OUTCOMES = (
    CaseOutcome("block", "Block recovery confirmed at tube removal",
                lambda engine: _require_confirmed_block_recovery(engine)[0],
                "Confirm quantitative neuromuscular recovery before extubation.", on_action="extubation"),
    CaseOutcome("readiness", "Readiness established at tube removal",
                lambda engine: _require_extubation_readiness(engine)[0],
                "Assess spontaneous ventilation, wakefulness, and oxygenation before removing the tube.",
                on_action="extubation"),
    CaseOutcome("extubation", "Tube removed with spontaneous ventilation", _extubated_and_breathing,
                "Establish adequate spontaneous breathing and wakefulness before completing emergence."),
    stability_outcome(
        "Continue respiratory and circulatory support during recovery.",
        when=lambda engine: (
            engine.state.airway_mode in (AirwayType.MASK, AirwayType.NONE)
            and not engine.resp.state.apnea
            and not (assisted_positive_pressure(engine) or engine.bag_mask_active)
        ),
    ),
)


def create_emergence(maint_type: Literal["balanced", "tiva"] = "balanced") -> Scenario:
    """Create the emergence scenario for "balanced" or "tiva" maintenance."""
    if maint_type not in ("balanced", "tiva"):
        raise ValueError(f"Unsupported maintenance type: {maint_type!r}")
    is_balanced = maint_type == "balanced"
    rocuronium_minutes = ROCURONIUM_MINUTES[maint_type]

    if is_balanced:
        stop_agents_instruction = (
            "Turn off <b>sevoflurane</b> and increase fresh gas flow to <b>8-10 L/min of 100% O₂</b> "
            "(air and N₂O 0 L/min).<br><br>"
            "<i>High oxygen flow speeds volatile washout and preoxygenates the patient before extubation.</i>"
        )
        stop_agents_check = _require_agents_stopped_balanced()
        stop_agents_tab: ControlTab = "Machine"
    else:
        stop_agents_instruction = (
            "Stop the <b>propofol and remifentanil</b> infusions in Drugs, and switch to "
            "<b>100% O₂</b> (≥ 6 L/min, air and N₂O 0 L/min) in Machine to preoxygenate before extubation.<br><br>"
            "<i>Watch for spontaneous breathing as drug levels fall.</i>"
        )
        stop_agents_check = require_all(
            require_infusions_stopped(
                "propofol", "remi", fail_message="Stop propofol and remifentanil",
            ),
            require_oxygen_flow(6.0),
        )
        stop_agents_tab = "Medications"

    steps = [
        ScenarioStep(
            id="ASSESS",
            title="Assess hemodynamic stability",
            instruction=_assess_instruction_for(is_balanced),
            check_requirements=require_all(
                _require_pre_emergence_depth, require_map_at_least(), _require_normocapnia,
            ),
        ),
        ScenarioStep(
            id="ASSESS_BLOCK",
            title="Assess block and reversal",
            instruction=(
                f"Rocuronium {ROCURONIUM_DOSE_MG_KG:g} mg/kg was given {rocuronium_minutes} minutes ago. "
                "Check <b>TOF</b> and confirm a <b>TOF ratio ≥ 90%</b> before stopping anesthesia: give "
                "<b>sugammadex 2 mg/kg</b> actual body weight for moderate block (TOF ≥ 2), or <b>4 mg/kg</b> "
                "for deep block (TOF 0 with 1-2 PTC).<br><br>"
                "<i>Keep anesthesia and ventilation running until recovery is confirmed. "
                "(16 mg/kg is reserved for urgent reversal ~3 min after a 1.2 mg/kg dose.)</i>"
            ),
            check_requirements=_require_block_recovery,
            target_tab="Medications",
        ),
        ScenarioStep(
            id="STOP_AGENTS",
            title="Stop anesthetics",
            instruction=stop_agents_instruction,
            check_requirements=stop_agents_check,
            target_tab=stop_agents_tab,
        ),
        ScenarioStep(
            id="AWAIT_EMERGENCE",
            title="Await emergence",
            instruction=(
                "Wait for lightening anesthesia (<b>BIS > 70</b> or arousal on "
                "<b>Exam & labs → Neuro</b>) and <b>spontaneous RR > 6/min</b>. "
                "You can bridge through <b>PSV</b> or lower the ventilator rate to let CO₂ rise gently "
                "and trigger spontaneous breathing.<br><br>"
                "<i>Ventilator-delivered mandatory breaths do not count as spontaneous breathing.</i>"
            ),
            check_requirements=_require_awakening,
        ),
        ScenarioStep(
            id="EXTUBATION_READINESS",
            title="Assess readiness for extubation",
            instruction=(
                "Stop the ventilator (or switch to <b>CPAP</b>) while keeping the tracheal tube in place, "
                "and be ready to assist breathing. Confirm the patient <b>opens eyes and follows commands</b> "
                "on <b>Exam & labs → Neuro</b> (past Stage II), with spontaneous <b>RR > 8/min</b>, "
                "<b>VTe > 5 mL/kg predicted body weight</b>, <b>TOF ratio ≥ 90%</b>, and <b>SpO₂ ≥ 94%</b>.<br><br>"
                "<i>Do not rely on a fixed BIS cutoff: awake patients often extubate with BIS in the 70s, "
                "while older adults or patients given opioids can still be in Stage II with BIS > 80.</i>"
            ),
            check_requirements=require_all(
                lambda engine: (
                    engine.state.airway_mode == AirwayType.ETT or _require_tube_removed(engine)[0],
                    "Keep the tracheal tube in place while assessing readiness",
                ),
                _require_extubation_readiness,
            ),
            target_tab="Machine",
        ),
        ScenarioStep(
            id="EXTUBATE",
            title="Extubate",
            instruction=(
                "With readiness confirmed, suction the oropharynx, deflate the cuff at peak inspiration, "
                "and select <b>Facemask</b> to extubate and give oxygen. Reassess breathing and airway "
                "patency immediately (check <b>Chest</b> in Exam & labs if obstruction or stridor develops)."
            ),
            check_requirements=require_all(_require_extubation_readiness, _require_tube_removed),
            target_tab="Machine",
        ),
        ScenarioStep(
            id="RECOVERY",
            title="Begin recovery care",
            instruction=(
                "Keep <b>Facemask</b> selected with <b>O₂ 5 L/min</b> (air and N₂O 0 L/min) for supplemental oxygen. "
                "Confirm wakefulness, spontaneous breathing, <b>SpO₂ ≥ 94%</b>, and <b>MAP ≥ 65 mmHg</b>.<br><br>"
                "<i>Transition to transport oxygen and include the procedure, anesthetics, analgesia, airway, "
                "blood loss, and active concerns in PACU handoff.</i>"
            ),
            check_requirements=require_all(
                _require_recovery_breathing,
                require_map_at_least(),
                require_oxygen_flow(5.0),
                lambda engine: (
                    engine.state.airway_mode == AirwayType.MASK and effective_mask_seal(engine) > 0.1,
                    "Improve facemask seal for supplemental oxygen"
                    if engine.state.airway_mode == AirwayType.MASK
                    else "Select Facemask for supplemental oxygen",
                ),
            ),
            target_tab="Machine",
        ),
    ]

    scenario_id = "emergence_balanced" if is_balanced else "emergence_tiva"
    return Scenario(
        id=scenario_id,
        name="Emergence sequence",
        briefing=(
            "Skin closure is finishing and anesthetics have been lightened. "
            "Reverse residual block, awaken the patient, and extubate when ready."
        ),
        steps=steps,
        outcomes=OUTCOMES,
        setup_engine=_prepare_emergence(maint_type, rocuronium_minutes),
    )
