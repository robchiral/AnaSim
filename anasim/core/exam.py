"""Physiologically derived bedside physical exam and focused ultrasound assessments."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.core.projection import (
    assisted_positive_pressure,
    central_muscle_strength,
    effective_mask_seal,
    effective_upper_sao2,
    extubation_tolerance,
    has_regional_arterial_blood,
    is_arterial_mechanical_perfusing,
    is_infraglottic_airway,
    loss_of_response,
    nmba_twitch_fraction,
    sync_inhaled_agents,
    sync_pk_state,
)
from anasim.core.state import AirwayType
from anasim.core.utils import clamp, clamp_finite
from anasim.patient.pd.anesthesia import hypothermia_narcosis_fraction
from anasim.patient.pd.nmba import magnesium_muscle_strength

if TYPE_CHECKING:
    from anasim.core.engine import SimulationEngine

ExamDomain = Literal["neuro", "chest", "circulation", "cardiac", "neuraxial"]
ExamStatus = Literal["normal", "caution", "critical"]

EXAM_TITLES: dict[ExamDomain, str] = {
    "neuro": "Neuro",
    "chest": "Chest",
    "circulation": "Pulse & skin",
    "cardiac": "Heart & echo",
    "neuraxial": "Neuraxial",
}


@dataclass(frozen=True, slots=True)
class ExamFinding:
    """Timestamped bedside assessment finding for one clinical domain."""

    time: float
    domain: ExamDomain
    title: str
    summary: str
    status: ExamStatus = "normal"


def _pulse_pressure(engine: SimulationEngine) -> float:
    sbp = engine.state.sbp
    dbp = engine.state.dbp
    if math.isnan(sbp) or math.isnan(dbp):
        return 0.0
    return clamp_finite(sbp - dbp, 0.0, 500.0, 0.0)


def _patient_bv_ratio(engine: SimulationEngine) -> float:
    hemo = engine.hemo
    bv0 = max(1.0, float(hemo.blood_volume_0))
    state_bv = float(engine.state.blood_volume)
    hemo_bv = float(hemo.blood_volume)
    bv = (
        max(0.0, float(hemo.patient_blood_volume) - float(hemo._vasodil_active_refill_ml))
        if abs(state_bv - hemo_bv) <= 1e-3
        else state_bv
    )
    return bv / bv0


def _hemo_ratios(engine: SimulationEngine) -> tuple[float, float, float, float]:
    """Return (co_ratio, svr_ratio, sv_ratio, bv_ratio) relative to patient baselines."""
    state = engine.state
    hemo = engine.hemo
    base_co = max(1.0, float(hemo.base_co_l_min))
    base_svr = max(1.0, float(hemo.base_tpr * 1000.0))
    base_sv = max(20.0, float(hemo.base_sv))
    return (
        float(state.co) / base_co,
        float(state.svr) / base_svr,
        float(state.sv) / base_sv,
        _patient_bv_ratio(engine),
    )


def _make_finding(
    engine: SimulationEngine,
    domain: ExamDomain,
    parts: list[str],
    status: ExamStatus,
    *,
    time_s: float | None = None,
) -> ExamFinding:
    return ExamFinding(
        time=float(engine.state.time) if time_s is None else float(time_s),
        domain=domain,
        title=EXAM_TITLES[domain],
        summary=_join_clauses(parts),
        status=status,
    )


def _append_ptx_mild(
    parts: list[str],
    status: ExamStatus,
    ptx,
    *,
    primary: bool = False,
    isolated_right: bool = False,
) -> ExamStatus:
    if isolated_right:
        parts.append("right chest decompressed" if ptx.decompressed else "mild right pneumothorax")
        return status
    status = _elevate(status, "caution")
    if ptx.decompressed:
        parts.append("diminished right breath sounds (improving post-decompression)")
    elif primary:
        parts.append("diminished right breath sounds; reduced right expansion")
    else:
        parts.append("diminished right breath sounds (mild right pneumothorax)")
    return status


def _append_upper_airway_obstruction(
    parts: list[str],
    status: ExamStatus,
    obstruction: float,
    assisted: bool,
    spont: bool,
) -> ExamStatus:
    status = _elevate(status, "critical" if obstruction >= 0.85 else "caution")
    parts.append(
        "obstructed upper airway; reduced air entry"
        if assisted and not spont
        else "snoring, obstructed upper airway"
    )
    return status


def _append_olv_bronchospasm(
    parts: list[str], status: ExamStatus, bronchospasm: float, lung: str,
) -> ExamStatus:
    status = _elevate(status, "critical" if bronchospasm >= 0.55 else "caution")
    parts.append(f"expiratory wheezing over ventilated {lung} lung")
    return status


def _is_circulating(engine: SimulationEngine) -> bool:
    return engine.spontaneous_circulation or is_arterial_mechanical_perfusing(engine)


def _elevate(current: ExamStatus, level: ExamStatus) -> ExamStatus:
    order = {"normal": 0, "caution": 1, "critical": 2}
    return level if order[level] > order[current] else current


def _join_clauses(parts: list[str]) -> str:
    cleaned = [p.strip() for p in parts if p and p.strip()]
    if not cleaned:
        return ""
    first = cleaned[0]
    first = first[0].upper() + first[1:] if len(first) > 1 else first.upper()
    return "; ".join([first, *cleaned[1:]])


def _nmb_and_mg_status(engine: SimulationEngine) -> tuple[bool, bool, bool, bool, bool]:
    """Return (nmba_paralyzed, mg_paralyzed, weak_nmb, hypermag_weak, hypermag_dtr_loss)."""
    nmba_t1 = nmba_twitch_fraction(engine)
    tof_frac = clamp_finite(engine.state.tof, 0.0, 100.0, 100.0) / 100.0
    mg_mmol = float(engine.hemo.effective_magnesium)
    mg_strength = magnesium_muscle_strength(mg_mmol)
    nmba_paralyzed = nmba_t1 < 0.25
    mg_paralyzed = mg_strength < 0.25
    weak_nmb = (not nmba_paralyzed) and (nmba_t1 < 0.90 or tof_frac < 0.90)
    hypermag_weak = (not mg_paralyzed) and mg_strength < 0.90
    return nmba_paralyzed, mg_paralyzed, weak_nmb, hypermag_weak, mg_mmol >= 3.5


def _append_motor_weakness(
    parts: list[str],
    status: ExamStatus,
    *,
    weak_nmb: bool,
    hypermag_weak: bool,
    hypermag_dtr_loss: bool,
    nmb_clause: str,
) -> ExamStatus:
    if weak_nmb:
        status = _elevate(status, "caution")
        parts.append(nmb_clause)
    if hypermag_weak:
        status = _elevate(status, "caution")
        parts.append("absent DTRs, generalized weakness (hypermagnesemia)")
    elif hypermag_dtr_loss:
        status = _elevate(status, "caution")
        parts.append("diminished/absent DTRs (hypermagnesemia)")
    return status


def _is_adenosine_pause(engine: SimulationEngine) -> bool:
    """Return True during a brief non-arrest adenosine-induced AV-nodal pause."""
    hemo = engine.hemo
    return (
        not engine.state.cardiac_arrest
        and hemo.adenosine_av_block >= hemo.config.adenosine_pause_threshold
        and hemo.rhythm_type not in (RhythmType.VFIB, RhythmType.ASYSTOLE, RhythmType.VTACH)
        and hemo.state.hr <= 0.0
    )


def _exam_neuro(engine: SimulationEngine) -> ExamFinding:
    sync_inhaled_agents(engine)
    sync_pk_state(engine)
    state = engine.state
    unconscious = loss_of_response(engine)
    ga_unconscious = loss_of_response(engine, dex_sedation=False)
    drug_unconscious = loss_of_response(engine, include_non_drug=False)
    ga_drug_unconscious = loss_of_response(engine, include_non_drug=False, dex_sedation=False)
    hypo_narcosis = hypothermia_narcosis_fraction(state.temp_c)
    extub_tol = extubation_tolerance(engine)
    cereb = engine.cerebral
    anoxic_unresp = 1.0 - (1.0 - cereb.dysfunction) * (1.0 - cereb.cortical_injury) * cereb.brainstem_viability
    hypo_gly = cereb.hypoglycemic_dysfunction
    co2_narc = cereb.co2_narcosis

    nmba_paralyzed, mg_paralyzed, weak_nmb, hypermag_weak, hypermag_dtr_loss = _nmb_and_mg_status(engine)
    paralyzed = nmba_paralyzed or mg_paralyzed

    parts: list[str] = []
    status: ExamStatus = "normal"

    circulating = _is_circulating(engine)
    adeno_pause = _is_adenosine_pause(engine)

    if state.cardiac_arrest or (not circulating and not adeno_pause):
        parts.append("unresponsive; no spontaneous circulation; eyelash reflex absent")
        status = "critical"
    elif state.convulsions:
        parts.append("generalized tonic-clonic convulsions; unresponsive")
        status = "critical"
    elif engine.toxicity.seizure_activity >= 0.25 and paralyzed:
        parts.append("unresponsive; convulsions masked by neuromuscular block")
        status = "critical"
    elif engine.neuraxial.unconsciousness >= 0.50:
        parts.append("unresponsive (total spinal); eyelash reflex absent")
        status = "critical"
        if engine.neuraxial.respiratory_muscle_strength < 0.55:
            parts.append("failing diaphragmatic effort")
    elif unconscious >= 0.85:
        if ga_drug_unconscious >= 0.50:
            if extub_tol >= 0.65:
                parts.append("unresponsive (surgical plane); eyelash & airway reflexes absent")
            else:
                parts.append("unresponsive to voice; eyelash reflex absent, airway reflexes reactive (Stage II risk)")
                status = "caution"
        else:
            status = "critical"
            coma_causes: tuple[tuple[bool, ExamStatus, str], ...] = (
                (anoxic_unresp >= 0.50 and anoxic_unresp >= max(hypo_gly, co2_narc), "critical", "unresponsive (cerebral/anoxic coma); eyelash reflex absent"),
                (hypo_gly >= 0.50 and hypo_gly >= co2_narc, "critical", "unresponsive (severe hypoglycemia; diaphoretic, check glucose); eyelash reflex absent"),
                (co2_narc >= 0.50, "critical", "unresponsive (hypercapnic narcosis; check ventilation/ABG); eyelash reflex absent"),
                (cereb.unresponsiveness >= 0.50, "critical", "unresponsive (cerebral/anoxic coma); eyelash reflex absent"),
                (hypo_narcosis >= 0.50, "critical", "unresponsive (hypothermic coma); eyelash reflex absent"),
                (engine.toxicity.unresponsiveness >= 0.50, "critical", "unresponsive (LAST CNS depression); eyelash reflex absent"),
                (drug_unconscious >= 0.50, "caution", "deeply sedated (dexmedetomidine); sluggish response to voice"),
            )
            status, clause = next(
                ((lvl, text) for cond, lvl, text in coma_causes if cond),
                ("critical", "unresponsive (non-anesthetic coma); eyelash reflex absent"),
            )
            parts.append(clause)
        if nmba_paralyzed:
            parts.append("deep NMB (assess with TOF)")
        elif mg_paralyzed:
            status = _elevate(status, "critical")
            parts.append("absent DTRs, severe paralysis (hypermagnesemia)")
        elif hypermag_weak:
            status = _elevate(status, "caution")
            parts.append("absent DTRs, muscle weakness (hypermagnesemia)")
        elif hypermag_dtr_loss:
            status = _elevate(status, "caution")
            parts.append("diminished/absent DTRs (hypermagnesemia)")
    elif paralyzed:
        if nmba_paralyzed:
            if ga_unconscious < 0.20:
                parts.append("no motor response (masked by deep NMB; awake plane - check depth & TOF)")
            elif ga_drug_unconscious < 0.15:
                parts.append("no motor response (masked by deep NMB; non-anesthetic encephalopathy - check TOF & causes)")
            else:
                parts.append("no motor response (masked by deep NMB; light/Stage II plane - check TOF)")
        else:
            parts.append("no motor response; absent DTRs (severe hypermagnesemia)")
        status = "critical"
    elif unconscious >= 0.20:
        obtunded_causes: tuple[tuple[bool, ExamStatus, str], ...] = (
            (ga_drug_unconscious >= 0.20, "caution", "semiconscious (Stage II); sluggish to voice, gag/cough risk"),
            (drug_unconscious >= 0.20, "normal", "rousable sleep-like sedation (dexmedetomidine); opens eyes to voice, follows commands, airway reflexes intact"),
            (hypo_narcosis >= 0.15, "caution", "obtunded, lethargic (hypothermia); sluggish to voice"),
            (anoxic_unresp >= 0.15 and anoxic_unresp >= max(hypo_gly, co2_narc), "caution", "obtunded, drowsy (cerebral hypoperfusion); sluggish to voice"),
            (hypo_gly >= 0.15 and hypo_gly >= co2_narc, "caution", "obtunded, diaphoretic (hypoglycemia; check glucose); sluggish to voice"),
            (co2_narc >= 0.15, "caution", "obtunded, somnolent (hypercapnic narcosis; check ventilation/ABG); sluggish to voice"),
            (cereb.unresponsiveness >= 0.15, "caution", "obtunded, drowsy (cerebral hypoperfusion); sluggish to voice"),
        )
        status, clause = next(
            ((lvl, text) for cond, lvl, text in obtunded_causes if cond),
            ("caution", "obtunded; sluggish to voice"),
        )
        parts.append(clause)
        status = _append_motor_weakness(
            parts, status, weak_nmb=weak_nmb, hypermag_weak=hypermag_weak,
            hypermag_dtr_loss=hypermag_dtr_loss, nmb_clause="weak grip (residual NMB)",
        )
    else:
        parts.append(
            "awake, drowsy; opens eyes & follows commands; airway reflexes intact"
            if unconscious >= 0.05
            else "awake, alert; follows commands; airway reflexes intact"
        )
        status = _append_motor_weakness(
            parts, status, weak_nmb=weak_nmb, hypermag_weak=hypermag_weak,
            hypermag_dtr_loss=hypermag_dtr_loss, nmb_clause="weak grip/head lift (residual NMB)",
        )

    can_report_symptoms = (
        (circulating or adeno_pause)
        and not state.cardiac_arrest
        and not state.convulsions
        and ga_unconscious < 0.50
        and unconscious < 0.85
        and not paralyzed
        and engine.neuraxial.unconsciousness < 0.50
    )
    if (engine.toxicity.last_severity >= 0.15 or engine.toxicity.prodromal_cns >= 0.25) and can_report_symptoms:
        status = "critical"
        parts.append("perioral numbness, tinnitus, agitation")

    if engine.neuraxial.sensory_level >= 23.0 and can_report_symptoms:
        status = _elevate(status, "critical" if engine.neuraxial.sensory_level >= 26.0 else "caution")
        parts.append("weak voice & hand grip (cervical block)")

    if engine.cerebral.brainstem_viability < 0.25:
        status = "critical"
        parts.append("fixed, dilated pupils (brainstem failure)")
    elif engine.cerebral.dysfunction >= 0.45:
        status = "critical"
        parts.append("pupils dilated, sluggish")
    elif state.opioid_ce >= 1.2 and not state.cardiac_arrest and (circulating or adeno_pause):
        parts.append("pinpoint pupils")

    return _make_finding(engine, "neuro", parts, status)


def _exam_chest(engine: SimulationEngine) -> ExamFinding:
    state = engine.state
    infraglottic = is_infraglottic_airway(engine)
    assisted = assisted_positive_pressure(engine)
    spont_rr = clamp_finite(engine.resp.state.rr, 0.0, 120.0, 0.0)
    effort_rr = clamp_finite(engine.resp.state.effort_rr, 0.0, 120.0, 0.0)
    spont = not engine.resp.state.apnea and spont_rr > 2.0
    spont_effort = effort_rr > 2.0
    any_vent = assisted or spont
    ptx = engine.pneumothorax
    ptx_tension = ptx.pleural_pressure_mmhg >= 6.0
    ptx_mild = (not ptx_tension) and (ptx.pleural_pressure_mmhg >= 2.5 or (ptx.active and ptx.collapse_fraction >= 0.25))
    diffuse_crackles = state.lung_water >= 8.0 or engine.aeration.extra_shunt >= 0.30
    basilar_crackles = (not diffuse_crackles) and (state.lung_water >= 4.0 or engine.aeration.extra_shunt >= 0.15)

    parts: list[str] = []
    status: ExamStatus = "normal"
    crackles_noted = False

    neuraxial_weak_resp = (
        not engine.resp.state.apnea
        and (engine.neuraxial.respiratory_muscle_strength < 0.92 or engine.neuraxial.motor_level >= 18.0)
    )
    if state.esophageal_intubation:
        status = "critical"
        if assisted:
            parts.append("absent breath sounds; epigastric gurgling")
        elif spont:
            parts.append("spontaneous native chest rise despite misplaced tube; no circuit breath sounds")
        else:
            parts.append("apneic; no rise or breath sounds")
        if ptx_tension:
            if ptx.pleural_pressure_mmhg >= 10.0:
                parts.append("right hyperresonance, tracheal deviation; distended neck veins")
            else:
                parts.append("right hyperresonance")
    elif ptx_tension:
        status = "critical"
        ol = engine.one_lung
        tension_tail = "right hyperresonance, tracheal deviation" if ptx.pleural_pressure_mmhg >= 10.0 else "right hyperresonance"
        if any_vent and ol.is_intentional_olv:
            dev_label = "DLT" if ol.lung_isolation_mode.startswith("dlt") else "bronchial blocker"
            if ol.active_nonvent_lung == "right":
                parts.append(
                    f"unilateral left breath sounds (intentional OLV via {dev_label}); "
                    f"absent right breath sounds, {tension_tail}"
                )
            else:
                parts.append(
                    f"bilaterally absent breath sounds (left lung isolated via {dev_label}, "
                    f"right tension pneumothorax); {tension_tail}"
                )
        elif any_vent and ol.is_endobronchial:
            parts.append(
                f"bilaterally absent or markedly diminished breath sounds "
                f"(right mainstem ETT at {ol.ett_depth_cm:.1f} cm with right tension pneumothorax); {tension_tail}"
            )
        elif any_vent:
            parts.append(f"absent right breath sounds; asymmetric rise, {tension_tail}")
        else:
            parts.append(f"apneic; absent right breath sounds, {tension_tail}")
        if ptx.pleural_pressure_mmhg >= 10.0:
            parts.append("distended neck veins")
    elif state.laryngospasm >= 0.20 and not infraglottic:
        status = "critical"
        if not any_vent and not spont_effort:
            parts.append("apneic; no airflow or breath sounds")
        elif state.laryngospasm >= 0.65:
            parts.append(
                "silent chest; suprasternal retraction (complete laryngospasm)"
                if spont_effort
                else "silent chest; high resistance to bag-mask ventilation (complete laryngospasm)"
            )
        else:
            parts.append(
                "inspiratory stridor; paradoxical effort (partial laryngospasm)"
                if spont_effort
                else "stridor; high resistance to bag-mask ventilation (partial laryngospasm)"
            )
    elif state.bronchospasm >= 0.20 and any_vent and not (
        engine.one_lung.is_endobronchial or engine.one_lung.is_intentional_olv
    ):
        if state.bronchospasm >= 0.55:
            status = "critical"
            parts.append("severe bilateral expiratory wheezing; tight air entry")
        else:
            status = "caution"
            parts.append("bilateral expiratory wheezing; prolonged expiration")
        if ptx_mild:
            status = _append_ptx_mild(parts, status, ptx)
        if state.airway_obstruction >= 0.30 and not infraglottic:
            status = _append_upper_airway_obstruction(parts, status, state.airway_obstruction, assisted, spont)
    elif state.airway_obstruction >= 0.30 and not infraglottic and not any_vent and spont_effort:
        status = "critical"
        parts.append("silent chest; paradoxical effort (complete upper airway obstruction)")
    elif not any_vent:
        ec = engine.extracorporeal
        if ec.is_cpb and ec.state.blood_flow_l_min >= 1.5 and ec.state.sweep_gas_l_min >= 0.5:
            parts.append("no rise (ventilation paused on CPB)")
        elif ec.is_active and not ec.is_cpb and ec.state.effective_blood_flow_l_min >= 1.5 and ec.state.sweep_gas_l_min >= 0.5:
            parts.append("no rise (lung-rest apnea on ECMO)")
        else:
            status = "critical"
            parts.append("apneic; no rise or breath sounds")
    elif ptx_mild and not (engine.one_lung.is_endobronchial or engine.one_lung.is_intentional_olv):
        status = _append_ptx_mild(parts, status, ptx, primary=True)
        if state.airway_obstruction >= 0.30 and not infraglottic:
            status = _append_upper_airway_obstruction(parts, status, state.airway_obstruction, assisted, spont)
    elif state.airway_obstruction >= 0.30 and not infraglottic:
        status = _append_upper_airway_obstruction(parts, status, state.airway_obstruction, assisted, spont)
    elif assisted and state.airway_mode == AirwayType.MASK and effective_mask_seal(engine) < 0.50:
        status = "caution"
        parts.append("audible mask leak; poor rise")
    elif engine.one_lung.is_endobronchial:
        ol = engine.one_lung
        contra_v = ol.contralateral_ventilation_fraction
        if contra_v < 0.25:
            status = "critical"
            parts.append(
                f"absent left breath sounds; asymmetric chest rise (right > left); "
                f"normal bilateral percussion, midline trachea; ETT deep at {ol.ett_depth_cm:.1f} cm"
            )
            if ol.rul_occlusion >= 0.30:
                parts.append("diminished right upper lobe entry (deep right mainstem)")
        elif contra_v < 0.65:
            status = "caution"
            parts.append(
                f"diminished left breath sounds; asymmetric chest rise (right > left); "
                f"normal percussion, midline trachea; ETT at {ol.ett_depth_cm:.1f} cm"
            )
        else:
            parts.append(
                f"slightly diminished left breath sounds; normal percussion, midline trachea; "
                f"ETT at {ol.ett_depth_cm:.1f} cm"
            )
        if ptx_mild:
            status = _append_ptx_mild(parts, status, ptx)
        if state.bronchospasm >= 0.20:
            status = _append_olv_bronchospasm(parts, status, state.bronchospasm, "right")
    elif engine.one_lung.is_intentional_olv:
        ol = engine.one_lung
        dev_label = "DLT" if ol.lung_isolation_mode.startswith("dlt") else "bronchial blocker"
        if ol.is_blocker_malpositioned:
            status = _elevate(status, "critical" if ol.blocker_malposition >= 0.50 else "caution")
            parts.append(
                f"malpositioned {ol.active_nonvent_lung} bronchial blocker "
                f"(ETT migrated past carina at {ol.ett_depth_cm:.1f} cm); "
                f"high airway resistance with partial leak into isolated {ol.active_nonvent_lung} lung"
            )
        else:
            parts.append(
                f"unilateral {ol.ventilated_lung} breath sounds (intentional OLV via {dev_label}); "
                f"absent {ol.active_nonvent_lung} breath sounds"
            )
        if ptx_mild:
            status = _append_ptx_mild(parts, status, ptx, isolated_right=ol.active_nonvent_lung == "right")
        if state.bronchospasm >= 0.20:
            status = _append_olv_bronchospasm(parts, status, state.bronchospasm, ol.ventilated_lung)
        if ol.nondep_cpap_cmh2o > 0.0:
            if ol.delivered_nondep_cpap_cmh2o > 0.0:
                cpap_note = f"non-dependent CPAP {ol.delivered_nondep_cpap_cmh2o:g} cmH2O"
                if ol.surgical_exposure_impaired:
                    cpap_note += " (surgical field inflated)"
            else:
                cpap_note = f"non-dependent CPAP set to {ol.nondep_cpap_cmh2o:g} cmH2O (no O₂ supply; not delivering)"
            parts.append(cpap_note)
    elif diffuse_crackles:
        status = "caution"
        crackles_noted = True
        parts.append("diffuse wet crackles bilaterally; equal rise")
    elif basilar_crackles:
        status = "caution"
        crackles_noted = True
        parts.append("bibasilar crackles; symmetric rise")
    elif engine.patient.copd_severity >= 0.50:
        parts.append("diminished breath sounds; prolonged expiratory phase (COPD)")
    else:
        parts.append(
            "clear, symmetric breath sounds"
            if neuraxial_weak_resp
            else "clear, symmetric breath sounds; equal rise"
        )

    if state.opioid_rigidity >= 0.25 or state.muscle_rigidity:
        status = "critical"
        parts.append("rigid chest wall")

    if not crackles_noted and any_vent:
        if diffuse_crackles:
            status = _elevate(status, "caution")
            parts.append("diffuse wet crackles")
        elif basilar_crackles:
            status = _elevate(status, "caution")
            parts.append("bibasilar crackles")

    if not engine.resp.state.apnea:
        if engine.neuraxial.respiratory_muscle_strength < 0.65:
            status = _elevate(status, "caution")
            parts.append("shallow diaphragmatic effort, weak cough")
        elif engine.neuraxial.respiratory_muscle_strength < 0.92 or engine.neuraxial.motor_level >= 18.0:
            status = _elevate(status, "caution")
            parts.append("diaphragmatic breathing, weak cough")

    motor_strength = min(nmba_twitch_fraction(engine), central_muscle_strength(engine))
    chest_circ = _is_circulating(engine) or _is_adenosine_pause(engine)
    ett_bucking = (
        state.airway_mode == AirwayType.ETT
        and not state.esophageal_intubation
        and not state.cardiac_arrest
        and chest_circ
        and getattr(engine, "_ett_bucking", 0.0) >= 0.10
    )
    awake_intubated = (
        state.airway_mode in (AirwayType.ETT, AirwayType.FONA)
        and not state.cardiac_arrest
        and chest_circ
        and loss_of_response(engine) < 0.35
        and motor_strength >= 0.60
    )
    if ett_bucking or awake_intubated:
        status = _elevate(status, "caution")
        if state.esophageal_intubation:
            parts.append("gagging/retching on misplaced tube")
        elif state.airway_mode == AirwayType.ETT:
            parts.append("bucking/coughing on ETT")
        else:
            parts.append("bucking/coughing on surgical airway")

    if state.airway_mode in (AirwayType.ETT, AirwayType.FONA) and not state.esophageal_intubation and assisted and status == "normal":
        parts.append("no epigastric sounds")

    return _make_finding(engine, "chest", parts, status)


def _exam_circulation(engine: SimulationEngine) -> ExamFinding:
    state = engine.state
    hemo = engine.hemo
    hemo_state = hemo.state
    ec = engine.extracorporeal
    parts: list[str] = []
    status: ExamStatus = "normal"

    co_ratio, svr_ratio, sv_ratio, bv_ratio = _hemo_ratios(engine)

    pp = _pulse_pressure(engine)
    pump_flow = is_arterial_mechanical_perfusing(engine, hemo_state)
    nonpulsatile_support = pump_flow and not hemo.compressions and pp < 12.0
    irregular = hemo.rhythm_type == RhythmType.AFIB and not hemo_state.paced_capture
    vasoplegic = (not pump_flow) and svr_ratio < 0.72 and co_ratio >= 0.72

    adeno_pause = _is_adenosine_pause(engine)
    if adeno_pause and not hemo.compressions:
        status = "caution"
        parts.append("brief pause in radial pulse (transient AV block)")
    elif state.cardiac_arrest or (not engine.spontaneous_circulation and (not pump_flow or hemo.compressions)):
        status = "critical"
        parts.append(
            "compression pulse only (no spontaneous pulse)"
            if hemo.compressions
            else "no palpable carotid or femoral pulse"
        )
    elif nonpulsatile_support:
        parts.append("nonpulsatile mechanical flow (no palpable pulse)")
        if state.map < 55.0:
            status = "critical"
    elif state.map < 55.0 or (not pump_flow and co_ratio < 0.52):
        status = "critical"
        if irregular:
            parts.append("weak, irregularly irregular pulse")
        elif vasoplegic:
            parts.append("weak, soft central pulse")
        else:
            parts.append("weak, thready central pulse; radial barely palpable")
    elif state.map < 65.0 or (not pump_flow and (co_ratio < 0.66 or sv_ratio < 0.58)):
        status = "caution"
        if irregular:
            parts.append("diminished, irregularly irregular radial pulse")
        elif state.hr >= 145.0:
            parts.append("rapid, diminished pulse")
        elif (engine.sepsis.severity >= 0.35 or ec.state.post_cpb_vasoplegia >= 0.30) and vasoplegic:
            parts.append("bounding, easily compressible pulse")
        else:
            parts.append("diminished radial pulse")
    elif (engine.sepsis.severity >= 0.40 or ec.state.post_cpb_vasoplegia >= 0.35) and svr_ratio < 0.70:
        status = "caution" if state.map < 70.0 else "normal"
        parts.append("bounding, irregularly irregular pulse" if irregular else "bounding pulses")
    else:
        parts.append(
            "strong, irregularly irregular pulse"
            if irregular
            else "strong, regular pulses"
        )
    if engine.patient.aortic_stenosis and not state.cardiac_arrest and engine.spontaneous_circulation and not nonpulsatile_support:
        parts.append("delayed, diminished carotid upstroke (pulsus parvus et tardus)")
    tamp = engine.tamponade
    if tamp.pericardial_pressure_mmhg >= 8.0 and not state.cardiac_arrest and engine.spontaneous_circulation and not nonpulsatile_support:
        if tamp.pulsus_paradoxus_mmhg >= 12.0:
            status = _elevate(status, "critical" if tamp.pulsus_paradoxus_mmhg >= 18.0 else "caution")
            parts.append(f"pulsus paradoxus ({tamp.pulsus_paradoxus_mmhg:.0f} mmHg inspiratory SBP drop)")
        elif tamp._ppv_active and not tamp._spont_effort_active and tamp.pericardial_pressure_mmhg >= 10.0:
            status = _elevate(status, "caution")
            parts.append("narrow pulse pressure (pulsus paradoxus blunted/reversed under PPV)")
        elif pp < 28.0:
            status = _elevate(status, "caution")
            parts.append(f"narrow pulse pressure ({pp:.0f} mmHg)")

    cold_hypoperfused = (
        state.cardiac_arrest
        or (not pump_flow and not adeno_pause and (co_ratio < 0.59 or bv_ratio < 0.85))
        or svr_ratio >= 1.55
        or (state.map < 55.0 and svr_ratio >= 0.72)
    )

    # High-signal cutaneous and systemic findings first.
    anaphylaxis_skin = engine.anaphylaxis.severity >= 0.25
    if anaphylaxis_skin:
        status = _elevate(status, "critical" if engine.anaphylaxis.severity >= 0.50 else "caution")
        parts.append(
            "urticaria, facial angioedema"
            if cold_hypoperfused
            else "flushing, urticaria, facial angioedema"
        )

    harlequin_cyanosis = (
        has_regional_arterial_blood(engine)
        and (state.lower_sao2 - state.upper_sao2) >= 8.0
    )
    if harlequin_cyanosis:
        status = "critical"
        parts.append("differential cyanosis (head/right hand cyanotic, legs pink)")
    # Methemoglobin cyanosis tracks absolute MetHb >= 1.5 g/dL (not solely % in severe anemia)
    # and is reported independently of Harlequin differential cyanosis.
    hb_val = clamp_finite(state.hb_g_dl, 0.0, 30.0, 13.5)
    methb_g_dl = hb_val * max(0.0, float(state.methb_pct)) / 100.0
    methb_cyanosis = methb_g_dl >= 1.5 or (hb_val >= 10.0 and state.methb_pct >= 12.0)
    if methb_cyanosis:
        status = "critical"
        parts.append("slate-gray cyanosis; chocolate-brown arterial blood")
    raw_sao2 = effective_upper_sao2(engine)
    art_methb = clamp_finite(engine.methemoglobin.arterial_methb_fraction, 0.0, 0.95, 0.0)
    if art_methb <= 0.0:
        art_methb = clamp_finite(state.methb_pct / 100.0, 0.0, 0.95, 0.0)
    func_sao2 = clamp(raw_sao2 / max(0.05, 1.0 - art_methb), 0.0, 100.0) if art_methb > 0.0 else raw_sao2
    if not harlequin_cyanosis and not methb_cyanosis and func_sao2 < 88.0:
        status = "critical"
        parts.append("central cyanosis")

    mh_rigidity = bool(engine.malignant_hyperthermia.rigidity)
    mh_hot = engine.malignant_hyperthermia.severity >= 0.20 and state.temp_c >= 38.0
    mh_diaphoretic = engine.malignant_hyperthermia.severity >= 0.35 and state.temp_c < 38.0
    if engine.malignant_hyperthermia.severity >= 0.20 or mh_rigidity:
        status = "critical"
        if mh_hot and not cold_hypoperfused:
            parts.append("hot, diaphoretic skin")
        elif mh_diaphoretic and not cold_hypoperfused:
            parts.append("diaphoretic, hypermetabolic skin")
        if mh_rigidity:
            parts.append("generalized/masseter rigidity")

    hypothermic = state.temp_c < 35.5
    severe_hypothermic = state.temp_c < 34.0
    febrile = state.temp_c >= 38.0 and not mh_hot
    if cold_hypoperfused:
        status = _elevate(status, "caution")
        if mh_hot or mh_diaphoretic:
            parts.append("diaphoretic, mottled skin; cap refill >3 s")
        else:
            parts.append("cool, pale; cap refill >3 s")
    elif hypothermic:
        if severe_hypothermic:
            status = _elevate(status, "caution")
            parts.append("cold, vasoconstricted; sluggish cap refill (>3 s)")
        else:
            parts.append("cool skin; prolonged cap refill (2-3 s)")
    elif svr_ratio < 0.72 and not adeno_pause:
        if state.map < 55.0:
            status = _elevate(status, "caution")
            parts.append("poor perfusion" if (anaphylaxis_skin or mh_hot or mh_diaphoretic) else "warm, vasodilated; poor perfusion")
        elif pump_flow:
            if febrile:
                status = _elevate(status, "caution")
                parts.append("febrile, warm skin; cap refill <2 s")
            elif not anaphylaxis_skin and not mh_hot and not mh_diaphoretic:
                parts.append("warm; cap refill <2 s")
        elif engine.sepsis.severity >= 0.30 or ec.state.post_cpb_vasoplegia >= 0.30:
            if mh_hot or mh_diaphoretic:
                parts.append("flash cap refill (<1 s)")
            else:
                parts.append("febrile, flushed; flash cap refill (<1 s)" if febrile else "warm, flushed; flash cap refill (<1 s)")
            if febrile:
                status = _elevate(status, "caution")
        elif febrile:
            status = _elevate(status, "caution")
            parts.append("febrile, warm skin; cap refill <2 s")
        elif not anaphylaxis_skin and not mh_hot and not mh_diaphoretic:
            parts.append("warm; cap refill <2 s")
    elif febrile:
        status = _elevate(status, "caution")
        parts.append("febrile, warm skin; cap refill <2 s")
    elif not mh_hot and not mh_diaphoretic:
        parts.append("warm; cap refill <2 s")

    if engine.glucose.state.hypoglycemic_epi_ng_ml >= 0.25 and not mh_hot and not mh_diaphoretic:
        status = _elevate(status, "caution")
        parts.append("diaphoretic (sympathetic hypoglycemia response)")

    if state.shivering >= 0.20:
        parts.append("shivering")
    if state.cvp >= 14.0:
        status = _elevate(status, "caution")
        parts.append("distended neck veins")
    elif engine.patient.pulmonary_hypertension and state.cvp >= 9.0:
        parts.append("elevated JVP")

    return _make_finding(engine, "circulation", parts, status)


def _exam_cardiac(engine: SimulationEngine) -> ExamFinding:
    state = engine.state
    hemo = engine.hemo
    hemo_state = hemo.state
    ec = engine.extracorporeal
    emb = engine.embolism
    ptx = engine.pneumothorax
    rhythm = hemo_state.rhythm_type
    echo_tag = "TEE" if (state.airway_mode == AirwayType.ETT and not state.esophageal_intubation) else "TTE"
    parts: list[str] = []
    status: ExamStatus = "normal"

    base_co = max(1.0, float(hemo.base_co_l_min))
    co_ratio, svr_ratio, _, bv_ratio = _hemo_ratios(engine)

    ptx_us = ptx.pleural_pressure_mmhg >= 3.0 or (ptx.active and ptx.collapse_fraction >= 0.25)
    if ptx_us:
        status = _elevate(status, "critical" if ptx.pleural_pressure_mmhg >= 6.0 else "caution")
        parts.append("absent right lung sliding (lung US)")
    elif engine.one_lung.is_endobronchial and engine.one_lung.contralateral_ventilation_fraction < 0.35:
        status = _elevate(status, "caution")
        parts.append("absent left lung sliding with lung pulse (non-ventilated left lung, no pneumothorax)")
    elif engine.one_lung.is_intentional_olv:
        parts.append(
            f"absent {engine.one_lung.active_nonvent_lung} lung sliding with lung pulse (intentional OLV, no pneumothorax)"
        )

    tamp = engine.tamponade
    has_tamponade_echo = tamp.effusion_ml >= 40.0
    native_pulsatile_echo = (
        hemo.state.sv > 1.0
        and hemo.state.intrinsic_co > 0.2
        and rhythm not in PULSELESS_RHYTHMS
        and not hemo.state.compressions
        and not (ec.is_cpb and ec.state.aortic_cross_clamp)
    )
    if has_tamponade_echo:
        tamp_severe = (
            (native_pulsatile_echo and tamp.rv_diastolic_collapse)
            or tamp.pericardial_pressure_mmhg >= 12.0
        )
        status = _elevate(status, "critical" if tamp_severe else "caution")
        if native_pulsatile_echo and (tamp.effusion_ml >= 120.0 or tamp.pericardial_pressure_mmhg >= 8.0):
            parts.append("muffled heart sounds")
        echo_bits = [f"{tamp.effusion_grade} pericardial effusion (~{tamp.effusion_size_cm:.1f} cm)"]
        if native_pulsatile_echo:
            if tamp.ra_systolic_collapse:
                echo_bits.append("RA systolic collapse")
            if tamp.rv_diastolic_collapse:
                echo_bits.append("RV early diastolic collapse")
        if tamp.ivc_plethora and not (ec.is_cpb and ec.state.blood_flow_l_min >= 1.5):
            ivc_note = "dilated non-collapsing IVC (>2.1 cm)"
            if tamp._ppv_active and not tamp._spont_effort_active:
                ivc_note += " (non-specific under PPV)"
            echo_bits.append(ivc_note)
        if native_pulsatile_echo and tamp.pericardial_pressure_mmhg >= 10.0:
            if tamp._ppv_active and not tamp._spont_effort_active:
                echo_bits.append("respiratory Doppler inflow variation blunted/unreliable under PPV")
            else:
                echo_bits.append(
                    f"exaggerated inspiratory mitral inflow drop ({tamp.mitral_doppler_variation_pct:.0f}%) "
                    f"& tricuspid rise ({tamp.tricuspid_doppler_variation_pct:.0f}%)"
                )
        parts.append(f"{', '.join(echo_bits)} ({echo_tag})")

    prot_rxn_phys = (
        engine.coagulation.reaction_severity >= 0.25
        or engine.coagulation.state.protamine_pvr_factor >= 1.8
    )
    has_embolic_or_rv = False
    if emb.vae_obstruction >= 0.20 or emb.vae_effective_ml >= 20.0:
        status = "critical"
        has_embolic_or_rv = True
        parts.append(f"Doppler roar; RA/RV air bubbles & RV dilation ({echo_tag})")
    elif emb.vae_obstruction >= 0.05 or emb.vae_air_ml >= 3.0:
        status = _elevate(status, "caution")
        has_embolic_or_rv = True
        parts.append(f"intermittent Doppler air signals; small RA bubbles ({echo_tag})")
    cpb_drained = ec.is_cpb and (
        ec.state.cardioplegia_arrest
        or (ec.state.blood_flow_l_min >= 1.5 and ec.state.venous_clamp_open >= 0.5)
    )
    if (emb.pe_obstruction >= 0.25 or prot_rxn_phys) and not cpb_drained:
        status = "critical"
        has_embolic_or_rv = True
        note = f"acute RV dilation/hypokinesis, D-shaped LV, underfilled LV ({echo_tag})"
        if prot_rxn_phys:
            note += "; acute pulmonary hypertension"
        parts.append(note)

    def _arrest_motion_clause(suffix: str = "") -> str:
        if rhythm == RhythmType.VFIB:
            base = "fibrillatory ventricular motion; no forward ejection"
        elif rhythm == RhythmType.VTACH:
            base = "rapid ineffective ventricular motion; no forward ejection"
        elif rhythm == RhythmType.ASYSTOLE:
            base = "cardiac standstill; no forward ejection"
        else:
            base = "profound electromechanical dissociation; no forward ejection"
        return f"{base}{suffix}"

    depressed_lv = (
        state.myocardial_ischemia >= 0.25
        or hemo.coronary.ischemic_stunning >= 0.08
        or hemo.coronary.shock_stunning >= 0.16
        or hemo.coronary.injury >= 0.25
        or hemo.myocardial_hypoxia >= 0.25
        or engine.toxicity.contractility_loss >= 0.25
        or state.ionized_calcium < 0.80
        or state.ph < 7.15
        or (engine.patient.heart_failure == "hfref" and co_ratio < 0.75)
    )

    if ec.is_cpb:
        st = ec.state
        if st.cardioplegia_arrest:
            parts.append(
                "cardioplegic arrest (cross-clamp on)"
                if st.aortic_cross_clamp
                else "post-clamp washout, awaiting organized rhythm"
            )
        elif st.aortic_cross_clamp:
            parts.append("decompressed ventricles on CPB (cross-clamp on)")
        elif _is_adenosine_pause(engine):
            status = _elevate(status, "caution")
            parts.append("transient complete AV block (adenosine pause) on CPB")
        elif rhythm in PULSELESS_RHYTHMS or rhythm == RhythmType.VTACH or hemo_state.hr <= 0.0:
            status = "critical"
            parts.append(_arrest_motion_clause(f" on CPB ({echo_tag})"))
        elif st.blood_flow_l_min >= 1.5 and st.venous_clamp_open >= 0.5 and state.intrinsic_co < 0.37 * base_co:
            parts.append(f"decompressed beating ventricles on full CPB ({echo_tag})")
        else:
            if _pulse_pressure(engine) >= 25.0 and state.intrinsic_co >= 0.37 * base_co and bv_ratio >= 0.85:
                parts.append(f"de-aired, good biventricular ejection on CPB ({echo_tag})")
            else:
                status = _elevate(status, "caution")
                parts.append(f"underfilled/recovering ventricles on CPB ({echo_tag})")
    elif ec.is_va:
        if _is_adenosine_pause(engine):
            status = _elevate(status, "caution")
            parts.append("transient complete AV block (adenosine pause) on VA ECMO")
        elif rhythm in PULSELESS_RHYTHMS or (rhythm == RhythmType.VTACH and not engine.spontaneous_circulation) or hemo_state.hr <= 0.0:
            status = "critical"
            parts.append(_arrest_motion_clause(f" on VA ECMO ({echo_tag})"))
            parts.append(f"aortic valve closed; minimal native ejection, LV distension risk ({echo_tag})")
        elif _pulse_pressure(engine) < 10.0 or state.intrinsic_co < 0.3:
            status = _elevate(status, "caution")
            parts.append(f"aortic valve closed; minimal native ejection, LV distension risk ({echo_tag})")
        else:
            parts.append(f"aortic valve opening with native LV ejection on VA ECMO ({echo_tag})")
    elif _is_adenosine_pause(engine):
        status = _elevate(status, "caution")
        parts.append("transient complete AV block (adenosine pause); brief ventricular standstill")
    elif state.cardiac_arrest or not engine.spontaneous_circulation:
        status = "critical"
        parts.append(_arrest_motion_clause())
    elif rhythm == RhythmType.VTACH:
        status = _elevate(status, "critical" if state.map < 65.0 else "caution")
        parts.append("rapid ventricular rhythm; poor filling and forward output")
    elif ptx.pleural_pressure_mmhg >= 6.0:
        status = "critical"
        parts.append(
            f"compressed, underfilled ventricles with mediastinal shift ({echo_tag})"
            if ptx.pleural_pressure_mmhg >= 10.0
            else f"compressed, underfilled ventricles ({echo_tag})"
        )
    else:
        def _note_depressed_lv(clause: str) -> None:
            nonlocal status
            status = _elevate(status, "critical" if state.map < 65.0 else "caution")
            parts.append(clause)
            if state.myocardial_ischemia >= 0.25:
                parts.append("regional wall motion abnormality")
            elif hemo.coronary.ischemic_stunning >= 0.08:
                parts.append("post-ischemic hypokinesis (myocardial stunning)")

        vasoplegic_cause = (
            state.map < 65.0
            or engine.sepsis.severity >= 0.35
            or engine.anaphylaxis.severity >= 0.25
            or ec.state.post_cpb_vasoplegia >= 0.30
            or prot_rxn_phys
        )
        if bv_ratio < 0.85 and hemo._last_lap_tm < max(7.5, hemo.resting_lap_mmhg - 2.0):
            status = _elevate(status, "caution")
            cavity_clause = (
                "small end-diastolic cavity" if assisted_positive_pressure(engine) else "collapsible IVC"
            )
            if depressed_lv:
                parts.append(f"underfilled LV; {cavity_clause}")
                _note_depressed_lv("depressed LV contractility")
            else:
                parts.append(f"underfilled hyperdynamic LV; {cavity_clause}")
        elif svr_ratio < 0.72 and vasoplegic_cause:
            if depressed_lv:
                _note_depressed_lv("vasoplegia with depressed LV contractility")
            else:
                if state.map < 65.0:
                    status = _elevate(status, "caution")
                parts.append("hyperdynamic LV with vasoplegia")
        elif depressed_lv:
            _note_depressed_lv("depressed LV contractility")
        elif not has_embolic_or_rv and not (has_tamponade_echo and tamp.pericardial_pressure_mmhg >= 7.5):
            hfpef = engine.patient.heart_failure == "hfpef"
            hfref = engine.patient.heart_failure == "hfref"
            if hemo_state.paced_capture:
                if not engine.pacemaker.status.av_synchrony and rhythm in (RhythmType.SINUS, RhythmType.SINUS_BRADY):
                    rhythm_note = "regular paced rhythm (AV dissociation)"
                else:
                    rhythm_note = "regular paced rhythm"
            elif rhythm == RhythmType.AFIB:
                rhythm_note = "irregularly irregular heart sounds"
            elif rhythm == RhythmType.SVT or state.hr >= 145.0:
                if state.map < 65.0:
                    status = _elevate(status, "caution")
                rhythm_note = "rapid regular heart sounds; reduced diastolic filling"
            elif state.hr <= 45.0:
                if state.map < 65.0:
                    status = _elevate(status, "caution")
                rhythm_note = "slow regular heart sounds (bradycardia)"
            else:
                rhythm_note = "regular heart sounds"
            if hfpef:
                if hemo._last_lap_tm >= max(14.0, hemo.resting_lap_mmhg + 2.5):
                    status = _elevate(status, "caution")
                    if rhythm_note != "regular heart sounds":
                        parts.append(rhythm_note)
                    parts.append("concentric LVH, diastolic dysfunction, elevated filling pressure")
                else:
                    parts.append(f"{rhythm_note}; preserved EF with concentric LVH (HFpEF)")
            elif hfref:
                parts.append(f"{rhythm_note}; reduced EF, dilated LV with systolic dysfunction (HFrEF)")
            elif engine.pneumoperitoneum.iap_mmhg >= 12.0 and co_ratio < 0.78:
                if state.map < 65.0:
                    status = _elevate(status, "caution")
                parts.append(f"{rhythm_note}; compressed IVC, reduced venous return (elevated IAP)")
            elif rhythm == RhythmType.SVT or state.hr >= 145.0:
                parts.append(rhythm_note)
            elif engine.patient.aortic_stenosis or engine.patient.pulmonary_hypertension:
                parts.append(rhythm_note)
            else:
                parts.append(f"{rhythm_note}; normal biventricular function")
        if engine.patient.aortic_stenosis:
            parts.append(
                f"harsh crescendo-decrescendo systolic ejection murmur at RUSB; calcified restricted aortic valve, concentric LVH ({echo_tag})"
            )
            if state.map < 65.0 or state.myocardial_ischemia >= 0.15 or rhythm == RhythmType.AFIB:
                status = _elevate(status, "critical" if state.map < 58.0 or state.myocardial_ischemia >= 0.35 else "caution")
        if engine.patient.pulmonary_hypertension:
            rv_failing = hemo.rv_ischemia >= 0.20 or hemo._last_rap_tm >= 12.5 or state.map - hemo.estimated_mpap_mmhg < 20.0
            if rv_failing:
                status = _elevate(status, "critical" if hemo.rv_ischemia >= 0.45 or state.map < 58.0 else "caution")
            ph_detail = (
                "chronic PH superimposed"
                if has_embolic_or_rv
                else ("RV dilation/hypokinesis, D-shaped LV" if rv_failing else "RV hypertrophy with mild D-shaped septum")
            )
            parts.append(f"loud P2; {ph_detail}, estimated mPAP {hemo.estimated_mpap_mmhg:.0f} mmHg ({echo_tag})")

    return _make_finding(engine, "cardiac", parts, status)


def _exam_neuraxial(engine: SimulationEngine) -> ExamFinding:
    sync_inhaled_agents(engine)
    sync_pk_state(engine)
    state = engine.state
    circulating = _is_circulating(engine)
    unconscious = loss_of_response(engine)
    ga_drug_unconscious = loss_of_response(engine, include_non_drug=False, dex_sedation=False)
    nmba_paralyzed, mg_paralyzed, weak_nmb, hypermag_weak, _ = _nmb_and_mg_status(engine)

    if state.cardiac_arrest or (not circulating and not _is_adenosine_pause(engine)):
        parts = ["sensory/motor level not testable during cardiac arrest"]
        status: ExamStatus = "critical"
        ts = float(state.time)
    elif unconscious >= 0.85 and engine.neuraxial.unconsciousness < 0.50:
        if ga_drug_unconscious >= 0.50:
            parts = ["sensory/motor level not testable under general anesthesia"]
            status = "normal"
        else:
            parts = ["sensory/motor level not testable (unresponsive)"]
            status = "caution"
        ts = float(state.time)
    else:
        check = engine.neuraxial.check_level(state.time)
        engine._sync_neuraxial_state()
        ts = float(check.time)
        status = "normal"
        if check.sensory_level >= 23.0 or engine.neuraxial.respiratory_muscle_strength < 0.65:
            status = "critical"
        elif check.sensory_level >= 19.0:
            status = "caution"

        lvl = check.sensory_level
        risk_suffix = "; respiratory risk" if lvl >= 23.0 else ("; cardioaccelerator block" if lvl >= 19.0 else "")
        if nmba_paralyzed or mg_paralyzed:
            cause = "neuromuscular block" if nmba_paralyzed else "severe hypermagnesemia"
            status = _elevate(status, "critical")
            if lvl < 0.5:
                parts = [f"no sensory block; motor/Bromage untestable ({cause})"]
            elif lvl >= 27.5:
                parts = [f"total spinal ({check.sensory_label}); motor/Bromage masked by {cause}"]
            else:
                parts = [f"sensory {check.sensory_label}; motor/Bromage untestable ({cause}){risk_suffix}"]
        else:
            if lvl < 0.5:
                parts = ["no active block (Bromage 0)"]
            elif lvl >= 27.5:
                parts = [f"total spinal ({check.sensory_label}); apnea & loss of consciousness"]
            else:
                parts = [
                    f"sensory {check.sensory_label}, motor {check.motor_label} (Bromage {check.bromage}){risk_suffix}",
                ]
            if weak_nmb:
                status = _elevate(status, "caution")
                parts.append("motor exam confounded by residual NMB")
            if hypermag_weak:
                status = _elevate(status, "caution")
                parts.append("motor exam confounded by hypermagnesemia weakness")

    if engine.neuraxial.epidural_catheter:
        if engine.neuraxial.epidural_infusion_ml_hr > 0.0:
            parts.append(
                f"epidural {engine.neuraxial.epidural_infusion_ml_hr:g} mL/hr "
                f"{engine.neuraxial.epidural_infusion_conc_pct:g}% {engine.neuraxial.epidural_infusion_drug}"
            )
        else:
            parts.append("epidural catheter off")

    return _make_finding(engine, "neuraxial", parts, status, time_s=ts)


_EXAM_HANDLERS: dict[str, Callable[[SimulationEngine], ExamFinding]] = {
    "neuro": _exam_neuro,
    "chest": _exam_chest,
    "circulation": _exam_circulation,
    "cardiac": _exam_cardiac,
    "neuraxial": _exam_neuraxial,
}


def perform_patient_exam(engine: SimulationEngine, domain: str) -> ExamFinding:
    """Evaluate a bedside physical exam domain from live engine physiology."""
    handler = _EXAM_HANDLERS.get(domain.strip().lower()) if isinstance(domain, str) else None
    if handler is None:
        raise ValueError(f"Unsupported exam domain: {domain!r}")
    return handler(engine)
