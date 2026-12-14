"""Physiologically derived bedside physical exam and focused ultrasound assessments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from anasim.core.enums import RhythmType
from anasim.core.projection import (
    assisted_positive_pressure,
    central_muscle_strength,
    effective_mask_seal,
    extubation_tolerance,
    is_infraglottic_airway,
    loss_of_response,
    nmba_twitch_fraction,
    sync_inhaled_agents,
    sync_pk_state,
)
from anasim.core.state import AirwayType

if TYPE_CHECKING:
    from anasim.core.engine import SimulationEngine

ExamDomain = Literal["neuro", "chest", "circulation", "cardiac", "neuraxial"]
ExamStatus = Literal["normal", "caution", "critical"]

EXAM_DOMAINS: tuple[ExamDomain, ...] = ("neuro", "chest", "circulation", "cardiac", "neuraxial")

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


def _effective_sao2(engine: SimulationEngine) -> float:
    state = engine.state
    if engine.extracorporeal.is_arterial_support or engine.resp.has_regional_arterial_pools:
        return float(state.upper_sao2)
    return float(state.sao2)


def _pulse_pressure(engine: SimulationEngine) -> float:
    diff = engine.state.sbp - engine.state.dbp
    return max(0.0, float(diff)) if math.isfinite(diff) else 0.0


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


def _exam_neuro(engine: SimulationEngine) -> ExamFinding:
    sync_inhaled_agents(engine)
    sync_pk_state(engine)
    state = engine.state
    unconscious = loss_of_response(engine)
    extub_tol = extubation_tolerance(engine)
    motor_strength = nmba_twitch_fraction(engine) * central_muscle_strength(engine)
    paralyzed = motor_strength < 0.25
    weak_nmb = 0.25 <= motor_strength < 0.90

    parts: list[str] = []
    status: ExamStatus = "normal"

    circulating = (
        engine.spontaneous_circulation
        or (engine.extracorporeal.is_arterial_support and engine.extracorporeal.state.blood_flow_l_min >= 1.0)
    )

    if state.cardiac_arrest or not circulating:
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
        if extub_tol >= 0.65:
            parts.append("unresponsive (surgical plane); eyelash & airway reflexes absent")
        else:
            parts.append("unresponsive to voice; eyelash reflex absent, airway reflexes reactive (Stage II risk)")
            status = "caution"
        if paralyzed:
            parts.append("deep NMB (assess with TOF)")
    elif paralyzed:
        if unconscious < 0.20:
            parts.append("no motor response (masked by deep NMB; awake plane — check depth & TOF)")
        else:
            parts.append("no motor response (masked by deep NMB; light/Stage II plane — check TOF)")
        status = "critical"
    elif unconscious >= 0.20:
        parts.append("semiconscious (Stage II); sluggish to voice, gag/cough risk")
        status = "caution"
        if weak_nmb:
            parts.append("weak grip (residual NMB)")
    elif unconscious >= 0.05:
        parts.append("awake, drowsy; opens eyes & follows commands; airway reflexes intact")
        if weak_nmb:
            status = "caution"
            parts.append("weak grip/head lift (residual NMB)")
    else:
        parts.append("awake, alert; follows commands; airway reflexes intact")
        if weak_nmb:
            status = "caution"
            parts.append("weak grip/head lift (residual NMB)")

    if engine.toxicity.last_severity >= 0.15 and not state.convulsions and unconscious < 0.50:
        status = "critical"
        parts.append("perioral numbness, tinnitus, agitation")

    if engine.neuraxial.sensory_level >= 23.0 and engine.neuraxial.unconsciousness < 0.50:
        status = _elevate(status, "critical" if engine.neuraxial.sensory_level >= 26.0 else "caution")
        parts.append("weak voice & hand grip (cervical block)")

    if engine.cerebral.dysfunction >= 0.45:
        status = "critical"
        parts.append("pupils dilated, sluggish")
    elif state.opioid_ce >= 1.2 and not state.cardiac_arrest:
        parts.append("pinpoint pupils")

    return ExamFinding(
        time=float(state.time),
        domain="neuro",
        title=EXAM_TITLES["neuro"],
        summary=_join_clauses(parts),
        status=status,
    )


def _exam_chest(engine: SimulationEngine) -> ExamFinding:
    state = engine.state
    infraglottic = is_infraglottic_airway(engine)
    assisted = assisted_positive_pressure(engine)
    spont = not engine.resp.state.apnea and math.isfinite(engine.resp.state.rr) and engine.resp.state.rr > 2.0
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
        parts.append(
            "absent breath sounds; epigastric gurgling"
            if assisted
            else "apneic; no rise or breath sounds"
        )
    elif ptx_tension:
        status = "critical"
        parts.append("absent right breath sounds; asymmetric rise, right hyperresonance")
        if ptx.pleural_pressure_mmhg >= 10.0:
            parts.append("distended neck veins")
    elif state.laryngospasm >= 0.20 and not infraglottic:
        status = "critical"
        parts.append(
            "silent chest; suprasternal retraction (complete laryngospasm)"
            if state.laryngospasm >= 0.65
            else "inspiratory stridor; paradoxical effort (partial laryngospasm)"
        )
    elif state.bronchospasm >= 0.20:
        if state.bronchospasm >= 0.55:
            status = "critical"
            parts.append("severe bilateral expiratory wheezing; tight air entry")
        else:
            status = "caution"
            parts.append("bilateral expiratory wheezing; prolonged expiration")
    elif not any_vent:
        if engine.extracorporeal.is_cpb:
            parts.append("no rise (ventilation paused on CPB)")
        else:
            status = "critical"
            parts.append("apneic; no rise or breath sounds")
    elif ptx_mild:
        status = "caution"
        parts.append(
            "diminished right breath sounds (improving post-decompression)"
            if ptx.decompressed
            else "diminished right breath sounds; reduced right expansion"
        )
    elif state.airway_obstruction >= 0.30 and not infraglottic:
        status = "caution"
        parts.append(
            "obstructed upper airway; reduced air entry"
            if assisted and not spont
            else "snoring, obstructed upper airway"
        )
    elif assisted and state.airway_mode == AirwayType.MASK and effective_mask_seal(engine) < 0.50:
        status = "caution"
        parts.append("audible mask leak; poor rise")
    elif diffuse_crackles:
        status = "caution"
        crackles_noted = True
        parts.append("diffuse wet crackles bilaterally; equal rise")
    elif basilar_crackles:
        status = "caution"
        crackles_noted = True
        parts.append("bibasilar crackles; symmetric rise")
    else:
        parts.append(
            "clear, symmetric breath sounds"
            if neuraxial_weak_resp
            else "clear, symmetric breath sounds; equal rise"
        )

    if state.opioid_rigidity >= 0.25:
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

    motor_strength = nmba_twitch_fraction(engine) * central_muscle_strength(engine)
    if state.airway_mode in (AirwayType.ETT, AirwayType.FONA) and loss_of_response(engine) < 0.35 and motor_strength >= 0.60:
        parts.append(
            "bucking/coughing on ETT"
            if state.airway_mode == AirwayType.ETT
            else "bucking/coughing on surgical airway"
        )

    if state.airway_mode in (AirwayType.ETT, AirwayType.FONA) and not state.esophageal_intubation and assisted and status == "normal":
        parts.append("no epigastric sounds")

    return ExamFinding(
        time=float(state.time),
        domain="chest",
        title=EXAM_TITLES["chest"],
        summary=_join_clauses(parts),
        status=status,
    )


def _exam_circulation(engine: SimulationEngine) -> ExamFinding:
    state = engine.state
    ec = engine.extracorporeal
    parts: list[str] = []
    status: ExamStatus = "normal"

    pp = _pulse_pressure(engine)
    pump_flow = ec.is_arterial_support and ec.state.blood_flow_l_min >= 1.0
    nonpulsatile_support = pump_flow and pp < 12.0
    irregular = engine.hemo.rhythm_type == RhythmType.AFIB
    vasoplegic = (not pump_flow) and state.svr < 12.0 and state.co >= 3.8

    if state.cardiac_arrest or (not engine.spontaneous_circulation and not pump_flow):
        status = "critical"
        parts.append(
            "compression pulse only (no spontaneous pulse)"
            if engine.hemo.compressions
            else "no palpable carotid or femoral pulse"
        )
    elif nonpulsatile_support:
        parts.append("nonpulsatile mechanical flow (no palpable pulse)")
        if state.map < 55.0:
            status = "critical"
    elif state.map < 55.0 or (not pump_flow and state.co < 2.8):
        status = "critical"
        if irregular:
            parts.append("weak, irregularly irregular pulse")
        elif vasoplegic:
            parts.append("weak, soft central pulse")
        else:
            parts.append("weak, thready central pulse; radial barely palpable")
    elif state.map < 65.0 or (not pump_flow and (state.co < 3.6 or state.sv < 45.0)):
        status = "caution"
        if irregular:
            parts.append("diminished, irregularly irregular radial pulse")
        elif state.hr >= 145.0:
            parts.append("rapid, diminished pulse")
        elif engine.sepsis.severity >= 0.35 and vasoplegic:
            parts.append("bounding, easily compressible pulse")
        else:
            parts.append("diminished radial pulse")
    elif engine.sepsis.severity >= 0.40 and state.svr < 11.5:
        status = "caution" if state.map < 70.0 else "normal"
        parts.append("bounding, irregularly irregular pulse" if irregular else "bounding pulses")
    else:
        parts.append(
            "strong, irregularly irregular pulse"
            if irregular
            else "strong, regular pulses"
        )

    # High-signal cutaneous and systemic findings first.
    anaphylaxis_skin = engine.anaphylaxis.severity >= 0.25
    if anaphylaxis_skin:
        status = _elevate(status, "critical" if engine.anaphylaxis.severity >= 0.50 else "caution")
        parts.append("flushing, urticaria, facial angioedema")

    if (ec.is_arterial_support or engine.resp.has_regional_arterial_pools) and (state.lower_sao2 - state.upper_sao2) >= 8.0:
        status = "critical"
        parts.append("differential cyanosis (head/right hand cyanotic, legs pink)")
    elif state.methb_pct >= 10.0:
        status = "critical"
        parts.append("slate-gray cyanosis; chocolate-brown arterial blood")
    elif _effective_sao2(engine) < 88.0:
        status = "critical"
        parts.append("central cyanosis")

    mh_hot = engine.malignant_hyperthermia.severity >= 0.20 and (
        state.temp_c >= 38.0 or engine.malignant_hyperthermia.severity >= 0.35
    )
    if engine.malignant_hyperthermia.severity >= 0.20 or state.muscle_rigidity:
        status = "critical"
        if mh_hot:
            parts.append("hot, diaphoretic skin")
        if state.muscle_rigidity:
            parts.append("generalized/masseter rigidity")

    bv_ratio = state.blood_volume / max(1.0, engine.hemo.blood_volume_0)
    cold_hypoperfused = (
        state.cardiac_arrest
        or (not pump_flow and state.co < 3.2)
        or state.svr >= 26.0
        or bv_ratio < 0.85
        or (state.map < 55.0 and state.svr >= 12.0)
    )
    if cold_hypoperfused:
        status = _elevate(status, "caution")
        parts.append("cool, pale; cap refill >3 s")
    elif state.svr < 12.0 and not pump_flow:
        if state.map < 55.0:
            parts.append("poor perfusion" if anaphylaxis_skin else "warm, vasodilated; poor perfusion")
        elif engine.sepsis.severity >= 0.30:
            parts.append("warm, flushed; flash cap refill (<1 s)")
        elif not anaphylaxis_skin and not mh_hot:
            parts.append("warm; cap refill <2 s")
    elif not mh_hot:
        parts.append("warm; cap refill <2 s")

    if state.shivering >= 0.20:
        parts.append("shivering")
    if state.cvp >= 14.0:
        status = _elevate(status, "caution")
        parts.append("distended neck veins")

    return ExamFinding(
        time=float(state.time),
        domain="circulation",
        title=EXAM_TITLES["circulation"],
        summary=_join_clauses(parts),
        status=status,
    )


def _exam_cardiac(engine: SimulationEngine) -> ExamFinding:
    state = engine.state
    ec = engine.extracorporeal
    emb = engine.embolism
    ptx = engine.pneumothorax
    rhythm = engine.hemo.rhythm_type
    echo_tag = "TEE" if state.airway_mode == AirwayType.ETT else "TTE"
    parts: list[str] = []
    status: ExamStatus = "normal"

    ptx_us = ptx.pleural_pressure_mmhg >= 3.0 or (ptx.active and ptx.collapse_fraction >= 0.25)
    if ptx_us:
        status = _elevate(status, "critical" if ptx.pleural_pressure_mmhg >= 6.0 else "caution")
        parts.append("absent right lung sliding (lung US)")

    if emb.vae_obstruction >= 0.20 or emb.vae_effective_ml >= 20.0:
        status = "critical"
        parts.append(f"Doppler roar; RA/RV air bubbles & RV dilation ({echo_tag})")
    elif emb.vae_obstruction >= 0.05 or emb.vae_air_ml >= 3.0:
        status = _elevate(status, "caution")
        parts.append(f"intermittent Doppler air signals; small RA bubbles ({echo_tag})")
    elif emb.pe_obstruction >= 0.25 or state.protamine_reaction:
        status = "critical"
        note = f"acute RV dilation/hypokinesis, D-shaped LV, underfilled LV ({echo_tag})"
        if state.protamine_reaction:
            note += "; acute pulmonary hypertension"
        parts.append(note)
    elif ec.is_cpb:
        st = ec.state
        if st.cardioplegia_arrest:
            parts.append(
                "cardioplegic arrest (cross-clamp on)"
                if st.aortic_cross_clamp
                else "post-clamp washout, awaiting organized rhythm"
            )
        elif st.aortic_cross_clamp:
            parts.append("decompressed ventricles on CPB (cross-clamp on)")
        else:
            if _pulse_pressure(engine) >= 25.0 and state.intrinsic_co >= 2.0:
                parts.append(f"de-aired, good biventricular ejection on CPB ({echo_tag})")
            else:
                status = _elevate(status, "caution")
                parts.append(f"underfilled/recovering ventricles on CPB ({echo_tag})")
    elif ec.is_va:
        if _pulse_pressure(engine) < 10.0:
            status = _elevate(status, "caution")
            parts.append(f"aortic valve closed; minimal native ejection, LV distension risk ({echo_tag})")
        else:
            parts.append(f"aortic valve opening with native LV ejection on VA ECMO ({echo_tag})")
    elif state.cardiac_arrest or not engine.spontaneous_circulation:
        status = "critical"
        if rhythm == RhythmType.VFIB:
            parts.append("fibrillatory ventricular motion; no forward ejection")
        elif rhythm == RhythmType.VTACH:
            parts.append("rapid ineffective ventricular motion; no forward ejection")
        elif rhythm == RhythmType.ASYSTOLE:
            parts.append("cardiac standstill; no forward ejection")
        else:
            parts.append("profound electromechanical dissociation; no forward ejection")
    elif rhythm == RhythmType.VTACH:
        status = _elevate(status, "critical" if state.map < 65.0 else "caution")
        parts.append("rapid ventricular rhythm; poor filling and forward output")
    else:
        bv_ratio = state.blood_volume / max(1.0, engine.hemo.blood_volume_0)
        if bv_ratio < 0.85 and state.lap < 7.5:
            status = _elevate(status, "caution")
            parts.append(
                "underfilled hyperdynamic LV; small end-diastolic cavity"
                if assisted_positive_pressure(engine)
                else "underfilled hyperdynamic LV; collapsible IVC"
            )
        elif engine.sepsis.severity >= 0.35 and state.svr < 12.0:
            if state.map < 65.0:
                status = _elevate(status, "caution")
            parts.append("hyperdynamic LV with vasoplegia")
        elif state.myocardial_ischemia >= 0.25 or engine.toxicity.contractility_loss >= 0.25 or (
            engine.patient.heart_failure == "hfref" and state.co < 3.5
        ):
            status = _elevate(status, "critical" if state.map < 65.0 else "caution")
            parts.append("depressed LV contractility")
            if state.myocardial_ischemia >= 0.25:
                parts.append("regional wall motion abnormality")
        elif rhythm == RhythmType.AFIB:
            parts.append("irregularly irregular heart sounds; normal biventricular function")
        elif rhythm == RhythmType.SVT or state.hr >= 145.0:
            if state.map < 65.0:
                status = _elevate(status, "caution")
            parts.append("rapid regular heart sounds; reduced diastolic filling")
        elif state.hr <= 45.0:
            if state.map < 65.0:
                status = _elevate(status, "caution")
            parts.append("slow regular heart sounds (bradycardia); normal biventricular function")
        else:
            parts.append("regular heart sounds; normal biventricular function")
            if engine.patient.heart_failure == "hfpef" and state.lap >= 14.0:
                status = _elevate(status, "caution")
                parts.append("concentric LVH, elevated filling pressure")

    return ExamFinding(
        time=float(state.time),
        domain="cardiac",
        title=EXAM_TITLES["cardiac"],
        summary=_join_clauses(parts),
        status=status,
    )


def _exam_neuraxial(engine: SimulationEngine) -> ExamFinding:
    sync_inhaled_agents(engine)
    sync_pk_state(engine)
    if loss_of_response(engine) >= 0.85 and engine.neuraxial.unconsciousness < 0.50:
        parts = ["sensory/motor level not testable under general anesthesia"]
        status: ExamStatus = "normal"
        ts = float(engine.state.time)
    else:
        check = engine.neuraxial.check_level(engine.state.time)
        engine._sync_neuraxial_state()
        ts = float(check.time)
        status = "normal"
        if check.sensory_level >= 23.0 or engine.neuraxial.respiratory_muscle_strength < 0.65:
            status = "critical"
        elif check.sensory_level >= 19.0:
            status = "caution"

        if check.sensory_level < 0.5:
            parts = ["no active block (Bromage 0)"]
        elif check.sensory_level >= 27.5:
            parts = [f"total spinal ({check.sensory_label}); apnea & loss of consciousness"]
        elif check.sensory_level >= 23.0:
            parts = [f"sensory {check.sensory_label}, motor {check.motor_label} (Bromage {check.bromage}); respiratory risk"]
        elif check.sensory_level >= 19.0:
            parts = [f"sensory {check.sensory_label}, motor {check.motor_label} (Bromage {check.bromage}); cardioaccelerator block"]
        else:
            parts = [f"sensory {check.sensory_label}, motor {check.motor_label} (Bromage {check.bromage})"]

    if engine.neuraxial.epidural_catheter:
        if engine.neuraxial.epidural_infusion_ml_hr > 0.0:
            parts.append(
                f"epidural {engine.neuraxial.epidural_infusion_ml_hr:g} mL/hr "
                f"{engine.neuraxial.epidural_infusion_conc_pct:g}% {engine.neuraxial.epidural_infusion_drug}"
            )
        else:
            parts.append("epidural catheter off")

    return ExamFinding(
        time=ts,
        domain="neuraxial",
        title=EXAM_TITLES["neuraxial"],
        summary=_join_clauses(parts),
        status=status,
    )


def perform_patient_exam(engine: SimulationEngine, domain: str) -> ExamFinding:
    """Evaluate a bedside physical exam domain from live engine physiology."""
    key = domain.strip().lower() if isinstance(domain, str) else ""
    if key == "neuro":
        return _exam_neuro(engine)
    if key == "chest":
        return _exam_chest(engine)
    if key == "circulation":
        return _exam_circulation(engine)
    if key == "cardiac":
        return _exam_cardiac(engine)
    if key == "neuraxial":
        return _exam_neuraxial(engine)
    raise ValueError(f"Unsupported exam domain: {domain!r}")
