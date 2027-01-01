"""Hazard checks for learner actions, including blocked unsafe actions and non-blocking clinical safety advisories."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anasim.core.action_log import (
    ACTION_DRUG_BOLUS,
    ACTION_INFUSION_RATE,
    ACTION_SHOCK,
)
from anasim.core.drug_registry import DRUGS_BY_KEY, resolve_bolus_drug
from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.core.runtime import is_perfusing
from anasim.core.state import AirwayType
from anasim.monitors.neuromuscular import DETECTION_THRESHOLD
from anasim.patient.pd import hypnotic_equivalent
from anasim.patient.pd.anesthesia import (
    PROPOFOL_LOC_TRANSFER,
    hypothermia_narcosis_fraction,
)
from anasim.patient.pd.nmba import (
    magnesium_muscle_strength,
    succinylcholine_twitch_fraction,
)
from anasim.physiology.methemoglobin import methylene_blue_propofol_ec50_scale

from .projection import (
    FLUMAZENIL_KB_NG_ML,
    FLUMAZENIL_REMIMAZOLAM_KB_NG_ML,
    NALOXONE_KB_NG_ML,
    _combine_coma_tolerance,
    airway_reflex_tolerance,
    cardiovascular_hypnotic_ce,
    cardiovascular_propofol_ce,
    central_muscle_strength,
    effective_upper_sao2,
    extubation_tolerance,
    is_arterial_mechanical_perfusing,
    loss_of_response,
    naloxone_dose_ratio,
    nmba_twitch_fraction,
    regional_arterial_gases,
    stimulus_tolerance,
    sync_inhaled_agents,
    sync_pk_state,
)

if TYPE_CHECKING:
    import numpy as np

    from .engine import SimulationEngine


@dataclass(frozen=True, slots=True)
class ActionFeedback:
    code: str
    message: str
    blocked: bool = False
    items: tuple[ActionFeedback, ...] = ()
    score_safety: bool = True

    def all_items(self) -> tuple[ActionFeedback, ...]:
        """Return every distinct feedback item represented by this result."""
        return self.items if self.items else (self,)


def combine_feedback(*feedbacks: ActionFeedback | None) -> ActionFeedback | None:
    """Combine one or more ActionFeedback results without dropping concurrent warnings."""
    flat: list[ActionFeedback] = []
    seen_codes: set[str] = set()
    for fb in feedbacks:
        if fb is None:
            continue
        for item in fb.all_items():
            if item.code in seen_codes:
                continue
            seen_codes.add(item.code)
            flat.append(ActionFeedback(
                item.code, item.message, blocked=item.blocked, score_safety=item.score_safety,
            ))
    if not flat:
        return None
    if any(item.blocked for item in flat):
        flat = [item for item in flat if item.blocked]
    if len(flat) == 1:
        return flat[0]
    return ActionFeedback(
        flat[0].code,
        " ".join(item.message for item in flat),
        blocked=any(item.blocked for item in flat),
        items=tuple(flat),
        score_safety=any(item.score_safety for item in flat),
    )


def _normalize_drug_key(key: str) -> str:
    """Resolve user/clinical drug aliases to canonical registry keys while preserving non-registry labels."""
    if not isinstance(key, str):
        return key
    if key in DRUGS_BY_KEY:
        return key
    norm = key.strip().lower()
    if norm in DRUGS_BY_KEY:
        return norm
    try:
        return resolve_bolus_drug(norm).key
    except ValueError:
        return norm


def last_dosing_weight_kg(engine: SimulationEngine) -> float:
    """ASRA LAST weight basis: actual body weight when non-obese, lean-scaled weight when BMI > 30."""
    w = float(engine.patient.weight)
    if engine.patient.bmi > 30.0:
        w = min(w, float(engine.toxicity.weight))
    return max(1.0, w)


def is_large_propofol_in_last(
    engine: SimulationEngine,
    *,
    bolus_mg: float | None = None,
    rate_mcg_kg_min: float | None = None,
    target_ug_ml: float | None = None,
) -> bool:
    """Return whether a propofol dose exceeds conservative cardiovascular limits during LAST."""
    weight = last_dosing_weight_kg(engine)
    c50 = max(0.5, float(engine.bis.c50))
    if bolus_mg is not None and not math.isnan(bolus_mg) and bolus_mg >= 0.70 * weight - 1e-9:
        return True
    if rate_mcg_kg_min is not None and not math.isnan(rate_mcg_kg_min) and rate_mcg_kg_min >= 75.0 - 1e-9:
        return True
    if target_ug_ml is not None and not math.isnan(target_ug_ml) and target_ug_ml >= 0.60 * c50 - 1e-9:
        return True
    return False


def _responsiveness(engine: SimulationEngine) -> tuple[float, float]:
    # Commands can arrive while paused or immediately after another drug action.
    sync_pk_state(engine)
    sync_inhaled_agents(engine)
    return loss_of_response(engine, dex_sedation=False), stimulus_tolerance(engine)


def _is_adenosine_pause_active(engine: SimulationEngine) -> bool:
    hemo = engine.hemo
    return (
        not engine.state.cardiac_arrest
        and hemo.adenosine_av_block >= hemo.config.adenosine_pause_threshold
        and hemo.rhythm_type not in PULSELESS_RHYTHMS
        and hemo.rhythm_type is not RhythmType.VTACH
        and not hemo._electrically_silent
        and not hemo._cardioplegia_arrest
    )


def _in_arrest(engine: SimulationEngine) -> bool:
    if is_arterial_mechanical_perfusing(engine):
        return False
    if _is_adenosine_pause_active(engine):
        return False
    hemo = engine.hemo.state
    return (
        engine.state.cardiac_arrest
        or hemo.rhythm_type in PULSELESS_RHYTHMS
        or not is_perfusing(engine, hemo)
    )


def _drug_responsiveness(engine: SimulationEngine) -> tuple[float, float]:
    """Return drug-only GA (loss_of_response, stimulus_tolerance), excluding non-drug coma and rousable dexmedetomidine sedation."""
    sync_pk_state(engine)
    sync_inhaled_agents(engine)
    return (
        loss_of_response(engine, dex_sedation=False, include_non_drug=False),
        stimulus_tolerance(engine, include_non_drug=False),
    )


def _deep_non_drug_coma(engine: SimulationEngine) -> bool:
    return (
        engine.cerebral.unresponsiveness >= 0.8
        or engine.toxicity.unresponsiveness >= 0.8
        or engine.neuraxial.unconsciousness >= 0.8
        or hypothermia_narcosis_fraction(engine.state.temp_c) >= 0.8
    )


def _has_sustained_hypnosis(engine: SimulationEngine, unconscious: float, tolerance: float) -> bool:
    s = engine.state
    ce_floor = 0.55 * max(0.5, float(engine.bis.c50))
    return _in_arrest(engine) or _deep_non_drug_coma(engine) or (
        unconscious >= 0.1
        and (
            cardiovascular_hypnotic_ce(engine) >= ce_floor
            or s.mac >= 1.5
            or (s.mac >= 0.85 and tolerance >= 0.25)
            or s.ketamine_ce >= 0.8
        )
    )


def _airway_responsiveness(engine: SimulationEngine) -> tuple[float, float, float]:
    """Sync PK/volatiles once and return (unconscious, drug_unconscious, drug_tolerance)."""
    sync_pk_state(engine)
    sync_inhaled_agents(engine)
    drug_unconscious = loss_of_response(engine, dex_sedation=False, include_non_drug=False)
    unconscious = _combine_coma_tolerance(engine, drug_unconscious)
    drug_tolerance = stimulus_tolerance(engine, include_non_drug=False)
    return unconscious, drug_unconscious, drug_tolerance


def check_intubation(engine: SimulationEngine) -> ActionFeedback | None:
    if engine.hemo.position == "prone":
        return ActionFeedback(
            "prone_airway_blocked",
            "Tracheal intubation cannot be performed in the prone position; turn supine or place a supraglottic airway as a bridge.",
            blocked=True,
        )
    unconscious, drug_unconscious, drug_tolerance = _airway_responsiveness(engine)
    strength = central_muscle_strength(engine)
    in_arrest = _in_arrest(engine)
    if engine.laryngospasm_severity >= 0.5 and strength > 0.5:
        return ActionFeedback(
            "laryngospasm_blocked",
            "Severe laryngospasm closes the vocal cords; tube not placed.",
            blocked=True,
        )
    if engine.opioid_toxicity.glottic_obstruction >= 0.5 and strength > 0.5:
        return ActionFeedback(
            "opioid_rigidity_blocked",
            "Opioid-induced glottic and jaw rigidity prevents intubation; give a neuromuscular blocker or naloxone.",
            blocked=True,
        )
    sustained_hypnosis = _has_sustained_hypnosis(engine, drug_unconscious, drug_tolerance)
    if not sustained_hypnosis and (drug_unconscious < 0.1 or drug_tolerance < 0.1) and strength > 0.5:
        return ActionFeedback(
            "awake_intubation",
            "Patient gags and resists; tube not placed.",
            blocked=True,
        )
    if not in_arrest and not _deep_non_drug_coma(engine) and strength > 0.5:
        ce_floor = 0.55 * max(0.5, float(engine.bis.c50))
        airway_tol = airway_reflex_tolerance(engine, include_non_drug=False)
        has_airway_suppression = (
            cardiovascular_propofol_ce(engine) >= ce_floor
            or engine.state.mac_sevo >= 1.5
            or airway_tol >= 0.15
        )
        if not has_airway_suppression:
            return ActionFeedback(
                "airway_reflexes_intact",
                "Vocal cords remain reactive without muscle relaxation or airway-reflex suppression; give a neuromuscular blocker or deepen anesthesia.",
                blocked=True,
            )
    if not in_arrest and unconscious < 0.5 and strength <= 0.5:
        return ActionFeedback(
            "intubation_awareness",
            "Tube placed without adequate hypnosis.",
        )
    return None


def check_sga_placement(engine: SimulationEngine) -> ActionFeedback | None:
    """Check responsiveness before placing a supraglottic airway."""
    unconscious, drug_unconscious, drug_tolerance = _airway_responsiveness(engine)
    strength = central_muscle_strength(engine)
    in_arrest = _in_arrest(engine)
    if engine.opioid_toxicity.glottic_obstruction >= 0.5 and strength > 0.5:
        return ActionFeedback(
            "opioid_rigidity_blocked",
            "Opioid-induced glottic and jaw rigidity prevents supraglottic airway placement; give a neuromuscular blocker or naloxone.",
            blocked=True,
        )
    sustained_hypnosis = _has_sustained_hypnosis(engine, drug_unconscious, drug_tolerance)
    if not sustained_hypnosis and (drug_unconscious < 0.1 or drug_tolerance < 0.1) and strength > 0.5:
        return ActionFeedback(
            "awake_sga",
            "Patient gags and resists; SGA not placed.",
            blocked=True,
        )
    if not in_arrest and unconscious < 0.5 and strength <= 0.5:
        return ActionFeedback(
            "intubation_awareness",
            "SGA placed without adequate hypnosis.",
        )
    return None


def check_oral_airway(engine: SimulationEngine) -> ActionFeedback | None:
    """Block oropharyngeal airway placement in an awake reactive patient."""
    drug_unconscious, _ = _drug_responsiveness(engine)
    strength = central_muscle_strength(engine)
    if (
        not _in_arrest(engine)
        and not _deep_non_drug_coma(engine)
        and drug_unconscious < 0.15
        and strength > 0.5
    ):
        return ActionFeedback(
            "awake_opa",
            "Patient gags; oral airway requires unconsciousness.",
            blocked=True,
        )
    return None


def check_fona(engine: SimulationEngine) -> ActionFeedback | None:
    """Check responsiveness and clinical indication before emergency cricothyrotomy (eFONA)."""
    if engine.hemo.position == "prone":
        return ActionFeedback(
            "prone_airway_blocked",
            "Emergency anterior neck access (eFONA) cannot be performed in the prone position; turn supine first.",
            blocked=True,
        )
    unconscious, drug_unconscious, drug_tolerance = _airway_responsiveness(engine)
    strength = central_muscle_strength(engine)
    in_arrest = _in_arrest(engine)
    sustained_hypnosis = _has_sustained_hypnosis(engine, drug_unconscious, drug_tolerance)
    crisis = engine.airway_crisis
    sao2_eff = effective_upper_sao2(engine)
    is_emergency = not (
        crisis.difficult_profile == "none"
        and crisis.trauma_obstruction < 0.05
        and not crisis.esophageal_intubation
        and engine.state.airway_obstruction < 0.40
        and engine.laryngospasm_severity < 0.50
        and engine.opioid_toxicity.glottic_obstruction < 0.50
        and sao2_eff >= 90.0
    )
    awake_resisting = (
        not sustained_hypnosis
        and (drug_unconscious < 0.1 or drug_tolerance < 0.1)
        and strength > 0.5
    )
    if not is_emergency and awake_resisting:
        return ActionFeedback(
            "awake_fona",
            "Patient is awake and resists; emergency surgical airway not performed.",
            blocked=True,
        )
    warnings: list[ActionFeedback] = []
    if not in_arrest and unconscious < 0.5:
        warnings.append(ActionFeedback(
            "fona_awareness",
            "Emergency surgical airway performed without adequate hypnosis.",
        ))
    if not is_emergency:
        warnings.append(ActionFeedback(
            "unnecessary_fona",
            "Emergency surgical airway performed without a difficult, obstructed, or failing airway.",
        ))
    return combine_feedback(*warnings)


def developing_neuromuscular_block(engine: SimulationEngine) -> bool:
    """Return whether an active NMBA infusion or un-equilibrated plasma bolus is driving block onset."""
    if engine.infusion_rates.get("roc", 0.0) > 1e-9:
        return True
    roc_model = engine._pk_roc
    roc_pk = roc_model.state
    nmj = engine.tof_pd
    if roc_pk.c1 > max(roc_pk.ce, nmj.ce_t1):
        proj_roc_ce = _projected_peak_ce(roc_model)
        if (
            nmj.twitch_block(proj_roc_ce, nmj.nmj_mac_sevo, nmj.nmj_mac_n2o) > 0.10
            or nmj.compute_tof_from_ce(proj_roc_ce, nmj.nmj_mac_sevo, nmj.nmj_mac_n2o) < 90.0
        ):
            return True
    sux_model = engine._pk_succinylcholine
    sux_pk = sux_model.state
    if max(sux_pk.c1, sux_pk.ce_transit) > max(sux_pk.ce, engine.state.succinylcholine_ce):
        proj_sux_ce = _projected_peak_ce(sux_model)
        if succinylcholine_twitch_fraction(proj_sux_ce) < 0.90:
            return True
    return False


def check_airway_removal(engine: SimulationEngine) -> ActionFeedback | None:
    # Removing an esophageal tube is always appropriate and never penalized.
    if engine.airway_crisis.esophageal_intubation:
        return None
    if engine.state.airway_mode == AirwayType.FONA:
        return ActionFeedback(
            "fona_removal_blocked",
            "Emergency surgical airway (eFONA) cannot be removed or replaced intraoperatively; maintain tube patency and await formal surgical conversion.",
            blocked=True,
        )
    # Recompute TOF and T1 from the PD model; a paused command can follow a dose.
    sync_inhaled_agents(engine)
    sync_pk_state(engine)
    unconscious = loss_of_response(engine, dex_sedation=False)
    extub_tol = extubation_tolerance(engine)
    reasons = []
    if engine.resp.state.apnea:
        reasons.append("the patient is apneic")
    mg_strength = magnesium_muscle_strength(engine.hemo.effective_magnesium)
    if (
        min(engine.state.tof, 100.0 * nmba_twitch_fraction(engine), 100.0 * mg_strength) < 90.0
        or developing_neuromuscular_block(engine)
    ):
        reasons.append("neuromuscular recovery is incomplete")
    if unconscious >= 0.20 and extub_tol < 0.65:
        reasons.append("airway reflexes are reactive (Stage II)")
    warnings: list[ActionFeedback] = []
    if reasons:
        device = "SGA" if engine.state.airway_mode == AirwayType.SGA else "Tube"
        warnings.append(ActionFeedback(
            "unsafe_airway_removal",
            f"{device} removed while {' and '.join(reasons)}. "
            "Support ventilation.",
        ))
    if engine.hemo.position == "prone" and engine.state.airway_mode in (AirwayType.ETT, AirwayType.SGA):
        warnings.append(ActionFeedback(
            "prone_extubation_warning",
            "Airway removed while prone; return supine before extubation whenever possible so airway rescue remains accessible.",
        ))
    return combine_feedback(*warnings)


def check_position_change(engine: SimulationEngine, position: str) -> ActionFeedback | None:
    """Block moving to sitting during active CPR and warn if positioning prone without a secured airway."""
    if position == "sitting" and engine.hemo.compressions:
        return ActionFeedback(
            "sitting_cpr_blocked",
            "Cannot move the patient into the sitting position while chest compressions are in progress; keep the patient supine during CPR.",
            blocked=True,
        )
    if position == "prone" and (
        engine.state.airway_mode not in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA)
        or engine.airway_crisis.esophageal_intubation
    ):
        return ActionFeedback(
            "prone_unsecured_airway",
            "Turning a patient prone without a secured airway risks loss of airway access; secure the airway supine before turning prone.",
        )
    return None


def check_compressions(engine: SimulationEngine, active: bool) -> ActionFeedback | None:
    """Block CPR while sitting and warn when starting chest compressions on a perfusing patient."""
    if not active:
        return None
    if engine.hemo.position == "sitting":
        return ActionFeedback(
            "sitting_cpr_blocked",
            "Effective chest compressions cannot be performed in the sitting position; lay the patient supine first.",
            blocked=True,
        )
    if not _in_arrest(engine) and not engine.hemo.compressions:
        return ActionFeedback(
            "cpr_on_perfusing_patient",
            "Chest compressions started on a patient with spontaneous perfusing circulation; confirm pulselessness before starting CPR.",
        )
    return None


def check_pacing(
    engine: SimulationEngine,
    *,
    mode: str | None = None,
    route: str | None = None,
    rate_bpm: float | None = None,
    output_ma: float | None = None,
) -> ActionFeedback | None:
    """Warn on unsafe temporary pacing modes or awake transcutaneous capture."""
    pacer = engine.pacemaker
    eff_mode = (pacer.mode if mode is None else str(mode)).strip().lower()
    eff_route = (pacer.route if route is None else str(route)).strip().lower()
    eff_rate = pacer.rate_bpm if rate_bpm is None else float(rate_bpm)
    eff_output = pacer.output_ma if output_ma is None else float(output_ma)
    if eff_mode == "off" or not math.isfinite(eff_output) or eff_output <= 0.0:
        return None
    hemo_state = engine.hemo.state
    rhythm_now = hemo_state.rhythm_type
    warnings: list[ActionFeedback] = []
    if rhythm_now == RhythmType.VFIB:
        warnings.append(ActionFeedback(
            "pacing_in_vfib",
            "Temporary pacing cannot capture ventricular fibrillation; prioritize immediate defibrillation and CPR.",
        ))
    if not _in_arrest(engine):
        demand_inhibited = (
            eff_mode == "vvi"
            and rhythm_now not in PULSELESS_RHYTHMS
            and math.isfinite(eff_rate)
            and engine.hemo.intrinsic_rhythm_hr() >= eff_rate
        )
        if eff_route == "transcutaneous" and eff_output >= 20.0 and not demand_inhibited:
            unconscious, _ = _responsiveness(engine)
            if unconscious < 0.5:
                warnings.append(ActionFeedback(
                    "awake_transcutaneous_pacing",
                    "Transcutaneous pacing is painful in a responsive patient; provide analgesia and sedation unless emergent.",
                ))
        if eff_mode in ("voo", "doo") and rhythm_now in (
            RhythmType.SINUS, RhythmType.SINUS_BRADY, RhythmType.SVT, RhythmType.AFIB,
        ):
            warnings.append(ActionFeedback(
                "async_pacing_competing",
                "Asynchronous pacing (VOO/DOO) competes with organized intrinsic beats and carries R-on-T ventricular fibrillation risk; prefer demand pacing (VVI/DDD).",
            ))
    return combine_feedback(*warnings)


def check_pe_thrombolysis(engine: SimulationEngine) -> ActionFeedback | None:
    """Warn on major bleeding contraindications to systemic thrombolysis."""
    warnings: list[ActionFeedback] = []
    if engine.active_hemorrhage:
        warnings.append(ActionFeedback(
            "thrombolysis_in_hemorrhage",
            "Systemic thrombolysis during active hemorrhage carries severe bleeding risk; control surgical bleeding or consider mechanical thrombectomy/VA ECMO.",
        ))
    if engine.neuraxial.epidural_catheter or engine.neuraxial.active:
        warnings.append(ActionFeedback(
            "thrombolysis_with_epidural",
            "Systemic thrombolysis with an active neuraxial block or indwelling epidural catheter carries high risk of spinal/epidural hematoma.",
        ))
    return combine_feedback(*warnings)


def check_fgf_n2o(engine: SimulationEngine, n2o_l_min: float) -> ActionFeedback | None:
    """Warn when delivering nitrous oxide during closed gas-space expansion crises or pulmonary hypertension."""
    if not math.isfinite(n2o_l_min) or n2o_l_min <= 1e-6:
        return None
    warnings: list[ActionFeedback] = []
    ptx = engine.pneumothorax
    if ptx.active or ptx.pleural_pressure_mmhg >= 1.5 or ptx.total_volume_l > 0.05:
        warnings.append(ActionFeedback(
            "n2o_in_pneumothorax",
            "Nitrous oxide rapidly expands a pneumothorax into tension physiology; turn N₂O off and switch to 100% O₂.",
        ))
    emb = engine.embolism
    if emb.vae_active or emb.vae_air_ml >= 2.0:
        warnings.append(ActionFeedback(
            "n2o_in_vae",
            "Nitrous oxide expands intravascular air bubbles during venous air embolism; turn N₂O off immediately and give 100% O₂.",
        ))
    if engine.patient.pulmonary_hypertension:
        warnings.append(ActionFeedback(
            "n2o_in_phtn",
            "Nitrous oxide elevates pulmonary vascular resistance and can worsen right ventricular strain in chronic pulmonary hypertension.",
        ))
    return combine_feedback(*warnings)


def check_neuraxial_hemodynamics(engine: SimulationEngine) -> ActionFeedback | None:
    """Warn before neuraxial sympathectomy in fixed-output or obstructive-shock states."""
    warnings: list[ActionFeedback] = []
    if engine.tamponade.pericardial_pressure_mmhg >= 10.0:
        warnings.append(ActionFeedback(
            "neuraxial_in_tamponade",
            "Neuraxial sympathectomy abolishes compensatory venoconstriction and SVR in cardiac tamponade and can precipitate acute obstructive collapse.",
        ))
    if engine.patient.aortic_stenosis:
        warnings.append(ActionFeedback(
            "neuraxial_in_severe_as",
            "Abrupt neuraxial sympathectomy in severe aortic stenosis drops SVR and coronary perfusion pressure across a fixed outflow obstruction; titrate cautiously or avoid spinal blockade.",
        ))
    return combine_feedback(*warnings)


def check_ventilation_withdrawal(engine: SimulationEngine) -> ActionFeedback | None:
    # Extracorporeal gas exchange supports apnea intentionally during CPB or ECMO lung rest.
    ec = engine.extracorporeal
    if ec.is_active and ec.state.effective_blood_flow_l_min >= 1.5 and ec.state.sweep_gas_l_min >= 0.5:
        return None
    # The ventilator can display normal RR/VT during complete apnea.
    if engine.resp.state.apnea:
        return ActionFeedback(
            "ventilation_stopped",
            "Assisted ventilation stopped during apnea.",
        )
    return None


def check_shock(engine: SimulationEngine, *, synchronized: bool = False) -> ActionFeedback | None:
    hemo_state = engine.hemo.state
    rhythm_now = hemo_state.rhythm_type
    in_arrest = _in_arrest(engine)
    mech_perfusing = is_arterial_mechanical_perfusing(engine, hemo_state)
    native_perfusing = is_perfusing(engine, hemo_state)
    # Non-shockable rhythms (asystole/PEA) remain non-shockable even when mechanical
    # VA-ECMO/CPB flow sustains systemic perfusion.
    if rhythm_now == RhythmType.ASYSTOLE or (in_arrest and rhythm_now not in (RhythmType.VFIB, RhythmType.VTACH)):
        warnings: list[ActionFeedback] = []
        if mech_perfusing:
            unconscious, _ = _responsiveness(engine)
            if unconscious < 0.5:
                warnings.append(ActionFeedback(
                    "shock_while_responsive",
                    "Shock delivered to a responsive patient.",
                ))
        warnings.append(ActionFeedback(
            "shock_nonshockable_rhythm",
            "Non-shockable arrest rhythm (asystole or PEA); continue high-quality CPR and treat reversible causes rather than defibrillating.",
        ))
        return combine_feedback(*warnings)
    if in_arrest or rhythm_now == RhythmType.VFIB or (rhythm_now == RhythmType.VTACH and not native_perfusing):
        warnings = []
        if mech_perfusing:
            unconscious, _ = _responsiveness(engine)
            if unconscious < 0.5:
                warnings.append(ActionFeedback(
                    "shock_while_responsive",
                    "Shock delivered to a responsive patient.",
                ))
        if not synchronized:
            rosc_idx = engine._last_rosc_action_index
            shocks = [
                r for idx, r in engine.actions.since_case_indexed(ACTION_SHOCK, labels=("unsynchronized",))
                if idx > rosc_idx and r.time <= engine.state.time
            ]
            if shocks and (engine.state.time - shocks[-1].time) < 60.0:
                warnings.append(ActionFeedback(
                    "stacked_shocks",
                    "Resume chest compressions for a full 2-minute CPR cycle between shocks rather than stacking defibrillation attempts.",
                ))
        return combine_feedback(*warnings)
    unconscious, _ = _responsiveness(engine)
    warnings = []
    if unconscious < 0.5:
        warnings.append(ActionFeedback(
            "shock_while_responsive",
            "Shock delivered to a responsive patient.",
        ))
    organized_perfusing = (
        rhythm_now in (RhythmType.SINUS, RhythmType.SINUS_BRADY, RhythmType.AFIB, RhythmType.SVT)
        or (rhythm_now == RhythmType.VTACH and native_perfusing)
    )
    if not synchronized and organized_perfusing:
        warnings.append(ActionFeedback(
            "unsync_shock_perfusing",
            "Use synchronized cardioversion rather than an unsynchronized shock on a perfusing organized rhythm to avoid R-on-T ventricular fibrillation.",
        ))
    return combine_feedback(*warnings)


LAST_MAX_EPI_BOLUS_MCG_KG = 1.0
LAST_MAX_EPI_RATE_MCG_KG_MIN = 0.25
LAST_CONTRAINDICATED_DRUGS: tuple[str, ...] = (
    "vaso", "esmolol", "labetalol", "nicardipine", "clevidipine",
    "lidocaine", "bupivacaine", "ropivacaine", "flumazenil",
)
LAST_CONTRAINDICATED_INFUSIONS: tuple[str, ...] = (
    "vaso", "esmolol", "nicardipine", "clevidipine", "lidocaine",
)


def is_high_dose_epi_in_last(
    weight_kg: float,
    *,
    bolus_mcg: float | None = None,
    rate_mcg_min: float | None = None,
) -> bool:
    """Return whether an epinephrine dose exceeds LAST limits (> 1 mcg/kg bolus or > 0.25 mcg/kg/min infusion)."""
    w = max(1.0, float(weight_kg))
    if bolus_mcg is not None and not math.isnan(bolus_mcg) and bolus_mcg > LAST_MAX_EPI_BOLUS_MCG_KG * w + 1e-9:
        return True
    if (
        rate_mcg_min is not None
        and not math.isnan(rate_mcg_min)
        and rate_mcg_min > LAST_MAX_EPI_RATE_MCG_KG_MIN * w + 1e-9
    ):
        return True
    return False


def _exceeds_ceiling(
    current: float, added: float | None, limit: float, *, tol: float = 1e-6,
) -> bool:
    """Return whether a bolus addition or ongoing state meets/exceeds a cumulative safety ceiling."""
    if added is not None:
        return current + added > limit + tol
    return current >= limit - tol


def _rocuronium_block_status(engine: SimulationEngine) -> tuple[bool, float, float, int, bool]:
    """Sync PK state and return (exposed, nmba_t1_pct, roc_tof, tof_count, developing)."""
    sync_pk_state(engine)
    roc_pk = engine._pk_roc.state
    roc_exposed = (
        roc_pk.c1 > 1e-4
        or roc_pk.ce > 1e-4
        or engine.tof_pd.complex.state.c1 > 1e-4
        or engine.actions.total(ACTION_DRUG_BOLUS, "roc") > 1e-6
        or any(
            r.amount > 1e-6
            for r in engine.actions.since_case(ACTION_INFUSION_RATE, labels=("roc",))
        )
    )
    if not roc_exposed:
        return False, 100.0, 100.0, 4, False
    nmj = engine.tof_pd
    muscle_sevo = nmj.nmj_mac_sevo
    muscle_n2o = nmj.nmj_mac_n2o
    sux_ce = float(engine.state.succinylcholine_ce)
    roc_ce = float(engine.state.roc_ce)
    ce_t1 = nmj.ce_t1
    roc_t1 = (
        1.0 - nmj.twitch_block(ce_t1, muscle_sevo, muscle_n2o, sux_ce=sux_ce)
        if (ce_t1 > 1e-9 or nmj.neostigmine_ce > 1e-9)
        else 1.0
    )
    roc_tof = (
        nmj.compute_tof_from_ce(roc_ce, muscle_sevo, muscle_n2o, sux_ce=sux_ce)
        if (roc_ce > 1e-9 or nmj.neostigmine_ce > 1e-9)
        else 100.0
    )
    t1 = max(0.0, min(1.0, float(roc_t1)))
    ratio = max(0.0, min(1.0, float(roc_tof) / 100.0))
    tof_count = sum(1 for i in range(4) if t1 * (ratio ** (i / 3.0)) >= DETECTION_THRESHOLD)
    # During onset, plasma rocuronium can still drive T1/TOF below the recovery threshold.
    developing = roc_pk.c1 > max(roc_pk.ce, ce_t1) and (
        nmj.twitch_block(_projected_peak_ce(engine._pk_roc), muscle_sevo, muscle_n2o) > 0.10
    )
    return True, 100.0 * t1, roc_tof, tof_count, developing


def _sugammadex_unnecessary_feedback(
    engine: SimulationEngine, *, complete_msg: str,
) -> ActionFeedback:
    if nmba_twitch_fraction(engine) < 0.90 or engine.state.tof < 90.0:
        msg = (
            "No residual rocuronium block remains; sugammadex does not reverse "
            "depolarizing (succinylcholine) paralysis."
        )
    elif engine.state.twitch < 90.0:
        msg = (
            "No residual rocuronium block remains; sugammadex does not reverse "
            "non-steroidal neuromuscular weakness."
        )
    else:
        msg = complete_msg
    return ActionFeedback("sugammadex_unnecessary", msg)


def check_sugammadex_dose(engine: SimulationEngine, mg_per_kg: float) -> ActionFeedback | None:
    """Return dose-selection feedback for sugammadex based on block depth and recovery status."""
    if not math.isfinite(mg_per_kg) or mg_per_kg <= 0.0:
        return None
    roc_exposed, nmba_t1_pct, roc_tof, tof_count, developing = _rocuronium_block_status(engine)
    if not roc_exposed:
        return _sugammadex_unnecessary_feedback(
            engine, complete_msg="No rocuronium block is present; sugammadex is unnecessary.",
        )
    if developing and tof_count >= 2:
        return None
    if nmba_t1_pct >= 90.0 and roc_tof >= 90.0:
        return _sugammadex_unnecessary_feedback(
            engine,
            complete_msg=(
                "Neuromuscular recovery is already complete (TOF ratio ≥ 90%); "
                "additional sugammadex is unnecessary."
            ),
        )
    if tof_count < 2:
        recent_mg = sum(
            r.amount
            for r in engine.actions.since_case(ACTION_DRUG_BOLUS, labels=("sugammadex",))
            if engine.state.time - r.time <= 600.0
        )
        total_mg_kg = recent_mg / max(1.0, engine.patient.weight) + mg_per_kg
        if total_mg_kg < 3.5:
            return ActionFeedback(
                "sugammadex_dose_low",
                "Deep neuromuscular block (TOF count < 2) requires at least 4 mg/kg sugammadex (2 mg/kg is indicated once TOF count ≥ 2) to avoid incomplete reversal or recurarization.",
            )
    elif mg_per_kg > 8.0:
        return ActionFeedback(
            "sugammadex_dose_high",
            "Moderate neuromuscular block (TOF count ≥ 2) requires 2 mg/kg sugammadex; 16 mg/kg is reserved for urgent immediate reversal (~3 min after 1.2 mg/kg rocuronium).",
        )
    return None


@dataclass(frozen=True, slots=True)
class _DrugHazardRule:
    """Declarative drug administration hazard, optionally mirrored to ongoing infusion compatibility."""

    code: str
    keys: tuple[str, ...]
    condition: Callable[[SimulationEngine], bool]
    message: str
    blocked: bool = False
    ongoing_message: str | None = None
    ongoing_condition: Callable[[SimulationEngine], bool] | None = None
    ongoing_extra_infusing: Callable[[SimulationEngine], bool] | None = None
    clear_condition: Callable[[SimulationEngine], bool] | None = None
    score_on_transition: bool = False


def _arterial_ph_for_bicarb(engine: SimulationEngine) -> float:
    return (
        regional_arterial_gases(engine, "upper")[3]
        if abs(engine.state.ph - engine.resp.state.ph) < 1e-4
        else engine.state.ph
    )


def _build_drug_hazard_rules() -> tuple[_DrugHazardRule, ...]:
    return (
        _DrugHazardRule(
            code="vasopressin_in_last",
            keys=("vaso",),
            condition=lambda e: e.event_active("last_crisis"),
            message="Vasopressin is contraindicated in local anesthetic systemic toxicity; it worsens pulmonary edema, lactic acidosis, and resuscitation outcomes.",
            ongoing_message="Vasopressin infusion is running during local anesthetic systemic toxicity; stop vasopressin immediately.",
        ),
        _DrugHazardRule(
            code="beta_blocker_in_last",
            keys=("esmolol", "labetalol"),
            condition=lambda e: e.event_active("last_crisis"),
            message="Beta-blockers are avoided in local anesthetic systemic toxicity and can precipitate cardiovascular collapse.",
            ongoing_message="Beta-blocker infusion is running during local anesthetic systemic toxicity; stop the beta-blocker immediately.",
        ),
        _DrugHazardRule(
            code="ccb_in_last",
            keys=("nicardipine", "clevidipine"),
            condition=lambda e: e.event_active("last_crisis"),
            message="Calcium channel blockers are avoided in local anesthetic systemic toxicity and can worsen myocardial depression and cardiovascular collapse.",
            ongoing_message="Calcium channel blocker infusion is running during local anesthetic systemic toxicity; stop the CCB immediately.",
        ),
        _DrugHazardRule(
            code="lidocaine_in_last",
            keys=("lidocaine", "bupivacaine", "ropivacaine"),
            condition=lambda e: e.event_active("last_crisis"),
            message="Avoid local anesthetics (including lidocaine, bupivacaine, or ropivacaine) during LAST; sodium-channel blockade is additive.",
            ongoing_message="Local anesthetic infusion is running during LAST; stop all local anesthetic infusions immediately.",
            ongoing_extra_infusing=lambda e: e.neuraxial.epidural_infusion_ml_hr > 0.0,
        ),
        _DrugHazardRule(
            code="flumazenil_in_last",
            keys=("flumazenil",),
            condition=lambda e: e.event_active("last_crisis"),
            message="Flumazenil reverses benzodiazepine seizure protection and lowers the seizure threshold during LAST.",
        ),
        _DrugHazardRule(
            code="phenylephrine_in_phtn",
            keys=("phenyl",),
            condition=lambda e: e.patient.pulmonary_hypertension,
            message="Phenylephrine constricts the pulmonary vasculature (alpha-1) and can worsen right ventricular afterload in chronic pulmonary hypertension; vasopressin or norepinephrine preserves the PVR/SVR ratio better.",
        ),
        _DrugHazardRule(
            code="vasodilator_in_severe_as",
            keys=("nitroglycerin", "nicardipine", "clevidipine"),
            condition=lambda e: e.patient.aortic_stenosis,
            message="Arteriolar or venous vasodilators drop SVR and coronary perfusion pressure across a fixed outflow obstruction in severe aortic stenosis and risk acute myocardial ischemia.",
        ),
        _DrugHazardRule(
            code="labetalol_in_bronchospasm",
            keys=("labetalol",),
            condition=lambda e: e.patient.copd_severity >= 0.6 or e.state.bronchospasm >= 0.25,
            message="Non-selective beta-2 blockade with labetalol can worsen bronchospasm in severe COPD or active reactive airways; prefer a beta-1-selective agent (esmolol) or a calcium channel blocker.",
        ),
        _DrugHazardRule(
            code="magnesium_in_renal_impairment",
            keys=("magnesium_sulfate",),
            condition=lambda e: e.patient.renal_function <= 0.45,
            message="Magnesium is cleared exclusively by the kidneys; severe renal impairment risks hypermagnesemic respiratory and cardiac toxicity.",
        ),
        _DrugHazardRule(
            code="txa_in_renal_impairment",
            keys=("txa",),
            condition=lambda e: e.patient.renal_function <= 0.45,
            message="Tranexamic acid is predominantly renally cleared and accumulates in renal impairment, increasing seizure risk; reduce the maintenance infusion or total dose.",
        ),
        _DrugHazardRule(
            code="protamine_on_bypass",
            keys=("protamine",),
            condition=lambda e: e.extracorporeal.is_active,
            message="Protamine held while extracorporeal circulation is running; separate from bypass before reversing heparin.",
            blocked=True,
        ),
        _DrugHazardRule(
            code="protamine_without_heparin",
            keys=("protamine",),
            condition=lambda e: (
                not e.extracorporeal.is_active
                and e.state.heparin_u_ml < 0.05
                and e.pk.peek("heparin").state.c1 < 50.0
            ),
            message="Protamine given with minimal circulating heparin can paradoxically prolong ACT, impair platelet function, and increase bleeding; use ROTEM INTEM vs HEPTEM to distinguish excess protamine from residual heparin.",
            ongoing_message="Protamine infusion is running after circulating heparin has cleared; stop protamine to avoid paradoxical anticoagulation and bleeding.",
        ),
        _DrugHazardRule(
            code="lipid_on_extracorporeal",
            keys=("lipid",),
            condition=lambda e: e.extracorporeal.is_active,
            message="Concurrent 20% lipid emulsion during extracorporeal circulation risks lipid agglutination, oxygenator fouling, and circuit thrombosis (especially >10 mL/kg cumulative); prefer a separate IV line and monitor circuit pressures, ACT, and plasma triglycerides.",
        ),
        _DrugHazardRule(
            code="insulin_in_hypoglycemia",
            keys=("insulin",),
            condition=lambda e: e.glucose.arterial_glucose_mg_dl < 70.0,
            message="Insulin given during hypoglycemia (glucose < 70 mg/dL) risks severe neuroglycopenia.",
            ongoing_message="Insulin infusion is running during hypoglycemia (glucose < 70 mg/dL); stop insulin and give IV dextrose.",
            clear_condition=lambda e: e.glucose.arterial_glucose_mg_dl >= 75.0,
            score_on_transition=True,
        ),
        _DrugHazardRule(
            code="insulin_in_hypokalemia",
            keys=("insulin",),
            condition=lambda e: e.state.potassium < 3.5,
            message="Insulin shifts potassium intracellularly and can worsen hypokalemia (K⁺ < 3.5 mmol/L).",
            ongoing_message="Insulin infusion is running during hypokalemia (K⁺ < 3.5 mmol/L); check and replete potassium.",
            clear_condition=lambda e: e.state.potassium >= 3.6,
            score_on_transition=True,
        ),
        _DrugHazardRule(
            code="diuretic_in_tamponade",
            keys=("furosemide",),
            condition=lambda e: e.tamponade.pericardial_pressure_mmhg >= 10.0,
            message="Diuretics deplete venous preload in cardiac tamponade and can precipitate acute circulatory collapse.",
            ongoing_message="Loop diuretic infusion is running during cardiac tamponade; stop furosemide to preserve venous preload.",
        ),
        _DrugHazardRule(
            code="furosemide_in_hypokalemia",
            keys=("furosemide",),
            condition=lambda e: e.state.potassium < 3.5,
            message="Furosemide increases urinary potassium loss and can worsen hypokalemia (K⁺ < 3.5 mmol/L).",
            ongoing_message="Furosemide infusion is running during hypokalemia (K⁺ < 3.5 mmol/L); hold diuretic and replete potassium.",
            clear_condition=lambda e: e.state.potassium >= 3.6,
            score_on_transition=True,
        ),
        _DrugHazardRule(
            code="furosemide_in_hypovolemia",
            keys=("furosemide",),
            condition=lambda e: e.hemo._volume_deficit_fraction > 0.10 or e.state.map < 65.0,
            message="Furosemide during hypovolemia or hypotension can worsen preload depletion and renal perfusion.",
            ongoing_message="Furosemide infusion is running during hypovolemia or hypotension; hold diuretic and reassess volume status.",
            clear_condition=lambda e: e.hemo._volume_deficit_fraction <= 0.08 and e.state.map >= 68.0,
            score_on_transition=True,
        ),
        _DrugHazardRule(
            code="adenosine_in_copd",
            keys=("adenosine",),
            condition=lambda e: e.patient.copd_severity > 0.0,
            message="Adenosine can precipitate acute bronchospasm in COPD or reactive airway disease; have inhaled albuterol ready.",
        ),
        _DrugHazardRule(
            code="adenosine_in_vtach",
            keys=("adenosine",),
            condition=lambda e: e.hemo.state.rhythm_type == RhythmType.VTACH,
            message="Adenosine does not terminate ventricular tachycardia and can destabilize irregular wide-complex rhythms.",
        ),
        _DrugHazardRule(
            code="bicarbonate_in_alkalemia",
            keys=("sodium_bicarbonate",),
            condition=lambda e: _arterial_ph_for_bicarb(e) > 7.50,
            message="Sodium bicarbonate given during alkalemia (pH > 7.50) worsens metabolic alkalosis and hypocalcemia.",
        ),
        _DrugHazardRule(
            code="bicarbonate_in_hypernatremia",
            keys=("sodium_bicarbonate",),
            condition=lambda e: e.state.sodium > 155.0,
            message="Hypertonic 8.4% sodium bicarbonate (1000 mEq/L Na⁺) can worsen severe hypernatremia (Na⁺ > 155 mmol/L).",
        ),
        _DrugHazardRule(
            code="vasodilator_in_tamponade",
            keys=("nitroglycerin", "nicardipine", "clevidipine"),
            condition=lambda e: e.tamponade.pericardial_pressure_mmhg >= 10.0,
            message="Vasodilators abolish compensatory vasoconstriction in cardiac tamponade and can precipitate cardiovascular collapse.",
            ongoing_message="Systemic vasodilator infusion is running during cardiac tamponade; stop vasodilators to preserve compensatory vasoconstriction.",
        ),
        _DrugHazardRule(
            code="ccb_in_mh",
            keys=("nicardipine", "clevidipine"),
            condition=lambda e: e.malignant_hyperthermia.active,
            message="Avoid calcium channel blockers during an active malignant hyperthermia crisis; CCBs do not treat MH (life-threatening hyperkalemia with dantrolene is specifically established for verapamil and diltiazem rather than dihydropyridines, but manage MH hypertension or tachyarrhythmias with dantrolene and esmolol or amiodarone instead).",
            ongoing_message="Calcium channel blocker infusion is running during an active malignant hyperthermia crisis; stop the CCB and treat MH with dantrolene.",
        ),
        _DrugHazardRule(
            code="lipid_on_extracorporeal",
            keys=("clevidipine",),
            condition=lambda e: e.extracorporeal.is_active,
            message="Clevidipine is formulated in a 20% lipid emulsion (0.2 g fat/mL) and adds to circuit lipid load during extracorporeal circulation (especially alongside propofol); monitor oxygenator pressures, ACT, and plasma triglycerides.",
        ),
        _DrugHazardRule(
            code="succinylcholine_in_mh",
            keys=("succinylcholine",),
            condition=lambda e: e.malignant_hyperthermia.active or e.malignant_hyperthermia.susceptible,
            message="Succinylcholine is contraindicated in malignant hyperthermia.",
        ),
        _DrugHazardRule(
            code="succinylcholine_in_hyperkalemia",
            keys=("succinylcholine",),
            condition=lambda e: e.state.potassium >= 5.5,
            message="Succinylcholine risks hyperkalemic cardiac arrest when serum potassium is elevated.",
        ),
    )


_DRUG_HAZARD_RULES = _build_drug_hazard_rules()


def _index_drug_hazards() -> dict[str, tuple[_DrugHazardRule, ...]]:
    grouped: dict[str, list[_DrugHazardRule]] = {}
    for rule in _DRUG_HAZARD_RULES:
        for drug_key in rule.keys:
            grouped.setdefault(drug_key, []).append(rule)
    return {drug_key: tuple(rules) for drug_key, rules in grouped.items()}


_DRUG_HAZARDS_BY_KEY = _index_drug_hazards()
_REMIM_YSITE_INCOMPAT = frozenset({"sodium_bicarbonate", "furosemide", "txa", "heparin", "insulin"})


def _remimazolam_ringers_overlap(engine: SimulationEngine) -> bool:
    return any(inf.label in {"crystalloid", "plasmalyte"} for inf in engine.pending_infusions) or (
        engine._maintenance_fluid_explicit and engine.maintenance_fluid_rate_ml_min > 1e-9
    )


def _remimazolam_ysite_overlap(engine: SimulationEngine) -> bool:
    return any(
        engine.infusion_rates.get(drug_k, 0.0) > 0.0 or drug_k in engine.tci
        for drug_k in _REMIM_YSITE_INCOMPAT
    ) or any(inf.label == "bicarbonate" for inf in engine.pending_infusions)


def check_drug_administration(
    engine: SimulationEngine,
    key: str,
    *,
    amount: float | None = None,
    rate_per_s: float | None = None,
    target: float | None = None,
) -> ActionFeedback | None:
    if (
        (amount is not None and (not math.isfinite(amount) or amount <= 0.0))
        or (rate_per_s is not None and (not math.isfinite(rate_per_s) or rate_per_s <= 0.0))
        or (target is not None and (not math.isfinite(target) or target <= 0.0))
    ):
        return None
    key = _normalize_drug_key(key)
    warnings: list[ActionFeedback] = [
        ActionFeedback(rule.code, rule.message, blocked=rule.blocked)
        for rule in _DRUG_HAZARDS_BY_KEY.get(key, ())
        if rule.condition(engine)
    ]
    if key == "heparin":
        nx = engine.neuraxial
        recent_neuraxial = (
            nx.last_procedure_time_s is not None
            and 0.0 <= engine.state.time - nx.last_procedure_time_s < 3600.0
        )
        full_cpb_heparin = (nx.epidural_catheter or nx.active) and (
            engine.extracorporeal.is_cpb
            or (amount is not None and amount >= 150.0 * max(1.0, float(engine.patient.weight)))
        )
        if recent_neuraxial:
            warnings.append(ActionFeedback(
                "heparin_after_neuraxial",
                "IV heparin given within 1 hour of neuraxial needle placement or catheter removal carries elevated spinal/epidural hematoma risk (ASRA 5th ed. recommends waiting ≥ 1 hour).",
            ))
        elif full_cpb_heparin:
            warnings.append(ActionFeedback(
                "heparin_after_neuraxial",
                "Full cardiopulmonary-bypass heparinization with an active neuraxial block or indwelling epidural catheter carries high risk of spinal/epidural hematoma (ASRA guidelines).",
            ))
    if engine.event_active("last_crisis"):
        last_w = last_dosing_weight_kg(engine)
        if key == "epi" and is_high_dose_epi_in_last(
            last_w,
            bolus_mcg=amount,
            rate_mcg_min=(rate_per_s * 60.0) if rate_per_s is not None else None,
        ):
            warnings.append(ActionFeedback(
                "high_dose_epi_in_last",
                "Use reduced epinephrine doses (≤ 1 mcg/kg) in LAST; high doses impair lipid rescue.",
            ))
        if (
            key == "propofol"
            and (engine.toxicity.conduction_block >= 0.15 or engine.toxicity.contractility_loss >= 0.15)
            and (
                (amount is None and rate_per_s is None and target is None)
                or is_large_propofol_in_last(
                    engine,
                    bolus_mg=amount,
                    rate_mcg_kg_min=(
                        (rate_per_s * 60000.0 / last_w)
                        if rate_per_s is not None
                        else None
                    ),
                    target_ug_ml=target,
                )
            )
        ):
            warnings.append(ActionFeedback(
                "propofol_in_last_cv",
                "Avoid large propofol doses during LAST cardiovascular compromise; use benzodiazepines for seizures.",
            ))
    if (
        key == "epi" and amount is not None and amount >= 1000.0
        and math.isfinite(engine._last_rosc_time)
        and not _in_arrest(engine)
    ):
        warnings.append(ActionFeedback(
            "epinephrine_after_rosc",
            "Circulation has returned. Reassess rhythm and perfusion before giving an arrest-dose epinephrine bolus.",
        ))
    if key == "sugammadex" and amount is not None:
        sug_fb = check_sugammadex_dose(engine, amount / max(1.0, engine.patient.weight))
        if sug_fb is not None:
            warnings.append(sug_fb)
    if key == "neostigmine":
        neo_fb = _check_neostigmine_administration(engine)
        if neo_fb is not None:
            warnings.append(neo_fb)
    if key == "methylene_blue":
        added_mg_kg = (amount / engine.patient.weight) if amount is not None else None
        if _exceeds_ceiling(engine.methemoglobin.cumulative_mb_mg_kg, added_mg_kg, 7.0, tol=1e-9):
            warnings.append(ActionFeedback(
                "methylene_blue_max_dose",
                "Methylene blue held: cumulative dose exceeds 7 mg/kg (risk of paradoxical methemoglobinemia and serotonin toxicity).",
                blocked=True,
            ))
    if key == "dantrolene":
        limit_mg = 10.0 * max(1.0, engine.patient.weight)
        if _exceeds_ceiling(engine.dantrolene_total_mg, amount, limit_mg):
            warnings.append(ActionFeedback(
                "dantrolene_max_dose",
                f"Cumulative dantrolene exceeds 10 mg/kg ({limit_mg:.0f} mg): MHAUS allows higher doses for persistent rigidity, but reconsider alternative diagnoses if hypermetabolism does not respond.",
                blocked=False,
                score_safety=not engine.malignant_hyperthermia.active,
            ))
    if key == "txa":
        limit_mg = max(2000.0, min(4000.0, 50.0 * max(1.0, engine.patient.weight)))
        if _exceeds_ceiling(engine.txa_total_mg, amount, limit_mg):
            warnings.append(ActionFeedback(
                "txa_max_dose",
                f"Tranexamic acid held: cumulative dose exceeds the {limit_mg:.0f} mg ceiling (high-dose seizure risk).",
                blocked=True,
            ))
    if key == "lipid":
        # Neal 2018 Table 5: lean/ideal body weight basis (consistent with engine.toxicity.weight).
        w = max(1.0, engine.toxicity.weight)
        committed_ml_kg = (
            engine.toxicity.cumulative_lipid_ml_kg
            + sum(inf.remaining_ml for inf in engine.pending_infusions if inf.label == "lipid") / w
        )
        added_ml_kg = (amount / w) if amount is not None else None
        if (
            engine.toxicity.lipid_overload
            or committed_ml_kg >= 12.0 - 1e-6
            or _exceeds_ceiling(committed_ml_kg, added_ml_kg, 12.0)
        ):
            warnings.append(ActionFeedback(
                "lipid_max_dose",
                "20% lipid emulsion held: cumulative dose exceeds the ASRA 12 mL/kg ceiling (fat-overload, pancreatitis, and laboratory-interference risk).",
                blocked=True,
            ))
    if key == "furosemide" and amount is not None and amount >= 160.0 - 1e-6:
        warnings.append(ActionFeedback(
            "furosemide_ototoxicity_dose",
            "Rapid high-dose IV furosemide boluses (≥160 mg) carry ototoxicity risk; administer slowly (≤4 mg/min).",
        ))
    if key == "adenosine" and engine.config.central_line_enabled and (amount is None or amount >= 5.0 - 1e-6):
        warnings.append(ActionFeedback(
            "adenosine_central_line",
            "Central venous adenosine delivery increases cardiac potency and AV-block duration; consider a reduced 3 mg initial bolus.",
        ))
    # Sasaki 2021 (Ringer's lactate/acetate) and Hofmann 2024 (alkaline/neutral IV drugs;
    # acidic remimazolam pH 3.44): Y-site precipitation on simulated co-infusion.
    if key == "remimazolam":
        if _remimazolam_ringers_overlap(engine):
            warnings.append(ActionFeedback(
                "remimazolam_ringers_precipitation",
                "Remimazolam precipitates on Y-site co-infusion with lactated or acetate-buffered balanced crystalloids; flush the line or administer via 0.9% NaCl or a dedicated lumen.",
            ))
        if _remimazolam_ysite_overlap(engine):
            warnings.append(ActionFeedback(
                "remimazolam_ysite_precipitation",
                "Remimazolam precipitates on Y-site co-infusion with neutral or alkaline IV drugs (furosemide, sodium bicarbonate, tranexamic acid, heparin, insulin); flush with 0.9% NaCl or use a dedicated lumen.",
            ))
    elif key in _REMIM_YSITE_INCOMPAT and (
        engine.infusion_rates.get("remimazolam", 0.0) > 0.0 or "remimazolam" in engine.tci
    ):
        warnings.append(ActionFeedback(
            "remimazolam_ysite_precipitation",
            "Remimazolam precipitates on Y-site co-infusion with neutral or alkaline IV drugs (furosemide, sodium bicarbonate, tranexamic acid, heparin, insulin); flush with 0.9% NaCl or use a dedicated lumen.",
        ))
    if key in {"roc", "succinylcholine"} and not _in_arrest(engine):
        unconscious, _ = _responsiveness(engine)
        if unconscious < 0.1 and not _induction_in_progress(engine):
            warnings.append(ActionFeedback(
                "awake_neuromuscular_block",
                "Neuromuscular blocker given without adequate hypnosis.",
            ))
    spec = DRUGS_BY_KEY.get(key)
    if spec is not None and spec.max_c1 is not None and key in engine.pk:
        engine.sync_pk_hemodynamics_for_check(key)
        pk_model = engine.pk.peek(key)
        if key == "adenosine":
            adeno_pk = engine._pk_adenosine
            c1_now = adeno_pk.total_bolus_concentration
            projected_c1 = (
                adeno_pk.projected_bolus_concentration(
                    amount * spec.bolus_model_scale,
                    central=bool(engine.config.central_line_enabled),
                )
                if amount is not None
                else c1_now
            )
        else:
            v1 = max(1e-6, float(pk_model.v1))
            c1_now = max(0.0, float(pk_model.state.c1))
            projected_c1 = c1_now + (amount * spec.bolus_model_scale / v1) if amount is not None else c1_now
        if (amount is not None and projected_c1 > spec.max_c1) or (
            amount is None and c1_now >= spec.max_c1 - 1e-9
        ):
            warnings.append(ActionFeedback(
                "drug_model_ceiling",
                f"{spec.generic_name} held: plasma concentration would exceed the simulator's validated range.",
                blocked=True,
            ))
    return combine_feedback(*warnings)


def _check_neostigmine_administration(engine: SimulationEngine) -> ActionFeedback | None:
    """Return ASA 2023 depth and necessity advisories for neostigmine.

    Paired antimuscarinic coverage (neostigmine_unopposed) is evaluated via
    COMPATIBILITY_RULES after simulation time advances so giving neostigmine
    immediately before glycopyrrolate or atropine never triggers a false penalty.
    """
    roc_exposed, nmba_t1_pct, roc_tof, tof_count, _ = _rocuronium_block_status(engine)
    if not roc_exposed:
        return ActionFeedback(
            "neostigmine_unnecessary",
            "No non-depolarizing (rocuronium) block is present; neostigmine is unnecessary and can cause paradoxical muscle weakness.",
        )
    if nmba_t1_pct >= 90.0 and roc_tof >= 90.0:
        return ActionFeedback(
            "neostigmine_unnecessary",
            "Neuromuscular recovery is already complete (TOF ratio ≥ 90%); neostigmine is unnecessary and can cause paradoxical weakness.",
        )
    if tof_count == 0:
        return ActionFeedback(
            "neostigmine_deep_block",
            "Neostigmine is ineffective during deep neuromuscular block (TOF count 0); use sugammadex or wait for spontaneous recovery to minimal block (TOF ratio ≥ 40%).",
        )
    if tof_count < 4 or roc_tof < 40.0:
        depth_label = (
            f"moderate block (TOF count {tof_count})"
            if tof_count < 4
            else "shallow block (TOF count 4, TOF ratio < 40%)"
        )
        return ActionFeedback(
            "neostigmine_moderate_block",
            f"ASA 2023 guidelines recommend sugammadex over neostigmine for {depth_label} from rocuronium; if using neostigmine, wait for minimal block (TOF ratio ≥ 40%) and confirm TOF ratio ≥ 90% quantitatively before extubation.",
        )
    return None


def check_fluid_administration(
    engine: SimulationEngine, kind: str, *, volume_ml: float | None = None,
) -> ActionFeedback | None:
    """Warn on IV fluid incompatibilities and glycemic contraindications."""
    warnings: list[ActionFeedback] = []
    if kind in {"crystalloid", "plasmalyte"} and (
        engine.infusion_rates.get("remimazolam", 0.0) > 0.0 or "remimazolam" in engine.tci
    ):
        warnings.append(ActionFeedback(
            "remimazolam_ringers_precipitation",
            "Remimazolam precipitates on Y-site co-infusion with lactated or acetate-buffered balanced crystalloids; flush the line or administer via 0.9% NaCl or a dedicated lumen.",
        ))
    if engine.glucose.arterial_glucose_mg_dl >= 250.0:
        dextrose_g_per_ml = {"d50w": 0.5, "d10w": 0.1, "d5w": 0.05}.get(kind, 0.0)
        dextrose_g = dextrose_g_per_ml * volume_ml if (dextrose_g_per_ml > 0.0 and volume_ml is not None) else 0.0
        if kind == "d50w" or (kind == "d10w" and volume_ml is None) or dextrose_g >= 25.0 - 1e-6:
            warnings.append(ActionFeedback(
                "dextrose_in_hyperglycemia",
                "Concentrated dextrose given during severe hyperglycemia (glucose ≥ 250 mg/dL) worsens hyperosmolarity and osmotic diuresis.",
            ))
    return combine_feedback(*warnings)


def check_extracorporeal_start(engine: SimulationEngine, mode: str) -> ActionFeedback | None:
    """Enforce anticoagulation and infusion safety checks before initiating CPB or ECMO."""
    warnings: list[ActionFeedback] = []
    if mode == "cpb" and engine.coagulation.state.act_s < 400.0:
        warnings.append(ActionFeedback(
            "cpb_low_act",
            "Perfusionist holds bypass: ACT is below 400 s. Give heparin and confirm therapeutic anticoagulation before going on CPB.",
            blocked=True,
        ))
    if engine.infusion_rates.get("protamine", 0.0) > 1e-9 or engine.coagulation.state.protamine_ug_ml > 2.0:
        warnings.append(ActionFeedback(
            "protamine_on_bypass",
            "Perfusionist holds bypass: stop the active protamine infusion before starting extracorporeal circulation.",
            blocked=True,
        ))
    if (
        engine.lipid_infusion_ml_min > 1e-9
        or engine.toxicity.lipid_ml >= 50.0
        or any(inf.label == "lipid" for inf in engine.pending_infusions)
        or engine.infusion_rates.get("clevidipine", 0.0) > 1e-9
    ):
        warnings.append(ActionFeedback(
            "lipid_on_extracorporeal",
            "Concurrent 20% lipid emulsion (or clevidipine's 20% lipid vehicle) during extracorporeal circulation risks lipid agglutination, oxygenator fouling, and circuit thrombosis (especially >10 mL/kg cumulative); prefer a separate IV line and monitor circuit pressures, ACT, and plasma triglycerides.",
        ))
    return combine_feedback(*warnings)


def check_extracorporeal_stop(engine: SimulationEngine) -> ActionFeedback | None:
    """Block stopping CPB while the aortic cross-clamp or cardioplegic arrest is active, or warn if protection persists."""
    if not engine.extracorporeal.is_cpb:
        return None
    st = engine.extracorporeal.state
    if st.aortic_cross_clamp or st.cardioplegia_arrest:
        return ActionFeedback(
            "cpb_stop_while_clamped",
            "Perfusionist holds separation: release the aortic cross-clamp and stop cardioplegia before coming off CPB.",
            blocked=True,
        )
    if engine.extracorporeal.cardioplegia.protection > 0.05:
        return ActionFeedback(
            "cpb_stop_during_washout",
            "Residual cardioplegic arrest is still washing out after cross-clamp release; wait for cardiac electrical recovery before separating from CPB.",
        )
    return None


def check_neuraxial_coagulation(
    engine: SimulationEngine, *, action: str = "placement",
) -> ActionFeedback | None:
    """Block neuraxial needle placement or catheter removal during anticoagulation or coagulopathy (ASRA 5th ed., Kopp 2026 for antithrombotics/INR/thrombolysis; plasma-heparin, ACT, platelet <70, and fibrinogen <1.5 gates are simulator safety cutoffs)."""
    coag = engine.coagulation.state
    emb = engine.embolism
    reasons = []
    if emb.thrombolysis_active or emb._thrombolysis_bleed_level > 0.05 or emb._pending_thrombolysis_bleed > 0.05:
        reasons.append("active systemic thrombolysis")
    if (
        engine.state.heparin_u_ml > 0.10
        or (engine.state.heparin_u_ml > 0.02 and coag.act_s >= 160.0)
        or engine.infusion_rates.get("heparin", 0.0) > 1e-9
    ):
        reasons.append(f"active unfractionated heparin (ACT {coag.act_s:.0f} s)")
    if coag.inr >= 1.5:
        reasons.append(f"elevated INR ({coag.inr:.2f})")
    if coag.platelets_10e9_l < 70.0:
        reasons.append(f"severe thrombocytopenia ({coag.platelets_10e9_l:.0f} x 10⁹/L)")
    if coag.fibrinogen_g_l < 1.5:
        reasons.append(f"hypofibrinogenemia (fibrinogen {coag.fibrinogen_g_l:.2f} g/L)")
    if not reasons:
        return None
    verb = "catheter removal" if action == "removal" else "needle/catheter placement"
    return ActionFeedback(
        "neuraxial_coagulopathy",
        f"Neuraxial {verb} blocked during {', '.join(reasons)}: high risk of spinal or epidural hematoma (ASRA guidelines).",
        blocked=True,
    )


def check_volatile_in_mh(engine: SimulationEngine, percent: float) -> ActionFeedback | None:
    """Warn if volatile anesthetic is delivered to an MH-susceptible or active MH patient."""
    if (
        engine.config.sevoflurane_enabled
        and percent > 1e-6
        and (engine.malignant_hyperthermia.active or engine.malignant_hyperthermia.susceptible)
    ):
        return ActionFeedback(
            "volatile_in_mh",
            "Volatile anesthetics trigger malignant hyperthermia; turn off volatile delivery and use non-triggering TIVA.",
        )
    return None


def check_ecmo_volatile(engine: SimulationEngine, sweep_sevo_percent: float) -> ActionFeedback | None:
    """Warn when delivering volatile anesthetic during MH or across a plasma-tight PMP oxygenator."""
    from anasim.extracorporeal.types import MembraneType

    mh_fb = check_volatile_in_mh(engine, sweep_sevo_percent)
    pmp_fb = None
    if (
        engine.config.sevoflurane_enabled
        and sweep_sevo_percent > 1e-6
        and engine.extracorporeal.is_active
        and engine.extracorporeal.state.membrane_type is MembraneType.PMP
    ):
        pmp_fb = ActionFeedback(
            "pmp_volatile_delivery",
            "Polymethylpentene (PMP) oxygenator membranes strongly limit volatile anesthetic diffusion; expect low transfer and risk of awareness without IV sedation.",
        )
    return combine_feedback(mh_fb, pmp_fb)


def note_nmba_administration(engine: SimulationEngine) -> None:
    """Arm deferred awake-block reassessment when an NMBA is given before adequate hypnosis.

    Covers both awake induction sequences (P(LOC) < 0.10 with ongoing hypnotic
    onset) and intermediate sedation (0.10 <= P(LOC) < 0.50) so developing paralysis
    without adequate hypnosis is always caught on reassessment.
    """
    if not _in_arrest(engine):
        unconscious, _ = _responsiveness(engine)
        if unconscious < 0.50 and (unconscious >= 0.1 or _induction_in_progress(engine)):
            engine._deferred_nmb_check = True


def _pk_projection_prep(
    model, site: str,
) -> tuple[np.ndarray | None, np.ndarray, int, int | None, float, bool]:
    """Extract state-space matrix and rising status from MammillaryPK without mutating state."""
    import numpy as np

    site_idx = model.state_fields.index(site)
    tr_idx = (
        model.state_fields.index("ce_transit")
        if (site == "ce" and "ce_transit" in model.state_fields)
        else None
    )
    x = model.state_vector().astype(float, copy=True)
    x = np.maximum(x, 0.0)
    eff_frac = max(0.0, float(getattr(model, "effect_input_fraction", 1.0)))
    circ = float(getattr(model, "circulation", 1.0))
    if not math.isfinite(circ) or circ <= 0.0:
        return None, x, site_idx, tr_idx, eff_frac, False
    A, _ = model.get_ss_matrices()
    dx0 = A @ x
    is_rising = float(dx0[site_idx]) > 1e-12 or (
        tr_idx is not None and float(dx0[tr_idx]) > 1e-12
    )
    return A, x, site_idx, tr_idx, eff_frac, is_rising


def _projected_peak_ce(model, *, use_response: bool = False) -> float:
    """Project peak effect-site concentration over the next 6 minutes using MammillaryPK matrices."""
    site = "ce_response" if (use_response and "ce_response" in model.state_fields) else "ce"
    cur_val = max(0.0, float(getattr(model.state, site, 0.0)))
    if not model.has_mass():
        return cur_val
    A, x, site_idx, tr_idx, eff_frac, is_rising = _pk_projection_prep(model, site)
    if A is None or not is_rising:
        return float(x[site_idx])
    from anasim.core.numerics import expm

    dt_min = 2.0 / 60.0
    F = expm(A * dt_min)
    peak = float(x[site_idx])
    for _ in range(180):
        x = F @ x
        val = max(0.0, float(x[site_idx]))
        if val > peak:
            peak = val
        elif val < peak - 1e-9 and (
            tr_idx is None
            or (float(x[tr_idx]) <= val + 1e-12 and float(x[0]) * eff_frac <= float(x[tr_idx]) + 1e-12)
        ):
            break
    return peak


def _time_to_induction_hypnosis(
    engine: SimulationEngine, *, max_horizon_s: float = 360.0,
) -> float | None:
    """Project seconds until concurrent hypnotic exposure reaches P(LOC) > 0.60, or None.

    Evaluates concurrent future concentrations across active hypnotic PK models on a
    shared 2-second grid (inheriting effect_input_fraction, transport, and binding).
    Uses a time-bounded cache during smooth stepping while invalidating immediately on
    dosing, TCI, hemodynamic, or binding changes.
    """
    sim_time = float(engine.state.time)
    req_horizon = max(2.0, min(360.0, float(max_horizon_s)))
    pk_prop = engine._pk_propofol
    pk_eto = engine._pk_etomidate
    pk_midaz = engine._pk_midazolam
    pk_remim = engine._pk_remimazolam
    pk_ket = engine._pk_ketamine
    tci_prop = engine.tci.get("propofol")
    tci_remim = engine.tci.get("remimazolam")
    tci_sig = (
        0.0 if tci_prop is None else float(tci_prop.target),
        0.0 if tci_remim is None else float(tci_remim.target),
    )
    action_len = len(engine.actions.records)
    circ_now = float(engine.hemo.circulation_fraction())
    circ_ok = circ_now > 0.0
    flum_eff = max(0.0, engine.state.flumazenil_ce, engine.pk.peek("flumazenil").state.c1)
    nal_eff = max(0.0, engine.state.naloxone_ce, engine.pk.peek("naloxone").state.c1)
    mb_ce = float(engine.state.methylene_blue_ce)
    remim_tol = float(pk_remim.moaas_tolerance_factor)
    cached = getattr(engine, "_induction_proj_cache", None)
    if cached is not None and tci_sig == (0.0, 0.0) and circ_ok:
        (
            c_time, c_horizon, c_action_len, c_tci_sig, c_fast_sig,
            c_param_sig, c_state_sig, c_c1_sig, c_t_loc,
        ) = cached
        dt_elapsed = sim_time - c_time
        if (
            0.0 < dt_elapsed < 2.0
            and c_action_len == action_len
            and c_tci_sig == tci_sig
            and c_horizon >= req_horizon + dt_elapsed - 1e-9
            and 0.30 * c_c1_sig[0] - 1e-6 <= pk_prop.state.c1 <= c_c1_sig[0] + 1e-6
            and 0.30 * c_c1_sig[1] - 1e-6 <= pk_eto.state.c1 <= c_c1_sig[1] + 1e-6
            and 0.30 * c_c1_sig[2] - 1e-6 <= pk_midaz.state.c1 <= c_c1_sig[2] + 1e-6
            and 0.30 * c_c1_sig[3] - 1e-6 <= pk_remim.state.c1 <= c_c1_sig[3] + 1e-6
            and 0.30 * c_c1_sig[4] - 1e-6 <= pk_ket.state.c1 <= c_c1_sig[4] + 1e-6
            and abs(pk_prop.effect_input_fraction - c_fast_sig[0]) < 0.02
            and abs(pk_remim.effect_input_fraction - c_fast_sig[1]) < 0.02
            and abs(pk_midaz.effect_input_fraction - c_fast_sig[2]) < 0.02
            and abs(circ_now - c_fast_sig[3]) < 0.05
            and abs(engine.state.mac_sevo - c_fast_sig[4]) < 0.05
            and abs(engine.state.mac_n2o - c_fast_sig[5]) < 0.05
            and abs(engine.state.opioid_ce - c_fast_sig[6]) < 0.10
            and abs(flum_eff - c_fast_sig[7]) < 0.05
            and abs(nal_eff - c_fast_sig[8]) < 0.05
            and abs(mb_ce - c_fast_sig[9]) < 0.05
            and abs(remim_tol - c_fast_sig[10]) < 0.02
            and (
                pk_prop._v1, pk_prop.v1_scale, pk_prop.cl1_scale, pk_prop._temp_dist_scale,
                pk_midaz._v1, pk_midaz.v1_scale, pk_midaz.cl1_scale,
                pk_remim._v1, pk_remim.v1_scale, pk_remim.cl1_scale,
            ) == c_fast_sig[11]
        ):
            if c_t_loc is None:
                return None
            shifted = max(0.0, c_t_loc - dt_elapsed)
            return shifted if shifted <= req_horizon + 1e-9 else None

    mb_prop_scale = (
        methylene_blue_propofol_ec50_scale(mb_ce)
        if mb_ce > 0.0
        else 1.0
    )
    mb_div = max(0.5, mb_prop_scale)
    prop_div = mb_div * engine.patient.pregnancy.propofol_c50_factor
    remim_denom = remim_tol
    if flum_eff > 0.0:
        remim_denom *= 1.0 + flum_eff / FLUMAZENIL_REMIMAZOLAM_KB_NG_ML

    tci_t_loc: float | None = None
    # Limit the TCI onset exception to active upward equilibration toward an
    # induction-level target after accounting for unbound fraction, pregnancy,
    # antagonism, and tolerance.
    if circ_ok and tci_prop is not None:
        prop_target = max(0.0, float(tci_prop.target))
        prop_eff_frac = max(0.0, float(pk_prop.effect_input_fraction))
        prop_ce_resp = max(0.0, float(pk_prop.state.ce_response))
        eff_prop_target = (prop_target * prop_eff_frac) / mb_div
        c50_prop = max(0.5, float(engine.bis.c50))
        if (
            prop_target > 0.0
            and prop_ce_resp < 0.85 * prop_target * prop_eff_frac
            and eff_prop_target >= 0.95 * c50_prop
        ):
            frac_rem = max(0.0, 1.0 - (prop_ce_resp / max(1e-6, mb_div * 0.95 * c50_prop)))
            tci_t_loc = 45.0 * frac_rem
    if circ_ok and tci_remim is not None:
        remim_target = max(0.0, float(tci_remim.target))
        remim_eff_frac = max(0.0, float(pk_remim.effect_input_fraction))
        remim_ce = max(0.0, float(pk_remim.state.ce))
        eff_remim_target = (remim_target * remim_eff_frac) / max(1.0, remim_denom)
        c50_remim = max(0.15, float(engine.remimazolam_c50))
        if (
            remim_target > 0.0
            and remim_ce < 0.85 * remim_target * remim_eff_frac
            and eff_remim_target >= 0.95 * c50_remim
        ):
            frac_rem = max(0.0, 1.0 - (remim_ce / max(1e-6, max(1.0, remim_denom) * 0.95 * c50_remim)))
            est_remim = 60.0 * frac_rem
            tci_t_loc = est_remim if tci_t_loc is None else min(tci_t_loc, est_remim)

    opioid_eff = engine.state.opioid_ce
    if opioid_eff > 0.0 and nal_eff > engine.state.naloxone_ce:
        opioid_eff *= naloxone_dose_ratio(engine) / (1.0 + nal_eff / NALOXONE_KB_NG_ML)
    midaz_div = (1.0 + flum_eff / FLUMAZENIL_KB_NG_ML) if flum_eff > 0.0 else 1.0
    remim_div = max(1.0, remim_denom)
    mac_sevo = engine.state.mac_sevo
    mac_n2o = engine.state.mac_n2o
    midaz_c50 = engine.midazolam_c50
    remim_c50 = engine.remimazolam_c50
    age_factor = engine.response.age_factor

    def _loc_at(prop_v: float, eto_v: float, midaz_v: float, remim_v: float, ket_v: float) -> float:
        hypnotic = hypnotic_equivalent(
            PROPOFOL_LOC_TRANSFER * (prop_v / prop_div),
            eto_v,
            midaz_v / midaz_div,
            midaz_c50,
            age_factor,
            mac_sevo=mac_sevo,
            ce_remimazolam=remim_v / remim_div,
            remimazolam_c50=remim_c50,
        )
        return engine.response.loss_of_response(
            hypnotic, opioid_eff,
            mac_sevo=mac_sevo, mac_n2o=mac_n2o,
            ce_ketamine=ket_v,
        )

    hyp_specs = (
        (pk_prop, "ce_response"),
        (pk_eto, "ce"),
        (pk_midaz, "ce"),
        (pk_remim, "ce"),
        (pk_ket, "ce"),
    )
    vals = [max(0.0, float(getattr(m.state, site, 0.0))) for m, site in hyp_specs]
    if _loc_at(*vals) > 0.60:
        return 0.0
    if not circ_ok:
        return None
    if tci_t_loc is not None and tci_t_loc <= req_horizon:
        return tci_t_loc

    fast_sig = (
        float(pk_prop.effect_input_fraction),
        float(pk_remim.effect_input_fraction),
        float(pk_midaz.effect_input_fraction),
        circ_now,
        float(mac_sevo),
        float(mac_n2o),
        float(engine.state.opioid_ce),
        flum_eff,
        nal_eff,
        mb_ce,
        remim_tol,
        (
            pk_prop._v1, pk_prop.v1_scale, pk_prop.cl1_scale, pk_prop._temp_dist_scale,
            pk_midaz._v1, pk_midaz.v1_scale, pk_midaz.cl1_scale,
            pk_remim._v1, pk_remim.v1_scale, pk_remim.cl1_scale,
        ),
    )
    param_sig = (
        round(prop_div, 4),
        round(midaz_div, 4),
        round(remim_div, 4),
        midaz_c50,
        remim_c50,
        round(opioid_eff, 3),
        round(mac_sevo, 3),
        round(mac_n2o, 3),
        action_len,
        tuple(
            (
                round(float(m.effect_input_fraction), 4),
                round(float(m.circulation), 3),
                m._v1,
                m._cl1,
                m._cl2,
                m._cl3,
                m.v1_scale,
                m.cl1_scale,
                m._temp_dist_scale,
                m._pending_hemo,
            )
            for m, _site in hyp_specs
        ),
    )
    c1_sig = (
        float(pk_prop.state.c1),
        float(pk_eto.state.c1),
        float(pk_midaz.state.c1),
        float(pk_remim.state.c1),
        float(pk_ket.state.c1),
    )
    state_sig = tuple(m._state_values(m.state) for m, _site in hyp_specs)
    if cached is not None:
        (
            _c_time, c_horizon, _c_action_len, c_tci_sig, _c_fast_sig,
            c_param_sig, c_state_sig, _c_c1_sig, c_t_loc,
        ) = cached
        if c_tci_sig == tci_sig and c_param_sig == param_sig and c_state_sig == state_sig and c_horizon >= req_horizon - 1e-9:
            return c_t_loc if (c_t_loc is not None and c_t_loc <= req_horizon + 1e-9) else None

    prepared: list[tuple[int, np.ndarray, np.ndarray, int, int | None, float]] = []
    any_rising = False
    for slot, (model, site) in enumerate(hyp_specs):
        if not model.has_mass():
            continue
        A, x, site_idx, tr_idx, eff_frac, rising = _pk_projection_prep(model, site)
        if A is None:
            continue
        if rising:
            any_rising = True
        prepared.append((slot, A, x, site_idx, tr_idx, eff_frac))
    # Pad short horizons slightly so 2 s time-advance cache reuse covers monitor ticks.
    eval_horizon = min(360.0, req_horizon + 4.0)
    if not any_rising:
        engine._induction_proj_cache = (
            sim_time, 360.0, action_len, tci_sig, fast_sig, param_sig, state_sig, c1_sig, None,
        )
        return None

    from anasim.core.numerics import expm

    dt_s = 2.0
    dt_min = dt_s / 60.0
    n_steps = max(1, min(180, math.ceil(eval_horizon / dt_s)))
    active: list[tuple[int, np.ndarray, np.ndarray, int, int | None, float]] = [
        (slot, expm(A * dt_min), x, site_idx, tr_idx, eff_frac)
        for slot, A, x, site_idx, tr_idx, eff_frac in prepared
    ]
    t_loc: float | None = None
    exhausted = False
    for step_idx in range(1, n_steps + 1):
        still_rising = False
        next_active: list[tuple[int, np.ndarray, np.ndarray, int, int | None, float]] = []
        for slot, F, x, site_idx, tr_idx, eff_frac in active:
            x = F @ x
            v = max(0.0, float(x[site_idx]))
            prev_v = vals[slot]
            if v > prev_v + 1e-12 or (
                tr_idx is not None
                and (float(x[tr_idx]) > v + 1e-12 or float(x[0]) * eff_frac > float(x[tr_idx]) + 1e-12)
            ):
                still_rising = True
            vals[slot] = v
            next_active.append((slot, F, x, site_idx, tr_idx, eff_frac))
        active = next_active
        if _loc_at(*vals) > 0.60:
            t_loc = step_idx * dt_s
            break
        if not still_rising:
            exhausted = True
            break
    cached_horizon = 360.0 if (t_loc is not None or exhausted) else n_steps * dt_s
    engine._induction_proj_cache = (
        sim_time, cached_horizon, action_len, tci_sig, fast_sig, param_sig, state_sig, c1_sig, t_loc,
    )
    if t_loc is not None and t_loc <= req_horizon + 1e-9:
        return t_loc
    return None


def _induction_in_progress(engine: SimulationEngine) -> bool:
    """Return whether active hypnotic bolus or TCI onset is projected to reach P(LOC) > 0.60."""
    return _time_to_induction_hypnosis(engine, max_horizon_s=360.0) is not None


@dataclass(frozen=True, slots=True)
class CompatibilityRule:
    """Declarative symmetric drug-crisis or infusion-threshold hazard rule.

    Evaluated symmetrically on runtime state transitions regardless of whether the
    drug/gas or the clinical crisis/threshold occurred first.
    """

    code: str
    message: str
    predicate: Callable[[SimulationEngine], bool]
    score_on_transition: bool = False
    clear_predicate: Callable[[SimulationEngine], bool] | None = None


def _drug_infusing(engine: SimulationEngine, *keys: str) -> bool:
    for k in keys:
        if engine.infusion_rates.get(k, 0.0) > 1e-9:
            return True
        tci = engine.tci.get(k)
        if tci is not None and tci.target > 1e-9:
            return True
    return False


def _volatile_flowing(engine: SimulationEngine) -> bool:
    if not engine.config.sevoflurane_enabled:
        return False
    if engine.vaporizer.state.setting > 1e-6 and engine.vaporizer.state.level > 0.0:
        return True
    return (
        engine.extracorporeal.is_active
        and engine.extracorporeal.state.sweep_sevo_percent > 1e-6
        and engine.extracorporeal.state.blood_flow_l_min > 1e-6
        and engine.extracorporeal.state.sweep_gas_l_min > 1e-6
    )


def _high_dose_epi_infusing(engine: SimulationEngine) -> bool:
    rate_s = engine.infusion_rates.get("epi", 0.0)
    return rate_s > 1e-9 and is_high_dose_epi_in_last(last_dosing_weight_kg(engine), rate_mcg_min=rate_s * 60.0)


def _large_propofol_infusing_in_last(engine: SimulationEngine) -> bool:
    if not (engine.toxicity.conduction_block >= 0.15 or engine.toxicity.contractility_loss >= 0.15):
        return False
    prop_tci = engine.tci.get("propofol")
    if prop_tci is not None and prop_tci.target > 1e-9:
        return is_large_propofol_in_last(engine, target_ug_ml=prop_tci.target)
    rate_s = engine.infusion_rates.get("propofol", 0.0)
    return is_large_propofol_in_last(
        engine,
        rate_mcg_kg_min=(rate_s * 60000.0 / last_dosing_weight_kg(engine)) if rate_s > 1e-9 else None,
    )


def _compatibility_rule_from_hazard(rule: _DrugHazardRule) -> CompatibilityRule:
    assert rule.ongoing_message is not None
    keys = rule.keys
    cond = rule.ongoing_condition or rule.condition
    extra = rule.ongoing_extra_infusing
    clear_cond = rule.clear_condition

    def _infusing(engine: SimulationEngine) -> bool:
        return _drug_infusing(engine, *keys) or (extra is not None and extra(engine))

    def _pred(engine: SimulationEngine) -> bool:
        return _infusing(engine) and cond(engine)

    clear_pred: Callable[[SimulationEngine], bool] | None = None
    if clear_cond is not None:
        def _clear(engine: SimulationEngine) -> bool:
            return not _infusing(engine) or clear_cond(engine)

        clear_pred = _clear

    return CompatibilityRule(
        code=rule.code,
        message=rule.ongoing_message,
        predicate=_pred,
        score_on_transition=rule.score_on_transition,
        clear_predicate=clear_pred,
    )


def _pred_volatile_in_mh(e: SimulationEngine) -> bool:
    return (e.malignant_hyperthermia.active or e.malignant_hyperthermia.susceptible) and _volatile_flowing(e)


def _pred_high_epi_in_last(e: SimulationEngine) -> bool:
    return e.event_active("last_crisis") and _high_dose_epi_infusing(e)


def _pred_prop_in_last_cv(e: SimulationEngine) -> bool:
    return e.event_active("last_crisis") and _large_propofol_infusing_in_last(e)


def _pred_n2o_in_pneumothorax(e: SimulationEngine) -> bool:
    return (
        e.circuit.fgf_n2o > 1e-6
        and (
            e.pneumothorax.active
            or e.pneumothorax.pleural_pressure_mmhg >= 1.5
            or e.pneumothorax.total_volume_l > 0.05
        )
    )


def _pred_n2o_in_vae(e: SimulationEngine) -> bool:
    return e.circuit.fgf_n2o > 1e-6 and (e.embolism.vae_active or e.embolism.vae_air_ml >= 2.0)


def _antimuscarinic_covers_neostigmine(e: SimulationEngine) -> bool:
    return (
        e.hemo._vagal_block >= 0.15
        or e._pk_atropine.state.c1 >= 0.5
        or e.pk.peek("glyco").state.c1 >= 0.5
        or (e._pk_neostigmine.state.c1 < 5.0 and e.state.neostigmine_ce < 5.0)
    )


def _pred_neostigmine_unopposed(e: SimulationEngine) -> bool:
    since = e._unopposed_neo_since
    if since is None:
        return False
    if _antimuscarinic_covers_neostigmine(e):
        e._unopposed_neo_since = None
        return False
    eval_time = e.state.time if e._compat_eval_time is None else e._compat_eval_time
    return (eval_time - since) >= 15.0 - 1e-9


def _clear_neostigmine_unopposed(e: SimulationEngine) -> bool:
    if e._unopposed_neo_since is None or _antimuscarinic_covers_neostigmine(e):
        e._unopposed_neo_since = None
        return True
    return False


def _pred_cpr_on_perfusing(e: SimulationEngine) -> bool:
    if not e.hemo.compressions or _in_arrest(e):
        e._cpr_perfusing_since = None
        return False
    eval_time = e.state.time if e._compat_eval_time is None else e._compat_eval_time
    if e._cpr_perfusing_since is None:
        e._cpr_perfusing_since = eval_time
        return False
    return (eval_time - e._cpr_perfusing_since) >= 10.0 - 1e-9


def _clear_cpr_on_perfusing(e: SimulationEngine) -> bool:
    if not e.hemo.compressions or _in_arrest(e):
        e._cpr_perfusing_since = None
        return True
    return False


def _pred_deferred_awake_nmb(e: SimulationEngine) -> bool:
    if not e._deferred_nmb_check:
        return False
    if _in_arrest(e) or loss_of_response(e, dex_sedation=False) >= 0.50:
        e._deferred_nmb_check = False
        return False
    twitch = nmba_twitch_fraction(e)
    if twitch >= 0.90 and not developing_neuromuscular_block(e):
        e._deferred_nmb_check = False
        return False
    if twitch < 0.80:
        t_loc = _time_to_induction_hypnosis(e, max_horizon_s=360.0)
        if t_loc is None:
            e._deferred_nmb_check = False
            return True
        deep_block = twitch < 0.50 or central_muscle_strength(e, include_magnesium=False) < 0.50
        if deep_block and (t_loc > 45.0 or e._paralyzed_awake_s >= 35.0):
            e._deferred_nmb_check = False
            return True
    return False


def _pred_cpb_low_act(e: SimulationEngine) -> bool:
    return e.extracorporeal.is_cpb and e.coagulation.state.act_s < 400.0


def _clear_cpb_low_act(e: SimulationEngine) -> bool:
    return not e.extracorporeal.is_cpb or e.coagulation.state.act_s >= 420.0


def _pred_neuraxial_in_tamponade(e: SimulationEngine) -> bool:
    return e.tamponade.pericardial_pressure_mmhg >= 10.0 and e.neuraxial.epidural_infusion_ml_hr > 0.0


def _clear_neuraxial_in_tamponade(e: SimulationEngine) -> bool:
    return e.tamponade.pericardial_pressure_mmhg < 8.0 or e.neuraxial.epidural_infusion_ml_hr <= 0.0


def _pred_async_pacing_competing(e: SimulationEngine) -> bool:
    return e.pacemaker.is_on and e.pacemaker.mode in ("voo", "doo") and e.pacemaker.status.async_competition


def _pred_awake_transcutaneous_pacing(e: SimulationEngine) -> bool:
    return (
        e.pacemaker.is_on
        and e.pacemaker.route == "transcutaneous"
        and e.pacemaker.status.delivering_spikes
        and e.pacemaker.output_ma >= 20.0
        and not _in_arrest(e)
        and loss_of_response(e, dex_sedation=False) < 0.5
    )


def _pred_pacing_in_vfib(e: SimulationEngine) -> bool:
    return e.pacemaker.is_on and e.pacemaker.output_ma > 0.0 and e.hemo.state.rhythm_type == RhythmType.VFIB


def _clear_deferred_awake_nmb(e: SimulationEngine) -> bool:
    return not e._deferred_nmb_check


def _pred_heparin_after_neuraxial(e: SimulationEngine) -> bool:
    if e.infusion_rates.get("heparin", 0.0) <= 1e-9:
        return False
    nx = e.neuraxial
    recent_neuraxial = (
        nx.last_procedure_time_s is not None
        and 0.0 <= e.state.time - nx.last_procedure_time_s < 3600.0
    )
    return recent_neuraxial or ((nx.epidural_catheter or nx.active) and e.extracorporeal.is_cpb)


COMPATIBILITY_RULES: tuple[CompatibilityRule, ...] = (
    CompatibilityRule(
        code="volatile_in_mh",
        message="Volatile anesthetic is running during malignant hyperthermia; turn off volatile delivery immediately and switch to non-triggering TIVA.",
        predicate=_pred_volatile_in_mh,
    ),
    *(
        _compatibility_rule_from_hazard(rule)
        for rule in _DRUG_HAZARD_RULES
        if rule.ongoing_message is not None
    ),
    CompatibilityRule(
        code="high_dose_epi_in_last",
        message="Epinephrine infusion exceeds LAST limits (> 0.25 mcg/kg/min); reduce epinephrine dosing during lipid rescue.",
        predicate=_pred_high_epi_in_last,
    ),
    CompatibilityRule(
        code="propofol_in_last_cv",
        message="High-dose propofol infusion is running during LAST cardiovascular compromise; reduce or stop propofol and treat seizures with benzodiazepines.",
        predicate=_pred_prop_in_last_cv,
    ),
    CompatibilityRule(
        code="n2o_in_pneumothorax",
        message="Nitrous oxide is flowing during an active pneumothorax; turn N₂O off immediately and switch to 100% O₂.",
        predicate=_pred_n2o_in_pneumothorax,
    ),
    CompatibilityRule(
        code="n2o_in_vae",
        message="Nitrous oxide is flowing during venous air embolism; turn N₂O off immediately and give 100% O₂.",
        predicate=_pred_n2o_in_vae,
    ),
    CompatibilityRule(
        code="neostigmine_unopposed",
        message="Neostigmine was given without an antimuscarinic (glycopyrrolate or atropine); co-administer an antimuscarinic to prevent severe muscarinic bradycardia and bronchospasm.",
        predicate=_pred_neostigmine_unopposed,
        score_on_transition=True,
        clear_predicate=_clear_neostigmine_unopposed,
    ),
    CompatibilityRule(
        code="cpb_low_act",
        message="ACT has fallen below 400 s during active cardiopulmonary bypass; administer additional IV heparin immediately to prevent oxygenator thrombosis.",
        predicate=_pred_cpb_low_act,
        clear_predicate=_clear_cpb_low_act,
        score_on_transition=True,
    ),
    CompatibilityRule(
        code="neuraxial_in_tamponade",
        message="Epidural local anesthetic infusion is running during cardiac tamponade; stop the infusion to preserve compensatory venoconstriction and SVR.",
        predicate=_pred_neuraxial_in_tamponade,
        clear_predicate=_clear_neuraxial_in_tamponade,
    ),
    CompatibilityRule(
        code="cpr_on_perfusing_patient",
        message="Chest compressions are continuing after return of perfusing circulation; pause compressions and reassess rhythm and pulse.",
        predicate=_pred_cpr_on_perfusing,
        clear_predicate=_clear_cpr_on_perfusing,
    ),
    CompatibilityRule(
        code="async_pacing_competing",
        message="Asynchronous pacing (VOO/DOO) is competing with organized intrinsic beats (R-on-T VF risk); switch to demand pacing (VVI/DDD).",
        predicate=_pred_async_pacing_competing,
    ),
    CompatibilityRule(
        code="awake_transcutaneous_pacing",
        message="Transcutaneous pacing is delivering shocks to a responsive patient; provide analgesia/sedation or turn pacing off if no longer needed.",
        predicate=_pred_awake_transcutaneous_pacing,
    ),
    CompatibilityRule(
        code="pacing_in_vfib",
        message="Temporary pacing cannot capture ventricular fibrillation; turn off pacing and defibrillate immediately.",
        predicate=_pred_pacing_in_vfib,
    ),
    CompatibilityRule(
        code="heparin_after_neuraxial",
        message="IV heparin infusion is running within 1 hour of neuraxial needle/catheter procedure or during CPB with an active neuraxial block/catheter (ASRA guidelines).",
        predicate=_pred_heparin_after_neuraxial,
    ),
    CompatibilityRule(
        code="awake_neuromuscular_block",
        message="Neuromuscular blockade developed without adequate hypnosis; deepen anesthesia immediately.",
        predicate=_pred_deferred_awake_nmb,
        clear_predicate=_clear_deferred_awake_nmb,
        score_on_transition=True,
    ),
)

_MONITORED_OVERLAP_INFUSIONS: tuple[str, ...] = tuple(dict.fromkeys((
    *(key for rule in _DRUG_HAZARD_RULES if rule.ongoing_message is not None for key in rule.keys),
    "epi",
    "heparin",
)))


def has_monitored_overlap_inputs(engine: SimulationEngine) -> bool:
    """Fast O(1) gate skipping compatibility scans when no monitored infusion, volatile, N2O, CPB, CPR, or pacing is active."""
    if (
        engine._unopposed_neo_since is not None
        or engine._cpr_perfusing_since is not None
        or engine._deferred_nmb_check
        or engine.hemo.compressions
        or engine.pacemaker.is_on
        or engine.extracorporeal.is_cpb
        or engine.event_active("last_crisis")
    ):
        return True
    if engine.circuit.fgf_n2o > 1e-6 or engine.neuraxial.epidural_infusion_ml_hr > 0.0:
        return True
    if (engine.malignant_hyperthermia.active or engine.malignant_hyperthermia.susceptible) and _volatile_flowing(engine):
        return True
    rates = engine.infusion_rates
    tci = engine.tci
    if tci:
        for key in _MONITORED_OVERLAP_INFUSIONS:
            if rates.get(key, 0.0) > 1e-9 or (key in tci and tci[key].target > 1e-9):
                return True
    else:
        for key in _MONITORED_OVERLAP_INFUSIONS:
            if rates.get(key, 0.0) > 1e-9:
                return True
    return False
