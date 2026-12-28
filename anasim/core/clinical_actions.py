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
from anasim.core.drug_registry import DRUGS_BY_KEY
from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.core.runtime import is_perfusing
from anasim.core.state import AirwayType
from anasim.monitors.neuromuscular import DETECTION_THRESHOLD
from anasim.patient.pd import hypnotic_equivalent
from anasim.patient.pd.anesthesia import (
    PROPOFOL_LOC_TRANSFER,
    hypothermia_narcosis_fraction,
)
from anasim.patient.pd.nmba import magnesium_muscle_strength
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


def is_large_propofol_in_last(
    engine: SimulationEngine,
    *,
    bolus_mg: float | None = None,
    rate_mcg_kg_min: float | None = None,
    target_ug_ml: float | None = None,
) -> bool:
    """Return whether a propofol dose exceeds conservative cardiovascular limits during LAST."""
    weight = max(1.0, float(engine.patient.weight))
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


def _in_arrest(engine: SimulationEngine) -> bool:
    if is_arterial_mechanical_perfusing(engine):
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
    sao2_eff = (
        engine.state.upper_sao2
        if (engine.extracorporeal.is_arterial_support or engine.resp.has_regional_arterial_pools)
        else engine.state.sao2
    )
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
    if min(engine.state.tof, 100.0 * nmba_twitch_fraction(engine), 100.0 * mg_strength) < 90.0:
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
    """Warn if positioning prone without a secured airway."""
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
    _ = rate_bpm
    pacer = engine.pacemaker
    eff_mode = (pacer.mode if mode is None else str(mode)).strip().lower()
    eff_route = (pacer.route if route is None else str(route)).strip().lower()
    eff_output = pacer.output_ma if output_ma is None else float(output_ma)
    if eff_mode == "off" or not math.isfinite(eff_output) or eff_output <= 0.0:
        return None
    warnings: list[ActionFeedback] = []
    if engine.hemo.rhythm_type == RhythmType.VFIB:
        warnings.append(ActionFeedback(
            "pacing_in_vfib",
            "Temporary pacing cannot capture ventricular fibrillation; prioritize immediate defibrillation and CPR.",
        ))
    if not _in_arrest(engine):
        if eff_route == "transcutaneous" and eff_output >= 20.0:
            unconscious, _ = _responsiveness(engine)
            if unconscious < 0.5:
                warnings.append(ActionFeedback(
                    "awake_transcutaneous_pacing",
                    "Transcutaneous pacing is painful in a responsive patient; provide analgesia and sedation unless emergent.",
                ))
        if eff_mode in ("voo", "doo") and engine.hemo.rhythm_type in (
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
    if _in_arrest(engine):
        rhythm_now = engine.hemo.rhythm_type
        if rhythm_now not in (RhythmType.VFIB, RhythmType.VTACH):
            return ActionFeedback(
                "shock_nonshockable_rhythm",
                "Non-shockable arrest rhythm (asystole or PEA); continue high-quality CPR and treat reversible causes rather than defibrillating.",
            )
        if not synchronized:
            shocks = [
                r for r in engine.actions.since_case(ACTION_SHOCK, labels=("unsynchronized",))
                if engine._last_rosc_time < r.time <= engine.state.time
            ]
            if shocks and (engine.state.time - shocks[-1].time) < 60.0:
                return ActionFeedback(
                    "stacked_shocks",
                    "Resume chest compressions for a full 2-minute CPR cycle between shocks rather than stacking defibrillation attempts.",
                )
        return None
    unconscious, _ = _responsiveness(engine)
    warnings: list[ActionFeedback] = []
    if unconscious < 0.5:
        warnings.append(ActionFeedback(
            "shock_while_responsive",
            "Shock delivered to a responsive patient.",
        ))
    hemo_rhythm = engine.hemo.state.rhythm_type
    organized_perfusing = (
        hemo_rhythm in (RhythmType.SINUS, RhythmType.SINUS_BRADY, RhythmType.AFIB, RhythmType.SVT)
        or (hemo_rhythm == RhythmType.VTACH and is_perfusing(engine))
    )
    if not synchronized and organized_perfusing:
        warnings.append(ActionFeedback(
            "unsync_shock_perfusing",
            "Use synchronized cardioversion rather than an unsynchronized shock on a perfusing organized rhythm to avoid R-on-T ventricular fibrillation.",
        ))
    return combine_feedback(*warnings)


LAST_MAX_EPI_BOLUS_MCG_KG = 1.0
LAST_MAX_EPI_RATE_MCG_KG_MIN = 0.25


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


def check_sugammadex_dose(engine: SimulationEngine, mg_per_kg: float) -> ActionFeedback | None:
    """Return dose-selection feedback for sugammadex based on block depth and recovery status."""
    if not math.isfinite(mg_per_kg) or mg_per_kg <= 0.0:
        return None
    sync_pk_state(engine)
    roc_pk = engine.pk["roc"].state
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
        if nmba_twitch_fraction(engine) < 0.90 or engine.state.tof < 90.0:
            return ActionFeedback(
                "sugammadex_unnecessary",
                "No residual rocuronium block remains; sugammadex does not reverse "
                "depolarizing (succinylcholine) paralysis.",
            )
        if engine.state.twitch < 90.0:
            return ActionFeedback(
                "sugammadex_unnecessary",
                "No residual rocuronium block remains; sugammadex does not reverse "
                "non-steroidal neuromuscular weakness.",
            )
        return ActionFeedback(
            "sugammadex_unnecessary",
            "No rocuronium block is present; sugammadex is unnecessary.",
        )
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
    nmba_t1_pct = 100.0 * t1
    # During onset, plasma rocuronium can still drive T1 below the recovery threshold.
    developing = (
        roc_pk.c1 > ce_t1
        and nmj.twitch_block(roc_pk.c1, muscle_sevo, muscle_n2o) > 0.10
    )
    tof_count = sum(1 for i in range(4) if t1 * (ratio ** (i / 3.0)) >= DETECTION_THRESHOLD)
    if developing and tof_count >= 2:
        return None
    if nmba_t1_pct >= 90.0 and roc_tof >= 90.0:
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
            msg = (
                "Neuromuscular recovery is already complete (TOF ratio ≥ 90%); "
                "additional sugammadex is unnecessary."
            )
        return ActionFeedback("sugammadex_unnecessary", msg)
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
    warnings: list[ActionFeedback] = []
    if engine.event_active("last_crisis"):
        if key == "vaso":
            warnings.append(ActionFeedback(
                "vasopressin_in_last",
                "Vasopressin is contraindicated in local anesthetic systemic toxicity; it worsens pulmonary edema, lactic acidosis, and resuscitation outcomes.",
            ))
        if key in {"esmolol", "labetalol"}:
            warnings.append(ActionFeedback(
                "beta_blocker_in_last",
                "Beta-blockers are avoided in local anesthetic systemic toxicity and can precipitate cardiovascular collapse.",
            ))
        if key in {"nicardipine", "clevidipine"}:
            warnings.append(ActionFeedback(
                "ccb_in_last",
                "Calcium channel blockers are avoided in local anesthetic systemic toxicity and can worsen myocardial depression and cardiovascular collapse.",
            ))
        if key in {"lidocaine", "bupivacaine", "ropivacaine"}:
            warnings.append(ActionFeedback(
                "lidocaine_in_last",
                "Avoid local anesthetics (including lidocaine, bupivacaine, or ropivacaine) during LAST; sodium-channel blockade is additive.",
            ))
        if key == "flumazenil":
            warnings.append(ActionFeedback(
                "flumazenil_in_last",
                "Flumazenil reverses benzodiazepine seizure protection and lowers the seizure threshold during LAST.",
            ))
        if key == "epi" and is_high_dose_epi_in_last(
            engine.patient.weight,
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
                        (rate_per_s * 60000.0 / max(1.0, float(engine.patient.weight)))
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
    if key == "phenyl" and engine.patient.pulmonary_hypertension:
        warnings.append(ActionFeedback(
            "phenylephrine_in_phtn",
            "Phenylephrine constricts the pulmonary vasculature (alpha-1) and can worsen right ventricular afterload in chronic pulmonary hypertension; vasopressin or norepinephrine preserves the PVR/SVR ratio better.",
        ))
    if key in {"nitroglycerin", "nicardipine", "clevidipine"} and engine.patient.aortic_stenosis:
        warnings.append(ActionFeedback(
            "vasodilator_in_severe_as",
            "Arteriolar or venous vasodilators drop SVR and coronary perfusion pressure across a fixed outflow obstruction in severe aortic stenosis and risk acute myocardial ischemia.",
        ))
    if key == "labetalol" and (engine.patient.copd_severity >= 0.6 or engine.state.bronchospasm >= 0.25):
        warnings.append(ActionFeedback(
            "labetalol_in_bronchospasm",
            "Non-selective beta-2 blockade with labetalol can worsen bronchospasm in severe COPD or active reactive airways; prefer a beta-1-selective agent (esmolol) or a calcium channel blocker.",
        ))
    if key == "magnesium_sulfate" and engine.patient.renal_function <= 0.45:
        warnings.append(ActionFeedback(
            "magnesium_in_renal_impairment",
            "Magnesium is cleared exclusively by the kidneys; severe renal impairment risks hypermagnesemic respiratory and cardiac toxicity.",
        ))
    if key == "methylene_blue":
        cum_mb = engine.methemoglobin.cumulative_mb_mg_kg
        added_mg_kg = (amount / engine.patient.weight) if (amount is not None and amount > 0.0) else 0.0
        if (amount is not None and cum_mb + added_mg_kg > 7.0 + 1e-9) or (
            amount is None and cum_mb >= 7.0 - 1e-9
        ):
            warnings.append(ActionFeedback(
                "methylene_blue_max_dose",
                "Methylene blue held: cumulative dose exceeds 7 mg/kg (risk of paradoxical methemoglobinemia and serotonin toxicity).",
                blocked=True,
            ))
    if key == "dantrolene":
        limit_mg = 10.0 * max(1.0, engine.patient.weight)
        total_dant = engine.dantrolene_total_mg
        if (amount is not None and total_dant + amount > limit_mg + 1e-6) or (
            amount is None and total_dant >= limit_mg - 1e-6
        ):
            warnings.append(ActionFeedback(
                "dantrolene_max_dose",
                f"Dantrolene held: cumulative dose exceeds the 10 mg/kg ({limit_mg:.0f} mg) MHAUS ceiling; reconsider the diagnosis if hypermetabolism persists.",
                blocked=True,
            ))
    if key == "txa":
        limit_mg = max(2000.0, min(4000.0, 50.0 * max(1.0, engine.patient.weight)))
        total_txa = engine.txa_total_mg
        if (amount is not None and total_txa + amount > limit_mg + 1e-6) or (
            amount is None and total_txa >= limit_mg - 1e-6
        ):
            warnings.append(ActionFeedback(
                "txa_max_dose",
                f"Tranexamic acid held: cumulative dose exceeds the {limit_mg:.0f} mg ceiling (high-dose seizure risk).",
                blocked=True,
            ))
        if engine.patient.renal_function <= 0.45:
            warnings.append(ActionFeedback(
                "txa_in_renal_impairment",
                "Tranexamic acid is predominantly renally cleared and accumulates in renal impairment, increasing seizure risk; reduce the maintenance infusion or total dose.",
            ))
    if key == "protamine" and engine.extracorporeal.is_active:
        warnings.append(ActionFeedback(
            "protamine_on_bypass",
            "Protamine held while extracorporeal circulation is running; separate from bypass before reversing heparin.",
            blocked=True,
        ))
    if key == "lipid":
        # Neal 2018 Table 5: lean/ideal body weight basis (consistent with engine.toxicity.weight).
        w = max(1.0, engine.toxicity.weight)
        committed_ml_kg = (
            engine.toxicity.cumulative_lipid_ml_kg
            + sum(inf.remaining_ml for inf in engine.pending_infusions if inf.label == "lipid") / w
        )
        added_ml_kg = (amount / w) if (amount is not None and amount > 0.0) else 0.0
        if (
            engine.toxicity.lipid_overload
            or committed_ml_kg >= 12.0 - 1e-6
            or (added_ml_kg > 0.0 and committed_ml_kg + added_ml_kg > 12.0 + 1e-6)
        ):
            warnings.append(ActionFeedback(
                "lipid_max_dose",
                "20% lipid emulsion held: cumulative dose exceeds the ASRA 12 mL/kg ceiling (fat-overload, pancreatitis, and laboratory-interference risk).",
                blocked=True,
            ))
        if engine.extracorporeal.is_active:
            warnings.append(ActionFeedback(
                "lipid_on_extracorporeal",
                "Concurrent 20% lipid emulsion during extracorporeal circulation risks lipid agglutination, oxygenator fouling, and circuit thrombosis (especially >10 mL/kg cumulative); prefer a separate IV line and monitor circuit pressures, ACT, and plasma triglycerides.",
            ))
    if key == "insulin":
        if engine.glucose.arterial_glucose_mg_dl < 70.0:
            warnings.append(ActionFeedback(
                "insulin_in_hypoglycemia",
                "Insulin given during hypoglycemia (glucose < 70 mg/dL) risks severe neuroglycopenia.",
            ))
        if engine.state.potassium < 3.5:
            warnings.append(ActionFeedback(
                "insulin_in_hypokalemia",
                "Insulin shifts potassium intracellularly and can worsen hypokalemia (K⁺ < 3.5 mmol/L).",
            ))
    if key == "furosemide":
        if engine.tamponade.pericardial_pressure_mmhg >= 10.0:
            warnings.append(ActionFeedback(
                "diuretic_in_tamponade",
                "Diuretics deplete venous preload in cardiac tamponade and can precipitate acute circulatory collapse.",
            ))
        if engine.state.potassium < 3.5:
            warnings.append(ActionFeedback(
                "furosemide_in_hypokalemia",
                "Furosemide increases urinary potassium loss and can worsen hypokalemia (K⁺ < 3.5 mmol/L).",
            ))
        if engine.hemo._volume_deficit_fraction > 0.10 or engine.state.map < 65.0:
            warnings.append(ActionFeedback(
                "furosemide_in_hypovolemia",
                "Furosemide during hypovolemia or hypotension can worsen preload depletion and renal perfusion.",
            ))
        if amount is not None and amount >= 160.0 - 1e-6:
            warnings.append(ActionFeedback(
                "furosemide_ototoxicity_dose",
                "Rapid high-dose IV furosemide boluses (≥160 mg) carry ototoxicity risk; administer slowly (≤4 mg/min).",
            ))
    if key == "adenosine":
        if engine.patient.copd_severity > 0.0:
            warnings.append(ActionFeedback(
                "adenosine_in_copd",
                "Adenosine can precipitate acute bronchospasm in COPD or reactive airway disease; have inhaled albuterol ready.",
            ))
        if engine.hemo.rhythm_type == RhythmType.VTACH:
            warnings.append(ActionFeedback(
                "adenosine_in_vtach",
                "Adenosine does not terminate ventricular tachycardia and can destabilize irregular wide-complex rhythms.",
            ))
        if engine.config.central_line_enabled and (amount is None or amount >= 5.0 - 1e-6):
            warnings.append(ActionFeedback(
                "adenosine_central_line",
                "Central venous adenosine delivery increases cardiac potency and AV-block duration; consider a reduced 3 mg initial bolus.",
            ))
    if key == "sodium_bicarbonate":
        ph_check = (
            regional_arterial_gases(engine, "upper")[3]
            if abs(engine.state.ph - engine.resp.state.ph) < 1e-4
            else engine.state.ph
        )
        if ph_check > 7.50:
            warnings.append(ActionFeedback(
                "bicarbonate_in_alkalemia",
                "Sodium bicarbonate given during alkalemia (pH > 7.50) worsens metabolic alkalosis and hypocalcemia.",
            ))
        if engine.state.sodium > 155.0:
            warnings.append(ActionFeedback(
                "bicarbonate_in_hypernatremia",
                "Hypertonic 8.4% sodium bicarbonate (1000 mEq/L Na⁺) can worsen severe hypernatremia (Na⁺ > 155 mmol/L).",
            ))
    if key in {"nitroglycerin", "nicardipine", "clevidipine"} and engine.tamponade.pericardial_pressure_mmhg >= 10.0:
        warnings.append(ActionFeedback(
            "vasodilator_in_tamponade",
            "Vasodilators abolish compensatory vasoconstriction in cardiac tamponade and can precipitate cardiovascular collapse.",
        ))
    if key in {"nicardipine", "clevidipine"}:
        if (
            engine.malignant_hyperthermia.active
            or engine.state.dantrolene_ce > 0.05
            or engine.pk["dantrolene"].state.c1 > 0.05
        ):
            warnings.append(ActionFeedback(
                "ccb_in_mh",
                "Avoid calcium channel blockers (including nicardipine and clevidipine) during active malignant hyperthermia or dantrolene therapy; CCBs are ineffective for MH, can precipitate hyperkalemia and cardiovascular collapse with dantrolene (especially non-dihydropyridines), and dihydropyridines may promote skeletal-muscle Ca²⁺ release.",
            ))
    if key == "clevidipine" and engine.extracorporeal.is_active:
        warnings.append(ActionFeedback(
            "lipid_on_extracorporeal",
            "Clevidipine is formulated in a 20% lipid emulsion (0.2 g fat/mL) and adds to circuit lipid load during extracorporeal circulation (especially alongside propofol); monitor oxygenator pressures, ACT, and plasma triglycerides.",
        ))
    # Hofmann 2024: alkaline/neutral IV drugs precipitate on simulated Y-site mixing with acidic remimazolam (pH 3.44).
    remim_ysite_incompat = {"sodium_bicarbonate", "furosemide", "txa", "heparin", "insulin"}
    if key == "remimazolam":
        if any(inf.label in {"crystalloid", "plasmalyte"} for inf in engine.pending_infusions):
            warnings.append(ActionFeedback(
                "remimazolam_ringers_precipitation",
                "Remimazolam precipitates on Y-site co-infusion with lactated or acetate-buffered balanced crystalloids; flush the line or administer via 0.9% NaCl or a dedicated lumen.",
            ))
        if any(
            engine.infusion_rates.get(drug_k, 0.0) > 0.0 or drug_k in engine.tci
            for drug_k in remim_ysite_incompat
        ):
            warnings.append(ActionFeedback(
                "remimazolam_ysite_precipitation",
                "Remimazolam precipitates on Y-site co-infusion with neutral or alkaline IV drugs (furosemide, sodium bicarbonate, tranexamic acid, heparin, insulin); flush with 0.9% NaCl or use a dedicated lumen.",
            ))
    elif key in remim_ysite_incompat and (
        engine.infusion_rates.get("remimazolam", 0.0) > 0.0 or "remimazolam" in engine.tci
    ):
        warnings.append(ActionFeedback(
            "remimazolam_ysite_precipitation",
            "Remimazolam precipitates on Y-site co-infusion with neutral or alkaline IV drugs (furosemide, sodium bicarbonate, tranexamic acid, heparin, insulin); flush with 0.9% NaCl or use a dedicated lumen.",
        ))
    if key == "succinylcholine":
        if engine.malignant_hyperthermia.active or engine.malignant_hyperthermia.susceptible:
            warnings.append(ActionFeedback(
                "succinylcholine_in_mh",
                "Succinylcholine is contraindicated in malignant hyperthermia.",
            ))
        if engine.state.potassium >= 5.5:
            warnings.append(ActionFeedback(
                "succinylcholine_in_hyperkalemia",
                "Succinylcholine risks hyperkalemic cardiac arrest when serum potassium is elevated.",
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
        pk_model = engine.pk[key]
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
    """Return depth, necessity, and antimuscarinic pairing advisories for neostigmine."""
    sync_pk_state(engine)
    roc_pk = engine.pk["roc"].state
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
    warnings: list[ActionFeedback] = []
    if not roc_exposed:
        warnings.append(ActionFeedback(
            "neostigmine_unnecessary",
            "No non-depolarizing (rocuronium) block is present; neostigmine is unnecessary and can cause paradoxical muscle weakness.",
        ))
    else:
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
        if 100.0 * t1 >= 90.0 and roc_tof >= 90.0:
            warnings.append(ActionFeedback(
                "neostigmine_unnecessary",
                "Neuromuscular recovery is already complete (TOF ratio ≥ 90%); neostigmine is unnecessary and can cause paradoxical weakness.",
            ))
        elif tof_count < 2:
            warnings.append(ActionFeedback(
                "neostigmine_deep_block",
                "Neostigmine is ineffective during deep neuromuscular block (TOF count < 2); wait for spontaneous recovery (TOF count ≥ 2) or use sugammadex.",
            ))
    if (
        engine.hemo._vagal_block < 0.15
        and engine._pk_atropine.state.c1 < 0.5
        and engine.pk["glyco"].state.c1 < 0.5
    ):
        warnings.append(ActionFeedback(
            "neostigmine_unopposed",
            "Administer an antimuscarinic (glycopyrrolate or atropine) with neostigmine to prevent severe muscarinic bradycardia and bronchospasm.",
        ))
    return combine_feedback(*warnings)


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
    if engine.glucose.arterial_glucose_mg_dl >= 250.0 and (
        kind == "d50w" or (kind == "d10w" and (volume_ml is None or volume_ml >= 250.0))
    ):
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
    if engine.infusion_rates.get("protamine", 0.0) > 1e-9:
        warnings.append(ActionFeedback(
            "protamine_on_bypass",
            "Perfusionist holds bypass: stop the active protamine infusion before starting extracorporeal circulation.",
            blocked=True,
        ))
    if (
        engine.lipid_infusion_ml_min > 1e-9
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
    if engine.state.heparin_u_ml > 0.10 or (engine.state.heparin_u_ml > 0.02 and coag.act_s >= 160.0):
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


def _induction_in_progress(engine: SimulationEngine) -> bool:
    """Recognize an induction bolus or active induction TCI onset before effect-site concentration rises.

    Used only to delay the awake-block warning; intubation checks ignore it.
    """
    circ_ok = engine.hemo.circulation_fraction() > 0.0
    flum_eff = max(0.0, engine.state.flumazenil_ce, engine.pk["flumazenil"].state.c1)
    mb_prop_scale = (
        methylene_blue_propofol_ec50_scale(engine.state.methylene_blue_ce)
        if engine.state.methylene_blue_ce > 0.0
        else 1.0
    )
    remim_denom = engine._pk_remimazolam.moaas_tolerance_factor
    if flum_eff > 0.0:
        remim_denom *= 1.0 + flum_eff / FLUMAZENIL_REMIMAZOLAM_KB_NG_ML

    # Limit the TCI onset exception to active upward equilibration toward an
    # induction-level target after accounting for antagonism and tolerance.
    if circ_ok and "propofol" in engine.tci:
        prop_target = max(0.0, float(engine.tci["propofol"].target))
        prop_ce_resp = max(0.0, float(engine._pk_propofol.state.ce_response))
        eff_prop_target = prop_target / max(0.5, mb_prop_scale)
        if (
            prop_target > 0.0
            and prop_ce_resp < 0.85 * prop_target
            and eff_prop_target >= 0.95 * max(0.5, float(engine.bis.c50))
        ):
            return True
    if circ_ok and "remimazolam" in engine.tci:
        remim_target = max(0.0, float(engine.tci["remimazolam"].target))
        remim_ce = max(0.0, float(engine._pk_remimazolam.state.ce))
        eff_remim_target = remim_target / max(1.0, remim_denom)
        if (
            remim_target > 0.0
            and remim_ce < 0.85 * remim_target
            and eff_remim_target >= 0.95 * max(0.15, float(engine.remimazolam_c50))
        ):
            return True

    prop_c1 = max(0.0, engine.pk["propofol"].state.c1) / max(0.5, mb_prop_scale)
    midaz_c1 = max(0.0, engine.pk["midazolam"].state.c1)
    remim_c1 = max(0.0, engine.pk["remimazolam"].state.c1)
    if midaz_c1 > 0.0 and flum_eff > 0.0:
        midaz_c1 /= 1.0 + flum_eff / FLUMAZENIL_KB_NG_ML
    if remim_c1 > 0.0 and remim_denom > 1.0:
        remim_c1 /= remim_denom
    opioid_eff = engine.state.opioid_ce
    nal_eff = max(0.0, engine.state.naloxone_ce, engine.pk["naloxone"].state.c1)
    if opioid_eff > 0.0 and nal_eff > engine.state.naloxone_ce:
        opioid_eff *= naloxone_dose_ratio(engine) / (1.0 + nal_eff / NALOXONE_KB_NG_ML)
    hypnotic = hypnotic_equivalent(
        PROPOFOL_LOC_TRANSFER * prop_c1,
        engine.pk["etomidate"].state.c1,
        midaz_c1,
        engine.midazolam_c50,
        engine.response.age_factor,
        mac_sevo=engine.state.mac_sevo,
        ce_remimazolam=remim_c1,
        remimazolam_c50=engine.remimazolam_c50,
    )
    return engine.response.loss_of_response(
        hypnotic, opioid_eff,
        mac_sevo=engine.state.mac_sevo, mac_n2o=engine.state.mac_n2o,
        ce_ketamine=engine.pk["ketamine"].state.c1,
    ) > 0.9


@dataclass(frozen=True, slots=True)
class CompatibilityRule:
    """Declarative symmetric drug-crisis or infusion-threshold hazard rule.

    Evaluated symmetrically on runtime state transitions regardless of whether the
    drug/gas or the clinical crisis/threshold occurred first.
    """

    code: str
    message: str
    predicate: Callable[[SimulationEngine], bool]
    blocked: bool = False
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
    return rate_s > 1e-9 and is_high_dose_epi_in_last(engine.patient.weight, rate_mcg_min=rate_s * 60.0)


def _large_propofol_infusing_in_last(engine: SimulationEngine) -> bool:
    if not (engine.toxicity.conduction_block >= 0.15 or engine.toxicity.contractility_loss >= 0.15):
        return False
    rate_s = engine.infusion_rates.get("propofol", 0.0)
    prop_tci = engine.tci.get("propofol")
    return is_large_propofol_in_last(
        engine,
        rate_mcg_kg_min=(rate_s * 60000.0 / max(1.0, float(engine.patient.weight))) if rate_s > 1e-9 else None,
        target_ug_ml=(prop_tci.target if prop_tci is not None and prop_tci.target > 1e-9 else None),
    )


def _pred_volatile_in_mh(e: SimulationEngine) -> bool:
    return (e.malignant_hyperthermia.active or e.malignant_hyperthermia.susceptible) and _volatile_flowing(e)


def _pred_ccb_in_mh(e: SimulationEngine) -> bool:
    return (
        (e.malignant_hyperthermia.active or e.state.dantrolene_ce > 0.05 or e.pk["dantrolene"].state.c1 > 0.05)
        and _drug_infusing(e, "nicardipine", "clevidipine")
    )


def _pred_vaso_in_last(e: SimulationEngine) -> bool:
    return e.event_active("last_crisis") and _drug_infusing(e, "vaso")


def _pred_bb_in_last(e: SimulationEngine) -> bool:
    return e.event_active("last_crisis") and _drug_infusing(e, "esmolol", "labetalol")


def _pred_ccb_in_last(e: SimulationEngine) -> bool:
    return e.event_active("last_crisis") and _drug_infusing(e, "nicardipine", "clevidipine")


def _pred_la_in_last(e: SimulationEngine) -> bool:
    return (
        e.event_active("last_crisis")
        and (
            _drug_infusing(e, "lidocaine", "bupivacaine", "ropivacaine")
            or e.neuraxial.epidural_infusion_ml_hr > 0.0
        )
    )


def _pred_high_epi_in_last(e: SimulationEngine) -> bool:
    return e.event_active("last_crisis") and _high_dose_epi_infusing(e)


def _pred_prop_in_last_cv(e: SimulationEngine) -> bool:
    return e.event_active("last_crisis") and _large_propofol_infusing_in_last(e)


def _pred_vasodilator_in_tamponade(e: SimulationEngine) -> bool:
    return (
        e.tamponade.pericardial_pressure_mmhg >= 10.0
        and _drug_infusing(e, "nitroglycerin", "nicardipine", "clevidipine")
    )


def _pred_diuretic_in_tamponade(e: SimulationEngine) -> bool:
    return e.tamponade.pericardial_pressure_mmhg >= 10.0 and _drug_infusing(e, "furosemide")


def _pred_labetalol_in_bronchospasm(e: SimulationEngine) -> bool:
    return e.state.bronchospasm >= 0.25 and _drug_infusing(e, "labetalol")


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


def _pred_insulin_in_hypoglycemia(e: SimulationEngine) -> bool:
    return _drug_infusing(e, "insulin") and e.glucose.arterial_glucose_mg_dl < 70.0


def _pred_insulin_in_hypokalemia(e: SimulationEngine) -> bool:
    return _drug_infusing(e, "insulin") and e.state.potassium < 3.5


def _pred_furosemide_in_hypokalemia(e: SimulationEngine) -> bool:
    return _drug_infusing(e, "furosemide") and e.state.potassium < 3.5


def _pred_furosemide_in_hypovolemia(e: SimulationEngine) -> bool:
    return (
        _drug_infusing(e, "furosemide")
        and (e.hemo._volume_deficit_fraction > 0.10 or e.state.map < 65.0)
    )


def _clear_labetalol_in_bronchospasm(e: SimulationEngine) -> bool:
    return not _drug_infusing(e, "labetalol") or e.state.bronchospasm < 0.18


def _clear_insulin_in_hypoglycemia(e: SimulationEngine) -> bool:
    return not _drug_infusing(e, "insulin") or e.glucose.arterial_glucose_mg_dl >= 75.0


def _clear_insulin_in_hypokalemia(e: SimulationEngine) -> bool:
    return not _drug_infusing(e, "insulin") or e.state.potassium >= 3.6


def _clear_furosemide_in_hypokalemia(e: SimulationEngine) -> bool:
    return not _drug_infusing(e, "furosemide") or e.state.potassium >= 3.6


def _clear_furosemide_in_hypovolemia(e: SimulationEngine) -> bool:
    return (
        not _drug_infusing(e, "furosemide")
        or (e.hemo._volume_deficit_fraction <= 0.08 and e.state.map >= 68.0)
    )


COMPATIBILITY_RULES: tuple[CompatibilityRule, ...] = (
    CompatibilityRule(
        code="volatile_in_mh",
        message="Volatile anesthetic is running during malignant hyperthermia; turn off volatile delivery immediately and switch to non-triggering TIVA.",
        predicate=_pred_volatile_in_mh,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="ccb_in_mh",
        message="Calcium channel blocker infusion is running during active malignant hyperthermia or dantrolene therapy; stop the CCB immediately.",
        predicate=_pred_ccb_in_mh,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="vasopressin_in_last",
        message="Vasopressin infusion is running during local anesthetic systemic toxicity; stop vasopressin immediately.",
        predicate=_pred_vaso_in_last,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="beta_blocker_in_last",
        message="Beta-blocker infusion is running during local anesthetic systemic toxicity; stop the beta-blocker immediately.",
        predicate=_pred_bb_in_last,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="ccb_in_last",
        message="Calcium channel blocker infusion is running during local anesthetic systemic toxicity; stop the CCB immediately.",
        predicate=_pred_ccb_in_last,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="lidocaine_in_last",
        message="Local anesthetic infusion is running during LAST; stop all local anesthetic infusions immediately.",
        predicate=_pred_la_in_last,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="high_dose_epi_in_last",
        message="Epinephrine infusion exceeds LAST limits (> 0.25 mcg/kg/min); reduce epinephrine dosing during lipid rescue.",
        predicate=_pred_high_epi_in_last,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="propofol_in_last_cv",
        message="High-dose propofol infusion is running during LAST cardiovascular compromise; reduce or stop propofol and treat seizures with benzodiazepines.",
        predicate=_pred_prop_in_last_cv,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="vasodilator_in_tamponade",
        message="Systemic vasodilator infusion is running during cardiac tamponade; stop vasodilators to preserve compensatory vasoconstriction.",
        predicate=_pred_vasodilator_in_tamponade,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="diuretic_in_tamponade",
        message="Loop diuretic infusion is running during cardiac tamponade; stop furosemide to preserve venous preload.",
        predicate=_pred_diuretic_in_tamponade,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="labetalol_in_bronchospasm",
        message="Labetalol infusion is running during active bronchospasm; consider stopping non-selective beta-2 blockade.",
        predicate=_pred_labetalol_in_bronchospasm,
        score_on_transition=False,
        clear_predicate=_clear_labetalol_in_bronchospasm,
    ),
    CompatibilityRule(
        code="n2o_in_pneumothorax",
        message="Nitrous oxide is flowing during an active pneumothorax; turn N₂O off immediately and switch to 100% O₂.",
        predicate=_pred_n2o_in_pneumothorax,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="n2o_in_vae",
        message="Nitrous oxide is flowing during venous air embolism; turn N₂O off immediately and give 100% O₂.",
        predicate=_pred_n2o_in_vae,
        score_on_transition=False,
    ),
    CompatibilityRule(
        code="insulin_in_hypoglycemia",
        message="Insulin infusion is running during hypoglycemia (glucose < 70 mg/dL); stop insulin and give IV dextrose.",
        predicate=_pred_insulin_in_hypoglycemia,
        score_on_transition=True,
        clear_predicate=_clear_insulin_in_hypoglycemia,
    ),
    CompatibilityRule(
        code="insulin_in_hypokalemia",
        message="Insulin infusion is running during hypokalemia (K⁺ < 3.5 mmol/L); check and replete potassium.",
        predicate=_pred_insulin_in_hypokalemia,
        score_on_transition=True,
        clear_predicate=_clear_insulin_in_hypokalemia,
    ),
    CompatibilityRule(
        code="furosemide_in_hypokalemia",
        message="Furosemide infusion is running during hypokalemia (K⁺ < 3.5 mmol/L); hold diuretic and replete potassium.",
        predicate=_pred_furosemide_in_hypokalemia,
        score_on_transition=True,
        clear_predicate=_clear_furosemide_in_hypokalemia,
    ),
    CompatibilityRule(
        code="furosemide_in_hypovolemia",
        message="Furosemide infusion is running during hypovolemia or hypotension; hold diuretic and reassess volume status.",
        predicate=_pred_furosemide_in_hypovolemia,
        score_on_transition=True,
        clear_predicate=_clear_furosemide_in_hypovolemia,
    ),
)

_MONITORED_OVERLAP_INFUSIONS = (
    "vaso", "esmolol", "labetalol", "nicardipine", "clevidipine",
    "lidocaine", "bupivacaine", "ropivacaine", "epi", "propofol",
    "nitroglycerin", "furosemide", "insulin",
)


def has_monitored_overlap_inputs(engine: SimulationEngine) -> bool:
    """Fast O(1) gate skipping compatibility scans when no monitored infusion, volatile, or N2O is active."""
    if engine.circuit.fgf_n2o > 1e-6 or engine.neuraxial.epidural_infusion_ml_hr > 0.0:
        return True
    if (engine.malignant_hyperthermia.active or engine.malignant_hyperthermia.susceptible) and _volatile_flowing(engine):
        return True
    rates = engine.infusion_rates
    tci = engine.tci
    for key in _MONITORED_OVERLAP_INFUSIONS:
        if rates.get(key, 0.0) > 1e-9:
            return True
        if key in tci and tci[key].target > 1e-9:
            return True
    return False


def evaluate_active_compatibility_rules(engine: SimulationEngine) -> list[ActionFeedback]:
    """Return all currently triggered CompatibilityRule items for engine."""
    if not has_monitored_overlap_inputs(engine):
        return []
    hits: list[ActionFeedback] = []
    for rule in COMPATIBILITY_RULES:
        if rule.predicate(engine):
            hits.append(ActionFeedback(
                rule.code,
                rule.message,
                blocked=rule.blocked,
                score_safety=rule.score_on_transition,
            ))
    return hits
