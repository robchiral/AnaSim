"""Case events, outcome tracking, hints, and debriefs for both practice modes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from anasim.core.action_log import (
    ACTION_ACT,
    ACTION_AIRWAY,
    ACTION_AIRWAY_TOOL,
    ACTION_BAG_MASK,
    ACTION_BLOOD_GAS,
    ACTION_CASE_ACTION,
    ACTION_CHEST_DECOMPRESS,
    ACTION_COAG_PANEL,
    ACTION_COMPRESSIONS,
    ACTION_COOLING,
    ACTION_DRUG_BOLUS,
    ACTION_EMBOLISM_TREAT,
    ACTION_ETT_DEPTH,
    ACTION_EXAM,
    ACTION_EXTRACORPOREAL,
    ACTION_FGF,
    ACTION_FLUID,
    ACTION_FONA,
    ACTION_GLUCOSE,
    ACTION_INFUSION_RATE,
    ACTION_INTUBATION_ATTEMPT,
    ACTION_LINE,
    ACTION_LIPID_INFUSION,
    ACTION_LUNG_ISOLATION,
    ACTION_MAGNESIUM_INFUSION,
    ACTION_NEURAXIAL,
    ACTION_O2_FLUSH,
    ACTION_OXYGEN_SUPPLY,
    ACTION_PACING,
    ACTION_PERICARDIOCENTESIS,
    ACTION_POSITION,
    ACTION_ROTEM,
    ACTION_SHOCK,
    ACTION_TCI_TARGET,
    ACTION_VAPORIZER,
    ACTION_VENTILATION,
    ActionRecord,
)
from anasim.core.drug_registry import get_drug_spec
from anasim.core.projection import is_arterial_mechanical_perfusing
from anasim.core.state import AirwayType

from .base import CaseOutcome, Scenario, effective_sao2

if TYPE_CHECKING:
    from anasim.core.clinical_actions import ActionFeedback
    from anasim.core.engine import SimulationEngine

PracticeMode = Literal["guided", "independent"]

SAFETY_REVIEW = {
    "awake_intubation": "Establish adequate anesthesia before attempting intubation.",
    "airway_reflexes_intact": "Give a neuromuscular blocker or deepen airway-reflex suppression before non-paralyzed tracheal intubation.",
    "laryngospasm_blocked": "Treat severe laryngospasm before attempting tracheal intubation.",
    "intubation_awareness": "Neuromuscular block does not establish hypnosis.",
    "awake_neuromuscular_block": "Establish hypnosis before administering a neuromuscular blocker.",
    "unsafe_airway_removal": "Confirm ventilation, neuromuscular recovery, and a safe anesthetic plane before removing the tube.",
    "ventilation_stopped": "Maintain assisted ventilation while the patient is apneic.",
    "shock_while_responsive": "Give sedation or anesthesia before cardioversion in a responsive patient.",
    "unsync_shock_perfusing": "Use synchronized cardioversion rather than an unsynchronized shock on a perfusing organized rhythm.",
    "stacked_shocks": "Resume chest compressions for a 2-minute CPR cycle between defibrillation shocks instead of stacking shocks.",
    "epinephrine_after_rosc": "After circulation returns, reassess rhythm and perfusion and switch to post-arrest care.",
    "succinylcholine_in_mh": "Avoid succinylcholine in malignant hyperthermia.",
    "volatile_in_mh": "Stop volatile anesthetics immediately in malignant hyperthermia and switch to non-triggering TIVA.",
    "ccb_in_mh": "Avoid calcium channel blockers during an active malignant hyperthermia crisis; treat hypermetabolism with dantrolene and manage persistent hypertension or tachyarrhythmias with esmolol or amiodarone.",
    "succinylcholine_in_hyperkalemia": "Avoid succinylcholine when serum potassium is elevated.",
    "protamine_on_bypass": "Avoid administering protamine while cardiopulmonary bypass or ECMO is actively running.",
    "protamine_without_heparin": "Avoid administering protamine without residual circulating heparin; excess free protamine paradoxically prolongs ACT, impairs platelets, and increases bleeding.",
    "lipid_on_extracorporeal": "When administering 20% lipid emulsion during ECMO or CPB, limit cumulative doses (>10 mL/kg increases circuit-fouling risk), prefer a separate IV line, and monitor circuit pressures, ACT, and triglycerides.",
    "cpb_low_act": "Verify therapeutic heparin anticoagulation (ACT ≥ 400–480 s) before initiating cardiopulmonary bypass.",
    "cpb_stop_while_clamped": "Release the aortic cross-clamp and confirm organized native cardiac recovery before stopping cardiopulmonary bypass.",
    "cpb_stop_during_washout": "Wait for residual cardioplegia to wash out and confirm organized native cardiac recovery before separating from cardiopulmonary bypass.",
    "pmp_volatile_delivery": "Polymethylpentene (PMP) oxygenators strongly limit volatile diffusion; maintain IV sedation to prevent awareness.",
    "insulin_in_hypoglycemia": "Check blood glucose and treat hypoglycemia before giving insulin.",
    "insulin_in_hypokalemia": "Check and replete low serum potassium before administering insulin.",
    "bicarbonate_in_alkalemia": "Avoid sodium bicarbonate when arterial pH is already alkalemic.",
    "bicarbonate_in_hypernatremia": "Check serum sodium before giving hypertonic sodium bicarbonate in hypernatremia.",
    "awake_sga": "Establish adequate anesthesia before inserting a supraglottic airway.",
    "awake_opa": "Insert an oropharyngeal airway only once the patient is unconscious.",
    "awake_fona": "Establish adequate anesthesia before performing a non-emergent surgical airway; reserve eFONA for CICO or failing oxygenation.",
    "fona_awareness": "Establish hypnosis when feasible before invasive airway procedures; neuromuscular block does not provide unconsciousness.",
    "fona_removal_blocked": "Maintain an emergency surgical airway (eFONA) once placed and await formal surgical conversion rather than removing it intraoperatively.",
    "repeated_laryngoscopy": "Limit laryngoscopic attempts (≤ 3) to avoid airway edema, bleeding, and CICO.",
    "unnecessary_fona": "Reserve emergency surgical airway (eFONA) for CICO or failing oxygenation.",
    "opioid_rigidity_blocked": "Treat opioid-induced glottic rigidity with a neuromuscular blocker or naloxone before attempting intubation.",
    "vasopressin_in_last": "Avoid vasopressin in local anesthetic systemic toxicity; it worsens pulmonary edema and resuscitation outcomes.",
    "beta_blocker_in_last": "Avoid beta-blockers during local anesthetic systemic toxicity.",
    "ccb_in_last": "Avoid calcium channel blockers during local anesthetic systemic toxicity.",
    "remimazolam_ringers_precipitation": "Flush balanced Ringer's solutions or give remimazolam through 0.9% NaCl or a dedicated IV line to avoid Y-site precipitation.",
    "remimazolam_ysite_precipitation": "Administer remimazolam through a dedicated lumen or 0.9% NaCl flush rather than Y-site mixing with incompatible neutral or alkaline IV drugs.",
    "lidocaine_in_last": "Avoid local anesthetics (including lidocaine, bupivacaine, or ropivacaine) during local anesthetic systemic toxicity.",
    "flumazenil_in_last": "Avoid flumazenil during local anesthetic systemic toxicity; it removes benzodiazepine seizure protection.",
    "high_dose_epi_in_last": "Use reduced epinephrine doses (≤ 1 mcg/kg) during LAST resuscitation.",
    "propofol_in_last_cv": "Avoid large propofol doses during LAST cardiovascular instability; treat seizures with benzodiazepines.",
    "magnesium_in_renal_impairment": "Monitor serum magnesium and reflexes closely or avoid magnesium sulfate in severe renal impairment.",
    "methylene_blue_max_dose": "Keep cumulative methylene blue at or below 7 mg/kg to avoid paradoxical methemoglobinemia and serotonin toxicity.",
    "dantrolene_max_dose": "Reconsider the malignant hyperthermia diagnosis if hypermetabolism persists after 10 mg/kg cumulative dantrolene.",
    "txa_max_dose": "Stay within cumulative tranexamic acid dosing ceilings (≤ 50 mg/kg, max 4 g) to avoid antifibrinolytic-induced seizures.",
    "txa_in_renal_impairment": "Reduce tranexamic acid maintenance or total dosing in renal impairment to limit drug accumulation and seizure risk.",
    "lipid_max_dose": "Keep cumulative 20% lipid emulsion at or below the ASRA 12 mL/kg upper limit.",
    "drug_model_ceiling": "Stay within clinically realistic drug dosing ranges rather than stacking extreme repeat doses.",
    "sugammadex_unnecessary": "Confirm neuromuscular block depth before giving additional sugammadex; doses after TOF ratio ≥ 90% are unnecessary.",
    "sugammadex_dose_low": "Match sugammadex dose to block depth: use 4 mg/kg for deep block (TOF count < 2) and 2 mg/kg once TOF count ≥ 2.",
    "sugammadex_dose_high": "Match sugammadex dose to block depth: moderate block (TOF count ≥ 2) requires 2 mg/kg rather than urgent-reversal dosing.",
    "neuraxial_coagulopathy": "Confirm hemostasis and guideline-recommended anticoagulant hold intervals before neuraxial needle placement or catheter removal.",
    "heparin_after_neuraxial": "Wait at least 1 hour after neuraxial needle placement or catheter removal before giving IV heparin, and avoid full CPB heparinization with an active neuraxial catheter.",
    "furosemide_in_hypokalemia": "Check and replete low serum potassium before giving a loop diuretic.",
    "furosemide_in_hypovolemia": "Assess intravascular volume and perfusion before giving furosemide during hypotension or hypovolemia.",
    "furosemide_ototoxicity_dose": "Avoid rapid high-dose IV furosemide boluses (≥160 mg) to reduce reversible or permanent ototoxicity risk.",
    "adenosine_in_copd": "Use caution with adenosine in COPD or reactive airway disease because A2B/mast-cell activation can trigger bronchospasm.",
    "adenosine_in_vtach": "Avoid adenosine for ventricular tachycardia; treat wide-complex regular tachycardia as VT unless SVT with aberrancy is established.",
    "adenosine_central_line": "Reduce the initial adenosine dose to 3 mg when injecting through a central venous line to avoid prolonged AV block.",
    "vasodilator_in_tamponade": "Avoid systemic vasodilators in cardiac tamponade; loss of compensatory venoconstriction and SVR precipitates acute obstructive collapse before drainage.",
    "diuretic_in_tamponade": "Avoid loop diuretics in cardiac tamponade; preload reduction worsens biventricular filling collapse before pericardial decompression.",
    "prone_airway_blocked": "Turn the patient supine before tracheal intubation or emergency front-of-neck access (eFONA); use an SGA only as a temporary prone bridge.",
    "prone_extubation_warning": "Return the patient supine before removing a tracheal tube or SGA so airway rescue remains immediately accessible.",
    "prone_unsecured_airway": "Secure the airway supine before turning the patient prone.",
    "sitting_cpr_blocked": "Keep the patient supine during chest compressions; effective CPR cannot be performed in the sitting position.",
    "cpr_on_perfusing_patient": "Confirm pulselessness before starting chest compressions on a patient with perfusing circulation.",
    "neuraxial_in_tamponade": "Avoid neuraxial sympathectomy during cardiac tamponade; loss of venous tone and SVR can precipitate obstructive arrest.",
    "neuraxial_in_severe_as": "Avoid abrupt neuraxial sympathectomy in severe aortic stenosis because SVR collapse impairs coronary perfusion across a fixed outflow obstruction.",
    "thrombolysis_in_hemorrhage": "Weigh systemic thrombolysis carefully against active hemorrhage; control bleeding or consider mechanical thrombectomy or VA ECMO.",
    "thrombolysis_with_epidural": "Avoid systemic thrombolysis when a neuraxial block or epidural catheter is active unless life-saving, due to spinal/epidural hematoma risk.",
    "n2o_in_pneumothorax": "Turn off nitrous oxide immediately during pneumothorax to prevent rapid closed-space gas expansion into tension physiology.",
    "n2o_in_vae": "Turn off nitrous oxide immediately during venous air embolism to prevent rapid expansion of intravascular air.",
    "n2o_in_phtn": "Avoid nitrous oxide in chronic pulmonary hypertension because it raises pulmonary vascular resistance.",
    "phenylephrine_in_phtn": "Prefer vasopressin or norepinephrine over phenylephrine in chronic pulmonary hypertension to avoid worsening RV afterload.",
    "vasodilator_in_severe_as": "Avoid systemic vasodilators in severe aortic stenosis; maintain SVR and coronary perfusion pressure across the fixed valve obstruction.",
    "labetalol_in_bronchospasm": "Avoid non-selective beta-blockers (labetalol) in severe COPD or active bronchospasm; prefer esmolol or calcium channel blockers.",
    "shock_nonshockable_rhythm": "Do not defibrillate non-shockable arrest rhythms (asystole or PEA); focus on high-quality CPR, epinephrine, and reversible causes.",
    "awake_transcutaneous_pacing": "Provide analgesia and sedation before or during non-emergent transcutaneous pacing in a responsive patient.",
    "async_pacing_competing": "Prefer demand pacing (VVI/DDD) over asynchronous pacing (VOO/DOO) in organized perfusing rhythms to avoid R-on-T ventricular fibrillation.",
    "pacing_in_vfib": "Defibrillate ventricular fibrillation immediately rather than attempting temporary cardiac pacing.",
    "dextrose_in_hyperglycemia": "Avoid concentrated IV dextrose boluses during severe hyperglycemia (glucose ≥ 250 mg/dL).",
    "neostigmine_deep_block": "Use sugammadex for deep rocuronium block (TOF count 0), or wait for recovery to minimal block (TOF ratio ≥ 40%) before giving neostigmine.",
    "neostigmine_moderate_block": "ASA 2023 guidelines recommend sugammadex over neostigmine for moderate or shallow rocuronium block (TOF count 1–3 or TOF ratio < 40%); if using neostigmine, wait for minimal block (TOF ratio ≥ 40%) and confirm TOF ratio ≥ 90% quantitatively.",
    "neostigmine_unnecessary": "Confirm residual non-depolarizing neuromuscular block (TOF < 90%) before giving neostigmine to avoid paradoxical weakness.",
    "neostigmine_unopposed": "Co-administer glycopyrrolate or atropine with neostigmine to prevent severe muscarinic bradycardia and bronchospasm.",
}


class CaseRun:
    def __init__(self, scenario: Scenario, engine: SimulationEngine, mode: PracticeMode):
        self.scenario, self.engine, self.mode = scenario, engine, mode
        self.started_at = engine.state.time
        engine.actions.begin_case(scenario.id, self.started_at)
        self.fired: set[str] = set()
        self.used_actions: set[str] = set()
        self.achieved_at: dict[str, float] = {}
        self._milestone_latched: set[str] = set()
        self.observations: list[dict] = []
        self.safety: list[dict] = []
        self.hints: list[dict] = []
        self.hint: str | None = None
        init_map = float(engine.state.map)
        self.lowest_map = init_map if math.isfinite(init_map) else math.inf
        init_sao2 = effective_sao2(engine)
        self.lowest_spo2 = init_sao2 if math.isfinite(init_sao2) else math.inf
        self.hypotension_s = self.hypoxemia_s = 0.0
        self._next_check = self.started_at
        self.report: dict | None = None
        self.before_step()
        self.observe(force=True)

    @property
    def elapsed(self) -> float:
        return self.engine.state.time - self.started_at

    def before_step(self) -> None:
        if self.report is not None:
            return
        for event in self.scenario.events:
            if (
                event.id not in self.fired
                and self.elapsed >= event.at - 1e-9
                and (event.when is None or event.when(self.engine))
            ):
                self.fired.add(event.id)
                event.apply(self.engine)
                cue_text = event.cue_for(self.engine)
                if cue_text:
                    self.observations.append({"time": self.elapsed, "text": cue_text})

    def observe(self, dt: float = 0.0, *, force: bool = False) -> None:
        if self.report is not None:
            return
        state = self.engine.state
        eff_sao2 = effective_sao2(self.engine)
        cur_map = float(state.map)
        if math.isfinite(cur_map):
            self.lowest_map = min(self.lowest_map, cur_map)
        if math.isfinite(eff_sao2):
            self.lowest_spo2 = min(self.lowest_spo2, eff_sao2)
        unperfused = (
            (not math.isfinite(cur_map) or cur_map < 65.0)
            or not (self.engine.spontaneous_circulation or is_arterial_mechanical_perfusing(self.engine))
        )
        self.hypotension_s += dt if unperfused else 0.0
        self.hypoxemia_s += dt if (not math.isfinite(eff_sao2) or eff_sao2 < 90.0) else 0.0
        if not force and state.time < self._next_check:
            return
        self._next_check = state.time + 0.5
        for outcome in self.scenario.outcomes:
            if outcome.on_action is not None:
                continue
            if outcome.milestone and outcome.id in self._milestone_latched:
                continue
            if outcome.check(self.engine):
                first_at = self.achieved_at.setdefault(outcome.id, self.elapsed)
                if outcome.milestone and (dt > 0.0 or self.elapsed > first_at + 1e-9):
                    self._milestone_latched.add(outcome.id)
            else:
                self.achieved_at.pop(outcome.id, None)

    def record_transition(self, action: str) -> None:
        """Evaluate outcomes tied to this action at the moment it occurs."""
        if self.report is not None:
            return
        for outcome in self.scenario.outcomes:
            if outcome.on_action == action:
                if outcome.check(self.engine):
                    self.achieved_at[outcome.id] = self.elapsed
                else:
                    self.achieved_at.pop(outcome.id, None)

    def record_safety(self, feedback: ActionFeedback) -> None:
        if self.report is not None:
            return
        for item in feedback.all_items():
            self.safety.append({
                "time": self.elapsed,
                "code": item.code,
                "text": item.message,
                "blocked": bool(item.blocked),
            })

    def act(self, action_id: str) -> None:
        if self.report is not None:
            raise ValueError("The case has ended")
        action = next((a for a in self.scenario.actions if a.id == action_id), None)
        if action is None:
            raise ValueError(f"Unknown case action: {action_id!r}")
        if action_id in self.used_actions or not action.available(self.engine):
            raise ValueError("This case action is not currently available")
        self.engine.actions.record(self.engine.state.time, ACTION_CASE_ACTION, label=action_id)
        action.apply(self.engine)
        self.used_actions.add(action_id)
        self.observe(force=True)

    def _needs_hint(self, outcome: CaseOutcome) -> bool:
        if outcome.id in self.achieved_at:
            return False
        if outcome.exempt_when is not None and outcome.exempt_when(self.engine):
            return False
        if outcome.on_action is None:
            return True
        if outcome.on_action == "extubation" and self.engine.state.airway_mode in (AirwayType.MASK, AirwayType.NONE):
            return False
        return not outcome.check(self.engine)

    def request_hint(self) -> str:
        if self.report is not None:
            return self.hint or ""
        self.observe(force=True)
        cue_events = [event for event in self.scenario.events if event.cue]
        silent_events = [event for event in self.scenario.events if not event.cue]
        passive_ids = (
            "ventilation",
            "stability",
            "stabilized",
            "avoided_contraindicated",
            "o2_100",
            "stopped_n2o",
        )
        if silent_events:
            silent_onset = min(event.at for event in silent_events)
            early_treatment = bool(self.used_actions) or any(
                o.id not in passive_ids
                and not o.id.startswith("avoided_")
                and o.id in self.achieved_at
                and self.achieved_at[o.id] >= silent_onset
                for o in self.scenario.outcomes
            )
            awaiting_onset = (
                bool(cue_events)
                and not self.observations
                and (not self.fired or not early_treatment)
            )
        else:
            early_treatment = bool(self.used_actions) or any(
                o.id not in passive_ids
                and not o.id.startswith("avoided_")
                and o.id in self.achieved_at
                for o in self.scenario.outcomes
            )
            awaiting_onset = (
                bool(cue_events)
                and not self.observations
                and not early_treatment
                and any(event.id not in self.fired for event in cue_events)
            )
        if awaiting_onset:
            text = "Watch the monitors as the case progresses."
        else:
            override = (
                self.scenario.hint_override(self.engine)
                if self.scenario.hint_override is not None
                else None
            )
            if override is not None:
                text = override
            else:
                pending = next((o for o in self.scenario.outcomes if self._needs_hint(o)), None)
                text = pending.review if pending is not None else "Reassess the patient, then end the case when ready."
        self.hint = text
        self.hints.append({"time": self.elapsed, "text": text})
        return text

    def snapshot(self) -> dict:
        return {
            "mode": self.mode,
            "complete": self.report is not None,
            "briefing": self.scenario.briefing,
            "observations": self.observations,
            "actions": self._listed_actions(),
            "hint": self.hint,
            "debrief": self.report,
        }

    def _listed_actions(self) -> list[dict]:
        """Show available actions, and keep used ones as disabled confirmations."""
        listed = []
        for action in self.scenario.actions:
            used = action.id in self.used_actions
            if used or action.available(self.engine):
                listed.append({"id": action.id, "label": action.completed_label if used else action.label,
                               "enabled": self.report is None and not used})
        return listed

    def finish(self, reason: str) -> dict:
        if self.report is not None:
            return self.report
        self.observe(force=True)
        outcomes = []
        missed_reviews = []
        for o in self.scenario.outcomes:
            achieved = o.id in self.achieved_at
            exempt = (not achieved) and bool(o.exempt_when is not None and o.exempt_when(self.engine))
            outcomes.append({
                "id": o.id,
                "label": o.label,
                "achieved": achieved,
                "exempt": exempt,
                "time": self.achieved_at.get(o.id),
            })
            if not achieved and not exempt:
                missed_reviews.append(o.review)
        points = list(dict.fromkeys(
            [SAFETY_REVIEW.get(event["code"], event["text"]) for event in self.safety]
            + missed_reviews
        ))[:3]
        self.report = {
            "name": self.scenario.name, "mode": self.mode, "reason": reason,
            "duration": self.elapsed, "hints_used": len(self.hints),
            "outcomes": outcomes, "safety_events": list(self.safety), "learning_points": points,
            "physiology": {
                "lowest_map": round(self.lowest_map) if math.isfinite(self.lowest_map) else 0,
                "lowest_spo2": round(self.lowest_spo2) if math.isfinite(self.lowest_spo2) else 0,
                "hypotension_s": round(self.hypotension_s), "hypoxemia_s": round(self.hypoxemia_s),
            },
            "timeline": self._timeline(),
        }
        return self.report

    def _timeline(self) -> list[dict]:
        # Cues describe case events; case actions describe the learner's response to them.
        timeline = [{**item, "kind": "observation"} for item in self.observations]
        completed = {action.id: action.completed_label for action in self.scenario.actions}
        for record in self.engine.actions.since_case():
            text = completed[record.label] if record.action == ACTION_CASE_ACTION else _describe(record)
            if text is not None:
                timeline.append({"time": record.time - self.started_at, "text": text, "kind": "action"})
        timeline.extend({**item, "kind": "hint"} for item in self.hints)
        timeline.extend({**item, "kind": "safety"} for item in self.safety)
        return sorted(timeline, key=lambda item: item["time"])


_FLUID_LABELS = {
    "crystalloid": "lactated Ringer's",
    "plasmalyte": "Plasma-Lyte",
    "saline": "0.9% saline",
    "colloid": "5% albumin",
    "albumin": "5% albumin",
    "blood": "PRBC",
    "ffp": "FFP",
    "platelets": "platelets",
    "cryoprecipitate": "cryoprecipitate",
    "lipid": "20% lipid emulsion",
    "d5w": "D5W",
}


def _describe(record: ActionRecord) -> str | None:
    """Return timeline text for a learner control action."""
    action, label, amount = record.action, record.label, record.amount
    if action in {ACTION_DRUG_BOLUS, ACTION_INFUSION_RATE, ACTION_TCI_TARGET}:
        if label == "sugammadex":
            return f"Sugammadex {amount:.0f} mg given"
        if label == "calcium_chloride":
            return f"Calcium chloride {amount:g} mg given"
        if label == "sodium_bicarbonate":
            return f"Sodium bicarbonate {amount:g} mEq given"
        if label == "magnesium_sulfate":
            return f"Magnesium sulfate {amount:g} g given"
        if label == "albuterol":
            puff_unit = "puff" if amount == 1 else "puffs"
            return f"Albuterol MDI {amount:g} {puff_unit} given"
        spec = get_drug_spec(label)
        if action == ACTION_DRUG_BOLUS:
            return f"{spec.generic_name} {amount:g} {spec.bolus_unit} given"
        delivery = "infusion" if action == ACTION_INFUSION_RATE else "TCI"
        if amount <= 0:
            return f"{spec.generic_name} {delivery} stopped"
        unit = spec.rate_unit if action == ACTION_INFUSION_RATE else spec.tci_unit
        return f"{spec.generic_name} {delivery} {amount:g} {unit}"
    if action == ACTION_FLUID:
        if label == "d50w":
            return f"{amount:g} mL D50W ({amount * 0.5:g} g) started"
        if label == "d10w":
            return f"{amount:g} mL D10W ({amount * 0.1:g} g) started"
        fluid = _FLUID_LABELS.get(label, label)
        return f"{amount:g} mL {fluid} started"
    if action == ACTION_LIPID_INFUSION:
        return f"20% lipid emulsion infusion {amount:g} mL/min" if amount > 0 else "Lipid emulsion infusion stopped"
    if action == ACTION_MAGNESIUM_INFUSION:
        return f"Magnesium sulfate infusion {amount:g} g/hr" if amount > 0 else "Magnesium sulfate infusion stopped"
    if action == ACTION_BLOOD_GAS:
        site_labels = {
            "right_radial": "right radial",
            "femoral": "femoral",
            "pre_oxy": "pre-oxygenator",
            "post_oxy": "post-oxygenator",
        }
        site = site_labels.get(label)
        return f"Blood gas drawn ({site})" if site else "Arterial blood gas drawn"
    if action == ACTION_ACT:
        return f"ACT drawn ({amount:.0f} s)"
    if action == ACTION_COAG_PANEL:
        return f"Coagulation panel drawn (INR {amount:.2f})"
    if action == ACTION_ROTEM:
        return f"ROTEM drawn (EXTEM A10 {amount:.0f} mm)"
    if action == ACTION_GLUCOSE:
        return f"Point-of-care glucose checked ({amount:.0f} mg/dL)"
    if action == ACTION_EXAM:
        domain, _, summary = label.partition(":")
        domain_labels = {
            "neuro": "Neuro exam",
            "chest": "Chest exam",
            "circulation": "Pulse & skin exam",
            "cardiac": "Heart & echo exam",
            "neuraxial": "Neuraxial exam",
        }
        prefix = domain_labels.get(domain, "Patient exam")
        return f"{prefix}: {summary}" if summary else prefix
    if action == ACTION_OXYGEN_SUPPLY:
        supply_labels = {
            "connected": "Oxygen supply connected",
            "disconnected": "Oxygen supply disconnected",
            "pipeline_connected": f"O₂ pipeline connected ({amount:.0f} psig)",
            "pipeline_disconnected": "O₂ pipeline disconnected",
            "cylinder_open": f"O₂ backup cylinder opened ({amount:.0f} psig)",
            "cylinder_closed": "O₂ backup cylinder closed",
            "cylinder_replaced": f"O₂ backup cylinder replaced ({amount:.0f} psig)",
        }
        return supply_labels.get(label, f"Oxygen supply: {label}")
    if action == ACTION_PACING:
        mode, _, route = label.partition(":")
        if mode == "off" or amount <= 0:
            return "Temporary pacemaker turned off"
        return f"Temporary pacing {mode.upper()} ({route}) at {amount:g}/min"
    if action == ACTION_EXTRACORPOREAL:
        labels = {
            "start_vv_ecmo": f"VV ECMO started ({amount:g} L/min)",
            "start_va_ecmo": f"VA ECMO started ({amount:g} L/min)",
            "start_cpb": f"Cardiopulmonary bypass started ({amount:g} L/min)",
            "stop": "Extracorporeal support stopped",
            "flow": f"Pump blood flow {amount:g} L/min",
            "sweep": f"Sweep gas {amount:g} L/min",
            "fio2": f"Sweep FiO₂ {amount * 100.0:.0f}%",
            "fco2": f"Sweep CO₂ {amount * 100.0:g}%",
            "sevo": f"Oxygenator sevoflurane {amount:g}%",
            "heater_cooler": f"Heater-cooler {amount:g} °C" if amount > 0 else "Heater-cooler off",
            "venous_clamp": f"CPB venous line {amount * 100.0:.0f}% open",
            "cross_clamp_on": "Aortic cross-clamp applied",
            "cross_clamp_off": "Aortic cross-clamp released",
            "cardioplegia_on": "Cardioplegia arrest started",
            "cardioplegia_off": "Cardioplegia arrest stopped",
            "cardioplegia_stop": "Cardioplegia infusion stopped",
            "lv_vent": f"LV vent {amount:g} L/min",
            "bg_alpha_stat": "Blood-gas strategy: alpha-stat",
            "bg_ph_stat": "Blood-gas strategy: pH-stat",
        }
        if label in labels:
            return labels[label]
        if label.startswith("cardioplegia_"):
            desc = label.removeprefix("cardioplegia_").replace("_", " ")
            return f"Cardioplegia started ({desc}, {amount:g} mL)" if amount > 0 else f"Cardioplegia ({desc})"
        if label.startswith("reservoir_"):
            kind = label.removeprefix("reservoir_")
            reservoir_fluid = _FLUID_LABELS.get(kind, kind)
            return f"Added {amount:g} mL {reservoir_fluid} to CPB reservoir"
        return f"Extracorporeal: {label}"
    if action == ACTION_VAPORIZER:
        return f"{label} {amount:g}%" if amount > 0 else f"{label} off"
    if action == ACTION_INTUBATION_ATTEMPT:
        tech_names = {
            "vl": "video laryngoscopy",
            "vl_bougie": "VL + bougie",
            "fiberoptic": "flexible bronchoscopy",
        }
        if label.startswith("failed"):
            tech = label.split(":", 1)[1] if ":" in label else ""
            return f"Intubation unsuccessful ({tech_names[tech]})" if tech in tech_names else "Intubation unsuccessful"
        if label.startswith("esophageal"):
            tech = label.split(":", 1)[1] if ":" in label else ""
            return f"Esophageal intubation ({tech_names[tech]})" if tech in tech_names else "Esophageal intubation"
        tech = label.split(":", 1)[1] if ":" in label else ""
        return f"Tracheal tube placed ({tech_names[tech]})" if tech in tech_names else "Tracheal tube placed"
    if action == ACTION_AIRWAY_TOOL:
        tool_labels = {
            "opa_on": "Oral airway (OPA) inserted",
            "opa_off": "Oral airway (OPA) removed",
            "two_hand_on": "Two-handed jaw-thrust mask technique started",
            "two_hand_off": "Two-handed jaw-thrust mask technique stopped",
            "sga_failed": "SGA placement unsuccessful",
        }
        return tool_labels.get(label, f"Airway tool: {label}")
    if action == ACTION_FONA:
        return (
            "Emergency cricothyrotomy (eFONA) not performed"
            if label == "failed"
            else "Emergency cricothyrotomy (eFONA) performed"
        )
    if action == ACTION_CHEST_DECOMPRESS:
        return "Chest decompression (needle/tube thoracostomy) performed"
    if action == ACTION_ETT_DEPTH:
        return (
            f"ETT repositioned to {amount:.1f} cm"
            if label in {"reposition", "repositioned"}
            else f"ETT depth set to {amount:.1f} cm"
        )
    if action == ACTION_LUNG_ISOLATION:
        if label == "nondep_cpap":
            return (
                f"Non-dependent lung CPAP set to {amount:g} cmH₂O"
                if amount > 0
                else "Non-dependent lung CPAP turned off"
            )
        if label == "nondep_reinflate":
            return "Non-dependent lung reinflated"
        if label.endswith(":mainstem"):
            return "Lung isolation stopped (ETT remains in right mainstem)"
        if label in {"bilateral", "none:none"}:
            return "Lung isolation stopped (bilateral ventilation)"
        return f"Lung isolation: {label.replace(':', ' ')}"
    if action == ACTION_PERICARDIOCENTESIS:
        if label == "drainage_completed":
            return f"Pericardial drainage completed ({amount:.0f} mL removed)"
        if label == "surgical_window":
            return "Surgical pericardial window created"
        if label == "pericardiocentesis_drain":
            return "Pericardiocentesis drain placed"
        if label == "pericardiocentesis_tap":
            return (
                f"Pericardiocentesis aspiration ordered ({amount:.0f} mL)"
                if amount >= 1.0
                else "Pericardiocentesis aspiration performed"
            )
        return "Pericardiocentesis performed"
    if action == ACTION_EMBOLISM_TREAT:
        if label == "thrombolysis":
            return "Systemic thrombolysis administered for massive PE"
        if label == "vae_aspirate":
            return (
                f"CVC air aspiration performed ({amount:.0f} mL removed)"
                if amount >= 1.0
                else "CVC air aspiration attempted (no significant air returned)"
            )
        return f"Embolism treatment: {label}"
    if action == ACTION_NEURAXIAL:
        if label.startswith("spinal:"):
            parts = label.split(":")
            drug = parts[1] if len(parts) > 1 else "bupivacaine"
            bar = parts[2] if len(parts) > 2 else "hyperbaric"
            return f"Spinal {bar} {drug} {amount:g} mg administered"
        if label.startswith("epidural_bolus:"):
            drug = (
                label.split(":", 1)[1]
                .replace("_epi", " + epinephrine")
                .replace("_it", " (intrathecal)")
            )
            return f"Epidural bolus {amount:g} mL {drug}"
        if label.startswith("epidural_rate:"):
            return f"Epidural infusion {amount:g} mL/hr" if amount > 0 else "Epidural infusion stopped"
        if label == "epidural_catheter_on":
            return "Epidural catheter placed"
        if label == "epidural_catheter_off":
            return "Epidural catheter removed"
        if label.startswith("check_level:"):
            lvl = label.split(":", 1)[1]
            return f"Neuraxial block level checked ({lvl})"
        return f"Neuraxial: {label}"
    if action == ACTION_AIRWAY and label not in {"ETT", "FONA"}:  # Placement appears as the intubation or eFONA action.
        return "Airway disconnected" if label == "None" else f"Airway connection: {label}"
    if action == ACTION_LINE:
        line_labels = {
            "arterial_on": "Arterial line placed",
            "arterial_off": "Arterial line removed",
            "arterial_zero_heart": "Arterial line zeroed at heart",
            "arterial_zero_brain": "Arterial line zeroed at brain (EAM)",
            "central_on": "Central line placed",
            "central_off": "Central line removed",
        }
        return line_labels.get(label, f"Line: {label}")
    if action == ACTION_BAG_MASK and label == "breath":
        return "Manual breath delivered"
    if action in {ACTION_BAG_MASK, ACTION_VENTILATION}:
        source = "Bag ventilation" if action == ACTION_BAG_MASK else "Ventilator"
        return f"{source} {'started' if label == 'on' else 'stopped'}"
    if action == ACTION_O2_FLUSH:
        return "O₂ flush delivered"
    if action == ACTION_FGF:
        return f"{label.upper()} flow {amount:g} L/min"
    if action == ACTION_COMPRESSIONS:
        return f"Chest compressions {'started' if label == 'on' else 'stopped'}"
    if action == ACTION_COOLING:
        return f"Surface cooling {'started' if label == 'on' else 'stopped'}"
    if action == ACTION_POSITION:
        return f"Position: {label.replace('_', ' ')}"
    if action == ACTION_SHOCK:
        return f"{'Synchronized shock' if label == 'synchronized' else 'Shock'} {amount:g} J delivered"
    return None
