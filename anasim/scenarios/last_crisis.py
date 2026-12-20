"""Local anesthetic systemic toxicity (LAST) crisis scenario from intravascular bupivacaine."""

import math

from anasim.core.action_log import (
    ACTION_DRUG_BOLUS,
    ACTION_EVENT_START,
    ACTION_EXTRACORPOREAL,
    ACTION_FLUID,
    ACTION_INFUSION_RATE,
    ACTION_LIPID_INFUSION,
    ACTION_NEURAXIAL,
    ACTION_TCI_TARGET,
    ActionRecord,
)
from anasim.core.clinical_actions import is_high_dose_epi_in_last
from anasim.core.monitors import display_int
from anasim.core.projection import (
    assisted_positive_pressure,
    circuit_connected,
    is_arterial_mechanical_perfusing,
)
from anasim.patient.pk_models import janmahasatian_ffm

from .base import (
    CaseEvent,
    CaseOutcome,
    Scenario,
    ScenarioStep,
    action_taken_in_case,
    create_observe_step,
    effective_sao2,
    format_unmet_int,
    full_cpb_bypass,
    is_circulating,
    monitor_value,
    patient_stable,
    require_map_at_least,
    require_oxygen_flow,
    require_oxygenation,
)


def _setup_last_crisis(engine) -> None:
    """Awake patient with an epidural catheter in place just before a surgical top-up bolus."""
    engine.place_epidural(True)
    engine.set_fgf(10.0, 0.0, 0.0)
    engine.set_apl_valve(20.0)


def _trigger_last_crisis(engine) -> None:
    """Deliver accidental intravascular 0.5% bupivacaine scaled to lean mass (12 mL / 60 mg at 70 kg M)."""
    p = engine.patient
    ffm = janmahasatian_ffm(p.weight, p.height, p.sex == "male")
    vol_ml = round(max(6.0, min(22.0, 12.0 * (ffm / 54.5))), 1)
    engine.give_epidural_bolus(
        drug="bupivacaine",
        volume_ml=vol_ml,
        concentration_pct=0.5,
        accidental_intravascular=True,
    )


def _last_onset_reached(engine) -> bool:
    return (
        action_taken_in_case(engine, ACTION_EVENT_START, "last_crisis")
        and (
            engine.state.convulsions
            or engine.toxicity.conduction_block >= 0.25
            or engine.state.map < 72.0
        )
    )


def _infusion_delivered(rates: tuple[ActionRecord, ...], now: float, minimum_rate: float) -> bool:
    """A rate must run for positive simulation time before it counts."""
    end = now
    for record in reversed(rates):
        if record.amount >= minimum_rate and record.time < end:
            return True
        end = record.time
    return False


def _benzodiazepine_given(engine) -> bool:
    boluses = engine.actions.since_event("last_crisis", ACTION_DRUG_BOLUS, labels=("midazolam",))
    infusions = engine.actions.since_event("last_crisis", ACTION_INFUSION_RATE, labels=("midazolam",))
    bolus_total = sum(r.amount for r in boluses if r.amount > 0.0)
    return bolus_total >= 1.0 or _infusion_delivered(infusions, engine.state.time, 5.0)


def _seizures_controlled(engine) -> bool:
    act = engine.toxicity.seizure_activity
    return not engine.state.convulsions and math.isfinite(act) and act < 0.25


def _lipid_bolus_target_ml(engine) -> float:
    return 100.0 if engine.patient.weight >= 70.0 else round(1.5 * engine.patient.weight, 1)


def _lipid_infusion_target_ml_min(engine) -> float:
    """ASRA dosing: ~15 mL/min (200-250 mL over 15-20 min) for >= 70 kg; 0.25 mL/kg/min for < 70 kg."""
    return 15.0 if engine.patient.weight >= 70.0 else round(0.25 * engine.patient.weight, 1)


def _lipid_bolus_started(engine) -> bool:
    boluses = engine.actions.since_event("last_crisis", ACTION_FLUID, labels=("lipid",))
    ordered = sum(r.amount for r in boluses)
    pending = sum(inf.remaining_ml for inf in engine.pending_infusions if inf.label == "lipid")
    return ordered >= 0.9 * _lipid_bolus_target_ml(engine) and ordered > pending


def _lipid_infusion_started(engine) -> bool:
    rates = engine.actions.since_event("last_crisis", ACTION_LIPID_INFUSION)
    return _infusion_delivered(rates, engine.state.time, 5.0)


def _airway_supported(engine) -> bool:
    if engine.state.esophageal_intubation:
        return False
    return circuit_connected(engine) and assisted_positive_pressure(engine)


def _contraindicated_drugs_avoided(engine) -> bool:
    if not action_taken_in_case(engine, ACTION_EVENT_START, "last_crisis"):
        return False
    boluses = engine.actions.since_event(
        "last_crisis", ACTION_DRUG_BOLUS,
        labels=("vaso", "esmolol", "labetalol", "lidocaine", "bupivacaine", "ropivacaine", "flumazenil"),
    )
    infusions = engine.actions.since_event(
        "last_crisis", ACTION_INFUSION_RATE, ACTION_TCI_TARGET,
        labels=("vaso", "esmolol", "lidocaine", "flumazenil"),
    )
    neuraxial = engine.actions.since_event("last_crisis", ACTION_NEURAXIAL)
    if any(r.amount > 0.0 for r in (*boluses, *infusions)):
        return False
    # Also reject pre-existing contraindicated infusions left running during LAST.
    if any(
        engine.infusion_rates.get(key, 0.0) > 1e-9 or (key in engine.tci and engine.tci[key].target > 1e-9)
        for key in ("vaso", "esmolol", "lidocaine", "flumazenil")
    ):
        return False
    if engine.neuraxial.epidural_infusion_ml_hr > 1e-9:
        return False
    if any(
        r.amount > 0.0 and r.label.startswith(("spinal:", "epidural_bolus:", "epidural_rate:"))
        for r in neuraxial
    ):
        return False
    cpg_post = engine.actions.since_event("last_crisis", ACTION_EXTRACORPOREAL)
    if any(r.amount > 0.0 and r.label.startswith("cardioplegia_del_nido") for r in cpg_post):
        return False
    weight_kg = engine.patient.weight
    epi_boluses = engine.actions.since_event("last_crisis", ACTION_DRUG_BOLUS, labels=("epi",))
    if any(is_high_dose_epi_in_last(weight_kg, bolus_mcg=r.amount) for r in epi_boluses):
        return False
    epi_rates = engine.actions.since_event("last_crisis", ACTION_INFUSION_RATE, labels=("epi",))
    if any(is_high_dose_epi_in_last(weight_kg, rate_mcg_min=r.amount) for r in epi_rates):
        return False
    if is_high_dose_epi_in_last(weight_kg, rate_mcg_min=engine.infusion_rates.get("epi", 0.0) * 60.0):
        return False
    epi_targets = engine.actions.since_event("last_crisis", ACTION_TCI_TARGET, labels=("epi",))
    if any(is_high_dose_epi_in_last(weight_kg, target_ng_ml=r.amount) for r in epi_targets):
        return False
    if "epi" in engine.tci and is_high_dose_epi_in_last(weight_kg, target_ng_ml=engine.tci["epi"].target):
        return False
    return not engine._last_propofol_cv_violation


def create_last_crisis() -> Scenario:
    observe_done = False
    onset_seen = False

    def prepare(engine) -> None:
        nonlocal observe_done, onset_seen
        observe_done = False
        onset_seen = False
        _setup_last_crisis(engine)

    def mark_observed(_engine) -> None:
        nonlocal observe_done, onset_seen
        observe_done = True
        onset_seen = True

    def _crisis_matured(engine) -> bool:
        nonlocal onset_seen
        if onset_seen:
            return True
        if _last_onset_reached(engine):
            onset_seen = True
            return True
        starts = engine.actions.since_case(ACTION_EVENT_START, labels=("last_crisis",))
        return bool(starts) and engine.state.time >= starts[-1].time + 30.0

    def check_observe_last(engine) -> tuple[bool, str]:
        nonlocal observe_done, onset_seen
        if _last_onset_reached(engine):
            onset_seen = True
            observe_done = True
        elif not observe_done and (
            _benzodiazepine_given(engine)
            or _lipid_bolus_started(engine)
            or _lipid_infusion_started(engine)
        ):
            observe_done = True
        return observe_done, ""

    def check_seizure_o2(engine) -> tuple[bool, str]:
        missing = []
        if not _benzodiazepine_given(engine):
            rates = engine.actions.since_event("last_crisis", ACTION_INFUSION_RATE, labels=("midazolam",))
            if rates and rates[-1].amount >= 5.0:
                missing.append("Await midazolam delivery")
            else:
                missing.append("Give midazolam IV to treat LAST seizures")
        if not circuit_connected(engine):
            missing.append("Connect Facemask or airway")
        o2_ok, o2_msg = require_oxygen_flow(6.0)(engine)
        if not o2_ok:
            missing.append(o2_msg)
        return not missing, "; ".join(missing)

    def check_lipid(engine) -> tuple[bool, str]:
        missing = []
        if not _lipid_bolus_started(engine):
            target = int(display_int(_lipid_bolus_target_ml(engine)))
            boluses = engine.actions.since_event("last_crisis", ACTION_FLUID, labels=("lipid",))
            given = sum(r.amount for r in boluses)
            if given >= 0.9 * _lipid_bolus_target_ml(engine):
                missing.append("Await lipid bolus delivery")
            elif given > 0.0:
                missing.append(f"20% lipid bolus: {format_unmet_int(given, low=target)}/{target} mL")
            else:
                missing.append(f"Give 20% lipid emulsion bolus ({target} mL)")
        if not _lipid_infusion_started(engine):
            rates = engine.actions.since_event("last_crisis", ACTION_LIPID_INFUSION)
            if rates and rates[-1].amount >= 5.0:
                missing.append("Await lipid infusion delivery")
            else:
                rate_target = _lipid_infusion_target_ml_min(engine)
                missing.append(f"Start 20% lipid emulsion infusion (e.g. {rate_target:g} mL/min)")
        return not missing, "; ".join(missing)

    def check_airway(engine) -> tuple[bool, str]:
        o2_ok, o2_msg = require_oxygen_flow(6.0)(engine)
        missing = []
        if not _airway_supported(engine):
            missing.append("Assist ventilation (Bag-mask, SGA, or Tracheal tube on ventilator)")
        if not o2_ok:
            missing.append(o2_msg)
        return not missing, "; ".join(missing)

    def _ventilation_or_breathing(engine) -> bool:
        return full_cpb_bypass(engine) or _airway_supported(engine) or (
            not engine.resp.state.apnea and engine.resp.state.rr > 6.0
        )

    def _arterial_ecmo_rescue(engine) -> bool:
        return (
            is_arterial_mechanical_perfusing(engine)
            and engine.extracorporeal.state.blood_flow_l_min >= 2.0
            and not engine.state.cardiac_arrest
            and not engine.hemo.compressions
        )

    def _check_ecmo_map(engine, threshold: float = 65.0) -> tuple[bool, str]:
        s = engine.state
        nonpulsatile = engine.hemo.state.sv <= 0.0 or (s.sbp - s.dbp) < 8.0
        if not engine.config.arterial_line_enabled:
            if nonpulsatile and s.nibp_measurement_failed:
                if not math.isfinite(s.map) or s.map < threshold:
                    return False, f"MAP: {format_unmet_int(s.map, low=threshold)}/{threshold:.0f}+"
                return True, ""
            if s.nibp_measurement_failed or s.nibp_timestamp is None or s.time - s.nibp_timestamp > 60.0:
                return False, "Measure blood pressure again"
        map_val = monitor_value(engine, "map")
        if not math.isfinite(map_val) or map_val < threshold:
            return False, f"MAP: {format_unmet_int(map_val, low=threshold)}/{threshold:.0f}+"
        if not math.isfinite(s.map) or s.map < threshold:
            return False, "Reassess blood pressure and perfusion"
        return True, ""

    def check_stable(engine) -> tuple[bool, str]:
        if not _crisis_matured(engine):
            return False, "Await LAST onset"
        missing = []
        ecmo_rescue = _arterial_ecmo_rescue(engine)
        if not _seizures_controlled(engine):
            missing.append("Control seizure activity with midazolam")
        cb = engine.toxicity.conduction_block
        if not ecmo_rescue and (not math.isfinite(cb) or cb >= 0.35):
            missing.append("Continue lipid rescue and oxygenation until wide-complex block resolves")
        if not _ventilation_or_breathing(engine):
            missing.append("Maintain assisted ventilation or spontaneous breathing")
        map_ok, map_msg = _check_ecmo_map(engine, 65.0) if ecmo_rescue else require_map_at_least(65.0)(engine)
        if not map_ok:
            missing.append(map_msg)
        if ecmo_rescue and not engine.state.spo2_signal_valid:
            starts = engine.actions.since_case(ACTION_EVENT_START, labels=("last_crisis",))
            event_t0 = starts[-1].time if starts else 0.0
            ready_abgs = [
                g for g in engine.blood_gases
                if g.site in ("arterial", "right_radial")
                and g.drawn_at >= event_t0
                and g.ready_at <= engine.state.time + 1e-6
            ]
            if not ready_abgs:
                missing.append("Confirm upper-body oxygenation with an arterial / right-radial ABG")
            elif not math.isfinite(ready_abgs[-1].sao2) or ready_abgs[-1].sao2 < 94.0:
                missing.append(f"ABG SaO₂: {format_unmet_int(ready_abgs[-1].sao2, low=94.0)}/94%+")
        else:
            spo2_ok, spo2_msg = require_oxygenation(94.0)(engine)
            if not spo2_ok:
                missing.append(spo2_msg)
        if not missing and not patient_stable(engine, min_sao2=94.0, min_map=65.0, allow_va_ecmo=ecmo_rescue):
            missing.append("Reassess oxygenation and perfusion")
        return not missing, "; ".join(missing)

    def lipid_instruction(engine) -> str:
        bolus_ml = int(display_int(_lipid_bolus_target_ml(engine)))
        rate_ml_min = _lipid_infusion_target_ml_min(engine)
        return (
            f"Under Drugs (Reversal and rescue antidotes), give a <b>20% lipid emulsion {bolus_ml} mL bolus</b> "
            f"and start an infusion near <b>{rate_ml_min:g} mL/min</b> "
            "(≥ 70 kg: 100 mL bolus then 200-250 mL over 15-20 min; < 70 kg: 1.5 mL/kg then 0.25 mL/kg/min).<br><br>"
            "<i>Avoid vasopressin, calcium channel blockers, beta-blockers, local anesthetics (lidocaine), "
            "flumazenil, and epinephrine doses above 1 mcg/kg.</i>"
        )

    return Scenario(
        id="last_crisis",
        name="Local anesthetic systemic toxicity (LAST)",
        briefing=(
            "Awake patient with an epidural catheter receiving a 12 mL bolus of 0.5% bupivacaine "
            "(60 mg). Watch closely for neurologic excitation and cardiovascular toxicity."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="intravascular_bupivacaine",
                at=2.0,
                cue="",
                apply=_trigger_last_crisis,
            ),
            CaseEvent(
                id="last_crisis_onset",
                at=12.0,
                when=_last_onset_reached,
                cue=(
                    "Seconds after the epidural top-up, the patient complains of metallic taste and ringing ears, "
                    "then develops generalized convulsions with widening QRS complexes and falling blood pressure."
                ),
                apply=mark_observed,
            ),
        ),
        steps=[
            create_observe_step("last_crisis", check=check_observe_last),
            ScenarioStep(
                id="SEIZURE_O2",
                title="Treat seizures and deliver 100% O₂",
                instruction=(
                    "Convulsions and wide-complex hypotension indicate <b>local anesthetic systemic toxicity (LAST)</b>. "
                    "Stop the injection and call for help and the LAST kit.<br><br>"
                    "Give <b>midazolam 2-5 mg IV</b> in Drugs, apply <b>Facemask</b>, and set <b>100% O₂</b> "
                    "(O₂ ≥ 6 L/min, air and N₂O 0 L/min).<br><br>"
                    "<i>Preventing hypoxemia and acidosis limits cardiotoxicity; avoid large propofol doses.</i>"
                ),
                check_requirements=check_seizure_o2,
                target_tab="Medications",
            ),
            ScenarioStep(
                id="AIRWAY_VENT",
                title="Assist ventilation and prevent acidosis",
                instruction=(
                    "Assist ventilation on <b>100% O₂</b> (<b>Bag-mask</b>, <b>SGA</b>, or <b>Tracheal tube</b>) "
                    "before or alongside lipid rescue.<br><br>"
                    "<i>Hypoxemia and acidemia worsen bupivacaine cardiotoxicity and impair lipid binding.</i>"
                ),
                check_requirements=check_airway,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="LIPID_RESCUE",
                title="Administer 20% lipid emulsion",
                instruction=lipid_instruction,
                check_requirements=check_lipid,
                target_tab="Medications",
            ),
            ScenarioStep(
                id="STABILIZE_LAST",
                title="Stabilize circulation and monitor recovery",
                instruction=(
                    "Continue lipid rescue, oxygenation, and perfusion support until seizures stop, "
                    "conduction block resolves, <b>MAP ≥ 65 mmHg</b>, and <b>SpO₂ ≥ 94%</b>.<br><br>"
                    "<i>If severe hypotension persists, use low-dose epinephrine (≤ 1 mcg/kg); sodium bicarbonate "
                    "(50 mEq IV) can help narrow severe QRS widening. Keep total 20% lipid below 12 mL/kg and monitor "
                    "for recurrence (≥ 2 h after CNS signs; ≥ 4-6 h or ICU care after cardiovascular instability). "
                    "Alert ECMO/CPB early if refractory.</i>"
                ),
                check_requirements=check_stable,
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="seizure_control",
                label="Benzodiazepine given and seizures controlled",
                check=lambda e: _crisis_matured(e) and _benzodiazepine_given(e) and _seizures_controlled(e),
                review="Treat LAST seizures with benzodiazepines (midazolam); avoid large propofol doses during cardiovascular instability.",
            ),
            CaseOutcome(
                id="lipid_rescue",
                label="Started 20% lipid emulsion bolus and infusion",
                check=lambda e: _lipid_bolus_started(e) and _lipid_infusion_started(e),
                review="Give 20% lipid emulsion promptly (≥ 70 kg: 100 mL bolus + 200-250 mL over 15-20 min; < 70 kg: 1.5 mL/kg + 0.25 mL/kg/min; max 12 mL/kg).",
                milestone=True,
            ),
            CaseOutcome(
                id="airway_oxygenation",
                label="Established 100% O₂ and assisted ventilation",
                check=lambda e: (
                    action_taken_in_case(e, ACTION_EVENT_START, "last_crisis")
                    and _airway_supported(e)
                    and require_oxygen_flow(6.0)(e)[0]
                ),
                review="Ventilate with 100% O₂ to prevent hypoxemia and acidosis, which aggravate bupivacaine cardiotoxicity and impair lipid binding.",
                milestone=True,
            ),
            CaseOutcome(
                id="avoided_contraindicated",
                label="Avoided contraindicated agents during LAST",
                check=_contraindicated_drugs_avoided,
                review="Avoid vasopressin, calcium channel blockers, beta-blockers, local anesthetics (lidocaine), flumazenil, and high-dose epinephrine (> 1 mcg/kg) during LAST.",
            ),
            CaseOutcome(
                id="stabilized",
                label="Stabilized perfusion and oxygenation (MAP ≥ 65, SpO₂ ≥ 94%)",
                check=lambda e: (
                    _crisis_matured(e)
                    and _ventilation_or_breathing(e)
                    and _seizures_controlled(e)
                    and (
                        (patient_stable(e) and e.toxicity.conduction_block < 0.35)
                        or (
                            _arterial_ecmo_rescue(e)
                            and is_circulating(e, allow_va_ecmo=True)
                            and e.state.map >= 65.0
                            and effective_sao2(e) >= 94.0
                        )
                    )
                ),
                review="Maintain lipid rescue, normocapnic oxygenation, and cautious perfusion support until conduction block and hypotension resolve.",
            ),
        ),
    )
