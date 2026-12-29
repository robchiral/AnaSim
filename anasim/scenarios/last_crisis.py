"""Local anesthetic systemic toxicity (LAST) crisis scenario from intravascular bupivacaine."""

import math

from anasim.core.action_log import (
    ACTION_DRUG_BOLUS,
    ACTION_EVENT_START,
    ACTION_FLUID,
    ACTION_INFUSION_RATE,
    ACTION_LIPID_INFUSION,
    ACTION_TCI_TARGET,
)
from anasim.core.monitors import display_int
from anasim.core.projection import (
    assisted_positive_pressure,
    circuit_connected,
)
from anasim.patient.pk_models import janmahasatian_ffm

from .base import (
    CaseEvent,
    CaseOutcome,
    Scenario,
    ScenarioStep,
    action_taken_in_case,
    create_observe_step,
    effective_assisted_ventilation,
    effective_sao2,
    format_unmet_int,
    full_cpb_bypass,
    has_arterial_ecmo_support,
    infusion_delivered,
    is_circulating,
    patient_stable,
    require_oxygen_flow,
    require_perfused_map,
    require_perfused_oxygenation,
    setup_epidural_topup,
)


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


def _benzodiazepine_given(engine) -> bool:
    starts = engine.actions.since_case(ACTION_EVENT_START, labels=("last_crisis",))
    if not starts:
        return False
    event_t = starts[-1].time
    midaz_bolus = sum(
        r.amount
        for r in engine.actions.since_event("last_crisis", ACTION_DRUG_BOLUS, labels=("midazolam",))
        if r.amount > 0.0
    )
    midaz_inf_all = engine.infusion_delivered_amount_since("midazolam", event_t)
    midaz_inf_qual = engine.infusion_delivered_amount_since("midazolam", event_t, min_user_rate=5.0)
    if midaz_bolus + midaz_inf_all >= 1.0 - 1e-9 or engine.state.midazolam_ce >= 30.0:
        return True
    if midaz_inf_qual > 0.0:
        midaz_rate_now = engine.infusion_rates.get("midazolam", 0.0)
        if (
            midaz_rate_now >= engine._min_internal_rate("midazolam", 5.0) - 1e-12
            and any(
                r.amount >= 5.0 - 1e-9
                for r in engine.actions.since_event("last_crisis", ACTION_INFUSION_RATE, labels=("midazolam",))
            )
        ):
            return True
    remim_bolus = sum(
        r.amount
        for r in engine.actions.since_event("last_crisis", ACTION_DRUG_BOLUS, labels=("remimazolam",))
        if r.amount > 0.0
    )
    remim_inf_all = engine.infusion_delivered_amount_since(
        "remimazolam", event_t, include_tci=True, min_tci_target=1e-9,
    )
    remim_qual_delivered = (
        engine.infusion_delivered_since("remimazolam", event_t, min_user_rate=0.5)
        or engine.tci_delivered_since("remimazolam", event_t, min_target=0.3)
    )
    if (
        remim_bolus >= 1.0 - 1e-9
        or (remim_qual_delivered and remim_bolus + remim_inf_all >= 1.5 - 1e-9)
        or engine.state.remimazolam_ce >= 0.25
    ):
        return True
    if remim_qual_delivered:
        remim_tci = engine.tci.get("remimazolam")
        tci_active = (
            remim_tci is not None
            and remim_tci.target >= 0.3 - 1e-9
            and any(
                r.amount >= 0.3 - 1e-9
                for r in engine.actions.since_event("last_crisis", ACTION_TCI_TARGET, labels=("remimazolam",))
            )
        )
        man_active = (
            remim_tci is None
            and engine.infusion_rates.get("remimazolam", 0.0)
            >= engine._min_internal_rate("remimazolam", 0.5) - 1e-12
            and any(
                r.amount >= 0.5 - 1e-9
                for r in engine.actions.since_event("last_crisis", ACTION_INFUSION_RATE, labels=("remimazolam",))
            )
        )
        if tci_active or man_active:
            return True
    return False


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
    return infusion_delivered(rates, engine.state.time, 5.0)


def _airway_supported(engine) -> bool:
    return effective_assisted_ventilation(engine)


def _contraindicated_drugs_avoided(engine) -> bool:
    if not action_taken_in_case(engine, ACTION_EVENT_START, "last_crisis"):
        return False
    return not (engine._last_contraindicated_violation or engine._last_propofol_cv_violation)


def create_last_crisis() -> Scenario:
    observe_done = False
    onset_seen = False

    def prepare(engine) -> None:
        nonlocal observe_done, onset_seen
        observe_done = False
        onset_seen = False
        setup_epidural_topup(engine)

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
            midaz_rates = engine.actions.since_event("last_crisis", ACTION_INFUSION_RATE, labels=("midazolam",))
            remim_rates = engine.actions.since_event("last_crisis", ACTION_INFUSION_RATE, labels=("remimazolam",))
            remim_ctrl = engine.tci.get("remimazolam")
            remim_tci_pending = (
                remim_ctrl is not None
                and remim_ctrl.target >= 0.3
                and engine.infusion_rates.get("remimazolam", 0.0) > 0.0
            )
            if (
                (midaz_rates and midaz_rates[-1].amount >= 5.0)
                or (remim_rates and remim_rates[-1].amount >= 0.5)
                or remim_tci_pending
            ):
                missing.append("Await benzodiazepine delivery")
            else:
                missing.append("Give midazolam or remimazolam IV to treat LAST seizures")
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
            if (
                not engine.state.esophageal_intubation
                and circuit_connected(engine)
                and assisted_positive_pressure(engine)
            ):
                missing.append("Deliver effective assisted breaths (await completed breath and verify airway patency/seal)")
            else:
                missing.append("Assist ventilation (bag-mask, SGA, or tracheal tube on ventilator)")
        if not o2_ok:
            missing.append(o2_msg)
        return not missing, "; ".join(missing)

    def _ventilation_or_breathing(engine) -> bool:
        return (
            full_cpb_bypass(engine)
            or has_arterial_ecmo_support(engine)
            or _airway_supported(engine)
            or (
                not engine.resp.state.apnea
                and engine.resp.state.rr > 6.0
                and engine.resp.state.va >= 1.2
            )
        )

    def check_stable(engine) -> tuple[bool, str]:
        if not _crisis_matured(engine):
            return False, "Await LAST onset"
        missing = []
        ecmo_rescue = has_arterial_ecmo_support(engine)
        if not _seizures_controlled(engine):
            missing.append("Control seizure activity with midazolam")
        cb = engine.toxicity.conduction_block
        if not ecmo_rescue and (not math.isfinite(cb) or cb >= 0.35):
            missing.append("Continue lipid rescue and oxygenation until wide-complex block resolves")
        if not _ventilation_or_breathing(engine):
            missing.append("Maintain assisted ventilation or spontaneous breathing")
        map_ok, map_msg = require_perfused_map(engine, 65.0)
        if not map_ok:
            missing.append(map_msg)
        oxy_ok, oxy_msg = require_perfused_oxygenation(
            engine, 94.0, event_name="last_crisis", arterial_support=ecmo_rescue,
        )
        if not oxy_ok:
            missing.append(oxy_msg)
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
            "Awake patient with an epidural catheter receiving a 0.5% bupivacaine surgical top-up bolus. "
            "Watch closely for neurologic excitation and cardiovascular toxicity."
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
                    "Assist ventilation on <b>100% O₂</b> (<b>Start bag ventilation</b> by <b>Facemask</b> or <b>SGA</b>, or place a <b>Tracheal tube</b>) "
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
                check=lambda e: _crisis_matured(e) and _contraindicated_drugs_avoided(e),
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
                            has_arterial_ecmo_support(e)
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
