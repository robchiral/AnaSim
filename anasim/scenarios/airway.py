"""Difficult laryngoscopy (ASA 2022 US OR pathway), esophageal intubation, and right mainstem ETT migration scenarios."""

import math

from anasim.core.action_log import (
    ACTION_AIRWAY_TOOL,
    ACTION_DRUG_BOLUS,
    ACTION_ETT_DEPTH,
    ACTION_EVENT_START,
    ACTION_EVENT_STOP,
    ACTION_EXAM,
)
from anasim.core.projection import (
    assisted_positive_pressure,
    circuit_connected,
    effective_mask_seal,
    loss_of_response,
)
from anasim.core.state import AirwayType
from anasim.patient.pk_models import rocuronium_adjusted_weight

from .base import (
    PUMA_MIN_BREATHS,
    PUMA_MIN_CO2_MMHG,
    CaseEvent,
    CaseOutcome,
    CrisisPhase,
    Scenario,
    ScenarioStep,
    anesthetics_stopped,
    create_observe_step,
    equilibrate_maintenance_fio2,
    is_circulating,
    monitor_value,
    neuromuscular_response,
    patient_stable,
    preroll_scenario,
    require_map_at_least,
    require_oxygen_flow,
    require_oxygenation,
    require_sustained_capnography,
)


def _preroll_induction(
    engine,
    *,
    fgf_o2: float,
    propofol_tci_target: float,
    propofol_bolus_mg_kg: float,
    propofol_rate: float,
    mask_seal: float | None = None,
) -> None:
    """Pre-roll preoxygenation and induction with fentanyl, propofol, and rocuronium."""
    engine.set_airway_mode("Mask")
    engine.set_fgf(fgf_o2, 0.0, 0.0)
    engine.set_apl_valve(20.0)
    if mask_seal is not None:
        engine.set_mask_seal(mask_seal)
    wt = engine.patient.weight
    roc_wt = rocuronium_adjusted_weight(engine.patient)
    age_scale = max(0.65, min(1.15, engine.bis.c50 / 2.983))
    eff_target = round(propofol_tci_target * age_scale, 2)
    eff_bolus_mg = round(propofol_bolus_mg_kg * age_scale * wt)
    eff_rate = round(propofol_rate * age_scale, 1)
    preroll_s = max(130.0, float(math.ceil(30.0 + engine.bis.delay + 55.0)))

    def _induce_step(eng, elapsed: float) -> None:
        if abs(elapsed - 30.0) < 1.1 and eng.actions.total(ACTION_DRUG_BOLUS, "roc") <= 0.0:
            eng.give_drug_bolus("fentanyl", round(1.5 * wt))
            if eng.config.tci_enabled:
                eng.set_drug_target("propofol", eff_target)
            else:
                eng.give_drug_bolus("propofol", eff_bolus_mg)
                eng.set_drug_rate("propofol", eff_rate)
            eng.give_drug_bolus("roc", round(0.6 * roc_wt))
            eng.set_bag_mask_ventilation(True, rr=12.0, vt=0.5, p_max=20.0)

    preroll_scenario(engine, preroll_s, dt=1.0, settle_s=15.0, on_step=_induce_step)


def _setup_failed_laryngoscopy(engine) -> None:
    """Pre-roll induction so the patient starts apneic, paralyzed, preoxygenated, with a Grade III anterior airway."""
    _preroll_induction(
        engine,
        fgf_o2=10.0,
        propofol_tci_target=3.1,
        propofol_bolus_mg_kg=2.0,
        propofol_rate=75.0,
        mask_seal=0.60,
    )
    engine.set_difficult_airway("anterior_dl")


def _sugammadex_wakeup_met(engine) -> bool:
    """Valid ASA 2022 alternative: stop hypnotics, reverse block, and confirm awake spontaneous breathing."""
    s = engine.state
    resp = engine.resp.state
    anesthetics_off = anesthetics_stopped(engine, agent_threshold=0.1)
    ga_loc = loss_of_response(engine, dex_sedation=False)
    awake = math.isfinite(ga_loc) and ga_loc < 0.20
    min_vt_ml = 5.0 * engine.patient.predicted_body_weight()
    breathing = (
        not assisted_positive_pressure(engine)
        and not engine.bag_mask_active
        and not resp.apnea
        and math.isfinite(resp.rr)
        and resp.rr > 8.0
        and math.isfinite(resp.vt)
        and resp.vt >= min_vt_ml
    )
    _, nm_response = neuromuscular_response(engine)
    return (
        anesthetics_off
        and awake
        and breathing
        and nm_response >= 90.0
        and s.tof >= 90.0
        and s.twitch >= 90.0
        and s.sao2 >= 92.0
    )


def _secured_with_capno(
    engine, min_etco2: float = 20.0, *, min_breaths: int = PUMA_MIN_BREATHS,
) -> tuple[bool, str]:
    s = engine.state
    if s.airway_mode not in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA) or s.esophageal_intubation:
        return False, "Secure the trachea or SGA"
    if not assisted_positive_pressure(engine):
        return False, "Start ventilator or bag ventilation"
    return require_sustained_capnography(min_etco2, min_breaths=min_breaths)(engine)


def _failed_dl_airway_secured(engine) -> bool:
    return _secured_with_capno(engine, 20.0)[0] or _sugammadex_wakeup_met(engine)


def _failed_dl_managed(engine) -> bool:
    return (
        engine.airway_crisis.laryngoscopy_attempts >= 1
        or engine.state.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA)
        or _sugammadex_wakeup_met(engine)
    )


def _failed_dl_hint_override(engine) -> str | None:
    if not _failed_dl_managed(engine):
        return "Attempt tracheal intubation with direct laryngoscopy."
    return None


def _check_attempt_dl(engine) -> tuple[bool, str]:
    s = engine.state
    met = (
        engine.airway_crisis.laryngoscopy_attempts >= 1
        or (s.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA) and not s.esophageal_intubation)
    )
    return met, "" if met else "Attempt direct laryngoscopy (Tracheal tube)"


def _check_mask_oxygenation(engine) -> tuple[bool, str]:
    s = engine.state
    secured = s.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA) and not s.esophageal_intubation
    missing = []
    if not secured:
        if (
            not circuit_connected(engine)
            or s.esophageal_intubation
            or (s.airway_mode == AirwayType.MASK and effective_mask_seal(engine) <= 0.1)
        ):
            missing.append("Connect sealed Facemask")
        if not (engine.airway_crisis.oral_airway or engine.airway_crisis.two_hand_mask):
            missing.append("Enable OPA or two-hand jaw thrust")
    o2_ok, o2_msg = require_oxygen_flow(6.0)(engine)
    if not o2_ok:
        missing.append(o2_msg)
    return not missing, "; ".join(missing)


def _check_alternate_device(engine) -> tuple[bool, str]:
    s = engine.state
    met = (
        (s.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA) and not s.esophageal_intubation)
        or _sugammadex_wakeup_met(engine)
    )
    return met, "" if met else "Switch to VL + bougie / VL / fiberoptic and intubate, place an SGA, or reverse with sugammadex"


def _check_dl_vent_confirmed(engine) -> tuple[bool, str]:
    missing = []
    if not _sugammadex_wakeup_met(engine):
        airway_ok, airway_msg = _secured_with_capno(engine, 20.0)
        if not airway_ok:
            missing.append(airway_msg)
    spo2_ok, spo2_msg = require_oxygenation(92.0)(engine)
    if not spo2_ok:
        missing.append(spo2_msg)
    map_ok, map_msg = require_map_at_least(60.0)(engine)
    if not map_ok:
        missing.append(map_msg)
    return not missing, "; ".join(missing)


def create_failed_laryngoscopy() -> Scenario:
    return Scenario(
        id="failed_laryngoscopy",
        name="Failed laryngoscopy (difficult airway)",
        briefing=(
            "General anesthesia induction is complete (fentanyl, propofol, and rocuronium with "
            "propofol maintenance running). The patient is preoxygenated, apneic, paralyzed, and "
            "ready for tracheal intubation."
        ),
        setup_engine=_setup_failed_laryngoscopy,
        hint_override=_failed_dl_hint_override,
        events=(
            CaseEvent(
                id="anterior_ready",
                at=1.0,
                cue="Induction and preoxygenation are complete. Attempt tracheal intubation.",
                apply=lambda _e: None,
            ),
        ),
        steps=[
            ScenarioStep(
                id="ATTEMPT_DL",
                title="Attempt direct laryngoscopy",
                instruction=(
                    "Attempt tracheal intubation using <b>Direct laryngoscopy (DL)</b> "
                    "(select <b>Tracheal tube</b> under Machine → Airway).<br><br>"
                    "<i>Assess the Cormack-Lehane view rather than forcing blind placement.</i>"
                ),
                check_requirements=_check_attempt_dl,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="OPTIMIZE_MASK_OXYGENATION",
                title="Call for help and optimize mask oxygenation",
                instruction=(
                    "Direct laryngoscopy showed a <b>Grade III</b> anterior view. "
                    "Call for senior help and the difficult airway cart, open <b>Airway tools</b> to enable "
                    "<b>Oral airway (OPA)</b> or <b>Two-hand jaw thrust</b>, and maintain 100% O₂ "
                    "(O₂ ≥ 6 L/min, air and N₂O 0 L/min).<br><br>"
                    "<i>Prioritize oxygenation and early help over repeated laryngoscopy attempts.</i>"
                ),
                check_requirements=_check_mask_oxygenation,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="ALTERNATE_AIRWAY",
                title="Escalate to an alternate airway device",
                instruction=(
                    "Change technique early (limit attempts to ≤ 3): choose <b>VL + bougie</b>, "
                    "<b>Video laryngoscopy (VL)</b>, or <b>Flexible bronchoscopy</b> in Airway tools "
                    "and select <b>Tracheal tube</b>, or place a rescue <b>SGA</b>.<br><br>"
                    "<i>If elective and mask ventilation is stable, waking the patient is also valid: stop "
                    "<b>propofol</b> and reverse rocuronium with <b>sugammadex</b> (<b>2 mg/kg</b> at TOF ≥ 2, "
                    "<b>4 mg/kg</b> at 1-2 PTC, or <b>16 mg/kg</b> immediately after 1.2 mg/kg). "
                    "Repeated attempts cause airway edema and can precipitate CICO.</i>"
                ),
                check_requirements=_check_alternate_device,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="CONFIRM_VENTILATION",
                title="Confirm ventilation and oxygenation",
                instruction=(
                    "Start controlled ventilation (or maintain bag ventilation) and confirm "
                    "sustained capnography (<b>EtCO₂ ≥ 20 mmHg</b>), <b>SpO₂ ≥ 92%</b>, and <b>MAP ≥ 60 mmHg</b>."
                ),
                check_requirements=_check_dl_vent_confirmed,
                target_tab="Machine",
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="mask_adjuncts",
                label="Optimized mask oxygenation with OPA or two-hand jaw thrust",
                check=lambda e: (
                    e.airway_crisis.oral_airway
                    or e.airway_crisis.two_hand_mask
                    or bool(e.actions.since_case(ACTION_AIRWAY_TOOL, labels=("opa_on", "two_hand_on")))
                ),
                review="Use an oral airway and two-handed jaw thrust to preserve oxygenation between attempts.",
                milestone=True,
            ),
            CaseOutcome(
                id="limit_attempts",
                label="Limited laryngoscopy attempts (≤ 3)",
                check=lambda e: _failed_dl_managed(e) and e.airway_crisis.laryngoscopy_attempts <= 3,
                review="Limit laryngoscopic attempts to ≤ 3 and change technique early to avoid hypoxemia and airway trauma.",
            ),
            CaseOutcome(
                id="airway_secured",
                label="Secured airway or reversed block with sustained ventilation",
                check=_failed_dl_airway_secured,
                review="Escalate to VL + bougie, flexible bronchoscopy, SGA rescue, eFONA, or sugammadex reversal and wake-up.",
            ),
            CaseOutcome(
                id="oxygenation",
                label="Maintained oxygenation and perfusion (SpO₂ ≥ 92%, MAP ≥ 60)",
                check=lambda e: _failed_dl_managed(e) and is_circulating(e) and e.state.sao2 >= 92.0 and e.state.map >= 60.0,
                review="Prioritize oxygenation and perfusion throughout difficult airway management.",
            ),
        ),
    )


def _setup_esophageal_intubation(engine) -> None:
    """Start moments after a blind esophageal intubation with ventilator running and decaying gastric CO2."""
    _preroll_induction(
        engine,
        fgf_o2=8.0,
        propofol_tci_target=3.7,
        propofol_bolus_mg_kg=2.4,
        propofol_rate=100.0,
    )
    engine.set_bag_mask_ventilation(False)
    engine.set_difficult_airway("anterior_dl")
    engine.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    engine.airway_crisis.last_view = "Grade III"
    engine.airway_crisis.laryngoscopy_attempts = 1
    engine.state.laryngoscopy_view = "Grade III"
    engine.state.laryngoscopy_attempts = 1
    engine.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)


def _check_esoph_removed(engine) -> tuple[bool, str]:
    met = not engine.airway_crisis.esophageal_intubation
    return met, "" if met else "Remove the misplaced tube immediately (select Facemask, SGA, or re-intubate with VL)"


def _check_esoph_reox(engine) -> tuple[bool, str]:
    s = engine.state
    if engine.airway_crisis.esophageal_intubation:
        return False, "Remove the esophageal tube first"
    missing = []
    if not circuit_connected(engine):
        missing.append("Connect Facemask or SGA")
    o2_ok, o2_msg = require_oxygen_flow(6.0)(engine)
    if not o2_ok:
        missing.append(o2_msg)
    if not assisted_positive_pressure(engine):
        missing.append("Start bag or mechanical ventilation")
    else:
        etco2 = monitor_value(engine, "etco2")
        if not s.etco2_signal_valid or not math.isfinite(etco2) or etco2 < 15.0:
            missing.append("Deliver mask or SGA breaths to confirm exhaled CO₂")
    return not missing, "; ".join(missing)


def _check_esoph_reintubated(engine) -> tuple[bool, str]:
    s = engine.state
    met = (
        s.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA)
        and not s.esophageal_intubation
        and assisted_positive_pressure(engine)
    )
    return met, "" if met else "Place tracheal tube (VL / VL + bougie) or rescue SGA and start ventilation"


def _check_esoph_confirmed(engine) -> tuple[bool, str]:
    missing = []
    airway_ok, airway_msg = _secured_with_capno(engine, 22.0)
    if not airway_ok:
        missing.append(airway_msg)
    spo2_ok, spo2_msg = require_oxygenation(94.0)(engine)
    if not spo2_ok:
        missing.append(spo2_msg)
    map_ok, map_msg = require_map_at_least(60.0)(engine)
    if not map_ok:
        missing.append(map_msg)
    return not missing, "; ".join(missing)


def create_esophageal_intubation() -> Scenario:
    return Scenario(
        id="esophageal_intubation",
        name="Esophageal intubation",
        briefing=(
            "Induction and neuromuscular blockade are complete. A trainee has just placed an "
            "endotracheal tube after a Grade III view and connected the ventilator."
        ),
        setup_engine=_setup_esophageal_intubation,
        events=(
            CaseEvent(
                id="esoph_cue",
                at=15.0,
                when=lambda e: e.airway_crisis.esophageal_intubation,
                cue=(
                    "After several breaths, capnography has decayed toward flatline and returned tidal "
                    "volume (VTe) is very low."
                ),
                apply=lambda _e: None,
            ),
        ),
        steps=[
            ScenarioStep(
                id="REMOVE_TUBE",
                title="Remove the esophageal tube immediately",
                instruction=(
                    "Absent sustained exhaled CO₂ with low VTe indicates <b>esophageal intubation</b> "
                    "(confirm on <b>Exam & labs → Chest</b>). "
                    "Select <b>Facemask</b> (or <b>SGA</b>) under Machine → Airway to pull the tube immediately.<br><br>"
                    "<i>Always remove the tube when sustained exhaled CO₂ is absent. Do not wait for SpO₂ to fall; "
                    "after preoxygenation, pulse oximetry can stay normal for minutes.</i>"
                ),
                check_requirements=_check_esoph_removed,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="REOXYGENATE",
                title="Reoxygenate with 100% O₂",
                instruction=(
                    "Ventilate by facemask (or SGA) on <b>100% O₂</b> (O₂ ≥ 6 L/min, air and N₂O 0 L/min) "
                    "until exhaled CO₂ returns and oxygenation is restored. Call for airway help if needed."
                ),
                check_requirements=_check_esoph_reox,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="REINTUBATE",
                title="Re-intubate with an alternate technique",
                instruction=(
                    "Because initial direct laryngoscopy showed a Grade III view, switch to "
                    "<b>Video laryngoscopy (VL)</b> or <b>VL + bougie</b> in Airway tools and place the "
                    "<b>Tracheal tube</b> (or rescue <b>SGA</b>), then start mechanical ventilation."
                ),
                check_requirements=_check_esoph_reintubated,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="CONFIRM_CAPNO",
                title="Confirm sustained tracheal capnography",
                instruction=(
                    "Verify sustained tracheal capnography (<b>EtCO₂ ≥ 22 mmHg</b>), bilateral breath sounds "
                    "(<b>Exam & labs → Chest</b>), <b>SpO₂ ≥ 94%</b>, and <b>MAP ≥ 60 mmHg</b>."
                ),
                check_requirements=_check_esoph_confirmed,
                target_tab="Machine",
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="removed_esophageal_tube",
                label="Removed misplaced esophageal tube",
                check=lambda e: not e.airway_crisis.esophageal_intubation,
                review="Default to immediate tube removal whenever sustained exhaled CO₂ is absent.",
            ),
            CaseOutcome(
                id="tracheal_capnography",
                label="Confirmed sustained exhaled CO₂ through a valid airway",
                check=lambda e: _secured_with_capno(e, 22.0)[0],
                review="Confirm tracheal placement with sustained waveform capnography (≥ 7 breaths > 7.5 mmHg).",
            ),
            CaseOutcome(
                id="oxygenation_restored",
                label="Restored oxygenation and circulation (SpO₂ ≥ 94%, MAP ≥ 60)",
                check=lambda e: (
                    not e.airway_crisis.esophageal_intubation
                    and e.state.etco2_signal_valid
                    and e.etco2_readout.consecutive_breaths_above(PUMA_MIN_CO2_MMHG) >= 1
                    and is_circulating(e)
                    and e.state.sao2 >= 94.0
                    and e.state.map >= 60.0
                ),
                review="Reoxygenate with 100% O₂ by mask or SGA after tube removal before re-intubating.",
            ),
        ),
    )


def create_right_mainstem_intubation() -> Scenario:
    baseline_ppeak = 18.0
    initial_depth = 25.9
    phase = CrisisPhase()

    def prepare(engine) -> None:
        nonlocal baseline_ppeak, initial_depth
        phase.reset()
        equilibrate_maintenance_fio2(engine, target_fio2=0.45, min_air_l_min=1.2, air_vo2_factor=4.5)
        # Seed a borderline-deep ETT (~0.1 cm above neutral carina) with normal bilateral
        # pre-insufflation ventilation so CO2 pneumoperitoneum + Trendelenburg migrates it
        # into the right mainstem bronchus (Lobato 1998; Kim 2007b).
        engine.one_lung.migration_sensitivity = 1.35
        borderline_depth = round(engine.one_lung.carina_neutral_cm - 0.1, 1)
        initial_depth = borderline_depth
        engine.set_ett_depth(borderline_depth)
        baseline_ppeak = float(engine.state.paw_peak)

    def start_insufflation(engine) -> None:
        phase.mark_started()
        engine.set_position("trendelenburg")
        engine.start_pneumoperitoneum(15.0)

    def migration_apparent(engine) -> bool:
        return phase.started and engine.one_lung.is_endobronchial and (
            engine.one_lung.isolation_strength >= 0.45
            or engine.state.paw_peak >= baseline_ppeak + 7.0
        )

    def _mainstem_starts(engine):
        return engine.actions.since_case(ACTION_EVENT_START, labels=("right_mainstem",))

    def _bilateral_ett(engine) -> bool:
        return (
            engine.state.airway_mode == AirwayType.ETT
            and not engine.airway_crisis.esophageal_intubation
            and not engine.one_lung.is_endobronchial
            and engine.one_lung.ventilated_lung == "both"
        )

    def _prevented_before_insufflation(engine) -> bool:
        if not phase.started or _mainstem_starts(engine):
            return False
        if engine.pneumoperitoneum.iap_mmhg < 10.0 or not _bilateral_ett(engine):
            return False
        if engine.one_lung.ett_tip_to_carina_cm < 0.5:
            return False
        return any(
            r.label == "repositioned" or r.amount <= initial_depth - 1.0
            for r in engine.actions.since_case(ACTION_ETT_DEPTH)
        )

    def _ett_corrected_after_onset(engine) -> bool:
        starts = _mainstem_starts(engine)
        if not starts or not _bilateral_ett(engine):
            return False
        onset_rec = starts[-1]
        depth_at_onset = onset_rec.amount if onset_rec.amount > 0.0 else initial_depth
        return any(
            r.time >= onset_rec.time - 1e-9
            and (r.label == "repositioned" or r.amount < depth_at_onset - 0.1)
            for r in engine.actions.since_case(ACTION_ETT_DEPTH)
        )

    def _ett_withdrawn(engine) -> bool:
        return _ett_corrected_after_onset(engine) or _prevented_before_insufflation(engine)

    def _auscultated_during_mainstem(engine) -> bool:
        starts = _mainstem_starts(engine)
        if not starts:
            return False
        stops = engine.actions.since_case(ACTION_EVENT_STOP, labels=("right_mainstem",))
        first_start = starts[0].time
        first_stop_after = next((r.time for r in stops if r.time >= first_start - 1e-9), math.inf)
        return any(
            r.label.startswith("chest:")
            and first_start - 1e-9 <= r.time <= first_stop_after + 1e-9
            and "left breath sounds" in r.label.lower()
            for r in engine.actions.since_case(ACTION_EXAM)
        )

    def check_o2_and_assess(engine) -> tuple[bool, str]:
        if _prevented_before_insufflation(engine):
            return True, ""
        return require_oxygen_flow(6.0)(engine)

    def check_repositioned(engine) -> tuple[bool, str]:
        met = _ett_withdrawn(engine)
        return met, "" if met else "Open Machine → Airway tools and select Reposition ETT (or withdraw ETT depth)"

    def check_recovered(engine) -> tuple[bool, str]:
        if not _ett_withdrawn(engine):
            return False, "Withdraw the right mainstem ETT back into the trachea first"
        missing = []
        if not assisted_positive_pressure(engine):
            missing.append("Maintain mechanical ventilation")
        for check in (require_oxygenation(95.0), require_map_at_least(65.0)):
            ok, msg = check(engine)
            if not ok:
                missing.append(msg)
        if not missing and not patient_stable(engine):
            missing.append("Reassess oxygenation and perfusion")
        return not missing, "; ".join(missing)

    return Scenario(
        id="right_mainstem_intubation",
        name="Right mainstem ETT migration",
        briefing=(
            "Laparoscopic pelvic surgery under balanced sevoflurane/air/O₂ (FiO₂ ~45%, VCV with PEEP 5 cmH₂O). "
            "The surgical team is about to establish 15 mmHg CO₂ pneumoperitoneum and Trendelenburg positioning. "
            "Monitor airway pressures and oxygenation."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="lap_insufflation",
                at=8.0,
                cue="",
                apply=start_insufflation,
            ),
            CaseEvent(
                id="mainstem_cue",
                at=8.0,
                when=migration_apparent,
                cue=(
                    "Shortly after CO₂ insufflation and Trendelenburg tilt, peak and plateau airway pressures "
                    "jump abruptly and SpO₂ begins drifting downward."
                ),
                apply=phase.mark_visible,
            ),
        ),
        steps=[
            create_observe_step(
                "right_mainstem",
                check=lambda e: (phase.visible or _ett_withdrawn(e), ""),
            ),
            ScenarioStep(
                id="INCREASE_O2_EXAM",
                title="Increase FiO₂ and auscultate the chest",
                instruction=(
                    "High airway pressures with falling SpO₂ after Trendelenburg insufflation can reflect "
                    "<b>right mainstem ETT migration</b>, tension pneumothorax, or bronchospasm. "
                    "Check <b>Exam & labs → Chest</b> (absent left breath sounds with normal percussion and midline trachea), "
                    "and switch to <b>100% O₂</b> (O₂ ≥ 6 L/min, air and N₂O 0 L/min)."
                ),
                check_requirements=check_o2_and_assess,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="REPOSITION_ETT",
                title="Withdraw and reposition the ETT",
                instruction=(
                    "Open <b>Machine → Airway tools</b> and select <b>Reposition ETT</b> (or reduce <b>ETT depth</b> "
                    "by 2-3 cm) to pull the tip back above the carina.<br><br>"
                    "<i>CO₂ pneumoperitoneum and Trendelenburg shift the diaphragm and carina cephalad by 1-2 cm, "
                    "advancing a borderline-deep tube into the right mainstem bronchus.</i>"
                ),
                check_requirements=check_repositioned,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="CONFIRM_BILATERAL",
                title="Confirm bilateral ventilation and oxygenation",
                instruction=(
                    "Confirm falling peak airway pressure, symmetric bilateral breath sounds on <b>Chest</b> exam, "
                    "<b>SpO₂ ≥ 95%</b>, and <b>MAP ≥ 65 mmHg</b>."
                ),
                check_requirements=check_recovered,
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="auscultated",
                label="Confirmed unilateral absent breath sounds on bedside chest exam",
                check=_auscultated_during_mainstem,
                exempt_when=_prevented_before_insufflation,
                review="Auscultate the chest after airway pressures rise to distinguish right mainstem migration from bronchospasm or tension pneumothorax.",
                milestone=True,
            ),
            CaseOutcome(
                id="o2_100",
                label="Increased inspired oxygen to 100% O₂",
                check=lambda e: bool(_mainstem_starts(e)) and require_oxygen_flow(6.0)(e)[0],
                exempt_when=_prevented_before_insufflation,
                review="Deliver 100% O₂ immediately while diagnosing and correcting acute intraoperative hypoxemia.",
                milestone=True,
            ),
            CaseOutcome(
                id="repositioned_ett",
                label="Withdrew ETT to maintain or restore bilateral tracheal ventilation",
                check=_ett_withdrawn,
                review="Pull the ETT back ~2-3 cm to restore tip-to-carina clearance and bilateral ventilation.",
            ),
            CaseOutcome(
                id="stabilized",
                label="Restored bilateral oxygenation and perfusion (SpO₂ ≥ 95%, MAP ≥ 65)",
                check=lambda e: check_recovered(e)[0],
                review="Verify sustained recovery of SpO₂, airway pressures, and bilateral breath sounds.",
            ),
        ),
    )
