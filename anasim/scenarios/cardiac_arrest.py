"""Ventricular fibrillation arrest during surgery."""

import math

from anasim.core.action_log import (
    ACTION_CIRCULATION_RESTORED,
    ACTION_COMPRESSIONS,
    ACTION_DRUG_BOLUS,
    ACTION_EVENT_START,
    ACTION_SHOCK,
)

from .base import (
    CRISIS_BRIEFING,
    CRISIS_ONSET_S,
    CaseEvent,
    CaseOutcome,
    Requirement,
    Scenario,
    ScenarioStep,
    create_observe_step,
    equilibrate_maintenance_fio2,
    full_cpb_bypass,
    infusion_running,
    patient_stable,
    require_all,
    require_etco2_above,
    require_map_at_least,
    require_oxygen_flow,
    require_oxygenation,
    require_tracheal_ventilation,
    tracheal_ventilation_confirmed,
)


def _prepare_cardiac_arrest(engine) -> None:
    """Start on routine intraoperative air/O₂ (~45% FiO₂) so switching to 100% O₂ is meaningful."""
    equilibrate_maintenance_fio2(engine, target_fio2=0.45, min_air_l_min=1.2, air_vo2_factor=4.5)

EVENT = "ventricular_fibrillation"
_ANESTHETIC_INFUSIONS = (
    "propofol", "remi", "fentanyl", "morphine", "hydromorphone",
    "midazolam", "ketamine", "dexmedetomidine",
)


class _RefractoryShockRNG:
    """Force initial shocks to fail so learners practice multi-cycle ACLS and epinephrine."""

    def __init__(self, base_rng, fail_shocks: int = 2) -> None:
        self._base = base_rng
        self._remaining_failures = fail_shocks

    def random(self) -> float:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            return 0.999999
        return float(self._base.random())

    def base_random(self) -> float:
        """Unmodified underlying RNG draw for non-shock physiological events (e.g. CPB reperfusion)."""
        return float(self._base.random())

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._base, name)


def _start(engine) -> None:
    engine.actions.record(engine.state.time, ACTION_EVENT_START, label=EVENT)
    if not isinstance(engine._shock_rng, _RefractoryShockRNG):
        engine._shock_rng = _RefractoryShockRNG(engine._shock_rng, fail_shocks=2)
    engine.set_rhythm("VFIB")


def _anesthetics_stopped(engine) -> tuple[bool, str]:
    running_iv = infusion_running(engine, *_ANESTHETIC_INFUSIONS)
    volatile_on = engine.circuit.vaporizer_on and engine.circuit.vaporizer_setting > 0.0
    n2o_on = engine.circuit.fgf_n2o > 0.0
    ecmo_volatile = engine.extracorporeal.is_active and engine.extracorporeal.state.sweep_sevo_percent > 0.0
    if not running_iv and not volatile_on and not n2o_on and not ecmo_volatile:
        return True, ""
    return False, "Stop all anesthetic infusions and inhaled agents"


def _onset(engine) -> float | None:
    records = engine.actions.since_case(ACTION_EVENT_START, labels=(EVENT,))
    return records[-1].time if records else None


def _first_since_onset(engine, action: str, label: str) -> float | None:
    """Seconds from arrest onset to the first matching action."""
    onset = _onset(engine)
    records = engine.actions.since_event(EVENT, action, labels=(label,))
    return records[0].time - onset if onset is not None and records else None


def _ecpr_established(engine) -> bool:
    """Qualifying VA ECMO / CPB eCPR rescue (Richardson 2021 ELSO targets: >= 3 L/min, MAP >= 60, SaO2 >= 92%)."""
    ec = engine.extracorporeal
    return (
        _onset(engine) is not None
        and ec.is_arterial_support
        and ec.state.blood_flow_l_min >= 3.0
        and math.isfinite(engine.state.map)
        and engine.state.map >= 60.0
        and math.isfinite(engine.state.upper_sao2)
        and engine.state.upper_sao2 >= 92.0
    )


def _circulation_restored(engine) -> bool:
    return _onset(engine) is not None and (engine.spontaneous_circulation or _ecpr_established(engine))


def _compressions_within(limit_s: float):
    def check(engine) -> bool:
        onset = _onset(engine)
        if onset is None:
            return False
        seconds = _first_since_onset(engine, ACTION_COMPRESSIONS, "on")
        if seconds is not None and seconds <= limit_s:
            return True
        if engine.hemo.compressions and engine.state.time - onset <= limit_s:
            return True
        return False
    return check


def _within(action: str, label: str, limit_s: float):
    def check(engine) -> bool:
        seconds = _first_since_onset(engine, action, label)
        return seconds is not None and seconds <= limit_s
    return check


def _require_action(action: str, label: str, message: str) -> Requirement:
    def check(engine) -> tuple[bool, str]:
        met = _first_since_onset(engine, action, label) is not None
        return met, "" if met else message
    return check


def _epinephrine_after_second_shock(engine) -> bool:
    """Count doses given during arrest after the second shock, accounting for refibrillation."""
    if _onset(engine) is None:
        return False
    shocks = 0
    epi_mcg = 0.0
    in_rosc = False
    for record in engine.actions.since_event(EVENT):
        if record.action == ACTION_CIRCULATION_RESTORED:
            in_rosc = True
        elif record.action == ACTION_SHOCK and record.label == "unsynchronized":
            in_rosc = False
            shocks += 1
        elif record.action == ACTION_COMPRESSIONS and record.label == "on":
            in_rosc = False
        elif not in_rosc and record.action == ACTION_DRUG_BOLUS and record.label == "epi" and shocks >= 2:
            epi_mcg += record.amount
    return epi_mcg >= 1000.0


def _epinephrine_exempt(engine) -> bool:
    """Epinephrine for persistent VF is unnecessary if circulation returns before a second shock."""
    if _onset(engine) is None:
        return False
    shocks = engine.actions.since_event(EVENT, ACTION_SHOCK, labels=("unsynchronized",))
    return _circulation_restored(engine) and len(shocks) < 2


def _require_epinephrine_or_rosc(engine) -> tuple[bool, str]:
    if _circulation_restored(engine):
        return True, ""
    shocks = engine.actions.since_event(EVENT, ACTION_SHOCK, labels=("unsynchronized",))
    if len(shocks) < 2:
        return False, "Deliver a second shock if VF persists, then give epinephrine 1000 mcg"
    met = _epinephrine_after_second_shock(engine)
    return met, "" if met else "Give epinephrine 1000 mcg after the second shock if VF persists"


def _require_rosc(engine) -> tuple[bool, str]:
    if not _circulation_restored(engine):
        return False, "Continue the cycle of compressions, rhythm checks, and shocks"
    if engine.hemo.compressions:
        return False, "Stop compressions once circulation returns"
    return True, ""


def _require_start_compressions_or_rosc(engine) -> tuple[bool, str]:
    if _circulation_restored(engine):
        return True, ""
    return require_all(
        lambda e: (
            (e.hemo.compressions or _first_since_onset(e, ACTION_COMPRESSIONS, "on") is not None),
            "" if (e.hemo.compressions or _first_since_onset(e, ACTION_COMPRESSIONS, "on") is not None)
            else "Start chest compressions",
        ),
        _anesthetics_stopped,
        require_oxygen_flow(),
    )(engine)


def _require_post_arrest_stable(engine) -> tuple[bool, str]:
    if _ecpr_established(engine):
        if full_cpb_bypass(engine):
            return _require_rosc(engine)
        return require_all(_require_rosc, require_tracheal_ventilation)(engine)
    return require_all(
        _require_rosc,
        require_map_at_least(),
        require_oxygenation(92.0),
        require_tracheal_ventilation,
        require_etco2_above(20),
    )(engine)


def _observe_instruction(engine) -> str:
    if engine.config.arterial_line_enabled:
        return "Follow the ECG, arterial pressure, oxygenation, and capnography."
    return "Follow the ECG, pulse oximetry, blood pressure, and capnography."


def _start_compressions_instruction(engine) -> str:
    if engine.config.arterial_line_enabled:
        recognition = "VF with loss of arterial pulse is cardiac arrest."
        feedback = (
            "<i>Judge CPR quality with the arterial line and capnography: "
            "target diastolic pressure ≥ 25 mmHg and EtCO₂ ≥ 10 mmHg.</i>"
        )
    else:
        recognition = (
            "VF with loss of the pleth waveform, an abrupt EtCO₂ drop, and absent central pulse "
            "(<b>Exam & labs → Pulse & skin</b>) is cardiac arrest."
        )
        feedback = (
            "<i>Judge CPR quality with capnography: EtCO₂ below 10 mmHg suggests poor flow.</i>"
        )
    return (
        f"{recognition} Call for help and the defibrillator, pause surgery (desufflate if laparoscopic), "
        "stop all anesthetic agents, and start <b>chest compressions</b> immediately.<br><br>"
        "Set <b>100% O₂</b> (10 L/min, air and N₂O 0) and ventilate at <b>~10/min with low PEEP (0-5 cmH₂O)</b>.<br><br>"
        f"{feedback}"
    )


def _continue_cycles_instruction(engine) -> str:
    rosc_cue = (
        "An organized rhythm with arterial pulsations and a sudden EtCO₂ jump indicates ROSC."
        if engine.config.arterial_line_enabled
        else "An organized rhythm with a returning pulse (<b>Exam & labs → Pulse & skin</b>) and a sudden EtCO₂ jump indicates ROSC."
    )
    return (
        "Run full <b>2-minute CPR cycles</b> between shocks rather than stacking shocks. "
        "Give <b>epinephrine 1 mg</b> (1000 mcg) after the 2nd shock and every 3-5 min. "
        "After the 3rd shock, give <b>amiodarone 300 mg</b> (raise from the 150 mg default) or "
        "<b>lidocaine 1-1.5 mg/kg</b>.<br><br>"
        f"<i>{rosc_cue} Search for intraoperative reversible causes (hemorrhage, hypoxia, hyperkalemia, "
        "tension pneumothorax, PE/VAE, anaphylaxis, LAST, high spinal, tamponade, ischemia).</i>"
    )


def _epinephrine_outcome(engine) -> bool:
    return _epinephrine_after_second_shock(engine)


def _ventilation_outcome(engine) -> bool:
    if _onset(engine) is None:
        return False
    if _ecpr_established(engine):
        return full_cpb_bypass(engine) or require_tracheal_ventilation(engine)[0]
    return tracheal_ventilation_confirmed(engine)


def _stability_outcome(engine) -> bool:
    if not _circulation_restored(engine) or engine.hemo.compressions:
        return False
    if _ecpr_established(engine):
        return True
    return patient_stable(engine, min_sao2=92.0, min_map=65.0)


def create_cardiac_arrest() -> Scenario:
    shock = _require_action(ACTION_SHOCK, "unsynchronized", "Deliver an unsynchronized shock")
    steps = [
        create_observe_step(EVENT, instruction=_observe_instruction),
        ScenarioStep(
            id="START_COMPRESSIONS",
            title="Start chest compressions",
            instruction=_start_compressions_instruction,
            check_requirements=_require_start_compressions_or_rosc,
            target_tab="Circulation",
        ),
        ScenarioStep(
            id="DEFIBRILLATE",
            title="Defibrillate",
            instruction=(
                "Charge the defibrillator during compressions. When ready, clear the patient, "
                "deliver an <b>unsynchronized 200 J shock</b>, and resume compressions immediately "
                "for 2 minutes.<br><br>"
                "<i>Synchronized mode will not fire in VF because there is no R wave.</i>"
            ),
            check_requirements=shock,
            target_tab="Circulation",
        ),
        ScenarioStep(
            id="CONTINUE_CYCLES",
            title="Continue the resuscitation cycle",
            instruction=_continue_cycles_instruction,
            check_requirements=_require_epinephrine_or_rosc,
            target_tab="Medications",
        ),
        ScenarioStep(
            id="POST_ARREST",
            title="Stabilize after return of circulation",
            instruction=(
                "Stop compressions once a perfusing rhythm returns. Maintain <b>MAP ≥ 65 mmHg</b> "
                "with norepinephrine or epinephrine and ventilate to normocapnia.<br><br>"
                "<i>Titrate oxygen to SpO₂ 92-98%, investigate the cause, get a 12-lead ECG, "
                "and plan temperature control.</i>"
            ),
            check_requirements=_require_post_arrest_stable,
        ),
    ]
    return Scenario(
        id="cardiac_arrest",
        name="Cardiac arrest",
        setup_engine=_prepare_cardiac_arrest,
        briefing=CRISIS_BRIEFING,
        steps=steps,
        events=(CaseEvent(EVENT, CRISIS_ONSET_S, "The ECG changes abruptly and the pulse is lost.", _start),),
        outcomes=(
            CaseOutcome("compressions", "Compressions within 1 minute of arrest",
                        _compressions_within(60.0),
                        "Start compressions as soon as arrest is recognized.", milestone=True),
            CaseOutcome("anesthetics", "Anesthetic agents stopped",
                        lambda engine: _onset(engine) is not None and _anesthetics_stopped(engine)[0],
                        "Stop all anesthetic infusions and volatile agents during cardiac arrest.", milestone=True),
            CaseOutcome("defibrillation", "First shock within 2 minutes of arrest",
                        _within(ACTION_SHOCK, "unsynchronized", 120.0),
                        "Defibrillate VF as soon as a defibrillator is available.", milestone=True),
            CaseOutcome("epinephrine", "Epinephrine 1 mg given for persistent VF",
                        _epinephrine_outcome,
                        "Give epinephrine 1 mg (1000 mcg) after the second shock for persistent VF.",
                        milestone=True, exempt_when=_epinephrine_exempt),
            CaseOutcome("rosc", "Circulation restored", _circulation_restored,
                        "Shockable rhythms respond best to early defibrillation with good compressions."),
            CaseOutcome("ventilation", "Tracheal ventilation maintained",
                        _ventilation_outcome,
                        "Keep ventilating with oxygen throughout the arrest."),
            CaseOutcome("stability", "Oxygenation and circulation stable",
                        _stability_outcome,
                        "Support pressure and oxygenation after circulation returns."),
        ),
    )
