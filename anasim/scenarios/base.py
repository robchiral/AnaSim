"""Case definitions and the requirement helpers for guided steps."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from anasim.core import monitors as monitor_core
from anasim.core import projection as projection_core
from anasim.core import runtime as runtime_core
from anasim.core.action_log import (
    ACTION_AIRWAY,
    ACTION_BAG_MASK,
    ACTION_BLOOD_GAS,
    ACTION_DRUG_BOLUS,
    ACTION_EVENT_START,
    ACTION_EVENT_STOP,
    ACTION_EXTRACORPOREAL,
    ACTION_FGF,
    ACTION_FLUID,
    ACTION_INFUSION_RATE,
    ACTION_TCI_TARGET,
    ACTION_VAPORIZER,
    ActionLog,
    ActionRecord,
)
from anasim.core.constants import MIN_DT_S
from anasim.core.drug_registry import get_drug_spec
from anasim.core.monitors import build_trend_point, display_int
from anasim.core.projection import (
    assisted_positive_pressure,
    circuit_connected,
    is_esophageal_intubation,
    mask_leak,
    seed_arterial_monitors,
    sync_state_from_models,
)
from anasim.core.state import AirwayType, WaveformSample
from anasim.machine.ventilator import MIN_DELIVERABLE_PRESSURE_CMH2O
from anasim.monitors.neuromuscular import NeuromuscularMonitor
from anasim.physiology.malignant_hyperthermia import dantrolene_twitch_fraction

if TYPE_CHECKING:
    from anasim.core.engine import SimulationEngine

ControlTab = Literal["Machine", "Medications", "Circulation", "Labs"]
Requirement = Callable[["SimulationEngine"], tuple[bool, str]]
Condition = Callable[["SimulationEngine"], bool]
Instruction = str | Callable[["SimulationEngine"], str]

MONITOR_BP_INDEX = {"sbp": 0, "dbp": 1, "map": 2}
MONITOR_DISPLAY_FIELD = {
    "hr": "display_hr",
    "bis": "display_bis",
    "etco2": "display_etco2",
    "spo2": "display_spo2",
}


_STALE_BP_MESSAGE = "Measure blood pressure again"


@dataclass
class ScenarioStep:
    id: str
    title: str
    instruction: Instruction
    check_requirements: Requirement
    target_tab: ControlTab | None = None
    # Steps with dosing guidance can provide a variant for sessions allowing TCI.
    tci_instruction: str | None = None

    def instruction_for(self, engine) -> str:
        if callable(self.instruction):
            return self.instruction(engine)
        if engine.config.tci_enabled and self.tci_instruction is not None:
            return self.tci_instruction
        return self.instruction


@dataclass(frozen=True)
class CaseOutcome:
    id: str
    label: str
    check: Condition
    review: str  # Debrief point and hint when the outcome is missing
    milestone: bool = False  # Stays credited once achieved
    on_action: str | None = None  # Checked only when this action occurs
    exempt_when: Condition | None = None  # Marks an unachieved outcome unnecessary/exempt


@dataclass(frozen=True)
class CaseEvent:
    id: str
    at: float  # Earliest simulated seconds after the case starts
    cue: Instruction  # Empty string for silent physiological onset events
    apply: Callable[[SimulationEngine], None]
    when: Condition | None = None  # Optional physiological gate after `at`

    def cue_for(self, engine) -> str:
        return self.cue(engine) if callable(self.cue) else self.cue


@dataclass(frozen=True)
class CaseAction:
    id: str
    label: str
    apply: Callable[[SimulationEngine], None]
    available: Condition
    completed_label: str


@dataclass
class CrisisPhase:
    """Tracks delayed crisis onset and learner visibility across scenario events."""

    started: bool = False
    visible: bool = False

    def reset(self) -> None:
        self.started = False
        self.visible = False

    def mark_started(self, _engine=None) -> None:
        self.started = True

    def mark_visible(self, _engine=None) -> None:
        self.visible = True


@dataclass
class Scenario:
    id: str
    name: str
    steps: list[ScenarioStep] = field(default_factory=list)
    setup_engine: Callable[[SimulationEngine], None] | None = None
    briefing: str = ""
    outcomes: tuple[CaseOutcome, ...] = ()
    events: tuple[CaseEvent, ...] = ()
    actions: tuple[CaseAction, ...] = ()
    hint_override: Callable[[SimulationEngine], str | None] | None = None

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self) -> Iterator[ScenarioStep]:
        return iter(self.steps)

    def __getitem__(self, idx: int) -> ScenarioStep:
        return self.steps[idx]

    def prepare(self, engine) -> None:
        """Apply scenario-specific starting conditions."""
        if self.setup_engine is not None:
            self.setup_engine(engine)


def action_taken_in_case(engine, action: str, *labels: str) -> bool:
    """Return whether a matching learner action occurred during this case."""
    records = engine.actions.since_case(action, labels=labels or None)
    return bool(records)


def require_airway_selected(airway_type: str) -> Requirement:
    """Require selection of an airway type during this case."""
    target, label = {
        "None": (AirwayType.NONE, "Disconnected"),
        "Mask": (AirwayType.MASK, "Facemask"),
        "SGA": (AirwayType.SGA, "SGA"),
        "ETT": (AirwayType.ETT, "Tracheal tube"),
        "FONA": (AirwayType.FONA, "Emergency surgical airway (eFONA)"),
    }[airway_type]

    def check(engine) -> tuple[bool, str]:
        selected = action_taken_in_case(engine, ACTION_AIRWAY, target.value)
        met = selected and engine.state.airway_mode == target
        return met, "" if met else f"Select {label}"
    return check


def _oxygen_flow_state(
    engine,
    *,
    min_o2: float,
    max_air: float,
    o2_prefix: str,
    numeric_gas: bool,
) -> tuple[bool, str]:
    circuit = engine.circuit
    delivered_o2 = circuit.delivered_o2_flow()
    o2_ok = delivered_o2 >= min_o2
    air_ok = circuit.fgf_air < max_air if numeric_gas else circuit.fgf_air <= max_air
    n2o_ok = circuit.fgf_n2o <= 0.1
    if o2_ok and air_ok and n2o_ok:
        return True, ""
    msgs = []
    if not o2_ok:
        msgs.append(f"{o2_prefix}: {format_unmet_float(delivered_o2, low=min_o2, strip=True)}/{min_o2:g}+ L/min")
    if not air_ok:
        msgs.append(f"Air: {round(circuit.fgf_air, 1):g}/0 L/min" if numeric_gas else "Set air to 0 L/min")
    if not n2o_ok:
        msgs.append(f"N₂O: {round(circuit.fgf_n2o, 1):g}/0 L/min" if numeric_gas else "Set N₂O to 0 L/min")
    return False, join_messages(msgs)


def _fgf_preox_state(engine, *, min_o2: float = 8.0) -> tuple[bool, str]:
    """Return whether current fresh gas flow is adequate for preoxygenation."""
    return _oxygen_flow_state(engine, min_o2=min_o2, max_air=1.0, o2_prefix="Delivered O₂", numeric_gas=True)


def require_oxygen_flow(min_o2: float = 8.0) -> Requirement:
    """Require supplied oxygen flow with air and N₂O off."""
    def check(engine) -> tuple[bool, str]:
        return _oxygen_flow_state(engine, min_o2=min_o2, max_air=0.1, o2_prefix="O₂ flow", numeric_gas=False)
    return check


def require_fgf_set_for_preox(engine) -> tuple[bool, str]:
    """Require a fresh gas flow action and adequate current preoxygenation flow."""
    state_met, message = _fgf_preox_state(engine)
    action_met = action_taken_in_case(engine, ACTION_FGF)
    if not state_met:
        return False, message
    return action_met, "" if action_met else "Set fresh gas flow"


def require_preoxygenation(engine) -> tuple[bool, str]:
    """Require oxygen by mask until the gas monitor shows end-tidal O₂ ≥ 85%."""
    flow_ok, message = _fgf_preox_state(engine, min_o2=6.0)
    if not flow_ok:
        return False, message
    if engine.state.airway_mode != AirwayType.MASK:
        return False, "Apply the facemask"
    et_o2 = engine.state.et_o2
    if not engine.state.etco2_signal_valid or not math.isfinite(et_o2):
        return False, "Continue preoxygenation (awaiting gas monitor sample)"
    ready = et_o2 >= 85.0
    shown_eto2 = format_unmet_int(et_o2, low=85.0)
    return ready, "" if ready else f"Continue preoxygenation (EtO₂ {shown_eto2}%/85%+)"


def monitor_value(engine, attr: str):
    """Return the learner-facing monitor value for a vital sign."""
    bp_index = MONITOR_BP_INDEX.get(attr)
    if bp_index is not None:
        pressure = engine.state.monitored_blood_pressure(
            engine.config.arterial_line_enabled
        )
        return pressure[bp_index]
    try:
        return getattr(engine.state, MONITOR_DISPLAY_FIELD[attr])
    except KeyError as exc:
        raise ValueError(f"Unsupported monitor value: {attr!r}") from exc


def format_unmet_int(
    value: float,
    *,
    low: float | None = None,
    high: float | None = None,
) -> int | str:
    """Format an unmet monitor value as an integer that stays outside passing bounds."""
    if not math.isfinite(value):
        return "--"
    shown = int(display_int(value))
    if low is not None and (high is None or value <= low):
        shown = min(shown, int(display_int(low)) - 1)
    if high is not None and (low is None or value >= high):
        shown = max(shown, int(display_int(high)) + 1)
    return shown


def format_unmet_float(
    value: float,
    *,
    low: float | None = None,
    high: float | None = None,
    decimals: int = 1,
    strip: bool = False,
) -> str:
    """Format an unmet float value with directional rounding so it stays visibly outside passing bounds."""
    if not math.isfinite(value):
        return "--"
    scale = 10 ** decimals
    eps = 1e-12
    if low is not None and (high is None or value < low):
        shown_scaled = min(math.floor(value * scale + 0.5 + eps), math.ceil(low * scale - eps) - 1)
    elif high is not None and (low is None or value > high):
        shown_scaled = max(math.floor(value * scale + 0.5 + eps), math.floor(high * scale + eps) + 1)
    else:
        shown_scaled = math.floor(value * scale + 0.5 + eps)
    shown = shown_scaled / scale
    if strip:
        return f"{shown:.{decimals}f}".rstrip("0").rstrip(".")
    return f"{shown:.{decimals}f}"


def join_messages(messages) -> str:
    """Join non-empty requirement messages consistently."""
    return ", ".join(message for message in messages if message)


def _action_records(engine, *actions: str, labels: tuple[str, ...], event_name: str | None = None):
    if event_name is not None:
        return engine.actions.since_event(event_name, *actions, labels=labels)
    return engine.actions.since_case(*actions, labels=labels)


def bolus_given_in_case(engine, drug_key: str, *, event_name: str | None = None) -> bool:
    """Check a bolus since the case or the named crisis began."""
    records = _action_records(engine, ACTION_DRUG_BOLUS, labels=(drug_key,), event_name=event_name)
    return any(record.amount > 0 for record in records)


def infusion_set_in_case(engine, *drug_keys: str, event_name: str | None = None) -> bool:
    """Check an infusion action since the case or the named crisis began."""
    records = _action_records(
        engine, ACTION_INFUSION_RATE, ACTION_TCI_TARGET, labels=drug_keys, event_name=event_name,
    )
    return any(record.amount > 0 for record in records)


def infusion_running(engine, *drug_keys: str) -> bool:
    """Return True when a drug is running by manual rate or TCI target."""
    states = (engine.get_drug_state(key) for key in drug_keys)
    return any(state["rate"] > 0 or state["target"] > 0 for state in states)


def require_fluid_bolus(
    min_ml: float,
    labels: tuple[str, ...],
    fail_prefix: str = "Give fluid bolus",
    event_name: str | None = None,
) -> Requirement:
    """Check requested bolus volume; delivery continues at the pump rate."""
    def check(engine) -> tuple[bool, str]:
        volume_requested = sum(record.amount for record in _action_records(
            engine, ACTION_FLUID, labels=labels, event_name=event_name,
        ))
        if volume_requested >= min_ml:
            return True, ""
        if volume_requested > 0.0:
            shown_vol = format_unmet_int(volume_requested, low=min_ml)
            return False, f"{fail_prefix} ({shown_vol}/{min_ml:.0f} mL requested)"
        return False, f"{fail_prefix} ({min_ml:.0f} mL)"
    return check


def require_infusion_started(*drug_keys: str, fail_message: str, event_name: str | None = None) -> Requirement:
    """Require a running infusion set during this case or crisis."""
    def check(engine) -> tuple[bool, str]:
        if any(
            infusion_set_in_case(engine, key, event_name=event_name) and infusion_running(engine, key)
            for key in drug_keys
        ):
            return True, ""
        if infusion_running(engine, *drug_keys):
            has_tci = engine.config.tci_enabled and any(get_drug_spec(key).has_tci for key in drug_keys)
            control = "infusion rate or TCI target" if has_tci else "infusion rate"
            return False, f"Adjust the {control}"
        return False, fail_message
    return check


def require_infusion_running(drug_key: str, fail_message: str) -> Requirement:
    """Check that an infusion is running, whatever started it."""
    def check(engine) -> tuple[bool, str]:
        running = infusion_running(engine, drug_key)
        return running, "" if running else fail_message
    return check


def require_vasopressor_if_hypotensive(
    *drug_keys: str,
    fail_message: str,
    event_name: str | None = None,
    bolus_keys: tuple[str, ...] = (),
) -> Requirement:
    """Accept recovered pressure, or require pressor treatment for persistent hypotension."""
    map_check = require_map_at_least(65)
    infusion_check = require_infusion_started(*drug_keys, fail_message=fail_message, event_name=event_name)

    def check(engine) -> tuple[bool, str]:
        map_ok, map_message = map_check(engine)
        if map_ok:
            return True, ""
        infusion_ok, infusion_message = infusion_check(engine)
        if infusion_ok:
            return True, ""
        if bolus_keys and any(bolus_given_in_case(engine, key, event_name=event_name) for key in bolus_keys):
            return True, ""
        if map_message == _STALE_BP_MESSAGE:
            return False, f"{infusion_message}, or measure blood pressure again"
        return False, infusion_message
    return check


def require_infusions_stopped(*drug_keys: str, fail_message: str) -> Requirement:
    """Require each named infusion to be stopped during this case."""
    def check(engine) -> tuple[bool, str]:
        for drug_key in drug_keys:
            stopped = not infusion_running(engine, drug_key)
            records = engine.actions.since_case(
                ACTION_INFUSION_RATE,
                ACTION_TCI_TARGET,
                labels=(drug_key,),
            )
            stopped_in_case = any(record.amount <= 0 for record in records)
            if not (stopped and stopped_in_case):
                return False, fail_message
        return True, ""
    return check


def require_drug_bolus(drug_key: str, fail_message: str) -> Requirement:
    """Check that a drug bolus was given during this case."""
    def check(engine) -> tuple[bool, str]:
        met = bolus_given_in_case(engine, drug_key)
        return (True, "") if met else (False, fail_message)
    return check


class CrisisStartMAP:
    """Monitored MAP when a crisis starts, recorded by the case event."""

    def __init__(self) -> None:
        self.value: float | None = None

    def record(self, engine) -> None:
        val = monitor_value(engine, "map")
        self.value = val if math.isfinite(val) and val > 0.0 else None


def require_hypotension_or_treatment(
    start: CrisisStartMAP, event_name: str, prompt: str, pressors: tuple[str, ...] = ("nore",),
) -> Requirement:
    """Accept the observed pressure fall or prompt treatment that may prevent it.

    Maintenance can begin near 65 mmHg, so the absolute threshold alone can be
    met before the crisis has changed anything.
    """
    def check(engine) -> tuple[bool, str]:
        map_val = monitor_value(engine, "map")
        threshold = 65.0 if start.value is None else min(65.0, 0.8 * start.value)
        fluids = engine.actions.since_event(
            event_name, ACTION_FLUID,
            labels=("crystalloid", "plasmalyte", "saline", "colloid", "blood", "ffp", "platelets", "cryoprecipitate"),
        )
        pressor_boluses = engine.actions.since_event(
            event_name, ACTION_DRUG_BOLUS, labels=pressors,
        )
        pressor_treated = any(record.amount > 0 for record in pressor_boluses)
        if not pressor_treated:
            event_starts = engine.actions.since_case(ACTION_EVENT_START, labels=(event_name,))
            event_t = event_starts[-1].time if event_starts else None
            for drug in pressors:
                if infusion_running(engine, drug):
                    pressor_treated = True
                    break
                if event_t is not None and (
                    engine.infusion_delivered_since(drug, event_t)
                    or engine.tci_delivered_since(drug, event_t, min_target=1e-9)
                ):
                    pressor_treated = True
                    break
        controlled = engine.actions.since_event(event_name, ACTION_EVENT_STOP, labels=(event_name,))
        treated = (
            any(record.amount > 0 for record in fluids)
            or pressor_treated
            or bool(controlled)
        )
        failed_cuff_in_shock = (
            not engine.config.arterial_line_enabled
            and engine.state.nibp_measurement_failed
            and engine.state.map < threshold
        )
        stale_cuff = (
            not engine.config.arterial_line_enabled
            and not engine.state.nibp_measurement_failed
            and (
                engine.state.nibp_timestamp is None
                or engine.state.time - engine.state.nibp_timestamp > 60.0
            )
        )
        met = treated or failed_cuff_in_shock or (
            not stale_cuff and math.isfinite(map_val) and 0.0 < map_val < threshold
        )
        if met:
            return True, ""
        if stale_cuff or not math.isfinite(map_val) or map_val <= 0.0:
            return False, f"{_STALE_BP_MESSAGE}; {prompt}"
        shown_map = max(int(display_int(map_val)), round(threshold))
        return False, f"MAP: {shown_map}/<{threshold:.0f} mmHg; {prompt}"
    return check


def require_crisis_stopped(event_name: str, fail_message: str) -> Requirement:
    """Accept source control at any point after this crisis began."""
    def check(engine) -> tuple[bool, str]:
        stopped = bool(engine.actions.since_event(event_name, ACTION_EVENT_STOP, labels=(event_name,)))
        if stopped and not engine.event_active(event_name):
            return True, ""
        return False, fail_message
    return check


def require_crisis_resolved_with_map(
    event_name: str, map_threshold: float = 65, fail_crisis: str = "Stop crisis event",
) -> Requirement:
    """Check that a crisis has stopped, MAP meets a threshold, and ventilation and oxygenation are adequate."""
    return require_all(
        require_map_at_least(map_threshold),
        require_oxygenation(),
        require_tracheal_ventilation,
        lambda engine: (not engine.event_active(event_name), fail_crisis),
        lambda engine: (patient_stable(engine), "Reassess oxygenation and perfusion"),
    )


def require_map_at_least(threshold: float = 65) -> Requirement:
    def check(engine) -> tuple[bool, str]:
        state = engine.state
        if (
            state.cardiac_arrest
            or state.chest_compressions
            or engine.hemo.compressions
            or not engine.spontaneous_circulation
        ):
            return False, "Confirm spontaneous perfusing rhythm"
        if not engine.config.arterial_line_enabled and (
            state.nibp_measurement_failed
            or state.nibp_timestamp is None
            or state.time - state.nibp_timestamp > 60.0
        ):
            return False, _STALE_BP_MESSAGE
        map_val = monitor_value(engine, "map")
        if not math.isfinite(map_val) or map_val < threshold:
            shown_map = format_unmet_int(map_val, low=threshold)
            return False, f"MAP: {shown_map}/{threshold:.0f}+"
        if not math.isfinite(state.map) or state.map < threshold:
            return False, "Reassess blood pressure and perfusion"
        return True, ""
    return check


def require_oxygenation(min_spo2: float = 94.0) -> Requirement:
    def check(engine) -> tuple[bool, str]:
        if not engine.state.spo2_signal_valid:
            return False, "Awaiting valid SpO₂"
        spo2 = monitor_value(engine, "spo2")
        met = math.isfinite(spo2) and spo2 >= min_spo2
        shown_spo2 = format_unmet_int(spo2, low=min_spo2)
        return met, "" if met else f"SpO₂: {shown_spo2}%/{min_spo2:.0f}%+"
    return check


def require_bag_mask_started(engine) -> tuple[bool, str]:
    """Require bag-mask ventilation to be started during this case."""
    if not math.isfinite(engine.apl_cmh2o) or engine.apl_cmh2o < MIN_DELIVERABLE_PRESSURE_CMH2O:
        return False, "Set the APL valve above 0"
    started = action_taken_in_case(engine, ACTION_BAG_MASK, "on")
    met = started and engine.bag_mask_active
    return met, "" if met else "Start bag ventilation"


def neuromuscular_response(engine) -> tuple[str, float]:
    """The more depressed of NMBA T1 height (phase I block) and TOF ratio, %."""
    state = engine.state
    if not math.isfinite(state.twitch):
        return ("T1", math.nan)
    if not math.isfinite(state.tof):
        return ("TOF ratio", math.nan)
    dantrolene_scale = max(0.01, dantrolene_twitch_fraction(state.dantrolene_ce))
    nmba_t1 = min(100.0, state.twitch / dantrolene_scale)
    return ("T1", nmba_t1) if nmba_t1 < state.tof else ("TOF ratio", state.tof)


def require_tof_count_at_most(threshold: int) -> Requirement:
    """Require a recent measured TOF count during block onset."""
    def check(engine) -> tuple[bool, str]:
        reading = engine.nmb.reading
        if reading is None or reading.mode != "tof" or engine.state.time - reading.time > 60.0:
            return False, "Measure TOF at the adductor pollicis"
        met = reading.count <= threshold
        return met, "" if met else f"TOF count: {reading.count}/{threshold} or fewer"
    return check


PUMA_MIN_BREATHS = 7
PUMA_MIN_CO2_MMHG = 7.5


def require_etco2_above(threshold: float = 20) -> Requirement:
    def check(engine) -> tuple[bool, str]:
        etco2 = monitor_value(engine, "etco2")
        signal_ok = engine.state.etco2_signal_valid and math.isfinite(etco2)
        met = signal_ok and etco2 > threshold
        shown_etco2: int | str = "--" if not signal_ok else min(int(display_int(etco2)), round(threshold))
        return met, "" if met else f"EtCO₂: {shown_etco2}/>{threshold:.0f} mmHg"
    return check


def require_sustained_capnography(
    min_etco2: float = 20.0,
    *,
    min_breaths: int = PUMA_MIN_BREATHS,
    breath_threshold: float = PUMA_MIN_CO2_MMHG,
) -> Requirement:
    """Require valid exhaled CO2 over consecutive breaths (PUMA consensus: >= 7 breaths > 7.5 mmHg)."""
    def check(engine) -> tuple[bool, str]:
        if not engine.state.etco2_signal_valid:
            return False, "Awaiting exhaled CO₂"
        etco2 = monitor_value(engine, "etco2")
        if not math.isfinite(etco2) or etco2 < min_etco2:
            shown = format_unmet_int(etco2, low=min_etco2)
            return False, f"EtCO₂: {shown}/{min_etco2:.0f}+ mmHg"
        breaths = engine.etco2_readout.consecutive_breaths_above(breath_threshold)
        if breaths < min_breaths:
            return False, f"Sustained capnography: {breaths}/{min_breaths} breaths (> {breath_threshold:g} mmHg)"
        return True, ""
    return check


def require_tracheal_ventilation(engine) -> tuple[bool, str]:
    """Require active positive-pressure ventilation through a tracheal tube or surgical airway."""
    if engine.state.airway_mode not in (AirwayType.ETT, AirwayType.FONA) or is_esophageal_intubation(engine):
        return False, "Select Tracheal tube"
    active = assisted_positive_pressure(engine)
    return active, "" if active else "Start the ventilator"


def require_mac_above(threshold: float = 0.5) -> Requirement:
    """Check end-tidal MAC as the gas monitor shows it, to one decimal."""
    def check(engine) -> tuple[bool, str]:
        raw = engine.state.et_mac
        if not math.isfinite(raw):
            return False, f"MAC: --/{threshold}+"
        mac = round(raw, 1)
        met = mac >= threshold
        return met, "" if met else f"MAC: {mac:.1f}/{threshold}+"
    return check


def require_vaporizer_started(engine) -> tuple[bool, str]:
    """Require the vaporizer to be turned on during this case."""
    records = engine.actions.since_case(ACTION_VAPORIZER)
    started = any(record.amount > 1e-6 for record in records)
    running = engine.circuit.vaporizer_on and engine.circuit.vaporizer_setting > 1e-6
    return (True, "") if started and running else (False, "Start sevoflurane")


def require_fgf_reduced(max_total_l_min: float) -> Requirement:
    """Require reduced flow with continued oxygen delivery during this case."""
    def check(engine) -> tuple[bool, str]:
        changed = action_taken_in_case(engine, ACTION_FGF)
        total = engine.circuit.fgf_total()
        met = changed and total <= max_total_l_min and engine.circuit.delivered_o2_flow() >= 1.0
        return met, "" if met else f"Set FGF ≤ {max_total_l_min:g} L/min with O₂ ≥ 1 L/min"
    return check


def normocapnia_bounds(engine, *, baseline_low: float = 35.0) -> tuple[int, int]:
    """Expected displayed EtCO2 range (mmHg) adjusted for resting PaCO2 (pregnancy) and COPD dead space."""
    paco2_drop = max(0.0, 40.0 - engine.resp.paco2_setpoint)
    copd_shift = 4.0 * max(0.0, engine.patient.copd_severity)
    low = max(20, round(baseline_low - paco2_drop - copd_shift))
    high = max(low + 8, round(45.0 - paco2_drop))
    return low, high


def check_etco2_range(engine, low: int, high: int) -> tuple[bool, str]:
    """Require a valid displayed EtCO2 within the inclusive [low, high] mmHg bounds."""
    if not engine.state.etco2_signal_valid:
        return False, "Awaiting exhaled CO₂"
    etco2 = monitor_value(engine, "etco2")
    if not math.isfinite(etco2):
        return False, f"EtCO₂: --/{low}-{high} mmHg"
    rounded = int(display_int(etco2))
    met = low <= rounded <= high
    shown_etco2 = format_unmet_int(etco2, low=low, high=high)
    return met, "" if met else f"EtCO₂: {shown_etco2}/{low}-{high} mmHg"


def require_all(*checks: Requirement) -> Requirement:
    def combined(engine) -> tuple[bool, str]:
        failures = []
        for check in checks:
            met, msg = check(engine)
            if not met:
                failures.append(msg)
        return not failures, join_messages(failures)
    return combined


def equilibrate_maintenance_fio2(
    engine, *, target_fio2: float, min_air_l_min: float, air_vo2_factor: float,
) -> None:
    """Set air/O2 fresh-gas flows for target_fio2 given patient VO2 and equilibrate circuit and lung."""
    vo2 = max(0.15, engine.resp._pulmonary_o2_uptake)
    fgf_air = max(min_air_l_min, air_vo2_factor * vo2)
    fgf_o2 = vo2 + fgf_air * (target_fio2 - 0.21) / (1.0 - target_fio2)
    engine.set_fgf(round(fgf_o2, 3), round(fgf_air, 3), 0.0)
    circuit = engine.circuit
    circuit.equilibrate(max(0.0, engine.resp._pulmonary_o2_uptake), circuit.composition.fi_agent)
    baseline_fio2 = circuit.composition.fio2
    engine.resp.equilibrate_oxygen(
        baseline_fio2, 1.0, engine.vent.settings.peep, fin2=circuit.composition.fin2,
    )
    sync_state_from_models(engine)


def equilibrate_routine_fio2(engine) -> None:
    """Equilibrate routine intraoperative maintenance air/O2 at ~45% FiO2."""
    equilibrate_maintenance_fio2(engine, target_fio2=0.45, min_air_l_min=1.2, air_vo2_factor=4.5)


def _preroll_trend_point(
    engine,
    rel_time: float,
    *,
    last_nibp: tuple[float, float] | None,
) -> dict:
    """Format one pre-case trend point matching WebSession._sample_trends()."""
    return build_trend_point(engine, rel_time, nibp_override=last_nibp)


def preroll_scenario(
    engine,
    duration_s: float,
    *,
    dt: float = 2.0,
    settle_s: float = 15.0,
    sample_interval_s: float = 5.0,
    reset_fluid_totals: bool = True,
    preserve_blood_out: bool = False,
    record_trends: bool = True,
    on_step: Callable[[SimulationEngine, float], None] | None = None,
) -> None:
    """Advance an engine through pre-case pathology, seed Trends, and reset case time to 0."""
    if duration_s <= 0.0:
        return
    was_running = engine.running
    engine.running = True
    settle = min(max(0.0, settle_s), duration_s)
    fast_duration = max(0.0, duration_s - settle)
    nibp_interval = max(60.0, float(engine.nibp.interval))

    trends: list[dict] = []
    last_nibp: tuple[float, float] | None = (
        (float(engine.state.map), -duration_s) if monitor_core.is_nibp_pulsatile(engine) else None
    )
    next_nibp_elapsed = nibp_interval
    next_sample_elapsed = 0.0

    def maybe_record(elapsed: float) -> None:
        nonlocal last_nibp, next_nibp_elapsed, next_sample_elapsed
        if not record_trends or elapsed >= duration_s - 1e-6:
            return
        rel_time = elapsed - duration_s
        if elapsed >= next_nibp_elapsed - 1e-6:
            last_nibp = (float(engine.state.map), rel_time) if monitor_core.is_nibp_pulsatile(engine) else None
            next_nibp_elapsed += nibp_interval
        if elapsed >= next_sample_elapsed - 1e-6:
            trends.append(_preroll_trend_point(engine, rel_time, last_nibp=last_nibp))
            next_sample_elapsed += sample_interval_s

    elapsed = 0.0
    maybe_record(0.0)
    while elapsed < fast_duration - 1e-9:
        step_dt = min(dt, fast_duration - elapsed)
        runtime_core.step_simulation(engine, step_dt, update_monitors=False)
        engine.state.time = round(engine.state.time + step_dt, 9)
        elapsed += step_dt
        if on_step is not None:
            on_step(engine, elapsed)
        maybe_record(elapsed)

    # Re-seed beat-synchronous, pulse-ox, and capnography monitors before the short 100 Hz
    # settle so stale pre-roll slugs do not bias initial SpO2, EtCO2, or alarms.
    seed_arterial_monitors(engine, engine.hemo.state)
    spo2_seed = float(projection_core.pulse_ox_target_spo2(engine))
    engine.spo2_mon.display_saturation = spo2_seed
    engine.spo2_mon.reset_delay(spo2_seed)
    engine.capno.reset()
    engine.etco2_readout.reset()
    engine.alarms._violation_s.clear()
    engine.state.alarms = {}

    while elapsed < duration_s - 1e-9:
        rem = duration_s - elapsed
        if rem < MIN_DT_S:
            break
        step_dt = min(1.0, rem)
        engine.step(step_dt)
        elapsed += step_dt
        if on_step is not None:
            on_step(engine, elapsed)
        maybe_record(elapsed)

    # Reset visible clock, ephemeral monitor buffers, and setup actions back to t = 0.
    state = engine.state
    preroll_end_time = float(state.time)
    state.time = 0.0
    if engine.defibrillator.ready_at is not None:
        engine.defibrillator.ready_at = max(0.0, engine.defibrillator.ready_at - preroll_end_time)
    engine.defibrillator.last_shock = None
    engine._last_rosc_time = -math.inf
    engine._last_rosc_action_index = -1
    engine._next_nibp_time = 0.0
    engine.nibp.reset()
    monitor_core.seed_nibp_reading(engine)
    monitor_core.refresh_instant_alarms(engine)
    nmb_baseline = engine.nmb.baseline
    engine.nmb = NeuromuscularMonitor()
    engine.nmb.baseline = nmb_baseline
    for key in engine.tci:
        engine._recompute_tci(key, 0.0)
    engine._tci_accumulators.clear()
    engine._tci_delivery_spans.clear()
    engine._infusion_delivery_spans.clear()
    engine._pending_auto_feedback.clear()
    engine._active_overlap_warnings.clear()
    engine._overlap_check_accum_s = 0.0
    engine._unopposed_neo_since = None
    engine._cpr_perfusing_since = None
    engine._deferred_nmb_check = False
    engine._paralyzed_awake_s = 0.0
    engine._induction_proj_cache = None
    engine._maintenance_fluid_explicit = False
    engine._circulation_lost_logged = False
    engine._awaiting_native_rosc = False
    if engine.neuraxial.last_procedure_time_s is not None:
        engine.neuraxial.last_procedure_time_s -= preroll_end_time
    engine.pk_sevo.cumulative_metabolized_l = 0.0
    spec = engine.disturbances.spec
    if engine.disturbance_active and spec is not None:
        if not spec.finite:
            engine.disturbance_start_time = -spec.established_s
        else:
            engine.disturbance_start_time = float(engine.disturbance_start_time) - preroll_end_time
    else:
        engine.disturbance_start_time = 0.0
        engine.resp._nociceptive_drive = 0.0
        engine.resp._resting_pco2 = None
    engine.intubation_start_time = None
    engine._airway_stimuli.clear()
    engine._extubation_stimulus_until = 0.0
    engine._last_succinylcholine_time = None
    engine.compressions_started_at = None
    engine._pulseless_s = 0.0
    engine.vent.breath_count = 0
    engine.airway_crisis._last_vent_breath_count = 0
    engine.blood_gases.clear()
    engine.acts.clear()
    engine.coag_panels.clear()
    engine.rotems.clear()
    engine.glucoses.clear()
    engine.exam_findings.clear()
    engine.magnesium_infused_g = 0.0
    engine.txa_infused_mg = 0.0
    engine._txa_bolus_mg = 0.0
    engine._dantrolene_given_mg = 0.0
    engine.methemoglobin.cumulative_mb_mg = 0.0
    engine.toxicity.total_lipid_ml = 0.0
    engine.neuraxial.last_check = None
    engine.coagulation.cumulative_protamine_mg = 0.0
    if reset_fluid_totals:
        engine.pending_infusions.clear()
        hemo = engine.hemo
        hemo._hyperosmolar_load = 0.0
        hemo._pending_hyperosmolar_load = 0.0
        hemo._hyperosmolar_svr_factor = 1.0
        hemo.total_crystalloid_in_ml = 0.0
        hemo.total_colloid_in_ml = 0.0
        hemo.total_blood_in_ml = 0.0
        hemo.total_urine_out_ml = 0.0
        hemo.total_osmotic_plasma_shift_ml = 0.0
        if not preserve_blood_out:
            hemo.total_blood_out_ml = 0.0
            engine._pk_blood_out_ml = 0.0
        state.fluid_in_ml = 0.0
        state.colloid_in_ml = 0.0
        state.blood_in_ml = 0.0
        state.urine_out_ml = 0.0
        state.blood_out_ml = float(hemo.total_blood_out_ml)
        state.net_fluid_ml = -state.blood_out_ml
    engine.resp.gas_transport.reset_counters(include_ecmo=True)
    engine.output_buffer.clear()
    engine.output_buffer.append(WaveformSample(
        0.0, state.ecg_voltage, state.pleth_voltage, state.capno_co2, state.art_pressure,
        state.paw, state.flow, state.volume, 0, state.cvp,
    ))
    engine.actions = ActionLog()
    engine.vaporizer.refill(engine.vaporizer.CAPACITY_ML)
    engine.thermal._pending_fluid_heat_j = 0.0
    engine.thermal.scale_pending_extracorporeal_heat(0.0)
    engine.running = was_running
    if record_trends:
        engine._preroll_trends = trends


def create_observe_step(
    label: str,
    action: str = ACTION_EVENT_START,
    instruction: Instruction = (
        "Follow blood pressure, oxygenation, capnography, and airway pressure."
    ),
    *,
    check: Requirement | None = None,
) -> ScenarioStep:
    """Wait for the case event; the learner cannot start it."""
    suffix = " The case progresses automatically while the simulation runs."
    full_instruction: Instruction = (
        (lambda engine: f"{instruction(engine)}{suffix}")
        if callable(instruction)
        else f"{instruction}{suffix}"
    )
    return ScenarioStep(
        id="OBSERVE",
        title="Observe the patient",
        instruction=full_instruction,
        check_requirements=check or (lambda engine: (action_taken_in_case(engine, action, label), "")),
    )


def full_cpb_bypass(engine) -> bool:
    """Whether full CPB is perfusing systemically with negligible pulmonary blood flow."""
    ec = engine.extracorporeal
    return (
        ec.is_cpb
        and projection_core.is_arterial_mechanical_perfusing(engine)
        and engine.hemo.state.pulmonary_flow <= 0.1
    )


_ANESTHETIC_INFUSIONS = (
    "propofol", "remimazolam", "remi", "fentanyl", "morphine", "hydromorphone",
    "midazolam", "ketamine", "dexmedetomidine",
)


def setup_epidural_topup(engine) -> None:
    """Prepare an awake patient with an epidural catheter ready for a surgical top-up bolus."""
    engine.place_epidural(True)
    engine.set_fgf(10.0, 0.0, 0.0)
    engine.set_apl_valve(20.0)


def anesthetics_stopped(engine, *, agent_threshold: float = 1e-6) -> bool:
    """Return whether IV anesthetic infusions, vaporizer, N2O, and ECMO volatile are stopped."""
    running_iv = infusion_running(engine, *_ANESTHETIC_INFUSIONS)
    if agent_threshold <= 1e-6:
        volatile_on = engine.circuit.vaporizer_on and engine.circuit.vaporizer_setting > agent_threshold
        n2o_on = engine.circuit.fgf_n2o > agent_threshold
        ecmo_volatile = engine.extracorporeal.is_active and engine.extracorporeal.state.sweep_sevo_percent > agent_threshold
    else:
        volatile_on = engine.circuit.vaporizer_on and engine.circuit.vaporizer_setting >= agent_threshold
        n2o_on = engine.circuit.fgf_n2o >= agent_threshold
        ecmo_volatile = engine.extracorporeal.is_active and engine.extracorporeal.state.sweep_sevo_percent >= agent_threshold
    return not running_iv and not volatile_on and not n2o_on and not ecmo_volatile


def infusion_delivered(
    rates: tuple[ActionRecord, ...],
    now: float,
    minimum_rate: float = 1e-9,
) -> bool:
    """Return True if any infusion rate >= minimum_rate ran for positive simulation time."""
    by_label: dict[str, list[ActionRecord]] = {}
    for record in rates:
        by_label.setdefault(record.label, []).append(record)
    for label_records in by_label.values():
        end = now
        for record in reversed(label_records):
            if record.amount >= minimum_rate and record.time < end:
                return True
            end = record.time
    return False


def ordered_action_samples[T](
    engine,
    action: str,
    samples: Iterable[T],
) -> list[tuple[int, T]]:
    """Pair lab samples with their ordered ActionLog indices (oldest to newest)."""
    indices = engine.actions.indices_for(action)
    sample_list = list(samples)
    if len(indices) == len(sample_list):
        return list(zip(indices, sample_list, strict=True))
    return [(-1, sample) for sample in sample_list]


def latest_blood_gas(
    engine,
    *,
    since: float = -1.0,
    since_action_index: int | None = None,
    sites: tuple[str, ...] | None = None,
    ready_only: bool = False,
):
    """Return the most recent drawn blood gas matching optional start time/order and site filter."""
    paired = ordered_action_samples(engine, ACTION_BLOOD_GAS, engine.blood_gases)
    for idx, sample in reversed(paired):
        if since_action_index is not None:
            if idx >= 0:
                if idx <= since_action_index:
                    continue
            elif sample.drawn_at < since - 1e-6:
                continue
        elif sample.drawn_at < since - 1e-6:
            continue
        if sites is not None and sample.site not in sites:
            continue
        if ready_only and sample.ready_at > engine.state.time + 1e-6:
            continue
        return sample
    return None


def drug_given_since_event(
    engine,
    event_name: str,
    *,
    bolus_labels: tuple[str, ...],
    infusion_labels: tuple[str, ...],
    min_bolus_amounts: dict[str, float] | None = None,
    min_infusion_amounts: dict[str, float] | None = None,
    min_total_amounts: dict[str, float] | None = None,
    min_active_rates: dict[str, float] | None = None,
    allow_active_post_event_infusion: bool = True,
) -> bool:
    """Return whether meaningful bolus or delivered infusion exposure occurred since event_name."""
    starts = engine.actions.since_case(ACTION_EVENT_START, labels=(event_name,))
    if not starts:
        return False
    event_t = starts[-1].time
    bolus_totals: dict[str, float] = {}
    for rec in engine.actions.since_event(event_name, ACTION_DRUG_BOLUS, labels=bolus_labels):
        if rec.amount > 0.0:
            bolus_totals[rec.label] = bolus_totals.get(rec.label, 0.0) + rec.amount
    if min_total_amounts is not None:
        all_keys = dict.fromkeys((*bolus_labels, *infusion_labels))
        for drug in all_keys:
            total = bolus_totals.get(drug, 0.0)
            if drug in infusion_labels:
                total += engine.infusion_delivered_amount_since(
                    drug, event_t, include_tci=True, min_tci_target=1e-9,
                )
            req = min_total_amounts.get(drug, 0.0)
            if total > 0.0 and total >= req - 1e-9:
                return True
        return False
    for drug, total in bolus_totals.items():
        req = 0.0 if min_bolus_amounts is None else min_bolus_amounts.get(drug, 0.0)
        if total > 0.0 and total >= req - 1e-9:
            return True
    for drug in infusion_labels:
        delivered = engine.infusion_delivered_amount_since(
            drug, event_t, include_tci=True, min_tci_target=1e-9,
        )
        req = 0.0 if min_infusion_amounts is None else min_infusion_amounts.get(drug, 0.0)
        if delivered > 0.0 and delivered >= req - 1e-9:
            return True
        if allow_active_post_event_infusion and delivered > 0.0:
            min_user_rate = 0.0 if min_active_rates is None else min_active_rates.get(drug, 0.0)
            min_internal = engine._min_internal_rate(drug, min_user_rate)
            tci_ctrl = engine.tci.get(drug)
            running_now = (
                engine.infusion_rates.get(drug, 0.0) >= max(1e-9, min_internal - 1e-12)
                or (tci_ctrl is not None and tci_ctrl.target > 1e-9)
            )
            if running_now and any(
                r.amount >= max(1e-9, min_user_rate - 1e-9)
                for r in engine.actions.since_event(
                    event_name, ACTION_INFUSION_RATE, ACTION_TCI_TARGET, labels=(drug,),
                )
            ):
                return True
    return False


def effective_assisted_ventilation(
    engine,
    *,
    min_va_l_min: float = 0.8,
    min_mv_supported_l_min: float = 1.2,
    min_vte_ml: float = 120.0,
) -> bool:
    """Whether positive-pressure ventilation has delivered completed, effective breaths.

    Retains equipment checks while requiring completed supported breath spirometry and
    positive alveolar ventilation so brief activation before a breath completes, severe
    airway obstruction, or an unsealed mask cannot satisfy ventilation milestones.
    Does not require capnography, which may be low in shock or arrest.
    """
    if engine.state.esophageal_intubation or not circuit_connected(engine):
        return False
    if not assisted_positive_pressure(engine):
        return False
    mon = engine.vent.monitors
    scale = 1.0 - mask_leak(engine)
    mv_sup = float(mon.mv_supported) * scale
    tv_exp = float(mon.tv_exp) * scale
    va = float(engine.resp.state.va)
    return (
        math.isfinite(mv_sup)
        and mv_sup >= min_mv_supported_l_min
        and math.isfinite(tv_exp)
        and tv_exp >= min_vte_ml
        and math.isfinite(va)
        and va >= min_va_l_min
    )


def has_arterial_ecmo_support(engine) -> bool:
    """Whether active arterial ECMO or CPB flow (>= 2 L/min) is perfusing without arrest or CPR."""
    state = engine.state
    flow = engine.extracorporeal.state.blood_flow_l_min
    return (
        not state.cardiac_arrest
        and not state.chest_compressions
        and not engine.hemo.compressions
        and projection_core.is_arterial_mechanical_perfusing(engine)
        and math.isfinite(flow)
        and flow >= 2.0
    )


def is_circulating(engine, *, allow_va_ecmo: bool = False) -> bool:
    """Whether spontaneous circulation (or qualifying VA ECMO / CPB flow) is present."""
    if allow_va_ecmo and has_arterial_ecmo_support(engine):
        return True
    state = engine.state
    return (
        not state.cardiac_arrest
        and not state.chest_compressions
        and not engine.hemo.compressions
        and engine.spontaneous_circulation
    )


def require_ecmo_monitored_map(engine, threshold: float = 65.0) -> tuple[bool, str]:
    """Require MAP >= threshold during arterial ECMO/CPB support, allowing nonpulsatile NIBP fallback."""
    s = engine.state
    nonpulsatile = engine.hemo.state.sv <= 0.0 or (s.sbp - s.dbp) < 8.0
    if not engine.config.arterial_line_enabled:
        if nonpulsatile and s.nibp_measurement_failed:
            if not math.isfinite(s.map) or s.map < threshold:
                return False, f"MAP: {format_unmet_int(s.map, low=threshold)}/{threshold:.0f}+"
            return True, ""
        if s.nibp_measurement_failed or s.nibp_timestamp is None or s.time - s.nibp_timestamp > 60.0:
            return False, _STALE_BP_MESSAGE
    map_val = monitor_value(engine, "map")
    if not math.isfinite(map_val):
        return False, "Reassess blood pressure (NIBP unavailable)"
    if map_val < threshold:
        return False, f"MAP: {format_unmet_int(map_val, low=threshold)}/{threshold:.0f}+"
    if not math.isfinite(s.map) or s.map < threshold:
        return False, "Reassess blood pressure and perfusion"
    return True, ""


def require_perfused_map(
    engine,
    threshold: float = 65.0,
    *,
    require_min_ecmo_flow: bool = True,
) -> tuple[bool, str]:
    """Require MAP >= threshold using ECMO nonpulsatile rules when arterial mechanical support is active."""
    use_ecmo = (
        has_arterial_ecmo_support(engine)
        if require_min_ecmo_flow
        else (
            not engine.state.cardiac_arrest
            and not engine.hemo.compressions
            and projection_core.is_arterial_mechanical_perfusing(engine)
        )
    )
    if use_ecmo:
        return require_ecmo_monitored_map(engine, threshold)
    return require_map_at_least(threshold)(engine)


def require_ecmo_upper_oxygenation(
    engine,
    min_sao2: float,
    *,
    event_name: str | None = None,
) -> tuple[bool, str]:
    """Require upper-body oxygenation >= min_sao2 via post-support arterial/right-radial ABG when nonpulsatile."""
    records = engine.actions.records
    case_start = engine.actions._case_start_index
    since_idx: int | None = (case_start - 1) if (event_name is None and case_start > 0) else None
    since = 0.0
    if event_name is not None:
        for idx in range(len(records) - 1, case_start - 1, -1):
            rec = records[idx]
            if rec.action == ACTION_EVENT_START and rec.label == event_name:
                since_idx = idx
                since = rec.time
                break
    for idx in range(len(records) - 1, case_start - 1, -1):
        rec = records[idx]
        if rec.action == ACTION_EXTRACORPOREAL and rec.label in ("start_va_ecmo", "start_cpb"):
            if since_idx is None or idx > since_idx:
                since_idx = idx
                since = rec.time
            break
    latest = latest_blood_gas(
        engine,
        since=since,
        since_action_index=since_idx,
        sites=("arterial", "right_radial"),
        ready_only=True,
    )
    if latest is None:
        return False, "Confirm upper-body oxygenation with an arterial / right-radial ABG"
    sao2_val = latest.sao2
    if not math.isfinite(sao2_val) or sao2_val < min_sao2:
        return False, f"ABG SaO₂: {format_unmet_int(sao2_val, low=min_sao2)}/{min_sao2:.0f}%+"
    return True, ""


def require_perfused_oxygenation(
    engine,
    min_sao2: float,
    *,
    event_name: str | None = None,
    arterial_support: bool | None = None,
) -> tuple[bool, str]:
    """Require SpO2 >= min_sao2, or upper-body ABG SaO2 when arterial ECMO/CPB flattens pleth."""
    has_ecmo = has_arterial_ecmo_support(engine) if arterial_support is None else arterial_support
    if has_ecmo and not engine.state.spo2_signal_valid:
        return require_ecmo_upper_oxygenation(engine, min_sao2, event_name=event_name)
    return require_oxygenation(min_sao2)(engine)


def effective_sao2(engine) -> float:
    """Return upper-body SaO2 when regional arterial pools are active, otherwise systemic SaO2."""
    from anasim.core.projection import effective_upper_sao2

    return effective_upper_sao2(engine)


def patient_stable(
    engine,
    *,
    min_sao2: float = 94.0,
    min_map: float = 65.0,
    allow_va_ecmo: bool = False,
) -> bool:
    # Model values, so deterioration between cuff readings counts.
    state = engine.state
    sao2_eff = effective_sao2(engine)
    return (
        is_circulating(engine, allow_va_ecmo=allow_va_ecmo)
        and math.isfinite(sao2_eff)
        and sao2_eff >= min_sao2
        and math.isfinite(state.map)
        and state.map >= min_map
    )


def tracheal_ventilation_confirmed(engine) -> bool:
    etco2 = monitor_value(engine, "etco2")
    return (
        engine.state.airway_mode in (AirwayType.ETT, AirwayType.FONA)
        and not engine.airway_crisis.esophageal_intubation
        and effective_assisted_ventilation(engine)
        and engine.state.etco2_signal_valid
        and math.isfinite(etco2)
        and etco2 > 20
    )


def stability_outcome(
    review: str,
    *,
    when: Condition | None = None,
    min_sao2: float = 94.0,
    min_map: float = 65.0,
    allow_va_ecmo: bool = False,
) -> CaseOutcome:
    def _check_stable(engine) -> bool:
        return patient_stable(engine, min_sao2=min_sao2, min_map=min_map, allow_va_ecmo=allow_va_ecmo)

    check = _check_stable if when is None else (lambda engine: when(engine) and _check_stable(engine))
    return CaseOutcome("stability", "Oxygenation and circulation stable", check, review)


CRISIS_BRIEFING = (
    "Anesthesia is established and surgery is in progress. "
    "Monitor the patient and manage any deterioration."
)
CRISIS_ONSET_S = 30.0


def crisis_outcomes(event_name: str, volume: Requirement) -> tuple[CaseOutcome, ...]:
    stopped = require_crisis_stopped(event_name, "")

    def started(engine) -> bool:
        return action_taken_in_case(engine, ACTION_EVENT_START, event_name)

    return (
        CaseOutcome("volume", "Volume replacement started", lambda engine: volume(engine)[0],
                    "Replace circulating volume while treating the cause of shock.", milestone=True),
        CaseOutcome("source", "Cause addressed", lambda engine: stopped(engine)[0],
                    "Address the cause of deterioration alongside resuscitation."),
        CaseOutcome("ventilation", "Tracheal ventilation maintained",
                    lambda engine: started(engine) and tracheal_ventilation_confirmed(engine),
                    "Maintain ventilation and assess the airway during circulatory deterioration."),
        stability_outcome("Reassess the response to treatment and continue support until stable.", when=started),
    )
