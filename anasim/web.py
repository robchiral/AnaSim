"""One simulation session for the browser interface, with JSON commands and snapshots.

The Pyodide worker and the local server (`anasim.local`) both use `WebSession`.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from time import time as _wall_time
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from anasim import __version__
from anasim.core.action_log import (
    ACTION_AIRWAY,
    ACTION_COMPRESSIONS,
    ACTION_DRUG_BOLUS,
    ACTION_EXTRACORPOREAL,
    ACTION_LINE,
    ACTION_SHOCK,
    ACTION_VENTILATION,
    ActionRecord,
)
from anasim.core.clinical_actions import (
    COMPATIBILITY_RULES,
    ActionFeedback,
    check_airway_removal,
    check_compressions,
    check_drug_administration,
    check_ecmo_volatile,
    check_extracorporeal_start,
    check_extracorporeal_stop,
    check_fgf_n2o,
    check_fluid_administration,
    check_neuraxial_coagulation,
    check_neuraxial_hemodynamics,
    check_pacing,
    check_pe_thrombolysis,
    check_position_change,
    check_ventilation_withdrawal,
    check_volatile_in_mh,
    combine_feedback,
)
from anasim.core.constants import MAX_SIMULATION_TIME_S, MIN_DT_S, RecordingError
from anasim.core.drug_registry import get_drug_spec
from anasim.core.engine import SimulationEngine
from anasim.core.enums import RhythmType
from anasim.core.monitors import (
    build_trend_point,
    display_int,
    display_tenths,
    refresh_instant_alarms,
)
from anasim.core.projection import (
    assisted_positive_pressure,
    cached_st_analyzable_scale,
    circuit_connected,
    displayed_rr,
    effective_myocardial_temp_c,
    ventilator_active,
)
from anasim.core.state import (
    CONFIG_CHOICES,
    AirwayType,
    SimulationConfig,
    WaveformSample,
)
from anasim.core.utils import clamp01
from anasim.core.utils import require_bool as _require_bool
from anasim.monitors.alarms import LIMIT_RANGES
from anasim.monitors.bis_display import (
    emg_power_db,
    signal_quality,
    suppression_ratio,
)
from anasim.monitors.blood_gas import BloodGasResult
from anasim.monitors.ecg import displayed_rhythm
from anasim.patient import domain
from anasim.patient.conditions import POSITIONS, allowed_intraop_positions
from anasim.patient.patient import Patient
from anasim.physiology.airway_crisis import INTUBATION_TECHNIQUES
from anasim.physiology.coagulation import (
    ACTResult,
    CoagPanelResult,
    ROTEMChannelResult,
    ROTEMResult,
)
from anasim.physiology.disturbances import list_disturbance_profiles
from anasim.physiology.glucose import GlucoseResult
from anasim.physiology.methemoglobin import METHEMOGLOBIN_AGENTS
from anasim.physiology.neuraxial import SPINAL_BARICITIES
from anasim.physiology.one_lung import (
    DLT_SIZES_FR,
    ETT_DEPTH_MAX_CM,
    ETT_DEPTH_MIN_CM,
    ISOLATED_LUNG_CHOICES,
    LUNG_ISOLATION_MODES,
    NONDEP_CPAP_MAX_CMH2O,
)
from anasim.physiology.pneumoperitoneum import MAX_IAP_MMHG, MIN_IAP_MMHG
from anasim.physiology.resuscitation import SHOCK_ENERGY_J, ShockResult
from anasim.physiology.tamponade import MAX_PERICARDIAL_VOLUME_ML
from anasim.scenarios import SCENARIO_REGISTRY
from anasim.web_catalog import catalog, catalog_data

if TYPE_CHECKING:
    from anasim.core.exam import ExamFinding
    from anasim.scenarios.base import Scenario
    from anasim.scenarios.runtime import CaseRun

_INTUBATION_TECHNIQUE_SET: frozenset[str] = frozenset(INTUBATION_TECHNIQUES)


def __getattr__(name: str):
    if name == "Scenario":
        from anasim.scenarios.base import Scenario

        return Scenario
    if name == "CaseRun":
        from anasim.scenarios.runtime import CaseRun

        return CaseRun
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONFIG_CHOICES",
    "AirwayType",
    "CaseRun",
    "Patient",
    "RhythmType",
    "Scenario",
    "SimulationConfig",
    "SimulationEngine",
    "WaveformSample",
    "WebSession",
    "catalog",
    "catalog_data",
]

PATIENT_FIELDS = (
    "age",
    "weight",
    "height",
    "sex",
    "baseline_hb",
    "baseline_glucose",
    "renal_function",
    "creatinine_clearance_ml_min",
    "hepatic_function",
    "coronary_flow_reserve",
    "heart_failure",
    "aortic_stenosis",
    "pulmonary_hypertension",
    "chronic_acei_arb",
    "chronic_beta_blocker",
    "copd_severity",
    "type2_diabetes",
    "surgical_site",
    "gestational_age_weeks",
    "position",
)
CONFIG_FIELDS = (
    "concomitant_opioids",
    "mode",
    "maint_type",
    "tci_enabled",
    "arterial_line_enabled",
    "arterial_transducer_level",
    "central_line_enabled",
    "fluid_warmer_enabled",
    "patient_variability",
)

SPEED_RANGE = (0.1, 50.0)
STEP_S = 0.05  # The engine still samples waveforms every 10 ms.
MAX_REAL_DT_S = 0.2
# Average achieved speed over several frames.
SPEED_AVERAGE_S = 2.0
WAVE_WINDOW_S = 20.0  # The slower respiratory sweep
TREND_WINDOW_S = 1800
VENT_FIELDS = ("mode", "rr", "tv", "peep", "ie", "p_insp", "p_support", "t_insp", "pause", "p_max", "trigger")
IE_RATIOS = ("1:1", "1:2", "1:3", "1:4")
LOOP_INTERVAL_S = 0.03  # Spacing of loop points, about 170 per 5-second breath
# Inspired CO2 is the capnogram minimum over about one and a half breaths.
INSPIRED_CO2_WINDOW_S = (6.0, 20.0)
TIMELINE_LENGTH = 200
# Learner actions marked on the trends, besides medications and fluids.
_AIRWAY_EVENTS = {
    "None": "Airway disconnected",
    "Mask": "Facemask applied",
    "SGA": "SGA placed",
    "ETT": "Tracheal tube placed",
    "FONA": "Front-of-neck airway placed",
}
_EXTRACORPOREAL_EVENTS = {
    "start_vv_ecmo": "VV ECMO started",
    "start_va_ecmo": "VA ECMO started",
    "start_cpb": "Bypass started",
    "stop": "Extracorporeal support stopped",
}
_LINE_EVENTS = {
    "arterial_on": "Arterial line placed",
    "arterial_off": "Arterial line removed",
    "arterial_zero_heart": "Arterial line zeroed at heart",
    "arterial_zero_brain": "Arterial line zeroed at brain (EAM)",
    "central_on": "Central line placed",
    "central_off": "Central line removed",
}
# Fluid kind: (engine method, receipt label).
FLUIDS = {
    "crystalloid": ("give_fluid", "lactated Ringer's"),
    "plasmalyte": ("give_plasmalyte", "Plasma-Lyte"),
    "saline": ("give_saline", "0.9% saline"),
    "albumin": ("give_albumin", "5% albumin"),
    "d5w": ("give_d5w", "5% dextrose (D5W)"),
    "d10w": ("give_d10w", "10% dextrose (D10W)"),
    "d50w": ("give_d50w", "50% dextrose (D50W)"),
    "blood": ("give_blood", "PRBC"),
    "ffp": ("give_ffp", "FFP"),
    "platelets": ("give_platelets", "platelets"),
    "cryoprecipitate": ("give_cryoprecipitate", "cryoprecipitate"),
    "lipid": ("give_lipid_emulsion", "20% lipid emulsion over 2.5 min"),
}
_CPB_RESERVOIR_LABELS = {
    "crystalloid": FLUIDS["crystalloid"][1],
    "plasmalyte": FLUIDS["plasmalyte"][1],
    "saline": FLUIDS["saline"][1],
    "albumin": FLUIDS["albumin"][1],
    "colloid": FLUIDS["albumin"][1],
    "blood": FLUIDS["blood"][1],
}
_JSON_SEPARATORS = (",", ":")
_BLOOD_INFUSION_LABELS = frozenset({"blood", "ffp", "platelets", "cryoprecipitate"})
_NON_FLUID_INFUSION_LABELS = frozenset({"blood", "ffp", "platelets", "cryoprecipitate", "lipid"})
_NEURAXIAL_DRUGS = frozenset({"bupivacaine", "ropivacaine", "lidocaine"})
_NEURAXIAL_BARICITIES = frozenset(SPINAL_BARICITIES)
_INFORMATIONAL_FEEDBACK_CODES = frozenset({
    "intubation_note", "failed_laryngoscopy", "sga_failed", "lipid_on_extracorporeal",
})
_OVERLAP_FEEDBACK_CODES = frozenset(rule.code for rule in COMPATIBILITY_RULES)


def _validate_neuraxial_drug(drug: object, *, label: str = "neuraxial drug") -> str:
    if not isinstance(drug, str):
        raise ValueError(f"Unsupported {label}: {drug!r}")
    drug_norm = drug.strip().lower()
    if drug_norm not in _NEURAXIAL_DRUGS:
        raise ValueError(f"Unsupported {label}: {drug!r}")
    return drug_norm

SCENARIOS = {spec.id: spec for spec in SCENARIO_REGISTRY}
# Instructor event controls; cases start their own events and offer case actions instead.
EVENT_COMMANDS = frozenset({
    "hemorrhage", "anaphylaxis", "sepsis", "malignant_hyperthermia", "protamine_reaction",
    "difficult_airway", "esophageal_intubation", "right_mainstem", "pneumothorax", "pneumoperitoneum",
    "pulmonary_embolism", "venous_air_embolism", "cardiac_tamponade", "high_spinal", "neuraxial_clear",
    "last_crisis", "methemoglobinemia",
    "stop_events", "rhythm", "obstruction",
    "bronchospasm", "auto_laryngospasm", "ards_shunt", "disturbance", "disturbance_profile",
    "oxygen_supply", "gas_pipeline", "vent_drive",
})
# Commands still accepted after a case ends.
ENDED_CASE_COMMANDS = frozenset({"dismiss_feedback", "case_finish"})

LoopPoint = tuple[float | None, float | None, float | None]  # Paw, flow, volume above breath start


def _num(value, digits=None):
    """Return a JSON-safe number; non-finite values become null."""
    value = float(value)
    if not math.isfinite(value):
        return None
    if digits == 0:
        return display_int(value)
    if digits == 1:
        return display_tenths(value)
    return round(value, digits) if digits is not None else value


def _blood_gas(result: BloodGasResult) -> dict:
    return {
        "drawn_at": _num(result.drawn_at, 3), "ready_at": _num(result.ready_at, 3),
        "ph": _num(result.ph, 3), "pa_co2": _num(result.pa_co2, 1), "pao2": _num(result.pao2, 1),
        "hco3": _num(result.hco3, 2), "base_excess": _num(result.base_excess, 2),
        "lactate": _num(result.lactate, 2), "sao2": _num(result.sao2, 2), "hb": _num(result.hb, 2),
        "sodium": _num(result.sodium, 1), "potassium": _num(result.potassium, 2),
        "chloride": _num(result.chloride, 1), "ionized_calcium": _num(result.ionized_calcium, 2),
        "magnesium": _num(result.magnesium, 2), "methb_pct": _num(result.methb_pct, 1),
        "glucose": _num(result.glucose, 0),
        "fio2": _num(result.fio2, 3), "site": result.site,
        "report_temp_c": _num(result.report_temp_c, 1),
    }


def _act(result: ACTResult) -> dict:
    return {
        "drawn_at": _num(result.drawn_at, 3),
        "ready_at": _num(result.ready_at, 3),
        "act_s": _num(result.act_s, 0),
    }


def _coag_panel(result: CoagPanelResult) -> dict:
    return {
        "drawn_at": _num(result.drawn_at, 3),
        "ready_at": _num(result.ready_at, 3),
        "fibrinogen_g_l": _num(result.fibrinogen_g_l, 2),
        "platelets_10e9_l": _num(result.platelets_10e9_l, 0),
        "inr": _num(result.inr, 2),
    }


def _rotem_channel(ch: ROTEMChannelResult) -> dict:
    return {
        "ct_s": _num(ch.ct_s, 0),
        "cft_s": None if ch.cft_s is None else _num(ch.cft_s, 0),
        "alpha_deg": None if ch.alpha_deg is None else _num(ch.alpha_deg, 0),
        "a5_mm": _num(ch.a5_mm, 1),
        "a10_mm": _num(ch.a10_mm, 1),
        "mcf_mm": _num(ch.mcf_mm, 1),
        "li30_pct": None if ch.li30_pct is None else _num(ch.li30_pct, 0),
        "ml_pct": None if ch.ml_pct is None else _num(ch.ml_pct, 0),
        "tau_s": None if ch.tau_s is None else _num(ch.tau_s, 1),
    }


def _rotem(result: ROTEMResult) -> dict:
    return {
        "drawn_at": _num(result.drawn_at, 3),
        "started_at": _num(result.started_at, 3),
        "ready_at": _num(result.ready_at, 3),
        "complete_at": _num(result.complete_at, 3),
        "extem": _rotem_channel(result.extem),
        "intem": _rotem_channel(result.intem),
        "heptem": _rotem_channel(result.heptem),
        "fibtem": _rotem_channel(result.fibtem),
        "aptem": _rotem_channel(result.aptem),
    }


def _glucose(result: GlucoseResult) -> dict:
    return {
        "drawn_at": _num(result.drawn_at, 3),
        "ready_at": _num(result.ready_at, 3),
        "glucose": _num(result.glucose, 0),
    }


def _exam_finding(finding: ExamFinding) -> dict:
    return {
        "time": _num(finding.time, 1),
        "domain": finding.domain,
        "title": finding.title,
        "summary": finding.summary,
        "status": finding.status,
    }


def _timeline_text(record: ActionRecord) -> str | None:
    """Describe a learner action for the trend timeline; hidden case events are omitted."""
    action, label = record.action, record.label
    if action == ACTION_AIRWAY:
        return _AIRWAY_EVENTS.get(label)
    if action == ACTION_VENTILATION:
        return "Ventilator on" if label == "on" else "Ventilator off"
    if action == ACTION_COMPRESSIONS:
        return "Compressions started" if label == "on" else "Compressions stopped"
    if action == ACTION_SHOCK:
        kind = "Synchronized" if label == "synchronized" else "Unsynchronized"
        return f"{kind} shock {record.amount:g} J"
    if action == ACTION_EXTRACORPOREAL:
        return _EXTRACORPOREAL_EVENTS.get(label)
    if action == ACTION_LINE:
        return _LINE_EVENTS.get(label)
    return None


def _max_display_rate(spec) -> float:
    return float(spec.max_display_rate) if spec.max_display_rate is not None else 2000.0


def _round_loop_series(vals: list[float], digits: int) -> list[float | None]:
    isfinite = math.isfinite
    rnd = round
    return [rnd(v, digits) if isfinite(v) else None for v in vals]


def _pack_loop(breath: int | None, loop: list[LoopPoint]) -> dict:
    paw_vals, flow_vals, vol_vals = zip(*loop, strict=True)
    isfinite = math.isfinite
    rnd = round
    return {
        "breath": breath,
        "paw": [rnd(v, 2) if v is not None and isfinite(v) else None for v in paw_vals],
        "flow": [rnd(v, 1) if v is not None and isfinite(v) else None for v in flow_vals],
        "volume": [rnd(v, 1) if v is not None and isfinite(v) else None for v in vol_vals],
    }


def _resolve_fraction_or_percent(
    fields: dict,
    frac_key: str,
    pct_key: str,
    label: str,
    lo_frac: float,
    hi_frac: float,
) -> float | None:
    """Validate optional fractional and percent aliases for the same gas concentration."""
    frac_val = (
        domain.bounded_number(label, fields[frac_key], lo_frac, hi_frac)
        if frac_key in fields
        else None
    )
    pct_val = (
        domain.bounded_number(label, fields[pct_key], lo_frac * 100.0, hi_frac * 100.0, unit="%") / 100.0
        if pct_key in fields
        else None
    )
    if frac_val is not None and pct_val is not None and abs(frac_val - pct_val) > 1e-6:
        raise ValueError(f"Conflicting {frac_key} and {pct_key} values")
    return frac_val if frac_val is not None else pct_val


_ECMO_NUMERIC_SPECS: dict[str, tuple[str, str, str, float, float, str, float]] = {
    "blood_flow": ("active", "Extracorporeal blood flow can only be adjusted during active support", "extracorporeal blood flow", 0.0, 8.0, "L/min", 1.0),
    "sweep_gas": ("active", "Sweep gas can only be adjusted during active support", "sweep gas flow", 0.0, 15.0, "L/min", 1.0),
    "sweep_sevo": ("active", "Oxygenator sevoflurane can only be adjusted during active support", "oxygenator sevoflurane", 0.0, 8.0, "%", 1.0),
    "venous_clamp": ("cpb", "Venous line clamp can only be adjusted during active CPB", "venous clamp", 0.0, 100.0, "%", 0.01),
    "lv_vent": ("arterial", "LV venting requires VA ECMO or CPB", "LV vent flow", 0.0, 3.0, "L/min", 1.0),
}


class WebSession:
    """One simulation session driven by the browser UI."""

    _CMD_PARAMS: ClassVar[dict[object, tuple[str, frozenset[str], frozenset[str], bool]]] = {}

    def __init__(self, params: dict, recordings_dir: str | None = None, *, retain_recordings: bool = False):
        if not isinstance(params, dict) or not all(isinstance(k, str) for k in params):
            raise ValueError("Session settings must be a dict with string keys")
        params = dict(params)
        unknown = (
            set(params) - set(PATIENT_FIELDS) - set(CONFIG_FIELDS)
            - {"scenario_id", "practice_mode"}
        )
        if unknown:
            raise ValueError(f"Unknown session setting(s): {', '.join(sorted(unknown))}")

        spec = None
        scenario_id = params.pop("scenario_id", None)
        if scenario_id is not None and not isinstance(scenario_id, str):
            raise ValueError(f"Unknown scenario: {scenario_id!r}")
        practice_mode_raw = params.pop("practice_mode", "guided")
        if practice_mode_raw == "guided":
            practice_mode: Literal["guided", "independent"] = "guided"
        elif practice_mode_raw == "independent":
            practice_mode = "independent"
        else:
            raise ValueError("practice_mode must be 'guided' or 'independent'")
        if not scenario_id and practice_mode != "guided":
            raise ValueError("Independent practice requires a case")
        if scenario_id:
            if scenario_id not in SCENARIOS:
                raise ValueError(f"Unknown scenario: {scenario_id!r}")
            if "mode" in params and (
                not isinstance(params["mode"], str) or params["mode"] not in CONFIG_CHOICES["mode"]
            ):
                raise ValueError(f"Unknown mode: {params['mode']!r}")
            if "maint_type" in params and (
                not isinstance(params["maint_type"], str) or params["maint_type"] not in CONFIG_CHOICES["maint_type"]
            ):
                raise ValueError(f"Unknown maint_type: {params['maint_type']!r}")
            spec = SCENARIOS[scenario_id]
            params.update(mode=spec.start_mode, maint_type=spec.maint_type)
            if spec.arterial_line:
                params["arterial_line_enabled"] = True
            if spec.central_line:
                params["central_line_enabled"] = True
            if spec.position is not None:
                params["position"] = spec.position

        patient = Patient(**{key: params[key] for key in PATIENT_FIELDS if key in params})
        config = SimulationConfig(dt=STEP_S, **{key: params[key] for key in CONFIG_FIELDS if key in params})
        # Maintenance starts during surgery unless a scenario, such as emergence, says otherwise.
        surgery = spec.surgery if spec is not None else config.mode == "steady_state"
        if surgery:
            config.disturbance_profile = "stim_sustained_surgery"
        self.engine = SimulationEngine(patient, config)
        self.speed = 1.0
        self.achieved_speed = 1.0
        self.ended = False
        self._end_reason: str | None = None
        self.lagging = False
        self.notice: str | None = None
        self._clinical_feedback: dict | None = None
        self._observed_shock: tuple[float, bool] | None = None
        self._download: tuple[str, bytes | None, str | None, str | None, str | None, Any] | None = None
        self._last_download_bytes: bytes | None = None
        self._last_download_path: str | None = None
        self._last_download_recorder: Any = None
        self._inflight_download_recorder: Any = None
        self._pending_download_recorder: Any = None
        self._binary_download_mode = False
        self._accumulator = 0.0
        self._last_wave_time = -math.inf
        self._last_wave_buffer: np.ndarray | None = None
        self._last_nmb_time = -math.inf
        # Loops trace the breath in progress over the last completed one.
        self._loop_sample: WaveformSample | None = None
        self._loop_pending: list[WaveformSample] = []  # Flow crossing awaiting confirmation by the breath counter.
        self._loop_breath: int | None = None
        self._loop_vent_breath: int | None = None
        self._loop_seq = 0
        self._loop_has_exhaled = False
        self._loop_start = 0.0
        self._loop_index = 0
        self._loop_current: list[LoopPoint] = []
        self._loop_previous: tuple[int | None, list[LoopPoint]] | None = None
        self._loop_new: list[dict] = []
        self._loop_replay = False
        self._loop_reset = False
        self._recordings_dir: str | None = recordings_dir
        self.retain_recordings = retain_recordings
        self._ui_drug_specs = tuple(spec for spec in self.engine.get_controllable_drugs() if spec.show_in_ui)
        self._ui_drug_spec_by_key = {spec.key: spec for spec in self._ui_drug_specs}
        self._medication_history: deque[dict] = deque(maxlen=50)
        self._medication_sequence = 0
        self._intubation_technique = "dl"
        self._clock_start = _wall_time()
        # Monotonic (time, CO2) minima of the capnogram for inspired CO2.
        self._co2_window: deque[tuple[float, float]] = deque()
        self._co2_first_time = math.inf
        self._co2_last_time = -math.inf
        self._timeline: deque[dict] = deque(maxlen=TIMELINE_LENGTH)
        self._timeline_ids: deque[tuple[str, int]] = deque(maxlen=TIMELINE_LENGTH)
        self._timeline_new: list[dict] = []
        self._timeline_sequence = 0
        self._last_controls_sent: dict | None = None
        self._controls_dirty = True

        self.scenario: Scenario | None = None
        self.case_run: CaseRun | None = None
        self.step_index = 0
        self.step_met = False
        self.step_status = ""
        if spec is not None:
            from anasim.scenarios.runtime import CaseRun

            self.scenario = spec.builder()
            self.scenario.prepare(self.engine)
            self.case_run = CaseRun(self.scenario, self.engine, practice_mode)
            if practice_mode == "guided":
                self._begin_step()
        self._trend_history: deque[dict] = deque(maxlen=TREND_WINDOW_S + 1)
        self._trend_pending: deque[dict] = deque(maxlen=TREND_WINDOW_S + 1)
        if self.engine._preroll_trends:
            self._trend_history.extend(self.engine._preroll_trends)
        self._next_trend_time = math.floor(self.engine.state.time) + 1
        self._sample_trends()
        # Setup actions before the session opens stay off the timeline.
        self._timeline_cursor = (self.engine.actions, len(self.engine.actions))

    def _get_recordings_dir(self) -> str:
        if self._recordings_dir is None:
            import tempfile

            self._recordings_dir = os.path.join(tempfile.gettempdir(), "anasim-recordings")
        return self._recordings_dir

    def info_data(self) -> dict:
        """Return session constants the UI needs once, as a dict."""
        engine = self.engine
        patient = engine.patient
        self._trend_pending.clear()
        self._sync_timeline()
        self._timeline_new.clear()
        return {
            "version": __version__,
            "patient": {
                "age": patient.age,
                "sex": patient.sex,
                "weight": patient.weight,
                "height": patient.height,
                "renal_status": patient.renal_status,
                "creatinine_clearance_ml_min": patient.creatinine_clearance_ml_min,
                "hepatic_status": patient.hepatic_status,
                "coronary_flow_reserve": patient.coronary_flow_reserve,
                "heart_failure": patient.heart_failure,
                "aortic_stenosis": patient.aortic_stenosis,
                "pulmonary_hypertension": patient.pulmonary_hypertension,
                "chronic_acei_arb": patient.chronic_acei_arb,
                "chronic_beta_blocker": patient.chronic_beta_blocker,
                "copd_severity": patient.copd_severity,
                "type2_diabetes": patient.type2_diabetes,
                "baseline_glucose": patient.baseline_glucose,
                "surgical_site": patient.surgical_site,
                "gestational_age_weeks": patient.gestational_age_weeks,
            },
            "arterial_line": engine.config.arterial_line_enabled,
            "arterial_transducer_level": engine.config.arterial_transducer_level,
            "central_line": engine.config.central_line_enabled,
            "ecg_lead": engine.ecg.lead,
            "clock_start": self._clock_start,
            "alarm_thresholds": dict(engine.alarms.thresholds),
            "alarm_limit_ranges": {key: list(bounds) for key, bounds in LIMIT_RANGES.items()},
            "recordings_dir": self._get_recordings_dir() if self.retain_recordings else None,
            "sample_interval": engine.waveform_interval,
            "drugs": [
                {
                    "key": spec.key,
                    "name": spec.name,
                    "generic_name": spec.generic_name,
                    "rate_unit": spec.rate_unit,
                    "max_rate": _max_display_rate(spec) if spec.has_infusion else None,
                    "bolus_unit": spec.bolus_unit,
                    "allow_bolus": spec.allow_bolus,
                    "default_bolus": spec.default_bolus_for(patient.weight),
                    "max_bolus": spec.max_bolus,
                    "tci_unit": spec.tci_unit if (engine.config.tci_enabled and spec.has_tci) else None,
                    "tci_range": spec.tci_range if (engine.config.tci_enabled and spec.has_tci) else None,
                    "target_label": "Effect site target" if (engine.config.tci_enabled and spec.has_tci) else None,
                }
                for spec in self._ui_drug_specs
            ],
            "medication_history": list(self._medication_history),
            "blood_gases": [_blood_gas(result) for result in engine.blood_gases],
            "acts": [_act(result) for result in engine.acts],
            "coag_panels": [_coag_panel(result) for result in engine.coag_panels],
            "rotems": [_rotem(result) for result in engine.rotems],
            "glucoses": [_glucose(result) for result in engine.glucoses],
            "exam_findings": [_exam_finding(finding) for finding in engine.exam_findings],
            "trends": list(self._trend_history),
            "timeline": list(self._timeline),
            "nmb_history": engine.nmb.trend_history(),
            "disturbances": [{"key": key, "label": label} for label, key in list_disturbance_profiles()],
            "rhythms": [rhythm.value for rhythm in RhythmType],
            "scenario": None if self.scenario is None or self.case_run is None else {
                "name": self.scenario.name,
                "mode": self.case_run.mode,
                "total": len(self.scenario),
            },
        }

    def info(self) -> str:
        """Return session constants the UI needs once, as JSON."""
        return json.dumps(self.info_data(), separators=_JSON_SEPARATORS)

    # --- Loop -----------------------------------------------------------

    def advance(self, real_dt: float) -> str:
        """Step by real_dt seconds of wall time at the current speed; return a snapshot."""
        self.step(real_dt)
        return json.dumps(self.snapshot(), separators=_JSON_SEPARATORS)

    def advance_packed(self, real_dt: float) -> str:
        """Step and return JSON metadata while staging waveform channels as a contiguous float32 array."""
        self._binary_download_mode = True
        try:
            self.step(real_dt)
            return json.dumps(self.snapshot(binary_waves=True), separators=_JSON_SEPARATORS)
        finally:
            self._binary_download_mode = False

    def take_wave_buffer(self) -> np.ndarray | None:
        """Return and clear the float32 (7, N) waveform buffer staged by advance_packed()."""
        buf = self._last_wave_buffer
        self._last_wave_buffer = None
        return buf

    def take_download_path(self) -> str | None:
        """Return and clear a staged CSV file path for chunked streaming from Pyodide FS."""
        path = self._last_download_path
        recorder = self._last_download_recorder
        self._last_download_path = None
        self._last_download_recorder = None
        stale = self._inflight_download_recorder
        if stale is not None and stale is not recorder:
            self._discard_recording_files(stale)
        self._inflight_download_recorder = recorder if path is not None else None
        return path

    def release_staged_download(
        self,
        succeeded: bool,
        error: str | None = None,
        notify: bool = True,
    ) -> bool:
        """Finalize or restore a staged recording after the worker completes or fails its FS read."""
        recorder = self._inflight_download_recorder
        self._inflight_download_recorder = None
        if recorder is None:
            return self._pending_download_recorder is not None
        if succeeded:
            actions_path = getattr(recorder, "actions_file_path", None)
            if actions_path and not self.retain_recordings:
                self._remove_file_quietly(actions_path)
                recorder.actions_file_path = None
        else:
            self._pending_download_recorder = recorder
            if notify:
                detail = f": {error}" if error else ""
                note = f"Could not export recording '{recorder.filename}'{detail}. Click Retry download to recover the saved file."
                self.notice = f"{self.notice} {note}" if self.notice else note
        return self._pending_download_recorder is not None

    def take_download_buffer(self) -> memoryview | None:
        """Return and clear raw UTF-8 CSV bytes staged by advance_packed() or command_packed()."""
        raw = self._last_download_bytes
        self._last_download_bytes = None
        if raw is not None:
            self._last_download_recorder = None
            return memoryview(raw)
        path = self._last_download_path
        recorder = self._last_download_recorder
        self._last_download_path = None
        self._last_download_recorder = None
        if path is None:
            return None
        raw = self._read_and_cleanup_csv(path)
        if raw is None:
            if recorder is not None:
                self._pending_download_recorder = recorder
            return None
        if recorder is not None and not self.retain_recordings:
            actions_path = getattr(recorder, "actions_file_path", None)
            if actions_path:
                self._remove_file_quietly(actions_path)
                recorder.actions_file_path = None
        return memoryview(raw)

    def _step_cap(self) -> float:
        """Maximum outer engine step (s) for the current speed; waveforms remain 100 Hz."""
        base = self.engine.config.dt
        recorder = self.engine.recorder
        if recorder is not None and recorder.is_recording and recorder.sample_interval_sec < 0.5:
            return base
        if self.speed > 25.0:
            return max(base, 0.50)
        if self.speed > 10.0:
            return max(base, 0.25)
        if self.speed > 4.0:
            return max(base, 0.10)
        return base

    def _next_step_dt(self, base: float, cap: float) -> float:
        """Choose a step that is a multiple of base without crossing trend, event, or recording boundaries."""
        if cap <= base + 1e-12:
            return base
        limit = min(cap, self._accumulator + 1e-12)
        engine = self.engine
        now = engine.state.time
        to_trend = self._next_trend_time - now
        if to_trend > 1e-12:
            limit = min(limit, max(base, to_trend) + 1e-12)
        if self.case_run is not None:
            for event in self.case_run.scenario.events:
                if event.id not in self.case_run.fired:
                    to_event = (self.case_run.started_at + event.at) - now
                    if to_event > 1e-12:
                        limit = min(limit, max(base, to_event) + 1e-12)
        recorder = engine.recorder
        if recorder is not None and recorder.is_recording:
            next_sample = recorder._next_sample_time
            if next_sample is not None:
                limit = min(limit, max(base, next_sample - now) + 1e-12)
            else:
                limit = min(limit, base + 1e-12)
        steps = max(1, math.floor(limit / base))
        return round(steps * base, 12)

    def step(self, real_dt: float) -> None:
        """Advance without consuming snapshots, for the native server clock."""
        if isinstance(real_dt, bool) or not isinstance(real_dt, (int, float)) or not math.isfinite(real_dt) or real_dt <= 0.0:
            return
        engine = self.engine
        if engine.running:
            start_time = engine.state.time
            clamped = min(float(real_dt), MAX_REAL_DT_S)
            self._accumulator += clamped * self.speed
            base_step = engine.config.dt
            cap_step = self._step_cap()
            max_steps = max(100, math.ceil(MAX_REAL_DT_S * SPEED_RANGE[1] / base_step))
            steps = 0
            while (
                self._accumulator >= base_step - 1e-12
                and steps < max_steps
                and not engine.irreversible_arrest
                and not engine.max_time_reached
            ):
                remaining_time = MAX_SIMULATION_TIME_S - engine.state.time
                if remaining_time <= 1e-9:
                    break
                sim_step = self._next_step_dt(base_step, cap_step)
                if sim_step > remaining_time:
                    sim_step = remaining_time
                prev_t = engine.state.time
                actual_step = 0.0
                try:
                    if self.case_run is not None:
                        self.case_run.before_step()
                    prev_t = engine.state.time
                    engine.step(sim_step if sim_step >= MIN_DT_S else base_step)
                    actual_step = max(0.0, engine.state.time - prev_t)
                    self._drain_auto_feedback()
                    self._observe_shock()
                except RecordingError as error:
                    actual_step = max(0.0, engine.state.time - prev_t)
                    self._pause()
                    prev_notice = self.notice
                    self.notice = None
                    self._download = self._take_recording_bytes(engine.recorder)
                    read_note = self.notice
                    saved = "; the recorded part was downloaded" if self._download else ""
                    state_note = (
                        "The simulation has ended."
                        if (engine.irreversible_arrest or engine.max_time_reached)
                        else "The simulation is paused."
                    )
                    base_note = f"{error}. The CSV is incomplete{saved}. {state_note}"
                    parts = [p for p in (prev_notice, base_note, read_note) if p]
                    self.notice = " ".join(parts)
                    break
                finally:
                    # The model step completes before a recording write can fail.
                    if self.case_run is not None:
                        self.case_run.observe(actual_step)
                self._accumulator = max(0.0, self._accumulator - (actual_step if actual_step > 0.0 else sim_step))
                steps += 1
                trend_eps = 1e-9 * max(1.0, abs(engine.state.time))
                if engine.state.time >= self._next_trend_time - trend_eps:
                    self._sample_trends()
                    self._next_trend_time = math.floor(engine.state.time + trend_eps) + 1
            # Discard unsimulated time to prevent a later catch-up.
            if steps >= max_steps:
                self._accumulator = 0.0
            if real_dt > 0 and engine.running:
                weight = min(1.0, real_dt / SPEED_AVERAGE_S)
                rate = (engine.state.time - start_time) / real_dt
                self.achieved_speed += weight * (rate - self.achieved_speed)
                self.lagging = self.achieved_speed < 0.9 * self.speed
            end_reason = (
                "cardiac_arrest"
                if engine.irreversible_arrest
                else ("time_limit" if engine.max_time_reached else None)
            )
            if end_reason is not None:
                self._end_reason = end_reason
                self.ended = True
                self._pause()
                if self.case_run is not None:
                    self._finish_case(end_reason)
                elif self._download is None:
                    download = self._stop_recording_bytes()
                    if download is not None:
                        self._download = download

    def close(self) -> None:
        """Pause and finish any recording before disconnect or shutdown."""
        self._pause()
        undrained = self._download
        self._download = None
        if undrained is not None and not self.retain_recordings:
            self._remove_file_quietly(undrained[2])
            self._discard_recording_files(undrained[5])
        self._last_download_bytes = None
        self._discard_staged_download_file()
        inflight = getattr(self, "_inflight_download_recorder", None)
        self._inflight_download_recorder = None
        if inflight is not None:
            self._discard_recording_files(inflight)
        pending = self._pending_download_recorder
        self._pending_download_recorder = None
        recorder = self.engine.recorder
        try:
            self.engine.stop_recording()
        finally:
            self._discard_recording_files(recorder)
            if pending is not None and pending is not recorder:
                self._discard_recording_files(pending)

    def _pause(self):
        self.engine.stop()
        self._accumulator = 0.0
        self._reset_speed_average()

    def _reset_speed_average(self):
        self.achieved_speed = self.speed
        self.lagging = False

    def snapshot(
        self,
        *,
        binary_waves: bool = False,
        omit_unchanged_controls: bool | None = None,
    ) -> dict:
        """Return monitor values, new waveform samples, and control state."""
        self._drain_auto_feedback()
        self._update_scenario()
        download, self._download = self._download, None
        if binary_waves:
            self._last_download_bytes = None
            self._discard_staged_download_file()
        download_payload = self._format_download(download, binary=binary_waves)
        notice, self.notice = self.notice, None
        state = self.engine.state
        trends = list(self._trend_pending)
        self._trend_pending.clear()
        nmb_trend = self.engine.nmb.trend_history(after=self._last_nmb_time)
        if nmb_trend:
            self._last_nmb_time = nmb_trend[-1][0]
        if binary_waves:
            self._stage_waves_binary()
            waves: dict | None = None
        else:
            waves = self._new_waves()
        rhythm = self._displayed_rhythm()
        self._sync_timeline()
        timeline, self._timeline_new = self._timeline_new, []
        dedup_controls = binary_waves if omit_unchanged_controls is None else omit_unchanged_controls
        controls_data = self._controls(rhythm=rhythm)
        if dedup_controls and not self._controls_dirty and controls_data == self._last_controls_sent:
            controls_payload: dict | None = None
        else:
            controls_payload = controls_data
            if dedup_controls:
                self._last_controls_sent = controls_data
                self._controls_dirty = False
        return {
            "time": _num(state.time, 3),
            "running": self.engine.running,
            "speed": self.speed,
            "achieved_speed": round(self.achieved_speed, 1),
            "lagging": self.lagging,
            "ended": self.ended,
            "end_reason": self._end_reason,
            "arrest_reason": state.arrest_reason if state.cardiac_arrest else None,
            "recording": self._recording(),
            "pending_download": self._pending_download_recorder is not None,
            "notice": notice,
            "download": download_payload,
            "vitals": self._vitals(rhythm=rhythm),
            "nmb": self.engine.nmb.snapshot(state.time),
            "nmb_trend": nmb_trend,
            "trends": trends,
            "timeline": timeline,
            "alarms": {
                name: "low" if flags.get("low") else "high"
                for name, flags in state.alarms.items()
                if flags.get("low") or flags.get("high")
            },
            "waves": waves,
            "loop": self._take_loop(),
            "controls": controls_payload,
            "scenario": self._scenario_state(),
        }

    def _add_timeline(
        self,
        time: float,
        text: str,
        *,
        identity: tuple[str, int] | None = None,
    ) -> None:
        if identity is None:
            self._timeline_sequence += 1
            identity = ("event", self._timeline_sequence)
        elif self._timeline_ids and self._timeline_ids[-1] == identity:
            return
        entry = {"time": _num(time, 1), "text": text}
        self._timeline.append(entry)
        self._timeline_ids.append(identity)
        self._timeline_new.append(entry)

    def _sync_timeline(self) -> None:
        """Add learner actions logged by the engine since the last snapshot."""
        log, index = self._timeline_cursor
        actions = self.engine.actions
        start = index if log is actions else 0
        for offset, record in enumerate(actions.records_from(start), start=start):
            text = _timeline_text(record)
            if text is not None:
                self._add_timeline(record.time, text, identity=("action", offset))
        self._timeline_cursor = (actions, len(actions))

    def _sample_trends(self) -> None:
        sample = build_trend_point(self.engine, self.engine.state.time, use_live_nibp=True)
        self._trend_history.append(sample)
        self._trend_pending.append(sample)

    def _displayed_rhythm(self) -> str:
        engine = self.engine
        return displayed_rhythm(
            engine.hemo.state.rhythm_type,
            engine.hemo.coronary.energy_failure,
            max(engine.toxicity.conduction_block, engine.hemo.hyperkalemia_block),
            hr=engine.state.hr,
            magnesium_block=engine.hemo.magnesium_block,
            paced_mode=engine.state.pacing_mode,
            paced_capture=engine.state.pacing_capture,
            adenosine_av_block=engine.hemo.adenosine_av_block,
        )

    def _vitals(self, *, rhythm: str | None = None) -> dict:
        engine = self.engine
        s = engine.state
        # Spirometry needs gas through the circuit, Pplat a positive-pressure
        # breath, and end-tidal values an exhaled breath.
        connected = circuit_connected(engine)
        assisted = connected and (ventilator_active(engine) or assisted_positive_pressure(engine))
        exhaled = (s.etco2_signal_valid or engine.etco2_readout.gas_valid) and not s.esophageal_intubation
        nibp_ts = (
            engine.nibp.failed_timestamp
            if (s.nibp_measurement_failed and engine.nibp.failed_timestamp is not None)
            else s.nibp_timestamp
        )
        hemo = engine.hemo
        hemo_state = hemo.state
        rhythm_type = hemo_state.rhythm_type
        st_scale = cached_st_analyzable_scale(engine, hemo_state)
        next_nibp = engine._next_nibp_time - s.time
        return {
            "hr": None if rhythm_type == RhythmType.VFIB else _num(s.display_hr, 1),
            "rhythm": self._displayed_rhythm() if rhythm is None else rhythm,
            "st_depression_mv": _num(display_tenths(max(0.0, s.st_depression_mv) * 10.0) / 10.0, 2) if st_scale > 0.01 else None,
            "spo2": _num(s.display_spo2, 1) if s.spo2_signal_valid else None,
            "pr": _num(s.pulse_rate, 1) if s.spo2_signal_valid and s.pulse_rate > 0.0 else None,
            "pi": _num(s.perfusion_index, 2) if s.spo2_signal_valid and s.perfusion_index > 0.0 else None,
            "art": [_num(s.art_sbp, 1), _num(s.art_dbp, 1), _num(s.art_map, 1)],
            "cvp": _num(s.display_cvp, 1),
            "nibp": None if (s.nibp_timestamp is None or s.nibp_measurement_failed) else [
                _num(s.nibp_sys, 1), _num(s.nibp_dia, 1), _num(s.nibp_map, 1)
            ],
            "nibp_cuff": _num(s.nibp_cuff_pressure, 1) if s.nibp_is_cycling else None,
            "nibp_age": None if nibp_ts is None else _num(max(0.0, s.time - nibp_ts), 0),
            "nibp_failed": s.nibp_measurement_failed,
            "nibp_next": (
                _num(max(0.0, next_nibp), 0)
                if engine.nibp.interval > 0.0 and math.isfinite(next_nibp) and not s.nibp_is_cycling
                else None
            ),
            "etco2": _num(s.display_etco2, 1) if s.etco2_signal_valid else None,
            "fi_co2": self._inspired_co2() if s.etco2_signal_valid else None,
            # Without valid airway capnography, respiratory rate comes from thoracic impedance.
            "rr": _num(displayed_rr(engine), 1),
            "rr_source": "co2" if s.etco2_signal_valid else "impedance",
            "apnea_s": _num(s.apnea_s, 0),
            "bis": _num(s.display_bis, 1),
            "bis_sr": _num(suppression_ratio(s.display_bis), 0),
            "bis_emg": _num(emg_power_db(
                s.twitch / 100.0,
                s.loc,
                shivering=s.shivering,
                seizure=s.seizure_activity,
                brainstem_viability=engine.cerebral.brainstem_viability,
                temp_c=s.temp_c,
            ), 0),
            "bis_sqi": _num(signal_quality(
                compressions=bool(hemo_state.compressions),
                shivering=s.shivering,
                seizure=engine.toxicity.convulsion_intensity,
            ), 0),
            "temp": _num(s.temp_c, 1),
            "fluid_in": _num(s.fluid_in_ml, 1),
            "blood_in": _num(s.blood_in_ml, 1),
            "urine_out": _num(s.urine_out_ml, 1),
            "blood_out": _num(s.blood_out_ml, 1),
            "net_fluid": _num(s.net_fluid_ml, 1),
            "ppeak": _num(s.paw_peak, 1) if connected else None,
            "pplat": _num(s.paw_plat, 1) if assisted else None,
            "peep": _num(s.peep, 1) if connected else None,
            "pmean": _num(s.paw_mean, 1) if connected else None,
            "vte": _num(s.vt, 0) if connected else None,
            "mv": _num(s.mv, 1) if connected else None,
            "cdyn": _num(s.compliance_dyn, 0) if assisted else None,
            "fio2": _num(s.fio2 * 100.0, 1) if connected else None,
            "eto2": _num(s.et_o2, 1) if exhaled else None,
            "fi_n2o": _num(s.fi_n2o, 1) if connected else None,
            "et_n2o": _num(s.et_n2o, 1) if exhaled else None,
            "fi_sevo": _num(s.fi_sevo, 2) if connected else None,
            "et_sevo": _num(s.et_sevo, 2) if exhaled else None,
            "et_mac": _num(s.et_mac, 3) if exhaled else None,
        }

    def replay_waves(self) -> None:
        """Resend the retained sweep and loops in the next snapshot, for a reloaded page."""
        self._last_wave_time = -math.inf
        self._loop_replay = True
        self._controls_dirty = True

    def _collect_new_samples(self) -> list[WaveformSample]:
        buffer = self.engine.output_buffer
        limit = round(WAVE_WINDOW_S / self.engine.waveform_interval)
        last_t = self._last_wave_time
        samples: list[WaveformSample] = []
        append_sample = samples.append
        for sample in reversed(buffer):
            if sample.time <= last_t:
                break
            append_sample(sample)
            if len(samples) >= limit:
                break
        if not samples:
            self._collect_loop(samples)
            return samples
        self._last_wave_time = samples[0].time
        samples.reverse()
        self._collect_loop(samples)
        self._track_inspired_co2(samples)
        return samples

    def _track_inspired_co2(self, samples) -> None:
        """Keep sliding-window capnogram minima; replayed samples are skipped."""
        if not samples:
            return
        last = self._co2_last_time
        if samples[-1].time <= last:
            return
        isfinite = math.isfinite
        if not isfinite(self._co2_first_time):
            for sample in samples:
                if sample.time > last and isfinite(sample.capno_co2):
                    self._co2_first_time = sample.time
                    break
        # Scan right-to-left to retain only suffix minima in this chunk, which is
        # identical to pushing every sample onto the monotonic deque while avoiding
        # O(len(samples)) deque churn during fast-forward ticks.
        min_v = math.inf
        survivors: list[tuple[float, float]] = []
        new_last = last
        for sample in reversed(samples):
            t = sample.time
            if t <= last:
                break
            if t > new_last:
                new_last = t
            value = sample.capno_co2
            if not isfinite(value):
                continue
            if value < min_v:
                min_v = value
                survivors.append((t, value))
        self._co2_last_time = new_last
        window = self._co2_window
        if survivors:
            survivors.reverse()
            first_v = survivors[0][1]
            while window and window[-1][1] >= first_v:
                window.pop()
            window.extend(survivors)
        cutoff = new_last - INSPIRED_CO2_WINDOW_S[1]
        while window and window[0][0] < cutoff:
            window.popleft()

    def _inspired_co2(self) -> float | None:
        """Capnogram minimum over about one and a half breath periods."""
        rr = self.engine.state.rr
        lo, hi = INSPIRED_CO2_WINDOW_S
        span = min(hi, max(lo, 90.0 / rr)) if rr > 0.0 else hi
        breath_period = (60.0 / rr) if rr > 0.0 else lo
        observed_s = (
            self._co2_last_time - self._co2_first_time
            if math.isfinite(self._co2_first_time) and math.isfinite(self._co2_last_time)
            else 0.0
        )
        start = self._co2_last_time - span
        # Each retained entry is the minimum from its time onward.
        for t, value in self._co2_window:
            if t >= start:
                if observed_s < min(lo, breath_period) and value > 1.0:
                    return 0.0
                return _num(value, 1)
        return None

    def _stage_waves_binary(self) -> None:
        samples = self._collect_new_samples()
        if not samples:
            self._last_wave_buffer = None
            return
        _, v1, v2, v3, v4, v5, v6, _, _, v7 = zip(*samples, strict=True)
        arr = np.asarray((v1, v2, v3, v4, v5, v6, v7), dtype=np.float32)
        if not np.isfinite(arr).all():
            arr = np.where(np.isfinite(arr), arr, np.float32(np.nan))
        self._last_wave_buffer = arr

    def _new_waves(self) -> dict:
        """Return samples newer than the last snapshot, at most one sweep."""
        samples = self._collect_new_samples()
        n = len(samples)
        if not n:
            return {"ecg": [], "pleth": [], "co2": [], "art": [], "paw": [], "flow": [], "cvp": []}
        if n >= 32:
            _, v1, v2, v3, v4, v5, v6, _, _, v7 = zip(*samples, strict=True)
            arr = np.asarray((v1, v2, v3, v4, v5, v6, v7), dtype=np.float64)
            if np.isfinite(arr).all():
                return {
                    "ecg": np.round(arr[0], 4).tolist(),
                    "pleth": np.round(arr[1], 4).tolist(),
                    "co2": np.round(arr[2], 2).tolist(),
                    "art": np.round(arr[3], 2).tolist(),
                    "paw": np.round(arr[4], 2).tolist(),
                    "flow": np.round(arr[5], 1).tolist(),
                    "cvp": np.round(arr[6], 2).tolist(),
                }
        ecg: list[float | None] = [None] * n
        pleth: list[float | None] = [None] * n
        co2: list[float | None] = [None] * n
        art: list[float | None] = [None] * n
        paw: list[float | None] = [None] * n
        flow: list[float | None] = [None] * n
        cvp: list[float | None] = [None] * n
        isfinite = math.isfinite
        rnd = round
        for i, (_, e_v, p_v, c_v, a_v, w_v, f_v, _, _, v_v) in enumerate(samples):
            if isfinite(e_v):
                ecg[i] = rnd(e_v, 4)
            if isfinite(p_v):
                pleth[i] = rnd(p_v, 4)
            if isfinite(c_v):
                co2[i] = rnd(c_v, 2)
            if isfinite(a_v):
                art[i] = rnd(a_v, 2)
            if isfinite(w_v):
                paw[i] = rnd(w_v, 2)
            if isfinite(f_v):
                flow[i] = rnd(f_v, 1)
            if isfinite(v_v):
                cvp[i] = rnd(v_v, 2)
        return {"ecg": ecg, "pleth": pleth, "co2": co2, "art": art, "paw": paw, "flow": flow, "cvp": cvp}

    def _reset_loop(self) -> None:
        """Clear retained spirometry loops on airway disconnect."""
        had_loop = bool(
            self._loop_previous is not None
            or self._loop_current
            or self._loop_breath is not None
            or self._loop_pending
            or self._loop_new
        )
        self._loop_previous = None
        self._loop_current = []
        self._loop_breath = None
        self._loop_vent_breath = None
        self._loop_has_exhaled = False
        self._loop_pending = []
        self._loop_new = []
        if had_loop:
            self._loop_reset = True

    def _collect_loop(self, samples) -> None:
        """Add points of the breath in progress; a new breath makes it the previous loop."""
        if not circuit_connected(self.engine):
            self._reset_loop()
            if samples:
                self._loop_sample = samples[-1]
            return
        if not samples:
            return
        stride = max(1, round(LOOP_INTERVAL_S / self.engine.waveform_interval))
        loop_sample = self._loop_sample
        loop_pending = self._loop_pending
        loop_breath = self._loop_breath
        loop_vent_breath = self._loop_vent_breath
        loop_seq = self._loop_seq
        loop_has_exhaled = self._loop_has_exhaled
        loop_start = self._loop_start
        loop_index = self._loop_index
        loop_current = self._loop_current
        loop_previous = self._loop_previous
        loop_new = self._loop_new
        if loop_new:
            last_run = loop_new[-1]
            cur_run_breath: int | None = last_run["breath"]
            cur_run_paw: list[float] = last_run["paw"]
            cur_run_flow: list[float] = last_run["flow"]
            cur_run_vol: list[float] = last_run["volume"]
        else:
            cur_run_breath = None
            cur_run_paw = []
            cur_run_flow = []
            cur_run_vol = []

        def append_point(paw: float, flow: float, volume: float) -> None:
            nonlocal cur_run_breath, cur_run_paw, cur_run_flow, cur_run_vol
            vol_ml = (volume - loop_start) * 1000.0
            loop_current.append((paw, flow, vol_ml))
            if cur_run_breath != loop_breath:
                cur_run_breath = loop_breath
                cur_run_paw = [paw]
                cur_run_flow = [flow]
                cur_run_vol = [vol_ml]
                loop_new.append({
                    "breath": loop_breath,
                    "paw": cur_run_paw,
                    "flow": cur_run_flow,
                    "volume": cur_run_vol,
                })
            else:
                cur_run_paw.append(paw)
                cur_run_flow.append(flow)
                cur_run_vol.append(vol_ml)

        def start_loop(boundary, *, promote_previous: bool = True) -> None:
            nonlocal loop_previous, loop_seq, loop_breath, loop_vent_breath
            nonlocal loop_has_exhaled, loop_start, loop_index, loop_current
            if promote_previous and len(loop_current) > 1:
                # Preserve changes in end-expiratory volume.
                append_point(boundary.paw, boundary.flow, boundary.volume)
                loop_previous = (loop_breath, loop_current)
            loop_seq += 1
            loop_breath = loop_seq
            loop_vent_breath = boundary.breath
            loop_has_exhaled = boundary.flow < -0.5
            loop_start = boundary.volume
            loop_index = 0
            loop_current = []
            append_point(boundary.paw, boundary.flow, boundary.volume)

        for sample in samples:
            previous = loop_sample
            if previous is not None and sample.time <= previous.time:
                continue  # Replayed for the sweep
            loop_sample = sample
            if previous is None or loop_breath is None:
                start_loop(sample)
                continue
            # The filtered flow crossing can precede or follow breath detection.
            # Retain it until the counter confirms a breath; a small cleft that
            # returns to expiration stays in the existing loop.
            if previous.flow <= 0 < sample.flow:
                fraction = -previous.flow / (sample.flow - previous.flow)
                boundary = sample._replace(
                    time=previous.time + fraction * (sample.time - previous.time),
                    paw=previous.paw + fraction * (sample.paw - previous.paw),
                    volume=previous.volume + fraction * (sample.volume - previous.volume),
                    flow=0.0,
                )
                loop_pending = [boundary]
            if loop_pending:
                loop_pending.append(sample)
                first_boundary = loop_pending[0]
                inspired_l = sample.volume - first_boundary.volume
                vent_advanced = sample.breath != loop_vent_breath
                if (
                    (vent_advanced and (inspired_l >= 0.005 or sample.flow >= 1.5))
                    or (not loop_has_exhaled and inspired_l >= 0.015)
                    or inspired_l >= 0.060
                ):
                    boundary = first_boundary._replace(breath=sample.breath)
                    start_loop(boundary, promote_previous=loop_has_exhaled)
                    pending = loop_pending[1:]
                elif sample.flow <= 0:
                    pending = loop_pending
                else:
                    continue
                for point in pending:
                    if point.flow < -0.5:
                        loop_has_exhaled = True
                    if loop_index % stride == 0:
                        append_point(point.paw, point.flow, point.volume)
                    loop_index += 1
                loop_pending = []
            elif sample.breath != loop_vent_breath and (previous.flow >= 0 or sample.flow >= 0):
                if not loop_has_exhaled and len(loop_current) > 2:
                    loop_vent_breath = sample.breath
                    if sample.flow < -0.5:
                        loop_has_exhaled = True
                    if loop_index % stride == 0:
                        append_point(sample.paw, sample.flow, sample.volume)
                    loop_index += 1
                else:
                    start_loop(sample, promote_previous=loop_has_exhaled)
            else:
                if sample.flow < -0.5:
                    loop_has_exhaled = True
                if loop_index % stride == 0:
                    append_point(sample.paw, sample.flow, sample.volume)
                loop_index += 1
        # Apnea leaves one breath open; keep a sweep of it.
        limit = round(WAVE_WINDOW_S / LOOP_INTERVAL_S)
        if len(loop_current) > limit:
            loop_current = loop_current[-limit:]
        self._loop_sample = loop_sample
        self._loop_pending = loop_pending
        self._loop_breath = loop_breath
        self._loop_vent_breath = loop_vent_breath
        self._loop_seq = loop_seq
        self._loop_has_exhaled = loop_has_exhaled
        self._loop_start = loop_start
        self._loop_index = loop_index
        self._loop_current = loop_current
        self._loop_previous = loop_previous

    def _take_loop(self) -> list:
        """Return new loop points as runs of (breath, paw, flow, volume); a replay resends both loops."""
        reset = self._loop_reset
        self._loop_reset = False
        if self._loop_replay:
            self._loop_replay = False
            self._loop_new = []
            out: list[dict] = [{"reset": True}] if reset else []
            if self._loop_previous and self._loop_previous[1]:
                out.append(_pack_loop(*self._loop_previous))
            if self._loop_current:
                out.append(_pack_loop(self._loop_breath, self._loop_current))
            return out
        runs_new = self._loop_new
        self._loop_new = []
        if len(runs_new) > 2:
            if self._loop_previous and runs_new[-2]["breath"] == self._loop_previous[0]:
                runs_new = [
                    {
                        "breath": run["breath"],
                        "paw": _round_loop_series(run["paw"], 2),
                        "flow": _round_loop_series(run["flow"], 1),
                        "volume": _round_loop_series(run["volume"], 1),
                    }
                    for run in runs_new[-2:]
                ]
            else:
                runs_new = []
                if self._loop_previous and self._loop_previous[1]:
                    runs_new.append(_pack_loop(*self._loop_previous))
                if self._loop_current:
                    runs_new.append(_pack_loop(self._loop_breath, self._loop_current))
        elif runs_new:
            runs_new = [
                {
                    "breath": run["breath"],
                    "paw": _round_loop_series(run["paw"], 2),
                    "flow": _round_loop_series(run["flow"], 1),
                    "volume": _round_loop_series(run["volume"], 1),
                }
                for run in runs_new
            ]
        if reset:
            return [{"reset": True}, *runs_new]
        return runs_new

    def _reservoir_status(self) -> dict:
        engine = self.engine
        circuit = engine.circuit
        fill = clamp01(circuit.reservoir_volume / max(1e-6, circuit.reservoir_capacity))
        connected = circuit_connected(engine)
        pressure = engine._apl_pressure if connected and not engine.vent.is_on else 0.0
        if circuit.bellows_fraction <= 0.05:
            state = "empty"
        elif fill < 0.35:
            state = "low"
        elif not engine.vent.is_on and connected and pressure >= 25.0:
            state = "high"
        elif not engine.vent.is_on and connected and pressure >= 12.0:
            state = "tense"
        else:
            state = "normal"
        return {
            "fill": round(fill, 3),
            "pressure": round(pressure, 1),
            "state": state,
        }

    def _controls(self, *, rhythm: str | None = None) -> dict:
        engine = self.engine
        circuit = engine.circuit
        vent = engine.vent.settings
        tci_map = engine.tci
        infusion_rates = engine.infusion_rates
        spec_by_key = self._ui_drug_spec_by_key
        active_keys = [
            key
            for key, rate in infusion_rates.items()
            if rate != 0.0 and key in spec_by_key
        ]
        if tci_map:
            for key in tci_map:
                if key in spec_by_key and key not in active_keys:
                    active_keys.append(key)
        drugs_state: dict[str, dict[str, object]] = {
            key: {"rate": 0.0, "target": 0.0, "is_tci": False}
            for key in spec_by_key
        }
        for key in active_keys:
            spec = spec_by_key[key]
            if key in tci_map or spec.has_infusion:
                drugs_state[key] = engine._drug_state_for_spec(spec)
        last_crisis_active = engine.event_active("last_crisis")
        fluid_pending = 0.0
        blood_pending = 0.0
        for inf in engine.pending_infusions:
            if inf.label in _BLOOD_INFUSION_LABELS:
                blood_pending += inf.remaining_ml
            elif inf.label not in _NON_FLUID_INFUSION_LABELS:
                fluid_pending += inf.remaining_ml
        gas_supply_data: dict[str, object] = {}
        for gas_name in ("o2", "air", "n2o"):
            src = getattr(circuit.gas_supply, gas_name)
            gas_supply_data[f"{gas_name}_pipeline"] = src.pipeline_connected
            gas_supply_data[f"{gas_name}_pipeline_psig"] = _num(src.effective_pipeline_psig, 0)
            gas_supply_data[f"{gas_name}_cylinder_open"] = src.cylinder_valve_open
            gas_supply_data[f"{gas_name}_cylinder_psig"] = _num(src.cylinder_pressure_psig, 0)
            gas_supply_data[f"{gas_name}_source"] = src.active_source
            gas_supply_data[f"{gas_name}_available"] = src.available
            gas_supply_data[f"{gas_name}_scale"] = _num(src.delivery_scale, 3)
        gas_supply_data["vent_drive_mode"] = circuit.gas_supply.drive_gas_mode
        gas_supply_data["vent_drive_available"] = circuit.gas_supply.vent_drive_available
        gas_supply_data["vent_drive_l_min"] = _num(circuit.gas_supply.last_drive_gas_l_min, 1)
        return {
            "airway": engine.state.airway_mode.value,
            "mask_seal": engine.mask_seal * 100.0,
            "lines": {
                "arterial": engine.config.arterial_line_enabled,
                "arterial_zero": engine.config.arterial_transducer_level,
                "central": engine.config.central_line_enabled,
            },
            "clinical_feedback": self._clinical_feedback,
            "convulsions": engine.state.convulsions,
            "muscle_rigidity": bool(engine.malignant_hyperthermia.rigidity),
            "chest_wall_rigidity": bool(engine.opioid_toxicity.rigidity >= 0.30),
            "surface_cooling": engine.state.surface_cooling,
            "dantrolene_total_mg": _num(engine.dantrolene_total_mg, 1),
            "txa_total_mg": _num(engine.txa_total_mg, 1),
            "methylene_blue_total_mg": _num(engine.methemoglobin.cumulative_mb_mg, 1),
            "lipid": {
                "rate": engine.lipid_infusion_ml_min,
                "total_ml": _num(engine.toxicity.total_lipid_ml, 1),
                "max_ml": _num(12.0 * engine.toxicity.weight, 0),
            },
            "magnesium": {
                "rate": engine.magnesium_infusion_g_hr,
                "total_g": _num(engine.actions.total(ACTION_DRUG_BOLUS, "magnesium_sulfate") + engine.magnesium_infused_g, 2),
                "serum_mmol_l": _num(engine.state.magnesium, 2),
            },
            "position": engine.hemo.position,
            "allowed_positions": list(
                allowed_intraop_positions(engine.patient.position, engine.hemo.position)
            ),
            "fgf": {"o2": circuit.fgf_o2, "air": circuit.fgf_air, "n2o": circuit.fgf_n2o},
            "fgf_delivered": {
                "o2": _num(circuit.delivered_o2_flow(), 2),
                "air": _num(circuit.delivered_air_flow(), 2),
                "n2o": _num(circuit.delivered_n2o_flow(), 2),
            },
            "o2_connected": circuit.oxygen_supply_connected,
            "gas_supply": gas_supply_data,
            "o2_flush": engine._o2_flush_remaining_s > 0.0,
            "vaporizer": engine.vaporizer.state.setting,
            "vaporizer_level": round(engine.vaporizer.state.level, 1),
            "bag_mask": engine.bag_mask_active,
            "compressions": {"active": engine.hemo.compressions, "since": engine.compressions_started_at},
            "defibrillator": {
                "status": engine.defibrillator.status(engine.state.time),
                "synchronized": engine.defibrillator.waiting_for_r,
                "energy_j": round(engine.defibrillator.energy_j),
                "charge_time_s": _num(engine.defibrillator.charge_time_s(engine.defibrillator.energy_j), 1),
                "charge_remaining": _num(max(0.0, engine.defibrillator.ready_at - engine.state.time), 1)
                if engine.defibrillator.ready_at is not None else 0.0,
                "last_shock": self._shock_receipt(),
            },
            "pacemaker": {
                "mode": engine.pacemaker.mode,
                "route": engine.pacemaker.route,
                "rate": round(engine.pacemaker.rate_bpm),
                "output_ma": _num(engine.pacemaker.output_ma, 1),
                "capture": bool(engine.state.pacing_capture),
                "threshold_ma": (
                    _num(engine.pacemaker.status.threshold_ma, 1)
                    if engine.pacemaker.mode != "off"
                    else 0.0
                ),
                "inhibited": bool(engine.pacemaker.status.inhibited),
                "async_competition": bool(engine.pacemaker.status.async_competition),
            },
            "bag": {
                "rr": round(engine.bag_mask_rr),
                "tv": round(engine.bag_mask_vt * 1000.0),
            },
            "reservoir": self._reservoir_status(),
            "apl": engine.apl_cmh2o,
            "vent": {
                "on": engine.vent.is_on,
                "mode": vent.mode,
                "rr": round(vent.rr),
                "tv": round(vent.tv),
                "peep": round(vent.peep),
                "ie": vent.ie,
                "p_insp": round(vent.p_insp),
                "p_support": round(vent.p_support),
                "t_insp": round(vent.t_insp, 1),
                "pause": round(vent.pause),
                "p_max": round(vent.p_max),
                "trigger": round(vent.trigger, 1),
            },
            "drugs": drugs_state,
            "maintenance_ml_hr": engine.get_continuous_fluid_rate(),
            "nibp_interval": round(engine.nibp.interval),
            "pending_infusions": {
                "fluid_ml": _num(fluid_pending, 0) if fluid_pending else 0.0,
                "blood_ml": _num(blood_pending, 0) if blood_pending else 0.0,
            },
            "disturbance": {"profile": engine.disturbance_profile, "active": bool(
                engine.disturbance_active and engine.disturbance_profile
            )},
            "obstruction": engine.airway_obstruction_manual * 100.0,
            "bronchospasm": engine.bronchospasm_manual * 100.0,
            "ards_shunt": round(engine.aeration.extra_shunt * 100.0, 1),
            "laryngospasm": engine.laryngospasm_level,
            "auto_laryngospasm": engine.auto_laryngospasm_enabled,
            "hemorrhage": {"active": engine.active_hemorrhage, "rate": engine.hemorrhage_rate_ml_min},
            "anaphylaxis": engine.anaphylaxis.active,
            "sepsis": engine.sepsis.active,
            "malignant_hyperthermia": engine.malignant_hyperthermia.active,
            "protamine_reaction": engine.coagulation.reaction_active,
            "last_crisis": {
                "active": last_crisis_active,
                "agent": (
                    engine._last_crisis_drug
                    if engine.toxicity.dominant_agent == "none" and last_crisis_active and engine._last_crisis_drug
                    else engine.toxicity.dominant_agent
                ),
            },
            "methemoglobinemia": {
                "active": engine.methemoglobin.active,
                "agent": engine.methemoglobin.trigger_agent,
                "methb_pct": _num(engine.state.methb_pct, 1),
            },
            "ecg_rhythm": self._displayed_rhythm() if rhythm is None else rhythm,
            "bair_hugger": engine.state.bair_hugger_target,
            "fluid_warmer": engine.state.fluid_warmer,
            "extracorporeal": self._extracorporeal_controls(),
            "airway_crisis": {
                "difficult_profile": engine.airway_crisis.difficult_profile,
                "attempts": engine.airway_crisis.laryngoscopy_attempts,
                "last_view": engine.airway_crisis.last_view,
                "technique": self._intubation_technique,
                "oral_airway": engine.airway_crisis.oral_airway,
                "two_hand_mask": engine.airway_crisis.two_hand_mask,
                "esophageal_armed": engine.airway_crisis.esophageal_armed,
                "esophageal_active": engine.airway_crisis.esophageal_intubation,
            },
            "pneumothorax": {
                "active": engine.pneumothorax.active,
                "decompressed": engine.pneumothorax.decompressed,
            },
            "pneumoperitoneum": {
                "active": engine.pneumoperitoneum.active,
                "target_iap": _num(engine.pneumoperitoneum.target_iap_mmhg, 1),
                "iap": _num(engine.pneumoperitoneum.iap_mmhg, 0),
            },
            "embolism": {
                "pe_active": engine.embolism.pe_active,
                "thrombolysis": bool(
                    engine.embolism.thrombolysis_active or engine.embolism._pending_thrombolysis
                ),
                "vae_active": engine.embolism.vae_active,
            },
            "one_lung": {
                "ett_depth_cm": _num(engine.one_lung.ett_depth_cm, 1),
                "endobronchial": engine.one_lung.is_endobronchial,
                "mode": engine.one_lung.lung_isolation_mode,
                "isolated_lung": engine.one_lung.isolated_lung,
                "dlt_size_fr": engine.one_lung.dlt_size_fr,
                "nondep_cpap": _num(engine.one_lung.nondep_cpap_cmh2o, 0),
                "nondep_cpap_delivered": _num(engine.one_lung.delivered_nondep_cpap_cmh2o, 0),
            },
            "tamponade": {
                "active": engine.tamponade.active,
                "drained": engine.tamponade.drained,
                "volume_ml": _num(engine.tamponade.effusion_ml, 0),
            },
            "neuraxial": {
                "active": engine.neuraxial.active,
                "mode": engine.neuraxial.last_mode,
                "epidural_catheter": engine.neuraxial.epidural_catheter,
                "epidural_rate": _num(engine.neuraxial.epidural_infusion_ml_hr, 1),
                "epidural_drug": engine.neuraxial.epidural_infusion_drug,
                "epidural_conc": _num(engine.neuraxial.epidural_infusion_conc_pct, 3),
                "last_check": None if engine.neuraxial.last_check is None else {
                    "time": _num(engine.neuraxial.last_check.time, 1),
                    "sensory_label": engine.neuraxial.last_check.sensory_label,
                },
            },
        }

    def _extracorporeal_controls(self) -> dict:
        ec = self.engine.extracorporeal
        st = ec.state
        active = ec.is_active
        if not active:
            key = (
                st.mode.value,
                st.cannulation.value,
                st.blood_gas_strategy.value,
                st.target_blood_flow_l_min,
                st.sweep_fio2,
                st.sweep_fco2,
                bool(st.heater_cooler_on),
                st.water_target_c,
                st.venous_clamp_open,
                st.reservoir_volume_ml,
                bool(st.reservoir_low_alarm),
                str(st.cardioplegia_protocol),
                str(st.cardioplegia_route),
            )
            cached = getattr(self, "_inactive_ecmo_controls", None)
            if cached is not None and cached[0] == key:
                return cached[1]
            res = {
                "mode": st.mode.value,
                "active": False,
                "cannulation": st.cannulation.value,
                "blood_gas_strategy": st.blood_gas_strategy.value,
                "target_flow": _num(st.target_blood_flow_l_min, 2),
                "flow": 0.0,
                "sweep": 0.0,
                "fio2": _num(st.sweep_fio2 * 100.0, 0),
                "fco2": _num(st.sweep_fco2 * 100.0, 1),
                "sevo": 0.0,
                "heater_cooler_on": bool(st.heater_cooler_on),
                "water_target_c": _num(st.water_target_c, 1),
                "venous_clamp": _num(st.venous_clamp_open * 100.0, 0),
                "cross_clamp": False,
                "cardioplegia": False,
                "lv_vent": 0.0,
                "bypass_alarm_mode": False,
                "reservoir_ml": _num(st.reservoir_volume_ml, 0),
                "reservoir_low": False,
                "pre_so2": 0.0,
                "cardioplegia_protocol": str(st.cardioplegia_protocol),
                "cardioplegia_route": str(st.cardioplegia_route),
                "cardioplegia_active": False,
                "cardioplegia_protection": 0.0,
                "cardioplegia_redose_due_s": 0.0,
                "cardioplegia_breakthrough": False,
                "cs_pressure": 0.0,
                "cs_high": False,
                "myocardial_temp_c": 0.0,
                "outlet_temp_c": 0.0,
                "venous_suction": False,
                "rewarm_gradient": False,
            }
            self._inactive_ecmo_controls = (key, res)
            return res
        return {
            "mode": st.mode.value,
            "active": True,
            "cannulation": st.cannulation.value,
            "blood_gas_strategy": st.blood_gas_strategy.value,
            "target_flow": _num(st.target_blood_flow_l_min, 2),
            "flow": _num(st.blood_flow_l_min, 2),
            "sweep": _num(st.sweep_gas_l_min, 2),
            "fio2": _num(st.sweep_fio2 * 100.0, 0),
            "fco2": _num(st.sweep_fco2 * 100.0, 1),
            "sevo": _num(st.sweep_sevo_percent, 1),
            "heater_cooler_on": bool(st.heater_cooler_on),
            "water_target_c": _num(st.water_target_c, 1),
            "venous_clamp": _num(st.venous_clamp_open * 100.0, 0),
            "cross_clamp": bool(st.aortic_cross_clamp),
            "cardioplegia": bool(st.cardioplegia_arrest),
            "lv_vent": _num(st.lv_vent_l_min, 2),
            "bypass_alarm_mode": bool(st.bypass_alarm_mode),
            "reservoir_ml": _num(st.reservoir_volume_ml, 0),
            "reservoir_low": bool(st.reservoir_low_alarm),
            "pre_so2": _num(st.pre_oxy_so2, 1),
            "cardioplegia_protocol": str(st.cardioplegia_protocol),
            "cardioplegia_route": str(st.cardioplegia_route),
            "cardioplegia_active": bool(st.cardioplegia_active_infusion),
            "cardioplegia_protection": _num(st.cardioplegia_protection * 100.0, 0),
            "cardioplegia_redose_due_s": _num(st.cardioplegia_redose_due_s, 0),
            "cardioplegia_breakthrough": bool(st.cardioplegia_breakthrough),
            "cs_pressure": _num(st.coronary_sinus_pressure_mmhg, 0),
            "cs_high": bool(st.coronary_sinus_high_alarm),
            "myocardial_temp_c": _num(effective_myocardial_temp_c(self.engine), 1),
            "outlet_temp_c": _num(st.arterial_outlet_temp_c, 1) if st.heater_cooler_on else 0.0,
            "venous_suction": bool(st.venous_suction_alarm),
            "rewarm_gradient": bool(st.rewarming_gradient_alarm),
        }

    # --- Scenario -------------------------------------------------------

    def _begin_step(self):
        self.step_met = False
        self.step_status = ""

    def _update_scenario(self):
        if self.case_run is not None:
            self.case_run.observe()
            if self.case_run.mode == "independent" or self.case_run.report is not None:
                return
        if self.scenario is None or self.step_index >= len(self.scenario):
            return
        step = self.scenario[self.step_index]
        met, status = step.check_requirements(self.engine)
        self.step_met = bool(met)
        self.step_status = status

    def _scenario_state(self):
        if self.scenario is None or self.case_run is None:
            return None
        state = self.case_run.snapshot()
        if self.case_run.mode == "independent" or state["complete"]:
            return state
        step = self.scenario[self.step_index]
        return {**state,
            "index": self.step_index,
            "complete": False,
            "id": step.id,
            "title": step.title,
            "instruction": step.instruction_for(self.engine),
            "target_tab": step.target_tab,
            "met": self.step_met,
            "status": "" if self.step_met else self.step_status,
        }

    # --- Commands -------------------------------------------------------

    def command(self, name: str, args_json: str = "{}") -> str:
        """JSON command entry point for the Pyodide worker."""
        parsed = json.loads(args_json or "{}")
        if not isinstance(parsed, dict):
            raise ValueError("Command arguments must be a JSON object")
        return json.dumps(self.apply_command(name, parsed), separators=_JSON_SEPARATORS)

    def command_packed(self, name: str, args_json: str = "{}") -> str:
        """JSON command entry point for Pyodide, staging CSV downloads for binary transfer."""
        self._last_download_bytes = None
        self._discard_staged_download_file()
        self._binary_download_mode = True
        try:
            return self.command(name, args_json)
        finally:
            self._binary_download_mode = False

    def apply_command(self, name: str, args: dict):
        """Apply one learner control and return its result."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"Unknown command: {name!r}")
        if not isinstance(args, dict) or not all(isinstance(k, str) for k in args):
            raise ValueError("Command arguments must be a dict with string keys")
        stopping = (
            (name == "record" and args.get("active") is False)
            or (name == "run" and args.get("running") is False)
        )
        is_ended = (
            self.case_run.report is not None
            if self.case_run is not None
            else self.ended
        )
        if is_ended and not (name in ENDED_CASE_COMMANDS or stopping):
            kind = "case" if self.case_run is not None else "session"
            raise ValueError(f"The {kind} has ended. Start a new session to continue.")
        if self.case_run is not None and name in EVENT_COMMANDS:
            raise ValueError("Case events are controlled by the case. Use the available case actions.")
        handler = getattr(self, f"_cmd_{name}", None)
        raw_func = getattr(handler, "__func__", None)
        if raw_func is None or getattr(handler, "__self__", None) is not self:
            raise ValueError(f"Unknown command: {name!r}")
        spec = self._CMD_PARAMS.get(raw_func)
        if spec is None:
            code = raw_func.__code__
            n_pos = code.co_argcount
            n_kwonly = code.co_kwonlyargcount
            self_name = code.co_varnames[0] if n_pos > 0 else "self"
            all_names = frozenset(code.co_varnames[1 : n_pos + n_kwonly])
            n_defaults = len(raw_func.__defaults__ or ())
            kwdefaults = raw_func.__kwdefaults__ or {}
            req_names = frozenset(
                (*code.co_varnames[1 : n_pos - n_defaults], *(
                    n for n in code.co_varnames[n_pos : n_pos + n_kwonly] if n not in kwdefaults
                ))
            )
            spec = (self_name, all_names, req_names, bool(code.co_flags & 0x08))
            self._CMD_PARAMS[raw_func] = spec
        self_name, all_names, req_names, accepts_kwargs = spec
        if self_name in args:
            raise ValueError(
                f"Invalid arguments for command {name!r}: got an unexpected keyword argument {self_name!r}"
            )
        missing = req_names - args.keys()
        if missing:
            raise ValueError(
                f"Invalid arguments for command {name!r}: missing a required argument: {', '.join(sorted(missing))}"
            )
        if not accepts_kwargs:
            unexpected = args.keys() - all_names
            if unexpected:
                raise ValueError(
                    f"Invalid arguments for command {name!r}: got an unexpected keyword argument {', '.join(sorted(unexpected))}"
                )
        result = raw_func(self, **args)
        self._controls_dirty = True
        if not self.engine.running and name not in ("run", "speed", "record", "dismiss_feedback"):
            refresh_instant_alarms(self.engine)
        if self.case_run is not None:
            self.case_run.observe(force=True)
        return result

    def _cmd_run(self, running: bool):
        running = _require_bool("running", running)
        if running and not self.ended and not self.engine.max_time_reached:
            self.engine.start()
            self._accumulator = 0.0
            self._reset_speed_average()
        else:
            self._pause()

    def _cmd_speed(self, value: float):
        self.speed = domain.bounded_number("speed", value, *SPEED_RANGE)
        self._reset_speed_average()

    def _cmd_airway(self, mode: str, technique: str | None = None):
        if not isinstance(mode, str):
            raise ValueError(f"Unsupported airway mode: {mode!r}")
        target = AirwayType(mode)
        if technique is not None:
            if not isinstance(technique, str) or technique.strip().lower() not in _INTUBATION_TECHNIQUE_SET:
                raise ValueError(f"Unsupported intubation technique: {technique!r}")
        if self.engine.state.airway_mode == AirwayType.FONA and target != AirwayType.FONA:
            return self._clinical_result(check_airway_removal(self.engine))
        if target == AirwayType.ETT:
            tech = (self._intubation_technique if technique is None else technique).strip().lower()
            self._intubation_technique = tech
            return self._clinical_result(self.engine.attempt_intubation(tech))
        if target == AirwayType.FONA:
            return self._clinical_result(self.engine.perform_fona())
        prev = self.engine.state.airway_mode
        was_esophageal = prev == AirwayType.ETT and self.engine.airway_crisis.esophageal_intubation
        was_assisted = circuit_connected(self.engine) and not was_esophageal and assisted_positive_pressure(self.engine)
        leaving_infraglottic = prev in (AirwayType.ETT, AirwayType.FONA)
        leaving_sga = prev == AirwayType.SGA and target in (AirwayType.NONE, AirwayType.MASK)
        feedback = check_airway_removal(self.engine) if (leaving_infraglottic or leaving_sga) else None
        if target == AirwayType.SGA:
            sga_fb = self.engine.attempt_sga()
            if sga_fb is not None and sga_fb.blocked:
                return self._clinical_result(sga_fb)
            return self._clinical_result(combine_feedback(feedback, sga_fb))
        if self.case_run is not None and (leaving_infraglottic or leaving_sga) and not was_esophageal:
            self.case_run.record_transition("extubation")
        self.engine.set_airway_mode(mode)
        if target == AirwayType.MASK and (leaving_infraglottic or leaving_sga) and self.engine.vent.is_on:
            self.engine.set_vent_power(False)
        if not circuit_connected(self.engine):
            self._reset_loop()
        if (
            feedback is None
            and was_assisted
            and (target == AirwayType.NONE or (target == AirwayType.MASK and self.engine.mask_seal <= 0.0))
        ):
            feedback = check_ventilation_withdrawal(self.engine)
        return self._clinical_result(feedback)

    def _cmd_airway_technique(self, technique: str):
        if not isinstance(technique, str):
            raise ValueError(f"Unsupported intubation technique: {technique!r}")
        tech = technique.strip().lower()
        if tech not in _INTUBATION_TECHNIQUE_SET:
            raise ValueError(f"Unsupported intubation technique: {technique!r}")
        self._intubation_technique = tech

    def _cmd_oral_airway(self, placed: bool):
        return self._clinical_result(self.engine.set_oral_airway(_require_bool("placed", placed)))

    def _cmd_two_hand_mask(self, active: bool):
        self.engine.set_two_hand_mask(_require_bool("active", active))

    def _cmd_perform_fona(self):
        return self._clinical_result(self.engine.perform_fona())

    def _cmd_ett_depth(self, depth_cm: float):
        depth = domain.bounded_number("ETT depth", depth_cm, ETT_DEPTH_MIN_CM, ETT_DEPTH_MAX_CM, unit="cm")
        self.engine.set_ett_depth(depth)

    def _cmd_reposition_ett(self):
        depth = self.engine.reposition_ett()
        return {"procedure": {"time": self.engine.state.time, "text": f"ETT repositioned to {depth:.1f} cm"}}

    def _cmd_lung_isolation(
        self,
        mode: str,
        isolated_lung: str | None = None,
        dlt_size_fr: int | None = None,
    ):
        if not isinstance(mode, str) or mode not in LUNG_ISOLATION_MODES:
            choices = ", ".join(LUNG_ISOLATION_MODES)
            raise ValueError(f"lung_isolation_mode must be one of: {choices}")
        if isolated_lung is not None and (
            not isinstance(isolated_lung, str) or isolated_lung not in ISOLATED_LUNG_CHOICES
        ):
            choices = ", ".join(ISOLATED_LUNG_CHOICES)
            raise ValueError(f"isolated_lung must be one of: {choices}")
        if dlt_size_fr is not None and (
            isinstance(dlt_size_fr, bool) or not isinstance(dlt_size_fr, int) or dlt_size_fr not in DLT_SIZES_FR
        ):
            raise ValueError(f"dlt_size_fr must be one of {DLT_SIZES_FR}")
        self.engine.set_lung_isolation(mode, isolated_lung=isolated_lung, dlt_size_fr=dlt_size_fr)

    def _cmd_nondependent_cpap(self, cmh2o: float, reinflate: bool = False):
        val = domain.bounded_number("non-dependent CPAP", cmh2o, 0.0, NONDEP_CPAP_MAX_CMH2O, unit="cmH2O")
        reinf = _require_bool("reinflate", reinflate)
        self.engine.set_nondependent_cpap(val, reinflate=reinf)

    def _cmd_reinflate_nondependent(self):
        reinflated = self.engine.reinflate_nondependent_lung()
        text = (
            "Non-dependent lung reinflated with O₂"
            if reinflated
            else "Non-dependent lung reinflation failed (no O₂ supply)"
        )
        return {"procedure": {"time": self.engine.state.time, "text": text}}

    def _cmd_chest_decompress(self):
        was_ptx = (
            self.engine.pneumothorax.active
            or self.engine.pneumothorax.total_volume_l > 1e-6
            or self.engine.pneumothorax.pleural_pressure_mmhg > 0.1
        )
        self.engine.decompress_pneumothorax()
        text = "Chest decompression performed" if was_ptx else "Needle thoracostomy performed (no pneumothorax present)"
        return {"procedure": {"time": self.engine.state.time, "text": text}}

    def _cmd_arterial_line(self, placed: bool):
        self.engine.set_arterial_line(_require_bool("placed", placed))

    def _cmd_arterial_transducer_level(self, level: str):
        self.engine.set_arterial_transducer_level(level)

    def _cmd_central_line(self, placed: bool):
        self.engine.set_central_line(_require_bool("placed", placed))

    def _cmd_vae_aspirate(self):
        if not self.engine.config.central_line_enabled:
            raise ValueError("Place a central line before aspirating air")
        removed = self.engine.aspirate_vae_air()
        text = (
            f"Aspirated {removed:.0f} mL air from CVC"
            if removed >= 1.0
            else "CVC aspirated (no significant air returned)"
        )
        return {"procedure": {"time": self.engine.state.time, "text": text}}

    def _cmd_pe_thrombolysis(self):
        feedback = check_pe_thrombolysis(self.engine)
        self.engine.give_thrombolysis()
        return self._clinical_result(
            feedback,
            {"procedure": {"time": self.engine.state.time, "text": "Systemic thrombolysis started"}},
        )

    def _cmd_pericardiocentesis(self, volume_ml: float = 150.0, continuous_drain: bool = True):
        vol = domain.bounded_number("pericardiocentesis volume", volume_ml, 10.0, MAX_PERICARDIAL_VOLUME_ML, unit="mL")
        cont = _require_bool("continuous_drain", continuous_drain)
        was_drained = self.engine.tamponade.drained
        had_effusion = self.engine.tamponade.effusion_ml >= 1.0
        scheduled = self.engine.pericardiocentesis(volume_ml=vol, continuous_drain=cont)
        if cont:
            if was_drained:
                text = "Pericardiocentesis drain already in place"
            elif had_effusion:
                text = "Pericardiocentesis drain placed"
            else:
                text = "Pericardiocentesis performed (no significant effusion)"
        elif scheduled >= 1.0:
            text = f"Pericardiocentesis aspiration ordered ({scheduled:.0f} mL)"
        elif was_drained:
            text = "Pericardiocentesis drain already in place"
        else:
            text = "Pericardiocentesis performed (no additional effusion available)"
        return {"procedure": {"time": self.engine.state.time, "text": text}}

    def _cmd_pericardial_window(self):
        was_window = self.engine.tamponade.surgical_window
        had_effusion = self.engine.tamponade.effusion_ml >= 1.0
        self.engine.surgical_pericardial_window()
        if was_window:
            text = "Surgical pericardial window already open"
        elif had_effusion:
            text = "Surgical pericardial window created"
        else:
            text = "Surgical pericardial window performed (no effusion present)"
        return {"procedure": {"time": self.engine.state.time, "text": text}}

    def _cmd_neuraxial_spinal(
        self, drug: str = "bupivacaine", dose_mg: float = 12.5, baricity: str = "hyperbaric",
    ):
        drug_norm = _validate_neuraxial_drug(drug)
        if not isinstance(baricity, str) or baricity.strip().lower() not in _NEURAXIAL_BARICITIES:
            raise ValueError(f"Unsupported baricity: {baricity!r}")
        baricity_norm = baricity.strip().lower()
        max_spinal_mg = 675.0 if drug_norm == "lidocaine" else (200.0 if drug_norm == "ropivacaine" else 150.0)
        dose = domain.bounded_number("spinal dose", dose_mg, 1.0, max_spinal_mg, unit="mg")
        feedback = combine_feedback(
            check_drug_administration(self.engine, drug_norm),
            check_neuraxial_coagulation(self.engine, action="placement"),
            check_neuraxial_hemodynamics(self.engine),
        )
        if feedback is not None and feedback.blocked:
            return self._clinical_result(feedback)
        self.engine.give_spinal(drug=drug_norm, dose_mg=dose, baricity=baricity_norm)
        text = f"Spinal {baricity_norm} {drug_norm} {dose:g} mg given"
        return self._clinical_result(feedback, self._medication_receipt("neuraxial", text))

    def _cmd_neuraxial_epidural_catheter(self, placed: bool = True):
        placed_bool = _require_bool("placed", placed)
        changed = self.engine.neuraxial.epidural_catheter != placed_bool
        feedback = (
            check_neuraxial_coagulation(self.engine, action="placement" if placed_bool else "removal")
            if changed
            else None
        )
        if feedback is not None and feedback.blocked:
            return self._clinical_result(feedback)
        self.engine.place_epidural(placed_bool)
        if changed:
            text = "Epidural catheter placed" if placed_bool else "Epidural catheter removed"
            return self._clinical_result(feedback, self._medication_receipt("neuraxial", text))
        return self._clinical_result(None)

    def _cmd_neuraxial_epidural_bolus(
        self,
        drug: str = "bupivacaine",
        volume_ml: float = 10.0,
        concentration_pct: float = 0.5,
        with_epinephrine: bool = False,
    ):
        drug_norm = _validate_neuraxial_drug(drug)
        with_epi = _require_bool("with_epinephrine", with_epinephrine)
        vol = domain.bounded_number("epidural bolus volume", volume_ml, 1.0, 30.0, unit="mL")
        max_conc = 2.0 if drug_norm == "lidocaine" else (0.75 if drug_norm == "ropivacaine" else 0.5)
        conc = domain.bounded_number("epidural concentration", concentration_pct, 0.05, max_conc, unit="%")
        had_catheter = self.engine.neuraxial.epidural_catheter
        feedback = combine_feedback(
            check_drug_administration(self.engine, drug_norm),
            check_neuraxial_coagulation(self.engine, action="placement") if not had_catheter else None,
            check_neuraxial_hemodynamics(self.engine),
        )
        if feedback is not None and feedback.blocked:
            return self._clinical_result(feedback)
        self.engine.give_epidural_bolus(
            drug=drug_norm,
            volume_ml=vol,
            concentration_pct=conc,
            with_epinephrine=with_epi,
        )
        epi_str = " + 1:200k epi" if with_epi else ""
        text = f"Epidural {vol:g} mL {conc:g}% {drug_norm}{epi_str}"
        return self._clinical_result(feedback, self._medication_receipt("neuraxial", text))

    def _cmd_neuraxial_epidural_rate(
        self, ml_hr: float, drug: str | None = None, concentration_pct: float | None = None,
    ):
        rate = domain.bounded_number("epidural infusion rate", ml_hr, 0.0, 25.0, unit="mL/hr")
        if rate <= 1e-9:
            rate = 0.0
        prev_rate = self.engine.neuraxial.epidural_infusion_ml_hr
        prev_drug = self.engine.neuraxial.epidural_infusion_drug
        prev_conc = self.engine.neuraxial.epidural_infusion_conc_pct
        eff_drug = prev_drug if drug is None else drug
        eff_drug_norm = _validate_neuraxial_drug(eff_drug)
        eff_conc = prev_conc if concentration_pct is None else concentration_pct
        max_conc = 2.0 if eff_drug_norm == "lidocaine" else 0.5
        conc = domain.bounded_number("epidural concentration", eff_conc, 0.05, max_conc, unit="%")
        escalating = (
            rate > prev_rate
            or conc > prev_conc
            or (prev_rate > 0.0 and eff_drug_norm != prev_drug.strip().lower())
        )
        had_catheter = self.engine.neuraxial.epidural_catheter
        feedback = combine_feedback(
            check_drug_administration(self.engine, eff_drug_norm)
            if rate > 0.0 and escalating
            else None,
            check_neuraxial_coagulation(self.engine, action="placement")
            if rate > 0.0 and not had_catheter
            else None,
            check_neuraxial_hemodynamics(self.engine)
            if rate > 0.0 and escalating
            else None,
        )
        if feedback is not None and feedback.blocked:
            return self._clinical_result(feedback)
        if had_catheter and abs(rate - prev_rate) <= 1e-12 and (
            rate <= 0.0
            or (eff_drug_norm == prev_drug.strip().lower() and abs(conc - prev_conc) <= 1e-12)
        ):
            return self._clinical_result(None)
        self.engine.set_epidural_infusion(rate, drug=eff_drug_norm, concentration_pct=conc)
        applied = self.engine.neuraxial.epidural_infusion_ml_hr
        text = (
            f"Epidural infusion {applied:g} mL/hr ({conc:g}% {eff_drug_norm})"
            if applied > 0
            else "Epidural infusion stopped"
        )
        return self._clinical_result(feedback, self._medication_receipt("neuraxial", text))

    def _cmd_neuraxial_clear(self):
        self.engine.stop_neuraxial()

    def _cmd_mask_seal(self, percent: float):
        was_assisted = circuit_connected(self.engine) and assisted_positive_pressure(self.engine)
        self.engine.set_mask_seal(domain.bounded_number("mask seal", percent, 0.0, 100.0, unit="%") / 100.0)
        if not circuit_connected(self.engine):
            self._reset_loop()
            if was_assisted:
                return self._clinical_result(check_ventilation_withdrawal(self.engine))
            return self._clinical_result(None)
        return self._clinical_result(None)

    def _drain_auto_feedback(self) -> None:
        """Surface automatic drug ceiling holds and runtime compatibility advisories."""
        holds = self.engine.consume_auto_feedback()
        if not holds:
            return
        independent = self.case_run is not None and self.case_run.mode == "independent"
        visible_items: list[ActionFeedback] = []
        last_visible_time: float | None = None
        for hold_time, feedback in holds:
            for item in feedback.all_items():
                informational = item.code in _INFORMATIONAL_FEEDBACK_CODES
                if self.case_run is not None and not informational and item.score_safety:
                    self.case_run.record_safety(item)
                if independent and not item.blocked:
                    continue
                visible_items.append(item)
                last_visible_time = hold_time
                self._add_timeline(hold_time, item.message)
        shown = combine_feedback(*visible_items)
        if shown is not None:
            self._clinical_feedback = {
                "code": shown.code,
                "level": "blocked" if shown.blocked else "warning",
                "message": shown.message,
                "time": self.engine.state.time if last_visible_time is None else last_visible_time,
            }
        self._controls_dirty = True

    def _clinical_result(
        self,
        feedback: ActionFeedback | None,
        receipt: dict | None = None,
    ):
        """Record feedback for the debrief and return what the browser shows now."""
        visible_items: list[ActionFeedback] = []
        if feedback is not None:
            for item in feedback.all_items():
                if not item.blocked and item.code in _OVERLAP_FEEDBACK_CODES:
                    self.engine._active_overlap_warnings.add(item.code)
                informational = item.code in _INFORMATIONAL_FEEDBACK_CODES
                if self.case_run is not None and not informational:
                    if item.score_safety:
                        self.case_run.record_safety(item)
                    if self.case_run.mode == "independent" and not item.blocked:
                        continue
                visible_items.append(item)
        shown = combine_feedback(*visible_items)
        if shown is None:
            if self._clinical_feedback is not None:
                self._clinical_feedback = None
                return {**(receipt or {}), "feedback": None}
            return receipt
        self._clinical_feedback = {
            "code": shown.code,
            "level": "blocked" if shown.blocked else "warning",
            "message": shown.message,
            "time": self.engine.state.time,
        }
        return {**(receipt or {}), "feedback": self._clinical_feedback}

    def _cmd_dismiss_feedback(self):
        self._clinical_feedback = None
        return {"feedback": None}

    def _cmd_fgf(self, o2: float, air: float, n2o: float):
        o2_v = domain.bounded_number("oxygen flow", o2, 0.0, 15.0, unit="L/min")
        air_v = domain.bounded_number("air flow", air, 0.0, 15.0, unit="L/min")
        n2o_v = domain.bounded_number("nitrous oxide flow", n2o, 0.0, 15.0, unit="L/min")
        prev_n2o = self.engine.circuit.fgf_n2o
        self.engine.set_fgf(o2_v, air_v, n2o_v)
        if n2o_v > 1e-6 and (prev_n2o <= 1e-6 or n2o_v > prev_n2o + 1e-9):
            return self._clinical_result(check_fgf_n2o(self.engine, n2o_v))
        return self._clinical_result(None)

    def _cmd_oxygen_supply(self, connected: bool):
        connected = _require_bool("connected", connected)
        assisted = assisted_positive_pressure(self.engine)
        self.engine.set_oxygen_supply_connected(connected)
        return self._assistance_result(assisted)

    def _cmd_gas_pipeline(self, gas: str, connected: bool, pressure_psig: float | None = None):
        connected = _require_bool("connected", connected)
        validated_p = (
            domain.bounded_number("pipeline pressure", pressure_psig, 0.0, 100.0, unit="psig")
            if pressure_psig is not None
            else None
        )
        assisted = assisted_positive_pressure(self.engine)
        self.engine.set_pipeline_connected(gas, connected, pressure_psig=validated_p)
        return self._assistance_result(assisted)

    def _cmd_gas_cylinder(self, gas: str, valve_open: bool | None = None, replace: bool = False):
        replace = _require_bool("replace", replace)
        if valve_open is not None:
            valve_open = _require_bool("valve_open", valve_open)
        self.engine.circuit.gas_supply.source(gas)
        assisted = assisted_positive_pressure(self.engine)
        if replace:
            self.engine.replace_cylinder(gas)
        if valve_open is not None:
            self.engine.set_cylinder_valve(gas, valve_open)
        return self._assistance_result(assisted)

    def _cmd_vent_drive(self, mode: str):
        assisted = assisted_positive_pressure(self.engine)
        self.engine.set_ventilator_drive_gas(mode)
        return self._assistance_result(assisted)

    def _cmd_vaporizer(self, percent: float):
        val = domain.bounded_number("vaporizer setting", percent, 0.0, 8.0, unit="%")
        self.engine.set_vaporizer(val)
        return self._clinical_result(check_volatile_in_mh(self.engine, val))

    def _cmd_refill_vaporizer(self, level_ml: float = 250.0):
        was_empty = self.engine.vaporizer.state.level <= 0.0
        self.engine.refill_vaporizer(level_ml)
        if was_empty and self.engine.vaporizer.state.setting > 0.0 and self.engine.vaporizer.state.level > 0.0:
            return self._clinical_result(check_volatile_in_mh(self.engine, self.engine.vaporizer.state.setting))
        return self._clinical_result(None)

    # Bag-mask and the ventilator are mutually exclusive (enforced inside SimulationEngine).
    def _cmd_bag_mask(self, active: bool):
        active = _require_bool("active", active)
        assisted = assisted_positive_pressure(self.engine)
        self.engine.set_bag_mask_ventilation(active)
        if not active:
            self._reset_loop()
        return self._assistance_result(assisted)

    def _cmd_bag_settings(self, rr: float, tv: float, p_max: float | None = None):
        assisted = assisted_positive_pressure(self.engine)
        self.engine.set_bag_mask_settings(rr, domain.finite_number("bag tidal volume", tv) / 1000.0, p_max=p_max)
        return self._assistance_result(assisted)

    def _cmd_apl(self, cmh2o: float):
        assisted = assisted_positive_pressure(self.engine)
        self.engine.set_apl_valve(cmh2o)
        return self._assistance_result(assisted)

    def _cmd_bag_breath(self):
        self.engine.deliver_manual_breath()

    def _cmd_o2_flush(self):
        self.engine.trigger_o2_flush()

    def _cmd_vent_power(self, on: bool):
        on = _require_bool("on", on)
        assisted = assisted_positive_pressure(self.engine)
        self.engine.set_vent_power(on)
        if not on:
            self._reset_loop()
        return self._assistance_result(assisted)

    def _assistance_result(self, was_assisted: bool):
        """Check apnea when the last source of assisted ventilation stops."""
        if not circuit_connected(self.engine) or self.engine.airway_crisis.esophageal_intubation:
            return self._clinical_result(None)
        stopped = was_assisted and not assisted_positive_pressure(self.engine)
        return self._clinical_result(check_ventilation_withdrawal(self.engine) if stopped else None)

    def _cmd_vent(self, **fields):
        unknown = set(fields) - set(VENT_FIELDS)
        if unknown:
            raise ValueError(f"Unknown ventilator setting(s): {', '.join(sorted(unknown))}")
        if "ie" in fields and (not isinstance(fields["ie"], str) or fields["ie"] not in IE_RATIOS):
            raise ValueError(f"Unsupported I:E ratio {fields['ie']!r}")
        if "rr" in fields:
            rr_val = domain.bounded_number("ventilator rate", fields["rr"], 0.0, 80.0)
            if 0.0 < rr_val < 0.1:
                raise ValueError("Ventilator rate must be 0 or at least 0.1 /min")
        if "tv" in fields:
            tv_val = domain.bounded_number("tidal volume", fields["tv"], 0.0, 2500.0)
            if 0.0 < tv_val < 1.0:
                raise ValueError("Tidal volume must be 0 or at least 1 mL")
        assisted = assisted_positive_pressure(self.engine)
        prev_peep = self.engine.vent.settings.peep
        self.engine.vent.update_settings(**fields)
        self.engine._sync_paused_respiratory_projection()
        if not self.engine.running and abs(self.engine.vent.settings.peep - prev_peep) > 1e-6:
            self.engine._sync_cardiac_state()
        return self._assistance_result(assisted)

    def _cmd_drug_rate(self, key: str, rate: float):
        spec = get_drug_spec(key)
        if not spec.has_infusion:
            raise ValueError(f"{spec.generic_name} has no infusion")
        rate = domain.bounded_number("infusion rate", rate, 0.0, _max_display_rate(spec))
        if rate <= 1e-9:
            rate = 0.0
        prev = self.engine.get_drug_state(key)
        if not prev["is_tci"] and abs(prev["rate"] - rate) <= 1e-12:
            return self._clinical_result(None)
        reducing = (not prev["is_tci"]) and prev["rate"] > 0.0 and 0.0 < rate < prev["rate"] - 1e-12
        if rate > 0.0:
            pre_fb = check_drug_administration(self.engine, spec.key)
            if pre_fb is not None and pre_fb.blocked and (not reducing or pre_fb.code == "protamine_on_bypass"):
                return self._clinical_result(pre_fb)
        self.engine.set_drug_rate(key, rate)
        applied = self.engine.get_drug_state(key)["rate"]
        rate_per_s = self.engine.infusion_rates.get(spec.key, 0.0)
        feedback = (
            check_drug_administration(self.engine, spec.key, rate_per_s=rate_per_s)
            if applied > 0.0 and not reducing
            else None
        )
        text = f"{spec.generic_name} infusion {applied:g} {spec.rate_unit}" if applied else f"{spec.generic_name} infusion stopped"
        return self._clinical_result(feedback, self._medication_receipt(spec.key, text))

    def _cmd_drug_target(self, key: str, target: float | None):
        if not self.engine.config.tci_enabled:
            raise ValueError("TCI is disabled for this session")
        spec = get_drug_spec(key)
        if not spec.has_tci:
            raise ValueError(f"{spec.generic_name} has no target-controlled infusion")
        if target is not None:
            upper = spec.tci_range[1] if spec.tci_range is not None else 1000.0
            target = domain.bounded_number("TCI target", target, 0.0, upper)
            if target <= 1e-9:
                target = 0.0
        prev = self.engine.get_drug_state(key)
        if (target is None or target == 0.0) and not prev["is_tci"] and prev["rate"] == 0.0:
            return self._clinical_result(None)
        if target is not None and target > 0.0 and prev["is_tci"] and abs(prev["target"] - target) <= 1e-12:
            return self._clinical_result(None)
        reducing = prev["is_tci"] and target is not None and 0.0 < target < prev["target"] - 1e-12
        if target is not None and target > 0.0 and not reducing:
            pre_fb = check_drug_administration(self.engine, spec.key, target=target)
            if pre_fb is not None and pre_fb.blocked:
                return self._clinical_result(pre_fb)
        self.engine.set_drug_target(key, target)
        applied = self.engine.get_drug_state(key)
        feedback = (
            check_drug_administration(self.engine, spec.key, target=applied["target"])
            if applied["target"] > 0.0 and not reducing
            else None
        )
        text = (
            f"{spec.generic_name} effect site target {applied['target']:g} {spec.tci_unit}"
            if applied["is_tci"]
            else (
                f"{spec.generic_name} TCI stopped"
                if prev["is_tci"]
                else f"{spec.generic_name} infusion stopped"
            )
        )
        return self._clinical_result(feedback, self._medication_receipt(spec.key, text))

    def _cmd_drug_bolus(self, key: str, amount: float):
        spec = get_drug_spec(key)
        if not spec.allow_bolus or not spec.show_in_ui:
            raise ValueError(f"{spec.generic_name} has no bolus control")
        amount = domain.bounded_number("bolus amount", amount, 0.0, spec.max_bolus)
        if amount < 1e-6:
            raise ValueError("Bolus amount must be positive and finite")
        feedback = check_drug_administration(self.engine, spec.key, amount=amount)
        if feedback is not None and feedback.blocked:
            return self._clinical_result(feedback)
        self.engine.give_drug_bolus(key, amount)
        return self._clinical_result(
            feedback, self._medication_receipt(spec.key, f"{spec.generic_name} {amount:g} {spec.bolus_unit} given"),
        )

    def _cmd_sugammadex(self, mg_per_kg: float):
        mg_per_kg = domain.bounded_number("sugammadex dose", mg_per_kg, 0.0, 16.0, unit="mg/kg")
        if mg_per_kg < 1e-6:
            raise ValueError("Sugammadex dose must be positive and finite")
        amount = mg_per_kg * self.engine.patient.weight
        feedback = check_drug_administration(self.engine, "sugammadex", amount=amount)
        self.engine.give_drug_bolus("sugammadex", amount)
        return self._clinical_result(
            feedback, self._medication_receipt("sugammadex", f"Sugammadex {amount:.0f} mg given ({mg_per_kg:g} mg/kg)"),
        )

    def _bolus_receipt_cmd(
        self,
        key: str,
        label: str,
        value: float,
        upper: float,
        unit: str,
        setter,
        *,
        display_name: str,
        check_drug: bool = False,
        pass_amount: bool = False,
    ):
        dose = domain.bounded_number(f"{label} dose", value, 0.0, upper, unit=unit)
        if dose < 1e-6:
            raise ValueError(f"{display_name} dose must be positive and finite")
        feedback = (
            check_drug_administration(self.engine, key, amount=dose if pass_amount else None)
            if check_drug
            else None
        )
        setter(dose)
        return self._clinical_result(
            feedback, self._medication_receipt(key, f"{display_name} {dose:g} {unit} given"),
        )

    def _cmd_calcium_chloride(self, mg: float):
        return self._bolus_receipt_cmd(
            "calcium_chloride", "calcium chloride", mg, 3000.0, "mg",
            self.engine.give_calcium_chloride, display_name="Calcium chloride",
        )

    def _cmd_sodium_bicarbonate(self, meq: float):
        return self._bolus_receipt_cmd(
            "sodium_bicarbonate", "sodium bicarbonate", meq, 200.0, "mEq",
            self.engine.give_sodium_bicarbonate, display_name="Sodium bicarbonate", check_drug=True,
        )

    def _cmd_magnesium_sulfate(self, grams: float):
        return self._bolus_receipt_cmd(
            "magnesium_sulfate", "magnesium sulfate", grams, 10.0, "g",
            self.engine.give_magnesium_sulfate, display_name="Magnesium sulfate",
            check_drug=True, pass_amount=True,
        )

    def _cmd_magnesium_rate(self, g_hr: float):
        prev_rate = self.engine.magnesium_infusion_g_hr
        self.engine.set_magnesium_infusion(g_hr)
        applied = self.engine.magnesium_infusion_g_hr
        if abs(applied - prev_rate) <= 1e-12:
            return self._clinical_result(None)
        reducing = prev_rate > 0.0 and 0.0 < applied < prev_rate - 1e-12
        feedback = (
            check_drug_administration(self.engine, "magnesium_sulfate")
            if applied > 0.0 and not reducing
            else None
        )
        text = f"Magnesium sulfate infusion {applied:g} g/hr" if applied > 0 else "Magnesium sulfate infusion stopped"
        return self._clinical_result(feedback, self._medication_receipt("magnesium_sulfate", text))

    def _cmd_albuterol(self, puffs: float = 4.0):
        dose = domain.bounded_number("albuterol dose", puffs, 0.0, 32.0, unit="puffs")
        if dose < 1e-6:
            raise ValueError("Albuterol dose must be positive and finite")
        self.engine.give_albuterol(dose)
        unit = "puff" if dose == 1 else "puffs"
        return self._clinical_result(
            None,
            self._medication_receipt("albuterol", f"Albuterol MDI {dose:g} {unit} given"),
        )

    def _medication_receipt(self, key: str, text: str) -> dict:
        """Acknowledge a completed action and retain it across local page reloads."""
        self._medication_sequence += 1
        time = self.engine.state.time
        entry = {"id": self._medication_sequence, "time": time, "key": key, "text": text}
        self._medication_history.append(entry)
        self._add_timeline(time, text, identity=("medication", self._medication_sequence))
        return {"medication": entry}

    def _cmd_fluid(self, kind: str, volume_ml: float):
        if not isinstance(kind, str) or kind not in FLUIDS:
            raise ValueError(f"Unknown fluid: {kind!r}")
        max_volumes = {"d50w": 500.0, "d10w": 2000.0, "lipid": 1500.0}
        max_volume = max_volumes.get(kind, 5000.0)
        volume = domain.bounded_number("fluid volume", volume_ml, 0.0, max_volume, unit="mL")
        if volume < 1e-3:
            raise ValueError("Fluid volume must be positive and finite")
        lipid_feedback = check_drug_administration(self.engine, "lipid", amount=volume) if kind == "lipid" else None
        if lipid_feedback is not None and lipid_feedback.blocked:
            return self._clinical_result(lipid_feedback)
        fluid_feedback = (
            lipid_feedback
            if kind == "lipid"
            else check_fluid_administration(self.engine, kind, volume_ml=volume)
        )
        method, label = FLUIDS[kind]
        getattr(self.engine, method)(volume)
        if kind == "d50w":
            text = f"{volume:g} mL 50% dextrose (D50W, {volume * 0.5:g} g) started"
        elif kind == "d10w":
            text = f"{volume:g} mL 10% dextrose (D10W, {volume * 0.1:g} g) started"
        else:
            text = f"{volume:g} mL {label} started"
        receipt = {"time": self.engine.state.time, "text": text}
        if kind in ("lipid", "d50w", "d10w"):
            return self._clinical_result(fluid_feedback, {"fluid": receipt, **self._medication_receipt(kind, text)})
        self._add_timeline(self.engine.state.time, text)
        return self._clinical_result(fluid_feedback, {"fluid": receipt})

    def _cmd_lipid_rate(self, ml_min: float):
        rate = domain.bounded_number("lipid infusion", ml_min, 0.0, 200.0, unit="mL/min")
        prev_rate = self.engine.lipid_infusion_ml_min
        reducing = prev_rate > 0.0 and 0.0 < rate < prev_rate - 1e-12
        if rate >= 1e-9 and not reducing:
            pre_fb = check_drug_administration(self.engine, "lipid", rate_per_s=rate / 60.0)
            if pre_fb is not None and pre_fb.blocked:
                return self._clinical_result(pre_fb)
        self.engine.set_lipid_infusion(rate)
        applied = self.engine.lipid_infusion_ml_min
        if abs(applied - prev_rate) <= 1e-12:
            return self._clinical_result(None)
        text = f"20% lipid infusion {applied:g} mL/min" if applied > 0 else "20% lipid infusion stopped"
        feedback = (
            check_drug_administration(self.engine, "lipid", rate_per_s=applied / 60.0)
            if applied > 0.0 and not reducing
            else None
        )
        return self._clinical_result(feedback, self._medication_receipt("lipid", text))

    def _cmd_compressions(self, active: bool):
        active_bool = _require_bool("active", active)
        feedback = check_compressions(self.engine, active_bool)
        if feedback is not None and feedback.blocked:
            return self._clinical_result(feedback)
        self.engine.set_chest_compressions(active_bool)
        return self._clinical_result(feedback)

    def _cmd_pacing(
        self,
        mode: str | None = None,
        route: str | None = None,
        rate_bpm: float | None = None,
        output_ma: float | None = None,
    ):
        prev_on = self.engine.pacemaker.is_on and self.engine.pacemaker.output_ma > 0.0
        prev_mode = self.engine.pacemaker.mode
        prev_route = self.engine.pacemaker.route
        prev_output = self.engine.pacemaker.output_ma
        self.engine.set_pacing(mode=mode, route=route, rate_bpm=rate_bpm, output_ma=output_ma)
        pacer = self.engine.pacemaker
        now_on = pacer.is_on and pacer.output_ma > 0.0
        mode_or_route_changed = not prev_on or pacer.mode != prev_mode or pacer.route != prev_route
        crossed_awake_ma = (
            prev_on
            and not mode_or_route_changed
            and pacer.route == "transcutaneous"
            and prev_output < 20.0 <= pacer.output_ma
        )
        if now_on and mode_or_route_changed:
            return self._clinical_result(check_pacing(self.engine))
        if now_on and crossed_awake_ma:
            fb = check_pacing(self.engine)
            if fb is not None:
                awake_items = [
                    item for item in fb.all_items() if item.code == "awake_transcutaneous_pacing"
                ]
                return self._clinical_result(combine_feedback(*awake_items))
        return self._clinical_result(None)

    def _cmd_defib_energy(self, energy_j: float):
        self.engine.set_defibrillator_energy(energy_j)

    def _cmd_charge_defibrillator(self, energy_j: float | None = None):
        self.engine.charge_defibrillator(energy_j=energy_j)

    def _cmd_disarm_defibrillator(self):
        self.engine.disarm_defibrillator()

    def _shock_receipt(self) -> dict | None:
        event = self.engine.defibrillator.last_shock
        if event is None:
            return None
        time, synchronized = event
        kind = "Synchronized shock" if synchronized else "Shock"
        energy = self.engine.defibrillator.last_shock_energy_j or SHOCK_ENERGY_J
        return {"time": time, "text": f"{kind} {energy:g} J delivered"}

    def _observe_shock(self) -> dict:
        event = self.engine.defibrillator.last_shock
        if event is None or event == self._observed_shock:
            return {}
        self._observed_shock = event
        return self._clinical_result(self.engine._last_shock_feedback, {"shock": self._shock_receipt()})

    def _cmd_shock(self, synchronized: bool):
        engine = self.engine
        result = engine.defibrillate(synchronized=_require_bool("synchronized", synchronized))
        if result == ShockResult.DELIVERED:
            return self._observe_shock()
        text = {
            ShockResult.NOT_READY: "Defibrillator is not charged; no shock delivered",
            ShockResult.NOT_DELIVERED: "No R wave detected; no shock delivered",
            ShockResult.PENDING: "Waiting for an R wave",
        }[result]
        return {"shock": {"time": engine.state.time, "text": text}}

    def _cmd_maintenance_fluid(self, ml_hr: float):
        rate = domain.bounded_number("maintenance fluid rate", ml_hr, 0.0, 5000.0, unit="mL/hr")
        prev_rate = self.engine.get_continuous_fluid_rate()
        self.engine.set_continuous_fluid_rate(rate)
        applied = self.engine.get_continuous_fluid_rate()
        if applied > 0.0 and applied > prev_rate + 1e-12:
            fb = check_fluid_administration(self.engine, "crystalloid")
            if fb is not None:
                return self._clinical_result(fb)
        return self._clinical_result(None)

    def _cmd_disturbance_profile(self, profile: str | None):
        if profile is None:
            self.engine.stop_disturbance(clear_profile=True)
        else:
            allowed = {key for _, key in list_disturbance_profiles()}
            if not isinstance(profile, str) or profile not in allowed:
                raise ValueError(f"Unsupported disturbance profile: {profile!r}")
            self.engine.set_disturbance_profile(profile)

    def _cmd_disturbance(self, active: bool):
        active = _require_bool("active", active)
        profile = self.engine.disturbance_profile
        if active and profile:
            self.engine.start_disturbance(profile)
        else:
            self.engine.stop_disturbance()

    def _percent_cmd(self, label: str, percent: float, setter, hi: float = 100.0) -> None:
        setter(domain.bounded_number(label, percent, 0.0, hi, unit="%") / 100.0)

    def _cmd_obstruction(self, percent: float):
        self._percent_cmd("airway obstruction", percent, self.engine.set_airway_obstruction)

    def _cmd_bronchospasm(self, percent: float):
        self._percent_cmd("bronchospasm", percent, self.engine.set_bronchospasm)

    def _cmd_ards_shunt(self, percent: float):
        self._percent_cmd("ARDS shunt", percent, self.engine.set_ards_shunt, hi=90.0)

    def _cmd_extracorporeal_start(self, mode: str, **kwargs):
        common = {
            "blood_flow", "sweep_gas", "sweep_fio2", "fio2_percent", "sweep_sevo", "membrane_type",
            "prime_volume_ml", "heater_cooler_on", "water_target_c",
        }
        mode_specs = {
            "vv_ecmo": ("VV ECMO", common | {"cannulation"}),
            "va_ecmo": ("VA ECMO", common | {"cannulation", "lv_vent", "bypass_alarm_mode"}),
            "cpb": (
                "CPB",
                common | {
                    "sweep_fco2", "fco2_percent", "initial_reservoir_ml",
                    "blood_gas_strategy", "lv_vent", "venous_clamp", "bypass_alarm_mode",
                },
            ),
        }
        if not isinstance(mode, str) or mode not in mode_specs:
            raise ValueError(f"Unknown extracorporeal mode: {mode!r}")
        label, allowed = mode_specs[mode]
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"Unknown {label} setting(s): {', '.join(sorted(unknown))}")
        rename = {
            "blood_flow": "blood_flow_l_min",
            "sweep_gas": "sweep_gas_l_min",
            "lv_vent": "lv_vent_l_min",
            "sweep_sevo": "sweep_sevo_percent",
        }
        opts: dict = {}
        for key, value in kwargs.items():
            if key in ("sweep_fio2", "fio2_percent", "sweep_fco2", "fco2_percent"):
                continue
            if key == "venous_clamp":
                opts["venous_clamp_open"] = domain.bounded_number("venous clamp", value, 0.0, 100.0, unit="%") / 100.0
            elif key in ("heater_cooler_on", "bypass_alarm_mode"):
                opts[key] = _require_bool(key, value)
            else:
                opts[rename.get(key, key)] = value
        sweep_fio2 = _resolve_fraction_or_percent(kwargs, "sweep_fio2", "fio2_percent", "sweep FiO2", 0.21, 1.0)
        if sweep_fio2 is not None:
            opts["sweep_fio2"] = sweep_fio2
        sweep_fco2 = _resolve_fraction_or_percent(kwargs, "sweep_fco2", "fco2_percent", "sweep FCO2", 0.0, 0.10)
        if sweep_fco2 is not None:
            opts["sweep_fco2"] = sweep_fco2
        val_opts = {
            k: v for k, v in opts.items()
            if k not in ("heater_cooler_on", "bypass_alarm_mode")
        }
        self.engine.extracorporeal.validate_start(mode, **val_opts)
        stop_fb = (
            check_extracorporeal_stop(self.engine)
            if self.engine.extracorporeal.is_cpb and mode != "cpb"
            else None
        )
        start_fb = check_extracorporeal_start(self.engine, mode)
        pre_fb = combine_feedback(stop_fb, start_fb)
        if pre_fb is not None and pre_fb.blocked:
            return self._clinical_result(pre_fb)
        was_ecmo_gas = self._ecmo_gas_supported()
        if mode == "vv_ecmo":
            self.engine.start_vv_ecmo(**opts)
        elif mode == "va_ecmo":
            self.engine.start_va_ecmo(**opts)
        else:
            self.engine.start_cpb(**opts)
        vol_fb = (
            check_ecmo_volatile(self.engine, float(opts["sweep_sevo_percent"]))
            if float(opts.get("sweep_sevo_percent", 0.0)) > 1e-6
            else None
        )
        vent_fb = (
            check_ventilation_withdrawal(self.engine)
            if was_ecmo_gas and not self._ecmo_gas_supported() and not self._lung_assisted()
            else None
        )
        return self._clinical_result(combine_feedback(stop_fb, start_fb, vol_fb, vent_fb))

    def _ecmo_gas_supported(self) -> bool:
        ec = self.engine.extracorporeal
        return ec.is_active and ec.state.effective_blood_flow_l_min >= 1.5 and ec.state.sweep_gas_l_min >= 0.5

    def _lung_assisted(self) -> bool:
        return (
            circuit_connected(self.engine)
            and not self.engine.airway_crisis.esophageal_intubation
            and assisted_positive_pressure(self.engine)
        )

    def _cmd_extracorporeal_stop(self, reinfuse: bool = False, reinfuse_reservoir: bool | None = None):
        reinfuse_flag = _require_bool("reinfuse", reinfuse)
        if reinfuse_reservoir is None:
            reinfuse_res = (not reinfuse_flag) and self.engine.extracorporeal.is_cpb
        else:
            reinfuse_res = _require_bool("reinfuse_reservoir", reinfuse_reservoir)
        was_ecmo_gas = self._ecmo_gas_supported()
        cpb_fb = check_extracorporeal_stop(self.engine)
        if cpb_fb is not None and cpb_fb.blocked:
            return self._clinical_result(cpb_fb)
        self.engine.stop_extracorporeal(reinfuse=reinfuse_flag, reinfuse_reservoir=reinfuse_res)
        vent_fb = (
            check_ventilation_withdrawal(self.engine)
            if was_ecmo_gas and not self._lung_assisted()
            else None
        )
        return self._clinical_result(combine_feedback(cpb_fb, vent_fb))

    def _cmd_extracorporeal_settings(self, **fields):
        allowed = {
            "blood_flow", "sweep_gas", "sweep_fio2", "fio2_percent", "sweep_fco2", "fco2_percent", "sweep_sevo",
            "heater_cooler_on", "water_target_c", "venous_clamp", "cross_clamp", "cardioplegia",
            "lv_vent", "blood_gas_strategy", "bypass_alarm_mode",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown extracorporeal setting(s): {', '.join(sorted(unknown))}")
        ecmo = self.engine.extracorporeal
        mode_ok = {
            "active": ecmo.is_active,
            "cpb": ecmo.is_cpb,
            "arterial": ecmo.is_arterial_support,
        }
        # Translate UI aliases/units and delegate atomic validation + application to the engine.
        validated: dict = {}
        for key, (req_mode, err, label, lo, hi, unit, scale) in _ECMO_NUMERIC_SPECS.items():
            if key in fields:
                if not mode_ok[req_mode]:
                    raise ValueError(err)
                validated[key] = domain.bounded_number(label, fields[key], lo, hi, unit=unit) * scale
        if "sweep_fio2" in fields or "fio2_percent" in fields:
            if not ecmo.is_active:
                raise ValueError("Sweep FiO2 can only be adjusted during active support")
            validated["sweep_fio2"] = _resolve_fraction_or_percent(
                fields, "sweep_fio2", "fio2_percent", "sweep FiO2", 0.21, 1.0,
            )
        if "sweep_fco2" in fields or "fco2_percent" in fields:
            if not ecmo.is_cpb:
                raise ValueError("Sweep CO2 addition is only available during CPB")
            validated["sweep_fco2"] = _resolve_fraction_or_percent(
                fields, "sweep_fco2", "fco2_percent", "sweep FCO2", 0.0, 0.10,
            )
        if "heater_cooler_on" in fields or "water_target_c" in fields:
            if not ecmo.is_active:
                raise ValueError("Heater-cooler can only be adjusted during active support")
            hc_on = (
                _require_bool("heater_cooler_on", fields["heater_cooler_on"])
                if "heater_cooler_on" in fields
                else ecmo.state.heater_cooler_on
            )
            validated["heater_cooler"] = (hc_on, fields.get("water_target_c"))
        for key in ("cross_clamp", "cardioplegia", "bypass_alarm_mode", "blood_gas_strategy"):
            if key in fields:
                validated[key] = fields[key]

        was_ecmo_gas = self._ecmo_gas_supported()
        self.engine.apply_extracorporeal_settings(**validated)
        feedback: ActionFeedback | None = (
            check_ecmo_volatile(self.engine, self.engine.extracorporeal.state.sweep_sevo_percent)
            if "sweep_sevo" in validated
            else None
        )
        vent_fb = (
            check_ventilation_withdrawal(self.engine)
            if was_ecmo_gas and not self._ecmo_gas_supported() and not self._lung_assisted()
            else None
        )
        combined = combine_feedback(feedback, vent_fb)
        if "sweep_sevo" in validated or vent_fb is not None:
            return self._clinical_result(combined)
        return self._clinical_result(None)

    def _cmd_cardioplegia_dose(
        self,
        protocol: str = "buckberg",
        route: str = "antegrade",
        phase: str = "induction",
        volume_ml: float | None = None,
        flow_ml_min: float | None = None,
        temp_c: float | None = None,
    ):
        from anasim.extracorporeal.cardioplegia import CARDIOPLEGIA_ROUTES

        ecmo = self.engine.extracorporeal
        if not ecmo.is_cpb:
            raise ValueError("Cardioplegia can only be delivered during active CPB")
        if ecmo.state.blood_flow_l_min <= 1e-6 and ecmo.state.venous_clamp_open <= 1e-9:
            raise ValueError("Cardioplegia cannot be delivered while CPB circuit is isolated")
        if not isinstance(protocol, str) or not isinstance(phase, str) or not isinstance(route, str):
            raise ValueError("Cardioplegia protocol, phase, and route must be strings")
        rec = ecmo.cardioplegia.recipe(protocol, phase)
        norm_route = route.strip().lower()
        if norm_route not in CARDIOPLEGIA_ROUTES:
            choices = ", ".join(CARDIOPLEGIA_ROUTES)
            raise ValueError(f"Unsupported cardioplegia route {route!r}; choose one of: {choices}")
        vol = rec.default_volume_ml if volume_ml is None else domain.bounded_number(
            "cardioplegia volume", volume_ml, 50.0, 2000.0, unit="mL",
        )
        if flow_ml_min is not None:
            domain.bounded_number("cardioplegia flow", flow_ml_min, 50.0, 500.0, unit="mL/min")
        if temp_c is not None:
            domain.bounded_number("cardioplegia temperature", temp_c, 4.0, 38.0, unit="°C")
        feedback: ActionFeedback | None = None
        if rec.delivered_lidocaine_mg_l > 0.0:
            lido_mg = rec.delivered_lidocaine_mg_l * (vol / 1000.0)
            feedback = check_drug_administration(self.engine, "lidocaine", amount=lido_mg)
            if feedback is not None and feedback.blocked:
                return self._clinical_result(feedback)
        self.engine.give_cardioplegia(
            rec.protocol,
            route=norm_route,
            phase=rec.phase,
            volume_ml=volume_ml,
            flow_ml_min=flow_ml_min,
            temp_c=temp_c,
        )
        proto_label = "del Nido" if rec.protocol == "del_nido" else "Buckberg"
        text = f"{proto_label} {rec.phase} ({norm_route}) cardioplegia started"
        receipt = {"fluid": {"time": self.engine.state.time, "text": text}}
        return self._clinical_result(feedback, receipt)

    def _cmd_cardioplegia_stop(self):
        self.engine.stop_cardioplegia()

    def _cmd_cpb_reservoir_fluid(self, volume_ml: float, kind: str = "crystalloid"):
        if not isinstance(kind, str) or kind not in _CPB_RESERVOIR_LABELS:
            raise ValueError(f"Unknown reservoir fluid: {kind!r}")
        added = self.engine.add_cpb_reservoir_fluid(volume_ml, kind=kind)
        text = (
            f"{added:g} mL {_CPB_RESERVOIR_LABELS[kind]} added to CPB reservoir"
            if added > 0.0
            else "CPB reservoir is full"
        )
        return {"fluid": {"time": self.engine.state.time, "text": text}}

    def _cmd_position(self, position: str):
        if not isinstance(position, str):
            raise ValueError("position must be a string")
        pos = position.strip().lower()
        if pos not in POSITIONS:
            allowed_all = ", ".join(repr(p) for p in POSITIONS)
            raise ValueError(f"position must be one of {allowed_all}")
        allowed = allowed_intraop_positions(self.engine.patient.position, self.engine.hemo.position)
        if pos not in allowed:
            allowed_text = ", ".join(allowed)
            raise ValueError(
                f"Cannot change position to {pos!r} from {self.engine.hemo.position!r} "
                f"during this case; allowed positions: {allowed_text}"
            )
        feedback = (
            check_position_change(self.engine, pos)
            if pos != self.engine.hemo.position
            else None
        )
        if feedback is not None and feedback.blocked:
            return self._clinical_result(feedback)
        self.engine.set_position(pos)
        return self._clinical_result(feedback)

    def _cmd_auto_laryngospasm(self, enabled: bool):
        self.engine.set_auto_laryngospasm(_require_bool("enabled", enabled))

    def _cmd_hemorrhage(self, active: bool, rate_ml_min: float = 500.0):
        active = _require_bool("active", active)
        rate = domain.bounded_number("hemorrhage rate", rate_ml_min, 0.0, 5000.0, unit="mL/min")
        if active:
            if rate <= 0.0:
                raise ValueError("hemorrhage rate must be greater than 0 mL/min when active")
            self.engine.start_hemorrhage(rate)
        else:
            self.engine.stop_hemorrhage()

    def _toggle_crisis(self, active: bool, start_fn, stop_fn) -> None:
        (start_fn if _require_bool("active", active) else stop_fn)()

    def _cmd_anaphylaxis(self, active: bool):
        self._toggle_crisis(active, self.engine.start_anaphylaxis, self.engine.stop_anaphylaxis)

    def _cmd_sepsis(self, active: bool):
        self._toggle_crisis(active, self.engine.start_sepsis, self.engine.stop_sepsis)

    def _cmd_malignant_hyperthermia(self, active: bool):
        self._toggle_crisis(active, self.engine.start_malignant_hyperthermia, self.engine.stop_malignant_hyperthermia)

    def _cmd_protamine_reaction(self, active: bool):
        self._toggle_crisis(active, self.engine.start_protamine_reaction, self.engine.stop_protamine_reaction)

    def _cmd_difficult_airway(self, profile: str = "none"):
        self.engine.set_difficult_airway(profile)

    def _cmd_esophageal_intubation(self, active: bool | None = None, armed: bool | None = None):
        if armed is not None:
            self.engine.arm_esophageal_intubation(_require_bool("armed", armed))
        if active is not None:
            self.engine.set_esophageal_intubation(_require_bool("active", active))
            self._reset_loop()
        elif armed is None:
            self.engine.set_esophageal_intubation(True)
            self._reset_loop()

    def _cmd_right_mainstem(self, active: bool = True, depth_cm: float | None = None):
        active = _require_bool("active", active)
        if depth_cm is not None:
            depth = domain.bounded_number("ETT depth", depth_cm, ETT_DEPTH_MIN_CM, ETT_DEPTH_MAX_CM, unit="cm")
        else:
            depth = None
        if active:
            self.engine.start_right_mainstem_intubation(depth_cm=depth)
        else:
            self.engine.stop_right_mainstem_intubation()

    def _cmd_cardiac_tamponade(
        self,
        active: bool = True,
        rate_ml_min: float = 12.0,
        initial_volume_ml: float = 190.0,
        chronic: bool = False,
    ):
        active = _require_bool("active", active)
        chronic = _require_bool("chronic", chronic)
        rate = domain.bounded_number("tamponade rate", rate_ml_min, 0.0, 250.0, unit="mL/min")
        init_vol = domain.bounded_number(
            "tamponade initial volume", initial_volume_ml, 0.0, MAX_PERICARDIAL_VOLUME_ML, unit="mL",
        )
        if active:
            self.engine.start_tamponade(rate_ml_min=rate, initial_volume_ml=init_vol, chronic=chronic)
        else:
            self.engine.stop_tamponade()

    def _cmd_pneumothorax(self, active: bool, severity: float = 1.0):
        active = _require_bool("active", active)
        sev = domain.bounded_number("pneumothorax severity", severity, 0.2, 3.0)
        if active:
            self.engine.start_pneumothorax(severity=sev)
        else:
            self.engine.stop_pneumothorax()

    def _cmd_pneumoperitoneum(self, active: bool, iap_mmhg: float = 14.0):
        active = _require_bool("active", active)
        iap = domain.bounded_number("pneumoperitoneum IAP", iap_mmhg, MIN_IAP_MMHG, MAX_IAP_MMHG)
        if active:
            self.engine.start_pneumoperitoneum(iap_mmhg=iap)
        else:
            self.engine.stop_pneumoperitoneum()

    def _cmd_pulmonary_embolism(self, active: bool, obstruction: float = 0.60):
        active = _require_bool("active", active)
        obs = domain.bounded_number("PE obstruction", obstruction, 0.15, 0.85)
        if active:
            self.engine.start_pulmonary_embolism(obstruction=obs)
        else:
            self.engine.stop_pulmonary_embolism()

    def _cmd_venous_air_embolism(self, active: bool, rate_ml_min: float = 55.0):
        active = _require_bool("active", active)
        rate = domain.bounded_number("VAE entrainment rate", rate_ml_min, 0.0, 300.0, unit="mL/min")
        if active:
            self.engine.start_venous_air_embolism(rate_ml_min=rate)
        else:
            self.engine.stop_venous_air_embolism()

    def _cmd_high_spinal(self, active: bool = True):
        active = _require_bool("active", active)
        if active:
            self.engine.trigger_high_spinal()
        else:
            self.engine.stop_neuraxial()

    def _cmd_last_crisis(
        self, active: bool = True, drug: str = "bupivacaine", dose_mg: float | None = None,
    ):
        active = _require_bool("active", active)
        drug_norm = _validate_neuraxial_drug(drug, label="LAST drug")
        validated_dose = (
            domain.bounded_number("LAST dose", dose_mg, 1.0, 2000.0, unit="mg")
            if dose_mg is not None
            else None
        )
        if active:
            self.engine.trigger_last_crisis(drug=drug_norm, dose_mg=validated_dose)
        else:
            self.engine.stop_last_crisis()

    def _cmd_methemoglobinemia(
        self, active: bool = True, agent: str = "benzocaine", severity: float = 1.0,
    ):
        active = _require_bool("active", active)
        if not isinstance(agent, str) or agent.strip().lower() not in METHEMOGLOBIN_AGENTS:
            raise ValueError(
                f"Unsupported methemoglobinemia agent {agent!r}; choose benzocaine, prilocaine, or lidocaine"
            )
        sev = domain.bounded_number("methemoglobinemia severity", severity, 0.1, 2.5)
        if active:
            self.engine.trigger_methemoglobinemia(agent=agent, severity=sev)
        else:
            self.engine.stop_methemoglobinemia()

    def _cmd_surface_cooling(self, on: bool):
        self.engine.set_surface_cooling(_require_bool("on", on))

    def _cmd_stop_events(self):
        self.engine.stop_events()
        self._reset_loop()

    def _cmd_rhythm(self, name: str):
        self.engine.set_rhythm(name)

    def _cmd_bair_hugger(self, target_c: float):
        self.engine.set_bair_hugger(target_c)

    def _cmd_fluid_warmer(self, enabled: bool):
        self.engine.set_fluid_warmer(_require_bool("enabled", enabled))

    def _cmd_scenario_next(self):
        if self.scenario is None or self.case_run is None or self.case_run.mode != "guided":
            raise ValueError("Step progression is available only in guided cases")
        if self.step_index >= len(self.scenario):
            return
        self._update_scenario()
        if self.step_met:
            self.step_index += 1
            if self.step_index == len(self.scenario):
                self._finish_case("completed")
            else:
                self._begin_step()

    def _cmd_case_action(self, action: str):
        if self.case_run is None:
            raise ValueError("No case is active")
        self.case_run.act(action)

    def _cmd_case_hint(self):
        if self.case_run is None or self.case_run.mode != "independent":
            raise ValueError("Hints are available only in independent practice")
        return {"hint": self.case_run.request_hint()}

    def _cmd_case_finish(self):
        if self.case_run is None:
            raise ValueError("No case is active")
        return {"debrief": self._finish_case("learner_finished")}

    def _finish_case(self, reason: str) -> dict:
        assert self.case_run is not None
        report = self.case_run.finish(reason)
        self._end_reason = report["reason"]
        self._pause()
        self.ended = True
        if self._download is None:
            download = self._stop_recording_bytes()
            if download is not None:
                self._download = download
        return report

    def _cmd_alarm_limits(self, limits: dict):
        return {"alarm_thresholds": self.engine.alarms.set_limits(limits)}

    def _cmd_ecg_lead(self, lead: str):
        self.engine.set_ecg_lead(lead)
        return {"ecg_lead": lead}

    def _cmd_nibp(self):
        self.engine.measure_nibp()

    def _cmd_nibp_interval(self, seconds: float):
        self.engine.set_nibp_interval(seconds)

    def _cmd_blood_gas(self, site: str = "arterial"):
        return {"blood_gas": _blood_gas(self.engine.draw_blood_gas(site=site))}

    def _cmd_act(self):
        return {"act": _act(self.engine.measure_act())}

    def _cmd_coag_panel(self):
        return {"coag_panel": _coag_panel(self.engine.measure_coag_panel())}

    def _cmd_rotem(self):
        return {"rotem": _rotem(self.engine.measure_rotem())}

    def _cmd_glucose(self):
        return {"glucose": _glucose(self.engine.measure_glucose())}

    def _cmd_patient_exam(self, domain: str):
        return {"exam": _exam_finding(self.engine.perform_exam(domain))}

    def _cmd_nmb_mode(self, mode: str):
        self.engine.nmb.set_mode(mode, self.engine.state.time)

    def _cmd_nmb_repeat(self, seconds: float):
        self.engine.nmb.set_repeat(seconds, self.engine.state.time)

    def _cmd_nmb_measure(self):
        self.engine.nmb.measure(self.engine.state.time)

    def _stop_recording_bytes(
        self,
    ) -> tuple[str, bytes | None, str | None, str | None, str | None, Any] | None:
        """Stop an active recording (or retry an unread finished one) and return its payload."""
        engine = self.engine
        recorder = engine.recorder
        if recorder is not None and recorder.is_recording:
            try:
                engine.stop_recording()
            except RecordingError as error:
                self.notice = f"{error}. The CSV may be incomplete."
            return self._take_recording_bytes(recorder)
        if self._pending_download_recorder is not None:
            return self._take_recording_bytes(self._pending_download_recorder)
        return None

    def _cmd_record(self, active: bool):
        """Start recording, or stop it and return a download payload, if any."""
        active = _require_bool("active", active)
        engine = self.engine
        if active:
            if self._download is not None and not self.retain_recordings:
                self._remove_file_quietly(self._download[2])
                self._discard_recording_files(self._download[5])
                self._download = None
            if self._pending_download_recorder is not None:
                self._discard_recording_files(self._pending_download_recorder)
                self._pending_download_recorder = None
            if self._inflight_download_recorder is not None:
                self._discard_recording_files(self._inflight_download_recorder)
                self._inflight_download_recorder = None
            try:
                engine.start_recording(output_dir=self._get_recordings_dir())
            except RecordingError:
                self._discard_recording_files(engine.recorder)
                raise
            return None
        return self._format_download(self._stop_recording_bytes(), binary=self._binary_download_mode)

    @staticmethod
    def _remove_file_quietly(path: str | None) -> None:
        if not path:
            return
        try:
            os.remove(path)
        except OSError:
            pass

    def _discard_staged_download_file(self) -> None:
        path = self._last_download_path
        recorder = self._last_download_recorder
        self._last_download_path = None
        self._last_download_recorder = None
        if not self.retain_recordings:
            if path:
                self._remove_file_quietly(path)
            if recorder is not None:
                self._discard_recording_files(recorder)

    def _discard_recording_files(self, recorder) -> None:
        if self.retain_recordings or recorder is None:
            return
        self._remove_file_quietly(getattr(recorder, "file_path", None))
        actions_path = getattr(recorder, "actions_file_path", None)
        if actions_path:
            self._remove_file_quietly(actions_path)
            recorder.actions_file_path = None

    def _read_and_cleanup_csv(self, file_path: str) -> bytes | None:
        try:
            with open(file_path, "rb") as file:
                raw = file.read()
        except OSError as error:
            note = f"Could not read recording '{os.path.basename(file_path)}': {error}."
            self.notice = f"{self.notice} {note}" if self.notice else note
            return None
        self._remove_file_quietly(file_path)
        return raw

    def _format_download(
        self,
        download: tuple[str, bytes | None, str | None, str | None, str | None, Any] | None,
        *,
        binary: bool,
    ) -> dict | None:
        if download is None:
            return None
        filename, raw, file_path, actions_filename, actions_jsonl, recorder = download
        if binary:
            self._last_download_bytes = raw
            self._last_download_path = file_path
            self._last_download_recorder = recorder
            payload: dict = {"filename": filename, "binary": True}
        else:
            if raw is None and file_path is not None:
                raw = self._read_and_cleanup_csv(file_path)
                if raw is None:
                    if recorder is not None:
                        self._pending_download_recorder = recorder
                    return None
                if recorder is not None and not self.retain_recordings:
                    actions_path = getattr(recorder, "actions_file_path", None)
                    if actions_path:
                        self._remove_file_quietly(actions_path)
                        recorder.actions_file_path = None
            if raw is None:
                return None
            payload = {"filename": filename, "csv": raw.decode("utf-8")}
        if actions_filename and actions_jsonl:
            payload["actions_filename"] = actions_filename
            payload["actions_jsonl"] = actions_jsonl
        return payload

    def _take_recording_bytes(
        self,
        recorder,
    ) -> tuple[str, bytes | None, str | None, str | None, str | None, Any] | None:
        """Collect finished recording files for download; retained recordings stay on disk."""
        if self.retain_recordings or recorder is None:
            return None
        actions_path = getattr(recorder, "actions_file_path", None)
        actions_filename: str | None = None
        actions_jsonl: str | None = None
        if actions_path:
            try:
                with open(actions_path, encoding="utf-8") as afh:
                    actions_jsonl = afh.read()
                actions_filename = os.path.basename(actions_path)
            except FileNotFoundError:
                missing_name = os.path.basename(actions_path)
                recorder.actions_file_path = None
                actions_path = None
                note = f"Action log '{missing_name}' was missing; exporting CSV only."
                self.notice = f"{self.notice} {note}" if self.notice else note
            except OSError as error:
                self._pending_download_recorder = recorder
                note = f"Could not read action log '{os.path.basename(actions_path)}': {error}."
                self.notice = f"{self.notice} {note}" if self.notice else note
                return None
        raw: bytes | None = None
        staged_path: str | None = None
        if self._binary_download_mode:
            try:
                with open(recorder.file_path, "rb"):
                    pass
            except OSError as error:
                self._pending_download_recorder = recorder
                note = f"Could not read recording '{recorder.filename}': {error}."
                self.notice = f"{self.notice} {note}" if self.notice else note
                return None
            staged_path = recorder.file_path
        else:
            raw = self._read_and_cleanup_csv(recorder.file_path)
            if raw is None:
                self._pending_download_recorder = recorder
                return None
            if actions_path:
                self._remove_file_quietly(actions_path)
                recorder.actions_file_path = None
        if self._pending_download_recorder is recorder:
            self._pending_download_recorder = None
        return (recorder.filename, raw, staged_path, actions_filename, actions_jsonl, recorder)

    def _recording(self) -> bool:
        recorder = self.engine.recorder
        return bool(recorder and recorder.is_recording)
