"""Anesthesia workstation ventilation and spirometry."""

import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, fields, replace

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.domain import finite_number
from anasim.physiology.resp_mech import (
    ExpiratorySegment,
    FlowSegment,
    PressureSegment,
    RespiratoryMechanics,
    SineSegment,
    _viscoelastic_cg,
    _viscoelastic_eigen,
    find_root,
)
from anasim.physiology.resuscitation import (
    COMPRESSION_AIRWAY_CLOSURE_R,
    COMPRESSION_BAG_IN_R,
    COMPRESSION_BAG_OUT_R,
    COMPRESSION_CLOSURE_OFFSET_CMH2O,
    COMPRESSION_CLOSURE_WIDTH_CMH2O,
    COMPRESSION_DEPTH_CM,
    COMPRESSION_RATE,
    COMPRESSION_RECOIL,
    COMPRESSION_SUB_FRC_COMPLIANCE_FRAC,
    COMPRESSION_SUB_FRC_KNEE_L,
    COMPRESSION_VALVE_EXP_IN_R,
    COMPRESSION_VALVE_EXP_OUT_R,
    COMPRESSION_VALVE_INSP_REV_R,
    compression_pressure_drive,
)

MODES = ("VCV", "PCV", "PCV-VG", "SIMV-VC", "SIMV-PC", "SIMV-VG", "PSV", "CPAP")
# Mandatory breath type of each mode. SIMV, PSV, and CPAP respond to patient triggers.
MANDATORY = {"VCV": "VC", "PCV": "PC", "PCV-VG": "VG", "SIMV-VC": "VC", "SIMV-PC": "PC", "SIMV-VG": "VG"}
TRIGGERED = ("SIMV-VC", "SIMV-PC", "SIMV-VG", "PSV", "CPAP")
VOLUME_TARGETED = ("VCV", "PCV-VG", "SIMV-VC", "SIMV-VG")
# Minimum deliverable settings below which mandatory/support breaths are inactive,
# preventing epsilon-gated phantom ventilation.
MIN_DELIVERABLE_RR = 0.5  # breaths/min
MIN_DELIVERABLE_TV_ML = 20.0  # mL; minimum deliverable tidal-volume setting (below the 0.05 L breath-completion floor)
MIN_DELIVERABLE_PRESSURE_CMH2O = 0.5  # cmH2O

# Circle-system limb resistance between the Y-piece and the bag or expiratory
# valve (cmH2O/(L/s)), fitted with the PEEP valve to Primus recordings. See
# docs/REFERENCES.md#ventilator-waveforms.
CIRCUIT_RESISTANCE = 1.0
# Exhaled gas leaves through the PEEP valve, whose pressure drop above PEEP
# grows with the square of flow, as through an orifice. Fitted to Primus
# recordings at PEEP 5 cmH2O; recordings at zero PEEP show no added drop, so it
# is scaled down linearly below 5 cmH2O.
PEEP_VALVE = 7.0  # cmH2O/(L/s)^2
PEEP_VALVE_FULL = 5.0  # cmH2O
# Times (s) after exhalation begins at which the valve's quadratic drop is
# relinearized at the current flow, so each segment stays exact. The valve adds
# no drop after the last knot.
VALVE_KNOTS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8,
               0.9, 1.0, 1.15, 1.3, 1.45, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0)
RISE_TIME = 0.28  # s, pressure ramp of pressure-controlled and supported breaths (Primus recordings)
BAG_TI_MAX_S = 1.6  # s; caps slow-rate manual squeezes at ~1.6 s (matches PatientEffort.TI_MAX)
TRIGGER_WINDOW_S = 5.0  # Adult SIMV window, capped at the scheduled expiratory time (Dräger)
CYCLE_FRACTION = 0.25  # Supported breaths end when flow falls to this share of its peak
SUPPORT_MAX_S = 4.0  # Adult pressure support safety limit (Dräger ASB); independent of mandatory Ti
APNEA_BACKUP_S = 20.0  # PSV starts backup breaths after this long without a breath
VG_STEP = 3.0  # Largest VG pressure change per breath, cmH2O
VG_MIN = 2.0  # cmH2O above PEEP
VG_MARGIN = 5.0  # GE volume-guarantee pressure targets stay this far below Pmax
EVENT_STEP = 0.02  # s; longest interval searched for one trigger or cycling crossing
RECENT_BREATHS = 4  # Minimum breaths retained when rolling window is satisfied
RECENT_WINDOW_S = 15.0  # Minimum rolling time window for RR, MV, and VA
APNEA_S = 15.0  # Minimum seconds without a breath before RR and MV read zero
MEASURE_FLOW = 0.05  # L/s; detects inspiration independently of ventilator trigger eligibility.
MIN_EXPIRATION_L = 0.05  # A breath exhaling less is still in progress; brief reversals neither end nor start one.
PLATEAU_FLOW = 0.5 / 60.0  # L/s; negligible end-inspiratory flow for a pressure breath
PLATEAU_PRESSURE = 0.5  # cmH2O; maximum residual resistive drop or muscle pressure
MIN_CIRCUIT_PAW = -10.0  # cmH2O; sub-atmospheric relief valve floor (ISO 80601-2-13)
MAX_FLOW_L_S = 1e4 / 60.0  # L/s; matches CircleSystem and GasSupplySystem 1e4 L/min ceiling
MAX_EFFORT_CAP_CMH2O = 500.0  # cmH2O; finite ceiling for inspiratory muscle effort capping
MAX_STEP_DT_S = 600.0  # s; caps single-call integration work
MAX_SAMPLE_SUBSTEPS = 10000  # caps per-interval waveform sample generation


@dataclass
class VentSettings:
    """Settings: VT mL, rate breaths/min, pressures cmH2O (Pinsp and PS above PEEP), times s."""

    mode: str = "VCV"
    tv: float = 500.0
    rr: float = 12.0  # Mandatory rate; PSV backup rate
    peep: float = 5.0
    ie_ratio: float = 0.5  # I / E for VCV, PCV, and PCV-VG
    t_insp: float = 1.0  # SIMV mandatory and PSV backup breaths; 500 mL gives 33 L/min with a 10% pause
    p_insp: float = 15.0
    p_support: float = 5.0
    pause: float = 10.0  # % of Ti in volume-controlled breaths
    p_max: float = 40.0  # Pressure limit of volume-targeted breaths
    trigger: float = 3.0  # L/min

    def __post_init__(self):
        if not isinstance(self.mode, str) or self.mode.upper() not in MODES:
            raise ValueError(f"Unsupported ventilator mode {self.mode!r}; choose one of: {', '.join(MODES)}")
        self.mode = self.mode.upper()
        for setting in fields(self):
            if setting.name != "mode":
                setattr(self, setting.name, finite_number(setting.name, getattr(self, setting.name)))
        if not 0.0 <= self.rr <= 80.0:
            raise ValueError("ventilator rate must be between 0 and 80")
        if not 0.0 <= self.tv <= 2500.0:
            raise ValueError("tidal volume must be between 0 and 2500")
        if not 0.0 <= self.peep <= 50.0:
            raise ValueError("PEEP must be between 0 and 50")
        if not 0.0 <= self.p_insp <= 80.0:
            raise ValueError("inspiratory pressure must be between 0 and 80")
        if not 0.05 <= self.ie_ratio <= 10.0:
            raise ValueError("I:E ratio must be between 0.05 and 10")
        limits = {"t_insp": (0.2, 5.0), "trigger": (0.2, 20.0), "p_support": (0.0, 60.0), "pause": (0.0, 60.0)}
        for name, (low, high) in limits.items():
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} must be between {low:g} and {high:g}")
        if self.p_max <= self.peep or self.p_max > 100.0:
            raise ValueError("Pmax must exceed PEEP and be at most 100")

    @property
    def ie(self) -> str:
        """I:E ratio as offered by the controls, such as "1:2"."""
        return f"1:{max(1, round(1.0 / self.ie_ratio))}"


@dataclass(slots=True)
class VentMonitors:
    """Spirometry at the airway: pressures cmH2O, volumes mL, MV L/min, compliance mL/cmH2O."""

    paw_peak: float = 0.0
    paw_plat: float = math.nan  # End-inspiratory pressure of the last mandatory breath with no flow
    paw_mean: float = 0.0
    paw_mean_recent: float = 0.0  # Time-weighted over recent breaths, as for RR and MV
    peep: float = 0.0  # End-expiratory pressure
    auto_peep: float = 0.0  # Static recoil left at end-expiration
    tv_exp: float = 0.0
    tv_exp_mandatory: float = math.nan
    tv_insp_mandatory: float = math.nan
    mandatory_exp_interrupted: bool = False
    auto_peep_mandatory: float = 0.0
    mv_exp: float = 0.0  # Recent breaths
    mv_supported: float = 0.0  # Recent breaths with positive-pressure support
    rr_total: float = 0.0
    rr_supported: float = 0.0
    compliance_dyn: float = math.nan  # VTe / (Ppeak - PEEP)


@dataclass(slots=True)
class Breath:
    kind: str  # VC, PC, VG, PS, SPONT (detected, unsupported), or MANUAL
    mandatory: bool
    ti: float  # Mandatory duration, PS safety limit, or infinity for unsupported breaths
    flow_end: float  # End of VC flow; equals ti otherwise
    target: float  # VC and MANUAL: VT (L); pressure breaths: cmH2O above PEEP
    peep: float
    v_start: float
    t: float = 0.0
    inspiring: bool = True  # Includes the inspiratory pause
    limited: bool = False  # VC or MANUAL flow handed to the pressure limit
    clipped: bool = False  # Hit the pressure limit (Pmax or APL) during this breath
    flush_limited: bool = False  # O2 flush drove airway pressure into Pmax during inspiration
    o2_flush_active: bool = False  # O2 flush entered the inspiratory phase
    delivered: bool = False  # VC or MANUAL volume reached under the limit
    vg_test: bool = False  # First PCV-VG breath: volume control, to measure compliance
    peak_flow: float = 0.0
    v_max: float = -math.inf  # Largest volume during inspiration
    plat: float = math.nan
    p_start: float = 0.0  # Pressure above PEEP at a PS-to-mandatory handoff
    depleted: bool = False  # Reservoir gas exhausted during this inspiration
    retained: float = 0.0  # Volume already inspired before a synchronized VG test breath joined


@dataclass(slots=True)
class MeasuredBreath:
    kind: str
    mandatory: bool
    t: float = 0.0
    inspiring: bool = True
    inspired: float = 0.0
    expired: float = 0.0
    paw_peak: float = -math.inf
    area: float = 0.0
    plat: float = math.nan
    pmus_area: float = 0.0
    support_area: float = 0.0
    cpr_oscillating: bool = False
    net_volume: float = 0.0
    net_insp_end: float = 0.0
    room_inspired: float = 0.0
    v_start: float = 0.0


class AnesthesiaVentilator:
    """Mechanical, manual, and spontaneous breathing through the circle system.

    The ventilator applies flow or pressure to RespiratoryMechanics in exact
    segments, split where breaths trigger, cycle, or reach Pmax. Spirometry
    measures every breath through the circuit, as workstation flow sensors do.
    Inspiratory targets take effect at the next breath; PEEP changes at the
    next expiration, or immediately during expiration. Settings persist while off.
    """

    def __init__(self):
        self.settings = VentSettings()
        self.monitors = VentMonitors()
        self.is_on = False
        self.apnea_backup_s = APNEA_BACKUP_S
        self.paw = 0.0  # cmH2O at the Y-piece
        self.flow = 0.0  # L/min into the patient
        self.volume = 0.0  # L above relaxed volume at zero PEEP
        self.inspiring = False
        self.breath_count = 0
        self.pressure_limited = False  # Last volume-targeted/manual breath fell short at its limit, or O2 flush hit Pmax
        self._source: str | None = None
        self._bag = (12.0, 0.5)
        self._bag_p_max = math.inf
        self._spontaneous_peep = 0.0
        self._bellows_fraction = 1.0
        self._peep_collapsed = False
        self._available_volume = math.inf
        self._fresh_flow_l_s = 0.0
        self._o2_flush_l_s = 0.0
        self._mask_leak_gap = 0.0
        self._bag_ref_volume = 0.0
        self._volume_delivery = 1.0
        self._mode: str | None = None
        self._lung: RespiratoryMechanics | None = None
        self._baseline: float | None = None  # Applied PEEP (cmH2O) that lung volume is referenced to
        self._eff_baseline: float | None = None
        self._breath: Breath | None = None
        self._measured: MeasuredBreath | None = None
        self._since_measured = 0.0
        self.samples = []  # Resolved (dt, dV L, Paw, flow L/min, absolute volume L).
        self.flow_deltas: list[tuple[float, float]] = []  # Coarse (dt, dV L) intervals when collect_samples=False and record_flow_deltas=True.
        self.muscle_pressure_area = 0.0
        self.capped_muscle_pressure_area = 0.0
        self.alveolar_pressure_area = 0.0
        self._effort_cap = 20.0
        self._collect_samples = False
        self._record_flow_deltas = True
        self._paw_end = 0.0
        self._flow_end = 0.0
        self._sample_cached = False
        self._has_current = False  # Whether the last segment remains valid at step end
        self._since_mandatory = 0.0  # Synchronized modes (SIMV, bag) retain time advanced by an early trigger
        self._since_breath = 0.0
        self._since_exhalation = 0.0
        self._valve_knot_t = -1.0
        self._valve_knot_idx = 0
        self._valve = None  # (knot, offset, valve_r, tube_r) linearizing PEEP valve and expiratory ETT
        self._expiration = None  # (knot, offset, valve, airway parameters) for obstructed expiration
        self._driven_rohrer: tuple[tuple[object, ...], float] | None = None
        self._backup = False
        self._vg_pressure: float | None = None
        self._armed = False
        # (duration s, VTe L, pressure area cmH2O·s, supported VTe L, mandatory VTe L)
        self._recent: deque[tuple[float, float, float, float, float]] = deque()
        self._recent_totals = (0.0, 0.0, 0.0, 0.0, 0.0)
        self._recent_supported_count = 0
        self._recent_room: deque[float] = deque()
        self._recent_room_total = 0.0
        self._mandatory_paw_peak = 0.0
        self._mandatory_peak_age_s = math.inf
        self._spont_paw_peak = 0.0
        self._spont_peak_age_s = math.inf
        self._attempted_breath = False
        self._manual_settled = False
        self._recent_provisional = False
        self._cpr_active = False
        self._cpr_clock = 0.0
        self._cpr_elapsed = 0.0
        self._cpr_rate = COMPRESSION_RATE
        self._cpr_depth_cm = COMPRESSION_DEPTH_CM
        self._cpr_recoil = COMPRESSION_RECOIL
        self._cpr_lin: tuple[int, bool, float, float, float, float] | None = None
        self._cpr_drive_cache: tuple[float, float, float, float, float, float, float] | None = None
        self._last_device_sig: tuple[float, float, float, float] | None = None
        self._in_step = False
        self._step_peep = 0.0
        self._step_rs = 0.0
        self._step_valve_k = 0.0
        self._step_mand_type: str | None = None
        self._step_mand_period = math.inf
        self._step_triggering = False
        self._step_aer_recoil = 1.0
        self._step_aer_cw = 1.0
        self._step_aer_trans = 1.0

    @property
    def room_entrained_mv(self) -> float:
        """Room-air-entrained share of recent unsupported minute ventilation (L/min)."""
        if not self._recent or self.monitors.rr_total <= 0.0:
            return 0.0
        total = self._recent_totals[0]
        if self._recent_provisional and self._measured is not None:
            total = max(total, total - self._recent[-1][0] + self._measured.t)
        span = total if self._recent_provisional else max(total, total - self._recent[0][0] + self._since_measured)
        return 60.0 * self._recent_room_total / span if span > 0.0 else 0.0

    def alveolar_ventilation(
        self,
        dead_space_l: float,
        *,
        upper_eff: float = 1.0,
        leak_fraction: float = 0.0,
        deliverable_mv_l_min: float | None = None,
        assisted: bool = False,
        seal_fraction: float | None = None,
    ) -> float:
        """Per-breath alveolar ventilation (L/min) over recent measured breaths."""
        if not self._recent or self.monitors.rr_total <= 0.0:
            return 0.0
        total, _vol, _area, supported, _mand = self._recent_totals
        if self._recent_provisional and self._measured is not None:
            total = max(total, total - self._recent[-1][0] + self._measured.t)
        span = total if self._recent_provisional else max(total, total - self._recent[0][0] + self._since_measured)
        if span <= 0.0:
            return 0.0
        supp_mv = 60.0 * supported / span
        unsupp_mv = max(0.0, self.monitors.mv_exp - supp_mv)
        room_mv = min(unsupp_mv, 60.0 * self._recent_room_total / span)
        supp_scale = 1.0
        unsupp_scale = 1.0
        eff_seal = 1.0 if seal_fraction is None else clamp01(seal_fraction)
        if deliverable_mv_l_min is not None:
            if assisted and supp_mv > deliverable_mv_l_min and supp_mv > 1e-9:
                supp_scale = max(0.0, deliverable_mv_l_min) / supp_mv
            rem_mv = max(0.0, deliverable_mv_l_min - supp_mv * supp_scale)
            if eff_seal > 0.0 and unsupp_mv > 1e-9:
                circuit_unsupp = max(0.0, unsupp_mv - room_mv)
                if circuit_unsupp > rem_mv:
                    unsupp_scale = (rem_mv + room_mv) / unsupp_mv
        keep = 1.0 - clamp01(leak_fraction)
        va_total = 0.0
        for _dur, vte, _b_area, supp_vte, _mand_vte in self._recent:
            unsupp_vte = max(0.0, vte - supp_vte)
            vt_lung = supp_vte * supp_scale * keep + unsupp_vte * unsupp_scale
            va_total += max(0.0, vt_lung - dead_space_l) * upper_eff
        return 60.0 * va_total / span

    @property
    def mandatory_share(self) -> float:
        """Fraction of recent expired volume delivered by mandatory or manual breaths."""
        volume = self._recent_totals[1]
        return min(1.0, self._recent_totals[4] / volume) if volume > 0.0 else 0.0

    @property
    def mandatory_period_s(self) -> float | None:
        """Configured mandatory breath period (s), or None in spontaneous-only modes."""
        return self._mandatory_period() if self._mandatory_type() is not None else None

    @property
    def has_measured_breath(self) -> bool:
        return bool(self._recent) or self._attempted_breath

    @property
    def breath_inspiring(self) -> bool:
        return self._measured is not None and self._measured.inspiring

    @property
    def manual_breath_active(self) -> bool:
        return self._breath is not None and self._breath.inspiring and self._breath.kind == "MANUAL"

    @property
    def _active_breath(self) -> Breath:
        """The controlled breath, for code that runs only while one exists."""
        if self._breath is None:
            raise RuntimeError("No ventilator breath in progress")
        return self._breath

    @property
    def _active_measurement(self) -> MeasuredBreath:
        """The breath spirometry is measuring, for code that runs only while one exists."""
        if self._measured is None:
            raise RuntimeError("No breath is being measured")
        return self._measured

    def _reset_mode_monitors(self, prev_mode: str | None) -> None:
        if MANDATORY.get(self.settings.mode) is None:
            self.monitors.paw_plat = math.nan
            self.monitors.tv_exp_mandatory = math.nan
            self.monitors.tv_insp_mandatory = math.nan
            self.monitors.mandatory_exp_interrupted = False
            self.monitors.auto_peep_mandatory = 0.0
            self._mandatory_paw_peak = 0.0
            self._mandatory_peak_age_s = math.inf
        elif self.settings.mode in VOLUME_TARGETED and prev_mode not in VOLUME_TARGETED:
            self.monitors.tv_exp_mandatory = math.nan
            self.monitors.tv_insp_mandatory = math.nan
            self.monitors.mandatory_exp_interrupted = False
            self.monitors.auto_peep_mandatory = 0.0
        self._spont_paw_peak = 0.0
        self._spont_peak_age_s = math.inf
        if self.settings.mode == "CPAP":
            self.monitors.compliance_dyn = math.nan
        self.pressure_limited = False

    def update_settings(self, **values):
        """Validate and apply settings together; VT in mL, I:E as "1:2" or a float."""
        unknown = set(values) - {setting.name for setting in fields(self.settings)} - {"ie"}
        if unknown:
            raise ValueError(f"Unknown ventilator setting(s): {', '.join(sorted(unknown))}")
        if "ie" in values:
            ie = values.pop("ie")
            if isinstance(ie, str) and ':' in ie:
                parts = ie.split(':')
                if len(parts) != 2:
                    raise ValueError("I:E ratio must have two numeric components")
                try:
                    i, e = (finite_number("I:E ratio", float(part)) for part in parts)
                except ValueError as exc:
                    raise ValueError("I:E ratio must be a finite number") from exc
                if i <= 0.0 or e <= 0.0:
                    raise ValueError("I:E ratio components must be greater than zero")
                values["ie_ratio"] = i / e
            else:
                values["ie_ratio"] = ie
        raw_target_mode = values.get("mode", self.settings.mode)
        target_mode = raw_target_mode.upper() if isinstance(raw_target_mode, str) else raw_target_mode
        new_peep = values.get("peep", self.settings.peep)
        if (
            "p_max" not in values
            and target_mode not in VOLUME_TARGETED
            and isinstance(new_peep, (int, float))
            and math.isfinite(new_peep)
            and self.settings.p_max <= new_peep
        ):
            values["p_max"] = max(40.0, float(new_peep) + 10.0)
        prev_mode = self.settings.mode
        self.settings = replace(self.settings, **values)
        if self.settings.mode != prev_mode:
            if self._source == "vent":
                self._reset_mode_monitors(prev_mode)
            self._backup = False
            self._since_breath = 0.0
            period = self._mandatory_period()
            if math.isfinite(period):
                self._since_mandatory = min(self._since_mandatory, period)
        elif (
            self.settings.mode == "PSV"
            and self._backup
            and (
                self.settings.rr < MIN_DELIVERABLE_RR
                or self.settings.p_insp < MIN_DELIVERABLE_PRESSURE_CMH2O
            )
        ):
            self._backup = False

    # --- Configuration of the active source --------------------------------

    def _refresh_aeration_step_cache(self, lung: RespiratoryMechanics) -> None:
        aeration = lung.aeration
        if aeration is not None:
            cw = aeration.effective_chest_wall_stiffness
            self._step_aer_recoil = aeration.effective_distending_recoil_scale
            self._step_aer_cw = cw if cw > 1.0 else 1.0
            pt = aeration.pressure_transmission
            self._step_aer_trans = 0.0 if pt <= 0.0 else (1.0 if pt >= 1.0 else pt)
        else:
            self._step_aer_recoil = 1.0
            self._step_aer_cw = 1.0
            self._step_aer_trans = 1.0

    def _refresh_step_cache(self, lung: RespiratoryMechanics) -> None:
        peep = self._baseline or 0.0
        self._step_peep = peep
        self._step_rs = 0.0 if self._source is None else CIRCUIT_RESISTANCE
        self._step_valve_k = PEEP_VALVE * (peep if peep < PEEP_VALVE_FULL else PEEP_VALVE_FULL) / PEEP_VALVE_FULL
        mand_type = self._compute_mandatory_type()
        self._step_mand_type = mand_type
        rr = self._bag[0] if self._source == "bag" else self.settings.rr
        self._step_mand_period = 60.0 / rr if rr > 0.0 else math.inf
        self._step_triggering = (
            self._source == "spontaneous"
            or (self._source == "vent" and self.settings.mode in TRIGGERED)
            or (self._source == "bag" and mand_type == "MANUAL")
        )
        self._refresh_aeration_step_cache(lung)

    def _peep(self) -> float:
        """Applied PEEP, shared by the pressure source and lung coordinates."""
        if self._in_step:
            return self._step_peep
        return self._baseline or 0.0

    def _configured_peep(self) -> float:
        if self._source == "vent":
            if self._peep_collapsed or (self._bellows_fraction <= 0.05 and self._available_volume < 1.5):
                return 0.0
            return self.settings.peep
        if self._source in ("spontaneous", "bag"):
            return self._spontaneous_peep
        return 0.0

    def _series_resistance(self) -> float:
        """Resistance between the Y-piece and the baseline pressure source."""
        if self._in_step:
            return self._step_rs
        return 0.0 if self._source is None else CIRCUIT_RESISTANCE

    @property
    def flush_pressure_limited(self) -> bool:
        """Whether O2 flush drove the active breath into the airway pressure limit."""
        return self._breath is not None and self._breath.flush_limited

    def _active_vent_flush(self) -> float:
        """Delivered O2 flush flow (L/s BTPS) entering the closed inspiratory circuit."""
        return self._o2_flush_l_s if (self._source == "vent" and self._o2_flush_l_s > 1e-9) else 0.0

    def _effective_available_volume(self) -> float:
        if not math.isfinite(self._available_volume):
            return math.inf
        if self._fresh_flow_l_s <= 0.0:
            return self._available_volume
        b = self._breath
        ti = min(b.ti, 5.0) if b is not None and b.inspiring and math.isfinite(b.ti) else 1.0
        return self._available_volume + self._fresh_flow_l_s * ti

    def _bag_exhausted(self, lung: RespiratoryMechanics) -> bool:
        avail = self._effective_available_volume()
        if not math.isfinite(avail):
            return False
        if avail <= 1e-6:
            return True
        return max(0.0, lung.volume - self._bag_ref_volume) >= avail - 1e-9

    def _inspiratory_resistance(
        self,
        lung: RespiratoryMechanics | None = None,
        *,
        avail_vol: float | None = None,
        bag_exhausted: bool | None = None,
    ) -> float:
        """Inspiratory limb resistance, closing when the reservoir is empty."""
        if self._source is None:
            return 0.0
        depleted = self._breath is not None and self._breath.inspiring and self._breath.depleted
        avail = self._effective_available_volume() if avail_vol is None else avail_vol
        exhausted = (
            bag_exhausted
            if bag_exhausted is not None
            else (lung is not None and self._bag_exhausted(lung))
        )
        starved = avail <= 1e-6 or depleted or exhausted
        r_circuit = CIRCUIT_RESISTANCE + 1e6 if starved else CIRCUIT_RESISTANCE
        if self._mask_leak_gap > 1e-6 and (
            self._breath is None
            or not self._breath.inspiring
            or self._breath.kind == "SPONT"
            or self._breath.depleted
        ):
            r_room = 2.0 / self._mask_leak_gap
            return (r_circuit * r_room) / (r_circuit + r_room)
        return r_circuit

    def _mandatory_period(self) -> float:
        if self._in_step:
            return self._step_mand_period
        rr = self._bag[0] if self._source == "bag" else self.settings.rr
        return 60.0 / rr if rr > 0.0 else math.inf

    def _synchronized(self) -> bool:
        """Whether mandatory breaths synchronize with patient efforts in a trigger window."""
        return (
            (
                self._source == "vent"
                and self.settings.mode.startswith("SIMV")
                and self._mandatory_type() is not None
            )
            or (self._source == "bag" and self._mandatory_type() == "MANUAL")
        )

    def _sync_window_start(self) -> float:
        """Start of the trigger window on the compensated mandatory clock.

        The adult window spans the final 5 s, or all of expiration after a brief
        post-inspiratory exhalation guard when shorter. Time borrowed by an early
        breath remains outside the next window.
        """
        period = self._mandatory_period()
        t_insp = min(BAG_TI_MAX_S, period / 3.0) if self._source == "bag" else self.settings.t_insp
        exp_guard = min(0.35, max(0.0, 0.5 * (period - t_insp)))
        min_window = min(0.8 * period, t_insp + exp_guard)
        return max(min_window, period - TRIGGER_WINDOW_S)

    def _triggering(self) -> bool:
        if self._in_step:
            return self._step_triggering
        return (
            self._source == "spontaneous"
            or (self._source == "vent" and self.settings.mode in TRIGGERED)
            or (self._source == "bag" and self._mandatory_type() == "MANUAL")
        )

    def _pressure_cap(self, peep: float) -> float:
        """Pressure limit (Pmax or APL) above PEEP for volume-targeted and manual breaths."""
        if self._source == "vent":
            return self.settings.p_max - peep
        if self._source == "bag" or (self._breath is not None and self._breath.kind == "MANUAL"):
            return max(0.0, self._bag_p_max - peep)
        return math.inf

    def _vg_ceiling(self, peep: float) -> float:
        cap = max(0.0, self._pressure_cap(peep))
        # Preserve the full VG_MARGIN below Pmax when Pmax - PEEP >= 2*VG_MARGIN,
        # and taper smoothly toward 0 when headroom is tight rather than clamping to 0 (apnea).
        return min(cap, max(0.5 * cap, cap - VG_MARGIN))

    # --- Stepping ------------------------------------------------------------

    def _invalidate_caches(self, *, clear_cpr: bool = False, clear_sample: bool = False) -> None:
        self._has_current = False
        self._valve = None
        self._expiration = None
        self._driven_rohrer = None
        if clear_cpr:
            self._cpr_lin = None
            self._cpr_drive_cache = None
        if clear_sample:
            self._sample_cached = False

    def _shift_breath_reference(self, shift: float) -> None:
        self._bag_ref_volume += shift
        if self._breath is not None:
            self._breath.v_start += shift
            self._breath.v_max += shift
        self._invalidate_caches(clear_cpr=True, clear_sample=True)

    def absorb_lung_gas(self, volume_l: float, lung: RespiratoryMechanics) -> None:
        """Adjust lung and breath coordinates when gas is absorbed behind an obstructed airway."""
        if volume_l <= 0.0:
            return
        applied = lung.absorb_gas(volume_l)
        if applied > 0.0:
            self._shift_breath_reference(-applied)

    def step(self, dt: float, lung: RespiratoryMechanics, source: str | None, bag: tuple = (12.0, 0.5),
             collect_samples: bool = False, bag_p_max: float = math.inf,
             spontaneous_peep: float = 0.0, bellows_fraction: float = 1.0,
             reservoir_volume: float | None = None, volume_delivery: float = 1.0,
             effort_cap: float = 20.0, fresh_flow_l_s: float = 0.0,
             mask_leak_gap: float = 0.0, trigger_manual_breath: bool = False,
             o2_flush_l_s: float = 0.0,
             cpr_active: bool = False,
             cpr_rate: float = COMPRESSION_RATE,
             cpr_depth_cm: float = COMPRESSION_DEPTH_CM,
             cpr_recoil: float = COMPRESSION_RECOIL,
             record_flow_deltas: bool = True) -> None:
        """Advance dt seconds.

        source is "vent", "bag", "spontaneous" (breathing through the circuit),
        or None when the airway is disconnected and the machine measures nothing.
        """
        if isinstance(bag_p_max, bool) or (bag_p_max != self._bag_p_max and bag_p_max != math.inf):
            bag_p_max = finite_number("bag_p_max", bag_p_max)
            if bag_p_max < 0.0:
                raise ValueError("bag_p_max must be nonnegative")
        if not math.isfinite(dt) or dt <= 0.0:
            return
        dt = min(dt, MAX_STEP_DT_S)
        self.samples.clear()
        self.flow_deltas.clear()
        self.muscle_pressure_area = 0.0
        self.capped_muscle_pressure_area = 0.0
        self.alveolar_pressure_area = 0.0
        self._effort_cap = clamp_finite(float(effort_cap), 0.0, MAX_EFFORT_CAP_CMH2O, 20.0)
        self._collect_samples = collect_samples
        self._record_flow_deltas = record_flow_deltas
        device_sig = (
            lung.tube_k2_insp,
            lung.tube_k2_exp,
            lung.glottic_exp_resistance,
            lung.collapse_resistance,
        )
        if device_sig != self._last_device_sig:
            self._last_device_sig = device_sig
            self._invalidate_caches()
        new_cpr = bool(cpr_active)
        if new_cpr or self._cpr_active:
            new_cpr_rate = clamp_finite(cpr_rate, 0.0, 300.0, COMPRESSION_RATE)
            new_cpr_depth = clamp_finite(cpr_depth_cm, 0.0, 12.0, COMPRESSION_DEPTH_CM)
            new_cpr_recoil = clamp_finite(cpr_recoil, 0.0, 1.0, COMPRESSION_RECOIL)
            cpr_params_changed = (
                new_cpr_rate != self._cpr_rate
                or new_cpr_depth != self._cpr_depth_cm
                or new_cpr_recoil != self._cpr_recoil
            )
            if new_cpr != self._cpr_active or cpr_params_changed:
                if new_cpr != self._cpr_active:
                    if new_cpr:
                        self._cpr_clock = 0.0
                    self._cpr_elapsed = 0.0
                self._cpr_active = new_cpr
                self._cpr_rate = new_cpr_rate
                self._cpr_depth_cm = new_cpr_depth
                self._cpr_recoil = new_cpr_recoil
                self._invalidate_caches(clear_cpr=True)
        bag_rr = clamp_finite(bag[0], 0.0, 120.0, 0.0)
        bag_vt = clamp_finite(bag[1], 0.0, 3.0, 0.0)
        self._bag = (bag_rr, bag_vt)
        prev_bag_p_max = self._bag_p_max
        if source in ("bag", "spontaneous") and bag_p_max != prev_bag_p_max:
            self._invalidate_caches()
            if (
                source == "bag"
                and prev_bag_p_max < MIN_DELIVERABLE_PRESSURE_CMH2O
                and bag_p_max >= MIN_DELIVERABLE_PRESSURE_CMH2O
                and not self.inspiring
            ):
                period = self._mandatory_period()
                if math.isfinite(period):
                    self._since_mandatory = max(self._since_mandatory, period)
            if bag_p_max < MIN_DELIVERABLE_PRESSURE_CMH2O:
                self.pressure_limited = False
        self._bag_p_max = bag_p_max
        self._spontaneous_peep = clamp_finite(spontaneous_peep, 0.0, 100.0, 0.0)
        self._volume_delivery = clamp_finite(volume_delivery, 0.0, 1.0, 1.0)
        new_fresh = clamp_finite(float(fresh_flow_l_s), 0.0, MAX_FLOW_L_S, 0.0)
        raw_flush = clamp_finite(float(o2_flush_l_s), 0.0, MAX_FLOW_L_S, 0.0)
        new_flush = raw_flush if raw_flush > 1e-9 else 0.0
        new_gap = clamp_finite(mask_leak_gap, 0.0, 1.0, 0.0)
        new_bellows = clamp_finite(bellows_fraction, 0.0, 1.0, 1.0)
        if reservoir_volume is not None:
            avail_vol = (
                math.inf
                if reservoir_volume == math.inf
                else (clamp(float(reservoir_volume), 0.0, 1e6) if math.isfinite(reservoir_volume) else 0.0)
            )
        else:
            avail_vol = math.inf if new_bellows >= 1.0 - 1e-9 else 0.5 * new_bellows
        avail_changed = (
            math.isfinite(avail_vol) != math.isfinite(self._available_volume)
            or (math.isfinite(avail_vol) and abs(avail_vol - self._available_volume) > 1e-9)
        )
        bellows_or_flow_changed = (
            abs(new_bellows - self._bellows_fraction) > 1e-6
            or abs(new_fresh - self._fresh_flow_l_s) > 1e-9
            or abs(new_flush - self._o2_flush_l_s) > 1e-9
            or abs(new_gap - self._mask_leak_gap) > 1e-6
            or avail_changed
        )
        old_peep = self._peep() if (bellows_or_flow_changed and self._has_current) else 0.0
        old_r_insp = (
            self._inspiratory_resistance(lung)
            if (bellows_or_flow_changed and self._has_current)
            else 0.0
        )
        old_flush = self._o2_flush_l_s
        old_gap = self._mask_leak_gap
        if bellows_or_flow_changed:
            self._bellows_fraction = new_bellows
            self._available_volume = avail_vol
            self._fresh_flow_l_s = new_fresh
            self._o2_flush_l_s = new_flush
            self._mask_leak_gap = new_gap
        if source == "vent":
            if new_bellows <= 0.05 and avail_vol < 1.5:
                self._peep_collapsed = True
            elif (
                avail_vol >= 1.5
                or (new_bellows >= 0.95 and new_fresh > 0.0)
                or (new_bellows > 0.10 and new_fresh >= 0.006)
            ):
                self._peep_collapsed = False
        if bellows_or_flow_changed and self._has_current and (
            abs(new_flush - old_flush) > 1e-9
            or abs(new_gap - old_gap) > 1e-6
            or self._peep() != old_peep
            or self._inspiratory_resistance(lung) != old_r_insp
        ):
            self._invalidate_caches()
        if source != self._source:
            self._switch(source, lung)
        elif source is None and not self.is_on:
            self._backup = False
            self._since_breath = 0.0
        elif source == "spontaneous" and not self.manual_breath_active and (
            abs(self._spontaneous_peep - (self._baseline or 0.0)) > 1e-6
            or abs(lung._transmitted_peep(self._spontaneous_peep) - (self._eff_baseline or 0.0)) > 1e-6
        ):
            self._rebase(lung, self._spontaneous_peep)
            self.monitors.peep = self._spontaneous_peep
        if self._source == "vent" and self.settings.mode != self._mode:
            if MANDATORY.get(self.settings.mode) == "VG" and (self._mode is None or MANDATORY.get(self._mode) != "VG"):
                self._vg_pressure = None
            self._reset_mode_monitors(self._mode)
            self._backup = False
            self._since_breath = 0.0
            period = self._mandatory_period()
            if (
                self._mandatory_type() is not None
                and math.isfinite(period)
                and (self.inspiring or lung.volume > 0.05)
            ):
                # Wait for passive exhalation to finish instead of stacking a full
                # mandatory stroke onto an unexhaled breath after PSV -> VCV switch.
                self._since_mandatory = max(0.0, min(self._since_mandatory, period - 1.5))
            else:
                self._since_mandatory = max(0.0, self._since_mandatory)
            self._mode = self.settings.mode
        elif self._source in ("vent", "bag") and self._since_mandatory < 0.0:
            period = self._mandatory_period()
            if math.isfinite(period):
                self._since_mandatory = max(-period, self._since_mandatory)
        self._set_lung_mandatory_flags(lung)
        lung.effort.start(lung, self._series_resistance())
        if not self.inspiring:
            self._sync_expiratory_baseline(lung)
        if (
            trigger_manual_breath
            and self._source == "spontaneous"
            and self._bag_p_max >= MIN_DELIVERABLE_PRESSURE_CMH2O
            and self._bag[1] * 1000.0 >= MIN_DELIVERABLE_TV_ML
            and not self.manual_breath_active
        ):
            self._start(lung, "MANUAL", True)
        self._in_step = True
        self._refresh_step_cache(lung)
        try:
            remaining = dt
            while remaining > 1e-12:
                remaining -= self._advance(remaining, lung)
            self._update_rates(lung)
            self._sample(lung)
        finally:
            self._in_step = False
        if (
            self._source is not None
            and not self.inspiring
            and not self.breath_inspiring
            and lung.effort.pmus() == (0.0, 0.0)
            and abs(self.flow) < 0.05
            and abs(lung.elastic_pressure) < 0.05
        ):
            lung.note_end_expiration(self._eff_baseline or 0.0, settled=True)

    def _switch(self, source, lung) -> None:
        prev_source = self._source
        preserve_psv_backup = (
            self.is_on
            and self.settings.mode == "PSV"
            and (
                (source is None and prev_source == "vent")
                or (source == "vent" and prev_source is None)
            )
        )
        prev_backup = self._backup
        prev_since_breath = self._since_breath
        self._source = source
        self._mode = self.settings.mode if source == "vent" else None
        self._vg_pressure = None
        self._backup = prev_backup if preserve_psv_backup else False
        self._peep_collapsed = (
            source == "vent"
            and self._bellows_fraction <= 0.05
            and self._available_volume < 1.5
        )
        self._breath = None
        self._has_current = False
        self._sample_cached = False
        self._measured = None
        self._since_measured = 0.0
        self._recent.clear()
        self._recent_totals = (0.0, 0.0, 0.0, 0.0, 0.0)
        self._recent_supported_count = 0
        self._recent_room.clear()
        self._recent_room_total = 0.0
        self._mandatory_paw_peak = 0.0
        self._mandatory_peak_age_s = math.inf
        self._spont_paw_peak = 0.0
        self._spont_peak_age_s = math.inf
        self._attempted_breath = False
        self._manual_settled = False
        self._recent_provisional = False
        self.monitors = VentMonitors()
        peep_cfg = self._configured_peep()
        self.monitors.peep = peep_cfg
        if source is not None:
            self.monitors.paw_peak = peep_cfg
            self.monitors.paw_mean = peep_cfg
            self.monitors.paw_mean_recent = peep_cfg
        self.pressure_limited = False
        self._since_breath = prev_since_breath if preserve_psv_backup else 0.0
        self._since_exhalation = 0.0
        self._valve_knot_t = -1.0
        self._invalidate_caches(clear_cpr=True, clear_sample=True)
        lung._exp_trough_vol = None
        self._rebase(lung, peep_cfg)
        self.paw = peep_cfg if source is not None else 0.0
        self._paw_end = self.paw
        self._flow_end = 0.0
        self.flow = 0.0
        self.volume = (
            lung.volume + lung.compliance * (self._eff_baseline or 0.0) + lung.volume_offset
            if source is not None
            else 0.0
        )
        self._bag_ref_volume = lung.volume
        mandatory = self._mandatory_type()
        self._set_lung_mandatory_flags(lung)
        if mandatory is not None:
            if prev_source in ("bag", "vent") and lung.volume > 0.15:
                # Let an in-progress mandatory/bag breath finish exhaling before
                # delivering the next mandatory stroke (prevents breath stacking).
                period = self._mandatory_period()
                self._since_mandatory = max(0.0, period - 1.5) if math.isfinite(period) else 0.0
                self.inspiring = False
                self._armed = False
            else:
                self._start(lung, mandatory, True)
        else:
            self.inspiring = False
            self._armed = False

    def _compute_mandatory_type(self):
        if self._source == "bag":
            return (
                "MANUAL"
                if (
                    self._bag[0] >= MIN_DELIVERABLE_RR
                    and self._bag[1] * 1000.0 >= MIN_DELIVERABLE_TV_ML
                    and self._bag_p_max >= MIN_DELIVERABLE_PRESSURE_CMH2O
                )
                else None
            )
        if self._source != "vent" or self.settings.rr < MIN_DELIVERABLE_RR:
            return None
        if self.settings.mode == "PSV":
            return "PC" if (self._backup and self.settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O) else None
        kind = MANDATORY.get(self.settings.mode)
        if kind in ("VC", "VG") and self.settings.tv < MIN_DELIVERABLE_TV_ML:
            return None
        if kind == "PC" and self.settings.p_insp < MIN_DELIVERABLE_PRESSURE_CMH2O:
            return None
        return kind

    def _mandatory_type(self):
        if self._in_step:
            return self._step_mand_type
        return self._compute_mandatory_type()

    def _set_lung_mandatory_flags(self, lung) -> None:
        has_mandatory = self._mandatory_type() is not None
        lung._mandatory_ventilating = has_mandatory
        lung._ventilator_managed = self._source is not None
        if not has_mandatory:
            lung._time_triggered_fraction = 0.0
        elif self._recent_totals[0] > 0.0:
            lung._time_triggered_fraction = clamp01(self.mandatory_share / 0.35)
        else:
            period = self._mandatory_period()
            mand_rr = 60.0 / period if math.isfinite(period) and period > 0.0 else 0.0
            share = mand_rr / (mand_rr + max(1e-6, lung.effort.rr)) if mand_rr > 0.0 else 0.0
            lung._time_triggered_fraction = clamp01(share / 0.35)

    @staticmethod
    def _effective_peep(lung: RespiratoryMechanics, peep: float) -> float:
        aeration = lung.aeration
        if aeration is None or peep == 0.0:
            return peep
        pt = aeration.pressure_transmission
        return peep * (0.0 if pt <= 0.0 else (1.0 if pt >= 1.0 else pt))

    def _rebase(self, lung: RespiratoryMechanics, peep: float) -> None:
        """Keep absolute lung volume continuous when the set PEEP changes."""
        eff_peep = self._effective_peep(lung, peep)
        prev_lung = self._lung
        if peep == self._baseline and eff_peep == self._eff_baseline and prev_lung is lung:
            if lung.peep != eff_peep:
                lung.peep = eff_peep
            return
        if prev_lung is not None and prev_lung is not lung:
            prev_eff: float | None = lung.peep
            self._bag_ref_volume = lung.volume
            self._cpr_lin = None
        else:
            prev_eff = self._eff_baseline
        if prev_eff is not None and eff_peep != prev_eff:
            shift = -lung.compliance * (eff_peep - prev_eff)
            lung.volume += shift
            self._bag_ref_volume += shift
            if lung._exp_trough_vol is not None:
                lung._exp_trough_vol += shift
            lung.effort.shift_peep_reference(shift)
            self._invalidate_caches(clear_cpr=True, clear_sample=True)
        elif prev_eff is None:
            if lung.aeration is not None:
                lung.volume -= lung.compliance * eff_peep
            self._bag_ref_volume = lung.volume
        self._lung = lung
        prev_baseline = self._baseline
        self._baseline = peep
        self._eff_baseline = eff_peep
        if self._in_step:
            self._step_peep = peep
            self._step_valve_k = PEEP_VALVE * (peep if peep < PEEP_VALVE_FULL else PEEP_VALVE_FULL) / PEEP_VALVE_FULL
        lung.peep = eff_peep
        if self._source is not None and (prev_baseline is None or abs(peep - prev_baseline) > 1e-9):
            self.monitors.peep = peep
            if not self.inspiring:
                self._paw_end = peep
                if not self._recent and (not self._attempted_breath or self._since_breath >= APNEA_S - 1e-9):
                    self.monitors.paw_peak = peep
                    self.monitors.paw_mean = peep
                    self.monitors.paw_mean_recent = peep

    def _sync_expiratory_baseline(self, lung: RespiratoryMechanics) -> None:
        peep = self._configured_peep()
        eff_peep = self._effective_peep(lung, peep)
        if peep != self._baseline or eff_peep != self._eff_baseline or self._lung is not lung:
            self._rebase(lung, peep)
        elif lung.peep != eff_peep:
            lung.peep = eff_peep
        if not self._cpr_active and not self.breath_inspiring and lung.volume <= 1e-3 and lung.effort.pmus() == (0.0, 0.0):
            lung.note_end_expiration(self._eff_baseline or 0.0, settled=True)

    def _start(self, lung, kind: str, mandatory: bool) -> None:
        previous = self._breath
        continuing = previous is not None
        self._begin_measurement(lung, kind, mandatory)
        # A mandatory stroke can join an ongoing spontaneous inflation. Its
        # volume target includes the gas already delivered in that same breath.
        measured = self._active_measurement
        inspired = measured.inspired
        retained = max(0.0, inspired - measured.expired)
        s = self.settings
        peep = self._peep()
        period = self._mandatory_period()
        if kind == "MANUAL":
            ti = (
                min(BAG_TI_MAX_S, period / 3.0)
                if self._source == "bag" and math.isfinite(period)
                else BAG_TI_MAX_S
            )
        elif s.mode in MANDATORY and not s.mode.startswith("SIMV"):
            ti = period * s.ie_ratio / (1.0 + s.ie_ratio)
        else:
            ti = min(s.t_insp, 0.8 * period)
        flow_end, target, vg_test, clipped = ti, 0.0, False, False
        if kind == "VG" and self._vg_pressure is None:
            kind, vg_test = "VC", True
        if kind == "VC":
            pause = max(s.pause, 10.0) if vg_test else s.pause
            goal = s.tv / 1000.0
            target = max(0.0, goal - retained)
            if retained > 0.0:
                ti *= target / goal if goal > 0.0 else 0.0
            flow_end = ti * (1.0 - min(max(pause, 0.0), 60.0) / 100.0)
        elif kind == "MANUAL":
            goal = self._bag[1]
            target = max(0.0, goal - retained)
            if retained > 0.0:
                ti *= target / goal if goal > 0.0 else 0.0
            flow_end = ti
        elif kind == "PC":
            cap = max(0.0, self._pressure_cap(peep))
            clipped = s.p_insp > cap + 1e-6
            target = min(s.p_insp, cap)
        elif kind == "VG":
            if s.tv <= 0.0:
                target, ti, flow_end = 0.0, 0.0, 0.0
            else:
                assert self._vg_pressure is not None  # A VC test breath sets it first.
                # A Pmax or PEEP edit during expiration must constrain the very
                # next stroke, before the next volume-feedback update.
                self._vg_pressure = min(max(self._vg_pressure, VG_MIN), self._vg_ceiling(peep))
                target = self._vg_pressure
        elif kind == "PS":
            cap = max(0.0, self._pressure_cap(peep))
            clipped = s.p_support > cap + 1e-6
            target, ti = min(s.p_support, cap), SUPPORT_MAX_S
            flow_end = ti
        else:  # SPONT
            ti = flow_end = math.inf  # Unsupported inspiration ends only when flow reverses.
        v_start, v_max = lung.volume, lung.volume
        vg_retained = 0.0
        if kind == "VG":
            # Pressure adaptation uses the full inflation, including any volume
            # already inspired before the mandatory stroke joined.
            v_start -= retained
            v_max = max(v_max, v_start + inspired)
        elif vg_test:
            # Keep v_start at lung.volume so VC volume-limit checks compare stroke
            # delivery against remaining target; add retained volume at VG adaptation.
            vg_retained = retained
        p_start = 0.0
        if kind in ("PC", "VG") and previous is not None and previous.inspiring and previous.kind == "PS":
            # Continue the pressure already supplied to this inspiration.
            p_start = (previous.target if previous.t >= RISE_TIME else previous.p_start
                       + (previous.target - previous.p_start) * previous.t / RISE_TIME)
        self._breath = Breath(
            kind, mandatory, ti, flow_end, target, peep, v_start, clipped=clipped, vg_test=vg_test,
            v_max=v_max, p_start=p_start, depleted=self._bag_exhausted(lung),
            retained=vg_retained,
        )
        self.inspiring = True
        self._armed = False
        self._expiration = None
        self._driven_rohrer = None
        self._since_breath = 0.0
        if mandatory:
            if continuing and self._synchronized() and math.isfinite(period):
                # An early synchronized breath replaces the next scheduled one,
                # preserving the set RR across repeated triggers.
                self._since_mandatory = min(0.0, self._since_mandatory - period)
            else:
                self._since_mandatory = 0.0

    def _latch_paw_peak(self, peak: float, *, mandatory: bool) -> float:
        """Hold recent mandatory and spontaneous peaks symmetrically in mixed breathing."""
        period = self.mandatory_period_s
        hold_s = max(APNEA_S, 1.25 * period) if (period is not None and math.isfinite(period)) else APNEA_S
        if mandatory:
            self._mandatory_paw_peak = peak
            self._mandatory_peak_age_s = 0.0
            if self._spont_peak_age_s <= hold_s:
                return max(peak, self._spont_paw_peak)
            return peak
        self._spont_paw_peak = peak
        self._spont_peak_age_s = 0.0
        if period is not None and math.isfinite(period) and self._mandatory_peak_age_s <= hold_s:
            return max(peak, self._mandatory_paw_peak)
        return peak

    def _finish(
        self,
        lung,
        *,
        push_recent: bool = True,
        replace_last: bool = False,
        count_breath: bool = True,
        interrupted_by_spont: bool = False,
    ) -> bool:
        """Record the breath that ends as the next one starts; return True if exhaled volume reached MIN_EXPIRATION_L."""
        b = self._measured
        if self._source is None or b is None or b.t <= 0.0:
            return False
        self._attempted_breath = True
        m = self.monitors
        # During CPR, oscillatory back-and-forth flow inflates cumulative
        # expired sums; use net excursion from end of inspiration (human cadaver study in Orlob 2021).
        vte = max(0.0, b.net_insp_end - b.net_volume) if b.cpr_oscillating else b.expired
        if b.kind == "MANUAL" or (not b.cpr_oscillating and b.inspired < MIN_EXPIRATION_L):
            vte = min(vte, b.inspired)
        period = self.mandatory_period_s
        m.paw_peak = self._latch_paw_peak(b.paw_peak, mandatory=b.mandatory)
        m.paw_mean = b.area / b.t
        m.paw_peak = max(m.paw_peak, m.paw_mean)
        peep_end = max(0.0, self._peep() if b.cpr_oscillating else self._paw_end)
        if self._breath is None or not self._breath.inspiring:
            m.peep = peep_end
            m.auto_peep = max(0.0, lung.elastic_pressure)
        full_failed_mandatory = (
            b.mandatory
            and (
                b.inspired < MIN_EXPIRATION_L
                or (period is not None and math.isfinite(period) and b.t >= 0.8 * period)
            )
        )
        if vte >= MIN_EXPIRATION_L or full_failed_mandatory:
            m.tv_exp = vte * 1000.0
            in_cpap = self._source == "vent" and self.settings.mode == "CPAP"
            allows_mandatory = self._source != "vent" or MANDATORY.get(self.settings.mode) is not None
            if b.kind != "SPONT" and not in_cpap:
                driving = b.paw_peak - peep_end
                m.compliance_dyn = m.tv_exp / driving if driving > 0.5 and vte >= MIN_EXPIRATION_L else math.nan
            if b.mandatory and allows_mandatory:
                m.tv_exp_mandatory = vte * 1000.0
                m.tv_insp_mandatory = b.inspired * 1000.0
                m.mandatory_exp_interrupted = bool(interrupted_by_spont and not b.cpr_oscillating)
                m.auto_peep_mandatory = max(0.0, lung.elastic_pressure)
                m.paw_plat = b.plat if vte >= MIN_EXPIRATION_L else math.nan
        if vte < MIN_EXPIRATION_L:
            return False
        if b.kind == "SPONT":
            supported_vte = 0.0
        elif not b.mandatory:
            if b.support_area <= 1e-9:
                supported_vte = 0.0
            elif b.pmus_area > 0.0:
                total_drive = b.support_area + b.pmus_area
                supported_vte = vte * (clamp01(b.support_area / total_drive) if total_drive > 1e-9 else 1.0)
            else:
                supported_vte = vte
        else:
            supported_vte = vte if (b.support_area > 1e-9 or b.pmus_area <= 1e-9) else 0.0
        room_frac = (
            clamp01(b.room_inspired / b.inspired)
            if b.inspired > 1e-9 and b.room_inspired > 0.0
            else 0.0
        )
        supported_vte = min(supported_vte, vte * (1.0 - room_frac))
        mandatory_vte = vte if b.mandatory else 0.0
        unsupp_vte = max(0.0, vte - supported_vte)
        room_vte = min(unsupp_vte, vte * room_frac)
        if push_recent:
            entry = (b.t, vte, b.area, supported_vte, mandatory_vte)
            if replace_last and self._recent:
                self._recent[-1] = entry
                if self._recent_room:
                    self._recent_room[-1] = room_vte
                else:
                    self._recent_room.append(room_vte)
            else:
                self._recent.append(entry)
                self._recent_room.append(room_vte)
            window_s = max(RECENT_WINDOW_S, period) if period is not None and math.isfinite(period) else RECENT_WINDOW_S
            total_dur = sum(item[0] for item in self._recent)
            while len(self._recent) > RECENT_BREATHS and total_dur - self._recent[0][0] >= window_s - 1e-6:
                total_dur -= self._recent.popleft()[0]
                if self._recent_room:
                    self._recent_room.popleft()
            durations, volumes, areas, supported, mandatory = zip(*self._recent, strict=True)
            self._recent_totals = (
                sum(durations), sum(volumes), sum(areas), sum(supported), sum(mandatory),
            )
            self._recent_supported_count = sum(1 for item in self._recent if item[3] > 0.0 or item[4] > 0.0)
            self._recent_room_total = sum(self._recent_room)
        if count_breath:
            self.breath_count += 1
        return True

    def _begin_measurement(self, lung, kind: str, mandatory: bool) -> None:
        # A scheduled inflation before a spontaneous breath has exhaled belongs
        # to the same measured breath; controller timing stays separate.
        b = self._measured
        if b is not None and not b.mandatory and (b.inspiring or (b.expired < MIN_EXPIRATION_L and kind != "SPONT")):
            # Detection can precede the support trigger. Keep gas already
            # inspired in this breath when PS or a mandatory stroke takes over,
            # and resume inspiratory accounting if brief early exhalation started.
            b.kind, b.mandatory = kind, mandatory
            b.inspiring = True
            return
        had_prior = b is not None
        if self._manual_settled:
            counted = self._finish(
                lung, push_recent=True, replace_last=self._recent_provisional, count_breath=False,
            )
            self._manual_settled = False
            self._recent_provisional = False
        else:
            counted = self._finish(
                lung,
                interrupted_by_spont=(not mandatory and b is not None and b.mandatory and not b.inspiring),
            )
        if (
            not self.inspiring
            and (mandatory or not lung._mandatory_ventilating)
            and (b is None or b.expired >= MIN_EXPIRATION_L or lung.volume <= 1e-3)
        ):
            lung.note_end_expiration(self._eff_baseline or 0.0, cpr_active=self._cpr_active)
        self._bag_ref_volume = lung.volume
        self._measured = MeasuredBreath(kind, mandatory, v_start=lung.volume)
        if not had_prior or counted:
            self._since_measured = 0.0

    def _update_rates(self, lung=None) -> None:
        if lung is not None and not self.inspiring and not self.breath_inspiring:
            self.monitors.auto_peep = min(self.monitors.auto_peep, max(0.0, lung.elastic_pressure))
        total, volume, area, supported, _ = self._recent_totals
        current = self._measured
        if self._recent_provisional and self._recent and current is not None:
            total = max(total, total - self._recent[-1][0] + current.t)
            area = area - self._recent[-1][2] + current.area
        window_t, window_area = total, area
        if (
            current is not None
            and not self._recent_provisional
            and (not self._recent or current.t > self._recent[0][0])
        ):
            # A breath that outlasts the oldest one replaces it, so pauses lower the mean.
            oldest_t, _, oldest_area, _, _ = self._recent[0] if self._recent else (0.0, 0.0, 0.0, 0.0, 0.0)
            window_t += current.t - oldest_t
            window_area += current.area - oldest_area
        if window_t > 0.0:
            self.monitors.paw_mean_recent = window_area / window_t
        period = self.mandatory_period_s
        if period is not None and math.isfinite(period):
            apnea_timeout = max(APNEA_S, 1.25 * period)
        elif self._recent:
            recent_period = min(48.0, self._recent[-1][0])
            apnea_timeout = max(APNEA_S, 1.25 * recent_period)
        else:
            apnea_timeout = APNEA_S
        if not self._recent or self._since_measured >= apnea_timeout - 1e-9:
            self.monitors.rr_total = self.monitors.rr_supported = 0.0
            self.monitors.tv_exp = self.monitors.mv_exp = self.monitors.mv_supported = 0.0
            if self._since_measured >= apnea_timeout - 1e-9:
                if self._source is not None:
                    self._attempted_breath = True
                self._recent.clear()
                self._recent_totals = (0.0, 0.0, 0.0, 0.0, 0.0)
                self._recent_supported_count = 0
                self._recent_room.clear()
                self._recent_room_total = 0.0
                if (
                    self._measured is not None
                    and not self.inspiring
                    and not self._measured.inspiring
                    and (
                        self._manual_settled
                        or self._cpr_active
                        or self._measured.t >= 48.0
                    )
                ):
                    self._measured = None
                self._manual_settled = False
                self._recent_provisional = False
                baseline_paw = 0.0 if (self._bellows_fraction <= 0.05 or self._peep_collapsed) else self._configured_peep()
                if self._since_breath >= apnea_timeout - 1e-9:
                    self.monitors.paw_mean_recent = baseline_paw
                    self.monitors.paw_mean = baseline_paw
                    self.monitors.paw_peak = baseline_paw
                    self._mandatory_paw_peak = 0.0
                    self._mandatory_peak_age_s = math.inf
                    self._spont_paw_peak = 0.0
                    self._spont_peak_age_s = math.inf
                else:
                    self.monitors.paw_peak = max(self.monitors.paw_peak, baseline_paw)
                    self.monitors.paw_mean = max(self.monitors.paw_mean, baseline_paw)
                    self.monitors.paw_mean_recent = (
                        max(self.monitors.paw_mean, baseline_paw)
                        if self._attempted_breath
                        else max(self.monitors.paw_mean_recent, baseline_paw)
                    )
                self.monitors.paw_plat = math.nan
                self.monitors.compliance_dyn = math.nan
                self.monitors.tv_exp_mandatory = 0.0 if self._mandatory_type() is not None else math.nan
                self.monitors.tv_insp_mandatory = 0.0 if self._mandatory_type() is not None else math.nan
                self.monitors.mandatory_exp_interrupted = False
                self.monitors.auto_peep_mandatory = 0.0
            elif self._source is not None:
                baseline_paw = 0.0 if (self._bellows_fraction <= 0.05 or self._peep_collapsed) else self._configured_peep()
                self.monitors.paw_peak = max(self.monitors.paw_peak, baseline_paw)
                self.monitors.paw_mean = max(self.monitors.paw_mean, baseline_paw)
                self.monitors.paw_mean_recent = max(self.monitors.paw_mean_recent, baseline_paw)
            return
        # A breath that runs long, as in apnea, lowers the rate before it ends.
        span = total if self._recent_provisional else max(total, total - self._recent[0][0] + self._since_measured)
        self.monitors.rr_total = 60.0 * len(self._recent) / span
        self.monitors.rr_supported = 60.0 * self._recent_supported_count / span
        self.monitors.mv_exp = 60.0 * volume / span
        self.monitors.mv_supported = 60.0 * supported / span

    # --- Segments ------------------------------------------------------------

    def _compression_drive(self) -> tuple[float, float, float]:
        """Cached (pressure, slope, time_to_knot) for the current CPR clock and parameters."""
        c = self._cpr_drive_cache
        clk = self._cpr_clock
        rate = self._cpr_rate
        depth = self._cpr_depth_cm
        recoil = self._cpr_recoil
        if c is not None and c[0] == clk and c[1] == rate and c[2] == depth and c[3] == recoil:
            return c[4], c[5], c[6]
        cpr_p, cpr_slope, cpr_knot_dt = compression_pressure_drive(
            clk, rate=rate, depth_cm=depth, recoil=recoil,
        )
        self._cpr_drive_cache = (clk, rate, depth, recoil, cpr_p, cpr_slope, cpr_knot_dt)
        return cpr_p, cpr_slope, cpr_knot_dt

    def _cpr_terms(
        self, lung: RespiratoryMechanics, *, inspiring_positive: bool, pmus_stent: float = 0.0,
    ) -> tuple[tuple[float, float], float, float, float, float, tuple[int, float]]:
        """Return (cpr_pressure, elastance, recoil_offset, r_close, static_recoil, cpr_knot) during CPR."""
        cpr_p, cpr_slope, cpr_knot_dt = self._compression_drive()
        cpr_tol = max(1e-9, 1e-11 * self._cpr_elapsed)
        cpr_tick = math.floor((self._cpr_elapsed + cpr_tol) / lung.EXPIRATORY_INTERVAL)
        cpr_hk = max(0.0, min(cpr_knot_dt, (cpr_tick + 1) * lung.EXPIRATORY_INTERVAL - self._cpr_elapsed))
        cached = self._cpr_lin
        if (
            cached is not None
            and cached[0] == cpr_tick
            and cached[1] == inspiring_positive
            and abs(cached[2] - lung.compliance) <= 1e-12
        ):
            _, _, _, e_tan, p_el_off, r_close = cached
            p_el = e_tan * lung.volume + p_el_off
            if not inspiring_positive and pmus_stent > 0.0:
                e_base = 1.0 / lung.compliance
                aop = lung.aeration.closing_pressure if lung.aeration is not None else 5.0
                p_stent = self._peep() + max(0.0, lung.volume * e_base) + pmus_stent
                z = (aop - COMPRESSION_CLOSURE_OFFSET_CMH2O - p_stent) / COMPRESSION_CLOSURE_WIDTH_CMH2O
                r_close = COMPRESSION_AIRWAY_CLOSURE_R / (1.0 + math.exp(-clamp(z, -20.0, 20.0)))
            return (cpr_p, cpr_slope), e_tan, p_el_off, r_close, p_el, (cpr_tick, cpr_hk)
        e_base = 1.0 / lung.compliance
        if lung.volume < 0.0:
            x = -lung.volume
            e_sub = e_base / COMPRESSION_SUB_FRC_COMPLIANCE_FRAC
            knee = COMPRESSION_SUB_FRC_KNEE_L
            p_el = -e_base * x - (e_sub - e_base) * (x * x) / (x + knee)
            e_tan = e_base + (e_sub - e_base) * (x * x + 2.0 * x * knee) / ((x + knee) ** 2)
            p_el_off = p_el - e_tan * lung.volume
        else:
            p_el = lung.volume * e_base
            e_tan = e_base
            p_el_off = 0.0
        if inspiring_positive:
            r_close_cached = 0.0
            r_close = 0.0
        else:
            aop = lung.aeration.closing_pressure if lung.aeration is not None else 5.0
            p_stent_base = self._peep() + max(0.0, lung.volume * e_base)
            z_base = (aop - COMPRESSION_CLOSURE_OFFSET_CMH2O - p_stent_base) / COMPRESSION_CLOSURE_WIDTH_CMH2O
            r_close_cached = COMPRESSION_AIRWAY_CLOSURE_R / (1.0 + math.exp(-clamp(z_base, -20.0, 20.0)))
            if pmus_stent > 0.0:
                z = (aop - COMPRESSION_CLOSURE_OFFSET_CMH2O - (p_stent_base + pmus_stent)) / COMPRESSION_CLOSURE_WIDTH_CMH2O
                r_close = COMPRESSION_AIRWAY_CLOSURE_R / (1.0 + math.exp(-clamp(z, -20.0, 20.0)))
            else:
                r_close = r_close_cached
        self._cpr_lin = (cpr_tick, inspiring_positive, lung.compliance, e_tan, p_el_off, r_close_cached)
        return (cpr_p, cpr_slope), e_tan, p_el_off, r_close, p_el, (cpr_tick, cpr_hk)

    def _cpr_expiratory_segment(
        self,
        lung: RespiratoryMechanics,
        pmus,
        rs: float,
        starvation: float,
        exhausted: bool,
    ):
        """Build an exact expiratory/spontaneous segment coupled to active chest compressions."""
        b = self._breath
        cpr_p, e_tan, p_el_off, r_close, p_el, (cpr_tick, cpr_hk) = self._cpr_terms(
            lung, inspiring_positive=False, pmus_stent=max(0.0, pmus[0]),
        )
        recoil = p_el + lung.p2
        r_probe = lung.resistance + r_close
        free_flow = (pmus[0] - cpr_p[0] - recoil) / (r_probe + rs)
        free_slope = pmus[1] - cpr_p[1] + lung.p2 / max(1e-6, lung.viscoelastic_tau)
        eps_flow = max(1e-9, 2e-9 * abs(free_slope) / max(1.0, r_probe + rs))
        is_out = free_flow < -eps_flow or (abs(free_flow) <= eps_flow and free_slope < 0.0)
        if self._source is None:
            rs_eff = 0.0
        else:
            if self._source == "vent":
                target_rs = COMPRESSION_VALVE_EXP_OUT_R if is_out else COMPRESSION_VALVE_EXP_IN_R
            else:
                target_rs = COMPRESSION_BAG_OUT_R if is_out else COMPRESSION_BAG_IN_R
            rs_eff = max(rs, target_rs)
            if (
                (b is not None and b.inspiring and b.kind == "SPONT")
                or (self._measured is not None and self._measured.kind == "SPONT" and self._measured.inspiring)
                or (
                    exhausted
                    and (pmus[0] > recoil + 1e-9 or (pmus[0] >= recoil - 1e-9 and pmus[1] > 0.0))
                )
            ):
                rs_eff += starvation
        r_tube = self._driven_rohrer_resistance(
            lung, (0.0, 0.0), pmus, rs_eff,
            cpr_pressure=cpr_p, extra_resistance=r_close,
            static_recoil=p_el, elastance=e_tan,
            cpr_knot=(cpr_tick, cpr_hk, is_out),
        )
        if lung.expiratory_obstruction > 0.0:
            parameters = lung.expiration_parameters(
                (0.0, 0.0), pmus, rs_eff,
                extra_resistance=r_close, tube_resistance=r_tube,
                cpr_pressure=cpr_p[0], static_recoil=p_el,
            )
            return ExpiratorySegment(
                lung, (0.0, 0.0), pmus, rs_eff, parameters,
                elastance=e_tan, recoil_offset=p_el_off,
                cpr_pressure=cpr_p,
            )
        r_aw = (lung.expiratory_base_resistance if is_out else lung.resistance) + r_close + r_tube
        return lung.pressure_segment(
            (0.0, 0.0), pmus, rs_eff,
            elastance=e_tan, airway_resistance=r_aw,
            recoil_offset=p_el_off, cpr_pressure=cpr_p,
        )

    def _cpr_driven_segment(
        self,
        lung: RespiratoryMechanics,
        pressure,
        pmus,
        base_rs: float,
        *,
        manual: bool,
        cpr_p: tuple[float, float],
        e_tan: float,
        p_el_off: float,
        p_el: float,
        recoil: float,
        cpr_tick: int,
        cpr_hk: float,
    ):
        free_flow = (pressure[0] + pmus[0] - cpr_p[0] - recoil) / lung.resistance
        free_slope = pressure[1] + pmus[1] - cpr_p[1] + lung.p2 / max(1e-6, lung.viscoelastic_tau)
        eps_flow = max(1e-9, 2e-9 * abs(free_slope) / max(1.0, lung.resistance))
        is_out = free_flow < -eps_flow or (abs(free_flow) <= eps_flow and free_slope < 0.0)
        cpr_valve_r = (COMPRESSION_BAG_OUT_R if manual else COMPRESSION_VALVE_INSP_REV_R) if is_out else 0.0
        tot_rs = base_rs + cpr_valve_r
        r_tube = self._driven_rohrer_resistance(
            lung, pressure, pmus, tot_rs,
            cpr_pressure=cpr_p, static_recoil=p_el, elastance=e_tan,
            cpr_knot=(cpr_tick, cpr_hk, is_out),
        )
        if lung.expiratory_obstruction > 0.0:
            parameters = lung.expiration_parameters(
                pressure, pmus, tot_rs,
                tube_resistance=r_tube, cpr_pressure=cpr_p[0], static_recoil=p_el,
            )
            return ExpiratorySegment(
                lung, pressure, pmus, tot_rs, parameters,
                elastance=e_tan, recoil_offset=p_el_off,
                cpr_pressure=cpr_p,
            )
        r_aw = (lung.expiratory_base_resistance if is_out else lung.resistance) + r_tube
        return lung.pressure_segment(
            pressure, pmus, tot_rs,
            elastance=e_tan, airway_resistance=r_aw,
            recoil_offset=p_el_off, cpr_pressure=cpr_p,
        )

    _KNOT_HORIZON_S = 60.0

    @classmethod
    def _adaptive_knot(cls, clock: float, base: float) -> tuple[int, float, float]:
        """Adaptive dt-invariant knot (index, knot_start_s, next_knot_s), capped past _KNOT_HORIZON_S."""
        t = clock + 1e-12
        if t < 0.40:
            k = math.floor(t / base)
            t0 = k * base
            return k, t0, min(0.40, t0 + base)
        if t < 1.20:
            k2 = math.floor((t - 0.40) / 0.05)
            t0 = 0.40 + k2 * 0.05
            return 20 + k2, t0, min(1.20, t0 + 0.05)
        if t < cls._KNOT_HORIZON_S:
            k3 = math.floor((t - 1.20) / 0.10)
            t0 = 1.20 + k3 * 0.10
            return 36 + k3, t0, min(cls._KNOT_HORIZON_S, t0 + 0.10)
        return -1, cls._KNOT_HORIZON_S, math.inf

    @classmethod
    def _expiratory_knot(cls, since_exhalation: float, base: float) -> tuple[int, float]:
        """Adaptive dt-invariant knot index and next boundary time for obstructed expiration."""
        idx, _, next_t = cls._adaptive_knot(since_exhalation, base)
        return idx, next_t

    def _expiratory_clock(self, lung: RespiratoryMechanics) -> float:
        """Elapsed time (s) for adaptive expiratory knots, bounded per cycle when disconnected and breathing."""
        b = self._breath
        if b is not None and b.inspiring:
            return b.t
        if self._source is None:
            effort = lung.effort
            if math.isfinite(effort.period):
                return max(0.0, effort.clock - effort.ti)
            return self._since_exhalation
        return self._since_exhalation

    def _segment(
        self,
        lung,
        pmus,
        *,
        avail_vol: float | None = None,
        bag_exhausted: bool | None = None,
    ):
        b = self._breath
        rs = self._series_resistance()
        exhausted = self._bag_exhausted(lung) if bag_exhausted is None else bag_exhausted
        r_insp = self._inspiratory_resistance(lung, avail_vol=avail_vol, bag_exhausted=exhausted)
        starvation = r_insp - rs
        cpr = self._cpr_active
        if cpr:
            if b is None or not b.inspiring or b.kind == "SPONT":
                return self._cpr_expiratory_segment(lung, pmus, rs, starvation, exhausted)
            cpr_p, e_tan, p_el_off, _, p_el, (cpr_tick, cpr_hk) = self._cpr_terms(lung, inspiring_positive=True)
            recoil = p_el + lung.p2
            cpr0, cpr1 = cpr_p
        else:
            recoil = lung.elastic_pressure + lung.p2
            if b is None or not b.inspiring:
                if self._measured is not None and self._measured.kind == "SPONT" and self._measured.inspiring:
                    # An effort below the support trigger still draws gas through
                    # the inspiratory limb, then exhales through the PEEP valve.
                    return self._driven_segment(lung, (0.0, 0.0), pmus, r_insp)
                if exhausted and (
                    pmus[0] > recoil + 1e-9 or (pmus[0] >= recoil - 1e-9 and pmus[1] > 0.0)
                ):
                    return self._driven_segment(lung, (0.0, 0.0), pmus, r_insp)
                if lung.expiratory_obstruction > 0.0:
                    knot, _ = self._expiratory_knot(self._expiratory_clock(lung), lung.EXPIRATORY_INTERVAL)
                    if knot >= 0 and self._expiration is not None and self._expiration[0] == knot:
                        _, offset, valve, parameters = self._expiration
                    else:
                        self._valve = None
                        exp_core = lung._expiratory_core()
                        offset, valve, r_tube = self._expiratory_nonlinear_terms(
                            lung, pmus[0], exp_core=exp_core,
                        )
                        parameters = lung.expiration_parameters(
                            (offset, 0.0), pmus, rs + valve, tube_resistance=r_tube, _core=exp_core,
                        )
                        self._expiration = (knot, offset, valve, parameters) if knot >= 0 else None
                    return ExpiratorySegment(lung, (offset, 0.0), pmus, rs + valve, parameters)
                offset, valve, r_tube = self._expiratory_nonlinear_terms(lung, pmus[0])
                r_aw_exp: float | None = None
                if r_tube > 0.0 or lung.collapse_resistance > 0.0 or lung.glottic_exp_resistance > 0.0:
                    r_aw_exp = (lung.expiratory_base_resistance if pmus[0] < recoil else lung.resistance) + r_tube
                return lung.pressure_segment((offset, 0.0), pmus, rs + valve, airway_resistance=r_aw_exp)
            if b.kind == "SPONT":
                return self._driven_segment(lung, (0.0, 0.0), pmus, r_insp)
            cpr0 = cpr1 = 0.0
            cpr_p = (0.0, 0.0)
            e_tan = p_el_off = p_el = 0.0
            cpr_tick = 0
            cpr_hk = 0.0

        if b.kind == "MANUAL":
            cap = self._pressure_cap(b.peep)
            if not cpr and b.depleted and self._mask_leak_gap > 1e-6 and (
                pmus[0] > recoil + 1e-9 or (pmus[0] >= recoil - 1e-9 and pmus[1] > 0.0)
            ):
                return self._driven_segment(lung, (0.0, 0.0), pmus, r_insp)
            q_sine = (
                0.0
                if (b.depleted or b.delivered or b.target <= 1e-9 or b.ti <= 1e-12)
                else 0.5 * b.target * (math.pi / b.ti) * math.sin(math.pi * b.t / b.ti)
            )
            if not b.depleted and not b.limited:
                # A compliant reservoir bag cannot pull vacuum against a spontaneous patient;
                # let spontaneous demand draw freely at circuit baseline pressure whenever it exceeds the squeeze.
                spont_margin = pmus[0] - recoil - cpr0 - (lung.inspiratory_drop(q_sine) + r_insp * q_sine)
                if spont_margin > 1e-9 or (q_sine <= 1e-9 and spont_margin >= -1e-9 and pmus[1] > cpr1):
                    if cpr:
                        return self._cpr_driven_segment(
                            lung, (0.0, 0.0), pmus, r_insp, manual=True,
                            cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                            recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                        )
                    return self._driven_segment(lung, (0.0, 0.0), pmus, r_insp)
            if not cpr and not b.delivered and b.target > 1e-9 and lung.volume >= b.v_start + b.target - 1e-9:
                b.delivered = True
            if b.depleted or b.delivered or b.target <= 1e-9 or b.ti <= 1e-12:
                paw_hold = recoil + cpr0 - pmus[0]
                dpaw_hold = cpr1 - lung.p2 / lung.viscoelastic_tau - pmus[1]
                if (cpr or b.limited) and (paw_hold > cap + 1e-9 or (paw_hold >= cap - 1e-9 and dpaw_hold > 0.0)):
                    if cpr:
                        return self._cpr_driven_segment(
                            lung, (cap, 0.0), pmus, 0.0, manual=True,
                            cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                            recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                        )
                    return self._driven_segment(lung, (cap, 0.0), pmus, 0.0)
                b.limited = False
                if cpr:
                    return lung.flow_segment(0.0, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p)
                return lung.flow_segment(0.0, pmus)
            if b.limited:
                if lung.inspiratory_drop(q_sine) + recoil + cpr0 - pmus[0] < cap - 1e-3:
                    b.limited = False
                else:
                    if cpr:
                        return self._cpr_driven_segment(
                            lung, (cap, 0.0), pmus, 0.0, manual=True,
                            cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                            recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                        )
                    return self._driven_segment(lung, (cap, 0.0), pmus, 0.0)
            if cpr:
                return lung.sine_segment(
                    b.target, b.ti, b.t, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p,
                )
            return lung.sine_segment(b.target, b.ti, b.t, pmus)
        if b.kind == "VC":
            cap = self._pressure_cap(b.peep)
            q_flush = self._active_vent_flush()
            if q_flush > 0.0:
                b.o2_flush_active = True
                q_vc = (
                    0.0
                    if (b.depleted or b.delivered or b.t >= b.flow_end - 1e-12)
                    else (b.target / b.flow_end if b.flow_end > 1e-12 else 0.0)
                )
                q_tot = q_vc + q_flush
                if b.limited:
                    if lung.inspiratory_drop(q_tot) + recoil + cpr0 - pmus[0] < cap - 1e-3:
                        b.limited = False
                    else:
                        if cpr:
                            return self._cpr_driven_segment(
                                lung, (cap, 0.0), pmus, 0.0, manual=False,
                                cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                                recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                            )
                        return self._driven_segment(lung, (cap, 0.0), pmus, 0.0)
                if cpr:
                    return lung.flow_segment(q_tot, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p)
                return lung.flow_segment(q_tot, pmus)
            if not cpr and b.depleted and self._mask_leak_gap > 1e-6 and (
                pmus[0] > recoil + 1e-9 or (pmus[0] >= recoil - 1e-9 and pmus[1] > 0.0)
            ):
                return self._driven_segment(lung, (0.0, 0.0), pmus, r_insp)
            if not b.delivered and lung.volume >= b.v_start + b.target - 1e-9:
                b.delivered = True
            if b.depleted or b.delivered or b.t >= b.flow_end - 1e-12:
                paw_hold = recoil + cpr0 - pmus[0]
                dpaw_hold = cpr1 - lung.p2 / lung.viscoelastic_tau - pmus[1]
                if (cpr or b.limited) and (paw_hold > cap + 1e-9 or (paw_hold >= cap - 1e-9 and dpaw_hold > 0.0)):
                    if cpr:
                        return self._cpr_driven_segment(
                            lung, (cap, 0.0), pmus, 0.0, manual=False,
                            cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                            recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                        )
                    return self._driven_segment(lung, (cap, 0.0), pmus, 0.0)
                b.limited = False
                if cpr:
                    return lung.flow_segment(0.0, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p)
                return lung.flow_segment(0.0, pmus)
            q_set = b.target / b.flow_end if b.flow_end > 1e-12 else 0.0
            if b.limited:
                # Resume constant VCV flow once decompression drops Paw below Pmax
                # rather than over-inflating above the set flow rate.
                if lung.inspiratory_drop(q_set) + recoil + cpr0 - pmus[0] < cap - 1e-3:
                    b.limited = False
                else:
                    if cpr:
                        return self._cpr_driven_segment(
                            lung, (cap, 0.0), pmus, 0.0, manual=False,
                            cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                            recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                        )
                    return self._driven_segment(lung, (cap, 0.0), pmus, 0.0)
            if cpr:
                return lung.flow_segment(q_set, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p)
            return lung.flow_segment(q_set, pmus)
        q_flush = self._active_vent_flush()
        if q_flush > 0.0:
            b.o2_flush_active = True
            cap = self._pressure_cap(b.peep)
            if b.limited:
                if lung.inspiratory_drop(q_flush) + recoil + cpr0 - pmus[0] < cap - 1e-3:
                    b.limited = False
                else:
                    if cpr:
                        return self._cpr_driven_segment(
                            lung, (cap, 0.0), pmus, 0.0, manual=False,
                            cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                            recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                        )
                    return self._driven_segment(lung, (cap, 0.0), pmus, 0.0)
            if b.depleted and b.kind in ("PC", "VG"):
                if cpr:
                    return lung.flow_segment(q_flush, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p)
                return lung.flow_segment(q_flush, pmus)
            if b.t < RISE_TIME - 1e-12:
                slope = (b.target - b.p_start) / RISE_TIME
                p_seg = (b.p_start + slope * b.t, slope)
            else:
                p_seg = (b.target, 0.0)
            if cpr:
                seg = self._cpr_driven_segment(
                    lung, p_seg, pmus, starvation, manual=False,
                    cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                    recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                )
            else:
                seg = self._driven_segment(lung, p_seg, pmus, starvation)
            if seg.flow(0.0) <= q_flush + 1e-6:
                if cpr:
                    return lung.flow_segment(q_flush, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p)
                return lung.flow_segment(q_flush, pmus)
            return seg
        if b.depleted and b.kind in ("PC", "VG"):
            if not cpr and self._mask_leak_gap > 1e-6 and (
                pmus[0] > recoil + 1e-9 or (pmus[0] >= recoil - 1e-9 and pmus[1] > 0.0)
            ):
                return self._driven_segment(lung, (0.0, 0.0), pmus, r_insp)
            paw_hold = recoil + cpr0 - pmus[0]
            if cpr:
                dpaw_hold = cpr1 - lung.p2 / lung.viscoelastic_tau - pmus[1]
                if paw_hold > b.target + 1e-9 or (paw_hold >= b.target - 1e-9 and dpaw_hold > 0.0):
                    return self._cpr_driven_segment(
                        lung, (b.target, 0.0), pmus, 0.0, manual=False,
                        cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                        recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
                    )
                b.limited = False
                return lung.flow_segment(0.0, pmus, elastance=e_tan, recoil_offset=p_el_off, cpr_pressure=cpr_p)
            if paw_hold > b.target:
                return self._driven_segment(lung, (b.target, 0.0), pmus, 0.0)
            return lung.flow_segment(0.0, pmus)
        if b.t < RISE_TIME - 1e-12:
            slope = (b.target - b.p_start) / RISE_TIME
            p_seg = (b.p_start + slope * b.t, slope)
        else:
            p_seg = (b.target, 0.0)
        if cpr:
            return self._cpr_driven_segment(
                lung, p_seg, pmus, starvation, manual=False,
                cpr_p=cpr_p, e_tan=e_tan, p_el_off=p_el_off, p_el=p_el,
                recoil=recoil, cpr_tick=cpr_tick, cpr_hk=cpr_hk,
            )
        return self._driven_segment(lung, p_seg, pmus, starvation)

    @classmethod
    def _driven_rohrer_knot(cls, clock: float) -> tuple[int, float, float]:
        """Physical dt-invariant knot (index, knot_start_s, next_knot_s) for pressure-driven Rohrer resistance."""
        return cls._adaptive_knot(clock, 0.02)

    def _driven_rohrer_resistance(
        self,
        lung,
        pressure,
        pmus,
        series_resistance: float,
        *,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
        extra_resistance: float = 0.0,
        static_recoil: float | None = None,
        elastance: float | None = None,
        cpr_knot: tuple[int, float, bool] | None = None,
    ) -> float:
        """Midpoint secant Rohrer device resistance (cmH2O/(L/s)) cached on fixed physical knots."""
        if lung.tube_k2_insp <= 0.0 and lung.tube_k2_exp <= 0.0:
            return 0.0
        b = self._breath
        insp = b is not None and b.inspiring
        if cpr_knot is not None:
            idx, hk, cpr_out = cpr_knot
            key: tuple[object, ...] = ("cpr", insp, cpr_out, idx)
        else:
            clock = b.t if (b is not None and b.inspiring) else self._since_exhalation
            idx, t0, t1 = self._driven_rohrer_knot(clock)
            key = (insp, idx)
            hk = max(0.0, t1 - max(t0, clock)) if math.isfinite(t1) else 0.0
        if idx >= 0 and self._driven_rohrer is not None and self._driven_rohrer[0] == key:
            return self._driven_rohrer[1]
        recoil = (lung.elastic_pressure if static_recoil is None else static_recoil) + lung.p2
        dp0 = pressure[0] + pmus[0] - cpr_pressure[0] - recoil
        dp_mid = dp0 + 0.5 * (pressure[1] + pmus[1] - cpr_pressure[1]) * hk
        e_eff = (1.0 / max(1e-3, lung.compliance)) if elastance is None else elastance
        if cpr_knot is not None:
            is_exp = cpr_knot[2]
            dp_mag = max(0.0, -dp_mid) if is_exp else max(0.0, dp_mid)
        else:
            is_exp = dp_mid < 0.0
            dp_mag = abs(dp_mid)
        if dp_mag <= 1e-9:
            r_tube = 0.0
        else:
            k2 = lung.tube_k2_exp if is_exp else lung.tube_k2_insp
            if k2 <= 0.0:
                r_tube = 0.0
            else:
                base_r = lung.expiratory_base_resistance if is_exp else lung.resistance
                r_tot = base_r + extra_resistance + series_resistance
                q0 = 2.0 * dp_mag / (r_tot + math.sqrt(r_tot * r_tot + 4.0 * k2 * dp_mag))
                lam = e_eff / max(0.5, r_tot + k2 * q0)
                dp_eff = max(0.0, dp_mag * math.exp(-0.5 * lam * hk))
                q_mid = (
                    2.0 * dp_eff / (r_tot + math.sqrt(r_tot * r_tot + 4.0 * k2 * dp_eff))
                    if dp_eff > 0.0
                    else 0.0
                )
                r_tube = k2 * q_mid
        self._driven_rohrer = (key, r_tube) if idx >= 0 else None
        return r_tube

    def _driven_segment(self, lung, pressure, pmus, series_resistance=0.0):
        r_tube = self._driven_rohrer_resistance(lung, pressure, pmus, series_resistance)
        if lung.expiratory_obstruction <= 0.0:
            if r_tube <= 0.0:
                return lung.pressure_segment(pressure, pmus, series_resistance)
            recoil = lung.elastic_pressure + lung.p2
            base_r = (
                lung.expiratory_base_resistance
                if (
                    (lung.collapse_resistance > 0.0 or lung.glottic_exp_resistance > 0.0)
                    and pressure[0] + pmus[0] < recoil
                )
                else lung.resistance
            )
            return lung.pressure_segment(pressure, pmus, series_resistance, airway_resistance=base_r + r_tube)
        # A relaxing patient can exhale during a mandatory pressure plateau.
        # Airway mechanics follow gas direction, including before triggering.
        b = self._breath
        insp = b is not None and b.inspiring
        exp_clock = self._expiratory_clock(lung)
        exp_idx, _ = self._expiratory_knot(exp_clock, lung.EXPIRATORY_INTERVAL)
        knot = ("drive", insp, exp_idx)
        if exp_idx >= 0 and self._expiration is not None and self._expiration[0] == knot:
            parameters = self._expiration[3]
        else:
            parameters = lung.expiration_parameters(
                pressure, pmus, series_resistance, tube_resistance=r_tube,
            )
            self._expiration = (knot, 0.0, 0.0, parameters) if exp_idx >= 0 else None
        return ExpiratorySegment(lung, pressure, pmus, series_resistance, parameters)

    def _valve_coefficient(self) -> float:
        if self._in_step:
            return self._step_valve_k
        return PEEP_VALVE * min(self._peep(), PEEP_VALVE_FULL) / PEEP_VALVE_FULL

    def _valve_knot_index(self) -> int:
        t = self._since_exhalation
        prev_t = self._valve_knot_t
        if t == prev_t:
            return self._valve_knot_idx
        knots = VALVE_KNOTS
        n_knots = len(knots)
        t_eps = t + 1e-12
        if t > prev_t and prev_t >= 0.0:
            idx = self._valve_knot_idx
            while idx < n_knots and knots[idx] <= t_eps:
                idx += 1
            self._valve_knot_t = t
            self._valve_knot_idx = idx
            return idx
        if t == 0.0:
            idx = 0
            while idx < n_knots and knots[idx] <= t_eps:
                idx += 1
            self._valve_knot_t = 0.0
            self._valve_knot_idx = idx
            return idx
        idx = bisect_right(knots, t_eps)
        self._valve_knot_t = t
        self._valve_knot_idx = idx
        return idx

    def _expiratory_nonlinear_terms(
        self,
        lung,
        pmus: float,
        *,
        exp_core: tuple[float, float, float, float] | None = None,
    ) -> tuple[float, float, float]:
        """Return (valve_offset, valve_resistance, tube_resistance) across VALVE_KNOTS."""
        k_v = self._step_valve_k if self._in_step else self._valve_coefficient()
        k_t = lung.tube_k2_exp
        k_tot = k_v + k_t
        if k_tot <= 0.0:
            return 0.0, 0.0, 0.0
        knot = self._valve_knot_index()
        knots = VALVE_KNOTS
        if knot >= len(knots):
            return 0.0, 0.0, 0.0
        v_cache = self._valve
        if v_cache is not None and v_cache[0] == knot:
            return v_cache[1], v_cache[2], v_cache[3]
        rs = self._step_rs if self._in_step else self._series_resistance()
        comp = lung.compliance
        recoil = lung.volume / comp + lung.p2 - pmus
        ceiling = math.inf
        if lung.bronchospasm != 0.0 or lung.chronic_obstruction != 0.0:
            if exp_core is not None:
                intrathoracic_r, ceiling_resistance, lung_recoil, collapse_offset = exp_core
                r = (intrathoracic_r if recoil > 0.0 else lung.resistance) + rs
                c_raw = (lung.peep + lung_recoil + collapse_offset) / ceiling_resistance
                ceiling = c_raw if c_raw > 0.0 else 0.0
            else:
                resistance, ceiling_resistance, _ = lung.expiration_parameters((0.0, 0.0), (pmus, 0.0), rs)
                r = resistance + rs
                c_raw = (
                    lung.peep + lung.volume / comp + lung.p2 + lung._expiratory_collapse_offset()
                ) / ceiling_resistance
                ceiling = c_raw if c_raw > 0.0 else 0.0
        else:
            r = (
                lung.resistance
                if (lung.collapse_resistance == 0.0 and lung.glottic_exp_resistance == 0.0)
                else lung.expiratory_base_resistance
            ) + rs
        if recoil > 0.0:
            q = 2.0 * recoil / (r + math.sqrt(r * r + 4.0 * k_tot * recoil))
            if q > ceiling:
                q = ceiling
        else:
            q = 0.0
        if k_t > 0.0 and q > 0.0:
            t_prev = knots[knot - 1] if knot > 0 else 0.0
            t_base = t_prev if t_prev >= self._since_exhalation else self._since_exhalation
            hk = knots[knot] - t_base
            if hk < 0.0:
                hk = 0.0
            c_eff = comp if comp > 1e-3 else 1e-3
            r_eff = r + k_tot * q
            if r_eff < 0.5:
                r_eff = 0.5
            lam = 1.0 / (c_eff * r_eff)
            recoil_mid = recoil * math.exp(-0.5 * lam * hk)
            q_mid = 2.0 * recoil_mid / (r + math.sqrt(r * r + 4.0 * k_tot * recoil_mid))
            if q_mid > ceiling:
                q_mid = ceiling
            r_tube = k_t * q_mid
        else:
            r_tube = 0.0
        offset = -k_v * q * q
        valve_r = 2.0 * k_v * q
        self._valve = (knot, offset, valve_r, r_tube)
        return offset, valve_r, r_tube

    def _boundary(self) -> float:
        """Time to the next scheduled change of segment."""
        b = self._breath
        if b is not None and b.inspiring:
            bt = b.t
            best: float | None = b.ti - bt if b.ti > bt + 1e-12 else None
            if b.kind == "VC" and not b.delivered and not b.depleted and b.flow_end > bt + 1e-12:
                dt = b.flow_end - bt
                best = dt if best is None or dt < best else best
            if b.kind in ("PC", "VG", "PS") and RISE_TIME > bt + 1e-12:
                dt = RISE_TIME - bt
                best = dt if best is None or dt < best else best
            if not b.mandatory and self._synchronized():
                end = bt + self._sync_window_start() - self._since_mandatory
                if end > bt + 1e-12:
                    dt = end - bt
                    best = dt if best is None or dt < best else best
            lung_b = self._lung
            if (
                lung_b is not None
                and (lung_b.tube_k2_insp > 0.0 or lung_b.tube_k2_exp > 0.0)
                and (
                    b.kind in ("PC", "VG", "PS", "SPONT", "MANUAL")
                    or (b.kind == "VC" and (b.limited or (b.depleted and self._mask_leak_gap > 1e-6)))
                )
            ):
                _, _, next_rohrer_t = self._driven_rohrer_knot(bt)
                if math.isfinite(next_rohrer_t):
                    dt = next_rohrer_t - bt
                    if dt > 1e-12:
                        best = dt if best is None or dt < best else best
            return 0.0 if best is None else best
        period = self._mandatory_period()
        mode = self.settings.mode
        best = math.inf
        if self._mandatory_type() is not None:
            dt = period - self._since_mandatory
            if dt > 1e-12:
                best = dt
            if self._synchronized():
                dt = self._sync_window_start() - self._since_mandatory
                if dt > 1e-12 and dt < best:
                    best = dt
        elif (
            (self._source == "vent" or (self._source is None and self.is_on))
            and mode == "PSV"
            and self.settings.rr >= MIN_DELIVERABLE_RR
            and self.settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
            and not self._backup
        ):
            dt = self.apnea_backup_s - self._since_breath
            if dt > 1e-12:
                best = dt
        if (
            self._breath is not None
            and self._triggering()
            and self._since_exhalation < 0.25 - 1e-12
        ):
            dt = 0.25 - self._since_exhalation
            if dt > 1e-12 and dt < best:
                best = dt
        if (
            self._lung is not None
            and (self._lung.tube_k2_insp > 0.0 or self._lung.tube_k2_exp > 0.0)
            and (
                (self._measured is not None and self._measured.kind == "SPONT" and self._measured.inspiring)
                or self._bag_exhausted(self._lung)
            )
        ):
            _, _, next_rohrer_t = self._driven_rohrer_knot(self._since_exhalation)
            if math.isfinite(next_rohrer_t):
                dt = next_rohrer_t - self._since_exhalation
                if dt > 1e-12 and dt < best:
                    best = dt
        if self._valve_coefficient() + (self._lung.tube_k2_exp if self._lung is not None else 0.0) > 0.0:
            knot = self._valve_knot_index()
            if knot < len(VALVE_KNOTS):
                dt = VALVE_KNOTS[knot] - self._since_exhalation
                if dt > 1e-12 and dt < best:
                    best = dt
        if (
            self._source == "spontaneous"
            and not self._manual_settled
            and self._measured is not None
            and self._measured.kind == "MANUAL"
            and not self._measured.inspiring
        ):
            for settle_t in (2.0, 4.0):
                dt = settle_t - self._since_exhalation
                if dt > 1e-12 and dt < best:
                    best = dt
        return best

    def _advance_passive_expiration(
        self, available: float, lung: RespiratoryMechanics, avail_vol: float,
    ) -> float:
        """Exact fast path for passive controlled expiration (no effort, CPR, obstruction, or triggers)."""
        effort = lung.effort
        peep = self._step_peep if self._in_step else (self._baseline or 0.0)
        peep_eff = self._eff_baseline or 0.0
        rs = self._step_rs if self._in_step else CIRCUIT_RESISTANCE
        mand_type = self._step_mand_type if self._in_step else self._compute_mandatory_type()
        boundary = math.inf
        if mand_type is not None:
            mand_period = self._step_mand_period if self._in_step else self._mandatory_period()
            dt_m = mand_period - self._since_mandatory
            if dt_m > 1e-12:
                boundary = dt_m
        k_v = self._step_valve_k if self._in_step else self._valve_coefficient()
        k_t = lung.tube_k2_exp
        k_tot = k_v + k_t
        knots = VALVE_KNOTS
        n_knots = len(knots)
        knot = n_knots
        if k_tot > 0.0:
            knot = self._valve_knot_index()
            if knot < n_knots:
                dt_v = knots[knot] - self._since_exhalation
                if dt_v > 1e-12 and dt_v < boundary:
                    boundary = dt_v
        h = available if available < boundary else boundary
        aeration = lung.aeration
        if aeration is not None:
            aer_rem = aeration.INTERVAL - aeration.elapsed
            if aer_rem < h:
                h = aer_rem
        t = h
        v0 = lung.volume
        p20 = lung.p2
        inv_e = lung.compliance
        e = 1.0 / inv_e
        recoil = v0 / inv_e + p20
        if k_tot <= 0.0 or knot >= n_knots:
            offset = valve = r_tube = 0.0
        else:
            v_cache = self._valve
            if v_cache is not None and v_cache[0] == knot:
                _, offset, valve, r_tube = v_cache
            else:
                offset, valve, r_tube = self._expiratory_nonlinear_terms(lung, 0.0)
        if r_tube > 0.0 or lung.collapse_resistance > 0.0 or lung.glottic_exp_resistance > 0.0:
            r_aw = (lung.expiratory_base_resistance if 0.0 < recoil else lung.resistance) + r_tube
        else:
            r_aw = lung.resistance
        rs_seg = rs + valve
        rt = r_aw + rs_seg
        tau = lung.viscoelastic_tau
        e2 = lung.viscoelastic_ratio * e
        a11, a12, a21, a22, s, w, spw, smw, half_inv_w = _viscoelastic_eigen(e, e2, rt, tau)
        pv = offset * inv_e
        y1 = v0 - pv
        y2 = p20
        z1 = a11 * y1 + a12 * y2
        z2 = a21 * y1 + a22 * y2
        az1 = a11 * z1 + a12 * z2
        gy1 = z1 - s * y1
        gy2 = z2 - s * y2
        gz1 = az1 - s * z1
        f0 = z1
        if t == 0.0:
            c = 1.0
            g = 0.0
            end_v = v0
            end_p2 = p20
            f1 = z1
        else:
            c, g = _viscoelastic_cg(t, s, w, spw, smw, half_inv_w)
            end_v = c * y1 + g * gy1 + pv
            end_p2 = c * y2 + g * gy2
            f1 = c * z1 + g * gz1
        if (
            avail_vol < math.inf
            and (f0 > 1e-9 or f1 > 1e-9)
            and (
                end_v >= self._bag_ref_volume + avail_vol - 1e-12
                or v0 >= self._bag_ref_volume + avail_vol - 1e-12
            )
        ):
            return -1.0
        dv = end_v - v0
        paw0 = offset - rs_seg * f0
        seg_paw_end = offset - rs_seg * f1
        p_area = offset * t
        seg_area = p_area if rs_seg == 0.0 else p_area - rs_seg * dv
        measured = self._measured
        positive_pressure_breath = measured is not None and measured.kind != "SPONT"
        raw_distending = (
            p_area - rt * dv
            if (positive_pressure_breath or peep_eff > 0.0 or aeration is not None)
            else 0.0
        )

        if t > 0.0:
            has_reversal = (f0 > 0.0 > f1) or (f0 < 0.0 < f1)
            if has_reversal:
                def _flow_at(u: float) -> float:
                    c_u, g_u = _viscoelastic_cg(u, s, w, spw, smw, half_inv_w)
                    return c_u * z1 + g_u * gz1

                t_rev = find_root(_flow_at, 0.0, t, f0, f1)
                c_r, g_r = _viscoelastic_cg(t_rev, s, w, spw, smw, half_inv_w)
                v_rev = c_r * y1 + g_r * gy1 + pv
                min_vol = v0 if v0 <= v_rev else v_rev
                if end_v < min_vol:
                    min_vol = end_v
                n_intervals = 2 if (1e-12 < t_rev < t - 1e-12) else 1
            else:
                t_rev = 0.0
                v_rev = end_v
                min_vol = v0 if v0 <= end_v else end_v
                n_intervals = 1
            trough = lung._exp_trough_vol
            if trough is None or min_vol < trough:
                lung._exp_trough_vol = min_vol
            if min_vol < effort._trough:
                effort._trough = min_vol
            collect_samples = self._collect_samples
            if collect_samples:
                vol_base = inv_e * peep_eff + lung.volume_offset
                samples_append = self.samples.append
                p0_peep = peep + offset
            for iv_idx in range(n_intervals):
                if n_intervals == 1:
                    start, end, vol_start, vol_end = 0.0, t, v0, end_v
                elif iv_idx == 0:
                    start, end, vol_start, vol_end = 0.0, t_rev, v0, v_rev
                else:
                    start, end, vol_start, vol_end = t_rev, t, v_rev, end_v
                if end <= start:
                    continue
                change = vol_end - vol_start
                if measured is not None:
                    measured.net_volume += change
                    if change >= 0.0:
                        measured.inspired += change
                        if self._mask_leak_gap > 1e-6:
                            measured.room_inspired += change * self._mask_leak_gap
                    else:
                        measured.expired -= change
                        measured.inspiring = False
                    if measured.kind == "SPONT" and measured.net_volume > measured.net_insp_end:
                        measured.net_insp_end = measured.net_volume
                span = end - start
                if collect_samples:
                    n = min(MAX_SAMPLE_SUBSTEPS, max(1, math.ceil(span / 0.01)))
                    step_dt = span / n
                    is_final = end == t
                    previous_volume = vol_start
                    if n == 1 and is_final:
                        p_val = peep + seg_paw_end
                        samples_append((
                            step_dt,
                            end_v - previous_volume,
                            MIN_CIRCUIT_PAW if p_val < MIN_CIRCUIT_PAW else p_val,
                            f1 * 60.0,
                            end_v + vol_base,
                        ))
                    elif w * step_dt >= 1e-4:
                        df = math.exp(spw * step_dt)
                        ds = math.exp(smw * step_dt)
                        fast = 1.0 if start == 0.0 else math.exp(spw * start)
                        slow = 1.0 if start == 0.0 else math.exp(smw * start)
                        for i in range(1, n + 1):
                            if i == n and is_final:
                                volume, flow, p_val = end_v, f1, peep + seg_paw_end
                            else:
                                if i == n:
                                    fast = math.exp(spw * end)
                                    slow = math.exp(smw * end)
                                else:
                                    fast *= df
                                    slow *= ds
                                c_i = 0.5 * (fast + slow)
                                g_i = (fast - slow) * half_inv_w
                                volume = c_i * y1 + g_i * gy1 + pv
                                flow = c_i * z1 + g_i * gz1
                                p_val = p0_peep - rs_seg * flow
                            samples_append((
                                step_dt,
                                volume - previous_volume,
                                MIN_CIRCUIT_PAW if p_val < MIN_CIRCUIT_PAW else p_val,
                                flow * 60.0,
                                volume + vol_base,
                            ))
                            previous_volume = volume
                    elif w * end < 1e-4:
                        d_decay = math.exp(s * step_dt)
                        decay = 1.0 if start == 0.0 else math.exp(s * start)
                        for i in range(1, n + 1):
                            if i == n and is_final:
                                volume, flow, p_val = end_v, f1, peep + seg_paw_end
                            else:
                                if i == n:
                                    u = end
                                    decay = math.exp(s * u)
                                else:
                                    u = start + step_dt * i
                                    decay *= d_decay
                                wu = w * u
                                wu2 = wu * wu
                                c_i = decay * (1.0 + 0.5 * wu2)
                                g_i = decay * u * (1.0 + wu2 / 6.0)
                                volume = c_i * y1 + g_i * gy1 + pv
                                flow = c_i * z1 + g_i * gz1
                                p_val = p0_peep - rs_seg * flow
                            samples_append((
                                step_dt,
                                volume - previous_volume,
                                MIN_CIRCUIT_PAW if p_val < MIN_CIRCUIT_PAW else p_val,
                                flow * 60.0,
                                volume + vol_base,
                            ))
                            previous_volume = volume
                    else:
                        for i in range(1, n + 1):
                            if i == n and is_final:
                                volume, flow, p_val = end_v, f1, peep + seg_paw_end
                            else:
                                u = end if i == n else start + step_dt * i
                                c_i, g_i = _viscoelastic_cg(u, s, w, spw, smw, half_inv_w)
                                volume = c_i * y1 + g_i * gy1 + pv
                                flow = c_i * z1 + g_i * gz1
                                p_val = p0_peep - rs_seg * flow
                            samples_append((
                                step_dt,
                                volume - previous_volume,
                                MIN_CIRCUIT_PAW if p_val < MIN_CIRCUIT_PAW else p_val,
                                flow * 60.0,
                                volume + vol_base,
                            ))
                            previous_volume = volume
                elif self._record_flow_deltas:
                    if (change > 0.02 or change < -0.02) and span > 0.08:
                        n_c = min(32, math.ceil(span / 0.08))
                        c_dt = span / n_c
                        prev_v = vol_start
                        is_final = end == t
                        fd_append = self.flow_deltas.append
                        for i in range(1, n_c + 1):
                            if i == n_c and is_final:
                                v_cur = end_v
                            else:
                                c_i, g_i = _viscoelastic_cg(start + i * c_dt, s, w, spw, smw, half_inv_w)
                                v_cur = c_i * y1 + g_i * gy1 + pv
                            fd_append((c_dt, v_cur - prev_v))
                            prev_v = v_cur
                    else:
                        self.flow_deltas.append((span, change))
            if measured is not None:
                if rs_seg == 0.0:
                    peak_paw = offset
                else:
                    peak_paw = paw0 if paw0 >= seg_paw_end else seg_paw_end
                    d0_val = -rs_seg * az1
                    if d0_val > 0.0:
                        az2 = a21 * z1 + a22 * z2
                        gaz1 = a11 * az1 + a12 * az2 - s * az1
                        d1_val = -rs_seg * (c * az1 + g * gaz1)
                        if d1_val < 0.0:
                            def _dpaw_at(u: float) -> float:
                                c_u, g_u = _viscoelastic_cg(u, s, w, spw, smw, half_inv_w)
                                return -rs_seg * (c_u * az1 + g_u * gaz1)

                            t_pk = find_root(_dpaw_at, 0.0, t, d0_val, d1_val)
                            c_p, g_p = _viscoelastic_cg(t_pk, s, w, spw, smw, half_inv_w)
                            paw_pk = offset - rs_seg * (c_p * z1 + g_p * gz1)
                            if paw_pk > peak_paw:
                                peak_paw = paw_pk
                cand_peak = peep + peak_paw
                if cand_peak > measured.paw_peak:
                    measured.paw_peak = cand_peak
                measured.area += seg_area + peep * t
                measured.t += t

        if self._in_step:
            transmission = self._step_aer_trans
            aer_recoil = self._step_aer_recoil
            aer_cw = self._step_aer_cw
        elif aeration is not None:
            pt_a = aeration.pressure_transmission
            transmission = 0.0 if pt_a <= 0.0 else (1.0 if pt_a >= 1.0 else pt_a)
            cw_a = aeration.effective_chest_wall_stiffness
            aer_recoil = aeration.effective_distending_recoil_scale
            aer_cw = cw_a if cw_a > 1.0 else 1.0
        else:
            transmission = 1.0
            aer_recoil = 1.0
            aer_cw = 1.0
        if positive_pressure_breath:
            alv_add = peep_eff * t + raw_distending * transmission
            if alv_add > 0.0:
                self.alveolar_pressure_area += alv_add
        else:
            peep_w = 0.0 if peep_eff <= 0.0 else (1.0 if peep_eff >= 2.0 else peep_eff * 0.5)
            spont_add = peep_eff * t + peep_w * raw_distending
            if spont_add > 0.0:
                self.alveolar_pressure_area += spont_add

        lung.volume = end_v
        lung.p2 = end_p2
        raw_paw_end = peep + seg_paw_end
        self._paw_end = MIN_CIRCUIT_PAW if raw_paw_end < MIN_CIRCUIT_PAW else raw_paw_end
        self._flow_end = f1
        muscle = effort.muscle
        if muscle.load != 0.0 or muscle.fast_fatigue != 0.0 or muscle.slow_fatigue != 0.0:
            muscle.step(t, 0.0, load_scale=effort._load_scale)
        effort.clock += t
        self._since_mandatory += t
        self._since_breath += t
        self._since_measured += t
        self._since_exhalation += t
        self._mandatory_peak_age_s += t
        self._spont_peak_age_s += t
        changed = t >= boundary - 1e-12
        self._has_current = not changed
        if changed:
            self._expiration = None
            self._driven_rohrer = None
            self._cpr_lin = None

        aeration_ticked = False
        pt_changed = False
        if aeration is not None:
            will_tick = aeration.elapsed + t >= aeration.INTERVAL - 1e-12
            if will_tick:
                comp_before = lung.compliance
                tau_before = lung.viscoelastic_tau
                voff_before = lung.volume_offset
                pt_before = aeration.pressure_transmission
                rv_before = aeration.relaxed_volume
                was_current = self._has_current
                had_lin = (
                    self._valve is not None
                    or self._expiration is not None
                    or self._driven_rohrer is not None
                    or self._cpr_lin is not None
                )
            peep_area = peep_eff * t
            distending = raw_distending * aer_recoil / aer_cw
            if positive_pressure_breath:
                distending *= transmission
            shift = lung.update_aeration(
                t, peep_area + distending, peep_eff, cpr_active=False,
            )
            if aeration.elapsed == 0.0:
                aeration_ticked = True
                if shift != 0.0:
                    self._bag_ref_volume += shift
                    b_ref = self._breath
                    if b_ref is not None:
                        b_ref.v_start += shift
                        b_ref.v_max += shift
                self._has_current = False
                self._valve = None
                self._expiration = None
                self._driven_rohrer = None
                self._cpr_lin = None
                self._cpr_drive_cache = None
                self._sample_cached = False
                if self._in_step:
                    self._refresh_aeration_step_cache(lung)
                if will_tick:
                    pt_changed = aeration.pressure_transmission != pt_before
                    if (
                        was_current
                        and not had_lin
                        and shift == 0.0
                        and lung.compliance == comp_before
                        and lung.viscoelastic_tau == tau_before
                        and lung.volume_offset == voff_before
                        and not pt_changed
                        and aeration.relaxed_volume == rv_before
                    ):
                        self._sample_cached = True
                else:
                    pt_changed = True
        if (aeration_ticked and pt_changed) or self._lung is not lung:
            self._sync_expiratory_baseline(lung)
        elif end_v <= 1e-3:
            lung.note_end_expiration(peep_eff, settled=True)
        return t

    def _advance(self, available: float, lung) -> float:
        self._sample_cached = False
        effort = lung.effort
        if not self.inspiring:
            if (
                self._in_step
                and self._source == "vent"
                and self._step_mand_type is not None
                and self._since_mandatory < self._step_mand_period - 1e-12
            ):
                pass
            elif self._due():
                self._set_lung_mandatory_flags(lung)
                self._start(lung, self._mandatory_type(), True)
        if (
            not self.inspiring
            and not self._cpr_active
            and self._source == "vent"
            and lung.bronchospasm == 0.0
            and lung.chronic_obstruction == 0.0
            and effort.amplitude == 0.0
            and effort.rr == 0.0
            and not effort._waiting
            and effort.period == math.inf
            and not self._triggering()
            and not (self._measured is not None and self._measured.inspiring)
        ):
            avail_exp = (
                self._available_volume + self._fresh_flow_l_s
                if self._fresh_flow_l_s > 0.0
                else self._available_volume
            )
            if avail_exp > 1e-6 and lung.volume - self._bag_ref_volume < avail_exp - 1e-9:
                t_fast = self._advance_passive_expiration(available, lung, avail_exp)
                if t_fast >= 0.0:
                    return t_fast
        b = self._active_breath if self.inspiring else None
        boundary, effort_break = self._boundary(), effort.time_to_break()
        h = min(available, effort_break, boundary)
        cpr_break = math.inf
        if self._cpr_active:
            _, _, cpr_knot_dt = self._compression_drive()
            cpr_interval = lung.EXPIRATORY_INTERVAL
            cpr_tol = max(1e-9, 1e-11 * self._cpr_elapsed)
            cpr_tick = math.floor((self._cpr_elapsed + cpr_tol) / cpr_interval)
            cpr_break = min(cpr_knot_dt, (cpr_tick + 1) * cpr_interval - self._cpr_elapsed)
            h = min(h, cpr_break)
        if lung.aeration is not None:
            h = min(h, lung.aeration.INTERVAL - lung.aeration.elapsed)
        if lung.expiratory_obstruction > 0.0 and (b is None or b.kind in ("PC", "VG", "PS", "SPONT")
                                      or (b.kind in ("VC", "MANUAL") and b.limited)):
            if not (self._source is None and math.isfinite(effort.period) and effort.clock < effort.ti - 1e-12):
                exp_clock = self._expiratory_clock(lung)
                _, next_knot_t = self._expiratory_knot(exp_clock, lung.EXPIRATORY_INTERVAL)
                if math.isfinite(next_knot_t):
                    h = min(h, next_knot_t - exp_clock)
        pmus = effort.pmus()
        # A fresh spontaneous effort discards any already-exhaled sub-threshold
        # unassisted breath so obstructed shallow efforts never merge into one VTe.
        if (
            self._source is not None
            and not self.inspiring
            and effort.clock <= 1e-9
            and pmus[1] > 0.0
            and self._measured is not None
            and not self._measured.inspiring
            and not self._measured.mandatory
            and 1e-6 < self._measured.expired < MIN_EXPIRATION_L
        ):
            self._measured = None
        avail_vol = self._effective_available_volume()
        avail_finite = math.isfinite(avail_vol)
        bag_exhausted = (
            (avail_vol <= 1e-6 or max(0.0, lung.volume - self._bag_ref_volume) >= avail_vol - 1e-9)
            if avail_finite
            else False
        )
        segment = self._segment(lung, pmus, avail_vol=avail_vol, bag_exhausted=bag_exhausted)
        watch = self._watch(segment)
        if watch == "zero_flow" and self._cpr_active and self._has_inspiratory_effort(pmus, h):
            watch = None
        mandatory_exhaling = (
            self._measured is not None
            and self._measured.mandatory
            and not self._measured.inspiring
            and self._measured.expired < max(MIN_EXPIRATION_L, 0.75 * self._measured.inspired)
            and lung.volume > 0.10
        )
        observe = (
            self._source is not None
            and pmus[1] > 0.0
            and self._has_inspiratory_effort(pmus, h)
            and not mandatory_exhaling
            and (
                self._measured is None
                or (not self._measured.inspiring and self._measured.expired >= MIN_EXPIRATION_L)
            )
        )
        passive_inspiration = (not self.inspiring and self._measured is not None
                               and self._measured.kind == "SPONT" and self._measured.inspiring)
        onset = effort.onset_volume()
        can_deplete = (
            b is not None and b.inspiring and not b.depleted and avail_finite
        )
        can_passive_deplete = (
            not can_deplete
            and (b is None or not b.inspiring)
            and self._source is not None
            and avail_finite
            and not bag_exhausted
            and (segment.flow(0.0) > 1e-9 or segment.flow(h) > 1e-9)
        )
        # Analytical FlowSegment/PressureSegment searches for "limit" and
        # passive-lung depletion stay exact over full segment spans; keep
        # EVENT_STEP for cycle/zero_flow and active-effort/CPR trigger watches.
        if (
            observe
            or passive_inspiration
            or onset is not None
            or watch in ("cycle", "zero_flow")
            or (watch == "trigger" and (self._has_inspiratory_effort(pmus, h) or self._cpr_active))
            or ((can_deplete or can_passive_deplete) and pmus != (0.0, 0.0))
            or (b is not None and b.inspiring and b.kind == "MANUAL" and pmus != (0.0, 0.0))
        ):
            h = min(h, EVENT_STEP)
        t, event = (h, None) if watch is None else self._search(segment, h, watch)
        if isinstance(segment, ExpiratorySegment) and t > 1e-9:
            if segment.limited:
                m0 = segment.free_flow_margin(0.0)
                mt = segment.free_flow_margin(t)
                if m0 < 0.0 <= mt:
                    t_cross = find_root(segment.free_flow_margin, 0.0, t, m0, mt)
                    if t_cross > 1e-9 and (event is None or t_cross < t - 1e-12):
                        t, event = t_cross, "exp_phase"
            elif segment.exp_resistance > lung.resistance + 1e-9:
                f0_exp = segment.start[2]
                ft_exp = segment.flow(t)
                if f0_exp < -1e-9 and ft_exp >= 0.0:
                    t_cross = find_root(segment.flow, 0.0, t, f0_exp, ft_exp)
                    if t_cross > 1e-9 and (event is None or t_cross < t - 1e-12):
                        t, event = t_cross, "exp_phase"
        if (
            b is not None
            and b.inspiring
            and b.kind == "MANUAL"
            and b.limited
            and not b.depleted
            and not b.delivered
            and b.target > 1e-9
            and b.ti > 1e-12
            and not self._cpr_active
            and isinstance(segment, (PressureSegment, ExpiratorySegment))
            and t > 1e-9
        ):
            # Break at the exact root where declining half-sine bag flow drops below the
            # pressure-limited lung flow so clearing b.limited stays dt-invariant.
            half_pi_q = 0.5 * b.target * (math.pi / b.ti)
            omega = math.pi / b.ti
            bt0 = b.t

            def _manual_gap(u: float) -> float:
                return half_pi_q * math.sin(omega * (bt0 + u)) - segment.flow(u)

            def _manual_dgap(u: float) -> float:
                return half_pi_q * omega * math.cos(omega * (bt0 + u)) - segment.dflow(u)

            g0 = _manual_gap(0.0)
            gt = _manual_gap(t)
            lo_u = 0.0
            g_lo = g0
            dg0 = _manual_dgap(0.0)
            dgt = _manual_dgap(t)
            if dg0 > 0.0 > dgt:
                u_pk = find_root(_manual_dgap, 0.0, t, dg0, dgt)
                g_pk = _manual_gap(u_pk)
                if g_pk > g_lo:
                    lo_u, g_lo = u_pk, g_pk
            else:
                u_peak = 0.5 * b.ti - bt0
                if 0.0 < u_peak < t:
                    g_pk = _manual_gap(u_peak)
                    if g_pk > g_lo:
                        lo_u, g_lo = u_peak, g_pk
            if g_lo > 0.0 >= gt:
                t_unlimit = find_root(_manual_gap, lo_u, t, g_lo, gt)
                if t_unlimit > 1e-9 and (event is None or t_unlimit < t - 1e-12):
                    t, event = t_unlimit, "manual_unlimit"
        if (
            b is not None
            and b.inspiring
            and b.kind == "MANUAL"
            and not b.depleted
            and not b.limited
            and isinstance(segment, FlowSegment)
            and self._has_inspiratory_effort(pmus, t)
            and t > 1e-9
        ):
            r_insp_now = self._inspiratory_resistance(lung, avail_vol=avail_vol, bag_exhausted=bag_exhausted)
            g0 = segment.paw(0.0) + r_insp_now * segment.flow(0.0)
            gt = segment.paw(t) + r_insp_now * segment.flow(t)
            if g0 > 0.0 >= gt:
                t_draw = find_root(lambda u: segment.paw(u) + r_insp_now * segment.flow(u), 0.0, t, g0, gt)
                if t_draw > 1e-9 and (event is None or t_draw < t - 1e-12):
                    t, event = t_draw, "bag_draw"
        if (
            self._cpr_active
            and isinstance(segment, (PressureSegment, ExpiratorySegment))
            and t > 1e-9
        ):
            f0_cpr = segment.flow(0.0)
            ft_cpr = segment.flow(t)
            if (f0_cpr < -1e-9 and ft_cpr > 1e-9) or (f0_cpr > 1e-9 and ft_cpr < -1e-9):
                t_cross = find_root(segment.flow, 0.0, t, f0_cpr, ft_cpr)
                if t_cross > 1e-9 and (event is None or t_cross < t - 1e-12):
                    t, event = t_cross, "cpr_valve"
        if (
            b is not None
            and b.inspiring
            and b.kind == "VC"
            and not b.delivered
            and not b.depleted
            and (b.o2_flush_active or b.limited)
            and self._active_vent_flush() <= 0.0
            and t > 1e-9
        ):
            vol_t = self._volume_reached(segment, t, b.v_start + b.target, 1.0)
            if vol_t is not None and (event is None or vol_t < t - 1e-12):
                t, event = vol_t, "volume"
        if can_deplete:
            deplete_t = self._volume_reached(segment, t, self._bag_ref_volume + avail_vol, 1.0)
            if deplete_t is not None and (event is None or deplete_t < t - 1e-12):
                t, event = deplete_t, "deplete"
        elif can_passive_deplete:
            deplete_t = self._volume_reached(segment, t, self._bag_ref_volume + avail_vol, 1.0)
            if deplete_t is not None and deplete_t > 1e-12 and (event is None or deplete_t < t - 1e-12):
                t, event = deplete_t, "passive_deplete"
        if observe:
            measured_t, measured_event = self._search(segment, t, "measure")
            if measured_event is not None and (event is None or measured_t < t - 1e-12):
                t, event = measured_t, measured_event
        if passive_inspiration and not (self._cpr_active and self._has_inspiratory_effort(pmus, t)):
            exhaled_t, exhaled_event = self._search(segment, t, "zero_flow")
            if exhaled_event is not None and (event is None or exhaled_t < t - 1e-12):
                t, event = exhaled_t, "passive_exhale"
        if (
            self._source is not None
            and not self._attempted_breath
            and self._mask_leak_gap <= 1e-6
            and bag_exhausted
            and (pmus[0] > lung.elastic_pressure + lung.p2 + 1e-9)
            and segment.flow(0.0) < MEASURE_FLOW
        ):
            self._attempted_breath = True
        # Lung volume ends the patient's contraction, or releases a breath waiting for deflation.
        off_vol = effort.off_switch_volume()
        if off_vol is not None:
            reached = self._volume_reached(segment, t, off_vol, 1.0)
            if reached is not None and (event is None or reached < t - 1e-12):
                t, event = reached, "inflated"
        if onset is not None:
            reached = self._volume_reached(segment, t, onset, -1.0)
            if reached is not None and (event is None or reached < t - 1e-12):
                t, event = reached, "deflated"
        if b is not None and b.inspiring and b.kind == "PS":
            f_peak = max(b.peak_flow, segment.flow(0.0), segment.flow(t))
            if t > 0.0 and segment.dflow(0.0) > 0.0 > segment.dflow(t):
                f_peak = max(f_peak, segment.flow(find_root(segment.dflow, 0.0, t)))
            b.peak_flow = f_peak
        peep = self._peep()
        peep_eff = self._eff_baseline or 0.0
        aeration = lung.aeration
        transmission = (
            self._step_aer_trans
            if self._in_step
            else (clamp01(aeration.pressure_transmission) if aeration is not None else 1.0)
        )
        positive_pressure_breath = (
            self.manual_breath_active
            or (b is not None and b.inspiring and b.kind != "SPONT")
            or (self._measured is not None and self._measured.kind != "SPONT")
        )
        need_alveolar = positive_pressure_breath or peep_eff > 0.0
        # Compute end-of-segment values while t is cached in segment before _measure probes interior points.
        seg_area, raw_distending, end_v, end_p2, f0, f1, seg_paw_end, paw0, d0, d1 = (
            self._evaluate_segment_endpoints(
                segment,
                t,
                need_distending=need_alveolar or aeration is not None,
                need_measured=self._measured is not None,
            )
        )
        raw_paw_end = peep + seg_paw_end
        self._measure(
            segment, t, seg_area, peep,
            end_v=end_v, end_paw=seg_paw_end, f0=f0, f1=f1, paw0=paw0, d0=d0, d1=d1,
            avail_vol=avail_vol, bag_exhausted=bag_exhausted,
        )
        p0, slope = pmus
        pmus_seg_area = p0 * t + 0.5 * slope * t * t
        pos_pmus_area = self._positive_pmus_area(p0, slope, t, pmus_seg_area)
        self.muscle_pressure_area += pos_pmus_area
        self.capped_muscle_pressure_area += self._capped_pmus_area(
            p0, slope, t, self._effort_cap, pos_pmus_area
        )
        if self._measured is not None and self._measured.inspiring:
            self._measured.pmus_area += pos_pmus_area
            if b is not None and b.kind != "SPONT" and (not b.depleted or self._active_vent_flush() > 0.0):
                self._measured.support_area += max(0.0, seg_area)
        pmus_alv_area = max(-self._effort_cap * t, pmus_seg_area)
        if positive_pressure_breath:
            dist_palv = raw_distending * transmission
            self.alveolar_pressure_area += max(0.0, peep_eff * t + dist_palv - pmus_alv_area)
        else:
            # Blend spontaneous intra-breath AC recoil smoothly across PEEP 0 -> 2 cmH2O so
            # atmospheric spontaneous breathing (OFF APL=0 or CPAP PEEP=0) does not rectify
            # zero-mean expiratory recoil into phantom positive alveolar pressure.
            cough_area = max(0.0, -pmus_alv_area)
            insp_pmus_area = max(0.0, pmus_alv_area)
            spont_area = max(
                0.0,
                peep_eff * t + cough_area + clamp01(peep_eff / 2.0) * (raw_distending - insp_pmus_area),
            )
            if (
                lung.expiratory_obstruction > 0.0
                and lung._prev_ee_excess_l is not None
                and lung._prev_ee_excess_l > 0.5 * lung.compliance
            ):
                auto_peep_area = (lung._prev_ee_excess_l / lung.compliance) * t
                spont_area = max(spont_area, auto_peep_area)
            self.alveolar_pressure_area += spont_area
        lung.volume, lung.p2 = end_v, end_p2
        self._paw_end = max(MIN_CIRCUIT_PAW, raw_paw_end) if self._source is not None else raw_paw_end
        self._flow_end = f1
        if effort.clock < effort.ti:
            if b is not None and b.kind != "SPONT":
                assistance = seg_area * self._volume_delivery
            elif (
                self._source in ("vent", "bag")
                and self._mandatory_type() is not None
                and not self._triggering()
                and self._recent_totals[0] > 0.0
                and self._recent_totals[3] > 0.0
            ):
                # In non-triggered mandatory modes (VCV/PCV/PCV-VG), spontaneous
                # efforts are asynchronous with mandatory inflation; weight the recent
                # mandatory inspiratory pressure above PEEP by mandatory_share so
                # controlled ventilation unloads effort while breakthrough hyperpnea
                # (e.g. malignant hyperthermia) is not suppressed (dt-invariant).
                recent_mean_above_peep = max(0.0, self._recent_totals[2] / self._recent_totals[0] - self._peep())
                if self._source == "bag":
                    period = self._mandatory_period()
                    duty = (
                        clamp(min(BAG_TI_MAX_S, period / 3.0) / period, 0.05, 1.0 / 3.0)
                        if math.isfinite(period)
                        else 1.0 / 3.0
                    )
                else:
                    duty = clamp(self.settings.ie_ratio / (1.0 + self.settings.ie_ratio), 0.2, 0.8)
                assistance = (recent_mean_above_peep / duty) * self.mandatory_share * t * self._volume_delivery
            else:
                assistance = 0.0
            effort.note_assistance(t, assistance)
        effort.advance(t, lung, self._series_resistance(), pmus_seg_area)
        self._since_mandatory += t
        if self._source is not None or self.is_on:
            self._since_breath += t
        self._since_measured += t
        if self._source is None and math.isfinite(effort.period) and effort.clock < effort.ti:
            self._since_exhalation = 0.0
            self._valve_knot_t = -1.0
        else:
            self._since_exhalation += t
        self._mandatory_peak_age_s += t
        self._spont_peak_age_s += t
        if self._cpr_active:
            cpr_period_s = 60.0 / max(1.0, self._cpr_rate)
            self._cpr_clock = (self._cpr_clock + t) % cpr_period_s
            self._cpr_elapsed += t
        if b is not None:
            b.t += t
        # The segment still describes the present unless something changed at its end.
        changed = event is not None or t >= min(boundary, effort_break, cpr_break) - 1e-12
        self._has_current = not changed
        if changed:
            self._expiration = None
            self._driven_rohrer = None
            self._cpr_lin = None
            if not self.inspiring and t >= effort_break - 1e-12:
                # Renew the valve tangent as muscle pressure changes. Keeping
                # an earlier expiratory load until breath detection creates a
                # false pressure dip and flow jump at the inspiratory trigger.
                self._valve = None
        # A zero-length step only ends in an event, and every event changes state.
        self._transition(lung, segment, t, event)
        if aeration is not None:
            comp_before = lung.compliance
            tau_before = lung.viscoelastic_tau
            voff_before = lung.volume_offset
            pt_before = aeration.pressure_transmission
            rv_before = aeration.relaxed_volume
            was_current = self._has_current
            had_lin = (
                self._valve is not None
                or self._expiration is not None
                or self._driven_rohrer is not None
                or self._cpr_lin is not None
            )
            # Recoil plus tissue pressure excludes airway and circuit drops,
            # including the extra drop when expiratory flow is limited.
            # Scale tidal respiratory-system recoil back to lung-equivalent
            # transpulmonary distending pressure when chest-wall stiffness rises.
            peep_area = peep_eff * t
            distending = (
                raw_distending * self._step_aer_recoil / self._step_aer_cw
                if self._in_step
                else (
                    raw_distending
                    * aeration.effective_distending_recoil_scale
                    / max(1.0, aeration.effective_chest_wall_stiffness)
                )
            )
            if (
                self._source in ("vent", "bag")
                or (self._breath is not None and self._breath.kind == "MANUAL")
            ) and positive_pressure_breath:
                distending *= transmission
            shift = lung.update_aeration(
                t, peep_area + distending, peep_eff, cpr_active=self._cpr_active,
            )
            if aeration.elapsed == 0.0:
                self._shift_breath_reference(shift)
                if self._in_step:
                    self._refresh_aeration_step_cache(lung)
                if (
                    was_current
                    and not had_lin
                    and shift == 0.0
                    and lung.compliance == comp_before
                    and lung.viscoelastic_tau == tau_before
                    and lung.volume_offset == voff_before
                    and aeration.pressure_transmission == pt_before
                    and aeration.relaxed_volume == rv_before
                    and not (
                        b is not None
                        and b.inspiring
                        and b.kind in ("VC", "MANUAL")
                        and not b.delivered
                        and lung.volume >= b.v_start + b.target - 1e-9
                    )
                ):
                    self._sample_cached = True
        if not self.inspiring:
            self._sync_expiratory_baseline(lung)
        return t

    @staticmethod
    def _evaluate_segment_endpoints(
        segment,
        t: float,
        *,
        need_distending: bool,
        need_measured: bool,
    ) -> tuple[float, float, float, float, float, float, float, float | None, float | None, float | None]:
        """Evaluate segment areas and endpoint states in one pass across segment types."""
        if isinstance(segment, PressureSegment):
            ev0 = segment.start
            f0 = ev0[2]
            rs_seg = segment.rs
            p0_seg = segment.p0
            p1_seg = segment.p1
            paw0: float | None = p0_seg - rs_seg * f0
            d0: float | None = p1_seg - rs_seg * ev0[3]
            if t == 0.0:
                ev = ev0
            elif t == segment.last_t and segment.last is not None:
                ev = segment.last
            else:
                ev = segment._evaluate(t)
            end_v, end_p2, f1, df1 = ev
            dv = end_v - segment.v0
            seg_paw_end = p0_seg + p1_seg * t - rs_seg * f1
            d1: float | None = p1_seg - rs_seg * df1
            p_area = p0_seg * t + 0.5 * p1_seg * t * t
            seg_area = p_area if rs_seg == 0.0 else p_area - rs_seg * dv
            raw_distending = (
                (segment.d0 + segment.recoil_offset) * t + 0.5 * segment.d1 * t * t - segment.rt * dv
                if need_distending
                else 0.0
            )
            return seg_area, raw_distending, end_v, end_p2, f0, f1, seg_paw_end, paw0, d0, d1
        if type(segment) is FlowSegment:
            q = segment.q
            v0_seg = segment.v0
            end_v = v0_seg + q * t
            dv = end_v - v0_seg
            f0 = f1 = q
            exp_t = segment._exp(t)
            asym = segment.asymptote
            p20 = segment.p20
            end_p2 = asym + (p20 - asym) * exp_t
            el = segment.elastance
            res = segment.resistance
            m0 = segment.m0
            m1 = segment.m1
            seg_paw_end = res * q + el * end_v + end_p2 - m0 - m1 * t
            vol_area = v0_seg * t + 0.5 * q * t * t
            p2_area = segment.tau * (segment.e2 * dv - (end_p2 - p20))
            seg_area = res * dv + el * vol_area + p2_area - m0 * t - 0.5 * m1 * t * t
            raw_distending = el * vol_area + segment.recoil_offset * t + p2_area if need_distending else 0.0
            if need_measured:
                paw0 = res * q + el * v0_seg + p20 - m0
                inv_tau_dp2 = (asym - p20) / segment.tau
                d0 = el * q + inv_tau_dp2 - m1
                d1 = el * q + inv_tau_dp2 * exp_t - m1 if d0 > 0.0 else None
            else:
                paw0 = d0 = d1 = None
            return seg_area, raw_distending, end_v, end_p2, f0, f1, seg_paw_end, paw0, d0, d1
        seg_area = segment.area(t)
        raw_distending = segment.distending_area(t) if need_distending else 0.0
        end_v, f1, seg_paw_end = segment.sample(t)
        end_p2 = segment.p2(t)
        f0 = segment.flow(0.0)
        if need_measured:
            paw0 = segment.paw(0.0)
            d0 = segment.dpaw(0.0)
            d1 = segment.dpaw(t) if (d0 > 0.0 or isinstance(segment, SineSegment)) else None
        else:
            paw0 = d0 = d1 = None
        return seg_area, raw_distending, end_v, end_p2, f0, f1, seg_paw_end, paw0, d0, d1

    @staticmethod
    def _has_inspiratory_effort(pmus: tuple[float, float], h: float = 0.0) -> bool:
        """True when linear muscle pressure on [0, h] has positive inspiratory effort."""
        p0, slope = pmus
        if p0 > 0.0:
            return True
        if p0 == 0.0:
            return slope > 0.0
        return h > 0.0 and p0 + slope * h > 1e-12

    @staticmethod
    def _positive_pmus_area(p0: float, slope: float, t: float, area: float) -> float:
        p_end = p0 + slope * t
        if p0 >= 0.0 and p_end >= 0.0:
            return area
        if p0 <= 0.0 and p_end <= 0.0:
            return 0.0
        if abs(slope) > 1e-12:
            u_z = clamp(-p0 / slope, 0.0, t)
            return 0.5 * p0 * u_z if p0 > 0.0 else 0.5 * p_end * (t - u_z)
        return max(0.0, p0) * t

    @staticmethod
    def _capped_pmus_area(p0: float, slope: float, t: float, cap: float, pos_area: float) -> float:
        p_end = p0 + slope * t
        if p0 <= 0.0 and p_end <= 0.0:
            return 0.0
        if p0 >= 0.0 and p_end >= 0.0:
            span = t
            pa, pb = p0, p_end
            span_area = pos_area
        elif abs(slope) > 1e-12:
            u_z = clamp(-p0 / slope, 0.0, t)
            if p0 > 0.0:
                span = u_z
                pa, pb = p0, 0.0
            else:
                span = t - u_z
                pa, pb = 0.0, p_end
            if span <= 0.0:
                return 0.0
            span_area = 0.5 * (pa + pb) * span
        else:
            return min(max(0.0, p0), cap) * t
        if pa <= cap and pb <= cap:
            return span_area
        if pa >= cap and pb >= cap:
            return cap * span
        if abs(slope) > 1e-12:
            u_c = clamp((cap - pa) / slope, 0.0, span)
            if pa < cap:
                return 0.5 * (pa + cap) * u_c + cap * (span - u_c)
            return cap * u_c + 0.5 * (cap + pb) * (span - u_c)
        return min(pa, cap) * span

    @staticmethod
    def _volume_reached(segment, t: float, level: float, sign: float) -> float | None:
        """First time in [0, t] at which volume rises (sign 1) or falls (sign -1) to level."""
        if type(segment) is FlowSegment:
            f0 = sign * (segment.v0 - level) + 1e-12
            if f0 >= 0.0:
                return 0.0
            ft = sign * (segment.v0 + segment.q * t - level) + 1e-12
            if ft < 0.0 or sign * segment.q <= 0.0:
                return None
            return clamp((level - segment.v0 - sign * 1e-12) / segment.q, 0.0, t)
        # Count thresholds reached within roundoff, including constant-flow plateaus.
        f0 = sign * (segment.volume(0.0) - level) + 1e-12
        if f0 >= 0.0:
            return 0.0
        ft = sign * (segment.volume(t) - level) + 1e-12
        if ft < 0.0:
            return None
        return find_root(lambda u: sign * (segment.volume(u) - level) + 1e-12, 0.0, t, f0, ft)

    def _due(self) -> bool:
        """Whether a mandatory breath starts now, entering PSV apnea backup first if due."""
        s = self.settings
        if (
            (self._source == "vent" or (self._source is None and self.is_on))
            and s.mode == "PSV"
            and s.rr >= MIN_DELIVERABLE_RR
            and s.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
            and not self._backup
            and self._since_breath >= self.apnea_backup_s - 1e-12
        ):
            self._backup = True
            if self._in_step:
                self._step_mand_type = self._compute_mandatory_type()
            self._since_mandatory = max(self._since_mandatory, self._mandatory_period())
        return self._mandatory_type() is not None and self._since_mandatory >= self._mandatory_period() - 1e-12

    # --- Events --------------------------------------------------------------

    def _watch(self, segment=None):
        """Return the crossing to search for in the current segment, if any."""
        b = self._breath
        if b is not None and b.inspiring:
            if b.ti <= 1e-12:
                return None
            q_flush = self._active_vent_flush()
            if b.kind in ("VC", "MANUAL"):
                if b.limited:
                    if b.kind == "VC" and q_flush > 0.0:
                        return None
                    return None if (b.delivered or b.depleted) else "volume"
                # Relaxing inspiratory muscles can raise pressure during the
                # pause too, including after the set volume has been delivered.
                if math.isfinite(self._pressure_cap(b.peep)):
                    return "limit"
            if b.kind in ("PC", "VG", "PS") and q_flush > 0.0:
                if b.limited:
                    return None
                if isinstance(segment, FlowSegment):
                    return "limit" if math.isfinite(self._pressure_cap(b.peep)) else None
                return "flush_handoff"
            if b.kind == "PS":
                return "cycle"
            if b.kind == "SPONT":
                return "zero_flow"
            return None
        return "trigger" if self._triggering() and self._source is not None else None

    def _search(self, segment, h: float, watch: str):
        """Return (t, event) for the first crossing in [0, h], or (h, None)."""
        if watch == "limit":
            cap = self._pressure_cap(self._active_breath.peep)
            f0 = segment.paw(0.0) - cap
            d0 = segment.dpaw(0.0)
            if f0 > 1e-9 or (f0 >= 0.0 and d0 > 0.0):
                return 0.0, watch
            dh = segment.dpaw(h)
            if d0 > 0.0 > dh:
                peak = find_root(segment.dpaw, 0.0, h, d0, dh)
                fp = segment.paw(peak) - cap
                if fp > 1e-9 or (fp >= 0.0 and f0 < 0.0):
                    return find_root(lambda u: segment.paw(u) - cap, 0.0, peak, f0, fp), watch
            fh = segment.paw(h) - cap
            if fh > 1e-9 or (fh >= 0.0 and f0 < 0.0):
                if f0 < 0.0:
                    return find_root(lambda u: segment.paw(u) - cap, 0.0, h, f0, fh), watch
                thresh = cap + 1e-9 + 1e-12
                if fh > 1e-9 + 1e-12:
                    return find_root(
                        lambda u: segment.paw(u) - thresh,
                        0.0,
                        h,
                        f0 - (1e-9 + 1e-12),
                        fh - (1e-9 + 1e-12),
                    ), watch
                return h, watch
            return h, None
        if watch == "flush_handoff":
            q_flush = self._active_vent_flush() + 1e-6
            g0 = q_flush - segment.flow(0.0)
            if g0 >= 0.0:
                return 0.0, watch
            gh = q_flush - segment.flow(h)
            if gh >= 0.0:
                return find_root(lambda u: q_flush - segment.flow(u), 0.0, h, g0, gh), watch
            return h, None
        if watch == "volume":
            b = self._active_breath
            goal = b.v_start + b.target
            f0 = segment.volume(0.0) - goal
            if f0 >= 0.0:
                return 0.0, watch
            fh = segment.volume(h) - goal
            if fh >= 0.0:
                return find_root(lambda u: segment.volume(u) - goal, 0.0, h, f0, fh), watch
            return h, None
        if watch == "zero_flow":
            f0 = -segment.flow(0.0)
            if f0 >= 0.0:
                return 0.0, watch
            fh = -segment.flow(h)
            if fh >= 0.0:
                return find_root(lambda u: -segment.flow(u), 0.0, h, f0, fh), watch
            return h, None
        if watch == "cycle":
            b = self._active_breath
            start = 0.0
            df0, dfh = segment.dflow(0.0), segment.dflow(h)
            if df0 > 0.0 > dfh:
                start = find_root(segment.dflow, 0.0, h, df0, dfh)
            fl0 = segment.flow(0.0)
            fl_start = fl0 if start == 0.0 else segment.flow(start)
            peak_cand = max(b.peak_flow, fl0, fl_start)
            # During pressurization, exhalation aborts support. Once the
            # target is reached, cycle at the configured share of peak flow.
            level = 0.0 if b.t < RISE_TIME - 1e-12 else CYCLE_FRACTION * peak_cand
            g_start = level - fl_start
            g_h = level - segment.flow(h)
            if g_start < 0.0 <= g_h:
                return find_root(lambda u: level - segment.flow(u), start, h, g_start, g_h), "cycle"
            if level - fl0 >= 0.0:
                return 0.0, "cycle"
            return h, None
        # Remaining watches: "trigger" or "measure" (unsupported breath between mandatory breaths).
        # Flow must first fall below the trigger level, so the end of a
        # supported breath cannot trigger the next one.
        if watch == "trigger" and self._breath is not None and self._since_exhalation < 0.25 - 1e-12:
            self._armed = False
            return h, None
        detect_only = self._source == "spontaneous" or (self._source == "vent" and self.settings.mode == "CPAP")
        level = (
            MEASURE_FLOW
            if watch == "measure" or detect_only or self._source == "bag"
            else self.settings.trigger / 60.0
        )
        if watch == "trigger":
            pmus = segment.lung.effort.pmus()
            # Chest-recoil inflow can auto-trigger sensitive flow triggers during CPR
            # (bench manikin study in Neumamm 2021, extended here to PSV/SIMV) when
            # recoil exceeds settings.trigger in supported or synchronized ventilator modes (excluding CPAP).
            cpr_auto_trigger = (
                self._cpr_active
                and self._source == "vent"
                and self.settings.mode in TRIGGERED
                and self.settings.mode != "CPAP"
                and (
                    self.settings.p_support >= MIN_DELIVERABLE_PRESSURE_CMH2O
                    or (self._synchronized() and self._since_mandatory >= self._sync_window_start() - 1e-12)
                )
            )
            if not self._has_inspiratory_effort(pmus, h) and not cpr_auto_trigger:
                self._armed = segment.flow(h) < level
                return h, None
            if not self._armed:
                # Arm at the segment start when flow is already below the
                # threshold, then catch a crossing within this same segment.
                if segment.flow(0.0) < level:
                    self._armed = True
                else:
                    self._armed = segment.flow(h) < level
                    return h, None
        f0 = segment.flow(0.0) - level
        if f0 >= 0.0:
            return 0.0, watch
        fh = segment.flow(h) - level
        if fh >= 0.0:
            return find_root(lambda u: segment.flow(u) - level, 0.0, h, f0, fh), watch
        return h, None

    def _transition(self, lung, segment, t, event) -> None:
        b = self._breath
        if event == "limit":
            self._active_breath.limited = True
            self._active_breath.clipped = True
            if self._active_vent_flush() > 0.0:
                self._active_breath.flush_limited = True
            return
        if event == "flush_handoff":
            return
        if event == "manual_unlimit":
            self._active_breath.limited = False
            return
        if event in ("exp_phase", "bag_draw", "cpr_valve"):
            return
        if event == "volume":
            b = self._active_breath
            b.limited, b.delivered = False, True
            if b.kind == "MANUAL":
                self._end_inspiration(segment, t)
            return
        if event == "deplete":
            self._active_breath.depleted = True
            if self._active_breath.kind in ("PS", "SPONT"):
                self._end_inspiration(segment, t)
            return
        if event == "passive_deplete":
            return
        if event == "trigger":
            self._on_trigger(lung)
            return
        if event == "measure":
            self._begin_measurement(lung, "SPONT", False)
            return
        if event == "passive_exhale":
            self._active_measurement.inspiring = False
            self._since_exhalation, self._valve = 0.0, None
            self._valve_knot_t = -1.0
            self._expiration = None
            self._driven_rohrer = None
            segment.lung._exp_trough_vol = segment.lung.volume
            return
        if event == "inflated":
            lung.effort.end_contraction()
            return
        if event == "deflated":
            lung.effort.resume(lung, self._series_resistance())
            return
        if b is not None and b.inspiring:
            if not b.mandatory and self._synchronized():
                window = self._sync_window_start()
                pmus = lung.effort.pmus()
                trigger_flow = MEASURE_FLOW if self._source == "bag" else self.settings.trigger / 60.0
                if (
                    self._since_mandatory >= window - 1e-12
                    and segment.flow(t) >= trigger_flow
                    and self._has_inspiratory_effort(pmus)
                ):
                    # An effort already in progress when the window opens is
                    # eligible too; waiting for a fresh flow crossing stacks breaths.
                    mandatory_kind = self._mandatory_type()
                    if mandatory_kind is not None:
                        self._start(lung, mandatory_kind, True)
                        return
            if event in ("cycle", "zero_flow") or b.t >= b.ti - 1e-12:
                self._end_inspiration(segment, t)
        if (
            self._source == "spontaneous"
            and not self.inspiring
            and not self._manual_settled
            and self._measured is not None
            and self._measured.kind == "MANUAL"
            and not self._measured.inspiring
            and self._since_exhalation >= 2.0 - 1e-12
            and (
                self._measured.expired >= MIN_EXPIRATION_L
                or self._measured.inspired < MIN_EXPIRATION_L
            )
            and (
                (lung.elastic_pressure < 0.2 if self._cpr_active else abs(lung.elastic_pressure) < 0.2)
                or (self._since_exhalation >= 4.0 - 1e-12 and abs(segment.flow(t)) * 60.0 < 0.05)
            )
        ):
            counted = self._finish(lung, push_recent=True, count_breath=True)
            if counted:
                self._since_measured = self._measured.t
            self._manual_settled = counted or self._measured.inspired < MIN_EXPIRATION_L
            self._recent_provisional = counted

    def _on_trigger(self, lung) -> None:
        if self._synchronized():
            window = self._sync_window_start()
            if self._since_mandatory >= window - 1e-12:
                mandatory_kind = self._mandatory_type()
                if mandatory_kind is not None:
                    self._start(lung, mandatory_kind, True)
                    return
        self._backup = False
        if self._in_step:
            self._step_mand_type = self._compute_mandatory_type()
        supported = (
            self._source == "vent"
            and self.settings.mode != "CPAP"
            and self.settings.p_support >= MIN_DELIVERABLE_PRESSURE_CMH2O
            and not self._bag_exhausted(lung)
        )
        self._start(lung, "PS" if supported else "SPONT", False)

    def _vg_step_up(
        self, base_p: float, goal: float, vg_delivered: float, vg_volume: float, ceiling: float,
    ) -> float:
        if vg_delivered > 0.0:
            eff_vol = (
                max(vg_delivered, vg_volume / 1.45)
                if self._volume_delivery < 1.0 - 1e-6
                else vg_delivered
            )
            step_up = clamp(base_p * (goal / eff_vol - 1.0), -VG_STEP, VG_STEP)
        else:
            step_up = VG_STEP
        return min(max(base_p + step_up, VG_MIN), ceiling)

    def _end_inspiration(self, segment, t) -> None:
        b = self._active_breath
        b.inspiring = False
        self.inspiring = False
        if self._measured is not None:
            self._measured.inspiring = False
            if b.kind != "SPONT":
                self._measured.net_insp_end = self._measured.net_volume
            if self._source is not None and math.isfinite(self._measured.paw_peak):
                self.monitors.paw_peak = self._latch_paw_peak(
                    self._measured.paw_peak, mandatory=b.mandatory,
                )
        self._since_exhalation = 0.0
        self._valve_knot_t = -1.0
        self._valve = self._expiration = self._driven_rohrer = None
        segment.lung._exp_trough_vol = segment.lung.volume
        end_paw = b.peep + segment.paw(t)
        volume = (
            max(0.0, segment.volume(t) - b.v_start)
            if self._cpr_active and b.kind in ("PC", "VG")
            else max(0.0, b.v_max - b.v_start)
        )
        delivered_volume = volume * self._volume_delivery
        if b.kind == "VC":
            if not b.limited and not b.flush_limited and self._active_vent_flush() <= 0.0 and (
                b.delivered or b.depleted or b.flow_end < b.ti
            ):
                b.plat = end_paw
            short_cpr = self._cpr_active and b.clipped and b.target > 1e-9 and volume < 0.95 * b.target
            if self._source != "vent" or self.settings.mode in VOLUME_TARGETED or b.flush_limited:
                self.pressure_limited = (b.clipped and (not b.delivered or b.flush_limited)) or short_cpr
            else:
                self.pressure_limited = False
            if b.vg_test and not (b.o2_flush_active or b.flush_limited or self._active_vent_flush() > 0.0):
                goal = self.settings.tv / 1000.0
                ceiling = self._vg_ceiling(b.peep)
                vg_volume = volume + b.retained
                vg_delivered = vg_volume * self._volume_delivery
                cpr_end_p = (
                    compression_pressure_drive(
                        self._cpr_clock, rate=self._cpr_rate, depth_cm=self._cpr_depth_cm, recoil=self._cpr_recoil,
                    )[0]
                    if self._cpr_active
                    else 0.0
                )
                peep_step_offset = max(0.0, -b.v_start / max(1e-6, segment.lung.compliance))
                est_dp = max(0.0, (end_paw - cpr_end_p - b.peep) + peep_step_offset)
                if not b.depleted and vg_delivered >= 0.9 * goal:
                    self._vg_pressure = min(max(est_dp, VG_MIN), ceiling)
                elif not b.depleted and (b.limited or b.clipped):
                    self._vg_pressure = (
                        self._vg_step_up(max(est_dp, VG_MIN), goal, vg_delivered, vg_volume, ceiling)
                        if self._cpr_active
                        else ceiling
                    )
                elif not b.depleted and self._volume_delivery < 1.0 - 1e-6 and vg_delivered > 0.0:
                    self._vg_pressure = self._vg_step_up(
                        max(est_dp, VG_MIN), goal, vg_delivered, vg_volume, ceiling,
                    )
                elif self._vg_pressure is None:
                    self._vg_pressure = min(max(self.settings.p_insp, VG_MIN), ceiling)
        elif b.kind == "MANUAL":
            short_cpr = self._cpr_active and b.clipped and b.target > 1e-9 and volume < 0.95 * b.target
            self.pressure_limited = (b.clipped and not b.delivered) or short_cpr
        elif b.kind in ("PC", "VG"):
            # A flat pressure trace still includes airway resistance while
            # gas flows. Only approximate a plateau after flow has settled.
            flow = abs(segment.flow(t))
            if (
                not b.flush_limited
                and self._active_vent_flush() <= 0.0
                and flow <= PLATEAU_FLOW
                and abs(segment.lung.inspiratory_drop(flow)) <= PLATEAU_PRESSURE
            ):
                b.plat = end_paw
            if b.kind == "VG":
                # Cap leak compensation against runaway ghost inflation on severe
                # facemask leaks while still compensating moderate leaks (<= 1.45x VT).
                vg_vol = max(delivered_volume, volume / 1.45) if self._volume_delivery < 1.0 - 1e-6 else delivered_volume
                self._adjust_vg(vg_vol, b, delivered_volume=delivered_volume)
                if b.flush_limited:
                    self.pressure_limited = True
            else:
                self.pressure_limited = bool(b.flush_limited or b.clipped)
        elif b.kind == "PS":
            self.pressure_limited = bool(b.flush_limited or b.clipped)
        if segment.lung.effort.pmus()[0] > PLATEAU_PRESSURE or self._cpr_active:
            b.plat = math.nan
        if b.mandatory and self._active_measurement.mandatory:
            self._active_measurement.plat = b.plat

    def _adjust_vg(self, volume: float, b: Breath, *, delivered_volume: float | None = None) -> None:
        """Move Pinsp toward the set VT by at most VG_STEP, retaining the Pmax margin."""
        goal = self.settings.tv / 1000.0
        actual_delivered = volume if delivered_volume is None else delivered_volume
        in_vt_mode = self._source != "vent" or self.settings.mode in VOLUME_TARGETED
        if b.depleted or b.o2_flush_active or b.flush_limited:
            self.pressure_limited = bool(b.flush_limited)
            return
        pressure = self._vg_pressure if self._vg_pressure is not None else b.target
        if volume > 0.0:
            pressure += min(max(pressure * (goal / volume - 1.0), -VG_STEP), VG_STEP)
        elif goal > 0.0:
            pressure += VG_STEP
        ceiling = self._vg_ceiling(b.peep)
        self._vg_pressure = min(max(pressure, VG_MIN), ceiling)
        self.pressure_limited = (
            in_vt_mode
            and (self._vg_pressure >= ceiling or actual_delivered < volume - 1e-6 or (volume <= 0.0 and goal > 0.0))
            and actual_delivered < 0.9 * goal
        )

    # --- Measurement ---------------------------------------------------------

    def _measure(
        self,
        segment,
        t: float,
        seg_area: float,
        peep: float | None = None,
        *,
        end_v: float | None = None,
        end_paw: float | None = None,
        f0: float | None = None,
        f1: float | None = None,
        paw0: float | None = None,
        d0: float | None = None,
        d1: float | None = None,
        avail_vol: float | None = None,
        bag_exhausted: bool | None = None,
    ) -> None:
        b = self._breath
        if t <= 0.0:
            return
        # Split gas movement at a reversal even when it occurs within one outer
        # step. Subsamples keep analyzer and airway-sensor timing independent of it.
        f0_val = segment.flow(0.0) if f0 is None else f0
        f1_val = segment.flow(t) if f1 is None else f1
        lung = segment.lung
        v0 = lung.volume
        vt = segment.volume(t) if end_v is None else end_v
        v_rev = vt
        has_reversal = (f0_val > 0.0 > f1_val) or (f0_val < 0.0 < f1_val)
        if has_reversal:
            t_rev = find_root(segment.flow, 0.0, t, f0_val, f1_val)
            v_rev = segment.volume(t_rev)
            min_vol = v0 if v0 <= v_rev else v_rev
            if vt < min_vol:
                min_vol = vt
            n_intervals = 2 if (1e-12 < t_rev < t - 1e-12) else 1
        else:
            t_rev = 0.0
            min_vol = v0 if v0 <= vt else vt
            n_intervals = 1
        # Flow reversals bound monotonic volume intervals.
        lung.note_volume(min_vol)
        lung.effort.note_volume(min_vol)
        measured = self._measured
        if peep is None:
            peep = self._peep()
        paw1 = segment.paw(t) if end_paw is None else end_paw
        if self._collect_samples:
            connected = self._source is not None
            peep_volume = lung.compliance * (self._eff_baseline or 0.0) if connected else 0.0
            vol_base = peep_volume + lung.volume_offset
            samples_append = self.samples.append
            seg_append = segment.append_samples
        for iv_idx in range(n_intervals):
            if n_intervals == 1:
                start, end, vol_start, vol_end = 0.0, t, v0, vt
            elif iv_idx == 0:
                start, end, vol_start, vol_end = 0.0, t_rev, v0, v_rev
            else:
                start, end, vol_start, vol_end = t_rev, t, v_rev, vt
            if end <= start:
                continue  # A reversal rounded to an existing boundary moves no gas.
            change = vol_end - vol_start
            if measured is not None:
                if self._cpr_active:
                    measured.cpr_oscillating = True
                measured.net_volume += change
                if change >= 0.0:
                    measured.inspired += change
                    if self._mask_leak_gap > 1e-6 and (
                        b is None or not b.inspiring or b.kind == "SPONT" or b.depleted
                    ):
                        avail = self._effective_available_volume() if avail_vol is None else avail_vol
                        exhausted = self._bag_exhausted(lung) if bag_exhausted is None else bag_exhausted
                        starved_now = (
                            avail <= 1e-6
                            or (b is not None and b.inspiring and b.depleted)
                            or exhausted
                        )
                        if starved_now:
                            r_circuit = CIRCUIT_RESISTANCE + 1e6
                            r_room = 2.0 / self._mask_leak_gap
                            room_frac = r_circuit / (r_circuit + r_room)
                        else:
                            room_frac = self._mask_leak_gap
                        measured.room_inspired += change * room_frac
                else:
                    measured.expired -= change
                    spont_cpr_active = False
                    if self._cpr_active and measured.kind == "SPONT" and measured.inspiring:
                        pmus_m = lung.effort.pmus()
                        spont_cpr_active = pmus_m[0] > 0.0 or pmus_m[1] > 0.0
                    if not ((b is not None and b.inspiring and (b.kind != "SPONT" or self._cpr_active)) or spont_cpr_active):
                        measured.inspiring = False
                if b is not None and b.inspiring and b.kind != "SPONT":
                    measured.net_insp_end = measured.net_volume
                elif measured.kind == "SPONT" and measured.net_volume > measured.net_insp_end:
                    measured.net_insp_end = measured.net_volume
            if self._collect_samples:
                span = end - start
                n = min(MAX_SAMPLE_SUBSTEPS, max(1, math.ceil(span / 0.01)))
                step_dt = span / n
                seg_append(
                    start,
                    end,
                    step_dt,
                    n,
                    vol_start,
                    end == t,
                    vt,
                    f1_val,
                    paw1,
                    connected,
                    peep,
                    vol_base,
                    MIN_CIRCUIT_PAW,
                    samples_append,
                )
            elif self._record_flow_deltas:
                span = end - start
                if abs(change) > 0.02 and span > 0.08:
                    n_c = min(32, math.ceil(span / 0.08))
                    c_dt = span / n_c
                    prev_v = vol_start
                    is_final = end == t
                    fd_append = self.flow_deltas.append
                    seg_vol = segment.volume
                    for i in range(1, n_c + 1):
                        v_cur = vt if (i == n_c and is_final) else seg_vol(start + i * c_dt)
                        fd_append((c_dt, v_cur - prev_v))
                        prev_v = v_cur
                else:
                    self.flow_deltas.append((span, change))
        if measured is not None:
            if isinstance(segment, PressureSegment) and segment.p1 == 0.0 and segment.rs == 0.0:
                peak_paw = segment.p0
            else:
                p0_val = segment.paw(0.0) if paw0 is None else paw0
                peak_paw = p0_val if p0_val >= paw1 else paw1
                d0_val = segment.dpaw(0.0) if d0 is None else d0
                needs_midpoint_check = isinstance(segment, SineSegment) or (
                    isinstance(segment, PressureSegment) and segment.p1 != 0.0 and segment.rs != 0.0
                )
                if d0_val > 0.0 or needs_midpoint_check:
                    d1_val = segment.dpaw(t) if d1 is None else d1
                    if d0_val > 0.0 > d1_val:
                        peak_paw = max(peak_paw, segment.paw(find_root(segment.dpaw, 0.0, t, d0_val, d1_val)))
                    elif needs_midpoint_check:
                        t_mid = 0.5 * t
                        d_mid = segment.dpaw(t_mid)
                        peak_paw = max(peak_paw, segment.paw(t_mid))
                        if d0_val > 0.0 > d_mid:
                            peak_paw = max(peak_paw, segment.paw(find_root(segment.dpaw, 0.0, t_mid, d0_val, d_mid)))
                        elif d_mid > 0.0 > d1_val:
                            peak_paw = max(peak_paw, segment.paw(find_root(segment.dpaw, t_mid, t, d_mid, d1_val)))
            measured.paw_peak = max(measured.paw_peak, peep + peak_paw)
            measured.area += seg_area + peep * t
            measured.t += t
        if b is None or not b.inspiring:
            return
        volume = vt
        if f0_val > 0.0 > f1_val:
            volume = max(volume, v_rev)
        b.v_max = max(b.v_max, volume)

    def _sample(self, lung) -> None:
        """Airway pressure, flow, and volume at the end of the step."""
        if self._source is None:
            self._sample_cached = False
            self.paw = 0.0
            self.flow = 0.0
            self.volume = 0.0
            return
        if self._has_current or self._sample_cached:
            self._sample_cached = False
            self.paw = self._paw_end
            self.flow = self._flow_end * 60.0
            self.volume = lung.volume + lung.compliance * (self._eff_baseline or 0.0) + lung.volume_offset
            return
        pmus = lung.effort.pmus()
        if not self._cpr_active and lung.bronchospasm == 0.0 and lung.chronic_obstruction == 0.0:
            recoil = lung.volume / lung.compliance + lung.p2
            b = self._breath
            if b is None or not b.inspiring:
                if not (
                    self._measured is not None
                    and self._measured.kind == "SPONT"
                    and self._measured.inspiring
                ):
                    exhausted = self._bag_exhausted(lung)
                    if not (
                        exhausted
                        and (pmus[0] > recoil + 1e-9 or (pmus[0] >= recoil - 1e-9 and pmus[1] > 0.0))
                    ):
                        offset, valve, r_tube = self._expiratory_nonlinear_terms(lung, pmus[0])
                        rs_tot = self._series_resistance() + valve
                        if r_tube > 0.0 or lung.collapse_resistance > 0.0 or lung.glottic_exp_resistance > 0.0:
                            r_aw = (
                                lung.expiratory_base_resistance if pmus[0] < recoil else lung.resistance
                            ) + r_tube
                        else:
                            r_aw = lung.resistance
                        f0 = (offset + pmus[0] - recoil) / (r_aw + rs_tot)
                        paw0 = offset - rs_tot * f0
                        paw = self._peep() + paw0
                        self.paw = MIN_CIRCUIT_PAW if paw < MIN_CIRCUIT_PAW else paw
                        self.flow = f0 * 60.0
                        self.volume = lung.volume + lung.compliance * (self._eff_baseline or 0.0) + lung.volume_offset
                        return
            elif b.kind == "VC" and self._active_vent_flush() <= 0.0 and not b.limited and not b.depleted:
                if not b.delivered and lung.volume >= b.v_start + b.target - 1e-9:
                    b.delivered = True
                if b.delivered or b.t >= b.flow_end - 1e-12:
                    f0 = 0.0
                    paw0 = recoil - pmus[0]
                else:
                    q_set = b.target / b.flow_end if b.flow_end > 1e-12 else 0.0
                    f0 = q_set
                    paw0 = lung.inspiratory_drop(q_set) + recoil - pmus[0]
                paw = self._peep() + paw0
                self.paw = MIN_CIRCUIT_PAW if paw < MIN_CIRCUIT_PAW else paw
                self.flow = f0 * 60.0
                self.volume = lung.volume + lung.compliance * (self._eff_baseline or 0.0) + lung.volume_offset
                return
            elif (
                b.kind in ("PC", "VG", "PS")
                and self._active_vent_flush() <= 0.0
                and not b.depleted
            ):
                if b.t < RISE_TIME - 1e-12:
                    slope = (b.target - b.p_start) / RISE_TIME
                    p_seg = (b.p_start + slope * b.t, slope)
                else:
                    p_seg = (b.target, 0.0)
                starvation = self._inspiratory_resistance(lung) - self._series_resistance()
                r_tube = self._driven_rohrer_resistance(lung, p_seg, pmus, starvation)
                r_aw = (
                    lung.expiratory_base_resistance
                    if (
                        (lung.collapse_resistance > 0.0 or lung.glottic_exp_resistance > 0.0)
                        and p_seg[0] + pmus[0] < recoil
                    )
                    else lung.resistance
                ) + r_tube
                f0 = (p_seg[0] + pmus[0] - recoil) / (r_aw + starvation)
                paw0 = p_seg[0] - starvation * f0
                paw = self._peep() + paw0
                self.paw = MIN_CIRCUIT_PAW if paw < MIN_CIRCUIT_PAW else paw
                self.flow = f0 * 60.0
                self.volume = lung.volume + lung.compliance * (self._eff_baseline or 0.0) + lung.volume_offset
                return
        segment = self._segment(lung, pmus)
        if isinstance(segment, PressureSegment):
            f0 = segment.start[2]
            paw0 = segment.p0 - segment.rs * f0
        else:
            f0 = segment.q if type(segment) is FlowSegment else segment.flow(0.0)
            paw0 = segment.paw(0.0)
        paw = self._peep() + paw0
        self.paw = max(MIN_CIRCUIT_PAW, paw) if self._source is not None else paw
        self.flow = f0 * 60.0
        self.volume = lung.volume + lung.compliance * (self._eff_baseline or 0.0) + lung.volume_offset
