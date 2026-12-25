from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from anasim.core.numerics import expm
from anasim.core.utils import clamp, clamp_finite
from anasim.patient.domain import finite_number
from anasim.physiology.resuscitation import (
    compression_mean_pressure,
    compression_waveform_pressure,
)

from .cardiac_cycle import CardiacCycleSample

# Arterial runoff toward the filling pressure once flow stops.
NO_FLOW_TAU_S = 2.0
# Pulse detection and numeric hold times.
MIN_PULSE_PRESSURE_MMHG = 3.0
# CardiacCycle permits rates up to 400 bpm (RR = 0.15 s); keep the refractory
# floor just below that while still rejecting sub-140 ms dicrotic/artifact peaks.
MIN_BEAT_DURATION_S = 0.14
NO_PULSE_TIMEOUT_S = 3.5
MAX_PULSE_TIMEOUT_S = 12.0
NONPULSATILE_MAP_WINDOW_S = 2.0
_PULSE_ALLOWANCE_S = 1.5
_MAP_SLICE_S = 0.1
_INF = math.inf
_EXP = math.exp


@dataclass(frozen=True, slots=True)
class ArterialWaveformConfig:
    """Parameters for the arterial pulse renderer."""

    # Brachial/radial reference compliance (vs ~1.84-1.91 mL/mmHg aortic root in Chemla 1998)
    # reflects young-adult peripheral systolic amplification (McEniery 2005).
    compliance_ref_ml_mmhg: float = 1.46
    # Structural elastance (1 / C) stays flat through age 40, then rises quadratically
    # (+4% at 50, +19% at 70, +30% at 80 at fixed MAP; McEniery 2005; Mitchell 2004).
    compliance_age_ref: float = 40.0
    compliance_age_slope: float = 0.0028
    compliance_age_quad: float = 0.000118
    # Steeper post-40 female peripheral PP widening (McEniery 2005; Mitchell 2004; Franklin 1997; Zebekakis 2005).
    compliance_female_age_slope: float = 0.003
    compliance_female_age_max_add: float = 0.10
    compliance_age_min_factor: float = 0.5
    compliance_age_max_factor: float = 1.0
    # Compliance rises as MAP falls around 93 mmHg (Langewouters 1984); exponent 0.5
    # widens SBP-to-DBP fall (~2x; Ebert 1992; Jeleazcov 2015) without drifting pressor fits.
    compliance_pressure_ref_mmhg: float = 93.0
    compliance_pressure_exponent: float = 0.5
    # Compliance grows sub-proportionally to BSA above BMI 25 (net BMI^0.245 vs SV ~ BMI^0.425; Zebekakis 2005).
    compliance_bmi_ref_kg_m2: float = 25.0
    compliance_bmi_exponent: float = 0.18
    # Reference Values for Arterial Stiffness' Collaboration 2010 (n=11,092, Tables 5-6):
    # chronic hypertension above normal BP (130/85, MAP 100 mmHg) adds structural
    # large-artery stiffening beyond acute distending pressure, persisting under anesthesia.
    compliance_htn_map_ref_mmhg: float = 100.0
    compliance_htn_exponent: float = 0.46
    compliance_htn_min_factor: float = 0.70
    electromechanical_delay_s: float = 0.04
    notch_height: float = 0.44
    dicrotic_peak_height: float = 0.50
    diastolic_fast_weight: float = 0.55
    diastolic_fast_rate: float = 5.0
    diastolic_slow_rate: float = 1.5

    def __post_init__(self) -> None:
        if finite_number("compliance_ref_ml_mmhg", self.compliance_ref_ml_mmhg) <= 0.0:
            raise ValueError("compliance_ref_ml_mmhg must be positive and finite")
        finite_number("compliance_age_ref", self.compliance_age_ref)
        if finite_number("compliance_age_slope", self.compliance_age_slope) < 0.0:
            raise ValueError("compliance_age_slope cannot be negative")
        if finite_number("compliance_age_quad", self.compliance_age_quad) < 0.0:
            raise ValueError("compliance_age_quad cannot be negative")
        if finite_number("compliance_female_age_slope", self.compliance_female_age_slope) < 0.0:
            raise ValueError("compliance_female_age_slope cannot be negative")
        if finite_number("compliance_female_age_max_add", self.compliance_female_age_max_add) < 0.0:
            raise ValueError("compliance_female_age_max_add cannot be negative")
        age_min = finite_number("compliance_age_min_factor", self.compliance_age_min_factor)
        age_max = finite_number("compliance_age_max_factor", self.compliance_age_max_factor)
        if not (0.0 < age_min <= age_max):
            raise ValueError("arterial compliance age factors are invalid")
        if finite_number("compliance_pressure_ref_mmhg", self.compliance_pressure_ref_mmhg) <= 0.0:
            raise ValueError("compliance_pressure_ref_mmhg must be positive and finite")
        if finite_number("compliance_pressure_exponent", self.compliance_pressure_exponent) < 0.0:
            raise ValueError("compliance_pressure_exponent must be non-negative and finite")
        if finite_number("compliance_bmi_ref_kg_m2", self.compliance_bmi_ref_kg_m2) <= 0.0:
            raise ValueError("compliance_bmi_ref_kg_m2 must be greater than zero")
        bmi_exp = finite_number("compliance_bmi_exponent", self.compliance_bmi_exponent)
        if not (0.0 <= bmi_exp <= 0.425):
            raise ValueError("compliance_bmi_exponent must be in [0, 0.425]")
        if finite_number("compliance_htn_map_ref_mmhg", self.compliance_htn_map_ref_mmhg) <= 0.0:
            raise ValueError("compliance_htn_map_ref_mmhg must be greater than zero")
        if finite_number("compliance_htn_exponent", self.compliance_htn_exponent) < 0.0:
            raise ValueError("compliance_htn_exponent cannot be negative")
        htn_min = finite_number("compliance_htn_min_factor", self.compliance_htn_min_factor)
        if not (0.0 < htn_min <= 1.0):
            raise ValueError("compliance_htn_min_factor must be in (0, 1]")
        if finite_number("electromechanical_delay_s", self.electromechanical_delay_s) < 0.0:
            raise ValueError("electromechanical_delay_s cannot be negative")
        notch = finite_number("notch_height", self.notch_height)
        dicrotic = finite_number("dicrotic_peak_height", self.dicrotic_peak_height)
        if not (0.0 <= notch <= dicrotic <= 1.0):
            raise ValueError("dicrotic landmark heights are invalid")
        fast_w = finite_number("diastolic_fast_weight", self.diastolic_fast_weight)
        if not (0.0 <= fast_w <= 1.0):
            raise ValueError("diastolic_fast_weight must be between zero and one")
        if (
            finite_number("diastolic_fast_rate", self.diastolic_fast_rate) <= 0.0
            or finite_number("diastolic_slow_rate", self.diastolic_slow_rate) <= 0.0
        ):
            raise ValueError("diastolic decay rates must be greater than zero")


class ArterialPressureSample(NamedTuple):
    pressure: float
    systolic: float
    diastolic: float
    mean: float


@dataclass(frozen=True, slots=True)
class _PulseShape:
    peak_phase: float
    notch_phase: float
    dicrotic_phase: float
    notch_height: float
    dicrotic_height: float
    mean: float
    inv_peak: float
    inv_notch_span: float
    inv_dicrotic_span: float
    inv_diastolic_span: float


class ArterialWaveformRenderer:
    """Render an arterial pulse after Mahdi 2017, constrained by Su's MAP and stroke volume."""

    def __init__(
        self,
        age: float,
        config: ArterialWaveformConfig | None = None,
        *,
        bsa: float = 1.8,
        bmi: float | None = None,
        baseline_map: float | None = None,
        sex: str | None = None,
        aortic_stenosis: bool = False,
    ):
        self.config = ArterialWaveformConfig() if config is None else config
        if not isinstance(self.config, ArterialWaveformConfig):
            raise TypeError("config must be an ArterialWaveformConfig instance")
        for param_name, param_val in (
            ("age", age),
            ("bsa", bsa),
            ("bmi", bmi),
            ("baseline_map", baseline_map),
        ):
            if isinstance(param_val, bool):
                raise ValueError(f"{param_name} must be a number, not a boolean")
        sex_norm: str | None = None
        if sex is not None:
            if not isinstance(sex, str):
                raise ValueError("sex must be 'male', 'female', or None")
            sex_norm = sex.strip().lower()
            if sex_norm not in ("male", "female"):
                raise ValueError("sex must be 'male', 'female', or None")
        safe_age = clamp_finite(age, 0.0, 200.0, self.config.compliance_age_ref)
        age_delta = safe_age - self.config.compliance_age_ref
        age_over_ref = max(0.0, age_delta)
        female_age_add = (
            min(
                self.config.compliance_female_age_max_add,
                self.config.compliance_female_age_slope * age_over_ref,
            )
            if sex_norm == "female"
            else 0.0
        )
        age_elastance = clamp(
            1.0
            + self.config.compliance_age_slope * age_delta
            + self.config.compliance_age_quad * age_over_ref * age_over_ref
            + female_age_add,
            1.0 / self.config.compliance_age_max_factor,
            1.0 / self.config.compliance_age_min_factor,
        )
        safe_bsa = clamp_finite(bsa, 0.5, 10.0, 1.8)
        effective_bsa = safe_bsa
        if bmi is not None and not math.isnan(bmi):
            safe_bmi = clamp_finite(bmi, 5.0, 200.0, self.config.compliance_bmi_ref_kg_m2)
            if safe_bmi > self.config.compliance_bmi_ref_kg_m2 and self.config.compliance_bmi_exponent > 0.0:
                effective_bsa *= (
                    self.config.compliance_bmi_ref_kg_m2 / safe_bmi
                ) ** self.config.compliance_bmi_exponent
        size_factor = max(0.5, effective_bsa) / 1.8
        # Structural arterial elastance (1 / C) adds chronic hypertensive collagen
        # stiffening in parallel with age-related stiffening (Reference Values for
        # Arterial Stiffness' Collaboration 2010, Tables 5-6: fractional BP stiffening tapers with age).
        htn_elastance = 0.0
        if baseline_map is not None and not math.isnan(baseline_map):
            safe_bmap = clamp_finite(baseline_map, 20.0, 300.0, self.config.compliance_htn_map_ref_mmhg)
            if safe_bmap > self.config.compliance_htn_map_ref_mmhg:
                max_htn_elastance = (1.0 / self.config.compliance_htn_min_factor) - 1.0
                htn_elastance = min(
                    max_htn_elastance,
                    (safe_bmap / self.config.compliance_htn_map_ref_mmhg)
                    ** self.config.compliance_htn_exponent
                    - 1.0,
                )
        self._aortic_stenosis = bool(aortic_stenosis)
        structural_factor = 1.0 / (age_elastance + htn_elastance)
        as_pp_damping = 1.18 if self._aortic_stenosis else 1.0
        self.arterial_compliance = (
            self.config.compliance_ref_ml_mmhg * structural_factor * size_factor * as_pp_damping
        )
        cfg = self.config
        self._em_delay_s = cfg.electromechanical_delay_s
        self._w_fast = cfg.diastolic_fast_weight
        self._w_slow = 1.0 - self._w_fast
        self._neg_k_fast = -cfg.diastolic_fast_rate
        self._neg_k_slow = -cfg.diastolic_slow_rate
        # Unnormalized decay at the end of diastole.
        self._diastolic_end = (
            self._w_fast * _EXP(self._neg_k_fast)
            + self._w_slow * _EXP(self._neg_k_slow)
        )
        self._inv_diastolic_norm = 1.0 / (1.0 - self._diastolic_end)
        self._diastolic_integral = self._diastolic_normalized_integral()
        self._initialized = False
        # Mean-beat pressures, latched at each R wave.
        self._mean_pressure = 0.0
        self._systolic = 0.0
        self._diastolic = 0.0
        self._reference_pp = 0.0
        self._reference_mean_rr_s = 60.0 / 70.0
        self._runoff_tau_s = 1.0
        self._next_shape = self._build_shape(60.0 / 70.0, 70.0)
        # The drawn beat, latched at its pressure upstroke.
        self._shape = self._next_shape
        self._beat_rr_s = 60.0 / 70.0
        self._inv_beat_rr_s = 70.0 / 60.0
        self._pulse_pressure = 0.0
        self._foot_pressure = 0.0
        self._end_pressure = 0.0
        self._windkessel_offset = 0.0
        self._recovering_from_no_flow = False
        self._beat_pending = False
        self._pressure = 0.0
        self._shape_mean_cache: tuple[float, float, float] | None = None
        self._ref_pp_cache: tuple[float, float, float, float, float, float] | None = None

    def _diastolic_normalized_integral(self) -> float:
        cfg = self.config
        w_fast = cfg.diastolic_fast_weight
        k_fast = cfg.diastolic_fast_rate
        k_slow = cfg.diastolic_slow_rate
        end_value = w_fast * math.exp(-k_fast) + (1.0 - w_fast) * math.exp(-k_slow)
        raw_integral = (
            w_fast * (1.0 - math.exp(-k_fast)) / k_fast
            + (1.0 - w_fast) * (1.0 - math.exp(-k_slow)) / k_slow
        )
        return (raw_integral - end_value) / (1.0 - end_value)

    def _build_shape(self, rr_interval_s: float, hr: float) -> _PulseShape:
        rr = float(rr_interval_s)
        ejection_add = 0.045 if self._aortic_stenosis else 0.0
        ejection_s = clamp(0.413 - 0.0016 * float(hr) + ejection_add, 0.18, 0.42)
        notch_phase = clamp(ejection_s / rr, 0.25, 0.72)
        peak_ratio = 0.56 if self._aortic_stenosis else 0.38
        peak_phase = clamp(peak_ratio * notch_phase, 0.09, notch_phase - 0.06)
        dicrotic_phase = clamp(notch_phase + 0.055 / rr, notch_phase + 0.025, 0.80)

        notch_height = self.config.notch_height
        dicrotic_height = self.config.dicrotic_peak_height

        area = 0.5 * peak_phase
        area += 0.5 * (1.0 + notch_height) * (notch_phase - peak_phase)
        area += 0.5 * (notch_height + dicrotic_height) * (dicrotic_phase - notch_phase)
        area += (
            dicrotic_height
            * self._diastolic_integral
            * (1.0 - dicrotic_phase)
        )
        return _PulseShape(
            peak_phase=peak_phase,
            notch_phase=notch_phase,
            dicrotic_phase=dicrotic_phase,
            notch_height=notch_height,
            dicrotic_height=dicrotic_height,
            mean=clamp(area, 1e-6, 1.0 - 1e-6),
            inv_peak=1.0 / peak_phase,
            inv_notch_span=1.0 / (notch_phase - peak_phase),
            inv_dicrotic_span=1.0 / (dicrotic_phase - notch_phase),
            inv_diastolic_span=1.0 / (1.0 - dicrotic_phase),
        )

    def compliance_at(self, mean_pressure: float) -> float:
        """Arterial compliance (mL/mmHg) at a mean pressure."""
        cfg = self.config
        safe_p = clamp_finite(mean_pressure, 20.0, 1000.0, cfg.compliance_pressure_ref_mmhg)
        ratio = cfg.compliance_pressure_ref_mmhg / safe_p
        exp = cfg.compliance_pressure_exponent
        return self.arterial_compliance * (math.sqrt(ratio) if exp == 0.5 else ratio**exp)

    def _shape_mean(self, rr_interval_s: float, hr: float) -> float:
        rr = float(rr_interval_s)
        hr_f = float(hr)
        cached = self._shape_mean_cache
        if cached is not None and cached[0] == rr and cached[1] == hr_f:
            return cached[2]
        ejection_add = 0.045 if self._aortic_stenosis else 0.0
        ejection_s = clamp(0.413 - 0.0016 * hr_f + ejection_add, 0.18, 0.42)
        notch_phase = clamp(ejection_s / rr, 0.25, 0.72)
        peak_ratio = 0.56 if self._aortic_stenosis else 0.38
        peak_phase = clamp(peak_ratio * notch_phase, 0.09, notch_phase - 0.06)
        dicrotic_phase = clamp(notch_phase + 0.055 / rr, notch_phase + 0.025, 0.80)
        notch_height = self.config.notch_height
        dicrotic_height = self.config.dicrotic_peak_height
        area = (
            0.5 * peak_phase
            + 0.5 * (1.0 + notch_height) * (notch_phase - peak_phase)
            + 0.5 * (notch_height + dicrotic_height) * (dicrotic_phase - notch_phase)
            + dicrotic_height * self._diastolic_integral * (1.0 - dicrotic_phase)
        )
        mean = clamp(area, 1e-6, 1.0 - 1e-6)
        self._shape_mean_cache = (rr, hr_f, mean)
        return mean

    def _steady_pp_and_shape(
        self,
        mean_pressure: float,
        floor_p: float,
        stroke_volume_ml: float,
        hr: float,
        pulse_pressure_factor: float,
    ) -> tuple[float, float]:
        """Return (steady pulse pressure, shape mean) matching _update_reference_raw()."""
        hr_f = float(hr)
        mean_frac = self._shape_mean(60.0 / hr_f, hr_f)
        compliance = self.compliance_at(max(mean_pressure, floor_p))
        requested_pp = float(stroke_volume_ml) * float(pulse_pressure_factor) / compliance
        pp_budget = max(0.0, mean_pressure - floor_p) + 0.01 * min(mean_pressure, floor_p, 10.0)
        return min(requested_pp, pp_budget / mean_frac), mean_frac

    def reference_pulse_pressure(
        self,
        map_value: float,
        stroke_volume_ml: float,
        hr: float,
        *,
        pulse_pressure_factor: float = 1.0,
        static_pressure: float = 0.0,
    ) -> float:
        """Expected steady pulse pressure (mmHg) matching _update_reference_raw()."""
        cached = self._ref_pp_cache
        if (
            cached is not None
            and cached[0] == map_value
            and cached[1] == stroke_volume_ml
            and cached[2] == hr
            and cached[3] == pulse_pressure_factor
            and cached[4] == static_pressure
        ):
            return cached[5]
        mean_pressure = clamp_finite(map_value, 0.0, 1e4, 0.0)
        sv_ml = clamp_finite(stroke_volume_ml, 0.0, 1e4, 0.0)
        hr_val = clamp_finite(hr, 0.0, 400.0, 0.0)
        if mean_pressure <= 0.0 or sv_ml <= 0.0 or hr_val <= 0.0:
            pp = 0.0
        else:
            floor_p = clamp_finite(static_pressure, 0.0, 1e4, 0.0)
            ppf = clamp_finite(pulse_pressure_factor, 0.0, 100.0, 1.0)
            pp, _ = self._steady_pp_and_shape(
                mean_pressure, floor_p, sv_ml, hr_val, ppf,
            )
        self._ref_pp_cache = (map_value, stroke_volume_ml, hr, pulse_pressure_factor, static_pressure, pp)
        return pp

    def reference_pressures(
        self,
        map_value: float,
        stroke_volume_ml: float,
        hr: float,
        *,
        pulse_pressure_factor: float = 1.0,
        static_pressure: float = 0.0,
    ) -> tuple[float, float]:
        """Expected steady (systolic, diastolic) pressures (mmHg) matching _update_reference_raw()."""
        floor_p = clamp_finite(static_pressure, 0.0, 1e4, 0.0)
        mean_pressure = clamp_finite(map_value, 0.0, 1e4, 0.0)
        sv_ml = clamp_finite(stroke_volume_ml, 0.0, 1e4, 0.0)
        hr_val = clamp_finite(hr, 0.0, 400.0, 0.0)
        if mean_pressure <= 0.0 or sv_ml <= 0.0 or hr_val <= 0.0:
            self._ref_pp_cache = (map_value, stroke_volume_ml, hr, pulse_pressure_factor, static_pressure, 0.0)
            return floor_p, floor_p
        ppf = clamp_finite(pulse_pressure_factor, 0.0, 100.0, 1.0)
        pp, shape_mean = self._steady_pp_and_shape(
            mean_pressure, floor_p, sv_ml, hr_val, ppf,
        )
        self._ref_pp_cache = (map_value, stroke_volume_ml, hr, pulse_pressure_factor, static_pressure, pp)
        diastolic = max(floor_p, mean_pressure - pp * shape_mean)
        return diastolic + pp, diastolic

    def _update_reference_raw(
        self,
        mean_pressure: float,
        stroke_volume_ml: float,
        organized: bool,
        rr_interval_s: float,
        mean_rr_s: float,
        measured_hr: float,
        pulse_pressure_factor: float,
        floor_p: float,
    ) -> None:
        if not organized or mean_pressure <= 0.0 or stroke_volume_ml <= 0.0:
            self._mean_pressure = self._systolic = self._diastolic = self._reference_pp = 0.0
            return

        shape = self._build_shape(rr_interval_s, measured_hr)
        compliance = self.compliance_at(max(mean_pressure, floor_p))
        requested_pp = stroke_volume_ml * pulse_pressure_factor / compliance
        pp_budget = max(0.0, mean_pressure - floor_p) + 0.01 * min(mean_pressure, floor_p, 10.0)
        self._reference_pp = min(requested_pp, pp_budget / shape.mean)
        self._diastolic = max(floor_p, mean_pressure - self._reference_pp * shape.mean)
        self._mean_pressure = self._diastolic + self._reference_pp * shape.mean
        self._systolic = self._diastolic + self._reference_pp
        self._next_shape = shape
        self._reference_mean_rr_s = mean_rr_s
        flow_ml_s = stroke_volume_ml / mean_rr_s
        driving_p = max(0.0, mean_pressure - floor_p)
        raw_tau = driving_p / flow_ml_s * compliance if flow_ml_s > 1e-6 and driving_p > 0.5 else NO_FLOW_TAU_S
        self._runoff_tau_s = clamp(raw_tau, 0.25, 6.0)

    def _start_beat_raw(self, rr_interval_s: float, stroke_fraction: float, floor_p: float) -> None:
        """Rise from the previous beat's end pressure by this beat's stroke volume,
        then run off for this beat's R-R with the Windkessel time constant."""
        self._shape = self._next_shape
        self._beat_rr_s = rr_interval_s
        self._inv_beat_rr_s = 1.0 / rr_interval_s
        if self._mean_pressure <= 0.0:
            self._pulse_pressure = self._foot_pressure = self._end_pressure = self._windkessel_offset = 0.0
            return
        self._pulse_pressure = self._reference_pp * stroke_fraction
        if self._recovering_from_no_flow:
            self._recovering_from_no_flow = False
            self._foot_pressure = self._pressure
            self._windkessel_offset = self._pressure - self._diastolic
        elif self._end_pressure > 0.0:
            self._foot_pressure = max(floor_p, self._pressure if self._pressure > 0.0 else self._end_pressure)
        else:
            self._foot_pressure = self._diastolic
            self._windkessel_offset = 0.0
        self._windkessel_offset *= math.exp(-rr_interval_s / self._runoff_tau_s)
        if abs(self._windkessel_offset) < 1e-3:
            self._windkessel_offset = 0.0
        above_floor = max(0.0, self._diastolic - floor_p)
        runoff_exponent = clamp(
            -(rr_interval_s - self._reference_mean_rr_s) / self._runoff_tau_s,
            -20.0,
            1.5,
        )
        self._end_pressure = max(
            floor_p,
            floor_p
            + above_floor * math.exp(runoff_exponent)
            + self._windkessel_offset,
        )

    def _waveform_pressure_at(self, elapsed_s: float) -> float:
        delay_s = self._em_delay_s
        beat_rr = self._beat_rr_s
        inv_rr = self._inv_beat_rr_s
        if self._beat_pending:
            phase = (beat_rr - delay_s + elapsed_s) * inv_rr
        else:
            diff = elapsed_s - delay_s
            phase = diff * inv_rr if 0.0 <= diff < beat_rr else (diff * inv_rr) % 1.0
        if phase >= 1.0 - 1e-9:
            phase = 1.0 - 1e-9
        shape = self._shape
        if phase <= shape.dicrotic_phase:
            if phase <= shape.peak_phase:
                u = phase * shape.inv_peak
                s_val = u * u * u * (u * (6.0 * u - 15.0) + 10.0)
            elif phase <= shape.notch_phase:
                u = (phase - shape.peak_phase) * shape.inv_notch_span
                s_val = 1.0 + (shape.notch_height - 1.0) * (u * u * u * (u * (6.0 * u - 15.0) + 10.0))
            else:
                u = (phase - shape.notch_phase) * shape.inv_dicrotic_span
                s_val = shape.notch_height + (shape.dicrotic_height - shape.notch_height) * (
                    u * u * u * (u * (6.0 * u - 15.0) + 10.0)
                )
            p = self._foot_pressure + self._pulse_pressure * s_val
            return p if p > 0.0 else 0.0
        u = (phase - shape.dicrotic_phase) * shape.inv_diastolic_span
        raw = self._w_fast * _EXP(self._neg_k_fast * u) + self._w_slow * _EXP(self._neg_k_slow * u)
        decay = (raw - self._diastolic_end) * self._inv_diastolic_norm
        if decay <= 0.0:
            decay = 0.0
        elif decay >= 1.0:
            decay = 1.0
        p = (
            self._foot_pressure
            + self._pulse_pressure * (shape.dicrotic_height * decay)
            + (self._end_pressure - self._foot_pressure) * (1.0 - decay)
        )
        return p if p > 0.0 else 0.0

    def seed(
        self,
        sample: CardiacCycleSample,
        map_value: float,
        stroke_volume_ml: float,
        *,
        static_pressure: float = 0.0,
        pulse_pressure_factor: float = 1.0,
    ) -> ArterialPressureSample:
        """Seed steady-state arterial waveform parameters at the given cycle phase."""
        self._initialized = False
        self._recovering_from_no_flow = False
        self._end_pressure = 0.0
        self._windkessel_offset = 0.0
        self._beat_pending = False
        static_p = clamp_finite(static_pressure, 0.0, 1e4, 0.0)
        map_v = clamp_finite(map_value, 0.0, 1e4, 0.0)
        sv_v = clamp_finite(stroke_volume_ml, 0.0, 1e4, 0.0)
        pp_f = clamp_finite(pulse_pressure_factor, 0.0, 100.0, 1.0)
        self._pressure = static_p
        if not sample.organized or map_v <= 0.0 or sv_v <= 0.0:
            return self.step(
                sample,
                map_v,
                sv_v,
                dt=0.0,
                static_pressure=static_p,
                pulse_pressure_factor=pp_f,
            )
        self._update_reference_raw(
            map_v,
            sv_v,
            True,
            sample.rr_interval_s,
            sample.mean_rr_s,
            sample.measured_hr,
            pp_f,
            static_p,
        )
        self._start_beat_raw(sample.rr_interval_s, sample.stroke_fraction, static_p)
        delay_s = self.config.electromechanical_delay_s
        self._beat_pending = sample.elapsed_s < delay_s
        self._initialized = True
        self._pressure = pressure = float(self._waveform_pressure_at(sample.elapsed_s))
        return ArterialPressureSample(
            pressure=pressure,
            systolic=float(self._systolic),
            diastolic=float(self._diastolic),
            mean=float(self._mean_pressure),
        )

    def step_raw(
        self,
        organized: bool,
        beat_started: bool,
        elapsed_s: float,
        rr_interval_s: float,
        mean_rr_s: float,
        measured_hr: float,
        stroke_fraction: float,
        map_value: float,
        stroke_volume_ml: float,
        dt: float,
        static_pressure: float,
        pulse_pressure_factor: float,
    ) -> tuple[float, float, float, float]:
        """Fast scalar path with pre-validated inputs; returns (pressure, systolic, diastolic, mean)."""
        if not organized or map_value <= 0.0 or stroke_volume_ml <= 0.0:
            self._mean_pressure = self._systolic = self._diastolic = self._reference_pp = 0.0
            self._pulse_pressure = self._foot_pressure = self._end_pressure = self._windkessel_offset = 0.0
            self._beat_pending = False
            self._recovering_from_no_flow = True
            was_initialized = self._initialized
            self._initialized = True
            if not was_initialized and dt <= 0.0:
                pressure = static_pressure
            else:
                decay = math.exp(-dt / NO_FLOW_TAU_S) if dt > 0.0 else 1.0
                pressure = static_pressure + (self._pressure - static_pressure) * decay
            if pressure < 0.0:
                pressure = 0.0
            self._pressure = pressure
            return pressure, pressure, pressure, pressure

        delay_s = self._em_delay_s
        if not self._initialized or beat_started:
            self._update_reference_raw(
                map_value, stroke_volume_ml, True, rr_interval_s, mean_rr_s, measured_hr,
                pulse_pressure_factor, static_pressure,
            )
            self._beat_pending = True
        if self._beat_pending and (elapsed_s >= delay_s or not self._initialized):
            self._start_beat_raw(rr_interval_s, stroke_fraction, static_pressure)
            self._beat_pending = False
        self._initialized = True

        if self._recovering_from_no_flow:
            decay = _EXP(-dt / NO_FLOW_TAU_S) if dt > 0.0 else 1.0
            pressure = static_pressure + (self._pressure - static_pressure) * decay
            if pressure < 0.0:
                pressure = 0.0
            if self._mean_pressure <= 0.0:
                self._pressure = pressure
                return pressure, pressure, pressure, pressure
        else:
            beat_rr = self._beat_rr_s
            inv_rr = self._inv_beat_rr_s
            if self._beat_pending:
                phase = (beat_rr - delay_s + elapsed_s) * inv_rr
            else:
                diff = elapsed_s - delay_s
                phase = diff * inv_rr if 0.0 <= diff < beat_rr else (diff * inv_rr) % 1.0
            if phase >= 1.0 - 1e-9:
                phase = 1.0 - 1e-9
            shape = self._shape
            if phase <= shape.dicrotic_phase:
                if phase <= shape.peak_phase:
                    u = phase * shape.inv_peak
                    s_val = u * u * u * (u * (6.0 * u - 15.0) + 10.0)
                elif phase <= shape.notch_phase:
                    u = (phase - shape.peak_phase) * shape.inv_notch_span
                    s_val = 1.0 + (shape.notch_height - 1.0) * (u * u * u * (u * (6.0 * u - 15.0) + 10.0))
                else:
                    u = (phase - shape.notch_phase) * shape.inv_dicrotic_span
                    s_val = shape.notch_height + (shape.dicrotic_height - shape.notch_height) * (
                        u * u * u * (u * (6.0 * u - 15.0) + 10.0)
                    )
                pressure = self._foot_pressure + self._pulse_pressure * s_val
            else:
                u = (phase - shape.dicrotic_phase) * shape.inv_diastolic_span
                raw = self._w_fast * _EXP(self._neg_k_fast * u) + self._w_slow * _EXP(self._neg_k_slow * u)
                decay = (raw - self._diastolic_end) * self._inv_diastolic_norm
                if decay <= 0.0:
                    decay = 0.0
                elif decay >= 1.0:
                    decay = 1.0
                pressure = (
                    self._foot_pressure
                    + self._pulse_pressure * (shape.dicrotic_height * decay)
                    + (self._end_pressure - self._foot_pressure) * (1.0 - decay)
                )
            if pressure < 0.0:
                pressure = 0.0

        self._pressure = pressure
        return pressure, self._systolic, self._diastolic, self._mean_pressure

    def step(
        self,
        sample: CardiacCycleSample,
        map_value: float,
        stroke_volume_ml: float,
        *,
        dt: float = 0.0,
        static_pressure: float = 0.0,
        pulse_pressure_factor: float = 1.0,
    ) -> ArterialPressureSample:
        """Render the beat; without pulsatile flow, pressure runs off to static_pressure over dt."""
        if isinstance(dt, bool) or not math.isfinite(dt) or dt < 0.0:
            return ArterialPressureSample(self._pressure, self._systolic, self._diastolic, self._mean_pressure)
        static_pressure = clamp_finite(static_pressure, 0.0, 1e4, 0.0)
        map_value = clamp_finite(map_value, 0.0, 1e4, 0.0)
        stroke_volume_ml = clamp_finite(stroke_volume_ml, 0.0, 1e4, 0.0)
        pulse_pressure_factor = clamp_finite(pulse_pressure_factor, 0.0, 100.0, 1.0)
        p, sbp, dbp, mean_p = self.step_raw(
            sample.organized, sample.beat_started, sample.elapsed_s,
            sample.rr_interval_s, sample.mean_rr_s, sample.measured_hr, sample.stroke_fraction,
            map_value, stroke_volume_ml, dt, static_pressure, pulse_pressure_factor,
        )
        return ArterialPressureSample(p, sbp, dbp, mean_p)

    def step_compressions(self, sample: CardiacCycleSample, systolic: float, diastolic: float) -> ArterialPressureSample:
        """Render a compression pulse over the relaxation pressure between compressions."""
        phase = clamp_finite(sample.phase, 0.0, 1.0, 0.0)
        dbp_safe = clamp_finite(diastolic, 0.0, 1e4, max(0.0, self._pressure))
        sbp_safe = max(dbp_safe, clamp_finite(systolic, 0.0, 1e4, dbp_safe))
        pressure = compression_waveform_pressure(phase, sbp_safe, dbp_safe)
        # Stopping compressions releases pressure to the relaxation level.
        self._pressure = dbp_safe
        # Organized beats restart from their own diastolic pressure after compressions.
        self._initialized = self._recovering_from_no_flow = False
        self._end_pressure = self._windkessel_offset = 0.0
        mean = compression_mean_pressure(sbp_safe, dbp_safe)
        return ArterialPressureSample(float(pressure), float(sbp_safe), float(dbp_safe), float(mean))

    def note_compression_baseline(self, diastolic: float) -> None:
        """Keep the arterial runoff baseline at least at the compression relaxation pressure."""
        if not math.isfinite(diastolic):
            return
        baseline = max(0.0, float(diastolic))
        if baseline > self._pressure:
            self._pressure = baseline
            self._recovering_from_no_flow = True
            self._end_pressure = max(self._end_pressure, baseline)


class ArterialLineMonitor:
    """Apply fluid-filled line dynamics and average completed-beat numerics."""

    def __init__(
        self,
        natural_frequency_hz: float = 20.0,
        damping_ratio: float = 0.65,
        numeric_window_s: float = 5.0,
    ):
        self.natural_frequency_hz = finite_number("natural_frequency_hz", natural_frequency_hz)
        self.damping_ratio = finite_number("damping_ratio", damping_ratio)
        # Bedside monitors average pressure numerics over several seconds of beats.
        self.numeric_window_s = finite_number("numeric_window_s", numeric_window_s)
        if self.natural_frequency_hz <= 0.0:
            raise ValueError("natural_frequency_hz must be greater than zero")
        if self.damping_ratio < 0.0:
            raise ValueError("damping_ratio cannot be negative")
        if self.numeric_window_s <= 0.0:
            raise ValueError("numeric_window_s must be greater than zero")
        self._pressure = 0.0
        self._velocity = 0.0
        self._coefficient_cache: dict[tuple[float, float, float], tuple[float, ...]] = {}
        self._last_dt = -1.0
        self._last_freq = -1.0
        self._last_damp = -1.0
        self._last_coeffs: tuple[float, ...] = ()
        self._initialized = False
        self._previous_pressure = 0.0
        self._running_min = math.inf
        self._running_max = -math.inf
        self._best_upstroke = 0.0
        self._best_downstroke = 0.0
        self._pulse_confirmed = False
        self._upstroke_sbp = 0.0
        self._beat_integral = 0.0
        self._beat_duration = 0.0
        self._pending_min = math.inf
        self._pending_max = -math.inf
        self._pending_integral = 0.0
        self._pending_duration = 0.0
        self._recent_beats: deque[tuple[float, float, float, float]] = deque()
        self._beats_duration = 0.0
        self._beats_sbp_weighted = 0.0
        self._beats_dbp_weighted = 0.0
        self._beats_map_integral = 0.0
        self._window_slices: deque[tuple[float, float]] = deque()
        self._window_duration = 0.0
        self._window_integral = 0.0
        self._slice_integral = 0.0
        self._slice_duration = 0.0
        self._nonpulsatile_window_s = min(self.numeric_window_s, NONPULSATILE_MAP_WINDOW_S)
        self._since_last_pulse_s = 0.0
        self._pulsatile_rr_s = 0.0
        self._early_pulse_active = False
        self._awaiting_first_beat = False
        self._latest_sbp = math.nan
        self._latest_dbp = math.nan
        self._latest_map = 0.0
        self._nonpulsatile_map_dirty = False

    def _coefficients(self, dt: float) -> tuple[float, ...]:
        if (
            dt == self._last_dt
            and self.natural_frequency_hz == self._last_freq
            and self.damping_ratio == self._last_damp
        ):
            return self._last_coeffs
        cache_key = (float(dt), self.natural_frequency_hz, self.damping_ratio)
        cached = self._coefficient_cache.get(cache_key)
        if cached is not None:
            self._last_dt, self._last_freq, self._last_damp = cache_key
            self._last_coeffs = cached
            return cached

        omega = 2.0 * math.pi * self.natural_frequency_hz
        augmented = np.array(
            [
                [0.0, 1.0, 0.0],
                [-omega * omega, -2.0 * self.damping_ratio * omega, omega * omega],
                [0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        transition = expm(augmented * dt)
        coefficients = tuple(float(value) for value in transition[:2].flat)
        # Bound the cache for variable headless step sizes.
        if len(self._coefficient_cache) >= 16:
            self._coefficient_cache.pop(next(iter(self._coefficient_cache)))
        self._coefficient_cache[cache_key] = coefficients
        self._last_dt, self._last_freq, self._last_damp = cache_key
        self._last_coeffs = coefficients
        return coefficients

    def seed(
        self,
        sample: ArterialPressureSample,
        *,
        mid_beat: bool = False,
        rr_interval_s: float = 0.0,
    ) -> ArterialPressureSample:
        raw_p = float(sample.pressure)
        raw_pressure = raw_p if math.isfinite(raw_p) else 0.0
        pressure = max(0.0, raw_pressure)
        self._pressure = raw_pressure
        self._velocity = 0.0
        self._previous_pressure = pressure
        self._reset_beat(pressure)
        self._clear_pending()
        self._recent_beats.clear()
        self._beats_duration = 0.0
        self._beats_sbp_weighted = 0.0
        self._beats_dbp_weighted = 0.0
        self._beats_map_integral = 0.0
        self._window_slices.clear()
        self._window_duration = 0.0
        self._window_integral = 0.0
        self._slice_integral = 0.0
        self._slice_duration = 0.0
        self._pulsatile_rr_s = 0.0
        pulsatile = (
            math.isfinite(sample.systolic)
            and math.isfinite(sample.diastolic)
            and sample.systolic - sample.diastolic >= MIN_PULSE_PRESSURE_MMHG
        )
        raw_mean = float(sample.mean)
        mean = raw_mean if math.isfinite(raw_mean) else pressure
        if pulsatile:
            self._latest_sbp = max(0.0, float(sample.systolic))
            self._latest_dbp = max(0.0, float(sample.diastolic))
            self._latest_map = clamp(mean, self._latest_dbp, self._latest_sbp)
            self._since_last_pulse_s = 0.0
            if math.isfinite(rr_interval_s) and rr_interval_s > 0.0:
                self._pulsatile_rr_s = float(rr_interval_s)
        else:
            self._latest_sbp = math.nan
            self._latest_dbp = math.nan
            self._latest_map = max(0.0, mean)
            self._since_last_pulse_s = MAX_PULSE_TIMEOUT_S
        self._awaiting_first_beat = bool(mid_beat) and pulsatile
        self._nonpulsatile_map_dirty = False
        self._initialized = True
        return self.reading

    def _flush_slice(self) -> None:
        window_s = self._nonpulsatile_window_s
        slices = self._window_slices
        si = self._slice_integral
        sd = self._slice_duration
        slices.append((si, sd))
        total_dur = self._window_duration + sd
        total_int = self._window_integral + si
        self._slice_integral = 0.0
        self._slice_duration = 0.0
        while len(slices) > 1 and total_dur - slices[0][1] >= window_s - 1e-9:
            old_i, old_d = slices.popleft()
            total_int -= old_i
            total_dur -= old_d
        self._window_duration = total_dur
        self._window_integral = total_int

    def _continuous_map(self, fallback: float) -> float:
        window_s = self._nonpulsatile_window_s
        total_integral = self._window_integral + self._slice_integral
        total_duration = self._window_duration + self._slice_duration
        if total_duration <= 0.0:
            return fallback
        excess = total_duration - window_s
        for oldest_integral, oldest_duration in self._window_slices:
            if excess <= 0.0:
                break
            trim = min(1.0, excess / oldest_duration)
            total_integral -= oldest_integral * trim
            total_duration -= oldest_duration * trim
            excess -= oldest_duration * trim
        return total_integral / total_duration if total_duration > 0.0 else fallback

    def _clear_pending(self) -> None:
        self._pending_min = math.inf
        self._pending_max = -math.inf
        self._pending_integral = 0.0
        self._pending_duration = 0.0

    def _stash_pending_beat(self) -> None:
        if not math.isnan(self._latest_sbp) and self._beat_duration > 0.0:
            self._pending_min = min(self._pending_min, self._running_min)
            self._pending_max = max(self._pending_max, self._running_max)
            self._pending_integral += self._beat_integral
            self._pending_duration += self._beat_duration

    def _complete_beat(self, next_rr_s: float) -> None:
        if self._beat_duration + 1e-9 < MIN_BEAT_DURATION_S:
            self._stash_pending_beat()
            return
        if not self._pulse_confirmed:
            self._stash_pending_beat()
            self._pulsatile_rr_s = min(self._pulsatile_rr_s, next_rr_s)
            return
        beat_sbp = max(self._running_max, self._pending_max)
        beat_dbp = min(self._running_min, self._pending_min)
        total_integral = self._beat_integral + self._pending_integral
        total_duration = self._beat_duration + self._pending_duration
        self._clear_pending()
        beats = self._recent_beats
        beats.append((beat_sbp, beat_dbp, total_integral, total_duration))
        self._beats_duration += total_duration
        self._beats_sbp_weighted += beat_sbp * total_duration
        self._beats_dbp_weighted += beat_dbp * total_duration
        self._beats_map_integral += total_integral
        while len(beats) > 1 and self._beats_duration - beats[0][3] + 1e-9 >= self.numeric_window_s:
            old_sbp, old_dbp, old_int, old_dur = beats.popleft()
            self._beats_duration -= old_dur
            self._beats_sbp_weighted -= old_sbp * old_dur
            self._beats_dbp_weighted -= old_dbp * old_dur
            self._beats_map_integral -= old_int
        window_duration = self._beats_duration
        sbp_weighted = self._beats_sbp_weighted
        dbp_weighted = self._beats_dbp_weighted
        map_integral = self._beats_map_integral
        if len(beats) > 1 and window_duration > self.numeric_window_s:
            oldest_sbp, oldest_dbp, oldest_integral, oldest_duration = beats[0]
            excess = min(oldest_duration, window_duration - self.numeric_window_s)
            sbp_weighted -= oldest_sbp * excess
            dbp_weighted -= oldest_dbp * excess
            map_integral -= oldest_integral * (excess / oldest_duration)
            window_duration -= excess
        self._latest_sbp = sbp_weighted / window_duration
        self._latest_dbp = dbp_weighted / window_duration
        self._latest_map = map_integral / window_duration

    def _reset_beat(self, pressure: float) -> None:
        self._running_min = pressure
        self._running_max = pressure
        self._best_upstroke = 0.0
        self._best_downstroke = 0.0
        self._pulse_confirmed = False
        self._upstroke_sbp = pressure
        self._beat_integral = 0.0
        self._beat_duration = 0.0
        self._early_pulse_active = False

    def step(
        self,
        dt: float,
        cycle: CardiacCycleSample,
        sample: ArterialPressureSample,
    ) -> ArterialPressureSample:
        self.advance(dt, cycle, sample)
        return self.reading

    def advance_raw(
        self,
        dt: float,
        organized: bool,
        beat_started: bool,
        rr_interval_s: float,
        sample_pressure: float,
        coeffs: tuple[float, ...],
    ) -> float:
        """Advance filter and beat numerics using pre-fetched coefficients; return filtered pressure."""
        a00, a01, b0, a10, a11, b1 = coeffs
        previous, velocity = self._pressure, self._velocity
        sp = sample_pressure if -_INF < sample_pressure < _INF else previous
        p_raw = a00 * previous + a01 * velocity + b0 * sp
        self._pressure = p_raw
        self._velocity = a10 * previous + a11 * velocity + b1 * sp
        pressure = p_raw if p_raw > 0.0 else 0.0

        prev_p = self._previous_pressure
        step_integral = 0.5 * (prev_p + pressure) * dt
        self._slice_integral += step_integral
        self._slice_duration += dt
        if self._slice_duration >= _MAP_SLICE_S - 1e-12:
            self._flush_slice()
        self._since_last_pulse_s += dt

        if not organized:
            self._awaiting_first_beat = False
            self._reset_beat(pressure)
            self._clear_pending()
            self._pulsatile_rr_s = 0.0
        else:
            if self._awaiting_first_beat:
                if beat_started:
                    self._awaiting_first_beat = False
                    self._reset_beat(prev_p)
            elif beat_started:
                self._complete_beat(rr_interval_s)
                self._reset_beat(prev_p)
            if not self._awaiting_first_beat:
                self._beat_integral += step_integral
                self._beat_duration += dt
                if pressure < self._running_min:
                    self._running_min = pressure
                if pressure > self._running_max:
                    self._running_max = pressure
                if not self._pulse_confirmed:
                    upstroke = pressure - self._running_min
                    if upstroke > self._best_upstroke:
                        self._best_upstroke = upstroke
                        self._upstroke_sbp = pressure
                        self._best_downstroke = 0.0
                    elif self._best_upstroke >= MIN_PULSE_PRESSURE_MMHG:
                        downstroke = self._upstroke_sbp - pressure
                        if downstroke > self._best_downstroke:
                            self._best_downstroke = downstroke
                        if self._best_downstroke >= min(MIN_PULSE_PRESSURE_MMHG, 0.25 * self._best_upstroke):
                            self._pulse_confirmed = True
                            self._since_last_pulse_s = 0.0
                            self._pulsatile_rr_s = rr_interval_s
                            if self._latest_sbp != self._latest_sbp:
                                self._early_pulse_active = True

                if self._early_pulse_active and self._beat_duration > 0.0:
                    self._latest_sbp = self._running_max
                    self._latest_dbp = self._running_min
                    self._latest_map = self._beat_integral / self._beat_duration

        pulsatile_rr = self._pulsatile_rr_s
        if organized and pulsatile_rr > 0.0:
            t_cand = pulsatile_rr + _PULSE_ALLOWANCE_S
            if t_cand < NO_PULSE_TIMEOUT_S:
                timeout_s = NO_PULSE_TIMEOUT_S
            elif t_cand > MAX_PULSE_TIMEOUT_S:
                timeout_s = MAX_PULSE_TIMEOUT_S
            else:
                timeout_s = t_cand
        else:
            timeout_s = NO_PULSE_TIMEOUT_S
        if self._since_last_pulse_s + 1e-9 >= timeout_s:
            self._recent_beats.clear()
            self._beats_duration = 0.0
            self._beats_sbp_weighted = 0.0
            self._beats_dbp_weighted = 0.0
            self._beats_map_integral = 0.0
            self._clear_pending()
            self._pulsatile_rr_s = 0.0
            self._early_pulse_active = False
            self._latest_sbp = math.nan
            self._latest_dbp = math.nan

        if self._latest_sbp != self._latest_sbp:
            self._nonpulsatile_map_dirty = True
        else:
            self._nonpulsatile_map_dirty = False

        self._previous_pressure = pressure
        return pressure

    def advance(
        self,
        dt: float,
        cycle: CardiacCycleSample,
        sample: ArterialPressureSample,
    ) -> None:
        """Advance the filter and beat numerics without building a reading."""
        if isinstance(dt, bool) or dt <= 0.0 or not math.isfinite(dt):
            raise ValueError("arterial line dt must be finite and greater than zero")
        if not self._initialized:
            raise RuntimeError("arterial line must be seeded before stepping")

        if (
            dt == self._last_dt
            and self.natural_frequency_hz == self._last_freq
            and self.damping_ratio == self._last_damp
        ):
            coeffs = self._last_coeffs
        else:
            coeffs = self._coefficients(dt)
        self.advance_raw(dt, cycle.organized, cycle.beat_started, cycle.rr_interval_s, sample.pressure, coeffs)

    @property
    def pressure(self) -> float:
        """Latest filtered pressure, mmHg."""
        return float(self._previous_pressure)

    @property
    def reading(self) -> ArterialPressureSample:
        """Latest filtered pressure and completed-beat numerics."""
        if self._nonpulsatile_map_dirty:
            self._latest_map = self._continuous_map(self._previous_pressure)
            self._nonpulsatile_map_dirty = False
        return ArterialPressureSample(
            pressure=self.pressure,
            systolic=float(self._latest_sbp),
            diastolic=float(self._latest_dbp),
            mean=float(self._latest_map),
        )
