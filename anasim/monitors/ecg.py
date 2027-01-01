import math
from dataclasses import dataclass

import numpy as np

from anasim.core.enums import RhythmType
from anasim.core.utils import clamp01, clamp_finite
from anasim.physiology.toxicity import SILENT_BLOCK

from .cardiac_cycle import AGONAL_FAILURE, CardiacCycleSample

# Gaussian waves as (offset from R peak s, amplitude mV, width s). Durations stay
# fixed with rate; only the T wave follows the preceding R-R interval.
_P_WAVE = ((-0.165, 0.08, 0.030),)
_NARROW_QRS = ((-0.036, -0.12, 0.010), (0.0, 1.0, 0.013), (0.036, -0.20, 0.010))
_J_POINT_S = 0.05  # End of the narrow QRS after the R peak
_QTC_S = 0.40
_WAVE_CUTOFF_SIGMAS = 5.0

# Ischemic conduction failure is the coronary model's energy failure (0-1). P
# waves fade, then complexes widen and shrink and the T wave turns discordant,
# through junctional, idioventricular, and agonal rhythms. The ranges are
# teaching calibrations.
_P_FADE = (0.2, 0.5)
_QRS_WIDENING = (0.5, 0.95)
_MAX_STRETCH = 2.5  # QRS near 250 ms in agonal rhythm
_MIN_QRS_SCALE = 0.4
_DISCORDANT_T_MV = -0.4
JUNCTIONAL_FAILURE = 0.5
IDIOVENTRICULAR_FAILURE = 0.65  # QRS reaches 120 ms
_COMPRESSION_ARTIFACT_MV = 0.6
_INF = math.inf
_EXP = math.exp

# Displayed leads. V5 scales lead II's P, q, R, s, and T(-U) waves in 3-component
# q-R-s morphologies toward typical lateral precordial voltages (teaching calibration). Ischemic ST
# depression is not lead-specific in the model, so both leads show the same ST.
LEADS = ("II", "V5")
_LEAD_GAINS: dict[str, tuple[float, float, float, float, float]] = {
    "II": (1.0, 1.0, 1.0, 1.0, 1.0),
    "V5": (0.6, 0.8, 1.4, 0.6, 1.7),
}


def _ramp(value: float, bounds: tuple[float, float]) -> float:
    x = clamp01((value - bounds[0]) / (bounds[1] - bounds[0]))
    return x * x * (3.0 - 2.0 * x)


def _stretch(wide: float) -> float:
    return 1.0 + (_MAX_STRETCH - 1.0) * wide


def atrial_standstill_factor(hyperkalemia_block: float, magnesium_block: float) -> float:
    """Fraction (0-1) of atrial electrical/mechanical activity surviving hyperkalemia and hypermagnesemia."""
    return (
        (1.0 - clamp01(hyperkalemia_block / 0.4))
        * (1.0 - clamp01((magnesium_block - 0.55) / 0.40))
    )


def _t_wave(
    preceding_rr_s: float,
    wide: float,
    *,
    hypocalcemia_qtc_shift_s: float = 0.0,
) -> tuple[float, float]:
    """T-wave peak after the R peak and its width, s."""
    # Fridericia QT; the T peak sits about 60% of the way through it, after the QRS.
    rr = clamp_finite(preceding_rr_s, 0.12, 10.0, 0.8)
    rr_cbrt = rr ** (1.0 / 3.0)
    qt = _QTC_S * rr_cbrt
    peak = 0.62 * qt + (_stretch(wide) - 1.0) * _J_POINT_S
    width = 0.12 * qt * (1.0 + 0.5 * wide)
    if hypocalcemia_qtc_shift_s > 0.0:
        # Hypocalcemia selectively prolongs the isoelectric ST segment (Phase 2)
        # without widening the T wave (Surawicz 1967).
        st_shift = min(hypocalcemia_qtc_shift_s * rr_cbrt, max(0.0, 0.72 * rr - peak))
        peak += st_shift
    return peak, width


def displayed_rhythm(
    rhythm: RhythmType, conduction_failure: float, sodium_block: float = 0.0,
    *, hr: float | None = None, magnesium_block: float = 0.0,
    paced_mode: str = "off", paced_capture: bool = False,
    adenosine_av_block: float = 0.0,
) -> str:
    """Observed rhythm with ischemic slowing, sodium/magnesium/adenosine conduction block, pacing, or treated bradycardia."""
    if paced_capture:
        if not isinstance(paced_mode, str):
            raise ValueError(f"paced_mode must be a string, got {type(paced_mode).__name__}")
        if paced_mode != "off":
            return f"Paced ({paced_mode.upper()})"
    if rhythm in (RhythmType.VFIB, RhythmType.ASYSTOLE):
        return rhythm.value
    if sodium_block >= SILENT_BLOCK or magnesium_block >= SILENT_BLOCK:
        return RhythmType.ASYSTOLE.value
    if rhythm != RhythmType.VTACH and adenosine_av_block >= 0.72:
        return "AV block (pause)"
    if rhythm == RhythmType.VTACH:
        if hr is not None and hr < 40.0:
            if conduction_failure >= AGONAL_FAILURE or hr < 20.0:
                return "Agonal rhythm"
            return "Idioventricular rhythm"
        if hr is not None and hr < 100.0:
            return "Wide-complex rhythm"
        return rhythm.value
    if conduction_failure >= AGONAL_FAILURE:
        return "Agonal rhythm"
    if conduction_failure >= IDIOVENTRICULAR_FAILURE:
        return "Idioventricular rhythm"
    if sodium_block >= 0.2 or magnesium_block >= 0.2:
        return "Wide-complex rhythm"
    if rhythm == RhythmType.SVT and hr is not None and hr < 100.0:
        return "Junctional rhythm"
    if conduction_failure >= JUNCTIONAL_FAILURE and rhythm != RhythmType.AFIB:
        return "Junctional rhythm"
    if rhythm == RhythmType.SINUS_BRADY and hr is not None and hr >= 60.0:
        return RhythmType.SINUS.value
    return rhythm.value


@dataclass(frozen=True, slots=True)
class _Morphology:
    p: tuple[tuple[float, float, float], ...]
    qrs: tuple[tuple[float, float, float], ...]
    t_amplitude: float

    def waves(
        self,
        preceding_rr_s: float,
        p_scale: float = 1.0,
        wide: float = 0.0,
        peaked_t: float = 0.0,
        *,
        hyperk: float = 0.0,
        pr_shift_s: float = 0.0,
        hypok: float = 0.0,
        hypocalcemia_qtc_shift_s: float = 0.0,
    ) -> tuple[tuple[float, float, float], ...]:
        qrs_wide = max(wide, hyperk)
        stretch = _stretch(qrs_wide)
        # Ischemic/sodium-block wide complexes shrink and invert the T wave;
        # hyperkalemia widens the QRS into a tall positive sine-wave T complex.
        size = 1.0 - (1.0 - _MIN_QRS_SCALE) * wide - 0.25 * hyperk * (1.0 - wide)
        waves = tuple((offset - pr_shift_s, amplitude * p_scale, width) for offset, amplitude, width in self.p)
        waves += tuple((offset * stretch, amplitude * size, width * stretch) for offset, amplitude, width in self.qrs)
        if not self.t_amplitude:
            return waves
        peak, width = _t_wave(
            preceding_rr_s, qrs_wide, hypocalcemia_qtc_shift_s=hypocalcemia_qtc_shift_s,
        )
        width *= 1.0 - 0.35 * peaked_t * (1.0 - qrs_wide) + 0.55 * hyperk * (1.0 - wide)
        t_flat = 1.0 - 0.72 * hypok * (1.0 - qrs_wide) if hypok > 0.0 else 1.0
        base_t = self.t_amplitude * t_flat + 0.45 * peaked_t
        amplitude = base_t * (1.0 - wide) + _DISCORDANT_T_MV * size * wide
        result = waves + ((peak, amplitude, width),)
        if hypok > 0.0:
            # Hypokalemia flattens T and adds an upright post-T U wave without prolonging
            # true QT (Surawicz 1957, 1967; clinical U/T > 1 typically below ~2.7 mEq/L).
            # Calibrated peak ~95 ms past T end, crossing U/T = 1 near K = 2.57 mEq/L in sinus rhythm.
            u_amp = 0.14 * (hypok ** 1.1) * (1.0 - qrs_wide)
            if u_amp > 1e-6:
                rr = clamp_finite(preceding_rr_s, 0.12, 10.0, 0.8)
                u_peak = min(peak + 1.8 * width + 0.095, max(peak + 1.5 * width, rr - 0.22))
                result = result + ((u_peak, u_amp, 1.15 * width),)
        return result


_MORPHOLOGIES = {
    RhythmType.SINUS: _Morphology(_P_WAVE, _NARROW_QRS, 0.15),
    RhythmType.SINUS_BRADY: _Morphology(_P_WAVE, _NARROW_QRS, 0.15),
    # No P wave; step() adds fibrillatory baseline.
    RhythmType.AFIB: _Morphology((), _NARROW_QRS, 0.15),
    # Narrow QRS with the P wave buried.
    RhythmType.SVT: _Morphology((), ((-0.036, -0.10, 0.010), (0.0, 0.9, 0.013), (0.036, -0.15, 0.010)), 0.12),
    # Wide (>120 ms) monomorphic QRS with a discordant ST-T.
    RhythmType.VTACH: _Morphology((), ((0.0, 0.85, 0.035), (0.13, -0.35, 0.055)), 0.0),
}


def st_analyzable_scale(
    rhythm: RhythmType,
    conduction_failure: float,
    sodium_block: float = 0.0,
    hyperkalemia_block: float = 0.0,
    magnesium_block: float = 0.0,
    *,
    paced_wide_qrs: bool = False,
    adenosine_av_block: float = 0.0,
    hr: float | None = None,
) -> float:
    """Fraction (0-1) of ischemic ST deviation analyzable on the surface ECG."""
    if paced_wide_qrs:
        return 0.0
    if (hr is not None and hr <= 0.0) or (rhythm != RhythmType.VTACH and adenosine_av_block >= 0.72):
        return 0.0
    morphology = _MORPHOLOGIES.get(rhythm)
    if morphology is None or not morphology.t_amplitude:
        return 0.0
    if (
        conduction_failure <= _QRS_WIDENING[0]
        and sodium_block <= 0.0
        and hyperkalemia_block <= 0.0
        and magnesium_block <= 0.0
    ):
        return 1.0
    wide = max(
        _ramp(conduction_failure, _QRS_WIDENING),
        clamp01(sodium_block),
        clamp01(hyperkalemia_block),
        0.85 * clamp01(magnesium_block),
    )
    return 1.0 - wide


class _DriftingOscillator:
    """Sine whose frequency wanders around a mean, so the trace never repeats."""

    __slots__ = ("_a", "_last_dt", "_noise_sd", "_omega_dt", "freq_hz", "mean_hz", "phase", "sd_hz", "tau_s")

    def __init__(self, mean_hz: float, sd_hz: float, tau_s: float = 0.5):
        self.mean_hz = mean_hz
        self.sd_hz = sd_hz
        self.tau_s = tau_s
        self.freq_hz = mean_hz
        self.phase = 0.0
        self._last_dt = -1.0
        self._a = 0.0
        self._noise_sd = 0.0
        self._omega_dt = 0.0

    def step(self, dt: float, rng: np.random.Generator, _sin=math.sin) -> float:
        if dt != self._last_dt:
            if not (0.0 < dt < _INF):
                return _sin(self.phase)
            self._last_dt = dt
            a = dt / self.tau_s
            if a > 1.0:
                a = 1.0
            self._a = a
            self._noise_sd = self.sd_hz * math.sqrt(2.0 * a)
            self._omega_dt = 2.0 * math.pi * dt
        self.freq_hz += self._a * (self.mean_hz - self.freq_hz) + self._noise_sd * rng.standard_normal()
        f = self.freq_hz
        self.phase += (f if f > 0.1 else 0.1) * self._omega_dt
        return _sin(self.phase)


class ECGMonitor:
    """ECG from per-rhythm Gaussian waves placed in time around each R peak."""

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng if rng is not None else np.random.default_rng()
        # VF dominant frequency is about 5 Hz; f-waves run at 350-450/min.
        self._vf_main = _DriftingOscillator(5.0, 1.5, tau_s=0.3)
        self._vf_slow = _DriftingOscillator(2.8, 0.8, tau_s=0.3)
        self._vf_envelope = _DriftingOscillator(0.4, 0.15, tau_s=2.0)
        self._f_wave = _DriftingOscillator(6.5, 1.0, tau_s=0.3)
        self._f_envelope = _DriftingOscillator(0.3, 0.1, tau_s=2.0)
        self._rhythm: RhythmType | None = None
        self._rr_s = (0.0, 0.0, 0.0)
        self._next_lead_s = _INF
        self._latest_rr_s = 0.0
        self._waves: list[tuple[float, float, float, float, float]] = []
        self._waves_curr: list[tuple[float, float, float, float, float]] = []
        self._waves_next: list[tuple[float, float, float, float, float]] = []
        self._waves_min_t = _INF
        self._waves_max_t = -_INF
        self._tp_gap_start = _INF
        self._tp_gap_end = -_INF
        self._spike_times: list[float] = []
        self._st_window: tuple[float, float, float] | None = None
        self._st_scale = 1.0
        self._hypok_st_mv = 0.0
        self._vulnerable_window: tuple[float, float] | None = None
        self._vulnerable_key: tuple[RhythmType, float, float, float, float, bool, float, float] | None = None
        self._shock_artifact_s = 0.0
        self._last_paced_wide = False
        self._last_pacing_spikes: tuple[float, ...] = ()
        self._last_cond_failure = -1.0
        self._last_sodium_block = -1.0
        self._last_potassium = -1.0
        self._last_hyperk_block = -1.0
        self._last_magnesium_block = -1.0
        self._last_ionized_calcium = -1.0
        self._last_adenosine_av_block = -1.0
        self._adeno_p_elapsed_s: float | None = None
        self._dissoc_p_elapsed_s: float | None = None
        self._lead = "II"
        self._lead_gains = _LEAD_GAINS["II"]

    @property
    def lead(self) -> str:
        return self._lead

    @lead.setter
    def lead(self, value: str) -> None:
        if not isinstance(value, str) or value not in _LEAD_GAINS:
            raise ValueError(f"ECG lead must be one of: {', '.join(LEADS)}")
        if value != self._lead:
            self._lead = value
            self._lead_gains = _LEAD_GAINS[value]
            self._rhythm = None
            self._vulnerable_window = None
            self._vulnerable_key = None

    def trigger_shock_artifact(self) -> None:
        """Start a brief defibrillation discharge artifact and amplifier recovery transient."""
        self._shock_artifact_s = 0.25

    def _place_beats_raw(
        self, beat_started: bool, rr_interval_s: float, rhythm_type: RhythmType,
        conduction_failure: float, sodium_block: float,
        potassium: float = 4.0, hyperkalemia_block: float = 0.0, magnesium_block: float = 0.0,
        *, paced_wide_qrs: bool = False, pacing_spikes: tuple[float, ...] = (),
        ionized_calcium: float = 1.20,
        previous_rr_s: float | None = None,
        adenosine_av_block: float = 0.0,
    ) -> None:
        """Lay out the previous, current and next beat around the current R peak."""
        prev_in: float | None = (
            float(previous_rr_s)
            if (previous_rr_s is not None and math.isfinite(previous_rr_s) and previous_rr_s > 0.0)
            else None
        )
        if self._rhythm is not rhythm_type:
            prev_rr = prev_in if prev_in is not None else rr_interval_s
            self._rr_s = (prev_rr, prev_rr, rr_interval_s)
        elif beat_started:
            prev_rr = prev_in if prev_in is not None else self._latest_rr_s
            self._rr_s = (self._rr_s[1], prev_rr, rr_interval_s)
        else:
            prev_rr = prev_in if prev_in is not None else self._rr_s[1]
            self._rr_s = (self._rr_s[0], prev_rr, rr_interval_s)
        self._rhythm = rhythm_type

        morphology = _MORPHOLOGIES[rhythm_type]
        hyperk = 0.0 if rhythm_type == RhythmType.VTACH else clamp01(hyperkalemia_block)
        mg = 0.0 if rhythm_type == RhythmType.VTACH else clamp01(magnesium_block)
        k_safe = clamp_finite(potassium, 0.0, 20.0, 4.0)
        ica_safe = clamp_finite(ionized_calcium, 0.0, 10.0, 1.20)
        hypok = 0.0 if rhythm_type == RhythmType.VTACH else clamp01((3.5 - k_safe) / 1.5)
        # Teaching calibration bounded by Surawicz 1967 (pure hypocalcemic QTc <= 140%
        # of baseline) and human citrate-apheresis QTc excursions in Laspina 2002.
        hypoca_qtc_shift_s = (
            0.0
            if rhythm_type == RhythmType.VTACH or ica_safe >= 1.10
            else min(0.16, 0.090 * (1.10 - ica_safe))
        )
        p_scale = (1.0 - _ramp(conduction_failure, _P_FADE)) * atrial_standstill_factor(hyperk, mg)
        has_atrial_spike = any(-0.26 <= off <= -0.18 for off in pacing_spikes)
        has_ventricular_spike = any(-0.14 <= off <= -0.05 for off in pacing_spikes)
        if paced_wide_qrs and not has_atrial_spike:
            # Ventricular-only (VVI/VOO) capture suppresses synchronized P waves.
            p_scale = 0.0
        # Dual-chamber pacing (DDD/DOO) maintains a fixed electronic A-V delay
        # regardless of intrinsic AV-nodal PR prolongation.
        adeno_pr = (
            0.12 * clamp01(adenosine_av_block / 0.72)
            if (adenosine_av_block > 0.0 and rhythm_type != RhythmType.VTACH)
            else 0.0
        )
        pr_shift_s = (
            0.0
            if (has_atrial_spike and has_ventricular_spike)
            else max(0.10 * clamp01(hyperk / 0.4), 0.14 * clamp01(mg / 0.50), adeno_pr)
        )
        ischemic_wide = max(
            _ramp(conduction_failure, _QRS_WIDENING),
            clamp01(sodium_block),
            0.85 * mg,
            0.65 if paced_wide_qrs else 0.0,
        )
        qrs_wide = max(ischemic_wide, hyperk)
        peaked_t = clamp01((k_safe - 5.3) / 2.2)
        rr_into_prev, rr_into_current, rr_to_next = self._rr_s
        # A wide complex or ventricular-paced beat carries discordant repolarization in place of ischemic ST depression.
        self._st_scale = 0.0 if paced_wide_qrs else (1.0 - qrs_wide)
        self._hypok_st_mv = 0.09 * (hypok ** 1.2) if hypok > 0.0 else 0.0
        self._st_window = None
        self._vulnerable_window = None
        cond_safe = clamp01(conduction_failure)
        sod_safe = clamp01(sodium_block)
        self._vulnerable_key = (
            rhythm_type,
            cond_safe if cond_safe > _QRS_WIDENING[0] else 0.0,
            sod_safe,
            hyperk,
            mg,
            bool(paced_wide_qrs),
            ica_safe if ica_safe < 1.10 else 1.20,
            round(rr_into_current, 6),
        )
        if morphology.t_amplitude:
            peak, width = _t_wave(
                rr_into_current, qrs_wide, hypocalcemia_qtc_shift_s=hypoca_qtc_shift_s,
            )
            self._st_window = (_J_POINT_S * _stretch(qrs_wide), peak - 2.0 * width, peak + 2.5 * width)
            # The vulnerable period's width is a teaching calibration.
            self._vulnerable_window = (peak - width, peak + width)
        elif rhythm_type == RhythmType.VTACH:
            self._vulnerable_window = (0.075, 0.185)
        beats = ((-rr_into_current, rr_into_prev), (0.0, rr_into_current), (rr_to_next, rr_to_next))
        waves: list[tuple[float, float, float, float, float]] = []
        waves_curr: list[tuple[float, float, float, float, float]] = []
        waves_next: list[tuple[float, float, float, float, float]] = []
        spike_times: list[float] = []
        min_t = _INF
        max_t = -_INF
        curr_max_t = -_INF
        next_min_t = _INF
        n_p = len(morphology.p)
        n_qrs = len(morphology.qrs)
        p_gain, q_gain, r_gain, s_gain, t_gain = self._lead_gains
        # Lead gains apply to 3-component q-R-s morphologies; monomorphic VTACH (2-component) keeps lead II shape.
        gains = (
            (p_gain,) * n_p + ((q_gain, r_gain, s_gain) if n_qrs == 3 else (1.0,) * n_qrs)
            if self._lead != "II"
            else None
        )
        cached_prec_rr = -1.0
        cached_beat_waves: tuple[tuple[float, float, float], ...] = ()
        shift_aai = has_atrial_spike and not has_ventricular_spike
        for r_time, preceding_rr in beats:
            is_next = r_time > 0.0
            if preceding_rr != cached_prec_rr:
                cached_prec_rr = preceding_rr
                cached_beat_waves = morphology.waves(
                    preceding_rr,
                    p_scale,
                    ischemic_wide,
                    peaked_t,
                    hyperk=hyperk,
                    pr_shift_s=pr_shift_s,
                    hypok=hypok,
                    hypocalcemia_qtc_shift_s=hypoca_qtc_shift_s,
                )
            for index, (offset, amplitude, width) in enumerate(cached_beat_waves):
                if gains is not None:
                    amplitude *= gains[index] if index < len(gains) else t_gain
                center = r_time + offset
                cutoff = _WAVE_CUTOFF_SIGMAS * width
                low = center - cutoff
                high = center + cutoff
                if high > 0.0 and low < rr_to_next:
                    entry = (low, high, center, amplitude, -0.5 / (width * width))
                    waves.append(entry)
                    if low < min_t:
                        min_t = low
                    if high > max_t:
                        max_t = high
                    if is_next:
                        waves_next.append(entry)
                        if low < next_min_t:
                            next_min_t = low
                    else:
                        waves_curr.append(entry)
                        if high > curr_max_t:
                            curr_max_t = high
            # Shift all pacing spikes uniformly ahead of the P-wave for atrial-only
            # pacing (AAI, including N:1 exit-block spikes) so fixed-rate inter-spike
            # intervals stay uniform while intrinsic AV conduction prolongs PR.
            for spike_offset in pacing_spikes:
                adj_offset = spike_offset - pr_shift_s if shift_aai else spike_offset
                spike_times.append(r_time + adj_offset)
        next_lead = max(0.0, rr_to_next - next_min_t) if next_min_t < _INF else _INF
        if pacing_spikes:
            min_spike_off = min(pacing_spikes) - (pr_shift_s if shift_aai else 0.0)
            if -min_spike_off > next_lead:
                next_lead = -min_spike_off
        self._next_lead_s = next_lead + 1e-9
        self._latest_rr_s = rr_to_next
        self._last_cond_failure = conduction_failure if conduction_failure > _P_FADE[0] else 0.0
        self._last_sodium_block = sodium_block if sodium_block > 0.0 else 0.0
        self._last_potassium = potassium if (potassium < 3.5 or potassium > 5.3) else 4.0
        self._last_hyperk_block = hyperkalemia_block if hyperkalemia_block > 0.0 else 0.0
        self._last_magnesium_block = magnesium_block if magnesium_block > 0.0 else 0.0
        self._last_ionized_calcium = ionized_calcium if ionized_calcium < 1.10 else 1.20
        self._last_adenosine_av_block = adenosine_av_block if adenosine_av_block > 0.0 else 0.0
        self._waves = waves
        self._waves_curr = waves_curr
        self._waves_next = waves_next
        self._waves_min_t = min_t
        self._waves_max_t = max_t
        self._tp_gap_start = curr_max_t
        self._tp_gap_end = next_min_t
        self._spike_times = spike_times

    def invalidate_cached_window(self) -> None:
        """Clear cached waveform-derived T-wave vulnerability window (used on lightweight steps)."""
        self._rhythm = None
        self._vulnerable_window = None
        self._vulnerable_key = None
        self._adeno_p_elapsed_s = None
        self._dissoc_p_elapsed_s = None

    @staticmethod
    def _resolve_adeno_p_hr(atrial_hr: float | None, rr_interval_s: float) -> float:
        if atrial_hr is not None:
            if not math.isfinite(atrial_hr) or atrial_hr <= 0.0:
                return 0.0
            return 20.0 if atrial_hr < 20.0 else (260.0 if atrial_hr > 260.0 else atrial_hr)
        if rr_interval_s > 0.0 and math.isfinite(rr_interval_s):
            raw_hr = 60.0 / rr_interval_s
            return 30.0 if raw_hr < 30.0 else (200.0 if raw_hr > 200.0 else raw_hr)
        return 60.0

    def _adeno_p_wave_mv(
        self,
        phase: float,
        p_period: float,
        conduction_failure: float,
        hyperkalemia_block: float,
        magnesium_block: float,
    ) -> float:
        """Evaluate non-conducted Gaussian P wave during adenosine complete AV block."""
        p_scale = (
            (1.0 - _ramp(conduction_failure, _P_FADE))
            * atrial_standstill_factor(clamp01(hyperkalemia_block), clamp01(magnesium_block))
        )
        if p_scale <= 0.0:
            return 0.0
        d = phase if phase <= 0.5 * p_period else phase - p_period
        if -0.15 < d < 0.15:
            return 0.08 * self._lead_gains[0] * p_scale * _EXP(-0.5 * (d / 0.030) ** 2)
        return 0.0

    def _eval_dissociated_p_wave(
        self,
        rhythm_type: RhythmType,
        paced_wide_qrs: bool,
        pacing_spikes: tuple[float, ...],
        sodium_block: float,
        magnesium_block: float,
        atrial_hr: float | None,
        conduction_failure: float,
        hyperkalemia_block: float,
        *,
        dt: float | None,
    ) -> float:
        """Evaluate (and when dt is provided, advance) independent sinus P waves during VVI/VOO pacing."""
        if not (
            paced_wide_qrs
            and rhythm_type in (RhythmType.SINUS, RhythmType.SINUS_BRADY)
            and not any(-0.26 <= off <= -0.18 for off in pacing_spikes)
            and sodium_block < SILENT_BLOCK
            and magnesium_block < SILENT_BLOCK
            and atrial_hr is not None
            and math.isfinite(atrial_hr)
            and atrial_hr > 0.0
        ):
            if dt is not None:
                self._dissoc_p_elapsed_s = None
            return 0.0
        p_hr = 20.0 if atrial_hr < 20.0 else (260.0 if atrial_hr > 260.0 else atrial_hr)
        p_period = 60.0 / p_hr
        if dt is None:
            if self._dissoc_p_elapsed_s is None:
                return 0.0
            phase = self._dissoc_p_elapsed_s % p_period
        else:
            phase = (
                min(0.285, 0.5 * p_period)
                if self._dissoc_p_elapsed_s is None
                else (self._dissoc_p_elapsed_s + dt) % p_period
            )
            self._dissoc_p_elapsed_s = phase
        return self._adeno_p_wave_mv(phase, p_period, conduction_failure, hyperkalemia_block, magnesium_block)

    def vulnerable_for_state(
        self,
        cycle: CardiacCycleSample,
        *,
        conduction_failure: float = 0.0,
        sodium_block: float = 0.0,
        hyperkalemia_block: float = 0.0,
        magnesium_block: float = 0.0,
        paced_wide_qrs: bool = False,
        ionized_calcium: float = 1.20,
    ) -> bool:
        """Whether an unsynchronized shock falls on the T peak, including without waveform steps."""
        if not cycle.organized:
            return False
        hyperk = 0.0 if cycle.rhythm_type == RhythmType.VTACH else clamp01(hyperkalemia_block)
        mg = 0.0 if cycle.rhythm_type == RhythmType.VTACH else clamp01(magnesium_block)
        cond_safe = clamp01(conduction_failure)
        sod_safe = clamp01(sodium_block)
        ica_safe = clamp_finite(ionized_calcium, 0.0, 10.0, 1.20)
        rr_for_t = (
            cycle.previous_rr_s
            if (cycle.previous_rr_s is not None and math.isfinite(cycle.previous_rr_s) and cycle.previous_rr_s > 0.0)
            else cycle.rr_interval_s
        )
        req_key = (
            cycle.rhythm_type,
            cond_safe if cond_safe > _QRS_WIDENING[0] else 0.0,
            sod_safe,
            hyperk,
            mg,
            bool(paced_wide_qrs),
            ica_safe if ica_safe < 1.10 else 1.20,
            round(rr_for_t, 6),
        )
        if (
            cycle.rhythm_type == self._rhythm
            and self._vulnerable_window is not None
            and self._vulnerable_key == req_key
        ):
            return self._vulnerable_window[0] <= cycle.elapsed_s <= self._vulnerable_window[1]
        morphology = _MORPHOLOGIES.get(cycle.rhythm_type)
        if morphology is None:
            return False
        if morphology.t_amplitude:
            ischemic_wide = max(
                _ramp(cond_safe, _QRS_WIDENING),
                sod_safe,
                0.85 * mg,
                0.65 if paced_wide_qrs else 0.0,
            )
            qrs_wide = max(ischemic_wide, hyperk)
            hypoca_qtc_shift_s = 0.0 if ica_safe >= 1.10 else min(0.16, 0.090 * (1.10 - ica_safe))
            peak, width = _t_wave(
                rr_for_t, qrs_wide, hypocalcemia_qtc_shift_s=hypoca_qtc_shift_s,
            )
            return peak - width <= cycle.elapsed_s <= peak + width
        if cycle.rhythm_type == RhythmType.VTACH:
            return 0.075 <= cycle.elapsed_s <= 0.185
        return False

    def _st_profile(self, t: float) -> float:
        """Horizontal from the J point, then back to baseline through the T wave."""
        win = self._st_window
        if win is None:
            return 0.0
        j_point, t_onset, t_end = win
        j_lo = j_point - 0.01
        if t <= j_lo or t >= t_end:
            return 0.0
        if t < j_point + 0.01:
            x1 = (t - j_lo) * 50.0
            r1 = x1 * x1 * (3.0 - 2.0 * x1)
        else:
            r1 = 1.0
        if t <= t_onset:
            return r1
        x2 = (t - t_onset) / (t_end - t_onset)
        return r1 * (1.0 - x2 * x2 * (3.0 - 2.0 * x2))

    def step_invariants_changed(
        self,
        rhythm_type: RhythmType,
        conduction_failure: float,
        sodium_block: float,
        potassium: float,
        hyperkalemia_block: float,
        magnesium_block: float,
        paced_wide_qrs: bool,
        pacing_spikes: tuple[float, ...],
        ionized_calcium: float,
        adenosine_av_block: float,
    ) -> bool:
        """Check once per simulation step whether step-invariant ECG morphology inputs changed."""
        return (
            rhythm_type is not self._rhythm
            or paced_wide_qrs is not self._last_paced_wide
            or (
                conduction_failure != self._last_cond_failure
                and (conduction_failure > _P_FADE[0] or self._last_cond_failure > 0.0)
            )
            or (
                sodium_block != self._last_sodium_block
                and (sodium_block > 0.0 or self._last_sodium_block > 0.0)
            )
            or (
                potassium != self._last_potassium
                and (potassium < 3.5 or potassium > 5.3 or self._last_potassium != 4.0)
            )
            or (
                hyperkalemia_block != self._last_hyperk_block
                and (hyperkalemia_block > 0.0 or self._last_hyperk_block > 0.0)
            )
            or (
                magnesium_block != self._last_magnesium_block
                and (magnesium_block > 0.0 or self._last_magnesium_block > 0.0)
            )
            or (
                ionized_calcium != self._last_ionized_calcium
                and (ionized_calcium < 1.10 or self._last_ionized_calcium < 1.10)
            )
            or (
                adenosine_av_block != self._last_adenosine_av_block
                and (adenosine_av_block > 0.0 or self._last_adenosine_av_block > 0.0)
            )
            or (pacing_spikes is not self._last_pacing_spikes and pacing_spikes != self._last_pacing_spikes)
        )

    def step_raw(
        self,
        dt: float,
        organized: bool,
        beat_started: bool,
        elapsed_s: float,
        rr_interval_s: float,
        rhythm_type: RhythmType,
        st_depression_mv: float,
        conduction_failure: float,
        sodium_block: float,
        potassium: float,
        hyperkalemia_block: float,
        magnesium_block: float,
        paced_wide_qrs: bool,
        pacing_spikes: tuple[float, ...],
        noise_u: float | None = None,
        extra_artifact: float = 0.0,
        ionized_calcium: float = 1.20,
        previous_rr_s: float | None = None,
        adenosine_av_block: float = 0.0,
        invariants_dirty: bool | None = None,
        atrial_hr: float | None = None,
        *,
        atrial_paced_spike: bool = False,
    ) -> float:
        """Fast scalar path for batched and single-sample monitor steps."""
        artifact = extra_artifact
        shock_spike: float | None = None
        if self._shock_artifact_s > 0.0:
            elapsed_shock = 0.25 - self._shock_artifact_s
            self._shock_artifact_s = max(0.0, self._shock_artifact_s - dt)
            if elapsed_shock < 0.03:
                shock_spike = 2.5 if elapsed_shock < 0.015 else -1.8
            else:
                artifact += -0.8 * math.exp(-(elapsed_shock - 0.03) / 0.06)
        if rhythm_type is RhythmType.ASYSTOLE or (rhythm_type is not RhythmType.VFIB and not organized):
            self._rhythm = None
            self._vulnerable_window = None
            self._vulnerable_key = None
            self._dissoc_p_elapsed_s = None
            f_wave_val = 0.0
            if (
                rhythm_type in (RhythmType.SINUS, RhythmType.SINUS_BRADY, RhythmType.SVT)
                and adenosine_av_block >= 0.72
                and sodium_block < SILENT_BLOCK
                and magnesium_block < SILENT_BLOCK
            ):
                # Adenosine blocks the AV-node N-zone while preserving atrial depolarization,
                # so regular non-conducted P waves march through ventricular standstill
                # (Belardinelli 1989; DiMarco 1983, 1985; Favale 1985; Rankin 1989; Glatter 1999).
                p_hr = self._resolve_adeno_p_hr(atrial_hr, rr_interval_s)
                if p_hr <= 0.0:
                    self._adeno_p_elapsed_s = None
                    if shock_spike is not None:
                        return shock_spike
                else:
                    p_period = 60.0 / p_hr
                    if atrial_paced_spike:
                        self._adeno_p_elapsed_s = max(0.0, p_period - 0.045)
                    elif self._adeno_p_elapsed_s is None:
                        self._adeno_p_elapsed_s = min(0.285, 0.5 * p_period)
                    else:
                        self._adeno_p_elapsed_s = (self._adeno_p_elapsed_s + dt) % p_period
                    if shock_spike is not None:
                        return shock_spike
                    f_wave_val = self._adeno_p_wave_mv(
                        self._adeno_p_elapsed_s, p_period,
                        conduction_failure, hyperkalemia_block, magnesium_block,
                    )
            else:
                self._adeno_p_elapsed_s = None
                if shock_spike is not None:
                    return shock_spike
                if rhythm_type is RhythmType.AFIB and adenosine_av_block >= 0.72:
                    # Transient AV block pauses QRS complexes while unmasking atrial f-waves.
                    f_amplitude = 0.05 * self._lead_gains[0] * (1.0 + 0.4 * self._f_envelope.step(dt, self.rng))
                    f_wave_val = f_amplitude * self._f_wave.step(dt, self.rng)
            u = self.rng.random() if noise_u is None else noise_u
            return f_wave_val + u * 0.02 - 0.01 + artifact

        self._adeno_p_elapsed_s = None
        if rhythm_type is RhythmType.VFIB:
            self._rhythm = None
            self._vulnerable_window = None
            self._vulnerable_key = None
            self._dissoc_p_elapsed_s = None
            # Coarse VF becomes fine as the myocardium exhausts its energy.
            cond_f = clamp01(conduction_failure)
            amplitude = 0.3 * (1.0 - 0.85 * cond_f) * (1.0 + 0.35 * self._vf_envelope.step(dt, self.rng))
            val = amplitude * (self._vf_main.step(dt, self.rng) + 0.5 * self._vf_slow.step(dt, self.rng))
            return shock_spike if shock_spike is not None else val + self.rng.random() * 0.10 - 0.05 + artifact

        rr_s = self._rr_s
        rr2 = rr_s[2]
        rr_changed = rr_interval_s != rr2 and abs(rr_interval_s - rr2) > 1e-6
        needs_place = (
            beat_started
            or (
                rr_changed
                and elapsed_s
                >= (rr_interval_s if rr_interval_s < rr2 else rr2)
                - self._next_lead_s
                - (0.5 * (dt if dt > 1e-4 else 1e-4) if pacing_spikes else 0.0)
            )
            or (
                previous_rr_s is not None
                and previous_rr_s != rr_s[1]
                and 0.0 < previous_rr_s < _INF
                and abs(previous_rr_s - rr_s[1]) > 1e-6
            )
            or (
                self.step_invariants_changed(
                    rhythm_type, conduction_failure, sodium_block, potassium,
                    hyperkalemia_block, magnesium_block, paced_wide_qrs,
                    pacing_spikes, ionized_calcium, adenosine_av_block,
                )
                if invariants_dirty is None
                else invariants_dirty
            )
        )
        if needs_place:
            self._last_paced_wide = paced_wide_qrs
            self._last_pacing_spikes = pacing_spikes
            self._place_beats_raw(
                beat_started, rr_interval_s, rhythm_type,
                conduction_failure, sodium_block, potassium, hyperkalemia_block, magnesium_block,
                paced_wide_qrs=paced_wide_qrs, pacing_spikes=pacing_spikes,
                ionized_calcium=ionized_calcium,
                previous_rr_s=previous_rr_s,
                adenosine_av_block=adenosine_av_block,
            )
        elif rr_changed:
            self._latest_rr_s = rr_interval_s

        if shock_spike is not None:
            return shock_spike

        val = 0.0
        if self._waves_min_t < elapsed_s < self._waves_max_t:
            tp_start = self._tp_gap_start
            tp_end = self._tp_gap_end
            if elapsed_s < tp_start:
                waves_scan = self._waves_curr if elapsed_s <= tp_end else self._waves
                _exp = _EXP
                for low, high, center, amplitude, neg_half_inv_var in waves_scan:
                    if low < elapsed_s < high:
                        offset = elapsed_s - center
                        val += amplitude * _exp(neg_half_inv_var * offset * offset)
            elif elapsed_s > tp_end:
                _exp = _EXP
                for low, high, center, amplitude, neg_half_inv_var in self._waves_next:
                    if low < elapsed_s < high:
                        offset = elapsed_s - center
                        val += amplitude * _exp(neg_half_inv_var * offset * offset)
        if self._spike_times:
            half_dt = 0.5 * (dt if dt > 1e-4 else 1e-4)
            t_low = elapsed_s - half_dt
            t_high = elapsed_s + half_dt
            for s_center in self._spike_times:
                if t_low <= s_center < t_high:
                    val += 1.45
        if st_depression_mv != 0.0 or self._hypok_st_mv > 0.0:
            safe_st = (
                st_depression_mv
                if 0.0 <= st_depression_mv <= 100.0
                else clamp_finite(st_depression_mv, 0.0, 100.0, 0.0)
            )
            total_st_mv = safe_st + self._hypok_st_mv
            if total_st_mv > 0.0:
                val -= total_st_mv * self._st_scale * self._st_profile(elapsed_s)

        if rhythm_type is RhythmType.AFIB:
            self._dissoc_p_elapsed_s = None
            f_amplitude = 0.05 * self._lead_gains[0] * (1.0 + 0.4 * self._f_envelope.step(dt, self.rng))
            val += f_amplitude * self._f_wave.step(dt, self.rng)
        elif paced_wide_qrs:
            # Ventricular-only pacing (VVI/VOO) preserves intrinsic sinus P waves marching independently (AV dissociation).
            val += self._eval_dissociated_p_wave(
                rhythm_type, paced_wide_qrs, pacing_spikes, sodium_block, magnesium_block,
                atrial_hr, conduction_failure, hyperkalemia_block, dt=dt,
            )
        else:
            self._dissoc_p_elapsed_s = None

        u = self.rng.random() if noise_u is None else noise_u
        return val + u * 0.03 - 0.015 + artifact

    def preview_voltage(
        self,
        cycle: CardiacCycleSample,
        st_depression_mv: float = 0.0,
        *,
        conduction_failure: float = 0.0,
        sodium_block: float = 0.0,
        potassium: float = 4.0,
        hyperkalemia_block: float = 0.0,
        magnesium_block: float = 0.0,
        ionized_calcium: float = 1.20,
        paced_wide_qrs: bool = False,
        pacing_spikes: tuple[float, ...] = (),
        adenosine_av_block: float = 0.0,
        atrial_hr: float | None = None,
    ) -> float:
        """Evaluate the instantaneous ECG voltage for the current lead without advancing timers or RNG."""
        rhythm_type = cycle.rhythm_type
        if rhythm_type is RhythmType.ASYSTOLE or rhythm_type is RhythmType.VFIB or not cycle.organized:
            if (
                not cycle.organized
                and rhythm_type in (RhythmType.SINUS, RhythmType.SINUS_BRADY, RhythmType.SVT)
                and adenosine_av_block >= 0.72
                and sodium_block < SILENT_BLOCK
                and magnesium_block < SILENT_BLOCK
                and self._adeno_p_elapsed_s is not None
            ):
                p_hr = self._resolve_adeno_p_hr(atrial_hr, cycle.rr_interval_s)
                if p_hr <= 0.0:
                    return 0.0
                p_period = 60.0 / p_hr
                return float(self._adeno_p_wave_mv(
                    self._adeno_p_elapsed_s % p_period,
                    p_period,
                    clamp_finite(conduction_failure, 0.0, 1.0, 0.0),
                    hyperkalemia_block,
                    magnesium_block,
                ))
            return 0.0
        spikes = tuple(pacing_spikes) if pacing_spikes else ()
        self._last_paced_wide = bool(paced_wide_qrs)
        self._last_pacing_spikes = spikes
        cond_safe = clamp_finite(conduction_failure, 0.0, 1.0, 0.0)
        self._place_beats_raw(
            False,
            cycle.rr_interval_s,
            rhythm_type,
            cond_safe,
            sodium_block,
            potassium,
            hyperkalemia_block,
            magnesium_block,
            paced_wide_qrs=bool(paced_wide_qrs),
            pacing_spikes=spikes,
            ionized_calcium=ionized_calcium,
            previous_rr_s=cycle.previous_rr_s,
            adenosine_av_block=adenosine_av_block,
        )
        elapsed_s = cycle.elapsed_s
        val = 0.0
        if self._waves_min_t < elapsed_s < self._waves_max_t:
            tp_start = self._tp_gap_start
            tp_end = self._tp_gap_end
            if elapsed_s < tp_start:
                waves_scan = self._waves_curr if elapsed_s <= tp_end else self._waves
                _exp = _EXP
                for low, high, center, amplitude, neg_half_inv_var in waves_scan:
                    if low < elapsed_s < high:
                        offset = elapsed_s - center
                        val += amplitude * _exp(neg_half_inv_var * offset * offset)
            elif elapsed_s > tp_end:
                _exp = _EXP
                for low, high, center, amplitude, neg_half_inv_var in self._waves_next:
                    if low < elapsed_s < high:
                        offset = elapsed_s - center
                        val += amplitude * _exp(neg_half_inv_var * offset * offset)
        if st_depression_mv != 0.0 or self._hypok_st_mv > 0.0:
            safe_st = (
                st_depression_mv
                if 0.0 <= st_depression_mv <= 100.0
                else clamp_finite(st_depression_mv, 0.0, 100.0, 0.0)
            )
            total_st_mv = safe_st + self._hypok_st_mv
            if total_st_mv > 0.0:
                val -= total_st_mv * self._st_scale * self._st_profile(elapsed_s)
        if paced_wide_qrs:
            val += self._eval_dissociated_p_wave(
                rhythm_type, paced_wide_qrs, spikes, sodium_block, magnesium_block,
                atrial_hr, cond_safe, hyperkalemia_block, dt=None,
            )
        return float(val)

    def step(self, dt: float, cycle: CardiacCycleSample, st_depression_mv: float = 0.0,
             *, conduction_failure: float = 0.0, sodium_block: float = 0.0,
             potassium: float = 4.0, hyperkalemia_block: float = 0.0,
             magnesium_block: float = 0.0,
             ionized_calcium: float = 1.20,
             compression_phase: float | None = None,
             paced_wide_qrs: bool = False,
             pacing_spikes: tuple[float, ...] = (),
             unpaced_spike: bool = False,
             adenosine_av_block: float = 0.0,
             atrial_hr: float | None = None,
             atrial_paced_spike: bool = False) -> float:
        """Advance timing and noise; return voltage (mV).

        compression_phase, 0-1 through each chest compression, adds compression artifact.
        """
        if dt < 0.0 or not math.isfinite(dt):
            return 0.0
        extra_artifact = 0.0
        if compression_phase is not None and math.isfinite(compression_phase):
            angle = 2.0 * math.pi * compression_phase
            extra_artifact += _COMPRESSION_ARTIFACT_MV * (math.sin(angle) + 0.3 * math.sin(2.0 * angle + 0.5))
        if unpaced_spike:
            extra_artifact += 1.45
        return self.step_raw(
            dt,
            cycle.organized,
            cycle.beat_started,
            cycle.elapsed_s,
            cycle.rr_interval_s,
            cycle.rhythm_type,
            clamp_finite(st_depression_mv, 0.0, 100.0, 0.0),
            conduction_failure,
            sodium_block,
            potassium,
            hyperkalemia_block,
            magnesium_block,
            bool(paced_wide_qrs),
            tuple(pacing_spikes) if pacing_spikes else (),
            extra_artifact=extra_artifact,
            ionized_calcium=ionized_calcium,
            previous_rr_s=cycle.previous_rr_s,
            adenosine_av_block=adenosine_av_block,
            atrial_hr=atrial_hr,
            atrial_paced_spike=atrial_paced_spike,
        )
