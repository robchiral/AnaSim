import math
from collections import deque
from collections.abc import Sequence

import numpy as np

from anasim.core.utils import clamp, clamp_finite

from .cardiac_cycle import CardiacCycleSample

_PPG_TEMPLATE_RESOLUTION = 200
_PPG_LANDMARKS_X = np.array([0.0, 0.175, 0.40, 0.45, 1.0])
_PPG_LANDMARKS_Y = np.array([0.0, 1.0, 0.49, 0.51, 0.0])
_REACQUIRE_WINDOW_S = 0.12
_REACQUIRE_TAU_S = 0.012
# Pulses are counted like the ECG heart rate, over about 8 s. Beats with too
# little ejection or perfusion to move the pleth are missed, so pulse rate can
# fall below heart rate (pulse deficit) or blank in pulseless activity.
_PULSE_WINDOW_S = 8.0
_PULSE_MIN_STROKE = 0.35  # Fraction of the rhythm's average stroke
_PULSE_MIN_AMPLITUDE = 0.04  # Pleth amplitude relative to baseline perfusion
# Perfusion index at the modeled baseline perfusion: the median finger value in
# healthy adults (Lima 2002).
PERFUSION_INDEX_REF_PCT = 1.4


def _build_ppg_template(resolution: int = _PPG_TEMPLATE_RESOLUTION) -> np.ndarray:
    """One pleth beat by smoothstep interpolation between landmarks (after neurokit2)."""
    phase_hr = np.linspace(0.0, 1.0, resolution)
    template = np.zeros(resolution)

    for i in range(len(_PPG_LANDMARKS_X) - 1):
        x0, x1 = _PPG_LANDMARKS_X[i], _PPG_LANDMARKS_X[i + 1]
        y0, y1 = _PPG_LANDMARKS_Y[i], _PPG_LANDMARKS_Y[i + 1]
        mask = (phase_hr >= x0) & (phase_hr <= x1)
        if not np.any(mask):
            continue

        t = (phase_hr[mask] - x0) / (x1 - x0)
        smooth_t = t * t * (3 - 2 * t)
        template[mask] = y0 + (y1 - y0) * smooth_t

    return template


_PPG_TEMPLATE = _build_ppg_template()


def pulse_ox_methemoglobin_spo2(
    functional_sao2_pct: float,
    methb_fraction: float,
    *,
    mb_optical_dip: float = 0.0,
) -> float:
    """Two-wavelength (660/940 nm) pulse oximeter optical reading under methemoglobinemia.

    Grounded in canine two-wavelength pulse-oximetry data (Barker 1989): MetHb
    absorbs strongly at both 660 and 940 nm with an extinction ratio near 1.0,
    pulling SpO2 toward an ~85% plateau at MetHb >= 30-35% despite normal PaO2
    and progressively flattening sensitivity to true hypoxemia (slope ~0.10-0.12
    above 45% MetHb). IV methylene blue dye also causes a brief false optical
    dip (Kessler 1986; Rong 2019). Reduces identically to functional_sao2_pct
    when MetHb and dye dip are zero.
    """
    sat = (
        clamp(functional_sao2_pct, 0.0, 100.0)
        if math.isfinite(functional_sao2_pct)
        else (100.0 if functional_sao2_pct > 0.0 else 0.0)
    )
    m = (
        clamp(methb_fraction, 0.0, 0.90)
        if math.isfinite(methb_fraction)
        else (0.90 if methb_fraction > 0.0 else 0.0)
    )
    dip = (
        max(0.0, mb_optical_dip)
        if math.isfinite(mb_optical_dip)
        else (100.0 if mb_optical_dip > 0.0 else 0.0)
    )
    if m <= 0.0 and dip <= 0.0:
        return sat
    if m <= 0.0:
        return clamp(sat - dip, 0.0, 100.0)
    s = sat / 100.0
    # Standard two-wavelength calibration SpO2 = 110 - 25 * (A_660 / A_940) is exact
    # at m = 0 with R_0(s) = 4.4 - 4.0 * s and IR_0 = 1.0.
    r_0 = 4.4 - 4.0 * s
    a_660 = (1.0 - m) * r_0 + m * 9.5
    a_940 = (1.0 - m) * 1.0 + m * 9.0
    return clamp(110.0 - 25.0 * (a_660 / a_940) - dip, 0.0, 100.0)


class SpO2Monitor:
    """Finger pulse oximeter: delayed pleth, circulatory transit lag, and multi-beat lock."""

    def __init__(
        self,
        response_tau_s: float = 2.0,
        peripheral_delay_s: float = 0.18,
        transport_delay_s: float = 6.5,
    ):
        if isinstance(response_tau_s, bool) or not math.isfinite(response_tau_s) or response_tau_s <= 0.0:
            raise ValueError("response_tau_s must be finite and greater than zero")
        if isinstance(peripheral_delay_s, bool) or not math.isfinite(peripheral_delay_s) or peripheral_delay_s < 0.0:
            raise ValueError("peripheral_delay_s must be finite and non-negative")
        if isinstance(transport_delay_s, bool) or not math.isfinite(transport_delay_s) or transport_delay_s < 0.0:
            raise ValueError("transport_delay_s must be finite and non-negative")
        self.response_tau_s = float(response_tau_s)
        self.peripheral_delay_s = float(peripheral_delay_s)
        self.transport_delay_s = float(transport_delay_s)
        self.display_saturation: float | None = None
        self.signal_valid = True
        self._reacquire_s = 0.0
        self._valid_beats = 0
        self._valid_s = 0.0
        self._transit: list[float] | None = None
        self._template = _PPG_TEMPLATE.tolist()  # Python floats avoid NumPy scalar arithmetic per sample.
        self._template_max_index = _PPG_TEMPLATE.size - 1
        self._beat_amplitude = 1.0
        self._beat_perf = 1.0
        self._beat_rr_s: float | None = None
        self._beat_pending = False
        self._pending_pulse_t: float | None = None
        self._has_pulse = False
        self._transit_dt = -1.0
        self._transit_tau = -1.0
        self._transit_coeffs = (1.0, 0.0, 0.0, 0.0)
        self._resp_dt = -1.0
        self._resp_tau = -1.0
        self._resp_alpha = 0.0
        self._clock = 0.0
        self._pulse_times: deque[float] = deque()
        self.perfusion_index = 0.0  # %

    @property
    def pulse_rate(self) -> float:
        """Pulse rate (/min) from detected pleth pulses; 0 without a recent pulse."""
        times = self._pulse_times
        if len(times) < 2:
            return 0.0
        gap = self._clock - times[-1]
        interval = (times[-1] - times[0]) / (len(times) - 1)
        timeout = min(20.0, max(_PULSE_WINDOW_S, 1.5 * interval))
        if gap >= timeout:
            return 0.0
        rate = 60.0 / interval if interval > 0.0 else 0.0
        if gap > 1.5 * interval:
            rate = min(rate, 60.0 / gap)
        return rate

    def _register_pulse(self, stroke_fraction: float, perf: float, *, timestamp: float | None = None) -> None:
        amplitude = stroke_fraction * perf
        if stroke_fraction < _PULSE_MIN_STROKE or amplitude < _PULSE_MIN_AMPLITUDE:
            return
        t_pulse = self._clock if timestamp is None else timestamp
        times = self._pulse_times
        if times and t_pulse - times[-1] > 20.0:
            times.clear()
        was_empty = len(times) == 0
        times.append(t_pulse)
        while len(times) > 2 and t_pulse - times[0] > _PULSE_WINDOW_S:
            times.popleft()
        target = PERFUSION_INDEX_REF_PCT * amplitude
        self.perfusion_index = target if was_empty else self.perfusion_index + 0.3 * (target - self.perfusion_index)

    def clear_pulses(self) -> None:
        """Clear detected pleth pulse history and beat-phase latches on signal loss."""
        self._pulse_times.clear()
        self.perfusion_index = 0.0
        self._beat_amplitude = 1.0
        self._beat_perf = 0.0
        self._beat_rr_s = None
        self._beat_pending = False
        self._pending_pulse_t = None
        self._has_pulse = False

    def seed_pulses(
        self,
        hr_bpm: float,
        perf: float,
        *,
        stroke_fraction: float = 1.0,
        elapsed_s: float = 0.0,
    ) -> None:
        """Seed pulse-rate history and perfusion index from a steady organized pulsatile rhythm."""
        self._pulse_times.clear()
        hr_safe = clamp_finite(hr_bpm, 0.0, 400.0, 0.0)
        perf_safe = clamp_finite(perf, 0.0, 1.0, 0.0)
        stroke_safe = clamp_finite(stroke_fraction, 0.0, 10.0, 0.0)
        amplitude = stroke_safe * perf_safe
        if (
            hr_safe <= 0.0
            or perf_safe < 0.08
            or stroke_safe < _PULSE_MIN_STROKE
            or amplitude < _PULSE_MIN_AMPLITUDE
        ):
            self.clear_pulses()
            return
        rr_s = 60.0 / hr_safe
        delay_s = min(self.peripheral_delay_s, 0.5 * rr_s)
        el = float(elapsed_s) % rr_s if math.isfinite(elapsed_s) else 0.0
        last_t = self._clock - (el - delay_s if el >= delay_s else el + rr_s - delay_s)
        n_beats = max(2, min(16, int(_PULSE_WINDOW_S / rr_s)))
        for idx in range(n_beats - 1, -1, -1):
            t_b = last_t - idx * rr_s
            if self._clock - t_b <= _PULSE_WINDOW_S:
                self._pulse_times.append(t_b)
        if len(self._pulse_times) < 2:
            self._pulse_times.clear()
            self._pulse_times.append(last_t - rr_s)
            self._pulse_times.append(last_t)
        self.perfusion_index = PERFUSION_INDEX_REF_PCT * amplitude
        self._beat_amplitude = stroke_safe
        self._beat_perf = perf_safe
        self._beat_rr_s = rr_s
        self._beat_pending = el < delay_s
        self._pending_pulse_t = (self._clock + (delay_s - el)) if self._beat_pending else None
        self._has_pulse = True

    def transit_coeffs(self, dt: float, delay_scale: float) -> tuple[float, float, float, float, float]:
        """Precompute (eff_delay, c0, c1, c2, c3) for a step-invariant dt and delay_scale."""
        ds = delay_scale if delay_scale > 0.5 else 0.5
        raw_delay = self.transport_delay_s * ds
        eff_delay = 0.0 if raw_delay <= 0.0 else (120.0 if raw_delay >= 120.0 else raw_delay)
        if eff_delay <= 0.0:
            return 0.0, 1.0, 0.0, 0.0, 0.0
        stage_tau = eff_delay * 0.25
        if dt != self._transit_dt or stage_tau != self._transit_tau:
            self._transit_dt = dt
            self._transit_tau = stage_tau
            z = dt / stage_tau
            decay = math.exp(-z)
            c1 = decay * z
            c2 = 0.5 * c1 * z
            c3 = c2 * z / 3.0
            self._transit_coeffs = (decay, c1, c2, c3)
        c0, c1, c2, c3 = self._transit_coeffs
        return eff_delay, c0, c1, c2, c3

    def _advance_transit_stages(self, step_dt: float, target: float, delay_scale: float, n_sub: int = 1) -> float:
        """Advance the 4-stage circulatory transit lag pipeline in place and return stage 3."""
        transit = self._transit
        assert transit is not None
        eff_delay, c0, c1, c2, c3 = self.transit_coeffs(step_dt, delay_scale)
        if eff_delay <= 0.0:
            transit[0] = transit[1] = transit[2] = transit[3] = target
            return target
        t0, t1, t2, t3 = transit
        if t0 == target and t1 == target and t2 == target and t3 == target:
            return target
        for _ in range(n_sub):
            u0 = t0 - target
            u1 = t1 - target
            u2 = t2 - target
            u3 = t3 - target
            t0 = target + c0 * u0
            t1 = target + c0 * u1 + c1 * u0
            t2 = target + c0 * u2 + c1 * u1 + c2 * u0
            t3 = target + c0 * u3 + c1 * u2 + c2 * u1 + c3 * u0
        d0 = t0 - target
        if -1e-10 <= d0 <= 1e-10:
            d1 = t1 - target
            if -1e-10 <= d1 <= 1e-10:
                d2 = t2 - target
                if -1e-10 <= d2 <= 1e-10:
                    d3 = t3 - target
                    if -1e-10 <= d3 <= 1e-10:
                        t0 = t1 = t2 = t3 = target
        transit[0] = t0
        transit[1] = t1
        transit[2] = t2
        transit[3] = t3
        return t3

    def _handle_signal_loss(self, organized: bool, cpr_artifact: bool, *, clear_pending: bool = False) -> None:
        """Invalidate oximeter lock and prune or clear pleth pulse history."""
        self.signal_valid = False
        self._valid_beats = 0
        self._valid_s = 0.0
        self._reacquire_s = _REACQUIRE_WINDOW_S
        if not organized or cpr_artifact:
            self.clear_pulses()
        else:
            if clear_pending:
                self._beat_pending = False
                self._pending_pulse_t = None
            while self._pulse_times and self._clock - self._pulse_times[0] >= _PULSE_WINDOW_S:
                self._pulse_times.popleft()
            if not self._pulse_times:
                self.perfusion_index = 0.0

    def step_light(
        self,
        dt: float,
        organized: bool,
        elapsed_s: float,
        rr_interval_s: float,
        stroke_fraction: float,
        target: float,
        perf: float,
        delay_scale: float,
        *,
        cpr_artifact: bool = False,
        beat_events: Sequence[tuple[float, float, float]] = (),
    ) -> float:
        """Advance SpO2 transit, acquisition, PR, and PI over a coarse light-mode step without waveform subsampling."""
        if isinstance(dt, bool):
            raise ValueError("SpO2 monitor dt must be finite and greater than zero")
        if not math.isfinite(dt) or dt < 0.0:
            return float(self.display_saturation) if self.display_saturation is not None else 0.0
        fallback_sat = float(self.display_saturation) if self.display_saturation is not None else 98.0
        target = clamp_finite(target, 0.0, 100.0, fallback_sat)
        perf = clamp_finite(perf, 0.0, 1.0, 0.0)
        if isinstance(delay_scale, bool) or math.isnan(delay_scale) or delay_scale <= 0.0:
            delay_scale = 1.0
        elif not math.isfinite(delay_scale) or delay_scale > 1000.0:
            delay_scale = 1000.0
        stroke_fraction = clamp_finite(stroke_fraction, 0.0, 10.0, 0.0)
        if self._transit is None:
            self._transit = [target, target, target, target]
        if self.display_saturation is None:
            self.display_saturation = target
        if dt == 0.0:
            return self.display_saturation
        dt = min(float(dt), 3600.0)
        t_start = self._clock
        self._clock += dt
        usable = organized and perf >= 0.08 and not cpr_artifact
        n_sub = max(1, math.ceil(dt / 0.25))
        sub_dt = dt / n_sub
        if not usable:
            if organized and not cpr_artifact:
                if perf > 0.0:
                    self._advance_transit_stages(sub_dt, target, delay_scale, n_sub=n_sub)
                if self._beat_pending:
                    prev_rr = self._beat_rr_s if (self._beat_rr_s is not None and self._beat_rr_s > 0.0) else rr_interval_s
                    if self._pending_pulse_t is not None:
                        t_pend = self._pending_pulse_t
                    elif prev_rr > 0.0 and math.isfinite(prev_rr):
                        prev_delay = min(self.peripheral_delay_s, 0.5 * prev_rr)
                        el_start = (float(elapsed_s) - dt) % prev_rr if math.isfinite(elapsed_s) else 0.0
                        t_pend = t_start + max(0.0, prev_delay - el_start)
                    else:
                        t_pend = t_start
                    if t_pend <= self._clock + 1e-12:
                        self._beat_pending = False
                        self._pending_pulse_t = None
                        self._has_pulse = True
                for b_off, b_rr, b_stroke in beat_events:
                    b_delay = (
                        min(self.peripheral_delay_s, 0.5 * b_rr)
                        if (b_rr > 0.0 and math.isfinite(b_rr))
                        else self.peripheral_delay_s
                    )
                    t_pulse = t_start + b_off + b_delay
                    b_amp = max(0.0, float(b_stroke)) if math.isfinite(b_stroke) else 0.0
                    if t_pulse <= self._clock + 1e-12:
                        self._beat_pending = False
                        self._pending_pulse_t = None
                        self._has_pulse = True
                    else:
                        self._beat_pending = True
                        self._pending_pulse_t = t_pulse
                    self._beat_amplitude = b_amp
                    self._beat_perf = perf
                    if b_rr > 0.0 and math.isfinite(b_rr):
                        self._beat_rr_s = b_rr
                if not beat_events and not self._beat_pending and rr_interval_s > 0.0 and math.isfinite(rr_interval_s):
                    self._beat_amplitude = stroke_fraction
                    self._beat_perf = perf
                    self._beat_rr_s = rr_interval_s
                    delay_now = min(self.peripheral_delay_s, 0.5 * rr_interval_s)
                    el_now = float(elapsed_s) % rr_interval_s if math.isfinite(elapsed_s) else 0.0
                    if el_now + 1e-9 >= delay_now:
                        self._has_pulse = True
                self._handle_signal_loss(organized, cpr_artifact, clear_pending=False)
            else:
                self._handle_signal_loss(organized, cpr_artifact, clear_pending=True)
            return self.display_saturation

        if self._beat_pending:
            prev_rr = self._beat_rr_s if (self._beat_rr_s is not None and self._beat_rr_s > 0.0) else rr_interval_s
            if self._pending_pulse_t is not None:
                t_pend = self._pending_pulse_t
            elif prev_rr > 0.0 and math.isfinite(prev_rr):
                prev_delay = min(self.peripheral_delay_s, 0.5 * prev_rr)
                el_start = (float(elapsed_s) - dt) % prev_rr if math.isfinite(elapsed_s) else 0.0
                t_pend = t_start + max(0.0, prev_delay - el_start)
            else:
                t_pend = t_start
            if t_pend <= self._clock + 1e-12:
                t_reg = min(t_pend, self._clock)
                if not self._pulse_times or t_reg > self._pulse_times[-1] + 1e-6:
                    self._register_pulse(self._beat_amplitude, perf, timestamp=t_reg)
                self._beat_pending = False
                self._pending_pulse_t = None
                self._has_pulse = True
        for b_off, b_rr, b_stroke in beat_events:
            b_delay = min(self.peripheral_delay_s, 0.5 * b_rr) if (b_rr > 0.0 and math.isfinite(b_rr)) else self.peripheral_delay_s
            t_pulse = t_start + b_off + b_delay
            b_amp = max(0.0, float(b_stroke)) if math.isfinite(b_stroke) else 0.0
            if t_pulse <= self._clock + 1e-12:
                t_reg = min(t_pulse, self._clock)
                if not self._pulse_times or t_reg > self._pulse_times[-1] + 1e-6:
                    self._register_pulse(b_amp, perf, timestamp=t_reg)
                self._beat_pending = False
                self._pending_pulse_t = None
                self._has_pulse = True
            else:
                self._beat_pending = True
                self._pending_pulse_t = t_pulse
            self._beat_amplitude = b_amp
            self._beat_perf = perf
            if b_rr > 0.0 and math.isfinite(b_rr):
                self._beat_rr_s = b_rr
        if not beat_events and rr_interval_s > 0.0 and math.isfinite(rr_interval_s):
            self._beat_amplitude = stroke_fraction
            self._beat_perf = perf
            self._beat_rr_s = rr_interval_s
            delay_now = min(self.peripheral_delay_s, 0.5 * rr_interval_s)
            el_now = float(elapsed_s) % rr_interval_s if math.isfinite(elapsed_s) else 0.0
            if el_now + 1e-9 >= delay_now:
                self._has_pulse = True

        norm_tau = self.response_tau_s * (1.0 + 2.0 * (1.0 - perf))
        beat_idx_cursor = 0
        n_events = len(beat_events)
        for sub_i in range(n_sub):
            finger_sat = self._advance_transit_stages(sub_dt, target, delay_scale)
            if not self.signal_valid:
                self._valid_s += sub_dt
                sub_end = (sub_i + 1) * sub_dt + 1e-12
                while beat_idx_cursor < n_events and beat_events[beat_idx_cursor][0] <= sub_end:
                    self._valid_beats += 1
                    beat_idx_cursor += 1
                if (self._valid_beats >= 2 and self._valid_s + 1e-9 >= 1.2) or self._valid_s + 1e-9 >= 2.5:
                    self.signal_valid = True
                    self._transit = [min(val, target) for val in self._transit]
                    finger_sat = self._transit[3]
                else:
                    continue
            rem_sub = sub_dt
            if self._reacquire_s > 0.0:
                re_dt = min(rem_sub, self._reacquire_s)
                self._reacquire_s = max(0.0, self._reacquire_s - re_dt)
                self.display_saturation += (-math.expm1(-re_dt / _REACQUIRE_TAU_S)) * (
                    finger_sat - self.display_saturation
                )
                rem_sub -= re_dt
            if rem_sub > 0.0 and finger_sat != self.display_saturation:
                self.display_saturation += (-math.expm1(-rem_sub / norm_tau)) * (
                    finger_sat - self.display_saturation
                )
        return self.display_saturation

    def reset_delay(self, saturation: float) -> None:
        """Seed the circulatory transit pipeline directly to saturation (%)."""
        sat_val = float(saturation)
        if not math.isfinite(sat_val):
            return
        target = clamp(sat_val, 0.0, 100.0)
        self._transit = [target, target, target, target]

    def step_raw(
        self,
        dt: float,
        organized: bool,
        beat_started: bool,
        elapsed_s: float,
        rr_interval_s: float,
        stroke_fraction: float,
        target: float,
        perf: float,
        delay_scale: float,
        transit_coeffs: tuple[float, float, float, float, float] | None = None,
        *,
        cpr_artifact: bool = False,
    ) -> tuple[float, float]:
        """Fast scalar path with pre-validated inputs; returns (pleth voltage, displayed saturation %)."""
        if self._transit is None:
            self._transit = [target, target, target, target]
        if self.display_saturation is None:
            self.display_saturation = target
        self._clock += dt

        if organized and not cpr_artifact:
            # Cap effective peripheral delay at half the R-R interval so extreme
            # tachyarrhythmias (where R-R approaches or falls below peripheral_delay_s)
            # still latch pulses within every beat.
            p_delay = self.peripheral_delay_s
            if rr_interval_s > 0.0:
                half_rr = 0.5 * rr_interval_s
                delay_s = p_delay if p_delay <= half_rr else half_rr
            else:
                delay_s = p_delay
            if beat_started:
                self._beat_pending = True
                self._pending_pulse_t = None
            beat_rr = self._beat_rr_s
            if beat_rr is None:
                self._beat_amplitude = stroke_fraction
                self._beat_perf = perf
                self._beat_rr_s = beat_rr = rr_interval_s
            if self._beat_pending and elapsed_s + 1e-9 >= delay_s:
                if perf >= 0.08:
                    self._register_pulse(stroke_fraction, perf)
                self._beat_amplitude = stroke_fraction
                self._beat_perf = perf
                self._beat_rr_s = beat_rr = rr_interval_s
                self._beat_pending = False
                self._pending_pulse_t = None
            if not self._has_pulse and elapsed_s + 1e-9 >= delay_s:
                self._has_pulse = True

            if perf <= 0.0 or not self._has_pulse or not (beat_rr > 0.0):
                pleth_voltage = 0.0
            else:
                if self._beat_pending:
                    phase = (beat_rr - delay_s + elapsed_s) / beat_rr
                    if phase > 1.0:
                        phase = 1.0
                    elif phase < 0.0:
                        phase = 0.0
                else:
                    diff = elapsed_s - delay_s
                    if -1e-9 <= diff < 0.0:
                        diff = 0.0
                    phase = (diff / beat_rr) % 1.0
                max_idx = self._template_max_index
                idx = int(phase * max_idx)
                if idx < 0:
                    idx = 0
                elif idx > max_idx:
                    idx = max_idx
                pleth_voltage = self._template[idx] * self._beat_perf * self._beat_amplitude
        else:
            self.clear_pulses()
            pleth_voltage = 0.0

        transit = self._transit
        t0, t1, t2, t3 = transit
        if organized and perf > 0.0 and not cpr_artifact:
            if t0 != target or t1 != target or t2 != target or t3 != target:
                if transit_coeffs is not None:
                    eff_delay, c0, c1, c2, c3 = transit_coeffs
                else:
                    eff_delay, c0, c1, c2, c3 = self.transit_coeffs(dt, delay_scale)
                if eff_delay <= 0.0:
                    t0 = t1 = t2 = t3 = target
                else:
                    u0 = t0 - target
                    u1 = t1 - target
                    u2 = t2 - target
                    u3 = t3 - target
                    t0 = target + c0 * u0
                    t1 = target + c0 * u1 + c1 * u0
                    t2 = target + c0 * u2 + c1 * u1 + c2 * u0
                    t3 = target + c0 * u3 + c1 * u2 + c2 * u1 + c3 * u0
                    d0 = t0 - target
                    if -1e-10 <= d0 <= 1e-10:
                        d1 = t1 - target
                        if -1e-10 <= d1 <= 1e-10:
                            d2 = t2 - target
                            if -1e-10 <= d2 <= 1e-10:
                                d3 = t3 - target
                                if -1e-10 <= d3 <= 1e-10:
                                    t0 = t1 = t2 = t3 = target
                transit[0] = t0
                transit[1] = t1
                transit[2] = t2
                transit[3] = t3

        if not (organized and perf >= 0.08 and not cpr_artifact):
            self._handle_signal_loss(organized, cpr_artifact)
            return pleth_voltage, self.display_saturation

        if not self.signal_valid:
            self._valid_s += dt
            if beat_started:
                self._valid_beats += 1
            if (self._valid_beats >= 2 and self._valid_s + 1e-9 >= 1.2) or self._valid_s + 1e-9 >= 2.5:
                self.signal_valid = True
                self._transit = [min(val, target) for val in transit]
                t3 = self._transit[3]
            else:
                return pleth_voltage, self.display_saturation

        finger_sat = t3
        reacq = self._reacquire_s
        disp = self.display_saturation
        if reacq > 0.0:
            re_dt = dt if dt <= reacq else reacq
            rem_reacq = reacq - re_dt
            self._reacquire_s = rem_reacq if rem_reacq > 0.0 else 0.0
            if finger_sat != disp:
                if re_dt != self._resp_dt or _REACQUIRE_TAU_S != self._resp_tau:
                    self._resp_dt = re_dt
                    self._resp_tau = _REACQUIRE_TAU_S
                    self._resp_alpha = -math.expm1(-re_dt / _REACQUIRE_TAU_S)
                disp += self._resp_alpha * (finger_sat - disp)
            rem_dt = dt - re_dt
        else:
            rem_dt = dt
        if rem_dt > 0.0 and finger_sat != disp:
            tau = self.response_tau_s * (1.0 + 2.0 * (1.0 - perf))
            if rem_dt != self._resp_dt or tau != self._resp_tau:
                self._resp_dt = rem_dt
                self._resp_tau = tau
                self._resp_alpha = -math.expm1(-rem_dt / tau)
            disp += self._resp_alpha * (finger_sat - disp)
        if disp != self.display_saturation:
            d_disp = disp - finger_sat
            if -1e-10 <= d_disp <= 1e-10:
                disp = finger_sat
            self.display_saturation = disp
        return pleth_voltage, disp

    def step(
        self,
        dt: float,
        cycle: CardiacCycleSample,
        saturation: float,
        perfusion: float = 1.0,
        *,
        cpr_artifact: bool = False,
        delay_scale: float = 1.0,
    ) -> tuple[float, float]:
        """Return (pleth voltage, displayed saturation %)."""
        if isinstance(dt, bool) or dt <= 0.0 or not math.isfinite(dt):
            raise ValueError("SpO2 monitor dt must be finite and greater than zero")

        perf = clamp_finite(perfusion, 0.0, 1.0, 0.0)
        fallback_sat = self.display_saturation if self.display_saturation is not None else 0.0
        target = clamp_finite(saturation, 0.0, 100.0, fallback_sat)
        if math.isnan(delay_scale) or delay_scale <= 0.0:
            delay_scale = 1.0
        elif not math.isfinite(delay_scale):
            delay_scale = 1000.0
        return self.step_raw(
            dt, cycle.organized, cycle.beat_started, cycle.elapsed_s,
            cycle.rr_interval_s, cycle.stroke_fraction, target, perf, delay_scale,
            cpr_artifact=cpr_artifact,
        )
