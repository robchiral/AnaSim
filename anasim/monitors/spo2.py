import math
from collections import deque

import numpy as np

from anasim.core.utils import clamp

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
    sat = clamp(functional_sao2_pct, 0.0, 100.0) if math.isfinite(functional_sao2_pct) else 0.0
    m = clamp(methb_fraction, 0.0, 0.90) if math.isfinite(methb_fraction) else 0.0
    dip = max(0.0, mb_optical_dip) if math.isfinite(mb_optical_dip) else 0.0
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
        self.response_tau_s = response_tau_s
        self.peripheral_delay_s = peripheral_delay_s
        self.transport_delay_s = transport_delay_s
        if not math.isfinite(self.response_tau_s) or self.response_tau_s <= 0.0:
            raise ValueError("response_tau_s must be finite and greater than zero")
        if not math.isfinite(self.peripheral_delay_s) or self.peripheral_delay_s < 0.0:
            raise ValueError("peripheral_delay_s must be finite and non-negative")
        if not math.isfinite(self.transport_delay_s) or self.transport_delay_s < 0.0:
            raise ValueError("transport_delay_s must be finite and non-negative")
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
        if gap >= _PULSE_WINDOW_S:
            return 0.0
        interval = (times[-1] - times[0]) / (len(times) - 1)
        rate = 60.0 / interval if interval > 0.0 else 0.0
        if gap > 1.5 * interval:
            rate = min(rate, 60.0 / gap)
        return rate

    def _register_pulse(self, stroke_fraction: float, perf: float) -> None:
        amplitude = stroke_fraction * perf
        if stroke_fraction < _PULSE_MIN_STROKE or amplitude < _PULSE_MIN_AMPLITUDE:
            return
        times = self._pulse_times
        times.append(self._clock)
        while len(times) > 2 and self._clock - times[0] > _PULSE_WINDOW_S:
            times.popleft()
        target = PERFUSION_INDEX_REF_PCT * amplitude
        self.perfusion_index = target if len(times) < 2 else self.perfusion_index + 0.3 * (target - self.perfusion_index)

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
            # tachyarrhythmias (>333 bpm) still latch pulses within every beat.
            delay_s = min(self.peripheral_delay_s, 0.5 * rr_interval_s) if rr_interval_s > 0.0 else self.peripheral_delay_s
            if beat_started:
                self._beat_pending = True
            if self._beat_rr_s is None or (self._beat_pending and elapsed_s >= delay_s):
                if self._beat_pending:
                    self._register_pulse(stroke_fraction, perf)
                self._beat_amplitude = stroke_fraction
                self._beat_perf = perf
                self._beat_rr_s = rr_interval_s
                self._beat_pending = False
            if not self._has_pulse and elapsed_s >= delay_s:
                self._has_pulse = True

            if perf <= 0.0 or not self._has_pulse or not (self._beat_rr_s > 0.0):
                pleth_voltage = 0.0
            else:
                beat_rr = self._beat_rr_s
                if self._beat_pending:
                    phase = (beat_rr - delay_s + elapsed_s) / beat_rr
                    if phase > 1.0:
                        phase = 1.0
                    elif phase < 0.0:
                        phase = 0.0
                else:
                    phase = ((elapsed_s - delay_s) / beat_rr) % 1.0
                idx = min(self._template_max_index, max(0, int(phase * self._template_max_index)))
                pleth_voltage = self._template[idx] * self._beat_perf * self._beat_amplitude
        else:
            self._beat_amplitude = 1.0
            self._beat_perf = 0.0
            self._beat_rr_s = None
            self._beat_pending = False
            self._has_pulse = False
            self._pulse_times.clear()
            pleth_voltage = 0.0

        if organized and perf > 0.0 and not cpr_artifact:
            transit = self._transit
            if not (
                transit[0] == target
                and transit[1] == target
                and transit[2] == target
                and transit[3] == target
            ):
                ds = delay_scale if delay_scale > 0.5 else 0.5
                eff_delay = self.transport_delay_s * ds
                if eff_delay > 120.0:
                    eff_delay = 120.0
                elif eff_delay < 0.0:
                    eff_delay = 0.0
                if eff_delay <= 0.0:
                    transit[0] = transit[1] = transit[2] = transit[3] = target
                else:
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
                    u0 = transit[0] - target
                    u1 = transit[1] - target
                    u2 = transit[2] - target
                    u3 = transit[3] - target
                    transit[0] = target + c0 * u0
                    transit[1] = target + c0 * u1 + c1 * u0
                    transit[2] = target + c0 * u2 + c1 * u1 + c2 * u0
                    transit[3] = target + c0 * u3 + c1 * u2 + c2 * u1 + c3 * u0

        if not (organized and perf >= 0.08 and not cpr_artifact):
            self.signal_valid = False
            self._valid_beats = 0
            self._valid_s = 0.0
            self._reacquire_s = _REACQUIRE_WINDOW_S
            return pleth_voltage, self.display_saturation

        if not self.signal_valid:
            self._valid_s += dt
            if beat_started:
                self._valid_beats += 1
            if (self._valid_beats >= 2 and self._valid_s >= 1.2) or self._valid_s >= 2.5:
                self.signal_valid = True
                self._transit = [min(val, target) for val in self._transit]
            else:
                return pleth_voltage, self.display_saturation

        finger_sat = self._transit[3]
        if self._reacquire_s > 0.0:
            tau = _REACQUIRE_TAU_S
            self._reacquire_s = max(0.0, self._reacquire_s - dt)
        else:
            tau = self.response_tau_s * (1.0 + 2.0 * (1.0 - perf))
        if finger_sat != self.display_saturation:
            if dt != self._resp_dt or tau != self._resp_tau:
                self._resp_dt = dt
                self._resp_tau = tau
                self._resp_alpha = -math.expm1(-dt / tau)
            self.display_saturation += self._resp_alpha * (finger_sat - self.display_saturation)
        return pleth_voltage, self.display_saturation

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
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError("SpO2 monitor dt must be finite and greater than zero")

        perf = clamp(float(perfusion), 0.0, 1.0) if math.isfinite(perfusion) else 0.0
        fallback_sat = self.display_saturation if self.display_saturation is not None else 0.0
        target = clamp(float(saturation), 0.0, 100.0) if math.isfinite(saturation) else fallback_sat
        if not math.isfinite(delay_scale) or delay_scale <= 0.0:
            delay_scale = 1.0
        return self.step_raw(
            dt, cycle.organized, cycle.beat_started, cycle.elapsed_s,
            cycle.rr_interval_s, cycle.stroke_fraction, target, perf, delay_scale,
            cpr_artifact=cpr_artifact,
        )
