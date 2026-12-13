"""Central venous pressure waveform around the mean right atrial pressure."""

import math

# Gaussian venous waves as (time from the R peak s, amplitude mmHg, width s).
# Atrial contraction gives the a wave just before the QRS and tricuspid closure
# the c wave; atrial relaxation (x descent), filling against the closed valve (v
# wave), and tricuspid opening (y descent) follow ventricular repolarization.
# Amplitudes are a teaching calibration for a normal adult trace.
_A_WAVE = (-0.07, 2.4, 0.035)
_C_WAVE = (0.05, 0.9, 0.02)
_X_FRACTION, _X_AMPLITUDE, _X_WIDTH = 0.55, -1.8, 0.05
_V_FRACTION, _V_AMPLITUDE, _V_WIDTH = 0.95, 2.0, 0.05
_Y_DELAY_S, _Y_AMPLITUDE, _Y_WIDTH = 0.13, -1.5, 0.06
_QTC_S = 0.40
_CUTOFF_SIGMAS = 4.0
# Right atrial pressure follows a share of each chest compression pulse.
COMPRESSION_TRANSMISSION = 0.8


def _gauss(t: float, center: float, amplitude: float, width: float) -> float:
    offset = t - center
    if abs(offset) > _CUTOFF_SIGMAS * width:
        return 0.0
    return amplitude * math.exp(-0.5 * (offset / width) ** 2)


def cvp_pressure(
    mean_mmhg: float,
    organized: bool,
    elapsed_s: float,
    rr_interval_s: float,
    preceding_rr_s: float | None,
    *,
    atrial: bool,
    atrial_scale: float | None = None,
    mechanical_scale: float = 1.0,
    compression_pulse: float = 0.0,
) -> float:
    """Return CVP (mmHg) at elapsed_s after the R peak.

    Without organized atrial activity the a wave disappears and the x descent
    shrinks, as in atrial fibrillation or hyperkalemic atrial standstill.
    """
    mean = float(mean_mmhg) if math.isfinite(mean_mmhg) else 0.0
    comp = float(compression_pulse) if (math.isfinite(compression_pulse) and compression_pulse > 0.0) else 0.0
    if comp > 0.0:
        return mean + COMPRESSION_TRANSMISSION * comp
    mech = (
        min(1.0, max(0.0, float(mechanical_scale)))
        if math.isfinite(mechanical_scale)
        else 0.0
    )
    if (
        not organized
        or mech <= 0.0
        or not math.isfinite(elapsed_s)
        or not math.isfinite(rr_interval_s)
        or not (rr_interval_s > 0.0)
    ):
        return mean
    rr_prev = (
        float(preceding_rr_s)
        if preceding_rr_s is not None and math.isfinite(preceding_rr_s) and preceding_rr_s > 0.0
        else float(rr_interval_s)
    )
    rr_curr = float(rr_interval_s)
    a_weight = (
        min(1.0, max(0.0, float(atrial_scale)))
        if (atrial_scale is not None and math.isfinite(atrial_scale))
        else (1.0 if atrial else 0.0)
    )
    qt = _QTC_S * max(0.12, min(10.0, rr_prev)) ** (1.0 / 3.0)
    scale = mech * (0.5 + 0.5 * min(1.0, max(0.0, mean / 8.0)))
    t = float(elapsed_s) % rr_curr
    x_amp = _X_AMPLITUDE * (0.5 + 0.5 * a_weight)
    v_peak = _V_FRACTION * qt
    y_peak = v_peak + _Y_DELAY_S

    def _systolic_waves(ts: float) -> float:
        return (
            _gauss(ts, *_C_WAVE)
            + _gauss(ts, _X_FRACTION * qt, x_amp, _X_WIDTH)
            + _gauss(ts, v_peak, _V_AMPLITUDE, _V_WIDTH)
            + _gauss(ts, y_peak, _Y_AMPLITUDE, _Y_WIDTH)
        )

    # Sum current beat and prior-beat tails (v/y wrap past R at HR >= 120 bpm).
    wave = _systolic_waves(t) + _systolic_waves(t + rr_prev)
    if rr_prev < 0.45:
        wave += _systolic_waves(t + 2.0 * rr_prev)
    if a_weight > 0.0:
        # The a wave straddles the R peak: its tail ends this beat's window.
        wave += a_weight * (_gauss(t, *_A_WAVE) + _gauss(t - rr_curr, *_A_WAVE))
    # Subtract analytical periodic cycle mean so fast HR does not drift mean CVP upward.
    sqrt_2pi = 2.5066282746310002
    area = (
        _C_WAVE[1] * _C_WAVE[2]
        + x_amp * _X_WIDTH
        + _V_AMPLITUDE * _V_WIDTH
        + _Y_AMPLITUDE * _Y_WIDTH
        + a_weight * _A_WAVE[1] * _A_WAVE[2]
    ) * sqrt_2pi
    wave -= area / max(0.15, rr_curr)
    return max(-5.0, mean + scale * wave)
