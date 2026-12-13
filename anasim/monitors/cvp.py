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
    compression_pulse: float = 0.0,
) -> float:
    """Return CVP (mmHg) at elapsed_s after the R peak.

    Without organized atrial activity the a wave disappears and the x descent
    shrinks, as in atrial fibrillation.
    """
    mean = mean_mmhg if math.isfinite(mean_mmhg) else 0.0
    if compression_pulse > 0.0:
        return mean + COMPRESSION_TRANSMISSION * compression_pulse
    if not organized or not (rr_interval_s > 0.0):
        return mean
    rr_prev = (
        preceding_rr_s
        if preceding_rr_s is not None and math.isfinite(preceding_rr_s) and preceding_rr_s > 0.0
        else rr_interval_s
    )
    qt = _QTC_S * max(0.12, min(10.0, rr_prev)) ** (1.0 / 3.0)
    scale = 0.5 + 0.5 * min(1.0, max(0.0, mean / 8.0))
    t = elapsed_s
    wave = _gauss(t, *_C_WAVE)
    wave += _gauss(t, _X_FRACTION * qt, _X_AMPLITUDE * (1.0 if atrial else 0.5), _X_WIDTH)
    v_peak = _V_FRACTION * qt
    wave += _gauss(t, v_peak, _V_AMPLITUDE, _V_WIDTH)
    wave += _gauss(t, v_peak + _Y_DELAY_S, _Y_AMPLITUDE, _Y_WIDTH)
    if atrial:
        # The a wave straddles the R peak: its tail ends this beat's window.
        wave += _gauss(t, *_A_WAVE) + _gauss(t - rr_interval_s, *_A_WAVE)
    return max(-5.0, mean + scale * wave)
