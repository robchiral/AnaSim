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

_A_CENTER, _A_AMP, _A_WIDTH = _A_WAVE
_A_CUTOFF = _CUTOFF_SIGMAS * _A_WIDTH
_A_COEFF = -0.5 / (_A_WIDTH * _A_WIDTH)

_C_CENTER, _C_AMP, _C_WIDTH = _C_WAVE
_C_CUTOFF = _CUTOFF_SIGMAS * _C_WIDTH
_C_COEFF = -0.5 / (_C_WIDTH * _C_WIDTH)

_X_CUTOFF = _CUTOFF_SIGMAS * _X_WIDTH
_X_COEFF = -0.5 / (_X_WIDTH * _X_WIDTH)

_V_CUTOFF = _CUTOFF_SIGMAS * _V_WIDTH
_V_COEFF = -0.5 / (_V_WIDTH * _V_WIDTH)

_Y_CUTOFF = _CUTOFF_SIGMAS * _Y_WIDTH
_Y_COEFF = -0.5 / (_Y_WIDTH * _Y_WIDTH)

_SQRT_2PI = 2.5066282746310002
_BASE_AREA = (_C_AMP * _C_WIDTH + _V_AMPLITUDE * _V_WIDTH)
_Y_AREA = _Y_AMPLITUDE * _Y_WIDTH
_A_AREA = _A_AMP * _A_WIDTH
_EXP = math.exp
_INF = math.inf

# 1-entry scalar cache for beat-invariant CVP geometry.
_LAST_RR_PREV = -1.0
_LAST_RR_CURR = -1.0
_LAST_A_WEIGHT = -1.0
_LAST_X_SCALE = -1.0
_LAST_Y_SCALE = -1.0
_LAST_X_PEAK = 0.0
_LAST_X_AMP = 0.0
_LAST_V_PEAK = 0.0
_LAST_Y_PEAK = 0.0
_LAST_Y_AMP = 0.0
_LAST_Y_MAX = 0.0
_LAST_MEAN_OFFSET = 0.0


def _systolic_waves_fast(
    ts: float,
    x_peak: float,
    x_amp: float,
    v_peak: float,
    y_peak: float,
    y_amp: float,
) -> float:
    total = 0.0
    dc = ts - _C_CENTER
    if -_C_CUTOFF <= dc <= _C_CUTOFF:
        total += _C_AMP * _EXP(_C_COEFF * dc * dc)
    dx = ts - x_peak
    if -_X_CUTOFF <= dx <= _X_CUTOFF:
        total += x_amp * _EXP(_X_COEFF * dx * dx)
    dv = ts - v_peak
    if -_V_CUTOFF <= dv <= _V_CUTOFF:
        total += _V_AMPLITUDE * _EXP(_V_COEFF * dv * dv)
    dy = ts - y_peak
    if -_Y_CUTOFF <= dy <= _Y_CUTOFF:
        total += y_amp * _EXP(_Y_COEFF * dy * dy)
    return total


def cvp_pressure_raw(
    mean: float,
    scale: float,
    elapsed_s: float,
    rr_curr: float,
    rr_prev: float,
    a_weight: float,
    x_scale: float,
    y_scale: float,
) -> float:
    """Fast positional CVP evaluation for pre-sanitized organized-beat monitor samples."""
    global _LAST_RR_PREV, _LAST_RR_CURR, _LAST_A_WEIGHT, _LAST_X_SCALE, _LAST_Y_SCALE
    global _LAST_X_PEAK, _LAST_X_AMP, _LAST_V_PEAK, _LAST_Y_PEAK, _LAST_Y_AMP, _LAST_Y_MAX, _LAST_MEAN_OFFSET
    if (
        rr_prev == _LAST_RR_PREV
        and rr_curr == _LAST_RR_CURR
        and a_weight == _LAST_A_WEIGHT
        and x_scale == _LAST_X_SCALE
        and y_scale == _LAST_Y_SCALE
    ):
        x_peak = _LAST_X_PEAK
        x_amp = _LAST_X_AMP
        v_peak = _LAST_V_PEAK
        y_peak = _LAST_Y_PEAK
        y_amp = _LAST_Y_AMP
        y_max = _LAST_Y_MAX
        mean_offset = _LAST_MEAN_OFFSET
    else:
        rr_clamped = 0.12 if rr_prev < 0.12 else (10.0 if rr_prev > 10.0 else rr_prev)
        qt = _QTC_S * (rr_clamped ** (1.0 / 3.0))
        x_peak = _X_FRACTION * qt
        x_amp = _X_AMPLITUDE * (0.5 + 0.5 * a_weight) * x_scale
        v_peak = _V_FRACTION * qt
        y_peak = v_peak + _Y_DELAY_S
        y_amp = _Y_AMPLITUDE * y_scale
        y_max = max(y_peak + _Y_CUTOFF, v_peak + _V_CUTOFF, x_peak + _X_CUTOFF, _C_CENTER + _C_CUTOFF)
        area = (_BASE_AREA + x_amp * _X_WIDTH + y_scale * _Y_AREA + a_weight * _A_AREA) * _SQRT_2PI
        mean_offset = area / (rr_curr if rr_curr > 0.15 else 0.15)
        _LAST_RR_PREV = rr_prev
        _LAST_RR_CURR = rr_curr
        _LAST_A_WEIGHT = a_weight
        _LAST_X_SCALE = x_scale
        _LAST_Y_SCALE = y_scale
        _LAST_X_PEAK = x_peak
        _LAST_X_AMP = x_amp
        _LAST_V_PEAK = v_peak
        _LAST_Y_PEAK = y_peak
        _LAST_Y_AMP = y_amp
        _LAST_Y_MAX = y_max
        _LAST_MEAN_OFFSET = mean_offset

    t = elapsed_s if 0.0 <= elapsed_s < rr_curr else (elapsed_s % rr_curr)

    # Sum current beat and prior-beat tails (v/y wrap past R at HR >= 120 bpm).
    wave = 0.0
    if t <= y_max:
        dc = t - _C_CENTER
        if -_C_CUTOFF <= dc <= _C_CUTOFF:
            wave += _C_AMP * _EXP(_C_COEFF * dc * dc)
        dx = t - x_peak
        if -_X_CUTOFF <= dx <= _X_CUTOFF:
            wave += x_amp * _EXP(_X_COEFF * dx * dx)
        dv = t - v_peak
        if -_V_CUTOFF <= dv <= _V_CUTOFF:
            wave += _V_AMPLITUDE * _EXP(_V_COEFF * dv * dv)
        dy = t - y_peak
        if -_Y_CUTOFF <= dy <= _Y_CUTOFF:
            wave += y_amp * _EXP(_Y_COEFF * dy * dy)
    t_prev = t + rr_prev
    if t_prev <= y_max:
        wave += _systolic_waves_fast(t_prev, x_peak, x_amp, v_peak, y_peak, y_amp)
        if rr_prev < 0.45 and t_prev + rr_prev <= y_max:
            wave += _systolic_waves_fast(t_prev + rr_prev, x_peak, x_amp, v_peak, y_peak, y_amp)
    if a_weight > 0.0:
        # The a wave straddles the R peak: its tail ends this beat's window.
        a_sum = 0.0
        da1 = t - _A_CENTER
        if -_A_CUTOFF <= da1 <= _A_CUTOFF:
            a_sum += _A_AMP * _EXP(_A_COEFF * da1 * da1)
        da2 = t - rr_curr - _A_CENTER
        if -_A_CUTOFF <= da2 <= _A_CUTOFF:
            a_sum += _A_AMP * _EXP(_A_COEFF * da2 * da2)
        wave += a_weight * a_sum
    # Subtract analytical periodic cycle mean so fast HR does not drift mean CVP upward.
    val = mean + scale * (wave - mean_offset)
    return val if val > -5.0 else -5.0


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
    x_descent_scale: float = 1.0,
    y_descent_scale: float = 1.0,
) -> float:
    """Return CVP (mmHg) at elapsed_s after the R peak.

    Without organized atrial activity the a wave disappears and the x descent
    shrinks, as in atrial fibrillation or hyperkalemic atrial standstill.
    Cardiac tamponade accentuates the systolic x descent and blunts the
    diastolic y descent (absent y descent in classic tamponade, Shabetai 2004).
    """
    mean = float(mean_mmhg) if -_INF < mean_mmhg < _INF else 0.0
    comp = float(compression_pulse) if (0.0 < compression_pulse < _INF) else 0.0
    comp_add = COMPRESSION_TRANSMISSION * comp
    if -_INF < mechanical_scale < _INF:
        mech = 0.0 if mechanical_scale <= 0.0 else (1.0 if mechanical_scale >= 1.0 else float(mechanical_scale))
    else:
        mech = 1.0 if mechanical_scale > 0.0 else 0.0
    if (
        not organized
        or mech <= 0.0
        or not (-_INF < elapsed_s < _INF)
        or not (0.0 < rr_interval_s < _INF)
    ):
        return mean + comp_add
    rr_curr = float(rr_interval_s)
    rr_prev = (
        float(preceding_rr_s)
        if (preceding_rr_s is not None and 0.0 < preceding_rr_s < _INF)
        else rr_curr
    )
    if atrial_scale is not None and -_INF < atrial_scale < _INF:
        a_weight = 0.0 if atrial_scale <= 0.0 else (1.0 if atrial_scale >= 1.0 else float(atrial_scale))
    else:
        a_weight = 1.0 if atrial else 0.0
    x_scale = (
        1.0
        if not (-_INF < x_descent_scale < _INF)
        else (0.0 if x_descent_scale <= 0.0 else (2.0 if x_descent_scale >= 2.0 else float(x_descent_scale)))
    )
    y_scale = (
        1.0
        if not (-_INF < y_descent_scale < _INF)
        else (0.0 if y_descent_scale <= 0.0 else (2.0 if y_descent_scale >= 2.0 else float(y_descent_scale)))
    )
    mean_norm = mean * 0.125
    if mean_norm < 0.0:
        mean_norm = 0.0
    elif mean_norm > 1.0:
        mean_norm = 1.0
    scale = mech * (0.5 + 0.5 * mean_norm)
    if comp_add == 0.0:
        return cvp_pressure_raw(mean, scale, float(elapsed_s), rr_curr, rr_prev, a_weight, x_scale, y_scale)
    # With a positive compression pulse, apply the -5.0 floor after adding comp_add.
    val = cvp_pressure_raw(mean + comp_add, scale, float(elapsed_s), rr_curr, rr_prev, a_weight, x_scale, y_scale)
    return val
