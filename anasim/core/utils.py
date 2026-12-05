"""Shared numeric helpers."""

import math

import numpy as np

from anasim.core.constants import (
    GAMMA_MAX,
    HILL_EPSILON,
)


def clamp(value: float, low: float, high: float) -> float:
    # Fast path for finite interior and boundary values; NaN or inverted bounds evaluate False.
    if low <= value <= high:
        return value
    if math.isnan(value) or math.isnan(low) or math.isnan(high):
        return float("nan")
    if low > high:
        low, high = high, low
    if value < high:
        return value if value > low else low
    return high if high > low else low


def clamp_finite(value: float, low: float, high: float, default: float) -> float:
    """Clamp finite values into [low, high], falling back to default for NaN/inf."""
    if not math.isfinite(value):
        return default
    if low <= value <= high:
        return value
    if low > high:
        low, high = high, low
    return low if value < low else high


def clamp01(value: float) -> float:
    if value > 0.0:
        return value if value < 1.0 else 1.0
    return 0.0  # Includes NaN.


def fill_response_rows(rows: np.ndarray, transition: np.ndarray, target: int) -> None:
    """Fill row k with the target row of transition raised to power k + 1."""
    n_rows = len(rows)
    if n_rows == 0:
        return
    rows[0] = transition[target]
    advance = transition
    filled = 1
    while filled < n_rows:
        count = min(filled, n_rows - filled)
        np.matmul(rows[:count], advance, out=rows[filled:filled + count])
        filled += count
        if filled < n_rows:
            advance = advance @ advance


_INF = math.inf
_EXP = math.exp
_EXPM1 = math.expm1
_LOG = math.log


def hill_function(c: float, c50: float, gamma: float) -> float:
    """Fractional effect (c/c50)^gamma / (1 + (c/c50)^gamma), in [0, 1].

    Returns 0 for non-positive or non-finite inputs and saturates monotonically without overflow.
    """
    if not (0.0 < c < _INF and 0.0 < c50 < _INF and 0.0 < gamma < _INF):
        return 0.0
    if gamma == 1.0:
        ratio = c / c50
        if ratio >= 4.311231547115195e15:  # exp(36)
            return 1.0
        if ratio > 0.0:
            return ratio / (1.0 + ratio + HILL_EPSILON)
    if gamma == 2.0:
        ratio = c / c50
        if ratio >= 6.565996913733051e7:  # exp(18)
            return 1.0
        if ratio > 0.0:
            ratio_sq = ratio * ratio
            if ratio_sq > 0.0:
                return ratio_sq / (1.0 + ratio_sq + HILL_EPSILON)
    if gamma > GAMMA_MAX:
        gamma = GAMMA_MAX
    # Subtract logs so subnormal c does not underflow c / c50 to 0 before log.
    log_rg = gamma * (_LOG(c) - _LOG(c50))
    if log_rg >= 36.0:
        return 1.0
    if log_rg <= -700.0:
        return 0.0
    ratio_g = _EXP(log_rg)
    return ratio_g / (1.0 + ratio_g + HILL_EPSILON)


def advance_arterial_lag(
    arterial: float,
    central_before: float,
    central_after: float,
    dt: float,
    circulation: float,
    tau_s: float,
) -> float:
    """Advance an arterial-sample concentration continuously across circulation fractions.

    Solves d(lag)/dt = -(1 - circ) * d(central)/dt - (circ / tau_s) * lag exactly
    over dt for constant central rate and circulation:
    - At circ == 0, arterial stays frozen.
    - At circ == 1 with zero pre-existing lag, arterial tracks central_after directly.
    - Any pre-existing arrest or low-flow lag decays smoothly at rate circ / tau_s
      across all circ in (0, 1].
    """
    if not math.isfinite(arterial):
        return central_after if math.isfinite(central_after) else 0.0
    if not (math.isfinite(central_before) and math.isfinite(central_after)):
        return arterial
    if circulation >= 1.0 and arterial == central_before and 0.0 < dt < _INF and 0.0 < tau_s < _INF:
        return central_after
    circ = clamp01(circulation)
    if circ <= 0.0 or not (0.0 < dt < _INF and 0.0 < tau_s < _INF):
        return arterial
    dc = central_after - central_before
    lag_before = arterial - central_before
    k_dt = (dt * circ) / tau_s
    decay = _EXP(-k_dt)
    if circ == 1.0:
        lag_after = lag_before * decay
    else:
        mean_decay = -_EXPM1(-k_dt) / k_dt if k_dt > 1e-12 else 1.0 - 0.5 * k_dt
        lag_after = lag_before * decay - (1.0 - circ) * dc * mean_decay
    if abs(lag_after) < 1e-12:
        lag_after = 0.0
    return central_after + lag_after
