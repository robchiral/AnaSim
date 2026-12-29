"""Shared numeric helpers."""

import math

import numpy as np

from anasim.core.constants import (
    GAMMA_MAX,
    HILL_EPSILON,
)
from anasim.patient.domain import require_bool as require_bool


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


_INF = math.inf


def clamp_finite(value: float, low: float, high: float, default: float) -> float:
    """Clamp values into [low, high], saturating ±inf to bounds and mapping NaN to default."""
    if -_INF < low <= value <= high < _INF:
        return value
    if math.isnan(value) or not (math.isfinite(low) and math.isfinite(high)):
        return default
    if low > high:
        low, high = high, low
    return low if value < low else (high if value > high else value)


def saturate_nonneg(value: float, high: float = 1e9) -> float:
    """Clamp values into [0, high], saturating +inf to high and mapping <=0, -inf, or NaN to 0."""
    if high <= 0.0 or math.isnan(high):
        return 0.0
    if 0.0 <= value <= high:
        return value
    if value > high:
        return high
    return 0.0


def clamp01(value: float) -> float:
    if value > 0.0:
        return value if value < 1.0 else 1.0
    return 0.0  # Includes NaN.


def smoothstep01(value: float) -> float:
    """Cubic Hermite ramp 3t^2 - 2t^3 clamped onto [0, 1]."""
    t = clamp01(value)
    return t * t * (3.0 - 2.0 * t)


def bounded_saturation_pool(cap: float, *values: float) -> float:
    """Combine nonnegative effects monotonically toward cap via remaining-headroom saturation."""
    if cap <= 0.0:
        return 0.0
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        v = values[0]
        return 0.0 if v <= 0.0 else (cap if v >= cap else v)
    if n == 2:
        a, b = values[0], values[1]
        if a <= 0.0:
            return 0.0 if b <= 0.0 else (cap if b >= cap else b)
        if b <= 0.0:
            return cap if a >= cap else a
        if a >= cap or b >= cap:
            return cap
        return a + b - (a * b) / cap
    combined = 0.0
    for v in values:
        if v <= 0.0:
            continue
        if v >= cap:
            return cap
        combined += (1.0 - combined / cap) * v
    return cap if combined > cap else combined


_POWERS_600 = np.arange(1, 601, dtype=float)
_POWERS_600.flags.writeable = False


def fill_response_rows(rows: np.ndarray, transition: np.ndarray, target: int) -> None:
    """Fill row k with the target row of transition raised to power k + 1."""
    n_rows = len(rows)
    if n_rows == 0:
        return
    if transition.shape == (2, 2) and n_rows > 2 and target in (0, 1):
        a = float(transition[0, 0])
        b = float(transition[0, 1])
        c = float(transition[1, 0])
        d = float(transition[1, 1])
        diff = a - d
        bc = b * c
        disc = diff * diff + 4.0 * bc
        if disc > 0.0 and disc > 1e-8 * (diff * diff + 4.0 * abs(bc)):
            delta = math.sqrt(disc)
            lam1 = 0.5 * (a + d + delta)
            lam2 = 0.5 * (a + d - delta)
            if 0.0 < lam2 < lam1:
                log1 = math.log1p(lam1 - 1.0) if 0.5 <= lam1 <= 1.5 else math.log(lam1)
                if n_rows * log1 < 700.0:
                    if diff >= 0.0:
                        u = 0.5 * (diff + delta)
                        p1_00 = u / delta
                        p2_00 = bc / (u * delta)
                    else:
                        v = 0.5 * (delta - diff)
                        p2_00 = v / delta
                        p1_00 = bc / (v * delta)
                    if target == 0:
                        r10, r11 = p1_00, b / delta
                        r20, r21 = p2_00, -r11
                    else:
                        r10, r11 = c / delta, p2_00
                        r20, r21 = -r10, p1_00
                    if max(abs(r10), abs(r11), abs(r20), abs(r21)) <= 1e3:
                        powers = _POWERS_600 if n_rows == 600 else np.arange(1, n_rows + 1, dtype=float)
                        log2 = math.log1p(lam2 - 1.0) if 0.5 <= lam2 <= 1.5 else math.log(lam2)
                        p1 = np.exp(powers * log1)
                        p2 = np.exp(powers * log2)
                        rows[:, 0] = r10 * p1 + r20 * p2
                        rows[:, 1] = r11 * p1 + r21 * p2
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


_EXP = math.exp
_EXPM1 = math.expm1
_LOG = math.log


def hill_function(c: float, c50: float, gamma: float) -> float:
    """Fractional effect (c/c50)^gamma / (1 + (c/c50)^gamma), in [0, 1].

    Returns 0 for non-positive or NaN inputs, saturates c = +inf to 1.0 when c50 and gamma are
    finite and positive, and saturates monotonically without overflow.
    """
    if not (0.0 < c < _INF and 0.0 < c50 < _INF and 0.0 < gamma < _INF):
        if c == _INF and 0.0 < c50 < _INF and 0.0 < gamma < _INF:
            return 1.0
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


def commit_arterial_step(
    arterial: float,
    central_before: float,
    central_after: float,
    circulation: float,
) -> float:
    """Commit an instantaneous central concentration change into arterial state monotonically.

    At circ == 0, arterial stays frozen. At circ == 1 with arterial == central_before,
    arterial tracks central_after directly. When central moves toward an already-lagged
    arterial value, only the portion crossing arterial is applied so arterial always
    stays within the convex hull [min(arterial, central_before, central_after),
    max(arterial, central_before, central_after)].
    """
    if central_after == central_before and -_INF < arterial < _INF and -_INF < central_before < _INF:
        return arterial
    if circulation >= 1.0 and arterial == central_before and -_INF < central_after < _INF and -_INF < arterial < _INF:
        return central_after
    if not math.isfinite(arterial):
        return central_after if math.isfinite(central_after) else 0.0
    if not (math.isfinite(central_before) and math.isfinite(central_after)):
        return arterial
    circ = clamp01(circulation)
    if circ <= 0.0:
        return arterial
    dc = central_after - central_before
    if dc > 0.0:
        eff_dc = min(dc, max(0.0, central_after - arterial))
    elif dc < 0.0:
        eff_dc = max(dc, min(0.0, central_after - arterial))
    else:
        return arterial
    return arterial + circ * eff_dc


def advance_arterial_lag(
    arterial: float,
    central_before: float,
    central_after: float,
    dt: float,
    circulation: float,
    tau_s: float,
) -> float:
    """Advance an arterial-sample concentration continuously and monotonically across circulation.

    Solves the piecewise-exact transport ODE over [0, dt] for a linear central ramp:
    - When central is constant or moving away from arterial (or arterial == central_before):
      d(art)/dt = circ * d(central)/dt + (circ / tau_s) * (central - art).
    - When central is moving toward a lagged arterial value:
      d(art)/dt = (circ / tau_s) * (central - art) until any exact crossing time t*,
      after which the first branch resumes from lag = 0.
    Guarantees zero lag when circ == 1 and arterial == central_before, strict freeze at
    circ == 0, exact dt-invariance, and convex-hull monotonicity without negative undershoot.
    """
    if arterial == central_before == central_after and -_INF < arterial < _INF:
        return arterial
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
    if not (math.isfinite(dc) and math.isfinite(lag_before)):
        scaled = advance_arterial_lag(
            0.5 * arterial, 0.5 * central_before, 0.5 * central_after, dt, circulation, tau_s
        )
        res = 2.0 * scaled
        if math.isfinite(res):
            return res
        lo = min(arterial, central_before, central_after)
        hi = max(arterial, central_before, central_after)
        return lo if res < lo else hi
    k_dt = (dt * circ) / tau_s
    if dc * lag_before > 0.0:
        # Central moves toward arterial: integrate pure relaxation until exact crossing (if any).
        ratio = (k_dt * lag_before) / dc
        no_cross = (not math.isfinite(ratio)) or (k_dt <= 700.0 and ratio >= _EXPM1(k_dt))
        if not no_cross:
            t_star_frac = math.log1p(ratio) / k_dt
            if t_star_frac >= 1.0:
                no_cross = True
            else:
                if circ >= 1.0:
                    return central_after
                dc_rem = dc * (1.0 - t_star_frac)
                k_dt_rem = k_dt * (1.0 - t_star_frac)
                mean_rem = -_EXPM1(-k_dt_rem) / k_dt_rem if k_dt_rem > 1e-12 else 1.0 - 0.5 * k_dt_rem
                lag_after = -(1.0 - circ) * dc_rem * mean_rem
                lag_tol = max(1e-15, 1e-12 * max(abs(central_after), abs(lag_before), abs(dc)))
                return central_after if abs(lag_after) < lag_tol else central_after + lag_after
        decay = _EXP(-k_dt) if k_dt <= 700.0 else 0.0
        mean_decay = -_EXPM1(-k_dt) / k_dt if k_dt > 1e-12 else 1.0 - 0.5 * k_dt
        lag_after = lag_before * decay - dc * mean_decay
        lag_tol = max(1e-15, 1e-12 * max(abs(central_after), abs(lag_before), abs(dc)))
        return central_after if abs(lag_after) < lag_tol else central_after + lag_after

    decay = _EXP(-k_dt) if k_dt <= 700.0 else 0.0
    if circ >= 1.0:
        lag_after = lag_before * decay
    else:
        mean_decay = -_EXPM1(-k_dt) / k_dt if k_dt > 1e-12 else 1.0 - 0.5 * k_dt
        lag_after = lag_before * decay - (1.0 - circ) * dc * mean_decay
    lag_tol = max(1e-15, 1e-12 * max(abs(central_after), abs(lag_before), abs(dc)))
    if abs(lag_after) < lag_tol:
        lag_after = 0.0
    return central_after + lag_after
