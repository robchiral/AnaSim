"""Albumin and phosphate charge at 37 °C (Figge 2018, Tables A1-A2)."""

import math
from dataclasses import dataclass

import numpy as np

_LN10 = math.log(10.0)
_CELLULAR_PK = 6.96
_TRANSITION_K = 10.0**6.9
_ACID_RAW = ((1, 8.5), (98, 3.9), (18, 11.7), (1, 3.1))
_BASIC_RAW = (
    (24, 12.5), (2, 5.8), (2, 6.15), (2, 7.51), (2, 7.685), (1, 7.86), (50, 10.3),
    (1, 7.31), (1, 6.75), (1, 6.36), (1, 4.85), (1, 5.76), (1, 6.17),
    (1, 6.73), (1, 5.82), (1, 5.10), (1, 6.70), (1, 6.20), (1, 8.0),
)
_ACID_TOTAL = float(sum(n for n, _ in _ACID_RAW))
_FIXED_SITES = tuple((float(n), 10.0**pk) for n, pk in (*_ACID_RAW, *_BASIC_RAW))
_TRANSITION_SITES = tuple(10.0**pk for pk in (7.12, 7.22, 7.10, 7.49, 7.01))

_TABLE_MIN_PH = 5.0
_TABLE_MAX_PH = 10.0
_TABLE_STEPS = 1250  # h = 0.004 pH units; cubic Hermite error < 2e-12 (values) and < 2e-9 (derivatives).
_TABLE_H = (_TABLE_MAX_PH - _TABLE_MIN_PH) / _TABLE_STEPS
_TABLE_INV_H = _TABLE_STEPS / (_TABLE_MAX_PH - _TABLE_MIN_PH)


def _exact_buffer_coefficients(ph: float) -> tuple[float, float, float, float]:
    """Exact albumin charge per g and phosphate charge per mmol, with pH derivatives."""
    ph_safe = max(-20.0, min(40.0, float(ph)))
    x = math.exp(_LN10 * ph_safe)
    charge = _ACID_TOTAL
    deriv = 0.0
    for count, constant in _FIXED_SITES:
        fraction = constant / (x + constant)
        charge -= count * fraction
        deriv += count * fraction * (1.0 - fraction)
    transition = x / (x + _TRANSITION_K)
    shift = math.exp((-0.4 * _LN10) * transition)
    slope = 1.0 + 0.4 * _LN10 * transition * (1.0 - transition)
    trans_deriv = 0.0
    for constant in _TRANSITION_SITES:
        constant *= shift
        fraction = constant / (x + constant)
        charge -= fraction
        trans_deriv += fraction * (1.0 - fraction)
    derivative = _LN10 * (deriv + slope * trans_deriv)
    q1 = 1.22e-2 * x
    q2 = q1 * 2.19e-7 * x
    q3 = q2 * 1.66e-12 * x
    denominator = 1.0 + q1 + q2 + q3
    phosphate = (q1 + 2.0 * q2 + 3.0 * q3) / denominator
    phosphate_derivative = _LN10 * (
        (q1 + 4.0 * q2 + 9.0 * q3) / denominator - phosphate * phosphate
    )
    return charge / 66.5, derivative / 66.5, phosphate, phosphate_derivative


_HERMITE_TABLE: tuple[tuple[float, float, float, float, float, float, float, float], ...] | None = None


def _build_hermite_table() -> tuple[tuple[float, float, float, float, float, float, float, float], ...]:
    phs = _TABLE_MIN_PH + np.arange(_TABLE_STEPS + 1, dtype=np.float64) * _TABLE_H
    x = np.power(10.0, phs)
    charge = np.full_like(x, _ACID_TOTAL)
    deriv = np.zeros_like(x)
    for count, constant in _FIXED_SITES:
        fraction = constant / (x + constant)
        charge -= count * fraction
        deriv += count * fraction * (1.0 - fraction)
    transition = x / (x + _TRANSITION_K)
    shift = np.power(10.0, -0.4 * transition)
    slope = 1.0 + 0.4 * _LN10 * transition * (1.0 - transition)
    trans_deriv = np.zeros_like(x)
    for constant in _TRANSITION_SITES:
        shifted = constant * shift
        fraction = shifted / (x + shifted)
        charge -= fraction
        trans_deriv += fraction * (1.0 - fraction)
    a = charge / 66.5
    da = (_LN10 * (deriv + slope * trans_deriv)) / 66.5
    q1 = 1.22e-2 * x
    q2 = q1 * 2.19e-7 * x
    q3 = q2 * 1.66e-12 * x
    denom = 1.0 + q1 + q2 + q3
    p = (q1 + 2.0 * q2 + 3.0 * q3) / denom
    dp = _LN10 * ((q1 + 4.0 * q2 + 9.0 * q3) / denom - p * p)
    h = _TABLE_H
    a0, a1 = a[:-1], a[1:]
    m0, m1 = da[:-1] * h, da[1:] * h
    ac2 = 3.0 * (a1 - a0) - 2.0 * m0 - m1
    ac3 = 2.0 * (a0 - a1) + m0 + m1
    p0, p1 = p[:-1], p[1:]
    n0, n1 = dp[:-1] * h, dp[1:] * h
    pc2 = 3.0 * (p1 - p0) - 2.0 * n0 - n1
    pc3 = 2.0 * (p0 - p1) + n0 + n1
    return tuple(
        zip(
            a0.tolist(), m0.tolist(), ac2.tolist(), ac3.tolist(),
            p0.tolist(), n0.tolist(), pc2.tolist(), pc3.tolist(),
            strict=True,
        )
    )


def get_hermite_table() -> tuple[tuple[float, float, float, float, float, float, float, float], ...]:
    global _HERMITE_TABLE
    if _HERMITE_TABLE is None:
        _HERMITE_TABLE = _build_hermite_table()
    return _HERMITE_TABLE


def buffer_coefficients(ph: float) -> tuple[float, float, float, float]:
    """Albumin charge per g and phosphate charge per mmol, with pH derivatives."""
    if not math.isfinite(ph):
        raise ValueError("ph must be finite")
    if ph < _TABLE_MIN_PH or ph >= _TABLE_MAX_PH:
        return _exact_buffer_coefficients(ph)
    table = _HERMITE_TABLE
    if table is None:
        table = get_hermite_table()
    scaled = (ph - _TABLE_MIN_PH) * _TABLE_INV_H
    idx = int(scaled)
    t = scaled - idx
    a0, a1, a2, a3, p0, p1, p2, p3 = table[idx]
    alb = ((a3 * t + a2) * t + a1) * t + a0
    alb_ph = ((3.0 * a3 * t + 2.0 * a2) * t + a1) * _TABLE_INV_H
    pi = ((p3 * t + p2) * t + p1) * t + p0
    pi_ph = ((3.0 * p3 * t + 2.0 * p2) * t + p1) * _TABLE_INV_H
    return alb, alb_ph, pi, pi_ph


def buffer_bases(ph: float) -> tuple[float, float]:
    """Albumin charge per g and phosphate charge per mmol (values only)."""
    if not math.isfinite(ph):
        raise ValueError("ph must be finite")
    if ph < _TABLE_MIN_PH or ph >= _TABLE_MAX_PH:
        alb, _, pi, _ = _exact_buffer_coefficients(ph)
        return alb, pi
    table = _HERMITE_TABLE
    if table is None:
        table = get_hermite_table()
    scaled = (ph - _TABLE_MIN_PH) * _TABLE_INV_H
    idx = int(scaled)
    t = scaled - idx
    a0, a1, a2, a3, p0, p1, p2, p3 = table[idx]
    return ((a3 * t + a2) * t + a1) * t + a0, ((p3 * t + p2) * t + p1) * t + p0


@dataclass(frozen=True, slots=True)
class PlasmaBuffers:
    albumin_g_l: float
    phosphate_mmol_l: float
    cellular_mmol_l: float = 0.0  # Weak acid at pK 6.96 (Rees 2010), for extracellular buffering (Wooten 2010).

    def __post_init__(self) -> None:
        for name, val in (
            ("albumin_g_l", self.albumin_g_l),
            ("phosphate_mmol_l", self.phosphate_mmol_l),
            ("cellular_mmol_l", self.cellular_mmol_l),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val!r}")

    def contents(self, ph: float) -> tuple[float, float]:
        albumin, albumin_ph, phosphate, phosphate_ph = buffer_coefficients(ph)
        if self.cellular_mmol_l == 0.0:
            return (
                self.albumin_g_l * albumin + self.phosphate_mmol_l * phosphate,
                self.albumin_g_l * albumin_ph + self.phosphate_mmol_l * phosphate_ph,
            )
        exponent = _LN10 * (_CELLULAR_PK - ph)
        if exponent >= 700.0:
            cellular = 0.0
        elif exponent <= -700.0:
            cellular = 1.0
        else:
            cellular = 1.0 / (1.0 + math.exp(exponent))
        return (self.albumin_g_l * albumin + self.phosphate_mmol_l * phosphate
                + self.cellular_mmol_l * cellular,
                self.albumin_g_l * albumin_ph + self.phosphate_mmol_l * phosphate_ph
                + self.cellular_mmol_l * _LN10 * cellular * (1.0 - cellular))
