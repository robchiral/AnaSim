"""Shared blood-gas oxygen dissociation and temperature-scaling math.

Used by both the native lung (`RespiratoryModel`) and extracorporeal membrane
oxygenators for shared P50/temperature scaling, O2/CO2 content conversions, and
mass-conservation accounting across both exchange sites.
"""

from __future__ import annotations

import math

from anasim.core.utils import clamp

O2_PER_HB = 0.0134  # STPD L O2 per L blood per g/dL Hb (1.34 mL/g).
O2_SOLUBILITY = 0.000031  # STPD L O2 per L blood per mmHg at 37 °C.
O2_EXP_DECAY = math.log(10.0) / 29.25
_INV_P50_STD_SQ = 1.0 / (26.8 * 26.8)
_INF = math.inf
_EXP = math.exp
_LOG = math.log


def temperature_pco2_scale(temp_c: float) -> float:
    """Anaerobic Rosenthal/Bradley PCO2 ratio PCO2(temp_c) / PCO2(37 °C)."""
    if not math.isfinite(temp_c):
        raise ValueError("temp_c must be finite")
    t_eff = clamp(temp_c, 0.0, 50.0)
    return 10.0 ** (-0.019 * (37.0 - t_eff))


def temperature_o2_solubility(temp_c: float) -> float:
    """Dissolved O2 solubility in blood (STPD L / L / mmHg) at temp_c."""
    if not math.isfinite(temp_c):
        raise ValueError("temp_c must be finite")
    t_eff = clamp(temp_c, 0.0, 50.0)
    return O2_SOLUBILITY * max(0.5, 1.0 + 0.013 * (37.0 - t_eff))


def temperature_p50(temp_c: float) -> float:
    """Dash 2016 Eq. 9d above 10 °C, with a positive C1 exponential tail below 10 °C."""
    if not math.isfinite(temp_c):
        raise ValueError("temp_c must be finite")
    if temp_c < 10.0:
        # At 10 °C (delta = -27): P50 = 4.9007 mmHg, dP50/dT = 0.6873 mmHg/°C.
        p50_10 = 26.8 + (-27.0) * (1.435 + (-27.0) * (0.04163 + (-27.0) * 0.000686))
        slope_10 = 1.435 + (-27.0) * (2.0 * 0.04163 + 3.0 * (-27.0) * 0.000686)
        exponent = max(-50.0, (slope_10 / p50_10) * (temp_c - 10.0))
        return max(0.5, p50_10 * math.exp(exponent))
    delta = min(temp_c, 45.0) - 37.0
    return 26.8 + delta * (1.435 + delta * (0.04163 + delta * 0.000686))


def acid_base_p50(
    ph_37: float,
    pco2_37: float,
    temp_c: float = 37.0,
    *,
    temp_p50: float | None = None,
    pco2_scale: float | None = None,
    at_37: bool = False,
    methb_fraction: float = 0.0,
) -> float:
    """Dash 2016 Eqs. 9-10 at in-vivo temperature (or 37 °C for ABG warming).

    Internal chemistry tracks 37 °C alpha-stat pH and PCO2; converting to
    in-vivo pH and PCO2 applies the Bohr/CO2 shifts consistently with
    temperature-dependent P50. Dash uses pH_RBC = 0.795 pH_plasma + 1.357.
    Human whole-blood alkaline Bohr shift saturates near pH 6.4 (P50 ~70 mmHg
    at 37 °C, unchanged down to pH 6.0 and PCO2 30->90 mmHg; Refsum 1997), so
    pH and PCO2 inputs are bounded to prevent polynomial divergence beyond the
    Dash 2016 fit range. Fe3+ heme oxidation (methb_fraction > 0) left-shifts
    P50 via allosteric coupling.
    """
    if at_37:
        if not (-_INF < ph_37 + pco2_37 < _INF):
            if not (math.isfinite(ph_37) and math.isfinite(pco2_37)):
                raise ValueError("ph_37 and pco2_37 must be finite")
        ph, pco2, t_p50 = ph_37, pco2_37, 26.8
    else:
        if not (-_INF < ph_37 + pco2_37 + temp_c < _INF):
            if not (math.isfinite(ph_37) and math.isfinite(pco2_37)):
                raise ValueError("ph_37 and pco2_37 must be finite")
            if not math.isfinite(temp_c):
                raise ValueError("temp_c must be finite")
        scale = temperature_pco2_scale(temp_c) if pco2_scale is None else pco2_scale
        ph = ph_37 + 0.0147 * (37.0 - temp_c)
        pco2 = pco2_37 * scale
        t_p50 = temperature_p50(temp_c) if temp_p50 is None else temp_p50
    ph_eff = 6.4 if ph < 6.4 else (7.8 if ph > 7.8 else ph)
    pco2_eff = 10.0 if pco2 < 10.0 else (100.0 if pco2 > 100.0 else pco2)
    delta_ph = 0.795 * (ph_eff - 7.4)
    delta_co2 = pco2_eff - 40.0
    ph_factor = 26.8 + delta_ph * (-25.535 + delta_ph * (10.646 - 1.764 * delta_ph))
    co2_factor = 26.8 + delta_co2 * (0.1273 + 0.0001083 * delta_co2)
    p50 = t_p50 * ph_factor * co2_factor * _INV_P50_STD_SQ
    if methb_fraction > 0.0:
        p50 *= 1.0 - 0.55 * (0.70 if methb_fraction >= 0.70 else methb_fraction)
    return p50 if p50 > 0.5 else 0.5


def saturation_at_p50(pao2: float, p50: float) -> float:
    """Dash 2016 Eqs. 6 and 11, including low-saturation cooperativity."""
    if not (0.0 < p50 < _INF):
        raise ValueError("p50 must be positive and finite")
    if not (0.0 < pao2 < _INF):
        return 1.0 if pao2 == _INF else 0.0
    exponent = 2.82 - 1.20 * _EXP(-pao2 * O2_EXP_DECAY)
    log_ratio = -exponent * _LOG(pao2 / p50)
    if log_ratio >= 700.0:
        return 0.0
    if log_ratio <= -700.0:
        return 1.0
    return 1.0 / (1.0 + _EXP(log_ratio))


def saturation_gradient(pao2: float, p50: float) -> tuple[float, float]:
    """S and dS/dPO2 share the pressure-dependent Hill exponent."""
    if not (0.0 < p50 < _INF):
        raise ValueError("p50 must be positive and finite")
    if not (0.0 < pao2 < _INF):
        return (1.0, 0.0) if pao2 == _INF else (0.0, 0.0)
    correction = 1.20 * _EXP(-pao2 * O2_EXP_DECAY)
    exponent = 2.82 - correction
    exponent_derivative = O2_EXP_DECAY * correction
    log_p_over_p50 = _LOG(pao2 / p50)
    log_ratio = -exponent * log_p_over_p50
    if log_ratio >= 700.0:
        return 0.0, 0.0
    if log_ratio <= -700.0:
        return 1.0, 0.0
    sat = 1.0 / (1.0 + _EXP(log_ratio))
    raw_slope = exponent / pao2 + exponent_derivative * log_p_over_p50
    deriv = sat * (1.0 - sat) * raw_slope
    return sat, (deriv if deriv > 0.0 else 0.0)


def oxygen_content(
    pressure: float,
    hb: float,
    p50: float,
    solubility: float = O2_SOLUBILITY,
) -> tuple[float, float]:
    """STPD L O2 per L blood and derivative per mmHg."""
    if not (0.0 < p50 < _INF):
        raise ValueError("p50 must be positive and finite")
    h = hb if (0.0 < hb < _INF) else (1e6 if hb == _INF else 0.0)
    s = solubility if (0.0 <= solubility < _INF) else 0.0
    if pressure == _INF:
        return (math.inf if s > 0.0 else O2_PER_HB * h), s
    p = pressure if (0.0 < pressure < _INF) else 0.0
    saturation, derivative = saturation_gradient(p, p50)
    return O2_PER_HB * h * saturation + s * p, O2_PER_HB * h * derivative + s


def po2_and_sat_from_content(
    content: float,
    hb: float,
    p50: float,
    previous: float,
    solubility: float = O2_SOLUBILITY,
) -> tuple[float, float]:
    """Invert total blood O2 content (STPD L/L) to (PO2 mmHg, saturation fraction)."""
    if not (0.0 < p50 < _INF and 0.0 < solubility < _INF and -_INF < hb < _INF and -_INF < content < _INF):
        if not (0.0 < p50 < _INF):
            raise ValueError("p50 must be positive and finite")
        if not (0.0 < solubility < _INF):
            raise ValueError("solubility must be positive and finite")
        if not (-_INF < hb < _INF):
            raise ValueError("hb must be finite")
        raise ValueError("O2 content must be finite")
    if content <= 0.0:
        return 0.0, 0.0
    bound_capacity = O2_PER_HB * hb if hb > 0.0 else 0.0
    upper = content / solubility
    if not (-_INF < upper < _INF):
        raise ValueError("O2 content exceeds finite PO2 range")
    if bound_capacity <= 0.0:
        return upper, 0.0
    lower = 0.0
    if upper <= 0.0:
        return 0.0, 0.0
    min_guess = min(1e-6, 0.5 * upper, 0.5 * p50)
    prev = previous if (-_INF < previous < _INF) else min(p50, 0.5 * upper)
    pressure = min_guess if prev < min_guess else (upper if prev > upper else prev)
    abs_tol = min(1e-12, 1e-9 * content)
    span_tol = 1e-12 * (upper if upper > 1.0 else 1.0)
    exp_fn = _EXP
    log_fn = _LOG
    decay = O2_EXP_DECAY
    log_p50 = log_fn(p50)
    for _ in range(96):
        correction = 1.20 * exp_fn(-pressure * decay)
        exponent = 2.82 - correction
        log_p_over_p50 = log_fn(pressure) - log_p50
        log_ratio = -exponent * log_p_over_p50
        if log_ratio >= 700.0:
            saturation = 0.0
            saturation_derivative = 0.0
        elif log_ratio <= -700.0:
            saturation = 1.0
            saturation_derivative = 0.0
        else:
            saturation = 1.0 / (1.0 + exp_fn(log_ratio))
            raw_slope = exponent / pressure + decay * correction * log_p_over_p50
            d_sat = saturation * (1.0 - saturation) * raw_slope
            saturation_derivative = d_sat if d_sat > 0.0 else 0.0
        value = bound_capacity * saturation + solubility * pressure
        residual = value - content
        if abs(residual) <= abs_tol or (upper - lower) <= span_tol:
            return pressure, saturation
        derivative = bound_capacity * saturation_derivative + solubility
        if residual > 0.0:
            upper = pressure
        else:
            lower = pressure
        step = residual / derivative
        candidate = pressure - step
        if lower < candidate < upper:
            if abs(step) <= 1e-4 * (pressure if pressure > 1e-3 else 1e-3):
                sat_next = (content - solubility * candidate) / bound_capacity
                if sat_next <= 0.0:
                    sat_next = 0.0
                elif sat_next >= 1.0:
                    sat_next = 1.0
                return candidate, sat_next
            next_pressure = candidate
        elif lower == 0.0 and p50 < 0.25 * upper and pressure > p50:
            next_pressure = p50
        else:
            next_pressure = 0.5 * (lower + upper)
        if next_pressure == pressure:
            return pressure, saturation
        pressure = next_pressure
    raise RuntimeError("Blood O2 content solve did not converge")


def _bohr_shift_update(
    po2: float,
    sat: float,
    p50: float,
    new_p50: float,
    hb_g_dl: float,
    sol: float,
    dsol: float = 0.0,
) -> tuple[float, float] | None:
    """First-order implicit Bohr/solubility update at fixed O2 content for small shifts."""
    if not (hb_g_dl > 0.0 and 0.0 < po2 < _INF and 0.0 < sat < 1.0):
        return None
    bound = O2_PER_HB * hb_g_dl
    corr = 1.20 * _EXP(-po2 * O2_EXP_DECAY)
    expn = 2.82 - corr
    s_1ms = sat * (1.0 - sat)
    ds_dp50 = -s_1ms * expn / p50
    raw_slope = expn / po2 + O2_EXP_DECAY * corr * _LOG(po2 / p50)
    if raw_slope <= 0.0:
        return None
    ds_dp = s_1ms * raw_slope
    dp50 = new_p50 - p50
    dp = -(bound * ds_dp50 * dp50 + po2 * dsol) / (bound * ds_dp + sol)
    p_cand = po2 + dp
    if not (p_cand > 0.0 and abs(dp) <= 1e-4 * (po2 if po2 > 1e-3 else 1e-3)):
        return None
    s_cand = sat + ds_dp * dp + ds_dp50 * dp50
    return p_cand, (0.0 if s_cand <= 0.0 else (1.0 if s_cand >= 1.0 else s_cand))


def resolve_blood_contents(
    chemistry,
    co2_mmol_l: float,
    o2_l_l: float,
    base_meq_l: float,
    hb_g_dl: float,
    temp_c: float,
    pco2_guess: float = 40.0,
    ph_guess: float = 7.4,
    po2_guess: float = 95.0,
    *,
    temp_p50: float | None = None,
    pco2_scale: float | None = None,
    solubility: float | None = None,
    methb_fraction: float = 0.0,
    p50_guess: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Solve coupled CO2/pH/O2 equilibrium for a blood sample.

    Returns (pco2_37, ph_37, po2_in_vivo, saturation, p50, plasma_hco3).
    When provided, p50_guess must match acid_base_p50(ph_guess, pco2_guess, temp_c, ...).
    """
    sol = temperature_o2_solubility(temp_c) if solubility is None else solubility
    t_p50 = temperature_p50(temp_c) if temp_p50 is None else temp_p50
    c_scale = temperature_pco2_scale(temp_c) if pco2_scale is None else pco2_scale
    pco2, ph = pco2_guess, ph_guess
    if p50_guess is not None and 0.0 < p50_guess < _INF:
        p50 = p50_guess
    else:
        p50 = acid_base_p50(
            ph, pco2, temp_c,
            temp_p50=t_p50, pco2_scale=c_scale, methb_fraction=methb_fraction,
        )
    po2_resolved = False
    po2 = po2_guess
    sat = 0.0
    if (
        1e-6 <= po2_guess < _INF
        and 0.0 < hb_g_dl < _INF
        and 0.0 < o2_l_l < _INF
        and 0.0 < p50 < _INF
        and 0.0 < sol < _INF
        and sol * po2_guess <= o2_l_l
    ):
        bound_cap = O2_PER_HB * hb_g_dl
        corr = 1.20 * _EXP(-po2_guess * O2_EXP_DECAY)
        expn = 2.82 - corr
        log_p_over_p50 = _LOG(po2_guess) - _LOG(p50)
        log_ratio = -expn * log_p_over_p50
        if -700.0 < log_ratio < 700.0:
            s0 = 1.0 / (1.0 + _EXP(log_ratio))
            res0 = bound_cap * s0 + sol * po2_guess - o2_l_l
            abs_tol = 1e-12 if 1e-12 < 1e-9 * o2_l_l else 1e-9 * o2_l_l
            if -abs_tol <= res0 <= abs_tol:
                po2 = po2_guess
                sat = s0
                po2_resolved = True
            else:
                raw_slope = expn / po2_guess + O2_EXP_DECAY * corr * log_p_over_p50
                if raw_slope > 0.0:
                    deriv0 = bound_cap * s0 * (1.0 - s0) * raw_slope + sol
                    step0 = res0 / deriv0
                    p_cand = po2_guess - step0
                    if (
                        0.0 < p_cand
                        and sol * p_cand < o2_l_l
                        and abs(step0) <= 1e-4 * (po2_guess if po2_guess > 1e-3 else 1e-3)
                    ):
                        sat_next = (o2_l_l - sol * p_cand) / bound_cap
                        sat = 0.0 if sat_next <= 0.0 else (1.0 if sat_next >= 1.0 else sat_next)
                        po2 = p_cand
                        po2_resolved = True
    if not po2_resolved:
        po2, sat = po2_and_sat_from_content(o2_l_l, hb_g_dl, p50, po2_guess, solubility=sol)
    hco3 = 24.5
    iterate_fast = chemistry.iterate_contents_fast
    for _ in range(24):
        converged, next_ph, next_pco2, hco3 = iterate_fast(co2_mmol_l, base_meq_l, sat, pco2, ph)
        d_ph = abs(next_ph - ph)
        d_pco2 = abs(next_pco2 - pco2)
        ph, pco2 = next_ph, next_pco2
        if (d_ph > 1e-12 or d_pco2 > 1e-10) if converged else (d_ph > 0.0 or d_pco2 > 0.0):
            new_p50 = acid_base_p50(
                ph, pco2, temp_c,
                temp_p50=t_p50, pco2_scale=c_scale, methb_fraction=methb_fraction,
            )
            abs_dp50 = abs(new_p50 - p50)
            if abs_dp50 > 1e-11 * p50:
                shifted = (
                    _bohr_shift_update(po2, sat, p50, new_p50, hb_g_dl, sol)
                    if abs_dp50 <= 1e-4 * p50
                    else None
                )
                p50 = new_p50
                if shifted is not None:
                    po2, sat = shifted
                else:
                    po2, sat = po2_and_sat_from_content(o2_l_l, hb_g_dl, p50, po2, solubility=sol)
            else:
                p50 = new_p50
        if converged:
            break
    else:
        raise RuntimeError("Blood O2/CO2 equilibrium did not converge")
    return pco2, ph, po2, sat, p50, hco3
