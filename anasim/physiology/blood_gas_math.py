"""Shared blood-gas oxygen dissociation and temperature-scaling math.

Used by both the native lung (`RespiratoryModel`) and extracorporeal membrane
oxygenators so O2/CO2 equilibrium and conservation laws remain identical across
both exchange sites.
"""

from __future__ import annotations

import math

from anasim.core.utils import clamp, clamp01

O2_PER_HB = 0.0134  # STPD L O2 per L blood per g/dL Hb (1.34 mL/g).
O2_SOLUBILITY = 0.000031  # STPD L O2 per L blood per mmHg at 37 °C.
O2_EXP_DECAY = math.log(10.0) / 29.25


def temperature_pco2_scale(temp_c: float) -> float:
    """Anaerobic Rosenthal/Bradley PCO2 ratio PCO2(temp_c) / PCO2(37 °C)."""
    return 10.0 ** (-0.019 * (37.0 - temp_c))


def temperature_o2_solubility(temp_c: float) -> float:
    """Dissolved O2 solubility in blood (STPD L / L / mmHg) at temp_c."""
    return O2_SOLUBILITY * max(0.5, 1.0 + 0.013 * (37.0 - temp_c))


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
    dpg_fraction: float = 1.0,
    methb_fraction: float = 0.0,
) -> float:
    """Dash 2016 Eqs. 9-10 at in-vivo temperature (or 37 °C for ABG warming).

    Internal chemistry tracks 37 °C alpha-stat pH and PCO2; converting to
    in-vivo pH and PCO2 applies the Bohr/CO2 shifts consistently with
    temperature-dependent P50. Dash uses pH_RBC = 0.795 pH_plasma + 1.357.
    Human whole-blood alkaline Bohr shift saturates near pH 6.4 (P50 ~70 mmHg
    at 37 °C, unchanged down to pH 6.0 and PCO2 30->90 mmHg; Refsum 1997), so
    pH and PCO2 inputs are bounded to prevent polynomial divergence beyond the
    Dash 2016 fit range. 2,3-DPG depletion (dpg_fraction < 1.0, Bennett-Guerrero
    2007) left-shifts P50 by up to 28% (Dash 2016 Eq. 9c), and Fe3+ heme
    oxidation (methb_fraction > 0) further left-shifts P50 via allosteric coupling.
    """
    if at_37:
        ph, pco2, t_p50 = ph_37, pco2_37, 26.8
    else:
        scale = temperature_pco2_scale(temp_c) if pco2_scale is None else pco2_scale
        ph = ph_37 + 0.0147 * (37.0 - temp_c)
        pco2 = pco2_37 * scale
        t_p50 = temperature_p50(temp_c) if temp_p50 is None else temp_p50
    ph_eff = clamp(ph, 6.4, 7.8)
    pco2_eff = clamp(pco2, 10.0, 100.0)
    delta_ph = 0.795 * (ph_eff - 7.4)
    delta_co2 = pco2_eff - 40.0
    ph_factor = 26.8 + delta_ph * (-25.535 + delta_ph * (10.646 - 1.764 * delta_ph))
    co2_factor = 26.8 + delta_co2 * (0.1273 + 0.0001083 * delta_co2)
    p50 = t_p50 * ph_factor * co2_factor / 26.8**2
    if dpg_fraction < 1.0:
        p50 *= 1.0 - 0.28 * (1.0 - clamp01(dpg_fraction))
    if methb_fraction > 0.0:
        p50 *= 1.0 - 0.55 * clamp(methb_fraction, 0.0, 0.70)
    return max(0.5, p50)


def saturation_at_p50(pao2: float, p50: float) -> float:
    """Dash 2016 Eqs. 6 and 11, including low-saturation cooperativity."""
    if not math.isfinite(p50) or p50 <= 0.0:
        raise ValueError("p50 must be positive and finite")
    if not math.isfinite(pao2) or pao2 <= 0.0:
        return 0.0
    exponent = 2.82 - 1.20 * math.exp(-pao2 * O2_EXP_DECAY)
    log_ratio = exponent * (math.log(p50) - math.log(pao2))
    if log_ratio >= 700.0:
        return 0.0
    if log_ratio <= -700.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(log_ratio))


def saturation_gradient(pao2: float, p50: float) -> tuple[float, float]:
    """S and dS/dPO2 share the pressure-dependent Hill exponent."""
    if not math.isfinite(p50) or p50 <= 0.0:
        raise ValueError("p50 must be positive and finite")
    if not math.isfinite(pao2) or pao2 <= 0.0:
        return 0.0, 0.0
    correction = 1.20 * math.exp(-pao2 * O2_EXP_DECAY)
    exponent = 2.82 - correction
    exponent_derivative = O2_EXP_DECAY * correction
    log_p_over_p50 = math.log(pao2) - math.log(p50)
    log_ratio = -exponent * log_p_over_p50
    if log_ratio >= 700.0:
        return 0.0, 0.0
    if log_ratio <= -700.0:
        return 1.0, 0.0
    sat = 1.0 / (1.0 + math.exp(log_ratio))
    raw_slope = exponent / pao2 + exponent_derivative * log_p_over_p50
    derivative = max(0.0, sat * (1.0 - sat) * raw_slope)
    return sat, derivative


def oxygen_content(
    pressure: float,
    hb: float,
    p50: float,
    solubility: float = O2_SOLUBILITY,
) -> tuple[float, float]:
    """STPD L O2 per L blood and derivative per mmHg."""
    saturation, derivative = saturation_gradient(pressure, p50)
    return O2_PER_HB * hb * saturation + solubility * pressure, O2_PER_HB * hb * derivative + solubility


def po2_and_sat_from_content(
    content: float,
    hb: float,
    p50: float,
    previous: float,
    solubility: float = O2_SOLUBILITY,
) -> tuple[float, float]:
    """Invert total blood O2 content (STPD L/L) to (PO2 mmHg, saturation fraction)."""
    if not math.isfinite(p50) or p50 <= 0.0:
        raise ValueError("p50 must be positive and finite")
    if not math.isfinite(solubility) or solubility <= 0.0:
        raise ValueError("solubility must be positive and finite")
    if not math.isfinite(content) or content <= 0.0:
        return 0.0, 0.0
    bound_capacity = O2_PER_HB * max(0.0, hb)
    if bound_capacity <= 0.0:
        return content / solubility, 0.0
    lower, upper = 0.0, content / solubility
    if upper <= 0.0:
        return 0.0, 0.0
    min_guess = min(1e-6, 0.5 * upper)
    prev = previous if math.isfinite(previous) else min_guess
    pressure = max(min_guess, min(upper, prev))
    abs_tol = min(1e-12, 1e-9 * content)
    log_p50 = math.log(p50)
    for _ in range(48):
        correction = 1.20 * math.exp(-pressure * O2_EXP_DECAY)
        exponent = 2.82 - correction
        log_p_over_p50 = math.log(pressure) - log_p50
        log_ratio = -exponent * log_p_over_p50
        if log_ratio >= 700.0:
            saturation = 0.0
            saturation_derivative = 0.0
        elif log_ratio <= -700.0:
            saturation = 1.0
            saturation_derivative = 0.0
        else:
            saturation = 1.0 / (1.0 + math.exp(log_ratio))
            raw_slope = exponent / pressure + O2_EXP_DECAY * correction * log_p_over_p50
            saturation_derivative = max(0.0, saturation * (1.0 - saturation) * raw_slope)
        value = bound_capacity * saturation + solubility * pressure
        residual = value - content
        if abs(residual) <= abs_tol or (upper - lower) <= 1e-12 * max(1.0, upper):
            return pressure, saturation
        derivative = bound_capacity * saturation_derivative + solubility
        if residual > 0.0:
            upper = pressure
        else:
            lower = pressure
        step = residual / derivative
        candidate = pressure - step
        next_pressure = candidate if lower < candidate < upper else 0.5 * (lower + upper)
        if next_pressure == pressure:
            return pressure, saturation
        pressure = next_pressure
    raise RuntimeError("Blood O2 content solve did not converge")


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
    dpg_fraction: float = 1.0,
    methb_fraction: float = 0.0,
) -> tuple[float, float, float, float, float, float]:
    """Solve coupled CO2/pH/O2 equilibrium for a blood sample.

    Returns (pco2_37, ph_37, po2_in_vivo, saturation, p50, plasma_hco3).
    """
    sol = temperature_o2_solubility(temp_c) if solubility is None else solubility
    t_p50 = temperature_p50(temp_c) if temp_p50 is None else temp_p50
    c_scale = temperature_pco2_scale(temp_c) if pco2_scale is None else pco2_scale
    pco2, ph = pco2_guess, ph_guess
    p50 = acid_base_p50(
        ph, pco2, temp_c,
        temp_p50=t_p50, pco2_scale=c_scale, dpg_fraction=dpg_fraction, methb_fraction=methb_fraction,
    )
    po2, sat = po2_and_sat_from_content(o2_l_l, hb_g_dl, p50, po2_guess, solubility=sol)
    hco3 = 24.5
    for _ in range(24):
        iterate = chemistry.iterate_contents(co2_mmol_l, base_meq_l, sat, pco2, ph)
        d_ph = abs(iterate.ph - ph)
        d_pco2 = abs(iterate.pco2 - pco2)
        ph, pco2 = iterate.ph, iterate.pco2
        hco3 = iterate.blood.plasma_bicarbonate
        if iterate.converged:
            if d_ph > 1e-12 or d_pco2 > 1e-10:
                p50 = acid_base_p50(
                    ph, pco2, temp_c,
                    temp_p50=t_p50, pco2_scale=c_scale, dpg_fraction=dpg_fraction, methb_fraction=methb_fraction,
                )
                po2, sat = po2_and_sat_from_content(o2_l_l, hb_g_dl, p50, po2, solubility=sol)
            break
        if d_ph > 0.0 or d_pco2 > 0.0:
            p50 = acid_base_p50(
                ph, pco2, temp_c,
                temp_p50=t_p50, pco2_scale=c_scale, dpg_fraction=dpg_fraction, methb_fraction=methb_fraction,
            )
            po2, sat = po2_and_sat_from_content(o2_l_l, hb_g_dl, p50, po2, solubility=sol)
    else:
        raise RuntimeError("Blood O2/CO2 equilibrium did not converge")
    return pco2, ph, po2, sat, p50, hco3
