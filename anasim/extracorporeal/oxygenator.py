"""Membrane oxygenator O2, CO2, and volatile anesthetic mass transfer.

Parameterized against:
- Joyce 2018 (mathematical model) for coupled membrane/native lung mass balance
- Schmidt 2013 (adult ARDS) for blood-flow, FiO2, and sweep-gas titration
- Karagiannidis 2017 (porcine acidosis) for membrane surface-area and low-blood-flow CO2 ceilings
- Palmér 2016 (atrio-femoral cohort) for VV ECMO recirculation
- Prasser 2008 and Nitzschke 2013 for PMP vs. microporous volatile transfer
"""

from __future__ import annotations

import math

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.physiology.blood_chemistry import (
    MOLAR_GAS_VOLUME_STPD_L_MMOL,
    BloodChemistry,
    Equilibrium,
)
from anasim.physiology.blood_gas_math import (
    O2_EXP_DECAY,
    acid_base_p50,
    oxygen_content,
    resolve_blood_contents,
    temperature_o2_solubility,
    temperature_p50,
    temperature_pco2_scale,
)

from .types import CannulationType, MembraneType, OxygenatorPassResult

_CO2_L_PER_MMOL = MOLAR_GAS_VOLUME_STPD_L_MMOL
_ATM_DRY_MMHG = 713.0  # 760 - 47 mmHg water vapor at 37 °C
# Dry room-temperature (20 °C) sweep flowmeter L/min converted to STPD L/min.
_SWEEP_STPD_PER_L = 273.15 / 293.15
# Hollow-fiber diffusing conductances per m^2 membrane surface area (STPD L/min/mmHg/m^2):
# Calibrated so 0.4 m^2 caps CO2 removal near ~72 mL/min and >=0.8-1.3 m^2 reaches ~150 mL/min
# at 1 L/min blood flow in severe hypercapnia (porcine data in Karagiannidis 2017), while adult
# 1.8 m^2 oxygenators are sweep-flow-limited for CO2 and blood-flow-limited for O2 up to rated flow
# (Schmidt 2013).
_D_CO2_PER_M2 = 0.0031  # STPD L/min/mmHg/m^2
_D_O2_PER_M2 = 0.0018  # STPD L/min/mmHg/m^2
_RATED_FLOW_PER_M2 = 3.9  # L/min per m^2 (~7.0 L/min for 1.8 m^2 Quadrox/HLS)
_BASE_MEMBRANE_SHUNT = 0.03  # Default intrinsic blood-path shunt (model calibration)

# Calibrated cannulation recirculation geometry presets informed by Palmér 2016
# (atrio-femoral cohort, mean ± SD: multistage 19.0 ± 12.2% vs conventional 38.0 ± 13.7%).
_RECIRC_GEOM = {
    CannulationType.DUAL_LUMEN: 0.11,
    CannulationType.FEM_JUG: 0.28,
    CannulationType.FEM_FEM: 0.56,
}


def recirculation_fraction(
    blood_flow_l_min: float,
    native_co_l_min: float,
    cannulation: CannulationType = CannulationType.FEM_JUG,
) -> float:
    """Return VV ECMO recirculation fraction R in [0, 1.0] (informed by Palmér 2016).

    Ensures effective non-recirculated flow (1 - R) * Qb remains strictly below
    native venous return so mass conservation holds even when pump flow exceeds CO,
    and reaches 1.0 when native cardiac output stops (no net systemic delivery).
    """
    if not math.isfinite(blood_flow_l_min) or blood_flow_l_min <= 1e-6:
        return 0.0
    if not math.isfinite(native_co_l_min) or native_co_l_min <= 1e-6:
        return 1.0
    qb = blood_flow_l_min
    ratio = min(qb / native_co_l_min, 1e6)
    k = _RECIRC_GEOM.get(cannulation, 0.28)
    raw = 1.0 - 1.0 / (1.0 + k * (ratio ** 1.30) + 0.12 * (ratio ** 3.0))
    # Physical ceiling: non-recirculated flow cannot exceed native venous return.
    if ratio > 0.90:
        min_r = 1.0 - 0.95 / ratio
        if min_r > raw:
            excess = min_r - raw
            raw = min_r - 0.02 * math.exp(-excess / 0.02)
            raw = max(raw, 1.0 - 0.99 / ratio)
    return clamp(raw, 0.0, 1.0)


def volatile_membrane_permeability(membrane_type: MembraneType) -> float:
    """Relative volatile anesthetic transfer permeability (Wiesenack 2002; Prasser 2008).

    Microporous polypropylene CPB oxygenators equilibrate volatile agents rapidly
    through gas-filled pores; plasma-tight PMP diffusion membranes impose a solid
    0.05 um barrier with roughly 10-fold lower in-vivo uptake (Wiesenack 2002;
    Philipp 2002) and ~3-fold higher 30-60 min wash-out retention (Prasser 2008).
    """
    if membrane_type == MembraneType.MICROPOROUS:
        return 1.0
    return 0.009


def volatile_membrane_conductance(
    membrane_type: MembraneType,
    area_m2: float = 1.8,
    sweep_gas_l_min: float = 3.0,
) -> float:
    """Volatile anesthetic diffusing capacity D_mem (L/min/atm) across the oxygenator.

    Microporous polypropylene (10.0 L/min/atm/m^2) is blood/sweep-flow limited (Nitzschke 2013;
    Wiesenack 2002). Plasma-tight PMP (0.090 L/min/atm/m^2 at 3 L/min sweep, weakly scaling
    with sweep boundary layer) reproduces both ~10-fold lower in-vivo isoflurane uptake
    (Wiesenack 2002), ~40-50% 30-60 min sevoflurane wash-out retention (Prasser 2008),
    and nonzero ex-vivo PMP loop transfer across 1-10 L/min sweep (Morales Castro 2026).
    """
    area_raw = float(area_m2)
    if not math.isfinite(area_raw) or area_raw <= 0.0:
        return 0.0
    area = min(10.0, area_raw)
    if membrane_type == MembraneType.MICROPOROUS:
        return 10.0 * area
    sweep_raw = float(sweep_gas_l_min)
    sweep = 3.0 if not math.isfinite(sweep_raw) else clamp(sweep_raw, 0.1, 16.0)
    sweep_scale = clamp((sweep / 3.0) ** 0.25, 0.65, 1.40)
    return 0.090 * area * sweep_scale


def _solve_oxygenator_blood(
    chemistry: BloodChemistry,
    pco2_mmhg: float,
    saturation: float,
    buffer_base: float,
    initial_ph: float,
) -> Equilibrium:
    """Solve blood pH at fixed PCO2 and buffer base, clamping to [5.0, 10.0] under extreme alkalosis/acidosis."""
    try:
        return chemistry.solve(pco2_mmhg, saturation, buffer_base, initial_ph)
    except ValueError:
        hi = chemistry.evaluate(10.0, pco2_mmhg, saturation)
        if buffer_base >= hi.buffer_base:
            return hi
        return chemistry.evaluate(5.0, pco2_mmhg, saturation)


class MembraneOxygenator:
    """Two-stage crossflow hollow-fiber membrane lung mass-transfer solver."""

    STAGES = 2

    def __init__(self, area_m2: float = 1.8):
        self.area_m2 = clamp_finite(float(area_m2), 0.2, 10.0, 1.8)
        self._last_out_pco2 = 35.0
        self._last_out_ph = 7.42
        self._last_out_po2 = 400.0
        self._stage_warm: list[tuple[float, float, float, float, float]] = [
            (35.0, 7.42, 400.0, 0.98, 0.0) for _ in range(self.STAGES)
        ]
        self._vv_warm_start: tuple[float, float] | None = None

    def _solve_stage(
        self,
        qb_eff: float,
        qs_stage: float,
        area_stage: float,
        sweep_fio2: float,
        sweep_fco2: float,
        co2_in: float,
        o2_in: float,
        base_in: float,
        hb: float,
        temp_c: float,
        chemistry: BloodChemistry,
        pco2_guess: float,
        ph_guess: float,
        po2_guess: float,
        temp_p50_now: float,
        pco2_scale: float,
        o2_sol: float,
        pre_pco2_37: float = 0.0,
        dpg_fraction: float = 1.0,
        methb_fraction: float = 0.0,
        sat_guess: float = 0.98,
        vo2_guess: float = 0.0,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Advance blood through one crossflow stage; return (co2, o2, pco2_37, ph_37, po2, sat, vo2)."""
        if qb_eff <= 1e-9 or qs_stage <= 1e-9:
            pco2, ph, po2, sat, _, _ = resolve_blood_contents(
                chemistry,
                co2_in,
                o2_in,
                base_in,
                hb,
                temp_c,
                pco2_guess,
                ph_guess,
                po2_guess,
                temp_p50=temp_p50_now,
                pco2_scale=pco2_scale,
                solubility=o2_sol,
                dpg_fraction=dpg_fraction,
                methb_fraction=methb_fraction,
            )
            return co2_in, o2_in, pco2, ph, po2, sat, 0.0

        flow_boundary = (max(0.25, qb_eff) / 2.5) ** 0.10
        d_co2 = _D_CO2_PER_M2 * area_stage * flow_boundary
        d_o2 = _D_O2_PER_M2 * area_stage * flow_boundary
        d_co2_atm = d_co2 * _ATM_DRY_MMHG
        fco2 = clamp01(sweep_fco2)
        fio2 = min(clamp01(sweep_fio2), max(0.0, 1.0 - fco2))
        pg_co2_in = fco2 * _ATM_DRY_MMHG
        sweep_total_stpd = qs_stage * _SWEEP_STPD_PER_L
        sweep_o2_in_stpd = sweep_total_stpd * fio2
        sweep_co2_in_stpd = sweep_total_stpd * fco2

        pco2_37 = max(1.0, pco2_guess)
        ph_37 = clamp(ph_guess, 6.2, 8.2)
        po2_out = max(1.0, po2_guess)
        sat_out = clamp01(sat_guess)
        co2_out = co2_in
        o2_out = o2_in
        vo2_stage = clamp(vo2_guess, 0.0, max(0.0, sweep_total_stpd - sweep_co2_in_stpd - 1e-6))

        # Coupled outer fixed-point iterations (Bohr/Haldane and sweep-gas volume contraction).
        for _ in range(8):
            # 1) Solve CO2 transfer for exiting PCO2_37 at current O2 saturation and O2 uptake.
            # Exhaust CO2 fraction x = Pg_CO2_out / ATM_DRY satisfies both passive diffusion
            # vco2 = D * (x_b - x) and contracted exhaust mass balance
            # vco2 = (g0 * x - c_in) / (1 - x), where g0 = sweep_total_stpd - vo2_stage.
            # This quadratic has a unique physical root in [0, 1) with d(vco2_mem)/dP > 0
            # and strictly guarantees Pg_CO2_out <= max(P_blood_CO2, Pg_CO2_in).
            g0 = max(sweep_co2_in_stpd + 1e-9, sweep_total_stpd - vo2_stage)
            low_p = 0.05
            high_p = max(
                150.0,
                pre_pco2_37 * 1.15 + 20.0,
                pco2_guess * 2.0,
                (pg_co2_in / max(0.2, pco2_scale)) + 20.0,
            )
            # Keep [low_p, high_p] strictly inside BloodChemistry's valid pH solver range
            # (e.g. intense CO2 stripping at high recirculation with elevated base excess).
            if chemistry.buffer_base_at_ph995(low_p, sat_out) < base_in:
                while high_p < 4000.0 and chemistry.buffer_base_at_ph995(high_p, sat_out) < base_in:
                    high_p = min(4000.0, high_p * 2.0)
                lo_dom, hi_dom = low_p, high_p
                for _ in range(28):
                    mid_dom = 0.5 * (lo_dom + hi_dom)
                    if chemistry.buffer_base_at_ph995(mid_dom, sat_out) < base_in:
                        lo_dom = mid_dom
                    else:
                        hi_dom = mid_dom
                low_p = hi_dom
            bracketed_hi = False
            p_curr = clamp(pco2_37, low_p, high_p)
            ph_curr = ph_37
            blood = None
            converged_co2 = False
            for _ in range(24):
                blood = _solve_oxygenator_blood(chemistry, p_curr, sat_out, base_in, ph_curr)
                ph_curr = blood.ph
                co2_c = blood.total_co2
                # dC/dP37 at fixed buffer base = co2_capacity (mmol/L/mmHg)
                dc_dp = max(1e-6, blood.co2_capacity)
                vco2_blood = qb_eff * (co2_in - co2_c) * _CO2_L_PER_MMOL
                x_b = min(0.999, (p_curr * pco2_scale) / _ATM_DRY_MMHG)
                b_q = d_co2_atm * (1.0 + x_b) + g0
                c_q = d_co2_atm * x_b + sweep_co2_in_stpd
                sqrt_disc = math.sqrt(max(0.0, b_q * b_q - 4.0 * d_co2_atm * c_q))
                x_g = (2.0 * c_q) / max(1e-12, b_q + sqrt_disc)
                vco2_mem = d_co2_atm * (x_b - x_g)
                res = vco2_blood - vco2_mem
                if abs(res) < 1e-8 or (high_p - low_p) < 1e-9:
                    converged_co2 = True
                    break
                if res > 0.0:
                    low_p = p_curr
                else:
                    high_p = p_curr
                    bracketed_hi = True
                dvco2_mem_dp = (
                    d_co2 * pco2_scale * max(0.0, 1.0 - d_co2_atm * (1.0 - x_g) / max(1e-12, sqrt_disc))
                    if p_curr * pco2_scale < 0.999 * _ATM_DRY_MMHG
                    else 0.0
                )
                dres_dp = -(qb_eff * dc_dp * _CO2_L_PER_MMOL + dvco2_mem_dp)
                cand = p_curr - res / dres_dp
                if res > 0.0 and not bracketed_hi and cand >= high_p and high_p < 4000.0:
                    high_p = min(4000.0, max(high_p * 2.0, cand * 1.25))
                    p_curr = min(cand, high_p)
                else:
                    p_curr = cand if low_p < cand < high_p else 0.5 * (low_p + high_p)
            pco2_37 = p_curr
            ph_37 = ph_curr
            if not converged_co2 or blood is None:
                blood = _solve_oxygenator_blood(chemistry, pco2_37, sat_out, base_in, ph_37)
            co2_out = blood.total_co2
            vco2_stage = qb_eff * (co2_in - co2_out) * _CO2_L_PER_MMOL

            # 2) Solve O2 transfer for exiting PO2 at updated (pH, PCO2).
            # g(PO2) = qb_eff * (C_O2(PO2) - o2_in) - d_o2 * (Pg_O2(VO2) - PO2) = 0
            # Strictly increasing with PO2 -> guaranteed unique root in [0, ATM_DRY].
            p50 = acid_base_p50(
                ph_37, pco2_37, temp_c,
                temp_p50=temp_p50_now, pco2_scale=pco2_scale,
                dpg_fraction=dpg_fraction, methb_fraction=methb_fraction,
            )
            lo_o2, hi_o2 = 0.0, _ATM_DRY_MMHG
            po2_curr = clamp(po2_out, 1e-3, hi_o2)
            c_o2 = 0.0
            converged_o2 = False
            o2_stalls = 0
            prev_span = hi_o2 - lo_o2
            bound_cap = 0.0134 * hb if hb > 0.0 else 0.0
            log_p50 = math.log(p50)
            exp_fn = math.exp
            log_fn = math.log
            for _ in range(48):
                if po2_curr > 0.0:
                    corr = 1.20 * exp_fn(-po2_curr * O2_EXP_DECAY)
                    expn = 2.82 - corr
                    log_p_over_p50 = log_fn(po2_curr) - log_p50
                    log_r = -expn * log_p_over_p50
                    if log_r >= 700.0:
                        sat_c = 0.0
                        dsat_c = 0.0
                    elif log_r <= -700.0:
                        sat_c = 1.0
                        dsat_c = 0.0
                    else:
                        sat_c = 1.0 / (1.0 + exp_fn(log_r))
                        r_sl = expn / po2_curr + O2_EXP_DECAY * corr * log_p_over_p50
                        ds_raw = sat_c * (1.0 - sat_c) * r_sl
                        dsat_c = ds_raw if ds_raw > 0.0 else 0.0
                else:
                    sat_c = 0.0
                    dsat_c = 0.0
                c_o2 = bound_cap * sat_c + o2_sol * po2_curr
                dc_do2 = bound_cap * dsat_c + o2_sol
                vo2 = qb_eff * (c_o2 - o2_in)
                # Gas-phase O2 partial pressure after O2 uptake and CO2 efflux into sweep gas.
                gas_out_total = max(1e-6, sweep_total_stpd - vo2 + vco2_stage)
                pg_o2 = clamp((sweep_o2_in_stpd - vo2) / gas_out_total * _ATM_DRY_MMHG, 0.0, _ATM_DRY_MMHG)
                res_o2 = vo2 - d_o2 * (pg_o2 - po2_curr)
                if abs(res_o2) < 1e-9 or (hi_o2 - lo_o2) < 1e-9:
                    converged_o2 = True
                    break
                if res_o2 > 0.0:
                    hi_o2 = po2_curr
                else:
                    lo_o2 = po2_curr
                new_span = hi_o2 - lo_o2
                if new_span > 0.65 * prev_span:
                    o2_stalls += 1
                else:
                    o2_stalls = 0
                prev_span = new_span
                if o2_stalls >= 2:
                    po2_curr = 0.5 * (lo_o2 + hi_o2)
                    o2_stalls = 0
                    continue
                # Derivative d(pg_o2)/d(vo2) <= 0, so d(res_o2)/d(po2) > 0 strictly.
                dvo2_dp = qb_eff * dc_do2
                dpg_dvo2 = (
                    -_ATM_DRY_MMHG * (gas_out_total - (sweep_o2_in_stpd - vo2)) / (gas_out_total * gas_out_total)
                    if 0.0 < pg_o2 < _ATM_DRY_MMHG
                    else 0.0
                )
                dres_do2 = dvo2_dp * (1.0 - d_o2 * dpg_dvo2) + d_o2
                cand = po2_curr - res_o2 / max(1e-9, dres_do2)
                po2_curr = cand if lo_o2 < cand < hi_o2 else 0.5 * (lo_o2 + hi_o2)
            po2_out = po2_curr
            o2_out = c_o2 if converged_o2 else oxygen_content(po2_out, hb, p50, o2_sol)[0]
            new_vo2 = qb_eff * (o2_out - o2_in)
            new_sat = clamp01((o2_out - o2_sol * po2_out) / max(1e-9, 0.0134 * hb)) if hb > 0.0 else 0.0
            vo2_tol = 1e-5 * max(1e-3, sweep_total_stpd)
            if abs(new_sat - sat_out) < 1e-5 and abs(new_vo2 - vo2_stage) < vo2_tol:
                sat_out = new_sat
                vo2_stage = new_vo2
                break
            sat_out = new_sat
            vo2_stage = new_vo2

        return co2_out, o2_out, pco2_37, ph_37, po2_out, sat_out, vo2_stage

    def solve_pass(
        self,
        blood_flow_l_min: float,
        sweep_gas_l_min: float,
        sweep_fio2: float,
        co2_in_mmol_l: float,
        o2_in_l_l: float,
        base_in_meq_l: float,
        hb_g_dl: float,
        temp_c: float,
        chemistry: BloodChemistry,
        *,
        sweep_fco2: float = 0.0,
        area_m2: float | None = None,
        pco2_in_guess: float = 46.0,
        ph_in_guess: float = 7.36,
        po2_in_guess: float = 40.0,
        dpg_fraction: float = 1.0,
        methb_fraction: float = 0.0,
        _temp_p50: float | None = None,
        _pco2_scale: float | None = None,
        _o2_sol: float | None = None,
    ) -> OxygenatorPassResult:
        """Compute exiting blood composition and O2/CO2 transfer across the membrane lung."""
        if math.isfinite(
            blood_flow_l_min
            + sweep_gas_l_min
            + sweep_fio2
            + sweep_fco2
            + co2_in_mmol_l
            + o2_in_l_l
            + base_in_meq_l
            + methb_fraction
            + hb_g_dl
            + temp_c
            + dpg_fraction
        ):
            qb = float(blood_flow_l_min) if blood_flow_l_min > 0.0 else 0.0
            qs = float(sweep_gas_l_min) if sweep_gas_l_min > 0.0 else 0.0
            sweep_fio2 = clamp(float(sweep_fio2), 0.0, 1.0)
            sweep_fco2 = clamp(float(sweep_fco2), 0.0, 0.2)
            co2_in_mmol_l = float(co2_in_mmol_l) if co2_in_mmol_l > 0.01 else 0.01
            o2_in_l_l = float(o2_in_l_l) if o2_in_l_l > 0.0 else 0.0
            base_in_meq_l = float(base_in_meq_l)
            methb = clamp(float(methb_fraction), 0.0, 0.85)
            frac_scale = 1.0 - methb
            hb_o2 = (float(hb_g_dl) if hb_g_dl > 0.0 else 0.0) * frac_scale
            temp_c = clamp(float(temp_c), 10.0, 45.0)
            dpg_fraction = clamp01(float(dpg_fraction))
        else:
            qb = max(0.0, float(blood_flow_l_min)) if math.isfinite(blood_flow_l_min) else 0.0
            qs = max(0.0, float(sweep_gas_l_min)) if math.isfinite(sweep_gas_l_min) else 0.0
            sweep_fio2 = clamp(float(sweep_fio2), 0.0, 1.0) if math.isfinite(sweep_fio2) else 0.21
            sweep_fco2 = clamp(float(sweep_fco2), 0.0, 0.2) if math.isfinite(sweep_fco2) else 0.0
            co2_in_mmol_l = max(0.01, float(co2_in_mmol_l)) if math.isfinite(co2_in_mmol_l) else 22.0
            o2_in_l_l = max(0.0, float(o2_in_l_l)) if math.isfinite(o2_in_l_l) else 0.15
            base_in_meq_l = float(base_in_meq_l) if math.isfinite(base_in_meq_l) else 48.0
            methb = clamp(float(methb_fraction), 0.0, 0.85) if math.isfinite(methb_fraction) else 0.0
            frac_scale = 1.0 - methb
            hb_o2 = (max(0.0, float(hb_g_dl)) if math.isfinite(hb_g_dl) else 0.0) * frac_scale
            temp_c = clamp(float(temp_c), 10.0, 45.0) if math.isfinite(temp_c) else 37.0
            dpg_fraction = clamp01(float(dpg_fraction)) if math.isfinite(dpg_fraction) else 1.0
        area = (
            self.area_m2
            if area_m2 is None or not math.isfinite(area_m2)
            else max(0.2, float(area_m2))
        )
        temp_p50_now = temperature_p50(temp_c) if _temp_p50 is None else _temp_p50
        pco2_scale = temperature_pco2_scale(temp_c) if _pco2_scale is None else _pco2_scale
        o2_sol = temperature_o2_solubility(temp_c) if _o2_sol is None else _o2_sol

        pco2_in_safe = clamp(float(pco2_in_guess), 1.0, 250.0) if math.isfinite(pco2_in_guess) else 45.0
        ph_in_safe = clamp(float(ph_in_guess), 6.2, 8.2) if math.isfinite(ph_in_guess) else 7.36
        po2_in_safe = clamp(float(po2_in_guess), 0.1, 760.0) if math.isfinite(po2_in_guess) else 40.0
        pre_pco2_37, pre_ph_37, pre_po2, pre_sat, _, _ = resolve_blood_contents(
            chemistry,
            co2_in_mmol_l,
            o2_in_l_l,
            base_in_meq_l,
            hb_o2,
            temp_c,
            pco2_in_safe,
            ph_in_safe,
            po2_in_safe,
            temp_p50=temp_p50_now,
            pco2_scale=pco2_scale,
            solubility=o2_sol,
            dpg_fraction=dpg_fraction,
            methb_fraction=methb,
        )
        if qb <= 1e-6 or qs <= 1e-6:
            return OxygenatorPassResult(
                co2_out_mmol_l=co2_in_mmol_l,
                o2_out_l_l=o2_in_l_l,
                pco2_out_37=pre_pco2_37,
                ph_out_37=pre_ph_37,
                o2_transfer_l_min=0.0,
                co2_removal_l_min=0.0,
                pre_po2=pre_po2,
                pre_so2=pre_sat * frac_scale * 100.0,
                post_po2=pre_po2,
                post_so2=pre_sat * frac_scale * 100.0,
                pre_pco2_37=pre_pco2_37,
                pre_ph_37=pre_ph_37,
            )

        # Intrinsic + transit-time shunt rises smoothly above the oxygenator's rated flow.
        rated_flow = _RATED_FLOW_PER_M2 * area
        overload = max(0.0, qb / max(0.5, rated_flow) - 1.0)
        shunt = clamp(_BASE_MEMBRANE_SHUNT + 0.08 * (overload ** 1.4), 0.0, 0.35)
        qb_eff = qb * (1.0 - shunt)

        co2_s = co2_in_mmol_l
        o2_s = o2_in_l_l
        pco2_g = self._last_out_pco2
        ph_g = self._last_out_ph
        po2_g = self._last_out_po2
        area_stage = area / self.STAGES
        qs_stage = qs / self.STAGES
        stage_in_pco2 = pre_pco2_37
        stage_warm = self._stage_warm
        for stage_idx in range(self.STAGES):
            w_pco2, w_ph, w_po2, w_sat, w_vo2 = stage_warm[stage_idx]
            co2_s, o2_s, pco2_g, ph_g, po2_g, sat_s, vo2_s = self._solve_stage(
                qb_eff,
                qs_stage,
                area_stage,
                sweep_fio2,
                sweep_fco2,
                co2_s,
                o2_s,
                base_in_meq_l,
                hb_o2,
                temp_c,
                chemistry,
                w_pco2,
                w_ph,
                w_po2,
                temp_p50_now,
                pco2_scale,
                o2_sol,
                stage_in_pco2,
                dpg_fraction,
                methb,
                w_sat,
                w_vo2,
            )
            stage_warm[stage_idx] = (pco2_g, ph_g, po2_g, sat_s, vo2_s)
            stage_in_pco2 = pco2_g

        # Recombine non-shunted and shunted blood streams by exact content conservation.
        co2_out = (1.0 - shunt) * co2_s + shunt * co2_in_mmol_l
        o2_out = (1.0 - shunt) * o2_s + shunt * o2_in_l_l
        pco2_out_37, ph_out_37, po2_out, sat_out, _, _ = resolve_blood_contents(
            chemistry,
            co2_out,
            o2_out,
            base_in_meq_l,
            hb_o2,
            temp_c,
            pco2_g,
            ph_g,
            po2_g,
            temp_p50=temp_p50_now,
            pco2_scale=pco2_scale,
            solubility=o2_sol,
            dpg_fraction=dpg_fraction,
            methb_fraction=methb,
        )
        self._last_out_pco2 = pco2_out_37
        self._last_out_ph = ph_out_37
        self._last_out_po2 = po2_out

        o2_transfer_l_min = qb * (o2_out - o2_in_l_l)
        co2_removal_l_min = qb * (co2_in_mmol_l - co2_out) * _CO2_L_PER_MMOL
        return OxygenatorPassResult(
            co2_out_mmol_l=co2_out,
            o2_out_l_l=o2_out,
            pco2_out_37=pco2_out_37,
            ph_out_37=ph_out_37,
            o2_transfer_l_min=o2_transfer_l_min,
            co2_removal_l_min=co2_removal_l_min,
            pre_po2=pre_po2,
            pre_so2=pre_sat * frac_scale * 100.0,
            post_po2=po2_out,
            post_so2=sat_out * frac_scale * 100.0,
            pre_pco2_37=pre_pco2_37,
            pre_ph_37=pre_ph_37,
        )

    def solve_vv_exchange(
        self,
        blood_flow_l_min: float,
        native_co_l_min: float,
        sweep_gas_l_min: float,
        sweep_fio2: float,
        venous_co2_mmol_l: float,
        venous_o2_l_l: float,
        base_meq_l: float,
        hb_g_dl: float,
        temp_c: float,
        chemistry: BloodChemistry,
        *,
        cannulation: CannulationType = CannulationType.FEM_JUG,
        sweep_fco2: float = 0.0,
        area_m2: float | None = None,
        pco2_v_guess: float = 46.0,
        ph_v_guess: float = 7.36,
        po2_v_guess: float = 40.0,
        dpg_fraction: float = 1.0,
        methb_fraction: float = 0.0,
    ) -> tuple[OxygenatorPassResult, float]:
        """Solve VV ECMO oxygenator pass with self-consistent venous recirculation.

        In VV ECMO, recirculated post-oxygenator blood mixes with systemic venous
        blood at the drainage cannula: C_pre = (1 - R) * C_v + R * C_post.
        Returns (pass_result, recirculation_fraction).
        """
        recirc = recirculation_fraction(blood_flow_l_min, native_co_l_min, cannulation)
        temp_c = clamp(float(temp_c), 10.0, 45.0) if math.isfinite(temp_c) else 37.0
        venous_co2_mmol_l = max(0.0, float(venous_co2_mmol_l)) if math.isfinite(venous_co2_mmol_l) else 22.0
        venous_o2_l_l = max(0.0, float(venous_o2_l_l)) if math.isfinite(venous_o2_l_l) else 0.14
        if recirc >= 1.0 - 1e-9:
            # Zero native venous return yields zero net patient O2/CO2 transfer; with active
            # blood and sweep flow, the recirculating loop equilibrates with sweep gas.
            if (
                not math.isfinite(blood_flow_l_min)
                or blood_flow_l_min <= 1e-6
                or not math.isfinite(sweep_gas_l_min)
                or sweep_gas_l_min <= 1e-6
            ):
                result = self.solve_pass(
                    0.0,
                    sweep_gas_l_min,
                    sweep_fio2,
                    venous_co2_mmol_l,
                    venous_o2_l_l,
                    base_meq_l,
                    hb_g_dl,
                    temp_c,
                    chemistry,
                    sweep_fco2=sweep_fco2,
                    area_m2=area_m2,
                    pco2_in_guess=pco2_v_guess,
                    ph_in_guess=ph_v_guess,
                    po2_in_guess=po2_v_guess,
                    dpg_fraction=dpg_fraction,
                    methb_fraction=methb_fraction,
                )
                return result, 1.0
            fco2_eq = clamp(float(sweep_fco2), 0.0, 0.2) if math.isfinite(sweep_fco2) else 0.0
            fio2_eq = clamp(float(sweep_fio2), 0.0, max(0.0, 1.0 - fco2_eq)) if math.isfinite(sweep_fio2) else 0.21
            methb_eq = clamp(float(methb_fraction), 0.0, 0.85) if math.isfinite(methb_fraction) else 0.0
            frac_scale_eq = 1.0 - methb_eq
            hb_o2_eq = (max(0.0, float(hb_g_dl)) if math.isfinite(hb_g_dl) else 0.0) * frac_scale_eq
            dpg_eq = clamp01(float(dpg_fraction)) if math.isfinite(dpg_fraction) else 1.0
            base_eq = float(base_meq_l) if math.isfinite(base_meq_l) else 48.0
            temp_p50_eq = temperature_p50(temp_c)
            pco2_scale_eq = temperature_pco2_scale(temp_c)
            o2_sol_eq = temperature_o2_solubility(temp_c)
            # Closed-loop limit as native venous inflow approaches 0: blood equilibrates
            # with sweep gas P_O2 and P_CO2 (bounded inside the blood-chemistry pH domain).
            po2_eq = clamp(fio2_eq * _ATM_DRY_MMHG, 0.0, _ATM_DRY_MMHG)
            pco2_target_37 = max(0.05, (fco2_eq * _ATM_DRY_MMHG) / max(1e-6, pco2_scale_eq))
            sat_eq = clamp01(1.0 if po2_eq > 200.0 else po2_eq / 200.0)
            low_p = pco2_target_37
            if chemistry.buffer_base_at_ph995(low_p, sat_eq) < base_eq:
                lo_d, hi_d = low_p, max(low_p * 2.0, 5.0)
                while hi_d < 4000.0 and chemistry.buffer_base_at_ph995(hi_d, sat_eq) < base_eq:
                    hi_d *= 2.0
                for _ in range(28):
                    mid_d = 0.5 * (lo_d + hi_d)
                    if chemistry.buffer_base_at_ph995(mid_d, sat_eq) < base_eq:
                        lo_d = mid_d
                    else:
                        hi_d = mid_d
                pco2_eq_37 = hi_d
            else:
                pco2_eq_37 = pco2_target_37
            ph_guess_eq = clamp(float(ph_v_guess), 6.2, 8.2) if math.isfinite(ph_v_guess) else 7.36
            o2_eq = o2_sol_eq * po2_eq
            blood_eq = _solve_oxygenator_blood(chemistry, pco2_eq_37, sat_eq, base_eq, ph_guess_eq)
            for _ in range(6):
                p50_eq = acid_base_p50(
                    blood_eq.ph, pco2_eq_37, temp_c,
                    temp_p50=temp_p50_eq, pco2_scale=pco2_scale_eq,
                    dpg_fraction=dpg_eq, methb_fraction=methb_eq,
                )
                o2_eq, _ = oxygen_content(po2_eq, hb_o2_eq, p50_eq, o2_sol_eq)
                new_sat = clamp01((o2_eq - o2_sol_eq * po2_eq) / max(1e-9, 0.0134 * hb_o2_eq)) if hb_o2_eq > 0.0 else 0.0
                blood_eq = _solve_oxygenator_blood(chemistry, pco2_eq_37, new_sat, base_eq, blood_eq.ph)
                if abs(new_sat - sat_eq) < 1e-6:
                    sat_eq = new_sat
                    break
                sat_eq = new_sat
            so2_eq_pct = sat_eq * frac_scale_eq * 100.0
            return (
                OxygenatorPassResult(
                    co2_out_mmol_l=blood_eq.total_co2,
                    o2_out_l_l=o2_eq,
                    pco2_out_37=pco2_eq_37,
                    ph_out_37=blood_eq.ph,
                    o2_transfer_l_min=0.0,
                    co2_removal_l_min=0.0,
                    pre_po2=po2_eq,
                    pre_so2=so2_eq_pct,
                    post_po2=po2_eq,
                    post_so2=so2_eq_pct,
                    pre_pco2_37=pco2_eq_37,
                    pre_ph_37=blood_eq.ph,
                ),
                1.0,
            )
        if (
            recirc <= 1e-6
            or not math.isfinite(blood_flow_l_min)
            or blood_flow_l_min <= 1e-6
            or not math.isfinite(sweep_gas_l_min)
            or sweep_gas_l_min <= 1e-6
        ):
            result = self.solve_pass(
                blood_flow_l_min,
                sweep_gas_l_min,
                sweep_fio2,
                venous_co2_mmol_l,
                venous_o2_l_l,
                base_meq_l,
                hb_g_dl,
                temp_c,
                chemistry,
                sweep_fco2=sweep_fco2,
                area_m2=area_m2,
                pco2_in_guess=pco2_v_guess,
                ph_in_guess=ph_v_guess,
                po2_in_guess=po2_v_guess,
                dpg_fraction=dpg_fraction,
                methb_fraction=methb_fraction,
            )
            return result, recirc

        temp_p50_vv = temperature_p50(temp_c)
        pco2_scale_vv = temperature_pco2_scale(temp_c)
        o2_sol_vv = temperature_o2_solubility(temp_c)

        qb = float(blood_flow_l_min)
        qs = float(sweep_gas_l_min)
        sweep_fio2_vv = clamp(float(sweep_fio2), 0.0, 1.0) if math.isfinite(sweep_fio2) else 0.21
        sweep_fco2_vv = clamp(float(sweep_fco2), 0.0, 0.2) if math.isfinite(sweep_fco2) else 0.0
        base_in_vv = float(base_meq_l) if math.isfinite(base_meq_l) else 48.0
        area_vv = (
            self.area_m2
            if area_m2 is None or not math.isfinite(area_m2)
            else max(0.2, float(area_m2))
        )
        methb_vv = clamp(float(methb_fraction), 0.0, 0.85) if math.isfinite(methb_fraction) else 0.0
        frac_scale_vv = 1.0 - methb_vv
        hb_o2_vv = (max(0.0, float(hb_g_dl)) if math.isfinite(hb_g_dl) else 0.0) * frac_scale_vv
        dpg_vv = clamp01(float(dpg_fraction)) if math.isfinite(dpg_fraction) else 1.0
        rated_flow = _RATED_FLOW_PER_M2 * area_vv
        overload = max(0.0, qb / max(0.5, rated_flow) - 1.0)
        shunt = clamp(_BASE_MEMBRANE_SHUNT + 0.08 * (overload ** 1.4), 0.0, 0.35)
        one_minus_shunt = 1.0 - shunt
        qb_eff = qb * one_minus_shunt
        area_stage = area_vv / self.STAGES
        qs_stage = qs / self.STAGES
        one_minus_recirc = 1.0 - recirc
        stage_warm = self._stage_warm
        pco2_v_safe = clamp(float(pco2_v_guess), 1.0, 250.0) if math.isfinite(pco2_v_guess) else 45.0
        stage0_pco2_hint = max(pco2_v_safe, self._last_out_pco2)

        # Intermediate recirculation iterations only need exiting (co2, o2) contents;
        # resolve full pre/post blood gas equilibria once after fixed-point convergence.
        def _eval_contents(co2_p: float, o2_p: float) -> tuple[float, float, float, float, float, float, float]:
            co2_pre = one_minus_recirc * venous_co2_mmol_l + recirc * co2_p
            o2_pre = one_minus_recirc * venous_o2_l_l + recirc * o2_p
            co2_in = co2_pre if co2_pre > 0.01 else 0.01
            o2_in = o2_pre if o2_pre > 0.0 else 0.0
            co2_s = co2_in
            o2_s = o2_in
            pco2_g = self._last_out_pco2
            ph_g = self._last_out_ph
            po2_g = self._last_out_po2
            stage_in_pco2 = stage0_pco2_hint
            for stage_idx in range(self.STAGES):
                w_pco2, w_ph, w_po2, w_sat, w_vo2 = stage_warm[stage_idx]
                co2_s, o2_s, pco2_g, ph_g, po2_g, sat_s, vo2_s = self._solve_stage(
                    qb_eff,
                    qs_stage,
                    area_stage,
                    sweep_fio2_vv,
                    sweep_fco2_vv,
                    co2_s,
                    o2_s,
                    base_in_vv,
                    hb_o2_vv,
                    temp_c,
                    chemistry,
                    w_pco2,
                    w_ph,
                    w_po2,
                    temp_p50_vv,
                    pco2_scale_vv,
                    o2_sol_vv,
                    stage_in_pco2,
                    dpg_vv,
                    methb_vv,
                    w_sat,
                    w_vo2,
                )
                stage_warm[stage_idx] = (pco2_g, ph_g, po2_g, sat_s, vo2_s)
                stage_in_pco2 = pco2_g
            co2_out = one_minus_shunt * co2_s + shunt * co2_in
            o2_out = one_minus_shunt * o2_s + shunt * o2_in
            return co2_in, o2_in, co2_out, o2_out, pco2_g, ph_g, po2_g

        max_o2 = max(venous_o2_l_l, 0.0134 * hb_o2_vv + 0.00004 * _ATM_DRY_MMHG) + 0.05
        if self._vv_warm_start is not None:
            ws_co2, ws_o2 = self._vv_warm_start
            if math.isfinite(ws_co2) and math.isfinite(ws_o2):
                co2_post = clamp(ws_co2, 0.2, max(venous_co2_mmol_l, ws_co2) + 5.0)
                o2_post = clamp(ws_o2, 0.0, max_o2)
            else:
                self._vv_warm_start = None
                co2_post = venous_co2_mmol_l
                o2_post = venous_o2_l_l
        else:
            co2_post = venous_co2_mmol_l
            o2_post = venous_o2_l_l
        final_state: tuple[float, float, float, float, float, float, float] | None = None
        for _ in range(60):
            try:
                s1 = _eval_contents(co2_post, o2_post)
            except (ValueError, RuntimeError):
                if (co2_post, o2_post) != (venous_co2_mmol_l, venous_o2_l_l):
                    co2_post, o2_post = venous_co2_mmol_l, venous_o2_l_l
                    s1 = _eval_contents(co2_post, o2_post)
                else:
                    raise
            c1, o1 = s1[2], s1[3]
            if abs(c1 - co2_post) < 1e-7 and abs(o1 - o2_post) < 1e-8:
                final_state = s1
                break
            s2 = _eval_contents(c1, o1)
            c2, o2 = s2[2], s2[3]
            if abs(c2 - c1) < 1e-7 and abs(o2 - o1) < 1e-8:
                final_state = s2
                break
            # Residual-guarded Aitken delta-squared acceleration keeps iterates inside
            # the valid BloodChemistry pH domain even as R -> 1 and base excess is high.
            dc1, dc2 = c1 - co2_post, c2 - c1
            denom_c = dc2 - dc1
            co2_hi = max(venous_co2_mmol_l, c1, c2) + 5.0
            if abs(denom_c) > 1e-12 and dc1 * denom_c < 0.0:
                co2_cand = clamp(co2_post - (dc1 * dc1) / denom_c, 0.2, co2_hi)
            else:
                co2_cand = c2
            do1, do2 = o1 - o2_post, o2 - o1
            denom_o = do2 - do1
            if abs(denom_o) > 1e-12 and do1 * denom_o < 0.0:
                o2_cand = clamp(o2_post - (do1 * do1) / denom_o, 0.0, max_o2)
            else:
                o2_cand = o2
            accepted = False
            converged = False
            if co2_cand != c2 or o2_cand != o2:
                res_picard = abs(dc2) + 10.0 * abs(do2)
                for _damp in range(12):
                    try:
                        s_cand = _eval_contents(co2_cand, o2_cand)
                    except (ValueError, RuntimeError):
                        co2_cand = 0.5 * (c2 + co2_cand)
                        o2_cand = 0.5 * (o2 + o2_cand)
                        continue
                    c_out, o_out = s_cand[2], s_cand[3]
                    if abs(c_out - co2_cand) < 1e-7 and abs(o_out - o2_cand) < 1e-8:
                        final_state = s_cand
                        accepted = True
                        converged = True
                        break
                    res_cand = abs(c_out - co2_cand) + 10.0 * abs(o_out - o2_cand)
                    if res_cand <= res_picard:
                        co2_post, o2_post = c_out, o_out
                        final_state = s_cand
                        accepted = True
                        break
                    co2_cand = 0.5 * (c2 + co2_cand)
                    o2_cand = 0.5 * (o2 + o2_cand)
                if converged:
                    break
            if not accepted:
                co2_post, o2_post = c2, o2
                final_state = s2
        else:
            final_state = _eval_contents(co2_post, o2_post)
        assert final_state is not None
        co2_in_f, o2_in_f, co2_out_f, o2_out_f, pco2_g, ph_g, po2_g = final_state
        ph_v_safe = clamp(float(ph_v_guess), 6.2, 8.2) if math.isfinite(ph_v_guess) else 7.36
        po2_v_safe = clamp(float(po2_v_guess), 0.1, 760.0) if math.isfinite(po2_v_guess) else 40.0
        pre_pco2_37, pre_ph_37, pre_po2, pre_sat, _, _ = resolve_blood_contents(
            chemistry,
            co2_in_f,
            o2_in_f,
            base_in_vv,
            hb_o2_vv,
            temp_c,
            pco2_v_safe,
            ph_v_safe,
            po2_v_safe,
            temp_p50=temp_p50_vv,
            pco2_scale=pco2_scale_vv,
            solubility=o2_sol_vv,
            dpg_fraction=dpg_vv,
            methb_fraction=methb_vv,
        )
        pco2_out_37, ph_out_37, po2_out, sat_out, _, _ = resolve_blood_contents(
            chemistry,
            co2_out_f,
            o2_out_f,
            base_in_vv,
            hb_o2_vv,
            temp_c,
            pco2_g,
            ph_g,
            po2_g,
            temp_p50=temp_p50_vv,
            pco2_scale=pco2_scale_vv,
            solubility=o2_sol_vv,
            dpg_fraction=dpg_vv,
            methb_fraction=methb_vv,
        )
        self._last_out_pco2 = pco2_out_37
        self._last_out_ph = ph_out_37
        self._last_out_po2 = po2_out
        self._vv_warm_start = (co2_out_f, o2_out_f)
        q_eff = qb * one_minus_recirc
        return OxygenatorPassResult(
            co2_out_mmol_l=co2_out_f,
            o2_out_l_l=o2_out_f,
            pco2_out_37=pco2_out_37,
            ph_out_37=ph_out_37,
            o2_transfer_l_min=q_eff * (o2_out_f - venous_o2_l_l),
            co2_removal_l_min=q_eff * (venous_co2_mmol_l - co2_out_f) * _CO2_L_PER_MMOL,
            pre_po2=pre_po2,
            pre_so2=pre_sat * frac_scale_vv * 100.0,
            post_po2=po2_out,
            post_so2=sat_out * frac_scale_vv * 100.0,
            pre_pco2_37=pre_pco2_37,
            pre_ph_37=pre_ph_37,
        ), recirc
