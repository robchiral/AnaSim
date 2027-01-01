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
    po2_and_sat_from_content,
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
# Calibrated at Qb = 1.0 L/min with blood-side Sherwood boundary-layer scaling (Qb^0.52) so
# 0.4 m^2 caps CO2 removal near ~75 mL/min and 1.3 m^2 reaches ~150 mL/min at Qb=1.0, PvCO2=85
# (porcine Karagiannidis 2017), 0.8 m^2 at Qb=1.8, PvCO2=45 clears ~97 mL/min (porcine
# Strassmann 2019), and adult 1.8 m^2 PMP/PP oxygenators match ex vivo human bank-blood
# bench data in Zakhary 2020 and bovine bench data in Sun 2018 at Qb=2.0 while staying
# sweep-flow-limited on adult CPB (Qb=4.0-5.0 L/min; Schmidt 2013).
_D_CO2_PER_M2 = 0.0032  # STPD L/min/mmHg/m^2 at Qb = 1.0 L/min
_D_O2_PER_M2 = 0.0018  # STPD L/min/mmHg/m^2 at Qb = 2.5 L/min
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
    if math.isnan(blood_flow_l_min) or blood_flow_l_min <= 1e-6:
        return 0.0
    if math.isnan(native_co_l_min) or native_co_l_min <= 1e-6:
        return 1.0
    if math.isinf(blood_flow_l_min):
        return 1.0 if not math.isinf(native_co_l_min) else 0.5
    if math.isinf(native_co_l_min):
        return 0.0
    qb = blood_flow_l_min
    ratio = min(qb / native_co_l_min, 1e6)
    k = _RECIRC_GEOM.get(cannulation, 0.28)
    raw = 1.0 - 1.0 / (1.0 + k * (ratio ** 1.30) + 0.12 * (ratio ** 3.0))
    return clamp(raw, 0.0, 1.0)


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
    area = clamp_finite(area_m2, 0.0, 10.0, 0.0)
    if area <= 0.0:
        return 0.0
    if membrane_type == MembraneType.MICROPOROUS:
        return 10.0 * area
    sweep = clamp_finite(sweep_gas_l_min, 0.1, 16.0, 3.0)
    sweep_scale = clamp((sweep / 3.0) ** 0.25, 0.65, 1.40)
    return 0.090 * area * sweep_scale


def _min_pco2_for_base(
    chemistry: BloodChemistry,
    low_p: float,
    high_p: float,
    sat: float,
    base_in: float,
) -> tuple[float, float]:
    """Raise low_p (and high_p if needed) into BloodChemistry's valid pH solver range."""
    if chemistry.buffer_base_at_ph995(low_p, sat) < base_in:
        while high_p < 4000.0 and chemistry.buffer_base_at_ph995(high_p, sat) < base_in:
            high_p = min(4000.0, high_p * 2.0)
        lo_dom, hi_dom = low_p, high_p
        for _ in range(28):
            mid_dom = 0.5 * (lo_dom + hi_dom)
            if chemistry.buffer_base_at_ph995(mid_dom, sat) < base_in:
                lo_dom = mid_dom
            else:
                hi_dom = mid_dom
        low_p = hi_dom
    return low_p, high_p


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


def _resolve_oxygenator_contents(
    chemistry: BloodChemistry,
    co2_mmol_l: float,
    o2_l_l: float,
    base_meq_l: float,
    hb_g_dl: float,
    temp_c: float,
    pco2_guess: float,
    ph_guess: float,
    po2_guess: float,
    *,
    temp_p50: float,
    pco2_scale: float,
    solubility: float,
    methb_fraction: float = 0.0,
) -> tuple[float, float, float, float, float, float]:
    """Resolve coupled blood-gas contents, clamping pH to [5.0, 10.0] when extreme inputs leave solver domain."""
    try:
        return resolve_blood_contents(
            chemistry,
            co2_mmol_l,
            o2_l_l,
            base_meq_l,
            hb_g_dl,
            temp_c,
            pco2_guess,
            ph_guess,
            po2_guess,
            temp_p50=temp_p50,
            pco2_scale=pco2_scale,
            solubility=solubility,
            methb_fraction=methb_fraction,
        )
    except (ValueError, RuntimeError):
        pco2_init = clamp_finite(pco2_guess, 0.05, 4000.0, 45.0)
        ph_init = clamp_finite(ph_guess, 5.0, 10.0, 7.4)
        p50_init = acid_base_p50(
            ph_init, pco2_init, temp_c,
            temp_p50=temp_p50, pco2_scale=pco2_scale,
            methb_fraction=methb_fraction,
        )
        po2_val, sat_val = po2_and_sat_from_content(
            o2_l_l, hb_g_dl, p50_init, po2_guess, solubility=solubility,
        )
        lo_eq = chemistry.evaluate(5.0, pco2_init, sat_val)
        hi_eq = chemistry.evaluate(10.0, pco2_init, sat_val)
        if base_meq_l >= hi_eq.buffer_base:
            ph_bound = 10.0
        elif base_meq_l <= lo_eq.buffer_base:
            ph_bound = 5.0
        else:
            ph_bound = 5.0 if co2_mmol_l > base_meq_l else 10.0
        lo_p, hi_p = 0.05, 4000.0
        if chemistry.evaluate(ph_bound, lo_p, sat_val).total_co2 >= co2_mmol_l:
            pco2_bound = lo_p
        elif chemistry.evaluate(ph_bound, hi_p, sat_val).total_co2 <= co2_mmol_l:
            pco2_bound = hi_p
        else:
            for _ in range(32):
                mid_p = 0.5 * (lo_p + hi_p)
                if chemistry.evaluate(ph_bound, mid_p, sat_val).total_co2 < co2_mmol_l:
                    lo_p = mid_p
                else:
                    hi_p = mid_p
            pco2_bound = 0.5 * (lo_p + hi_p)
        p50 = acid_base_p50(
            ph_bound, pco2_bound, temp_c,
            temp_p50=temp_p50, pco2_scale=pco2_scale,
            methb_fraction=methb_fraction,
        )
        po2_val, sat_val = po2_and_sat_from_content(
            o2_l_l, hb_g_dl, p50, po2_val, solubility=solubility,
        )
        eq = chemistry.evaluate(ph_bound, pco2_bound, sat_val)
        return pco2_bound, ph_bound, po2_val, sat_val, p50, eq.plasma_bicarbonate


class MembraneOxygenator:
    """Two-stage crossflow hollow-fiber membrane lung mass-transfer solver."""

    STAGES = 2

    def __init__(self, area_m2: float = 1.8):
        if isinstance(area_m2, bool):
            raise ValueError("area_m2 must be a number, not bool")
        self.area_m2 = clamp_finite(float(area_m2), 0.2, 10.0, 1.8)
        self._last_out_pco2: float = 35.0
        self._stage_warm: list[tuple[float, float, float, float, float]] = []
        self._vv_warm_start: tuple[float, float] | None = None
        self._last_vv_pre: tuple[float, float, float] | None = None
        self.reset_warm_start()

    def reset_warm_start(self) -> None:
        """Reset cross-step oxygenator solver warm-start caches."""
        self._last_out_pco2 = 35.0
        self._stage_warm = [
            (35.0, 7.42, 400.0, 0.98, 0.0) for _ in range(self.STAGES)
        ]
        self._vv_warm_start = None
        self._last_vv_pre = None

    @staticmethod
    def _stage_constants(
        qb_eff: float,
        qs_stage: float,
        area_stage: float,
        sweep_fio2: float,
        sweep_fco2: float,
        hb: float,
    ) -> tuple[float, float, float, float, float, float, float, float, float]:
        flow_boundary_co2 = (max(0.25, qb_eff) / 1.0) ** 0.52
        flow_boundary_o2 = (max(0.25, qb_eff) / 2.5) ** 0.10
        d_co2 = _D_CO2_PER_M2 * area_stage * flow_boundary_co2
        d_o2 = _D_O2_PER_M2 * area_stage * flow_boundary_o2
        d_co2_atm = d_co2 * _ATM_DRY_MMHG
        fco2 = clamp01(sweep_fco2)
        fio2 = min(clamp01(sweep_fio2), max(0.0, 1.0 - fco2))
        pg_co2_in = fco2 * _ATM_DRY_MMHG
        sweep_total_stpd = qs_stage * _SWEEP_STPD_PER_L
        sweep_o2_in_stpd = sweep_total_stpd * fio2
        sweep_co2_in_stpd = sweep_total_stpd * fco2
        bound_cap = 0.0134 * hb if hb > 0.0 else 0.0
        return (
            d_co2, d_o2, d_co2_atm, fco2, pg_co2_in,
            sweep_total_stpd, sweep_o2_in_stpd, sweep_co2_in_stpd, bound_cap,
        )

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
        methb_fraction: float = 0.0,
        sat_guess: float = 0.98,
        vo2_guess: float = 0.0,
        pco2_floor_safe: bool = False,
        stage_consts: tuple[float, float, float, float, float, float, float, float, float] | None = None,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Advance blood through one crossflow stage; return (co2, o2, pco2_37, ph_37, po2, sat, vo2)."""
        if qb_eff <= 1e-9 or qs_stage <= 1e-9:
            pco2, ph, po2, sat, _, _ = _resolve_oxygenator_contents(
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
                methb_fraction=methb_fraction,
            )
            return co2_in, o2_in, pco2, ph, po2, sat, 0.0

        (
            d_co2, d_o2, d_co2_atm, fco2, pg_co2_in,
            sweep_total_stpd, sweep_o2_in_stpd, sweep_co2_in_stpd, bound_cap,
        ) = (
            self._stage_constants(qb_eff, qs_stage, area_stage, sweep_fio2, sweep_fco2, hb)
            if stage_consts is None
            else stage_consts
        )

        pco2_37 = max(1.0, pco2_guess)
        ph_37 = clamp(ph_guess, 6.2, 8.2)
        po2_out = max(1.0, po2_guess)
        sat_out = clamp01(sat_guess)
        co2_out = co2_in
        o2_out = o2_in
        vo2_stage = clamp(vo2_guess, 0.0, max(0.0, sweep_total_stpd - sweep_co2_in_stpd - 1e-6))
        exp_fn = math.exp
        log_fn = math.log
        vo2_tol = 1e-5 * max(1e-3, sweep_total_stpd)
        pg_co2_hi = (pg_co2_in / max(0.2, pco2_scale)) + 20.0
        base_high_p = max(150.0, pre_pco2_37 * 1.15 + 20.0, pco2_guess * 2.0, pg_co2_hi)
        qb_co2_l = qb_eff * _CO2_L_PER_MMOL
        d_co2_pco2_scale = d_co2 * pco2_scale
        inv_bound_cap = (1.0 / max(1e-9, bound_cap)) if hb > 0.0 else 0.0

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
            high_p = base_high_p
            # Keep [low_p, high_p] strictly inside BloodChemistry's valid pH solver range
            # (e.g. intense CO2 stripping at high recirculation with elevated base excess).
            if not pco2_floor_safe:
                low_p, high_p = _min_pco2_for_base(chemistry, low_p, high_p, sat_out, base_in)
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
                vco2_blood = qb_co2_l * (co2_in - co2_c)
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
                    d_co2_pco2_scale * max(0.0, 1.0 - d_co2_atm * (1.0 - x_g) / max(1e-12, sqrt_disc))
                    if p_curr * pco2_scale < 0.999 * _ATM_DRY_MMHG
                    else 0.0
                )
                dres_dp = -(qb_co2_l * dc_dp + dvco2_mem_dp)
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
            if fco2 <= 0.0 and co2_out > co2_in:
                # Prevent BloodChemistry's pH <= 9.95 domain floor from creating CO2 out of
                # pure 0% CO2 sweep gas during extreme alkalosis (pre_pco2 < low_p).
                co2_out = co2_in
            vco2_stage = qb_co2_l * (co2_in - co2_out)

            # 2) Solve O2 transfer for exiting PO2 at updated (pH, PCO2).
            # g(PO2) = qb_eff * (C_O2(PO2) - o2_in) - d_o2 * (Pg_O2(VO2) - PO2) = 0
            # Strictly increasing with PO2 -> guaranteed unique root in [0, ATM_DRY].
            p50 = acid_base_p50(
                ph_37, pco2_37, temp_c,
                temp_p50=temp_p50_now, pco2_scale=pco2_scale,
                methb_fraction=methb_fraction,
            )
            lo_o2, hi_o2 = 0.0, _ATM_DRY_MMHG
            po2_curr = clamp(po2_out, 1e-3, hi_o2)
            c_o2 = 0.0
            converged_o2 = False
            o2_stalls = 0
            prev_span = hi_o2 - lo_o2
            log_p50 = log_fn(p50)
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
            new_sat = clamp01((o2_out - o2_sol * po2_out) * inv_bound_cap) if hb > 0.0 else 0.0
            if abs(new_sat - sat_out) < 1e-5 and abs(new_vo2 - vo2_stage) < vo2_tol:
                sat_out = new_sat
                vo2_stage = new_vo2
                break
            sat_out = new_sat
            vo2_stage = new_vo2

        return co2_out, o2_out, pco2_37, ph_37, po2_out, sat_out, vo2_stage

    def _clamp_pass_inputs(
        self, blood_flow_l_min: float, sweep_gas_l_min: float, sweep_fio2: float, sweep_fco2: float,
        co2_in_mmol_l: float, o2_in_l_l: float, base_in_meq_l: float, hb_g_dl: float, temp_c: float,
        methb_fraction: float, area_m2: float | None, *, o2_default: float = 0.15,
    ) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
        qb = clamp_finite(blood_flow_l_min, 0.0, 100.0, 0.0)
        qs = clamp_finite(sweep_gas_l_min, 0.0, 100.0, 0.0)
        fio2 = clamp_finite(sweep_fio2, 0.0, 1.0, 0.21)
        fco2 = clamp_finite(sweep_fco2, 0.0, 0.2, 0.0)
        co2_in = clamp_finite(co2_in_mmol_l, 0.01, 500.0, 22.0)
        methb = clamp_finite(methb_fraction, 0.0, 0.85, 0.0)
        frac_scale = 1.0 - methb
        hb_o2 = clamp_finite(hb_g_dl, 0.0, 30.0, 0.0) * frac_scale
        o2_in = clamp_finite(o2_in_l_l, 0.0, 2.0, 0.0 if hb_o2 <= 0.0 else o2_default)
        base_in = clamp_finite(base_in_meq_l, -200.0, 500.0, 48.0)
        temp = clamp_finite(temp_c, 10.0, 45.0, 37.0)
        area = (
            self.area_m2
            if area_m2 is None or math.isnan(area_m2)
            else clamp_finite(area_m2, 0.2, 10.0, self.area_m2)
        )
        return qb, qs, fio2, fco2, co2_in, o2_in, base_in, methb, frac_scale, hb_o2, temp, area

    @staticmethod
    def _membrane_shunt(qb: float, area: float) -> float:
        rated_flow = _RATED_FLOW_PER_M2 * area
        overload = clamp(qb / max(0.5, rated_flow) - 1.0, 0.0, 100.0)
        return clamp(_BASE_MEMBRANE_SHUNT + 0.08 * (overload ** 1.4), 0.0, 0.35)

    def _run_stages(
        self, co2_in: float, o2_in: float, qb_eff: float, qs_stage: float, area_stage: float,
        shunt: float, sweep_fio2: float, sweep_fco2: float, base_in: float, hb_o2: float,
        temp_c: float, chemistry: BloodChemistry, temp_p50: float, pco2_scale: float,
        o2_sol: float, stage_in_pco2: float, methb_fraction: float,
        pco2_floor_safe: bool = False,
        stage_consts: tuple[float, float, float, float, float, float, float, float, float] | None = None,
    ) -> tuple[float, float, float, float, float]:
        co2_s, o2_s = co2_in, o2_in
        stage_warm = self._stage_warm
        consts = (
            self._stage_constants(qb_eff, qs_stage, area_stage, sweep_fio2, sweep_fco2, hb_o2)
            if stage_consts is None
            else stage_consts
        )
        for stage_idx in range(self.STAGES):
            w_pco2, w_ph, w_po2, w_sat, w_vo2 = stage_warm[stage_idx]
            co2_s, o2_s, pco2_g, ph_g, po2_g, sat_s, vo2_s = self._solve_stage(
                qb_eff, qs_stage, area_stage, sweep_fio2, sweep_fco2, co2_s, o2_s, base_in, hb_o2,
                temp_c, chemistry, w_pco2, w_ph, w_po2, temp_p50, pco2_scale, o2_sol, stage_in_pco2,
                methb_fraction, w_sat, w_vo2, pco2_floor_safe, consts,
            )
            stage_warm[stage_idx] = (pco2_g, ph_g, po2_g, sat_s, vo2_s)
            stage_in_pco2 = pco2_g
        return (1.0 - shunt) * co2_s + shunt * co2_in, (1.0 - shunt) * o2_s + shunt * o2_in, pco2_g, ph_g, po2_g

    def _finalize_pass_result(
        self, *, co2_out: float, o2_out: float, base_in: float, hb_o2: float, temp_c: float,
        chemistry: BloodChemistry, pco2_g: float, ph_g: float, po2_g: float, temp_p50: float,
        pco2_scale: float, o2_sol: float, methb: float, frac_scale: float,
        pre_pco2_37: float, pre_ph_37: float, pre_po2: float, pre_sat: float,
        q_transfer: float, ref_co2_in: float, ref_o2_in: float,
    ) -> OxygenatorPassResult:
        pco2_out_37, ph_out_37, po2_out, sat_out, _, _ = _resolve_oxygenator_contents(
            chemistry, co2_out, o2_out, base_in, hb_o2, temp_c, pco2_g, ph_g, po2_g,
            temp_p50=temp_p50, pco2_scale=pco2_scale, solubility=o2_sol,
            methb_fraction=methb,
        )
        self._last_out_pco2 = pco2_out_37
        return OxygenatorPassResult(
            co2_out_mmol_l=co2_out,
            o2_out_l_l=o2_out,
            pco2_out_37=pco2_out_37,
            ph_out_37=ph_out_37,
            o2_transfer_l_min=q_transfer * (o2_out - ref_o2_in),
            co2_removal_l_min=q_transfer * (ref_co2_in - co2_out) * _CO2_L_PER_MMOL,
            pre_po2=pre_po2,
            pre_so2=pre_sat * frac_scale * 100.0,
            post_po2=po2_out,
            post_so2=sat_out * frac_scale * 100.0,
            pre_pco2_37=pre_pco2_37,
            pre_ph_37=pre_ph_37,
        )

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
        methb_fraction: float = 0.0,
    ) -> OxygenatorPassResult:
        """Compute exiting blood composition and O2/CO2 transfer across the membrane lung."""
        (
            qb, qs, sweep_fio2, sweep_fco2, co2_in_mmol_l, o2_in_l_l,
            base_in_meq_l, methb, frac_scale, hb_o2, temp_c, area,
        ) = self._clamp_pass_inputs(
            blood_flow_l_min, sweep_gas_l_min, sweep_fio2, sweep_fco2,
            co2_in_mmol_l, o2_in_l_l, base_in_meq_l, hb_g_dl, temp_c,
            methb_fraction, area_m2,
        )
        temp_p50_now = temperature_p50(temp_c)
        pco2_scale = temperature_pco2_scale(temp_c)
        o2_sol = temperature_o2_solubility(temp_c)

        pco2_in_safe = clamp(float(pco2_in_guess), 1.0, 250.0) if math.isfinite(pco2_in_guess) else 45.0
        ph_in_safe = clamp(float(ph_in_guess), 6.2, 8.2) if math.isfinite(ph_in_guess) else 7.36
        po2_in_safe = clamp(float(po2_in_guess), 0.1, 760.0) if math.isfinite(po2_in_guess) else 40.0
        pre_pco2_37, pre_ph_37, pre_po2, pre_sat, _, _ = _resolve_oxygenator_contents(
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
            methb_fraction=methb,
        )
        if qb <= 1e-6 or qs <= 1e-6:
            so2_pre = pre_sat * frac_scale * 100.0
            return OxygenatorPassResult(
                co2_out_mmol_l=co2_in_mmol_l,
                o2_out_l_l=o2_in_l_l,
                pco2_out_37=pre_pco2_37,
                ph_out_37=pre_ph_37,
                o2_transfer_l_min=0.0,
                co2_removal_l_min=0.0,
                pre_po2=pre_po2,
                pre_so2=so2_pre,
                post_po2=pre_po2,
                post_so2=so2_pre,
                pre_pco2_37=pre_pco2_37,
                pre_ph_37=pre_ph_37,
            )

        # Intrinsic + transit-time shunt rises smoothly above the oxygenator's rated flow.
        shunt = self._membrane_shunt(qb, area)
        pco2_floor_safe = (
            min(
                chemistry.buffer_base_at_ph995(0.05, 0.0),
                chemistry.buffer_base_at_ph995(0.05, 1.0),
            )
            >= base_in_meq_l
        )
        co2_out, o2_out, pco2_g, ph_g, po2_g = self._run_stages(
            co2_in_mmol_l, o2_in_l_l, qb * (1.0 - shunt), qs / self.STAGES, area / self.STAGES,
            shunt, sweep_fio2, sweep_fco2, base_in_meq_l, hb_o2, temp_c, chemistry,
            temp_p50_now, pco2_scale, o2_sol, pre_pco2_37, methb, pco2_floor_safe,
        )
        return self._finalize_pass_result(
            co2_out=co2_out, o2_out=o2_out, base_in=base_in_meq_l, hb_o2=hb_o2,
            temp_c=temp_c, chemistry=chemistry, pco2_g=pco2_g, ph_g=ph_g, po2_g=po2_g,
            temp_p50=temp_p50_now, pco2_scale=pco2_scale, o2_sol=o2_sol,
            methb=methb, frac_scale=frac_scale,
            pre_pco2_37=pre_pco2_37, pre_ph_37=pre_ph_37, pre_po2=pre_po2, pre_sat=pre_sat,
            q_transfer=qb, ref_co2_in=co2_in_mmol_l, ref_o2_in=o2_in_l_l,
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
        methb_fraction: float = 0.0,
    ) -> tuple[OxygenatorPassResult, float]:
        """Solve VV ECMO oxygenator pass with self-consistent venous recirculation.

        In VV ECMO, recirculated post-oxygenator blood mixes with systemic venous
        blood at the drainage cannula: C_pre = (1 - R) * C_v + R * C_post.
        Returns (pass_result, recirculation_fraction).
        """
        recirc = recirculation_fraction(blood_flow_l_min, native_co_l_min, cannulation)
        (
            qb, qs, sweep_fio2_vv, sweep_fco2_vv, venous_co2_mmol_l, venous_o2_l_l,
            base_in_vv, methb_vv, frac_scale_vv, hb_o2_vv, temp_c, area_vv,
        ) = self._clamp_pass_inputs(
            blood_flow_l_min, sweep_gas_l_min, sweep_fio2, sweep_fco2,
            venous_co2_mmol_l, venous_o2_l_l, base_meq_l, hb_g_dl, temp_c,
            methb_fraction, area_m2, o2_default=0.14,
        )
        if recirc >= 1.0 - 1e-9:
            # Zero native venous return yields zero net patient O2/CO2 transfer; with active
            # blood and sweep flow, the recirculating loop equilibrates with sweep gas.
            if qb <= 1e-6 or qs <= 1e-6:
                result = self.solve_pass(
                    0.0,
                    qs,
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
                    methb_fraction=methb_fraction,
                )
                return result, 1.0
            fio2_eq = clamp_finite(sweep_fio2, 0.0, max(0.0, 1.0 - sweep_fco2_vv), 0.21)
            temp_p50_eq = temperature_p50(temp_c)
            pco2_scale_eq = temperature_pco2_scale(temp_c)
            o2_sol_eq = temperature_o2_solubility(temp_c)
            # Closed-loop limit as native venous inflow approaches 0: blood equilibrates
            # with sweep gas P_O2 and P_CO2 (bounded inside the blood-chemistry pH domain).
            po2_eq = clamp(fio2_eq * _ATM_DRY_MMHG, 0.0, _ATM_DRY_MMHG)
            pco2_target_37 = max(0.05, (sweep_fco2_vv * _ATM_DRY_MMHG) / max(1e-6, pco2_scale_eq))
            sat_eq = clamp01(1.0 if po2_eq > 200.0 else po2_eq / 200.0)
            pco2_eq_37, _ = _min_pco2_for_base(
                chemistry, pco2_target_37, max(pco2_target_37 * 2.0, 5.0), sat_eq, base_in_vv,
            )
            ph_guess_eq = clamp(float(ph_v_guess), 6.2, 8.2) if math.isfinite(ph_v_guess) else 7.36
            o2_eq = o2_sol_eq * po2_eq
            blood_eq = _solve_oxygenator_blood(chemistry, pco2_eq_37, sat_eq, base_in_vv, ph_guess_eq)
            for _ in range(6):
                p50_eq = acid_base_p50(
                    blood_eq.ph, pco2_eq_37, temp_c,
                    temp_p50=temp_p50_eq, pco2_scale=pco2_scale_eq,
                    methb_fraction=methb_vv,
                )
                o2_eq, _ = oxygen_content(po2_eq, hb_o2_vv, p50_eq, o2_sol_eq)
                new_sat = clamp01((o2_eq - o2_sol_eq * po2_eq) / max(1e-9, 0.0134 * hb_o2_vv)) if hb_o2_vv > 0.0 else 0.0
                blood_eq = _solve_oxygenator_blood(chemistry, pco2_eq_37, new_sat, base_in_vv, blood_eq.ph)
                if abs(new_sat - sat_eq) < 1e-6:
                    sat_eq = new_sat
                    break
                sat_eq = new_sat
            so2_eq_pct = sat_eq * frac_scale_vv * 100.0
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
        if recirc <= 1e-6 or qb <= 1e-6 or qs <= 1e-6:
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
                methb_fraction=methb_fraction,
            )
            return result, recirc

        temp_p50_vv = temperature_p50(temp_c)
        pco2_scale_vv = temperature_pco2_scale(temp_c)
        o2_sol_vv = temperature_o2_solubility(temp_c)
        shunt = self._membrane_shunt(qb, area_vv)
        qb_eff = qb * (1.0 - shunt)
        area_stage = area_vv / self.STAGES
        qs_stage = qs / self.STAGES
        one_minus_recirc = 1.0 - recirc
        pco2_v_safe = clamp(float(pco2_v_guess), 1.0, 250.0) if math.isfinite(pco2_v_guess) else 45.0
        stage0_pco2_hint = max(pco2_v_safe, self._last_out_pco2)
        pco2_floor_safe = (
            min(
                chemistry.buffer_base_at_ph995(0.05, 0.0),
                chemistry.buffer_base_at_ph995(0.05, 1.0),
            )
            >= base_in_vv
        )

        vv_stage_consts = self._stage_constants(
            qb_eff, qs_stage, area_stage, sweep_fio2_vv, sweep_fco2_vv, hb_o2_vv,
        )

        # Intermediate recirculation iterations only need exiting (co2, o2) contents;
        # resolve full pre/post blood gas equilibria once after fixed-point convergence.
        def _eval_contents(co2_p: float, o2_p: float) -> tuple[float, float, float, float, float, float, float]:
            co2_pre = one_minus_recirc * venous_co2_mmol_l + recirc * co2_p
            o2_pre = one_minus_recirc * venous_o2_l_l + recirc * o2_p
            co2_in = co2_pre if co2_pre > 0.01 else 0.01
            o2_in = o2_pre if o2_pre > 0.0 else 0.0
            co2_out, o2_out, pco2_g, ph_g, po2_g = self._run_stages(
                co2_in, o2_in, qb_eff, qs_stage, area_stage, shunt,
                sweep_fio2_vv, sweep_fco2_vv, base_in_vv, hb_o2_vv, temp_c, chemistry,
                temp_p50_vv, pco2_scale_vv, o2_sol_vv, stage0_pco2_hint, methb_vv,
                pco2_floor_safe, vv_stage_consts,
            )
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
        next_s1: tuple[float, float, float, float, float, float, float] | None = None
        for _ in range(60):
            if next_s1 is not None:
                s1 = next_s1
                next_s1 = None
            else:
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
                        co2_post, o2_post = co2_cand, o2_cand
                        next_s1 = s_cand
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
        if self._last_vv_pre is not None:
            pre_pco2_g, pre_ph_g, pre_po2_g = self._last_vv_pre
        else:
            pre_pco2_g = pco2_v_safe
            pre_ph_g = clamp(float(ph_v_guess), 6.2, 8.2) if math.isfinite(ph_v_guess) else 7.36
            pre_po2_g = clamp(float(po2_v_guess), 0.1, 760.0) if math.isfinite(po2_v_guess) else 40.0
        pre_pco2_37, pre_ph_37, pre_po2, pre_sat, _, _ = _resolve_oxygenator_contents(
            chemistry,
            co2_in_f,
            o2_in_f,
            base_in_vv,
            hb_o2_vv,
            temp_c,
            pre_pco2_g,
            pre_ph_g,
            pre_po2_g,
            temp_p50=temp_p50_vv,
            pco2_scale=pco2_scale_vv,
            solubility=o2_sol_vv,
            methb_fraction=methb_vv,
        )
        self._last_vv_pre = (pre_pco2_37, pre_ph_37, pre_po2)
        self._vv_warm_start = (co2_out_f, o2_out_f)
        return self._finalize_pass_result(
            co2_out=co2_out_f, o2_out=o2_out_f, base_in=base_in_vv, hb_o2=hb_o2_vv,
            temp_c=temp_c, chemistry=chemistry, pco2_g=pco2_g, ph_g=ph_g, po2_g=po2_g,
            temp_p50=temp_p50_vv, pco2_scale=pco2_scale_vv, o2_sol=o2_sol_vv,
            methb=methb_vv, frac_scale=frac_scale_vv,
            pre_pco2_37=pre_pco2_37, pre_ph_37=pre_ph_37, pre_po2=pre_po2, pre_sat=pre_sat,
            q_transfer=qb * one_minus_recirc, ref_co2_in=venous_co2_mmol_l, ref_o2_in=venous_o2_l_l,
        ), recirc
