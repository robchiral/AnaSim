"""Anesthetic, autonomic, and vasoactive pharmacodynamic helpers for HemodynamicModel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

from anasim.core.utils import clamp, clamp01, hill_function

from .hemo_config import HemodynamicConfig


def _finite_nonneg(value: float, fallback: float = 0.0) -> float:
    if math.isnan(value):
        return fallback
    if math.isinf(value):
        return 1e9 if value > 0.0 else 0.0
    return max(0.0, float(value))


def _finite_pos(value: float, fallback: float = 1.0, low: float = 1e-6) -> float:
    if math.isnan(value):
        return fallback
    if math.isinf(value):
        return 1e9 if value > 0.0 else low
    return max(low, float(value))


def interpolate_piecewise(x: float, points: tuple[tuple[float, float], ...]) -> float:
    """Piecewise-linear interpolation, constant beyond the end points."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in pairwise(points):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def saturate_alpha_svr(factor: float) -> float:
    """Shared alpha-1 smooth-muscle ceiling preventing unbounded stacked pressor SVR."""
    if not math.isfinite(factor):
        return 3.4 if factor > 0.0 else 1.0
    if factor <= 1.0:
        return max(0.0, factor)
    return 1.0 + 2.4 * math.tanh((factor - 1.0) / 2.4)


def saturate_total_pressor_svr(factor: float, knee: float = 3.10, cap: float = 4.30) -> float:
    """Smooth vascular smooth-muscle ceiling above single-agent alpha-1/V1 pressor SVR.

    Uncompressed below ``knee`` (above single-agent pressors and septic-shock NE +
    vasopressin rescue; Tsuneyoshi 2001; Patel 2002) and strictly increasing everywhere.
    """
    if not math.isfinite(factor):
        return cap if factor > 0.0 else 1.0
    if factor <= knee or cap <= knee:
        return max(0.0, factor)
    span = cap - knee
    return knee + span * math.tanh((factor - knee) / span)


def combine_positive_gains(gains: tuple[float, ...], exponent: float) -> float:
    """Sub-additive L_p combination of nonnegative gains preserving single-agent exactness."""
    pos: list[float] = []
    for g in gains:
        if g == math.inf:
            return math.inf
        if g > 0.0:
            pos.append(g)
    if not pos:
        return 0.0
    if len(pos) == 1 or math.isnan(exponent) or exponent <= 1.0:
        return sum(pos)
    scale = max(pos)
    if math.isinf(exponent):
        return scale
    return scale * (sum((g / scale) ** exponent for g in pos) ** (1.0 / exponent))


def combine_saturating_gains(gains: tuple[float, ...], scale: float) -> float:
    """Smooth hyperbolic-sine saturation of nonnegative gains: additive at low load,
    saturating at high load, strictly increasing everywhere, and exact for one agent."""
    count = 0
    first = 0.0
    total = 0.0
    peak = 0.0
    for g in gains:
        if g == math.inf:
            return math.inf
        if g > 0.0:
            count += 1
            if count == 1:
                first = g
                peak = g
            elif g > peak:
                peak = g
            total += g
    if count == 0:
        return 0.0
    if count == 1:
        return first
    if scale <= 0.0 or not math.isfinite(scale):
        return total
    inv_scale = 1.0 / scale
    if not math.isfinite(inv_scale):
        return peak
    if peak * inv_scale > 50.0:
        exp_sum = 0.0
        for g in gains:
            if g > 0.0:
                exp_sum += math.exp((g - peak) * inv_scale)
        return peak + scale * math.log(exp_sum)
    sinh_sum = 0.0
    for g in gains:
        if g > 0.0:
            sinh_sum += math.sinh(g * inv_scale)
    return scale * math.asinh(sinh_sum)


def combine_saturating_factors(factors: tuple[float, ...], scale: float) -> float:
    """Log-space hyperbolic-sine saturation of factors >= 1 preserving single-agent exactness."""
    pos_count = 0
    first_pos = 1.0
    neg_prod = 1.0
    has_pos_inf = False
    for f in factors:
        if math.isnan(f):
            continue
        if f == math.inf:
            has_pos_inf = True
            pos_count += 1
            first_pos = math.inf
        elif f > 1.0:
            pos_count += 1
            first_pos = f
        elif f < 1.0:
            neg_prod *= f if f > 0.0 else 0.0
    if has_pos_inf:
        return 0.0 if neg_prod == 0.0 else math.inf
    if pos_count == 0:
        return neg_prod
    if pos_count == 1:
        return neg_prod * first_pos
    pos_logs = tuple(math.log(f) for f in factors if f > 1.0)
    if scale <= 0.0 or not math.isfinite(scale):
        return neg_prod * math.exp(min(700.0, sum(pos_logs)))
    return neg_prod * math.exp(min(700.0, combine_saturating_gains(pos_logs, scale)))


def calc_hr_sv_svr_effects(
    ce: float,
    c50: float,
    gamma: float,
    emax_hr: float,
    emax_sv: float,
    emax_svr: float,
) -> tuple[float, float, float]:
    """Return (delta HR, SV factor, SVR factor) from one Hill effect."""
    if ce <= 0.0:
        return 0.0, 1.0, 1.0
    ce_val = _finite_nonneg(ce)
    if ce_val <= 0.0:
        return 0.0, 1.0, 1.0
    hill = hill_function(ce_val, _finite_pos(c50), _finite_pos(gamma))
    e_hr = float(emax_hr) if math.isfinite(emax_hr) else 0.0
    e_sv = float(emax_sv) if math.isfinite(emax_sv) else 0.0
    e_svr = float(emax_svr) if math.isfinite(emax_svr) else 0.0
    return e_hr * hill, 1.0 + e_sv * hill, max(0.5, 1.0 + e_svr * hill)


def calc_phenyl_effects(
    cfg: HemodynamicConfig, ce_phenyl: float, anesthetic_depth: float = 0.0,
) -> float:
    """Phenylephrine SVR effect (pure alpha-1), enhanced when GA removes sympathetic tone."""
    if ce_phenyl <= 0.0:
        return 1.0
    ce = _finite_nonneg(ce_phenyl)
    if ce <= 0.0:
        return 1.0
    depth = clamp01(anesthetic_depth)
    eff_c50 = cfg.phenyl_c50 / (1.0 + cfg.phenyl_anesthetic_c50_shift * depth)
    alpha_gain = 1.0 + cfg.phenyl_anesthetic_alpha_gain * depth
    return 1.0 + cfg.phenyl_emax_svr * alpha_gain * hill_function(ce, eff_c50, cfg.phenyl_gamma)


def calc_nore_effects_split(
    cfg: HemodynamicConfig,
    ce_nore: float,
    basal_nore_ce: float,
    age_chronotropy: float,
    beta1_dr: float = 1.0,
    alpha_dr: float = 1.0,
    anesthetic_depth: float = 0.0,
    *,
    nore_scale: float = 1.0,
    hf_beta_hr: float = 1.0,
    hf_beta_sv: float = 1.0,
    preload_reserve: float = 1.0,
    basal_preload_reserve: float | None = None,
) -> tuple[float, float, float, float]:
    """Return (delta HR, beta-1 SV factor, total SV factor, SVR factor) for norepinephrine.

    Separating direct myocardial beta-1 inotropy from alpha-mediated anesthetic
    venous-preload SV restoration lets stacked beta-1 agonists (e.g. dobutamine
    added to norepinephrine in septic shock; Hernández 2013; Levy 1997) saturate
    only on their shared beta-1 receptor pool while keeping single-agent NE exact.
    """
    if ce_nore <= 0.0:
        return 0.0, 1.0, 1.0, 1.0
    if math.isfinite(
        ce_nore + basal_nore_ce + age_chronotropy + beta1_dr + alpha_dr
        + anesthetic_depth + nore_scale + hf_beta_hr + hf_beta_sv + preload_reserve
        + (0.0 if basal_preload_reserve is None else basal_preload_reserve)
    ):
        ce_n = float(ce_nore)
        basal_n = basal_nore_ce if basal_nore_ce > 0.0 else 0.0
        depth = 0.0 if anesthetic_depth <= 0.0 else (1.0 if anesthetic_depth >= 1.0 else float(anesthetic_depth))
        n_scale = nore_scale if nore_scale > 0.0 else 0.0
        exo_threshold = 1.35 * basal_n
        basal_eff = max(0.0, min(ce_n, exo_threshold) - basal_n * (1.0 - depth)) * n_scale
        exo_eff = max(0.0, ce_n - exo_threshold) * n_scale
        if basal_eff <= 0.0 and exo_eff <= 0.0:
            return 0.0, 1.0, 1.0, 1.0
        age_c = age_chronotropy if age_chronotropy > 0.0 else 0.0
        b1_dr = beta1_dr if beta1_dr > 1e-6 else 1e-6
        a_dr = alpha_dr if alpha_dr > 1e-6 else 1e-6
        hf_hr = hf_beta_hr if hf_beta_hr > 0.0 else 0.0
        hf_sv = hf_beta_sv if hf_beta_sv > 0.0 else 0.0
        pr = 0.0 if preload_reserve <= 0.0 else (1.0 if preload_reserve >= 1.0 else float(preload_reserve))
        if basal_preload_reserve is None:
            basal_pr = pr
        else:
            basal_pr = 0.0 if basal_preload_reserve <= 0.0 else (1.0 if basal_preload_reserve >= 1.0 else float(basal_preload_reserve))
    else:
        ce_n = _finite_nonneg(ce_nore)
        if ce_n <= 0.0:
            return 0.0, 1.0, 1.0, 1.0
        basal_n = _finite_nonneg(basal_nore_ce)
        depth = clamp01(anesthetic_depth)
        n_scale = _finite_nonneg(nore_scale, 1.0)
        exo_threshold = 1.35 * basal_n
        basal_eff = max(0.0, min(ce_n, exo_threshold) - basal_n * (1.0 - depth)) * n_scale
        exo_eff = max(0.0, ce_n - exo_threshold) * n_scale
        if basal_eff <= 0.0 and exo_eff <= 0.0:
            return 0.0, 1.0, 1.0, 1.0
        age_c = _finite_nonneg(age_chronotropy, 1.0)
        b1_dr = _finite_pos(beta1_dr, 1.0)
        a_dr = _finite_pos(alpha_dr, 1.0)
        hf_hr = _finite_nonneg(hf_beta_hr, 1.0)
        hf_sv = _finite_nonneg(hf_beta_sv, 1.0)
        pr = clamp01(preload_reserve)
        basal_pr = pr if basal_preload_reserve is None else clamp01(basal_preload_reserve)

    if basal_eff > 0.0:
        basal_beta = hill_function(basal_eff / b1_dr, 25.0, 1.0)
        basal_hr = 22.0 * basal_beta * age_c
        basal_beta_sv = 0.95 * basal_beta
        basal_anest_sv = 2.0 * basal_pr * depth * basal_beta
        basal_svr = 1.40 * (1.0 + 0.45 * depth) * hill_function(basal_eff / a_dr, 15.5, 1.0)
    else:
        basal_hr = basal_beta_sv = basal_anest_sv = basal_svr = 0.0

    if exo_eff > 0.0:
        exo_beta = hill_function(exo_eff / b1_dr, cfg.nore_c50, 1.0)
        # Apply HFrEF beta-1 receptor downregulation to exogenous NE above resting
        # endogenous tone, preserving baseline sympathetic support and venous-return
        # coupling (Hamzaoui 2010 Table 4: NE raises SVI +13% and CI +10% even at LVEF <= 45%).
        eff_hf_sv = 1.0 - 0.15 * (1.0 - hf_sv)
        exo_hr = cfg.nore_emax_hr * hf_hr * exo_beta * age_c
        # Anesthetic SV restoration saturates at high doses to avoid supraphysiologic SV.
        anest_hill = (
            exo_beta
            if exo_beta <= 0.42
            else 0.42 + 0.18 * math.tanh((exo_beta - 0.42) / 0.18)
        )
        exo_beta_sv = cfg.nore_emax_sv * eff_hf_sv * exo_beta
        exo_anest_sv = cfg.nore_anesthetic_sv_gain * pr * depth * anest_hill
        alpha_hill = hill_function(exo_eff / a_dr, cfg.nore_c50_alpha, cfg.nore_gamma_alpha)
        alpha_gain = 1.0 + cfg.nore_anesthetic_alpha_gain * depth
        exo_svr = cfg.nore_emax_svr * alpha_gain * alpha_hill
    else:
        exo_hr = exo_beta_sv = exo_anest_sv = exo_svr = 0.0

    beta1_sv_factor = 1.0 + basal_beta_sv + exo_beta_sv
    total_sv_factor = beta1_sv_factor + basal_anest_sv + exo_anest_sv
    return basal_hr + exo_hr, beta1_sv_factor, total_sv_factor, 1.0 + basal_svr + exo_svr


def calc_nore_effects(
    cfg: HemodynamicConfig,
    ce_nore: float,
    basal_nore_ce: float,
    age_chronotropy: float,
    beta1_dr: float = 1.0,
    alpha_dr: float = 1.0,
    anesthetic_depth: float = 0.0,
    *,
    nore_scale: float = 1.0,
    hf_beta_hr: float = 1.0,
    hf_beta_sv: float = 1.0,
    preload_reserve: float = 1.0,
    basal_preload_reserve: float | None = None,
) -> tuple[float, float, float]:
    """Return direct chronotropy, stroke-volume factor, and vascular-resistance factor."""
    delta_hr, _, total_sv, svr = calc_nore_effects_split(
        cfg,
        ce_nore,
        basal_nore_ce,
        age_chronotropy,
        beta1_dr,
        alpha_dr,
        anesthetic_depth,
        nore_scale=nore_scale,
        hf_beta_hr=hf_beta_hr,
        hf_beta_sv=hf_beta_sv,
        preload_reserve=preload_reserve,
        basal_preload_reserve=basal_preload_reserve,
    )
    return delta_hr, total_sv, svr


def calc_epi_effects(
    cfg: HemodynamicConfig,
    ce_epi: float,
    ce_pressor: float,
    ce_high_pressor: float,
    epi_beta2_effect: float,
    ce_sevo: float,
    age_chronotropy: float,
    hf_beta_hr: float,
    hf_beta_sv: float,
    vasc_tone_ratio: float,
    volume_deficit_fraction: float,
    beta1_dr: float = 1.0,
    alpha_dr: float = 1.0,
) -> tuple[float, float, float]:
    """Return direct chronotropy, SV factor, and baseline-relative SVR factor."""
    if ce_epi == 0.0 and ce_pressor == 0.0 and ce_high_pressor == 0.0 and epi_beta2_effect == 0.0:
        return 0.0, 1.0, 1.0
    ce_e = 0.0 if ce_epi == 0.0 else _finite_nonneg(ce_epi)
    ce_p = 0.0 if ce_pressor == 0.0 else _finite_nonneg(ce_pressor)
    ce_hp = 0.0 if ce_high_pressor == 0.0 else _finite_nonneg(ce_high_pressor)
    beta2_eff = 0.0 if epi_beta2_effect == 0.0 else (float(epi_beta2_effect) if math.isfinite(epi_beta2_effect) else 0.0)
    age_scale = _finite_nonneg(age_chronotropy, 1.0)
    hf_hr = _finite_nonneg(hf_beta_hr, 1.0)
    hf_sv = _finite_nonneg(hf_beta_sv, 1.0)
    vt_ratio = _finite_nonneg(vasc_tone_ratio, 1.0)
    vol_def = clamp01(volume_deficit_fraction)
    b1_dr = _finite_pos(beta1_dr, 1.0)
    a_dr = _finite_pos(alpha_dr, 1.0)
    if ce_e > 0.0:
        delta_hr = cfg.epi_emax_hr * hf_hr * hill_function(ce_e / b1_dr, cfg.epi_c50_hr, cfg.epi_gamma_hr)
        delta_hr *= (1.0 - cfg.epi_volatile_hr_depression * clamp01(ce_sevo)) * age_scale
    else:
        delta_hr = 0.0
    if ce_p > 0.0:
        sv_factor = 1.0 + cfg.epi_emax_sv * hf_sv * (1 + cfg.epi_age_sv * (age_scale - 1)) * hill_function(
            ce_p / b1_dr, cfg.epi_c50_sv, 1.0
        )
        alpha_age_scale = 1 + cfg.epi_age_alpha * (age_scale - 1)
        alpha = cfg.epi_emax_svr_alpha * hill_function(
            ce_p * alpha_age_scale / a_dr, cfg.epi_c50_alpha, cfg.epi_gamma_alpha
        )
    else:
        sv_factor = 1.0
        alpha = 0.0
    if ce_hp > 0.0:
        alpha += cfg.epi_emax_svr_alpha_high * hill_function(
            ce_hp / a_dr, cfg.epi_c50_alpha_high, cfg.epi_gamma_alpha_high
        )
    if beta2_eff != 0.0:
        shock_beta2_keep = 1.0 - 0.75 * clamp01((vol_def - 0.15) / 0.20)
        svr_factor = (
            1.0
            + beta2_eff * (1 + cfg.epi_age_beta2 * (age_scale - 1)) * vt_ratio * shock_beta2_keep
            + alpha
        )
    else:
        svr_factor = 1.0 + alpha
    return delta_hr, sv_factor, max(0.2, svr_factor)


def _combine_negative_effects(eff_a: float, eff_b: float, exponent: float) -> float:
    """Sub-additive combination of two fractional drops preserving single-drug exactness."""
    if eff_a == 0.0:
        return max(-0.95, eff_b)
    if eff_b == 0.0:
        return max(-0.95, eff_a)
    if eff_a < 0.0 and eff_b < 0.0 and exponent > 1.0:
        la = -math.log(max(0.05, 1.0 + eff_a))
        lb = -math.log(max(0.05, 1.0 + eff_b))
        return max(-0.95, math.exp(-((la ** exponent + lb ** exponent) ** (1.0 / exponent))) - 1.0)
    return max(-0.95, (1.0 + eff_a) * (1.0 + eff_b) - 1.0)


def compute_anesthetic_factors(
    cfg: HemodynamicConfig,
    ce_prop: float,
    ce_opioid: float,
    ce_sevo: float,
    ce_remi_vagal: float,
    sympathetic_gain: float,
    emax_prop_sv_age: float,
    vagal: float = 0.0,
    *,
    adjunct_midaz: float = 0.0,
    adjunct_etom: float = 0.0,
    eff_etom_tpr: float = 0.0,
    eff_etom_sv: float = 0.0,
    brainstem_viability: float = 1.0,
    age_vagal_tone: float = 1.0,
    ce_prop_auton: float | None = None,
    cardiac_symp_keep: float = 1.0,
) -> tuple[float, float, float]:
    """Compute combined anesthetic multipliers on TPR, SV, and HR (Su 2023)."""
    prop_auton = ce_prop if ce_prop_auton is None else ce_prop_auton
    if (
        ce_prop <= 0.0
        and prop_auton <= 0.0
        and ce_opioid <= 0.0
        and ce_sevo <= 0.0
        and ce_remi_vagal <= 0.0
        and eff_etom_tpr == 0.0
        and eff_etom_sv == 0.0
    ):
        return 1.0, 1.0, 1.0
    if math.isfinite(
        ce_prop + prop_auton + ce_opioid + ce_sevo + ce_remi_vagal + sympathetic_gain
        + emax_prop_sv_age + vagal + adjunct_midaz + adjunct_etom
        + eff_etom_tpr + eff_etom_sv + brainstem_viability + age_vagal_tone + cardiac_symp_keep
    ):
        viability = 0.0 if brainstem_viability <= 0.0 else (1.0 if brainstem_viability >= 1.0 else float(brainstem_viability))
        c_symp_keep = 0.0 if cardiac_symp_keep <= 0.0 else (1.0 if cardiac_symp_keep >= 1.0 else float(cardiac_symp_keep))
        vagal_safe = 0.0 if vagal <= 0.0 else (1.0 if vagal >= 1.0 else float(vagal))
        vagal_age = 0.25 if age_vagal_tone < 0.25 else (1.50 if age_vagal_tone > 1.50 else float(age_vagal_tone))
        vagal_eff_scale = (1.0 - vagal_safe) * vagal_age
        symp_gain = 0.0 if sympathetic_gain < 0.0 else (4.0 if sympathetic_gain > 4.0 else float(sympathetic_gain))
        emax_sv = -0.95 if emax_prop_sv_age < -0.95 else (0.0 if emax_prop_sv_age > 0.0 else float(emax_prop_sv_age))
        cp = ce_prop if ce_prop > 0.0 else 0.0
        cp_auton = prop_auton if prop_auton > 0.0 else 0.0
        cr = ce_opioid if ce_opioid > 0.0 else 0.0
        cs = ce_sevo if ce_sevo > 0.0 else 0.0
        cr_vagal = ce_remi_vagal if ce_remi_vagal > 0.0 else 0.0
        midaz_adj = adjunct_midaz if adjunct_midaz > 0.0 else 0.0
        etom_adj = adjunct_etom if adjunct_etom > 0.0 else 0.0
    else:
        viability = clamp01(brainstem_viability)
        c_symp_keep = clamp01(cardiac_symp_keep)
        vagal_safe = clamp01(vagal)
        vagal_age = clamp(age_vagal_tone, 0.25, 1.50) if math.isfinite(age_vagal_tone) else 1.0
        vagal_eff_scale = (1.0 - vagal_safe) * vagal_age
        symp_gain = clamp(sympathetic_gain, 0.0, 4.0) if math.isfinite(sympathetic_gain) else 1.0
        emax_sv = clamp(emax_prop_sv_age, -0.95, 0.0) if math.isfinite(emax_prop_sv_age) else cfg.emax_prop_sv_typ
        cp = 0.0 if ce_prop == 0.0 else _finite_nonneg(ce_prop)
        cp_auton = 0.0 if prop_auton == 0.0 else _finite_nonneg(prop_auton)
        cr = 0.0 if ce_opioid == 0.0 else _finite_nonneg(ce_opioid)
        cs = 0.0 if ce_sevo == 0.0 else _finite_nonneg(ce_sevo)
        cr_vagal = 0.0 if ce_remi_vagal == 0.0 else _finite_nonneg(ce_remi_vagal)
        midaz_adj = 0.0 if adjunct_midaz == 0.0 else _finite_nonneg(adjunct_midaz)
        etom_adj = 0.0 if adjunct_etom == 0.0 else _finite_nonneg(adjunct_etom)
    if cr > 0.0 and cfg.opioid_cv_saturation > 0.0:
        cr = cfg.opioid_cv_saturation * math.tanh(cr / cfg.opioid_cv_saturation)

    # Central sympatholytic anesthetic-opioid interaction requires intact brainstem outflow.
    remi_int_term = cfg.int_tpr * (cr / (cfg.ec50_remi_tpr + cr)) * viability if cr > 0.0 else 0.0
    if cp > 0.0:
        # Propofol combines direct vascular smooth-muscle relaxation (~35%) with
        # central sympatholysis (~65%, Ebert 2005).
        prop_symp_scale = 0.35 + 0.65 * viability
        eff_prop_tpr = (cfg.emax_prop_tpr * symp_gain * prop_symp_scale + remi_int_term) * hill_function(
            cp, cfg.ec50_prop_tpr, cfg.gamma_prop
        )
        eff_prop_sv = emax_sv * (cp / (cfg.ec50_prop_sv + cp))
    else:
        eff_prop_tpr = eff_prop_sv = 0.0

    if cp_auton > 0.0 and cfg.prop_symp_hr_emax < 0.0 and c_symp_keep > 0.0:
        eff_prop_hr = (
            max(-0.5, cfg.prop_symp_hr_emax)
            * hill_function(cp_auton, cfg.prop_symp_hr_c50, cfg.prop_symp_hr_gamma)
            * viability
            * c_symp_keep
        )
    else:
        eff_prop_hr = 0.0

    if cs > 0.0:
        # Sevoflurane combines direct vascular smooth-muscle dilation with central
        # sympatholysis, giving milder baseline-MAP dependence than propofol (Rooke 1996)
        # and partial arterial sympatholysis overlap with opioids.
        sevo_symp_scale = 0.70 + 0.30 * symp_gain * viability
        eff_sevo_tpr = (
            (cfg.sevo_emax_tpr * sevo_symp_scale + cfg.sevo_opioid_tpr_overlap * remi_int_term)
            * hill_function(cs, cfg.sevo_ec50_tpr, cfg.sevo_gamma_tpr)
        )
        eff_sevo_sv = cfg.sevo_emax_sv * (cs / (cfg.sevo_ec50_sv + cs))
        eff_sevo_hr = cfg.sevo_emax_hr * (cs / (cfg.sevo_ec50_hr + cs))
    else:
        eff_sevo_tpr = eff_sevo_sv = eff_sevo_hr = 0.0

    total_eff_tpr = _combine_negative_effects(eff_prop_tpr, eff_sevo_tpr, cfg.prop_sevo_overlap_p)
    total_eff_sv = _combine_negative_effects(eff_prop_sv, eff_sevo_sv, cfg.prop_sevo_overlap_p)
    total_eff_hr = _combine_negative_effects(eff_prop_hr, eff_sevo_hr, cfg.prop_sevo_overlap_p)
    if eff_etom_tpr < 0.0 and math.isfinite(eff_etom_tpr):
        total_eff_tpr = _combine_negative_effects(
            total_eff_tpr, max(-0.95, eff_etom_tpr), cfg.etomidate_anesthetic_overlap_p
        )
    if eff_etom_sv < 0.0 and math.isfinite(eff_etom_sv):
        total_eff_sv = _combine_negative_effects(
            total_eff_sv, max(-0.95, eff_etom_sv), cfg.etomidate_anesthetic_overlap_p
        )

    if cr > 0.0:
        eff_remi_tpr = cfg.emax_remi_tpr * hill_function(cr, cfg.ec50_remi_tpr, cfg.gamma_remi_tpr) * viability
        etom_opioid_adj = etom_adj * (1.0 - clamp01(cs) ** 2) if cs > 0.0 else etom_adj
        hypnotic_sv_cp = max(cp, cfg.etomidate_opioid_sv_equiv * etom_opioid_adj)
        hypnotic_hr_cp = max(cp, 0.45 * midaz_adj, etom_opioid_adj)
        slope_sv = cfg.sl_remi_sv + (
            cfg.int_sv * (hypnotic_sv_cp / (cfg.ec50_int_sv + hypnotic_sv_cp)) if hypnotic_sv_cp > 0.0 else 0.0
        )
        eff_remi_sv = min(0.0, slope_sv * cr) * viability
        slope_hr = cfg.sl_remi_hr + (
            cfg.int_hr * (hypnotic_hr_cp / (cfg.ec50_int_hr + hypnotic_hr_cp)) if hypnotic_hr_cp > 0.0 else 0.0
        )
        eff_remi_hr = max(-0.9, min(0.0, slope_hr * cr))
        if eff_remi_hr < 0.0:
            eff_remi_hr *= vagal_eff_scale * viability
    else:
        eff_remi_tpr = eff_remi_sv = eff_remi_hr = 0.0

    drug_tpr = (1.0 + total_eff_tpr) / max(0.05, 1.0 - eff_remi_tpr)
    drug_sv = (1.0 + total_eff_sv) / max(0.05, 1.0 - eff_remi_sv)
    remi_vagal = (
        cfg.remi_vagal_hr * (cr_vagal / (cfg.remi_vagal_c50 + cr_vagal)) * viability
        if cr_vagal > 0.0
        else 0.0
    )
    drug_hr = (1.0 + total_eff_hr) / max(0.05, 1.0 - eff_remi_hr) * (1.0 - min(0.45, remi_vagal * vagal_eff_scale))
    return drug_tpr, drug_sv, drug_hr


@dataclass(frozen=True, slots=True)
class ReceptorBlockade:
    beta1_dr: float
    beta2_dr: float
    alpha_dr: float
    beta_occ: float
    alpha_occ: float
    vagal: float
    vagal_hr: float
    amiodarone: float
    amiodarone_hr: float
    beta_response: float
    sympathetic_hr_response: float
    alpha_response: float


def _no_receptor_blockade(age_chronotropy: float) -> ReceptorBlockade:
    return ReceptorBlockade(
        beta1_dr=1.0,
        beta2_dr=1.0,
        alpha_dr=1.0,
        beta_occ=0.0,
        alpha_occ=0.0,
        vagal=0.0,
        vagal_hr=0.0,
        amiodarone=0.0,
        amiodarone_hr=0.0,
        beta_response=1.0,
        sympathetic_hr_response=age_chronotropy,
        alpha_response=1.0,
    )


def compute_receptor_blockade(
    cfg: HemodynamicConfig,
    ce_esmolol: float,
    ce_labetalol: float,
    ce_glyco: float,
    ce_atropine: float,
    ce_amiodarone: float,
    ce_amiodarone_hr: float,
    ce_prop_cv: float,
    age_chronotropy: float,
    age_antimuscarinic: float,
    ce_neostigmine: float = 0.0,
    brainstem_viability: float = 1.0,
    ce_sevo: float = 0.0,
    *,
    chronic_beta_blocker: bool = False,
    chronic_acei_arb: bool = False,
) -> ReceptorBlockade:
    """Compute competitive antagonist dose ratios, vagal block, and reflex shares."""
    if (
        ce_esmolol <= 0.0
        and ce_labetalol <= 0.0
        and ce_glyco <= 0.0
        and ce_atropine <= 0.0
        and ce_amiodarone <= 0.0
        and ce_amiodarone_hr <= 0.0
        and ce_neostigmine <= 0.0
        and not chronic_beta_blocker
        and not chronic_acei_arb
    ):
        age_c = clamp(float(age_chronotropy), 0.0, 2.0) if math.isfinite(age_chronotropy) else 1.0
        return _no_receptor_blockade(age_c)
    if math.isfinite(
        ce_esmolol + ce_labetalol + ce_glyco + ce_atropine + ce_amiodarone
        + ce_amiodarone_hr + ce_prop_cv + ce_sevo + ce_neostigmine
        + age_chronotropy + age_antimuscarinic + brainstem_viability
    ):
        ce_esmolol = ce_esmolol if ce_esmolol > 0.0 else 0.0
        ce_labetalol = ce_labetalol if ce_labetalol > 0.0 else 0.0
        ce_glyco = ce_glyco if ce_glyco > 0.0 else 0.0
        ce_atropine = ce_atropine if ce_atropine > 0.0 else 0.0
        ce_amiodarone = ce_amiodarone if ce_amiodarone > 0.0 else 0.0
        ce_amiodarone_hr = ce_amiodarone_hr if ce_amiodarone_hr > 0.0 else 0.0
        ce_prop_cv = ce_prop_cv if ce_prop_cv > 0.0 else 0.0
        ce_sevo_pos = ce_sevo if ce_sevo > 0.0 else 0.0
        ce_neostigmine = ce_neostigmine if ce_neostigmine > 0.0 else 0.0
        age_chronotropy = 0.0 if age_chronotropy < 0.0 else (2.0 if age_chronotropy > 2.0 else float(age_chronotropy))
        age_antimuscarinic = 0.0 if age_antimuscarinic < 0.0 else (2.0 if age_antimuscarinic > 2.0 else float(age_antimuscarinic))
        brainstem_viability = 0.0 if brainstem_viability <= 0.0 else (1.0 if brainstem_viability >= 1.0 else float(brainstem_viability))
    else:
        ce_esmolol = 0.0 if ce_esmolol == 0.0 else _finite_nonneg(ce_esmolol)
        ce_labetalol = 0.0 if ce_labetalol == 0.0 else _finite_nonneg(ce_labetalol)
        ce_glyco = 0.0 if ce_glyco == 0.0 else _finite_nonneg(ce_glyco)
        ce_atropine = 0.0 if ce_atropine == 0.0 else _finite_nonneg(ce_atropine)
        ce_amiodarone = 0.0 if ce_amiodarone == 0.0 else _finite_nonneg(ce_amiodarone)
        ce_amiodarone_hr = 0.0 if ce_amiodarone_hr == 0.0 else _finite_nonneg(ce_amiodarone_hr)
        ce_prop_cv = 0.0 if ce_prop_cv == 0.0 else _finite_nonneg(ce_prop_cv)
        ce_sevo_pos = 0.0 if ce_sevo == 0.0 else _finite_nonneg(ce_sevo)
        ce_neostigmine = 0.0 if ce_neostigmine == 0.0 else _finite_nonneg(ce_neostigmine)
        age_chronotropy = clamp(float(age_chronotropy), 0.0, 2.0) if math.isfinite(age_chronotropy) else 1.0
        age_antimuscarinic = clamp(float(age_antimuscarinic), 0.0, 2.0) if math.isfinite(age_antimuscarinic) else 1.0
        brainstem_viability = clamp01(float(brainstem_viability)) if math.isfinite(brainstem_viability) else 1.0
        if (
            ce_esmolol <= 0.0
            and ce_labetalol <= 0.0
            and ce_glyco <= 0.0
            and ce_atropine <= 0.0
            and ce_amiodarone <= 0.0
            and ce_amiodarone_hr <= 0.0
            and ce_neostigmine <= 0.0
            and not chronic_beta_blocker
            and not chronic_acei_arb
        ):
            return _no_receptor_blockade(age_chronotropy)
    # Chronic perioperative beta-blocker (beta1-selective metoprolol/atenolol profile):
    # competitive beta1 DR ~3.2 (~69% occupancy) and modest beta2 DR ~1.35 (Metra 2002;
    # Lowes 2001; Pontén 1983; Stone 1988). Chronic unheld ACEi/ARB right-shifts alpha1
    # pressor potency ~2.4x (Licker 1996) while sparing vasopressin V1.
    chronic_b1_add = 2.2 if chronic_beta_blocker else 0.0
    chronic_b2_add = 0.35 if chronic_beta_blocker else 0.0
    if ce_esmolol > 0.0 or ce_labetalol > 0.0 or chronic_beta_blocker:
        esmolol_beta = ce_esmolol / cfg.esmolol_kb
        labetalol_beta = ce_labetalol / cfg.labetalol_kb_beta
        beta1_dr = 1.0 + chronic_b1_add + esmolol_beta + labetalol_beta
        beta2_dr = 1.0 + chronic_b2_add + cfg.esmolol_beta2_selectivity * esmolol_beta + labetalol_beta
        beta_occ = 1.0 - 1.0 / beta1_dr
    else:
        beta1_dr = beta2_dr = 1.0
        beta_occ = 0.0
    acute_alpha_dr = 1.0 + ce_labetalol / cfg.labetalol_kb_alpha if ce_labetalol > 0.0 else 1.0
    alpha_occ = 1.0 - 1.0 / acute_alpha_dr
    alpha_dr = acute_alpha_dr * (2.4 if chronic_acei_arb else 1.0)

    neo_m2 = (
        hill_function(ce_neostigmine, cfg.neostigmine_hr_c50, cfg.neostigmine_hr_gamma)
        if ce_neostigmine > 0.0
        else 0.0
    )
    # Saturable synaptic ACh accumulation from cardiac AChE inhibition competes with
    # antimuscarinics at M2 receptors (Mirakhur 1977), preserving 5:1
    # neostigmine:glycopyrrolate balance across clinical reversal doses (2.5-5 mg)
    # while keeping atropine's brief 1-2 min tachycardia followed by mild slowing.
    m2_ach_dr = 1.0 + cfg.neostigmine_m2_shift_max * neo_m2 if neo_m2 > 0.0 else 1.0
    if ce_glyco > 0.0 or ce_atropine > 0.0:
        glyco = hill_function(ce_glyco, cfg.glyco_c50 * m2_ach_dr, cfg.glyco_gamma) if ce_glyco > 0.0 else 0.0
        glyco_chrono = (
            hill_function(ce_glyco, cfg.glyco_hr_c50 * m2_ach_dr, cfg.glyco_hr_gamma)
            if ce_glyco > 0.0
            else 0.0
        )
        atropine = hill_function(ce_atropine, cfg.atropine_c50 * m2_ach_dr, cfg.atropine_gamma) if ce_atropine > 0.0 else 0.0
        vagal = 1.0 - (1.0 - glyco) * (1.0 - atropine)
        prop_vagal_scale = 1.0 / (1.0 + ce_prop_cv / cfg.atropine_propofol_cp50)
        if ce_sevo_pos > 0.0:
            sevo_ratio = min(ce_sevo_pos / cfg.atropine_sevo_mac50, 1e100)
            sevo_vagal_scale = 1.0 / (1.0 + sevo_ratio * sevo_ratio)
        else:
            sevo_vagal_scale = 1.0
        anest_vagal_scale = prop_vagal_scale * sevo_vagal_scale
        # Resting efferent vagal tone requires intact medullary parasympathetic nuclei
        # (Vaghadia 1986; Hüttemann 2000: atropine produces 0% HR rise in brain death);
        # chronic beta-blockade attenuates unopposed antimuscarinic HR rise (Stone 1988; Prys-Roberts 1982).
        bb_atropine_keep = 0.65 if chronic_beta_blocker else 1.0
        atropine_hr = cfg.atropine_emax_hr * atropine * anest_vagal_scale * age_antimuscarinic * brainstem_viability * bb_atropine_keep
        glyco_hr = cfg.glyco_emax_hr * glyco_chrono * anest_vagal_scale * age_antimuscarinic * brainstem_viability * bb_atropine_keep
        vagal_hr = max(glyco_hr, glyco_hr * (1.0 - atropine) + atropine_hr)
    else:
        vagal = vagal_hr = 0.0

    if neo_m2 > 0.0:
        vagal_hr -= cfg.neostigmine_emax_hr * neo_m2 * (1.0 - cfg.neostigmine_vagal_block_fraction * vagal) * brainstem_viability

    amiodarone = hill_function(ce_amiodarone, cfg.amiodarone_c50, 1.0) if ce_amiodarone > 0.0 else 0.0
    amiodarone_hr = hill_function(ce_amiodarone_hr, cfg.amiodarone_c50, 1.0) if ce_amiodarone_hr > 0.0 else 0.0
    beta_response = 1.0 - cfg.beta_block_reflex * beta_occ
    sympathetic_hr_response = (
        beta_response * age_chronotropy * (1.0 - cfg.amiodarone_beta_reflex_block * amiodarone_hr)
    )
    alpha_response = 1.0 - alpha_occ
    return ReceptorBlockade(
        beta1_dr=beta1_dr,
        beta2_dr=beta2_dr,
        alpha_dr=alpha_dr,
        beta_occ=beta_occ,
        alpha_occ=alpha_occ,
        vagal=vagal,
        vagal_hr=vagal_hr,
        amiodarone=amiodarone,
        amiodarone_hr=amiodarone_hr,
        beta_response=beta_response,
        sympathetic_hr_response=sympathetic_hr_response,
        alpha_response=alpha_response,
    )


def compute_step_ephedrine(
    cfg: HemodynamicConfig,
    ce_ephedrine_raw: float,
    eff_ce_ephedrine: float,
    tolerance_ce: float,
    dt_min: float,
    circulation: float,
    agonist_shift: float,
    alpha_dr: float,
    beta1_dr: float,
    base_hr: float,
    age_chronotropy: float,
    amiodarone_hr: float,
    *,
    hf_beta_hr: float = 1.0,
    hf_beta_sv: float = 1.0,
    ce_prop: float = 0.0,
    ce_sevo: float = 0.0,
) -> tuple[float, float, float, float]:
    """Update ephedrine tolerance state and return (new_tol_ce, svr, sv, delta_hr)."""
    if ce_ephedrine_raw <= 0.0 and tolerance_ce == 0.0:
        return 0.0, 1.0, 1.0, 0.0
    ce_raw = _finite_nonneg(ce_ephedrine_raw)
    tol_in = _finite_nonneg(tolerance_ce)
    if ce_raw <= 0.0 and tol_in == 0.0:
        return tol_in, 1.0, 1.0, 0.0
    dt_m = _finite_nonneg(dt_min)
    circ = clamp01(circulation)
    ag_shift = _finite_pos(agonist_shift, 1.0)
    a_dr = _finite_pos(alpha_dr, 1.0)
    b1_dr = _finite_pos(beta1_dr, 1.0)
    b_hr = _finite_nonneg(base_hr, 70.0)
    age_c = _finite_nonneg(age_chronotropy, 1.0)
    amio_hr = clamp01(amiodarone_hr)
    hf_hr = _finite_nonneg(hf_beta_hr, 1.0)
    hf_sv = _finite_nonneg(hf_beta_sv, 1.0)
    cp = _finite_nonneg(ce_prop)
    tol_half = _finite_pos(cfg.ephedrine_tolerance_half_min, 20.0)
    new_tol_ce = tol_in + (ce_raw - tol_in) * (
        -math.expm1(-math.log(2.0) * dt_m * circ / tol_half)
    )
    # Shift potency via eff_ce_ephedrine (which includes acidosis_factor), matching sibling
    # catecholamines whose Emax is attenuated once outside by catechol_gain.
    ephedrine = _finite_nonneg(eff_ce_ephedrine) / ag_shift
    tol_max = _finite_nonneg(cfg.ephedrine_tolerance_max)
    tol = tol_max * hill_function(
        new_tol_ce, cfg.ephedrine_tolerance_c50, cfg.ephedrine_tolerance_gamma,
    )
    # Multiplicative partial tolerance keeps a direct-agonist floor and monotonic dose response (Persky 2004; Ngan Kee 2000).
    tol_keep = clamp01(1.0 - tol)
    ephedrine_alpha_effect = hill_function(ephedrine / a_dr, cfg.ephedrine_c50, cfg.ephedrine_gamma) * tol_keep
    ephedrine_beta_effect = hill_function(ephedrine / b1_dr, cfg.ephedrine_c50, cfg.ephedrine_gamma) * tol_keep
    prop_svr_gain = (
        1.0 + cfg.ephedrine_propofol_svr_gain * hill_function(cp, 2.0, 1.5)
        if cp > 0.0
        else 1.0
    )
    sevo_depth = clamp01(ce_sevo)
    sevo_svr_keep = 1.0 - cfg.ephedrine_sevo_svr_depression * sevo_depth
    sevo_hr_keep = 1.0 - cfg.ephedrine_sevo_hr_depression * sevo_depth
    ephedrine_svr = 1.0 + cfg.ephedrine_emax_svr * prop_svr_gain * sevo_svr_keep * ephedrine_alpha_effect
    ephedrine_sv = 1.0 + cfg.ephedrine_emax_sv * hf_sv * ephedrine_beta_effect
    ephedrine_chrono_gate = (
        age_c * hf_hr * (1.0 - cfg.amiodarone_beta_reflex_block * amio_hr) * sevo_hr_keep
    )
    ephedrine_beta_conc = ephedrine / b1_dr
    sustained_hr_max = 0.40
    sustained_hr_term = (
        sustained_hr_max * ephedrine_beta_conc / (ephedrine_beta_conc + sustained_hr_max / cfg.ephedrine_hr_slope)
        if cfg.ephedrine_hr_slope > 0.0 and ephedrine_beta_conc > 0.0
        else 0.0
    )
    ephedrine_hr = (sustained_hr_term + cfg.ephedrine_emax_hr * ephedrine_beta_effect) * b_hr * ephedrine_chrono_gate
    return new_tol_ce, ephedrine_svr, ephedrine_sv, ephedrine_hr
