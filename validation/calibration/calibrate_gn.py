"""Regularized constrained Gauss-Newton hemodynamic recalibration and stability analysis.

Subcommands:
  svd  Analyze centered sensitivity JSON via normalized SVD, collinearity, and guardrail sensitivity.
  fit  Run damped Gauss-Newton (SLSQP constrained quadratic subproblem + exact nonlinear line search)
       with physiological L2 regularization and prespecified calibration guardrails only (literature
       |z| <= 3, VitalDB induction & maintenance MAP/HR, opioid-free propofol HR bias, and immutable
       peak-30s HR non-regression), keeping unrelated scenario/mechanism tests strictly outside the
       optimizer as independent post-fit release checks.
  cv   Run zero-leakage leave-one-laboratory-out (LOLO) / leave-one-study-out (LOSO) influence
       refitting and local patient-grouped 5-fold VitalDB stability analysis (including maintenance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.patient.pd import anesthesia as anesthesia_pd  # noqa: E402
from anasim.physiology import disturbances  # noqa: E402
from anasim.physiology.hemo_config import HemodynamicConfig  # noqa: E402
from validation.calibration.literature_runner import (  # noqa: E402
    PROP_ONLY_HR_BENCHMARKS,
    build_tiva_arms,
    evaluate_anasim_literature,
    summarize_prop_only_hr,
)
from validation.calibration.sensitivity import (  # noqa: E402
    _eval_sevo_config,
    _eval_tiva_config,
    _load_retained_pools,
    _run_tasks_persistent,
    _sevo_objective_residuals,
    _sevo_target_vector,
    _tiva_objective_residuals,
    _tiva_target_vector,
    compute_sensitivity_fingerprint,
)
from validation.calibration.target_suite import (  # noqa: E402
    CALIBRATION_REFERENCE_JSON,
    TAU_V,
    _as_float,
    _max_abs_finite,
    evaluate_sevo_guardrails,
    evaluate_tiva_guardrails,
    extract_vitaldb_sevo_metrics,
    extract_vitaldb_tiva_metrics,
    load_calibration_reference,
    verify_production_reference,
)
from validation.stats import sanitize_json, utc_date, write_json_atomic  # noqa: E402

_write_json_atomic = write_json_atomic

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Default 11 SVD-selected active parameters for joint hemodynamic calibration.
DEFAULT_ACTIVE_PARAMS: tuple[str, ...] = (
    "ec50_prop_sv",
    "age_emax_sv",
    "prop_cv_half_time_base",
    "propofol_sympathetic_pooling",
    "int_sv",
    "int_hr",
    "opioid_cv_half_time",
    "prop_symp_hr_emax",
    "ke0_sevo",
    "sevo_emax_tpr",
    "prop_sevo_overlap_p",
)

# Pre-calibration reference age table so prop_cv_half_time_base scaling and
# regularization priors remain reproducible with shipped HemodynamicConfig defaults.
_PRIOR_PROP_CV_HALF_TIME_BY_AGE: tuple[tuple[float, float], ...] = (
    (30.0, 11.0),
    (50.0, 10.5),
    (65.0, 10.5),
    (77.5, 19.8),
)

# Physical parameter bounds and prior regularization scales (prior_val, sigma, lo, hi).
# All explicit prior values here are pre-calibration physiological priors (prior to the joint
# recalibration fit; entries set to math.nan inherit the unchanged shipped HemodynamicConfig
# default, and prop_symp_hr_emax is centered at -0.05, sigma=0.05) so re-running calibrate_gn.py
# with shipped HemodynamicConfig defaults preserves the exact regularization objective.
PARAM_BOUNDS_AND_SCALES: dict[str, tuple[float, float, float, float]] = {
    # key: (prior_val_override_or_nan, prior_sigma, lo, hi)
    "emax_prop_tpr": (math.nan, 0.15, -0.85, -0.15),
    "ec50_prop_sv": (0.56, 0.25, 0.15, 2.50),
    "emax_prop_sv_typ": (math.nan, 0.08, -0.45, -0.02),
    "age_emax_sv": (0.015, 0.008, 0.002, 0.040),
    "emax_remi_tpr": (math.nan, 0.05, -0.35, 0.0),
    "sl_remi_hr": (math.nan, 0.015, -0.08, 0.0),
    "sl_remi_sv": (math.nan, 0.025, -0.08, 0.08),
    "int_tpr": (math.nan, 0.20, 0.0, 1.20),
    "int_hr": (-0.088, 0.045, -0.25, 0.0),
    "ec50_int_hr": (math.nan, 1.0, 0.4, 8.0),
    "int_sv": (-0.062, 0.04, -0.25, 0.0),
    "ec50_int_sv": (math.nan, 1.5, 0.5, 10.0),
    "prop_symp_hr_emax": (-0.05, 0.05, -0.25, 0.0),
    "prop_symp_hr_c50": (math.nan, 0.60, 0.4, 3.5),
    "prop_symp_hr_gamma": (math.nan, 0.70, 1.0, 3.5),
    "prop_cv_half_time_base": (10.5, 3.0, 4.0, 22.0),
    "prop_cv_half_time_elderly": (math.nan, 4.0, 2.0, 20.0),
    "prop_cv_potency_elderly": (math.nan, 0.20, 1.05, 2.10),
    "opioid_cv_half_time": (2.0, 0.8, 0.5, 5.0),
    "opioid_cv_saturation": (math.nan, 0.8, 1.0, 6.0),
    "remi_vagal_hr": (math.nan, 0.05, 0.02, 0.35),
    "remi_vagal_c50": (math.nan, 1.5, 1.0, 10.0),
    "hr_feedback_anesthetic_depression": (math.nan, 0.15, 0.40, 1.0),
    "baro_tachy_anesthetic_depression": (math.nan, 0.12, 0.50, 0.95),
    "propofol_sympathetic_pooling": (0.30, 0.12, 0.05, 0.58),
    "propofol_baseline_sensitivity": (math.nan, 0.008, 0.004, 0.040),
    "vasodil_refill_pv_per_mmhg": (math.nan, 0.0015, 0.0, 0.008),
    "ke0_sevo": (0.061, 0.03, 0.04, 0.25),
    "sevo_emax_tpr": (-0.56, 0.12, -0.85, -0.15),
    "sevo_ec50_tpr": (math.nan, 0.35, 0.35, 2.50),
    "sevo_gamma_tpr": (math.nan, 0.50, 0.8, 3.5),
    "sevo_emax_sv": (math.nan, 0.08, -0.50, -0.02),
    "sevo_ec50_sv": (math.nan, 0.50, 0.3, 3.5),
    "sevo_emax_hr": (math.nan, 0.05, -0.35, 0.0),
    "sevo_ec50_hr": (math.nan, 0.50, 0.2, 3.5),
    "prop_sevo_overlap_p": (1.65, 0.50, 1.0, 4.0),
    "sevo_opioid_tpr_overlap": (math.nan, 0.20, 0.0, 1.0),
    "_clinical_stretch": (math.nan, 0.5, 0.5, 4.0),
    "_clinical_intensity": (math.nan, 0.3, 0.5, 2.5),
    "_cv_opioid_hr_c50": (math.nan, 1.5, 1.0, 8.0),
    "_tonic_svr_fraction": (math.nan, 0.15, 0.0, 1.0),
}


def get_param_scalar(key: str, override: dict[str, Any] | None = None) -> float:
    """Read a scalar parameter value (including composite age-table parameters) from defaults + override."""
    ov = override or {}
    cfg = HemodynamicConfig()
    if key == "prop_cv_half_time_base":
        ht = ov.get("prop_cv_half_time_by_age", cfg.prop_cv_half_time_by_age)
        # Age-50 cardiovascular equilibration half-time (min); scaled against the 10.5 min prior in vector_to_override().
        return float(ht[1][1])
    if key == "prop_cv_half_time_elderly":
        ht = ov.get("prop_cv_half_time_by_age", cfg.prop_cv_half_time_by_age)
        return float(ht[-1][1]) - float(ht[-2][1])
    if key == "prop_cv_potency_elderly":
        pot = ov.get("prop_cv_potency_by_age", cfg.prop_cv_potency_by_age)
        return float(pot[-1][1])
    if key == "_clinical_stretch":
        return float(ov.get(key, disturbances.CLINICAL_STRETCH))
    if key == "_clinical_intensity":
        return float(ov.get(key, disturbances.CLINICAL_INTENSITY))
    if key == "_cv_opioid_hr_c50":
        return float(ov.get(key, anesthesia_pd.CV_OPIOID_HR_C50))
    if key == "_tonic_svr_fraction":
        return float(ov.get(key, disturbances.PROFILE_SPECS["stim_sustained_surgery"].tonic_svr_fraction))
    if key in ov:
        return float(ov[key])
    return float(getattr(cfg, key))


def vector_to_override(
    param_keys: list[str],
    x: np.ndarray,
    base_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert an active parameter vector into a clean HemodynamicConfig/module override dict."""
    ov: dict[str, Any] = dict(base_override or {})
    cfg = HemodynamicConfig()
    base_ht = [list(pair) for pair in ov.get("prop_cv_half_time_by_age", cfg.prop_cv_half_time_by_age)]
    ht_changed = False
    ht_base_val: float | None = None
    ht_eld_val: float | None = None
    pot_eld_val: float | None = None

    for key, val in zip(param_keys, x, strict=True):
        fval = round(float(val), 6)
        if key == "prop_cv_half_time_base":
            ht_base_val = fval
            ht_changed = True
        elif key == "prop_cv_half_time_elderly":
            ht_eld_val = fval
            ht_changed = True
        elif key == "prop_cv_potency_elderly":
            pot_eld_val = fval
        else:
            ov[key] = fval

    if ht_changed:
        default_ht = list(_PRIOR_PROP_CV_HALF_TIME_BY_AGE)
        scale = (ht_base_val / float(default_ht[1][1])) if ht_base_val is not None else (
            float(base_ht[1][1]) / float(default_ht[1][1])
        )
        new_ht = [[float(a), round(float(t) * scale, 4)] for a, t in default_ht]
        if ht_eld_val is not None:
            new_ht[-1][1] = round(new_ht[-2][1] + ht_eld_val, 4)
        ov["prop_cv_half_time_by_age"] = new_ht

    if pot_eld_val is not None:
        default_pot = list(cfg.prop_cv_potency_by_age)
        ov["prop_cv_potency_by_age"] = [[float(default_pot[0][0]), float(default_pot[0][1])], [float(default_pot[-1][0]), round(pot_eld_val, 4)]]

    return ov


def get_prior_and_bounds(param_keys: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (prior_vec, sigma_vec, lo_vec, hi_vec) for active parameter keys."""
    priors, sigmas, los, his = [], [], [], []
    for k in param_keys:
        p_ov, sig, lo, hi = PARAM_BOUNDS_AND_SCALES[k]
        p_val = get_param_scalar(k, None) if math.isnan(p_ov) else p_ov
        priors.append(p_val)
        sigmas.append(sig)
        los.append(lo)
        his.append(hi)
    return (
        np.asarray(priors, dtype=float),
        np.asarray(sigmas, dtype=float),
        np.asarray(los, dtype=float),
        np.asarray(his, dtype=float),
    )


# ---------------------------------------------------------------------------
# 1. SVD / Collinearity Analysis on Centered Sensitivity JSON
# ---------------------------------------------------------------------------

def load_joint_jacobian(
    sens_data: dict[str, Any],
    param_keys: list[str] | None = None,
    *,
    standardize: str = "prior_sigma",
) -> dict[str, Any]:
    """Assemble standardized joint Jacobian [J_TIVA; J_SEVO] from sensitivity JSON.

    ``standardize="prior_sigma"`` (default) scales every column by its optimizer prior SD ``sigma``
    from ``PARAM_BOUNDS_AND_SCALES`` so screening conditioning matches the optimizer coordinates.
    ``standardize="half_span"`` uses each parameter's perturbation half-span for historical comparison.
    """
    if standardize not in ("prior_sigma", "half_span"):
        raise ValueError(f"Unknown standardize={standardize!r}; expected 'prior_sigma' or 'half_span'")
    base_ov = sens_data.get("base_override") or {}
    tiva_dom = sens_data["tiva"]
    sevo_dom = sens_data["sevo"]

    tiva_r0: dict[str, float] = dict(tiva_dom["baseline_obj_residuals"])
    sevo_r0: dict[str, float] = dict(sevo_dom["baseline_obj_residuals"])
    cross_r0: dict[str, float] = dict(tiva_dom.get("baseline_cross_sevo_obj_residuals") or {})

    # Canonical joint residual row list: tiva:* then sevo:*
    tiva_rows = sorted(tiva_r0.keys())
    sevo_rows = sorted(sevo_r0.keys())
    joint_rows = [f"TIVA/{k}" for k in tiva_rows] + [f"SEVO/{k}" for k in sevo_rows]
    r0_vec = np.asarray(
        [float(tiva_r0[k]) for k in tiva_rows] + [float(sevo_r0[k]) for k in sevo_rows],
        dtype=float,
    )

    entries_by_key: dict[str, tuple[str, dict[str, Any]]] = {}
    for p in tiva_dom["parameters"]:
        entries_by_key[str(p["key"])] = ("tiva", p)
    for p in sevo_dom["parameters"]:
        entries_by_key[str(p["key"])] = ("sevo", p)

    keys = list(entries_by_key.keys()) if param_keys is None else list(param_keys)
    cols: list[np.ndarray] = []
    step_sizes: dict[str, float] = {}
    guardrail_sens: dict[str, dict[str, Any]] = {}

    for k in keys:
        if k not in entries_by_key:
            raise KeyError(f"Parameter {k!r} not found in sensitivity JSON")
        dom, entry = entries_by_key[k]
        low, high = entry.get("low"), entry.get("high")
        v0 = get_param_scalar(k, base_ov)
        v_lo = get_param_scalar(k, low["override"]) if low is not None else v0
        v_hi = get_param_scalar(k, high["override"]) if high is not None else v0
        span = v_hi - v_lo
        if abs(span) <= 1e-12:
            raise ValueError(f"Zero span for parameter {k!r}")
        half_span = 0.5 * span if (low is not None and high is not None) else span
        col_scale = float(PARAM_BOUNDS_AND_SCALES[k][1]) if standardize == "prior_sigma" else half_span
        step_sizes[k] = col_scale

        def _row_delta(side_obj: dict[str, Any] | None, row_key: str, *, is_cross: bool = False, _k: str = k) -> float:
            if side_obj is None:
                return 0.0
            map_name = "cross_sevo_obj_shifts" if is_cross else "obj_shifts"
            src = side_obj.get(map_name)
            if not isinstance(src, dict) or row_key not in src:
                raise KeyError(f"Sensitivity JSON missing {map_name}[{row_key!r}] for parameter {_k!r}")
            val = float(src[row_key])
            if not math.isfinite(val):
                raise ValueError(f"Sensitivity JSON non-finite {map_name}[{row_key!r}]={val!r} for parameter {_k!r}")
            return val

        is_final_mode = sens_data.get("mode") == "final"
        col = np.zeros(len(joint_rows), dtype=float)
        if dom == "tiva":
            for i, rk in enumerate(tiva_rows):
                d = _row_delta(high, rk) - _row_delta(low, rk)
                col[i] = d * (col_scale / span)
            for j, rk in enumerate(sevo_rows):
                cross_key = f"sevo_lit:{rk.split(':', 1)[1]}" if rk.startswith("lit:") else rk
                if is_final_mode or cross_key in cross_r0:
                    if is_final_mode and cross_key not in cross_r0:
                        raise KeyError(
                            f"Final-mode sensitivity JSON missing baseline cross_sevo_obj_residuals[{cross_key!r}]"
                        )
                    d = _row_delta(high, cross_key, is_cross=True) - _row_delta(low, cross_key, is_cross=True)
                    col[len(tiva_rows) + j] = d * (col_scale / span)
        else:
            for j, rk in enumerate(sevo_rows):
                d = _row_delta(high, rk) - _row_delta(low, rk)
                col[len(tiva_rows) + j] = d * (col_scale / span)
        cols.append(col)

        # Signed guardrail shifts per +col_scale (prior SD or half-span; fail-closed if missing or non-finite)
        def _sh(
            s_key: str,
            *,
            required: bool = False,
            _hi: dict[str, Any] | None = high,
            _lo: dict[str, Any] | None = low,
            _scale: float = col_scale / span,
            _k: str = k,
        ) -> float:
            d_hi = 0.0
            if _hi is not None:
                hi_s = _hi.get("shifts")
                if not isinstance(hi_s, dict) or (required and s_key not in hi_s):
                    raise KeyError(f"Sensitivity JSON missing shifts[{s_key!r}] (high) for {_k!r}")
                if s_key in hi_s:
                    d_hi = float(hi_s[s_key])
                    if not math.isfinite(d_hi):
                        raise ValueError(f"Sensitivity JSON non-finite shifts[{s_key!r}]={d_hi!r} (high) for {_k!r}")
            d_lo = 0.0
            if _lo is not None:
                lo_s = _lo.get("shifts")
                if not isinstance(lo_s, dict) or (required and s_key not in lo_s):
                    raise KeyError(f"Sensitivity JSON missing shifts[{s_key!r}] (low) for {_k!r}")
                if s_key in lo_s:
                    d_lo = float(lo_s[s_key])
                    if not math.isfinite(d_lo):
                        raise ValueError(f"Sensitivity JSON non-finite shifts[{s_key!r}]={d_lo!r} (low) for {_k!r}")
            return (d_hi - d_lo) * _scale

        # Derive complete expected guardrail shift keys from baseline whenever available.
        exp_shift_keys: set[str] = set()
        if dom == "tiva" and isinstance(tiva_dom.get("baseline"), dict):
            exp_shift_keys = set(_tiva_target_vector(tiva_dom["baseline"]).keys())
        elif dom == "sevo" and isinstance(sevo_dom.get("baseline"), dict):
            exp_shift_keys = set(_sevo_target_vector(sevo_dom["baseline"]).keys())
        all_shift_keys = (
            exp_shift_keys
            | set((high or {}).get("shifts", {}).keys())
            | set((low or {}).get("shifts", {}).keys())
        )
        max_guard_key = ""
        max_guard_val = 0.0
        for sk in sorted(all_shift_keys):
            val_sk = abs(_sh(sk, required=True))
            if val_sk > max_guard_val:
                max_guard_val = val_sk
                max_guard_key = sk

        guardrail_sens[k] = {
            "dJ_per_step": float(2.0 * np.dot(r0_vec, col)),
            "col_norm": float(np.linalg.norm(col)),
            "tiva_untreated_z": _sh("vdb:untreated", required=(dom == "tiva")),
            "sevo_untreated_z": _sh("vdb:sevo_ind_untreated", required=True),
            "sevo_ext_maint_z": _sh("vdb:sevo_ext_maint", required=is_final_mode),
            "peak_hr_z": _sh("vdb:hr_peak30s", required=(dom == "tiva")),
            "prop_hr_bias_z": _sh("lit:prop_only_hr_bias", required=(dom == "tiva")),
            "sjoen23_high_z": _sh("lit:sjoen_2023_high", required=(dom == "tiva")),
            "max_constraint_shift_z": round(max_guard_val, 3),
            "top_constraint_key": max_guard_key,
        }

    J = np.column_stack(cols) if cols else np.zeros((len(joint_rows), 0))
    if J.size:
        _, s, vt = np.linalg.svd(J, full_matrices=False)
    else:
        s, vt = np.zeros(0), np.zeros((0, 0))
    cond = float(s[0] / s[-1]) if len(s) >= 2 and s[-1] > 1e-12 else float("inf")
    norms = np.linalg.norm(J, axis=0)
    J_unit = J / np.maximum(norms, 1e-12)
    corr = J_unit.T @ J_unit
    high_corr: list[tuple[str, str, float]] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if abs(corr[i, j]) >= 0.85:
                high_corr.append((keys[i], keys[j], round(float(corr[i, j]), 3)))
    high_corr.sort(key=lambda t: -abs(t[2]))

    weakest_combos: list[dict[str, Any]] = []
    for idx in range(max(0, len(s) - 5), len(s)):
        vec = vt[idx]
        top_idx = np.argsort(-np.abs(vec))[:4]
        weakest_combos.append({
            "rank_from_smallest": len(s) - idx,
            "singular_value": round(float(s[idx]), 4),
            "top_weights": [(keys[j], round(float(vec[j]), 3)) for j in top_idx if abs(vec[j]) >= 0.10],
        })
    weakest_combos.reverse()

    return {
        "standardize": standardize,
        "keys": keys,
        "joint_rows": joint_rows,
        "r0": r0_vec,
        "J": J,
        "step_sizes": step_sizes,
        "singular_values": s,
        "condition_number": cond,
        "high_corr_pairs": high_corr,
        "weakest_combinations": weakest_combos,
        "guardrail_sens": guardrail_sens,
    }


def run_svd_cli(args: argparse.Namespace) -> None:
    sens_data = json.loads(args.sens.read_text(encoding="utf-8"))
    ref_path = getattr(args, "reference_json", CALIBRATION_REFERENCE_JSON)
    require_frozen = not bool(getattr(args, "allow_historical_reference", False))
    if require_frozen:
        ref_info = load_calibration_reference(ref_path, require_frozen=True)
        sens_ref_sha = sens_data.get("reference_file_sha256")
        if sens_ref_sha is not None and sens_ref_sha != ref_info["reference_file_sha256"]:
            raise ValueError(
                f"Sensitivity JSON reference_file_sha256={sens_ref_sha!r} != {ref_path.name} "
                f"{ref_info['reference_file_sha256']!r}"
            )
    keys = [k.strip() for k in args.params.split(",") if k.strip()] if args.params else None
    std = str(getattr(args, "standardize", "prior_sigma"))
    info = load_joint_jacobian(sens_data, keys, standardize=std)
    r0 = info["r0"]
    print(f"Joint Jacobian ({std}): {info['J'].shape[0]} residuals x {info['J'].shape[1]} params")
    print(f"Baseline J_joint (sum r0^2) = {float(np.dot(r0, r0)):.2f}")
    print(f"Condition number kappa = {info['condition_number']:.2f}")
    s = info["singular_values"]
    print("Singular values:", ", ".join(f"{v:.2f}" for v in s[:15]), ("..." if len(s) > 15 else ""))
    print(
        f"\n{'Parameter':<34s} {'scale':>8s} {'||J_i||':>7s} {'dJ/scale':>8s} "
        f"{'UntrT':>7s} {'UntrS':>7s} {'PkHR':>7s} {'PropHR':>7s} {'TopGuard':>22s}"
    )
    ranked = sorted(info["keys"], key=lambda k: -abs(info["guardrail_sens"][k]["dJ_per_step"]))
    for k in ranked:
        gs = info["guardrail_sens"][k]
        top_g = f"{gs['top_constraint_key']}({gs['max_constraint_shift_z']:.2f})" if gs["top_constraint_key"] else "-"
        print(
            f"{k:<34s} {info['step_sizes'][k]:+8.4f} {gs['col_norm']:7.2f} {gs['dJ_per_step']:+8.2f} "
            f"{gs['tiva_untreated_z']:+7.3f} {gs['sevo_untreated_z']:+7.3f} "
            f"{gs['peak_hr_z']:+7.3f} {gs['prop_hr_bias_z']:+7.3f} {top_g:>22s}"
        )
    if info["high_corr_pairs"]:
        print("\nHigh-collinearity pairs (|cos| >= 0.85):")
        for a, b, c in info["high_corr_pairs"][:20]:
            print(f"  {a} <-> {b}: {c:+.3f}")
    if info["weakest_combinations"]:
        print("\nWeakest identifiable parameter combinations (smallest singular vectors):")
        for wc in info["weakest_combinations"]:
            terms = ", ".join(f"{w:+.2f}*{name}" for name, w in wc["top_weights"])
            print(f"  s[-{wc['rank_from_smallest']}] = {wc['singular_value']:.4f}: {terms}")


# ---------------------------------------------------------------------------
# 2. Exact Joint Evaluator & Damped Regularized Gauss-Newton Optimizer
# ---------------------------------------------------------------------------

def evaluate_joint_exact(
    override: dict[str, Any],
    *,
    tiva_pool: list[Any],
    sevo_ind_pool: list[Any],
    sevo_ext_pool: list[Any],
    tiva_maint_ids: set[int],
    sevo_maint_ids: set[int],
    mode: str,
    workers: int,
    executor: ProcessPoolExecutor,
    frozen_peak_hr: float,
    fast_tiva_se: dict[str, Any] | None = None,
    fast_sevo_se: dict[str, Any] | None = None,
    reuse_tiva_res: dict[str, Any] | None = None,
    omit_lit_arm_ids: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Evaluate exact TIVA + Sevo objectives, residuals, and prespecified calibration guardrails.

    When ``omit_lit_arm_ids`` is provided (for genuine nonlinear LOSO/LOLO omission fits), omitted
    literature arms are excluded from objective residuals, literature max-|z| guardrails, and
    the opioid-free propofol HR guardrail while still returning their raw simulated predictions
    in ``tiva_res['lit_rows']`` / ``sevo_res['lit_rows']`` for out-of-sample evaluation.
    """
    t0 = time.perf_counter()
    req_maint = mode == "final"
    omit_ids = omit_lit_arm_ids or frozenset()
    if reuse_tiva_res is not None:
        tiva_res = reuse_tiva_res
        sevo_res = _eval_sevo_config(
            override,
            sevo_ext_pool if req_maint else sevo_ind_pool,
            mode=mode,
            workers=workers,
            executor=executor,
            fast_sevo_se=fast_sevo_se,
            sevo_maint_ids=sevo_maint_ids if req_maint else None,
            expected_ind_n=len(sevo_ind_pool),
        )
    else:
        # In quick mode, TIVA run includes Sevo lit + Sevo induction in one parallel pass;
        # in final mode, skip Sevo inside TIVA so Sevo runs once on the full extended cohort.
        tiva_res = _eval_tiva_config(
            override,
            tiva_pool,
            sevo_ind_pool,
            mode=mode,
            workers=workers,
            run_sevo_ind=not req_maint,
            executor=executor,
            fast_tiva_se=fast_tiva_se,
            fast_sevo_se=fast_sevo_se,
            tiva_maint_ids=tiva_maint_ids if req_maint else None,
        )
        if req_maint:
            sevo_res = _eval_sevo_config(
                override,
                sevo_ext_pool,
                mode="final",
                workers=workers,
                executor=executor,
                fast_sevo_se=fast_sevo_se,
                sevo_maint_ids=sevo_maint_ids,
                expected_ind_n=len(sevo_ind_pool),
            )
        else:
            # Reuse exact Sevo lit + Sevo ind already computed inside _eval_tiva_config (zero duplicate work!)
            sm = tiva_res["sevo_ind_vdb"]
            im, ise = _as_float(sm["induction_map"][0]), _as_float(sm["induction_map"][1])
            j_svdb = float((im**2) / (ise**2 + TAU_V**2)) if (math.isfinite(im) and math.isfinite(ise)) else float("inf")
            j_slit = float(tiva_res["J_sevo_lit"])
            sevo_lit_rows = tiva_res["sevo_lit_rows"]
            sevo_max_z = max(abs(float(r["z3"])) for r in sevo_lit_rows.values())
            sevo_res = {
                "J_sevo": j_slit + j_svdb,
                "J_sevo_lit": j_slit,
                "J_sevo_vdb": j_svdb,
                "max_abs_z": sevo_max_z,
                "lit_rows": sevo_lit_rows,
                "sevo_vdb": sm,
            }

    t_r_full = _tiva_objective_residuals(tiva_res, include_maint=req_maint)
    s_r_full = _sevo_objective_residuals(sevo_res, include_maint=req_maint)
    retained_hr_benchmarks: dict[str, tuple[float, float]] = (
        {aid: spec for aid, spec in PROP_ONLY_HR_BENCHMARKS.items() if aid not in omit_ids}
        if omit_ids
        else dict(PROP_ONLY_HR_BENCHMARKS)
    )
    if omit_ids:
        t_r = {k: v for k, v in t_r_full.items() if not (k.startswith("lit:") and k[4:] in omit_ids)}
        s_r = {k: v for k, v in s_r_full.items() if not (k.startswith("lit:") and k[4:] in omit_ids)}
        tiva_lit_max_z = max(
            (abs(float(r["z3"])) for aid, r in tiva_res["lit_rows"].items() if aid not in omit_ids),
            default=0.0,
        )
        sevo_lit_max_z = max(
            (abs(float(r["z3"])) for aid, r in sevo_res["lit_rows"].items() if aid not in omit_ids),
            default=0.0,
        )
        j_tiva_lit = float(sum(v**2 for k, v in t_r.items() if k.startswith("lit:")))
        j_sevo_lit = float(sum(v**2 for k, v in s_r.items() if k.startswith("lit:")))
        j_tiva_val = j_tiva_lit + float(tiva_res["J_TIVA_vdb"])
        j_sevo_val = j_sevo_lit + float(sevo_res["J_sevo_vdb"])
        # Recompute prop-only HR guardrail strictly on retained benchmark arms (avoiding NaN from full-panel completeness).
        retained_hr_rows = [
            {"arm_id": aid, "study": aid.split("_")[0], "hr_delta_bpm": float(r["hr_delta_bpm"])}
            for aid, r in tiva_res["lit_rows"].items()
            if aid in retained_hr_benchmarks and r.get("hr_delta_bpm") is not None
        ]
        ph_eff = (
            summarize_prop_only_hr(retained_hr_rows, benchmarks=retained_hr_benchmarks)
            if retained_hr_benchmarks
            else None
        )
    else:
        t_r = t_r_full
        s_r = s_r_full
        tiva_lit_max_z = _as_float(tiva_res["max_abs_z"])
        sevo_lit_max_z = _as_float(sevo_res["max_abs_z"])
        j_tiva_lit = float(tiva_res["J_TIVA_lit"])
        j_sevo_lit = float(sevo_res["J_sevo_lit"])
        j_tiva_val = float(tiva_res["J_TIVA"])
        j_sevo_val = float(sevo_res["J_sevo"])
        ph_eff = tiva_res.get("prop_only_hr_summary")

    tiva_ok, tiva_checks = evaluate_tiva_guardrails(
        tiva_res["tiva_vdb"],
        lit_max_abs_z=tiva_lit_max_z,
        prop_only_hr_summary=ph_eff,
        sevo_ind_m=sevo_res["sevo_vdb"],
        baseline_peak_30s_hr=frozen_peak_hr,
        require_maint=req_maint,
        require_pre_intub_hr=True,
        prop_hr_benchmarks=retained_hr_benchmarks,
    )
    sevo_ok, sevo_checks = evaluate_sevo_guardrails(
        sevo_res["sevo_vdb"],
        lit_max_abs_z=sevo_lit_max_z,
        require_ext_maint=req_maint,
        require_pre_intub_hr=True,
    )

    joint_r = {f"TIVA/{k}": v for k, v in t_r.items()}
    joint_r.update({f"SEVO/{k}": v for k, v in s_r.items()})

    # Signed prespecified calibration guardrail values for constrained optimization
    tvm = tiva_res["tiva_vdb"]
    svm = sevo_res["sevo_vdb"]
    ph = ph_eff or {}
    g_vals = {
        "tiva_overall_map": _as_float(tvm["overall_map"][0]),
        "tiva_untreated_map": _as_float(tvm["untreated_map"][0]),
        "tiva_max_sub_map": _max_abs_finite([_as_float(v[0]) for v in tvm["subgroups"].values()]),
        "tiva_max_per_map": _max_abs_finite([_as_float(v[0]) for v in tvm["period_map"].values()]),
        "tiva_hr_3_10m": _as_float(tvm["hr_3_10m_median"][0]),
        "tiva_peak_hr": _as_float(tvm["hr_3_10m_peak30s"][0]),
        "tiva_pre_intub_hr": _as_float(tvm["hr_pre_intub"][0]),
        "tiva_max_z": tiva_lit_max_z,
        "sjoen23_high_z": _as_float(tiva_res["lit_rows"]["sjoen_2023_high"]["z3"]),
        "prop_hr_bias": _as_float(ph.get("weighted_mean_hr_err_bpm")) if retained_hr_benchmarks else 0.0,
        "prop_hr_mae": _as_float(ph.get("weighted_hr_mae_bpm")) if retained_hr_benchmarks else 0.0,
        "sevo_ind_map": _as_float(svm["induction_map"][0]),
        "sevo_untreated_map": _as_float(svm["untreated_induction_map"][0]),
        "sevo_pre_intub_hr": _as_float(svm["hr_pre_intub"][0]),
        "sevo_max_z": sevo_lit_max_z,
    }
    if req_maint:
        g_vals["tiva_maint_map"] = _as_float(tvm["open_supine_maint_map"][0])
        g_vals["tiva_surg_rise"] = _as_float(tvm["open_supine_surg_rise_err"][0])
        g_vals["sevo_ext_maint"] = _as_float(svm["ext_maint_all_map"][0])

    # Soft violation score (0.0 iff strictly feasible across all prespecified calibration guardrails;
    # fail-closed on NaN/inf so missing metrics never rank as feasible).
    def _hinge(x: float) -> float:
        return 1e6 if not math.isfinite(x) else max(0.0, x)

    viol = 0.0
    viol += _hinge(abs(g_vals["tiva_overall_map"]) - 2.0) ** 2
    viol += _hinge(abs(g_vals["tiva_untreated_map"]) - 2.0) ** 2
    viol += _hinge(g_vals["tiva_max_sub_map"] - 2.0) ** 2
    viol += _hinge(g_vals["tiva_max_per_map"] - 3.0) ** 2
    viol += _hinge(abs(g_vals["tiva_hr_3_10m"]) - 2.0) ** 2
    viol += _hinge((frozen_peak_hr - 0.5) - g_vals["tiva_peak_hr"]) ** 2
    viol += _hinge(abs(g_vals["tiva_pre_intub_hr"]) - 2.5) ** 2
    viol += (5.0 * _hinge(g_vals["tiva_max_z"] - 3.0)) ** 2
    if retained_hr_benchmarks:
        viol += _hinge(abs(g_vals["prop_hr_bias"]) - 2.0) ** 2
    viol += _hinge(abs(g_vals["sevo_ind_map"]) - 2.5) ** 2
    viol += _hinge(abs(g_vals["sevo_untreated_map"]) - 2.5) ** 2
    viol += _hinge(abs(g_vals["sevo_pre_intub_hr"]) - 3.0) ** 2
    viol += (5.0 * _hinge(g_vals["sevo_max_z"] - 3.0)) ** 2
    if req_maint:
        viol += _hinge(abs(g_vals["tiva_maint_map"]) - 3.0) ** 2
        viol += _hinge(abs(g_vals["tiva_surg_rise"]) - 3.0) ** 2
        viol += _hinge(abs(g_vals["sevo_ext_maint"]) - 3.0) ** 2

    all_ok = bool(tiva_ok and sevo_ok)
    return {
        "override": override,
        "mode": mode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "J_TIVA": j_tiva_val,
        "J_TIVA_lit": j_tiva_lit,
        "J_TIVA_vdb": float(tiva_res["J_TIVA_vdb"]),
        "J_sevo": j_sevo_val,
        "J_sevo_lit": j_sevo_lit,
        "J_sevo_vdb": float(sevo_res["J_sevo_vdb"]),
        "J_joint": float(j_tiva_val + j_sevo_val),
        "tiva_ok": tiva_ok,
        "sevo_ok": sevo_ok,
        "all_ok": all_ok,
        "violation_score": float(viol),
        "guardrail_values": g_vals,
        "tiva_checks": tiva_checks,
        "sevo_checks": sevo_checks,
        "joint_residuals": joint_r,
        "tiva_res": tiva_res,
        "sevo_res": sevo_res,
    }


_C_BASE_LEN = 9
_SUBGROUP_KEYS: tuple[str, ...] = (
    "age_lt_45",
    "age_45_59",
    "age_60_69",
    "age_ge_70",
    "hypertensive",
    "normotensive",
)
_PERIOD_KEYS: tuple[str, ...] = ("1-2 min", "2-5 min", "5-10 min", "from 10 min")
_TRACKED_Z_ARMS: tuple[str, ...] = tuple(a.arm_id for a in build_tiva_arms())
_SEVO_Z_ARMS: tuple[str, ...] = (
    "malan_1995_1.0_mac",
    "malan_1995_1.5_mac",
    "ebert_1995_0.41_mac",
    "ebert_1995_0.83_mac",
    "ebert_1995_1.24_mac",
    "tanaka_2001",
    "nagasaki_2001",
    "umehara_2006",
    "keyl_2002",
    "kaisti_2002_1.0_mac",
    "kaisti_2002_1.5_mac",
    "kaisti_2002_2.0_mac",
    "oda_2005",
    "arain_2016",
)
_SEVO_ONLY_PARAMS: frozenset[str] = frozenset({
    "ke0_sevo",
    "sevo_emax_tpr",
    "sevo_ec50_tpr",
    "sevo_gamma_tpr",
    "sevo_emax_sv",
    "sevo_ec50_sv",
    "sevo_emax_hr",
    "sevo_ec50_hr",
    "prop_sevo_overlap_p",
    "sevo_opioid_tpr_overlap",
})


def _linear_constraint_names(*, has_maint: bool) -> list[str]:
    """Explicit canonical names for every entry of the linearized constraint vector c (72 in final mode)."""
    names = [
        "tiva_overall_map",
        "tiva_untreated_map",
        "tiva_hr_3_10m",
        "tiva_peak_hr",
        "tiva_pre_intub_hr",
        "prop_hr_bias",
        "sevo_ind_map",
        "sevo_untreated_map",
        "sevo_pre_intub_hr",
        *[f"tiva_sub:{k}" for k in _SUBGROUP_KEYS],
        *[f"tiva_per:{k}" for k in _PERIOD_KEYS],
        *[f"tiva_z:{a}" for a in _TRACKED_Z_ARMS],
        *[f"sevo_z:{a}" for a in _SEVO_Z_ARMS],
    ]
    if has_maint:
        names.extend(["tiva_maint_map", "tiva_surg_rise", "sevo_ext_maint"])
    return names


def _extract_linear_constraints(eval_res: dict[str, Any]) -> np.ndarray:
    """Return vector of all prespecified calibration guardrail quantities in natural units."""
    g = eval_res["guardrail_values"]
    tvm = eval_res["tiva_res"]["tiva_vdb"]
    tiva_lit = eval_res["tiva_res"]["lit_rows"]
    sevo_lit = eval_res["sevo_res"]["lit_rows"]
    vals = (
        [
            g["tiva_overall_map"],
            g["tiva_untreated_map"],
            g["tiva_hr_3_10m"],
            g["tiva_peak_hr"],
            g["tiva_pre_intub_hr"],
            g["prop_hr_bias"],
            g["sevo_ind_map"],
            g["sevo_untreated_map"],
            g["sevo_pre_intub_hr"],
        ]
        + [_as_float(tvm["subgroups"][k][0]) if k in tvm["subgroups"] else math.nan for k in _SUBGROUP_KEYS]
        + [_as_float(tvm["period_map"][k][0]) for k in _PERIOD_KEYS]
        + [float(tiva_lit[a]["z3"]) for a in _TRACKED_Z_ARMS]
        + [float(sevo_lit[a]["z3"]) for a in _SEVO_Z_ARMS]
        + (
            [g["tiva_maint_map"], g["tiva_surg_rise"], g["sevo_ext_maint"]]
            if "tiva_maint_map" in g
            else []
        )
    )
    return np.asarray(vals, dtype=float)


def _solve_gn_subproblem(
    x_curr: np.ndarray,
    r_curr: np.ndarray,
    J_r: np.ndarray,
    c_curr: np.ndarray,
    J_c: np.ndarray,
    prior: np.ndarray,
    sigma: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    reg_lambda: float,
    damping_mu: float,
    frozen_peak_hr: float,
    margin_scale: float = 0.92,
    active_c_mask: np.ndarray | None = None,
    has_maint: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve regularized trust-region Gauss-Newton subproblem in prior-standardized coordinates."""
    n = len(x_curr)
    m = margin_scale
    expected_c_len = len(_linear_constraint_names(has_maint=has_maint))
    if len(c_curr) != expected_c_len or J_c.shape != (expected_c_len, n):
        raise ValueError(
            f"Constraint schema mismatch: len(c_curr)={len(c_curr)}, J_c.shape={J_c.shape}, expected {expected_c_len} (has_maint={has_maint})"
        )
    n_maint = 3 if has_maint else 0
    # (lo_bound, hi_bound, natural_scale)
    c_specs: list[tuple[float | None, float | None, float]] = [
        (-2.0 * m, 2.0 * m, 2.0),                                 # 0: tiva_overall_map
        (-2.0 * m, 2.0 * m, 2.0),                                 # 1: tiva_untreated_map
        (-2.0 * m, 2.0 * m, 2.0),                                 # 2: tiva_hr_3_10m
        (frozen_peak_hr - 0.5 * m, None, 1.0),                    # 3: tiva_peak_hr (non-regression vs frozen_peak_hr)
        (-2.5 * m, 2.5 * m, 2.5),                                 # 4: tiva_pre_intub_hr
        (-2.0 * m, 2.0 * m, 2.0),                                 # 5: prop_hr_bias
        (-2.5 * m, 2.5 * m, 2.5),                                 # 6: sevo_ind_map
        (-2.5 * m, 2.5 * m, 2.5),                                 # 7: sevo_untreated_map
        (-3.0 * m, 3.0 * m, 3.0),                                 # 8: sevo_pre_intub_hr
        *[(-2.0 * m, 2.0 * m, 2.0) for _ in range(len(_SUBGROUP_KEYS))],
        *[(-3.0 * m, 3.0 * m, 3.0) for _ in range(len(_PERIOD_KEYS))],
        *[(-3.0 * m, 3.0 * m, 1.5) for _ in range(len(_TRACKED_Z_ARMS))],
        *[(-3.0 * m, 3.0 * m, 1.5) for _ in range(len(_SEVO_Z_ARMS))],
        *[(-3.0 * m, 3.0 * m, 3.0) for _ in range(n_maint)],      # TIVA maint, TIVA surg rise, Sevo ext maint
    ]

    # Optimize directly in prior-standardized coordinates u = (x - x_curr) / sigma
    # with objective scaled by 1/100 so SLSQP sees well-conditioned O(1) Hessians.
    J_r_u = J_r * sigma[None, :]
    J_c_u = J_c * sigma[None, :]
    u0_prior = (x_curr - prior) / sigma
    obj_scale = 0.01

    def _obj_and_grad_u(u: np.ndarray) -> tuple[float, np.ndarray]:
        r_pred = r_curr + J_r_u @ u
        reg_vec = u0_prior + u
        val = float(np.dot(r_pred, r_pred)) + reg_lambda * float(np.dot(reg_vec, reg_vec)) + damping_mu * float(np.dot(u, u))
        grad = 2.0 * (J_r_u.T @ r_pred) + 2.0 * reg_lambda * reg_vec + 2.0 * damping_mu * u
        return obj_scale * val, obj_scale * grad

    # Use slack variable s >= 0 so the constrained QP is ALWAYS feasible even from an infeasible center.
    def _obj_slack(z: np.ndarray) -> tuple[float, np.ndarray]:
        u, slack = z[:n], z[n]
        val, g_u = _obj_and_grad_u(u)
        return (
            val + obj_scale * (3000.0 * slack + 6000.0 * (slack**2)),
            np.append(g_u, obj_scale * (3000.0 + 12000.0 * slack)),
        )

    cons: list[dict[str, Any]] = []
    for idx, (c_lo, c_hi, scale) in enumerate(c_specs):
        if active_c_mask is not None and not bool(active_c_mask[idx]):
            continue
        row_u = J_c_u[idx]
        c0 = float(c_curr[idx])
        if c_lo is not None:
            cons.append({
                "type": "ineq",
                "fun": lambda z, _r=row_u, _c0=c0, _lo=c_lo, _s=scale: ((_c0 + float(_r @ z[:n])) - _lo) / _s + z[n],
                "jac": lambda z, _r=row_u, _s=scale: np.append(_r / _s, 1.0),
            })
        if c_hi is not None:
            cons.append({
                "type": "ineq",
                "fun": lambda z, _r=row_u, _c0=c0, _hi=c_hi, _s=scale: (_hi - (_c0 + float(_r @ z[:n]))) / _s + z[n],
                "jac": lambda z, _r=row_u, _s=scale: np.append(-_r / _s, 1.0),
            })

    def _max_lin_viol(dx_vec: np.ndarray) -> float:
        mv = 0.0
        for idx, (c_lo, c_hi, scale) in enumerate(c_specs):
            if active_c_mask is not None and not bool(active_c_mask[idx]):
                continue
            val = float(c_curr[idx]) + float(J_c[idx] @ dx_vec)
            if not math.isfinite(val):
                return 1e6
            if c_lo is not None:
                mv = max(mv, (c_lo - val) / scale)
            if c_hi is not None:
                mv = max(mv, (val - c_hi) / scale)
        return mv

    mv0 = _max_lin_viol(np.zeros(n, dtype=float))
    slack_hi = max(10.0, mv0 + 5.0)
    # Bound u within physical limits AND within ±1.5 sigma per outer GN step
    u_bounds = [
        (max(float((lo[i] - x_curr[i]) / sigma[i]), -1.5), min(float((hi[i] - x_curr[i]) / sigma[i]), 1.5))
        for i in range(n)
    ] + [(0.0, slack_hi)]

    # Deterministic two-start SLSQP solve (zero-slack start + guaranteed-feasible slack start);
    # prefer converged, minimal-violation, lowest-objective solution.
    best_res = None
    best_key: tuple[int, float, float] | None = None
    for slack0 in (0.0, max(1.0, mv0 + 0.1)):
        z0 = np.zeros(n + 1, dtype=float)
        z0[-1] = slack0
        cand = minimize(
            _obj_slack, z0, jac=True, method="SLSQP", bounds=u_bounds,
            constraints=cons, options={"maxiter": 300, "ftol": 1e-9},
        )
        dx_c = np.clip(cand.x[:n] * sigma, lo - x_curr, hi - x_curr)
        mv_c = _max_lin_viol(dx_c)
        key_c = (0 if cand.success else 1, round(mv_c, 5), float(cand.fun))
        if best_key is None or key_c < best_key:
            best_key = key_c
            best_res = (cand, dx_c, mv_c)

    assert best_res is not None
    res, dx_best, max_viol = best_res
    diag = {
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "slack": round(float(res.x[-1]), 6),
        "max_lin_violation": round(float(max_viol), 6),
    }
    return np.clip(x_curr + dx_best, lo, hi), diag


def _jacobian_from_sensitivity_json(
    sens_data: dict[str, Any],
    param_keys: list[str],
    base_eval: dict[str, Any],
    *,
    x_curr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build exact central-difference (J_r, J_c, row_keys) directly from a centered sensitivity JSON.

    Verifies exact center alignment, residual key coverage (including cross-domain maintenance in
    final mode), and populates all 72 constraint derivatives (including subgroups, all 50 literature
    z constraints, and all 3 maintenance constraints).
    """
    base_ov = sens_data.get("base_override") or {}
    if x_curr is not None:
        for i, key in enumerate(param_keys):
            v_sens = get_param_scalar(key, base_ov)
            tol = 1e-5 * max(1.0, abs(v_sens))
            if abs(float(x_curr[i]) - v_sens) > tol:
                raise ValueError(
                    f"--init-sens center mismatch for {key!r}: x_curr={float(x_curr[i]):.6g} != "
                    f"sensitivity center {v_sens:.6g}; omit --init-sens when warm-starting elsewhere"
                )
    row_keys = sorted(base_eval["joint_residuals"].keys())
    has_maint = "tiva_maint_map" in base_eval["guardrail_values"]
    if has_maint:
        cross_base = sens_data.get("tiva", {}).get("baseline_cross_sevo_obj_residuals") or {}
        if "vdb:sevo_ext_maint" not in cross_base:
            raise ValueError(
                "--init-sens lacks cross-domain sevoflurane maintenance derivatives (vdb:sevo_ext_maint); "
                "regenerate sensitivity_final.json before using --init-sens in final mode"
            )
    if "prop_cv_half_time_base" in param_keys and "prop_cv_half_time_elderly" in param_keys:
        raise ValueError(
            "--init-sens cannot be used when both 'prop_cv_half_time_base' and 'prop_cv_half_time_elderly' "
            "are active simultaneously (sensitivity.py perturbs the age table multiplicatively while "
            "vector_to_override uses additive elderly excess); omit --init-sens to compute local derivatives"
        )
    c0 = _extract_linear_constraints(base_eval)
    n = len(param_keys)
    J_r = np.zeros((len(row_keys), n), dtype=float)
    J_c = np.zeros((len(c0), n), dtype=float)

    # Use the exact sensitivity baseline target denominators (not base_eval["tiva_res"], which
    # skips sevo_ind_vdb in final mode because sevo_res is evaluated separately) and merge
    # vdb:sevo_* denominators defensively from sevo_vec so TIVA cross-sevo constraints are never zeroed.
    sens_tiva_base = sens_data.get("tiva", {}).get("baseline") or base_eval["tiva_res"]
    sens_sevo_base = sens_data.get("sevo", {}).get("baseline") or base_eval["sevo_res"]
    sevo_vec = _sevo_target_vector(sens_sevo_base)
    tiva_vec = _tiva_target_vector(sens_tiva_base)
    for k, v in sevo_vec.items():
        if k.startswith("vdb:sevo_") and k not in tiva_vec:
            tiva_vec[k] = v
    entries: dict[str, tuple[str, dict[str, Any]]] = {}
    for p in sens_data["tiva"]["parameters"]:
        entries[str(p["key"])] = ("tiva", p)
    for p in sens_data["sevo"]["parameters"]:
        entries[str(p["key"])] = ("sevo", p)

    for col_idx, key in enumerate(param_keys):
        if key not in entries:
            raise KeyError(f"--init-sens missing parameter {key!r}")
        dom, entry = entries[key]
        low, high = entry.get("low"), entry.get("high")
        v0 = get_param_scalar(key, base_ov)
        v_lo = get_param_scalar(key, low["override"]) if low is not None else v0
        v_hi = get_param_scalar(key, high["override"]) if high is not None else v0
        span = v_hi - v_lo
        if abs(span) <= 1e-12:
            raise ValueError(f"Zero span for {key!r} in sensitivity JSON")

        # 1. Exact residual Jacobian J_r (fail-closed if any expected residual shift key is missing)
        def _req_shift(side_dict: Any, map_key: str, field_key: str, _k: str = key, _d: str = dom) -> float:
            if side_dict is None:
                return 0.0
            mapping = side_dict.get(map_key)
            if not isinstance(mapping, dict) or field_key not in mapping:
                raise KeyError(f"--init-sens missing {map_key}[{field_key!r}] for {_k!r} ({_d})")
            val = float(mapping[field_key])
            if not math.isfinite(val):
                raise ValueError(f"--init-sens non-finite {map_key}[{field_key!r}]={val!r} for {_k!r} ({_d})")
            return val

        for r_idx, rk in enumerate(row_keys):
            dom_rk, sub_rk = rk.split("/", 1)
            if dom == "tiva" and dom_rk == "TIVA":
                d = _req_shift(high, "obj_shifts", sub_rk) - _req_shift(low, "obj_shifts", sub_rk)
                J_r[r_idx, col_idx] = d / span
            elif dom == "tiva" and dom_rk == "SEVO":
                ck = f"sevo_lit:{sub_rk.split(':', 1)[1]}" if sub_rk.startswith("lit:") else sub_rk
                d = _req_shift(high, "cross_sevo_obj_shifts", ck) - _req_shift(low, "cross_sevo_obj_shifts", ck)
                J_r[r_idx, col_idx] = d / span
            elif dom == "sevo" and dom_rk == "SEVO":
                d = _req_shift(high, "obj_shifts", sub_rk) - _req_shift(low, "obj_shifts", sub_rk)
                J_r[r_idx, col_idx] = d / span

        # 2. Raw constraint shifts from shifts * denom across all 72 constraints (fail-closed if missing)
        vec = tiva_vec if dom == "tiva" else sevo_vec

        def _raw_d(s_key: str, _v: dict[str, tuple[float, float]] = vec, _hi: Any = high, _lo: Any = low, _sp: float = span, _k: str = key, _d: str = dom) -> float:
            if s_key not in _v:
                raise KeyError(f"--init-sens missing target denominator {s_key!r} for {_k!r} ({_d})")
            denom = float(_v[s_key][1])
            d_sh = _req_shift(_hi, "shifts", s_key) - _req_shift(_lo, "shifts", s_key)
            return (d_sh * denom) / _sp

        def _z_d(s_key: str, _hi: Any = high, _lo: Any = low, _sp: float = span) -> float:
            d_sh = _req_shift(_hi, "shifts", s_key) - _req_shift(_lo, "shifts", s_key)
            return d_sh / _sp

        dc = np.zeros(len(c0), dtype=float)
        sub_off = _C_BASE_LEN
        per_off = sub_off + len(_SUBGROUP_KEYS)
        tz_off = per_off + len(_PERIOD_KEYS)
        sz_off = tz_off + len(_TRACKED_Z_ARMS)
        if dom == "tiva":
            dc[0] = _raw_d("vdb:overall")
            dc[1] = _raw_d("vdb:untreated")
            dc[2] = _raw_d("vdb:hr_3-10m")
            dc[3] = _raw_d("vdb:hr_peak30s")
            dc[4] = _raw_d("vdb:hr_pre_intub")
            dc[5] = _raw_d("lit:prop_only_hr_bias")
            dc[6] = _raw_d("vdb:sevo_ind")
            dc[7] = _raw_d("vdb:sevo_ind_untreated")
            dc[8] = _raw_d("vdb:sevo_hr_pre_intub")
            for s_i, sg_k in enumerate(_SUBGROUP_KEYS):
                dc[sub_off + s_i] = _raw_d(f"vdb:sub:{sg_k}")
            for p_i, pk in enumerate(("vdb:1-2m", "vdb:2-5m", "vdb:5-10m", "vdb:>=10m")):
                dc[per_off + p_i] = _raw_d(pk)
            for k_i, arm_id in enumerate(_TRACKED_Z_ARMS):
                dc[tz_off + k_i] = _z_d(f"lit:{arm_id}")
            for k_i, arm_id in enumerate(_SEVO_Z_ARMS):
                dc[sz_off + k_i] = _z_d(f"sevo_lit:{arm_id}")
            if has_maint:
                dc[-3] = _raw_d("vdb:maint_open")
                dc[-2] = _raw_d("vdb:surg_rise")
                dc[-1] = _raw_d("vdb:sevo_ext_maint")
        else:
            dc[6] = _raw_d("vdb:sevo_ind")
            dc[7] = _raw_d("vdb:sevo_ind_untreated")
            dc[8] = _raw_d("vdb:sevo_hr_pre_intub")
            for k_i, arm_id in enumerate(_SEVO_Z_ARMS):
                dc[sz_off + k_i] = _z_d(f"lit:{arm_id}")
            if has_maint:
                dc[-1] = _raw_d("vdb:sevo_ext_maint")
        J_c[:, col_idx] = dc

    return J_r, J_c, row_keys


def _extract_prop_hr_vector(eval_res: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return ordered (arm_ids, hr_err_bpm, study_weights) for all opioid-free propofol HR arms."""
    lit_rows = eval_res["tiva_res"]["lit_rows"]
    ph_arms = {
        str(a["arm_id"]): a
        for a in (eval_res["tiva_res"].get("prop_only_hr_summary") or {}).get("arms", [])
    }
    arm_ids = sorted(PROP_ONLY_HR_BENCHMARKS.keys())
    errs = np.zeros(len(arm_ids), dtype=float)
    weights = np.zeros(len(arm_ids), dtype=float)
    for i, aid in enumerate(arm_ids):
        obs_dhr, w = PROP_ONLY_HR_BENCHMARKS[aid]
        raw_dhr = lit_rows.get(aid, {}).get("hr_delta_bpm")
        if raw_dhr is not None:
            errs[i] = float(raw_dhr) - float(obs_dhr)
        elif aid in ph_arms:
            errs[i] = float(ph_arms[aid]["err_bpm"])
        else:
            raise KeyError(f"Missing opioid-free HR arm {aid!r} in eval_res")
        weights[i] = float(w)
    return arm_ids, errs, weights


def _compute_local_jacobian(
    param_keys: list[str],
    x_curr: np.ndarray,
    base_eval: dict[str, Any],
    base_override: dict[str, Any],
    lo: np.ndarray,
    hi: np.ndarray,
    sigma: np.ndarray,
    *,
    tiva_pool: list[Any],
    sevo_ind_pool: list[Any],
    sevo_ext_pool: list[Any],
    tiva_maint_ids: set[int],
    sevo_maint_ids: set[int],
    workers: int,
    executor: ProcessPoolExecutor,
    frozen_peak_hr: float,
    rel_step: float = 0.12,
    jac_mode: str = "central",
    eval_mode: str = "quick",
    omit_lit_arm_ids: frozenset[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Compute central- or forward-difference exact local Jacobians (J_r, J_c, per-arm HR Jacobian)."""
    if base_eval.get("mode") != eval_mode:
        raise ValueError(f"base_eval mode {base_eval.get('mode')!r} != eval_mode {eval_mode!r}")
    row_keys = sorted(base_eval["joint_residuals"].keys())
    r0 = np.asarray([base_eval["joint_residuals"][k] for k in row_keys], dtype=float)
    c0 = _extract_linear_constraints(base_eval)
    hr_arm_ids, hr_err0, hr_weights = _extract_prop_hr_vector(base_eval)
    n = len(param_keys)
    J_r = np.zeros((len(row_keys), n), dtype=float)
    J_c = np.zeros((len(c0), n), dtype=float)
    J_hr = np.zeros((len(hr_arm_ids), n), dtype=float)
    fast_tiva_se = base_eval["tiva_res"]["tiva_vdb"]
    fast_sevo_se = base_eval["sevo_res"]["sevo_vdb"]

    for i, key in enumerate(param_keys):
        step = max(abs(x_curr[i]) * rel_step, 0.15 * float(sigma[i]))
        x_hi = x_curr.copy()
        x_hi[i] = min(hi[i], x_curr[i] + step)
        x_lo = x_curr.copy()
        x_lo[i] = max(lo[i], x_curr[i] - step)
        has_hi = abs(x_hi[i] - x_curr[i]) > 1e-10
        has_lo = abs(x_lo[i] - x_curr[i]) > 1e-10
        if jac_mode == "forward" and has_hi and has_lo:
            # Prefer moving toward the interior of bounds (single side)
            if abs(x_hi[i] - x_curr[i]) >= abs(x_curr[i] - x_lo[i]):
                has_lo = False
            else:
                has_hi = False

        reuse_tiva = base_eval["tiva_res"] if key in _SEVO_ONLY_PARAMS else None
        ev_hi = (
            evaluate_joint_exact(
                vector_to_override(param_keys, x_hi, base_override),
                tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                mode=eval_mode, workers=workers, executor=executor,
                frozen_peak_hr=frozen_peak_hr, fast_tiva_se=fast_tiva_se, fast_sevo_se=fast_sevo_se,
                reuse_tiva_res=reuse_tiva, omit_lit_arm_ids=omit_lit_arm_ids,
            )
            if has_hi
            else None
        )
        ev_lo = (
            evaluate_joint_exact(
                vector_to_override(param_keys, x_lo, base_override),
                tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                mode=eval_mode, workers=workers, executor=executor,
                frozen_peak_hr=frozen_peak_hr, fast_tiva_se=fast_tiva_se, fast_sevo_se=fast_sevo_se,
                reuse_tiva_res=reuse_tiva, omit_lit_arm_ids=omit_lit_arm_ids,
            )
            if has_lo
            else None
        )
        if ev_hi is not None and ev_lo is not None:
            r_hi = np.asarray([ev_hi["joint_residuals"][k] for k in row_keys], dtype=float)
            r_lo = np.asarray([ev_lo["joint_residuals"][k] for k in row_keys], dtype=float)
            c_hi = _extract_linear_constraints(ev_hi)
            c_lo = _extract_linear_constraints(ev_lo)
            _, hr_hi, _ = _extract_prop_hr_vector(ev_hi)
            _, hr_lo, _ = _extract_prop_hr_vector(ev_lo)
            denom = float(x_hi[i] - x_lo[i])
            J_r[:, i] = (r_hi - r_lo) / denom
            J_c[:, i] = (c_hi - c_lo) / denom
            J_hr[:, i] = (hr_hi - hr_lo) / denom
        elif ev_hi is not None:
            r_hi = np.asarray([ev_hi["joint_residuals"][k] for k in row_keys], dtype=float)
            c_hi = _extract_linear_constraints(ev_hi)
            _, hr_hi, _ = _extract_prop_hr_vector(ev_hi)
            denom = float(x_hi[i] - x_curr[i])
            J_r[:, i] = (r_hi - r0) / denom
            J_c[:, i] = (c_hi - c0) / denom
            J_hr[:, i] = (hr_hi - hr_err0) / denom
        elif ev_lo is not None:
            r_lo = np.asarray([ev_lo["joint_residuals"][k] for k in row_keys], dtype=float)
            c_lo = _extract_linear_constraints(ev_lo)
            _, hr_lo, _ = _extract_prop_hr_vector(ev_lo)
            denom = float(x_curr[i] - x_lo[i])
            J_r[:, i] = (r0 - r_lo) / denom
            J_c[:, i] = (c0 - c_lo) / denom
            J_hr[:, i] = (hr_err0 - hr_lo) / denom
        print(
            f"    [Jac {i+1:2d}/{n}] {key:<32s} ||dr/dx*sig||={float(np.linalg.norm(J_r[:, i]) * sigma[i]):5.2f}",
            flush=True,
        )
    prop_hr_jac = {
        "arm_ids": hr_arm_ids,
        "err_win": hr_err0,
        "weights": hr_weights,
        "J_hr": J_hr,
    }
    return J_r, J_c, row_keys, prop_hr_jac


def _is_step_improvement(
    curr_ok: bool,
    curr_viol: float,
    curr_j_reg: float,
    cand_ok: bool,
    cand_viol: float,
    cand_j_reg: float,
) -> bool:
    """Return True if candidate strictly improves upon the current outer-iteration state."""
    if cand_ok and not curr_ok:
        return True
    if cand_ok and curr_ok:
        return cand_j_reg < curr_j_reg - 0.05
    if not cand_ok and not curr_ok:
        return (curr_viol - cand_viol) > max(1e-10, 1e-4 * curr_viol)
    return False


def _load_init_vector(
    init_path: Path,
    param_keys: list[str],
    *,
    expected_fingerprint: str | None = None,
) -> np.ndarray:
    """Load starting vector from a prior fit JSON, warmstart JSON, or in-progress checkpoint."""
    init_data = json.loads(init_path.read_text(encoding="utf-8"))
    saved_keys = init_data.get("param_keys")
    if saved_keys is not None:
        missing_decl = [k for k in param_keys if k not in saved_keys]
        if missing_decl:
            raise ValueError(f"--init-json {init_path} param_keys missing requested parameters: {missing_decl}")
    is_checkpoint = init_data.get("status") == "in_progress"
    saved_fp = init_data.get("fingerprint")
    if is_checkpoint and not saved_fp:
        raise ValueError(f"--init-json checkpoint {init_path} is missing required fingerprint")
    if expected_fingerprint is not None and saved_fp is not None and saved_fp != expected_fingerprint:
        if is_checkpoint:
            raise ValueError(
                f"--init-json checkpoint {init_path} fingerprint mismatch: {saved_fp!r} != {expected_fingerprint!r}"
            )
        print(
            f"Note: --init-json {init_path.name} fingerprint {saved_fp!r} differs from current {expected_fingerprint!r}; "
            "using saved values as starting point only.",
            flush=True,
        )
    params_map = (
        init_data.get("winner_params")
        or init_data.get("best_feasible_params")
        or init_data.get("current_params")
        or init_data.get("best_infeasible_params")
    )
    if not isinstance(params_map, dict):
        raise ValueError(f"--init-json {init_path} has no usable parameter mapping")
    missing_vals = [k for k in param_keys if k not in params_map]
    if missing_vals:
        raise ValueError(f"--init-json {init_path} missing values for parameters: {missing_vals}")
    return np.asarray([float(params_map[k]) for k in param_keys], dtype=float)


def _select_fit_winner(
    best_feasible: tuple[float, np.ndarray, dict[str, Any]] | None,
    best_any: tuple[float, float, np.ndarray, dict[str, Any]] | None,
) -> tuple[np.ndarray, dict[str, Any], bool]:
    """Return (x_best, eval_best, has_feasible_winner) cleanly separating feasible optima from diagnostic fallbacks."""
    if best_feasible is not None:
        return best_feasible[1], best_feasible[2], True
    if best_any is None:
        raise RuntimeError("No candidates were evaluated during calibration fit")
    return best_any[2], best_any[3], False


def _validate_jacobian_schema(jac_info: dict[str, Any], *, has_maint: bool) -> list[str]:
    """Verify saved winner_jacobian constraint schema and dimensions before CV reuse."""
    expected_names = _linear_constraint_names(has_maint=has_maint)
    names = jac_info.get("constraint_names")
    if names != expected_names:
        raise ValueError(
            f"Incompatible winner_jacobian constraint_names (got {len(names) if isinstance(names, list) else None}, "
            f"expected {len(expected_names)} for has_maint={has_maint}); re-run fit or pass --refresh-at-defaults"
        )
    c_win = jac_info.get("c_win")
    J_c = jac_info.get("J_c")
    if not isinstance(c_win, list) or not isinstance(J_c, list) or len(c_win) != len(expected_names) or len(J_c) != len(expected_names):
        raise ValueError("winner_jacobian c_win/J_c dimensions do not match constraint_names")
    return expected_names


def _compact_eval(ev: dict[str, Any], reg_pen: float) -> dict[str, Any]:
    return {
        "override": ev["override"],
        "mode": ev["mode"],
        "J_TIVA": round(ev["J_TIVA"], 3),
        "J_TIVA_lit": round(ev["J_TIVA_lit"], 3),
        "J_TIVA_vdb": round(ev["J_TIVA_vdb"], 3),
        "J_sevo": round(ev["J_sevo"], 3),
        "J_sevo_lit": round(ev["J_sevo_lit"], 3),
        "J_sevo_vdb": round(ev["J_sevo_vdb"], 3),
        "J_joint": round(ev["J_joint"], 3),
        "reg_penalty": round(reg_pen, 3),
        "J_reg": round(ev["J_joint"] + reg_pen, 3),
        "all_ok": ev["all_ok"],
        "tiva_ok": ev["tiva_ok"],
        "sevo_ok": ev["sevo_ok"],
        "violation_score": round(ev["violation_score"], 5),
        "guardrail_values": {k: round(v, 4) for k, v in ev["guardrail_values"].items()},
    }


def _parse_omit_fold(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    parts = spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --omit-vitaldb-fold {spec!r}; expected K/N (e.g. 0/5)")
    k, n = int(parts[0]), int(parts[1])
    if n < 2 or not (0 <= k < n):
        raise ValueError(f"Invalid --omit-vitaldb-fold {spec!r}; require 0 <= K < N and N >= 2")
    return k, n


def _omission_constraint_mask(omit_lit_arm_ids: frozenset[str], *, has_maint: bool) -> np.ndarray | None:
    if not omit_lit_arm_ids:
        return None
    c_names = _linear_constraint_names(has_maint=has_maint)
    mask = np.ones(len(c_names), dtype=bool)
    tz_off = _C_BASE_LEN + len(_SUBGROUP_KEYS) + len(_PERIOD_KEYS)
    for zi, aid in enumerate(_TRACKED_Z_ARMS):
        if aid in omit_lit_arm_ids:
            mask[tz_off + zi] = False
    sz_off = tz_off + len(_TRACKED_Z_ARMS)
    for zi, aid in enumerate(_SEVO_Z_ARMS):
        if aid in omit_lit_arm_ids:
            mask[sz_off + zi] = False
    if all(aid in omit_lit_arm_ids for aid in PROP_ONLY_HR_BENCHMARKS):
        mask[5] = False
    return mask


def _resolve_omitted_lit_arms(
    *,
    omit_study: str | None,
    omit_cluster: str | None,
    workers: int,
) -> tuple[frozenset[str], dict[str, Any]]:
    if not omit_study and not omit_cluster:
        return frozenset(), {}
    lit_meta = evaluate_anasim_literature(workers=min(12, workers), include_sevo=True)
    omitted: set[str] = set()
    for row in list(lit_meta["tiva_rows"]) + list(lit_meta["sevo_rows"]):
        if omit_study and str(row["study"]) == omit_study:
            omitted.add(str(row["arm_id"]))
        if omit_cluster and str(row["cluster"]) == omit_cluster:
            omitted.add(str(row["arm_id"]))
    if not omitted:
        raise ValueError(
            f"Omission filter matched zero literature arms (omit_study={omit_study!r}, omit_cluster={omit_cluster!r})"
        )
    return frozenset(omitted), {"omit_study": omit_study, "omit_cluster": omit_cluster, "omitted_arm_ids": sorted(omitted)}


def run_fit_cli(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    param_keys = [k.strip() for k in args.params.split(",") if k.strip()]
    base_ov: dict[str, Any] = json.loads(args.center) if args.center else {}
    prior, sigma, lo, hi = get_prior_and_bounds(param_keys)
    eval_mode = str(getattr(args, "eval_mode", "quick"))
    has_maint = eval_mode == "final"
    omit_fold = _parse_omit_fold(getattr(args, "omit_vitaldb_fold", None))
    omit_study = getattr(args, "omit_study", None)
    omit_cluster = getattr(args, "omit_cluster", None)
    if (omit_fold is not None or omit_study or omit_cluster) and getattr(args, "init_sens", None):
        raise ValueError(
            "--init-sens cannot be combined with --omit-vitaldb-fold/--omit-study/--omit-cluster "
            "(full-data sensitivity JSON leaks held-out fold/study/cluster derivatives)"
        )
    if (omit_fold is not None or omit_study or omit_cluster) and getattr(args, "init_json", None):
        raise ValueError(
            "--init-json cannot be combined with --omit-vitaldb-fold/--omit-study/--omit-cluster "
            "(initializing from a full-cohort winner leaks held-out information into nonlinear CV/omission folds)"
        )

    full_tiva_pool, full_sevo_ind_pool, full_sevo_ext_pool, full_tiva_maint_pool, full_sevo_maint_pool = _load_retained_pools()
    full_tiva_maint_ids = {int(item[0]["caseid"]) for item in full_tiva_maint_pool}
    full_sevo_maint_ids = {int(item[0]["caseid"]) for item in full_sevo_maint_pool}
    ho_tiva_pool: list[Any] = []
    ho_sevo_pool: list[Any] = []
    if omit_fold is not None:
        fold_k, n_folds = omit_fold
        tiva_pool = [item for item in full_tiva_pool if _patient_fold_id(item[0], n_folds) != fold_k]
        ho_tiva_pool = [item for item in full_tiva_pool if _patient_fold_id(item[0], n_folds) == fold_k]
        sevo_ind_pool = [item for item in full_sevo_ind_pool if _patient_fold_id(item[0], n_folds) != fold_k]
        sevo_ext_pool = [item for item in full_sevo_ext_pool if _patient_fold_id(item[0], n_folds) != fold_k]
        ho_sevo_pool = [item for item in full_sevo_ext_pool if _patient_fold_id(item[0], n_folds) == fold_k]
        tiva_maint_pool = [item for item in full_tiva_maint_pool if _patient_fold_id(item[0], n_folds) != fold_k]
        sevo_maint_pool = [item for item in full_sevo_maint_pool if _patient_fold_id(item[0], n_folds) != fold_k]
    else:
        tiva_pool = full_tiva_pool
        sevo_ind_pool = full_sevo_ind_pool
        sevo_ext_pool = full_sevo_ext_pool
        tiva_maint_pool = full_tiva_maint_pool
        sevo_maint_pool = full_sevo_maint_pool
    tiva_maint_ids = {int(item[0]["caseid"]) for item in tiva_maint_pool}
    sevo_maint_ids = {int(item[0]["caseid"]) for item in sevo_maint_pool}
    omit_lit_ids, omit_lit_meta = _resolve_omitted_lit_arms(
        omit_study=omit_study, omit_cluster=omit_cluster, workers=args.workers,
    )
    active_c_mask = _omission_constraint_mask(omit_lit_ids, has_maint=has_maint)
    ref_path = getattr(args, "reference_json", CALIBRATION_REFERENCE_JSON)
    require_frozen = not bool(getattr(args, "allow_historical_reference", False))
    if require_frozen:
        ref_info = verify_production_reference(
            ref_path,
            tiva_ids={int(item[0]["caseid"]) for item in full_tiva_pool},
            tiva_maint_ids=full_tiva_maint_ids,
            sevo_ind_ids={int(item[0]["caseid"]) for item in full_sevo_ind_pool},
            sevo_ext_ids={int(item[0]["caseid"]) for item in full_sevo_ext_pool},
            sevo_maint_ids=full_sevo_maint_ids,
            check_source_fingerprint=False,
        )
    else:
        ref_info = load_calibration_reference(ref_path, require_frozen=False)
    ref_sha = ref_info.get("reference_file_sha256")
    frozen_peak_hr = float(ref_info["active_tiva_peak_30s_hr_bias"])
    full_cohort_fp = compute_sensitivity_fingerprint(
        base_ov or None, full_tiva_pool, full_sevo_ext_pool,
        sevo_ind_pool=full_sevo_ind_pool, tiva_maint_pool=full_tiva_maint_pool, sevo_maint_pool=full_sevo_maint_pool,
        frozen_peak_hr=frozen_peak_hr, reference_json=ref_path, require_frozen=require_frozen,
    )
    fp = compute_sensitivity_fingerprint(
        base_ov or None, tiva_pool, sevo_ext_pool,
        sevo_ind_pool=sevo_ind_pool, tiva_maint_pool=tiva_maint_pool, sevo_maint_pool=sevo_maint_pool,
        frozen_peak_hr=frozen_peak_hr, reference_json=ref_path, require_frozen=require_frozen,
    )
    if getattr(args, "init_json", None):
        x_curr = _load_init_vector(args.init_json, param_keys, expected_fingerprint=fp)
    else:
        x_curr = np.asarray([get_param_scalar(k, base_ov) for k in param_keys], dtype=float)
    x_curr = np.clip(x_curr, lo, hi)
    omit_desc = ""
    if omit_fold is not None:
        omit_desc += f", omit_fold={omit_fold[0]}/{omit_fold[1]} (train TIVA={len(tiva_pool)}, Sevo={len(sevo_ext_pool)})"
    if omit_lit_ids:
        omit_desc += f", omit_lit_arms={len(omit_lit_ids)}"
    print(
        f"Starting regularized joint GN fit: {len(param_keys)} params, mode={eval_mode}, lambda={args.reg_lambda}, "
        f"iters={args.iters}, frozen_peak_hr={frozen_peak_hr:+.2f}{omit_desc} [fp={fp}]",
        flush=True,
    )

    def _reg_pen(x: np.ndarray) -> float:
        return float(args.reg_lambda * np.sum(((x - prior) / sigma) ** 2))

    history: list[dict[str, Any]] = []
    best_feasible: tuple[float, np.ndarray, dict[str, Any]] | None = None
    best_any: tuple[float, float, np.ndarray, dict[str, Any]] | None = None

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        ov0 = vector_to_override(param_keys, x_curr, base_ov)
        curr_eval = evaluate_joint_exact(
            ov0, tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
            tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
            mode=eval_mode, workers=args.workers, executor=executor, frozen_peak_hr=frozen_peak_hr,
            omit_lit_arm_ids=omit_lit_ids,
        )
        fast_tiva_se = curr_eval["tiva_res"]["tiva_vdb"]
        fast_sevo_se = curr_eval["sevo_res"]["sevo_vdb"]

        def _record(tag: str, x_vec: np.ndarray, ev: dict[str, Any]) -> None:
            nonlocal best_feasible, best_any
            rp = _reg_pen(x_vec)
            j_reg = ev["J_joint"] + rp
            comp = _compact_eval(ev, rp)
            comp["tag"] = tag
            comp["params"] = {k: round(float(v), 6) for k, v in zip(param_keys, x_vec, strict=True)}
            history.append(comp)
            g = ev["guardrail_values"]
            maint_str = (
                f" mT={g['tiva_maint_map']:+5.2f} sR={g['tiva_surg_rise']:+5.2f} mS={g['sevo_ext_maint']:+5.2f}"
                if "tiva_maint_map" in g
                else ""
            )
            print(
                f"  [{tag:14s}] J={ev['J_joint']:6.2f} (TIVA={ev['J_TIVA']:5.2f}, Sevo={ev['J_sevo']:5.2f}, reg={rp:4.2f}) "
                f"ok={ev['all_ok']!s:5s} viol={ev['violation_score']:6.3f} | "
                f"uT={g['tiva_untreated_map']:+5.2f} uS={g['sevo_untreated_map']:+5.2f} "
                f"pkHR={g['tiva_peak_hr']:+5.2f} preHR={g['tiva_pre_intub_hr']:+5.2f} "
                f"pHR={g['prop_hr_bias']:+5.2f}(MAE {g['prop_hr_mae']:.2f}) "
                f"zT={g['tiva_max_z']:.2f} zS={g['sevo_max_z']:.2f}{maint_str} ({ev['elapsed_s']:.1f}s)",
                flush=True,
            )
            if ev["all_ok"]:
                if best_feasible is None or j_reg < best_feasible[0]:
                    best_feasible = (j_reg, x_vec.copy(), ev)
            key_any = (ev["violation_score"], j_reg)
            if best_any is None or key_any < (best_any[0], best_any[1]):
                best_any = (ev["violation_score"], j_reg, x_vec.copy(), ev)

        _record("iter0_center", x_curr, curr_eval)
        out_path = args.out
        ckpt_path = out_path.with_suffix(".checkpoint.json")

        def _write_checkpoint(stage: str) -> None:
            ckpt_payload = {
                "generated": utc_date(),
                "status": "in_progress",
                "stage": stage,
                "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                "fingerprint": fp,
                "eval_mode": eval_mode,
                "param_keys": param_keys,
                "base_override": base_ov,
                "reg_lambda": args.reg_lambda,
                "frozen_peak_hr": frozen_peak_hr,
                "current_params": {k: round(float(v), 6) for k, v in zip(param_keys, x_curr, strict=True)},
                "has_feasible": best_feasible is not None,
                "best_feasible_params": (
                    {k: round(float(v), 6) for k, v in zip(param_keys, best_feasible[1], strict=True)}
                    if best_feasible is not None
                    else None
                ),
                "history": history,
            }
            write_json_atomic(ckpt_path, ckpt_payload)

        _write_checkpoint("iter0_center")
        init_sens_data = json.loads(args.init_sens.read_text(encoding="utf-8")) if args.init_sens else None
        if init_sens_data is not None:
            if init_sens_data.get("fingerprint") != fp:
                raise ValueError(
                    f"--init-sens fingerprint mismatch: {init_sens_data.get('fingerprint')!r} != {fp!r}"
                )
            if eval_mode == "final" and init_sens_data.get("mode") != "final":
                raise ValueError(
                    f"--init-sens mode {init_sens_data.get('mode')!r} cannot initialize eval_mode='final' "
                    "(missing VitalDB maintenance derivatives)"
                )
        last_jac: tuple[np.ndarray, np.ndarray, list[str], dict[str, Any] | None] | None = None
        last_jac_x: np.ndarray | None = None

        for it in range(1, args.iters + 1):
            if it == 1 and init_sens_data is not None:
                print(f"\n--- GN Iteration {it}/{args.iters}: reusing centered Jacobian from {args.init_sens.name} ---", flush=True)
                J_r, J_c, row_keys = _jacobian_from_sensitivity_json(
                    init_sens_data, param_keys, curr_eval, x_curr=x_curr,
                )
                prop_hr_jac: dict[str, Any] | None = None
            else:
                print(f"\n--- GN Iteration {it}/{args.iters}: computing local Jacobian ({args.jac_mode}, {eval_mode}) ---", flush=True)
                J_r, J_c, row_keys, prop_hr_jac = _compute_local_jacobian(
                    param_keys, x_curr, curr_eval, base_ov, lo, hi, sigma,
                    tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                    tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                    workers=args.workers, executor=executor, frozen_peak_hr=frozen_peak_hr,
                    jac_mode=args.jac_mode, eval_mode=eval_mode, omit_lit_arm_ids=omit_lit_ids,
                )
            last_jac = (J_r, J_c, row_keys, prop_hr_jac)
            last_jac_x = x_curr.copy()
            J_scaled = J_r * sigma[None, :]
            s_vals = np.linalg.svd(J_scaled, compute_uv=False)
            kappa = float(s_vals[0] / s_vals[-1]) if len(s_vals) >= 2 and s_vals[-1] > 1e-12 else float("inf")
            print(f"  Local scaled Jacobian kappa = {kappa:.2f}, s = [{s_vals[0]:.2f} .. {s_vals[-1]:.2f}]", flush=True)

            r_curr = np.asarray([curr_eval["joint_residuals"][k] for k in row_keys], dtype=float)
            c_curr = _extract_linear_constraints(curr_eval)

            # Test a bracket of Levenberg-Marquardt damping parameters (and slight margin tightening).
            # Prefer converged SLSQP solves; only fall back to non-converged candidates if every damping value fails.
            raw_candidates: list[tuple[str, np.ndarray, dict[str, Any]]] = []
            for mu, m_scale in ((0.5, 0.90), (2.0, 0.92), (8.0, 0.95), (25.0, 0.97)):
                x_cand, s_diag = _solve_gn_subproblem(
                    x_curr, r_curr, J_r, c_curr, J_c, prior, sigma, lo, hi,
                    reg_lambda=args.reg_lambda, damping_mu=mu,
                    frozen_peak_hr=frozen_peak_hr, margin_scale=m_scale,
                    active_c_mask=active_c_mask, has_maint=has_maint,
                )
                print(
                    f"    [QP it{it}_mu{mu:g}] conv={s_diag['success']} slack={s_diag['slack']:.4f} "
                    f"lin_viol={s_diag['max_lin_violation']:.4f} ||du||={float(np.linalg.norm((x_cand - x_curr) / sigma)):.3f}",
                    flush=True,
                )
                if np.linalg.norm((x_cand - x_curr) / sigma) > 1e-4:
                    raw_candidates.append((f"it{it}_mu{mu:g}", x_cand, s_diag))

            converged_candidates = [c for c in raw_candidates if c[2]["success"]]
            if converged_candidates:
                candidates = converged_candidates
            else:
                if raw_candidates:
                    print("  WARNING: No SLSQP subproblem converged cleanly; evaluating minimum-violation fallback.", flush=True)
                candidates = raw_candidates

            best_step: tuple[np.ndarray, dict[str, Any]] | None = None
            best_infeas_j: tuple[np.ndarray, dict[str, Any]] | None = None
            curr_j_reg = curr_eval["J_joint"] + _reg_pen(x_curr)
            for tag, x_cand, s_diag in candidates:
                ev_c = evaluate_joint_exact(
                    vector_to_override(param_keys, x_cand, base_ov),
                    tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                    tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                    mode=eval_mode, workers=args.workers, executor=executor,
                    frozen_peak_hr=frozen_peak_hr, fast_tiva_se=fast_tiva_se, fast_sevo_se=fast_sevo_se,
                    omit_lit_arm_ids=omit_lit_ids,
                )
                _record(tag, x_cand, ev_c)
                history[-1]["solver"] = s_diag
                # Accept if strictly better feasibility OR both feasible with lower J_reg
                cand_j_reg = ev_c["J_joint"] + _reg_pen(x_cand)
                if not ev_c["all_ok"] and cand_j_reg < curr_j_reg:
                    if best_infeas_j is None or cand_j_reg < (best_infeas_j[1]["J_joint"] + _reg_pen(best_infeas_j[0])):
                        best_infeas_j = (x_cand, ev_c)
                if best_step is None:
                    best_step = (x_cand, ev_c)
                else:
                    bx, bev = best_step
                    b_j_reg = bev["J_joint"] + _reg_pen(bx)
                    if ev_c["all_ok"] and not bev["all_ok"]:
                        best_step = (x_cand, ev_c)
                    elif ev_c["all_ok"] and bev["all_ok"] and cand_j_reg < b_j_reg:
                        best_step = (x_cand, ev_c)
                    elif not ev_c["all_ok"] and not bev["all_ok"] and (ev_c["violation_score"], cand_j_reg) < (bev["violation_score"], b_j_reg):
                        best_step = (x_cand, ev_c)

            if best_step is None:
                print("  No non-trivial candidate step found; stopping.", flush=True)
                _write_checkpoint(f"iter{it}_no_step")
                break
            nx, nev = best_step
            nj_reg = nev["J_joint"] + _reg_pen(nx)
            improved = _is_step_improvement(
                curr_eval["all_ok"],
                float(curr_eval["violation_score"]),
                curr_j_reg,
                nev["all_ok"],
                float(nev["violation_score"]),
                nj_reg,
            )
            # Fractional step backtracking along best_step (if not improved) AND along the lowest-J_reg
            # slightly-infeasible step when feasible steps yield minimal or zero progress.
            bt_dirs: list[tuple[str, np.ndarray]] = []
            if not improved:
                bt_dirs.append(("bt", nx - x_curr))
            if best_infeas_j is not None and not np.allclose(best_infeas_j[0], nx):
                if (not improved) or (curr_j_reg - nj_reg < 0.25):
                    bt_dirs.append(("bt_inf", best_infeas_j[0] - x_curr))
            for bt_prefix, dx_bt in bt_dirs:
                for alpha in (0.5, 0.25, 0.125):
                    if np.linalg.norm((alpha * dx_bt) / sigma) <= 1e-4:
                        break
                    x_bt = np.clip(x_curr + alpha * dx_bt, lo, hi)
                    ev_bt = evaluate_joint_exact(
                        vector_to_override(param_keys, x_bt, base_ov),
                        tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                        tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                        mode=eval_mode, workers=args.workers, executor=executor,
                        frozen_peak_hr=frozen_peak_hr, fast_tiva_se=fast_tiva_se, fast_sevo_se=fast_sevo_se,
                        omit_lit_arm_ids=omit_lit_ids,
                    )
                    _record(f"it{it}_{bt_prefix}{alpha:g}", x_bt, ev_bt)
                    bt_j_reg = ev_bt["J_joint"] + _reg_pen(x_bt)
                    ref_ok = nev["all_ok"] if improved else curr_eval["all_ok"]
                    ref_viol = float(nev["violation_score"]) if improved else float(curr_eval["violation_score"])
                    ref_j = nj_reg if improved else curr_j_reg
                    if _is_step_improvement(
                        ref_ok, ref_viol, ref_j,
                        ev_bt["all_ok"], float(ev_bt["violation_score"]), bt_j_reg,
                    ):
                        nx, nev, nj_reg = x_bt, ev_bt, bt_j_reg
                        improved = True
                        break
            if not improved:
                print(f"  Iteration {it} did not improve upon current point (J_reg={curr_j_reg:.2f}); converged.", flush=True)
                _write_checkpoint(f"iter{it}_converged")
                break
            x_curr, curr_eval = nx, nev
            _write_checkpoint(f"iter{it}_accepted")

        # Choose winner (strictly feasible preferred) and ALWAYS run an independent fresh-SE final verification!
        win_x, win_cand_eval, _ = _select_fit_winner(best_feasible, best_any)
        win_ov = vector_to_override(param_keys, win_x, base_ov)
        print("\n--- Fresh-SE full maintenance verification (mode='final') on selected candidate ---", flush=True)
        final_eval = evaluate_joint_exact(
            win_ov, tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
            tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
            mode="final", workers=args.workers, executor=executor, frozen_peak_hr=frozen_peak_hr,
            fast_tiva_se=None, fast_sevo_se=None, omit_lit_arm_ids=omit_lit_ids,
        )
        _record("final_verify", win_x, final_eval)
        is_feasible = bool(final_eval["all_ok"])

        nl_holdout_out: dict[str, Any] | None = None
        if omit_fold is not None:
            fold_k, n_folds = omit_fold
            print(f"\n--- Exact nonlinear out-of-fold VitalDB evaluation (fold {fold_k}/{n_folds}) ---", flush=True)
            ho_tasks: list[tuple[str, Any, float, dict[str, Any], bool, bool]] = [
                ("tiva", item, 1.0, win_ov, int(item[0]["caseid"]) not in full_tiva_maint_ids, True)
                for item in ho_tiva_pool
            ] + [
                ("sevo", item, 1.0, win_ov, int(item[0]["caseid"]) not in full_sevo_maint_ids, False)
                for item in ho_sevo_pool
            ]
            ho_res = _run_tasks_persistent(executor, ho_tasks)
            oof_tiva_rows = [r for r in ho_res[: len(ho_tiva_pool)] if "exclusion" not in r]
            oof_sevo_all = ho_res[len(ho_tiva_pool) :]
            oof_sevo_rows = [r for r in oof_sevo_all if "exclusion" not in r]
            oof_sevo_excls = [r for r in oof_sevo_all if "exclusion" in r]
            oof_tm = extract_vitaldb_tiva_metrics({"rows": oof_tiva_rows})
            oof_sm = extract_vitaldb_sevo_metrics({"rows": oof_sevo_rows, "exclusions": oof_sevo_excls})
            full_sevo_ind_ids = {int(item[0]["caseid"]) for item in full_sevo_ind_pool}
            ho_tiva_ids = sorted(int(item[0]["caseid"]) for item in ho_tiva_pool)
            ho_sevo_ids = sorted(int(item[0]["caseid"]) for item in ho_sevo_pool)
            ho_sevo_ind_ids = sorted(int(item[0]["caseid"]) for item in ho_sevo_pool if int(item[0]["caseid"]) in full_sevo_ind_ids)
            ho_tiva_maint_ids = sorted(int(item[0]["caseid"]) for item in ho_tiva_pool if int(item[0]["caseid"]) in full_tiva_maint_ids)
            ho_sevo_maint_ids = sorted(int(item[0]["caseid"]) for item in ho_sevo_pool if int(item[0]["caseid"]) in full_sevo_maint_ids)
            ho_subjects = sorted(
                {str(item[0].get("subjectid") or item[0]["caseid"]) for item in ho_tiva_pool}
                | {str(item[0].get("subjectid") or item[0]["caseid"]) for item in ho_sevo_pool}
            )
            nl_holdout_out = {
                "type": "vitaldb_fold",
                "fold": fold_k,
                "n_folds": n_folds,
                "full_cohort_fingerprint": full_cohort_fp,
                "full_tiva_caseids": sorted(int(item[0]["caseid"]) for item in full_tiva_pool),
                "full_sevo_ind_caseids": sorted(full_sevo_ind_ids),
                "full_sevo_caseids": sorted(int(item[0]["caseid"]) for item in full_sevo_ext_pool),
                "ho_tiva_caseids": ho_tiva_ids,
                "ho_sevo_ind_caseids": ho_sevo_ind_ids,
                "ho_sevo_caseids": ho_sevo_ids,
                "ho_tiva_maint_caseids": ho_tiva_maint_ids,
                "ho_sevo_maint_caseids": ho_sevo_maint_ids,
                "ho_subjectids": ho_subjects,
                "oof_tiva_metrics": oof_tm,
                "oof_sevo_metrics": oof_sm,
                "oof_tiva_rows": oof_tiva_rows,
                "oof_sevo_rows": oof_sevo_rows,
                "oof_sevo_excls": oof_sevo_excls,
            }
            print(
                f"  NL-CV Fold {fold_k}/{n_folds} OOF: TIVA MAP={oof_tm['overall_map'][0]:+.2f} "
                f"(untr {oof_tm['untreated_map'][0]:+.2f}, maint {oof_tm['open_supine_maint_map'][0]:+.2f}), "
                f"Sevo MAP={oof_sm['induction_map'][0]:+.2f} (untr {oof_sm['untreated_induction_map'][0]:+.2f}, "
                f"maint {oof_sm['ext_maint_all_map'][0]:+.2f})",
                flush=True,
            )
        elif omit_lit_ids:
            ho_tiva_lit = {
                aid: r for aid, r in final_eval["tiva_res"]["lit_rows"].items() if aid in omit_lit_ids
            }
            ho_sevo_lit = {
                aid: r for aid, r in final_eval["sevo_res"]["lit_rows"].items() if aid in omit_lit_ids
            }
            nl_holdout_out = {
                "type": "literature_omission",
                **omit_lit_meta,
                "held_out_tiva_arms": ho_tiva_lit,
                "held_out_sevo_arms": ho_sevo_lit,
            }

        winner_jacobian_out: dict[str, Any] | None = None
        if not is_feasible:
            print(
                f"WARNING: Selected candidate is NOT strictly feasible on fresh full-maintenance verification "
                f"(violation_score={final_eval['violation_score']:.5f}); skipping final Jacobian and recording diagnostic output.",
                flush=True,
            )
        elif omit_fold is None and not omit_lit_ids:
            # Compute fresh exact Jacobian at the winning candidate whenever --final-jacobian is set,
            # we moved after the last Jacobian, or final_eval uses a different mode than last_jac.
            need_final_jac = (
                bool(args.final_jacobian)
                or last_jac is None
                or last_jac[3] is None
                or last_jac_x is None
                or eval_mode != "final"
                or float(np.linalg.norm((win_x - last_jac_x) / sigma)) > 1e-4
            )
            if need_final_jac:
                print(f"\n--- Computing fresh exact local Jacobian at winning candidate ({args.jac_mode}, mode='final', for CV/LOLO/LOSO) ---", flush=True)
                J_r_win, J_c_win, row_keys_win, prop_hr_jac_win = _compute_local_jacobian(
                    param_keys, win_x, final_eval, base_ov, lo, hi, sigma,
                    tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                    tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                    workers=args.workers, executor=executor, frozen_peak_hr=frozen_peak_hr,
                    jac_mode=args.jac_mode, eval_mode="final",
                )
            else:
                assert last_jac is not None
                J_r_win, J_c_win, row_keys_win, _last_hr = last_jac
                assert _last_hr is not None
                prop_hr_jac_win = _last_hr

            winner_jacobian_out = {
                "mode": "final",
                "constraint_names": _linear_constraint_names(has_maint=True),
                "row_keys": row_keys_win,
                "r_win": [round(float(final_eval["joint_residuals"][k]), 6) for k in row_keys_win],
                "J_r": [[round(float(val), 6) for val in row] for row in J_r_win],
                "c_win": [round(float(v), 6) for v in _extract_linear_constraints(final_eval)],
                "J_c": [[round(float(val), 6) for val in row] for row in J_c_win],
                "prop_hr_arms": list(prop_hr_jac_win["arm_ids"]),
                "prop_hr_err_win": [round(float(v), 6) for v in prop_hr_jac_win["err_win"]],
                "prop_hr_weights": [round(float(v), 6) for v in prop_hr_jac_win["weights"]],
                "J_prop_hr": [[round(float(val), 6) for val in row] for row in prop_hr_jac_win["J_hr"]],
            }

    win_params_map = {k: round(float(v), 6) for k, v in zip(param_keys, win_x, strict=True)}
    out_payload = {
        "generated": utc_date(),
        "status": "complete" if is_feasible else "infeasible",
        "feasible": is_feasible,
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "fingerprint": fp,
        "reference_file_sha256": ref_sha,
        "eval_mode": eval_mode,
        "param_keys": param_keys,
        "base_override": base_ov,
        "reg_lambda": args.reg_lambda,
        "frozen_peak_hr": frozen_peak_hr,
        "prior": {k: round(float(v), 6) for k, v in zip(param_keys, prior, strict=True)},
        "sigma": {k: round(float(v), 6) for k, v in zip(param_keys, sigma, strict=True)},
        "winner_params": win_params_map if is_feasible else None,
        "winner_override": win_ov if is_feasible else None,
        "best_infeasible_params": None if is_feasible else win_params_map,
        "best_infeasible_override": None if is_feasible else win_ov,
        "winner_quick": _compact_eval(win_cand_eval, _reg_pen(win_x)),
        "winner_final": _compact_eval(final_eval, _reg_pen(win_x)),
        "winner_final_tiva_checks": final_eval["tiva_checks"],
        "winner_final_sevo_checks": final_eval["sevo_checks"],
        "winner_jacobian": winner_jacobian_out,
        "nonlinear_cv_holdout": nl_holdout_out,
        "history": history,
    }
    write_json_atomic(out_path, out_payload)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\nWrote {out_path} (feasible={is_feasible}) in {out_payload['elapsed_min']:.1f} min", flush=True)
    if not is_feasible:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# 3. Local 5-Fold Patient-Grouped VitalDB Stability + LOLO/LOSO Refitting
# ---------------------------------------------------------------------------

def _patient_fold_id(case_row: dict[str, Any], n_folds: int = 5) -> int:
    subj = str(case_row.get("subjectid") or case_row["caseid"])
    digest = hashlib.sha256(subj.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % n_folds


def _solve_constrained_regularized_refit(
    x_win: np.ndarray,
    r_sub: np.ndarray,
    J_sub: np.ndarray,
    c_curr: np.ndarray,
    J_c: np.ndarray,
    prior: np.ndarray,
    sigma: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    reg_lambda: float,
    frozen_peak_hr: float,
    active_c_mask: np.ndarray | None = None,
    has_maint: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve constrained regularized Gauss-Newton refit with convergence and slack diagnostics."""
    return _solve_gn_subproblem(
        x_win,
        r_sub,
        J_sub,
        c_curr,
        J_c,
        prior,
        sigma,
        lo,
        hi,
        reg_lambda=reg_lambda,
        damping_mu=0.0,
        frozen_peak_hr=frozen_peak_hr,
        margin_scale=1.0,
        active_c_mask=active_c_mask,
        has_maint=has_maint,
    )


def _build_group_omission_system(
    group: str,
    row_keys: list[str],
    r_win: np.ndarray,
    J_r: np.ndarray,
    c_win: np.ndarray,
    J_c: np.ndarray,
    hr_arm_ids: list[str],
    hr_err_win: np.ndarray,
    hr_weights: np.ndarray,
    J_prop_hr: np.ndarray,
    row_to_group: dict[str, str],
    arm_to_group: dict[str, str],
    *,
    has_maint: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build zero-leakage LOLO/LOSO residual and constraint system omitting `group`."""
    keep = np.asarray([row_to_group.get(rk) != group for rk in row_keys], dtype=bool)
    drop = ~keep
    c_grp = c_win.copy()
    J_c_grp = J_c.copy()
    c_mask = np.ones(len(c_win), dtype=bool)

    # Drop individual TIVA and Sevo |z| constraints belonging to the omitted group
    tz_offset = _C_BASE_LEN + len(_SUBGROUP_KEYS) + len(_PERIOD_KEYS)
    for zi, arm_id in enumerate(_TRACKED_Z_ARMS):
        if arm_to_group.get(arm_id) == group:
            c_mask[tz_offset + zi] = False
    sz_offset = tz_offset + len(_TRACKED_Z_ARMS)
    for zi, arm_id in enumerate(_SEVO_Z_ARMS):
        if arm_to_group.get(arm_id) == group:
            c_mask[sz_offset + zi] = False

    # Recompute aggregate opioid-free propofol HR bias constraint & Jacobian from RETAINED arms only
    keep_hr = np.asarray([arm_to_group.get(aid) != group for aid in hr_arm_ids], dtype=bool)
    w_keep = hr_weights[keep_hr]
    w_sum = float(np.sum(w_keep))
    if w_sum > 0.0:
        c_grp[5] = float(np.dot(w_keep, hr_err_win[keep_hr]) / w_sum)
        J_c_grp[5, :] = (w_keep @ J_prop_hr[keep_hr, :]) / w_sum
    else:
        c_mask[5] = False

    return keep, drop, r_win[keep], J_r[keep], c_grp, J_c_grp, c_mask


def _build_training_fold_system(
    row_keys: list[str],
    r_win: np.ndarray,
    c_win: np.ndarray,
    tr_tm: dict[str, Any],
    tr_sm: dict[str, Any],
    *,
    has_maint: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Update VitalDB induction and maintenance residuals/constraints strictly from training-fold metrics."""
    vdb_row_indices = {rk: idx for idx, rk in enumerate(row_keys)}
    r_fold = r_win.copy()
    for pk, lbl in (
        ("1-2 min", "TIVA/vdb:1-2m"),
        ("2-5 min", "TIVA/vdb:2-5m"),
        ("5-10 min", "TIVA/vdb:5-10m"),
        ("from 10 min", "TIVA/vdb:>=10m"),
    ):
        if lbl in vdb_row_indices:
            val, se = _as_float(tr_tm["period_map"][pk][0]), _as_float(tr_tm["period_map"][pk][1])
            r_fold[vdb_row_indices[lbl]] = val / math.hypot(se, TAU_V)
    if "TIVA/vdb:hr_3-10m" in vdb_row_indices:
        hm, hse = _as_float(tr_tm["hr_3_10m_median"][0]), _as_float(tr_tm["hr_3_10m_median"][1])
        r_fold[vdb_row_indices["TIVA/vdb:hr_3-10m"]] = hm / math.hypot(hse, TAU_V)
    if "SEVO/vdb:sevo_ind" in vdb_row_indices:
        sm_v, sm_se = _as_float(tr_sm["induction_map"][0]), _as_float(tr_sm["induction_map"][1])
        r_fold[vdb_row_indices["SEVO/vdb:sevo_ind"]] = sm_v / math.hypot(sm_se, TAU_V)

    c_fold = c_win.copy()
    c_fold[0] = _as_float(tr_tm["overall_map"][0])
    c_fold[1] = _as_float(tr_tm["untreated_map"][0])
    c_fold[2] = _as_float(tr_tm["hr_3_10m_median"][0])
    c_fold[3] = _as_float(tr_tm["hr_3_10m_peak30s"][0])
    c_fold[4] = _as_float(tr_tm["hr_pre_intub"][0])
    c_fold[6] = _as_float(tr_sm["induction_map"][0])
    c_fold[7] = _as_float(tr_sm["untreated_induction_map"][0])
    c_fold[8] = _as_float(tr_sm["hr_pre_intub"][0])
    for si, sk in enumerate(_SUBGROUP_KEYS):
        if sk in tr_tm["subgroups"]:
            c_fold[_C_BASE_LEN + si] = _as_float(tr_tm["subgroups"][sk][0])
    for pi, pk in enumerate(_PERIOD_KEYS):
        c_fold[_C_BASE_LEN + len(_SUBGROUP_KEYS) + pi] = _as_float(tr_tm["period_map"][pk][0])

    if has_maint:
        om, ose = _as_float(tr_tm["open_supine_maint_map"][0]), _as_float(tr_tm["open_supine_maint_map"][1])
        rm, rse = _as_float(tr_tm["open_supine_surg_rise_err"][0]), _as_float(tr_tm["open_supine_surg_rise_err"][1])
        em, ese = _as_float(tr_sm["ext_maint_all_map"][0]), _as_float(tr_sm["ext_maint_all_map"][1])
        if "TIVA/vdb:maint_open" in vdb_row_indices:
            r_fold[vdb_row_indices["TIVA/vdb:maint_open"]] = om / math.hypot(ose, TAU_V)
        if "TIVA/vdb:surg_rise" in vdb_row_indices:
            r_fold[vdb_row_indices["TIVA/vdb:surg_rise"]] = rm / math.hypot(rse, TAU_V)
        if "SEVO/vdb:sevo_ext_maint" in vdb_row_indices:
            r_fold[vdb_row_indices["SEVO/vdb:sevo_ext_maint"]] = em / math.hypot(ese, TAU_V)
        c_fold[-3] = om
        c_fold[-2] = rm
        c_fold[-1] = em

    return r_fold, c_fold


def _validate_cv_fit_artifact(
    fit_data: dict[str, Any],
    *,
    expected_fingerprint: str | None,
    refresh_at_defaults: bool,
) -> str:
    """Validate fit artifact feasibility, fingerprint, and Jacobian presence before CV; return eval mode."""
    if not refresh_at_defaults:
        if fit_data.get("feasible") is False or fit_data.get("winner_params") is None:
            raise ValueError(
                f"fit_json does not contain a feasible fit winner (feasible={fit_data.get('feasible')!r})"
            )
        jac_info = fit_data.get("winner_jacobian")
        if not isinstance(jac_info, dict):
            raise ValueError("fit_json lacks a valid winner_jacobian; re-run fit or pass --refresh-at-defaults")
        saved_fp = fit_data.get("fingerprint")
        if expected_fingerprint is not None and saved_fp != expected_fingerprint:
            raise ValueError(
                f"fit_json fingerprint mismatch ({saved_fp!r} != {expected_fingerprint!r}); "
                "pass --refresh-at-defaults to regenerate derivatives at current defaults"
            )
        fit_mode = str(jac_info.get("mode") or fit_data.get("eval_mode") or "final")
    else:
        jac_raw = fit_data.get("winner_jacobian")
        jac_mode = jac_raw.get("mode") if isinstance(jac_raw, dict) else None
        fit_mode = str(jac_mode or fit_data.get("eval_mode") or "final")
    if fit_mode not in ("quick", "final"):
        raise ValueError(f"Unsupported fit mode {fit_mode!r}")
    return fit_mode


def _summarize_group_refits(
    folds: list[dict[str, Any]],
    infl_shifts: list[np.ndarray],
    x_win: np.ndarray,
    x_full_refit: np.ndarray,
    param_keys: list[str],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate converged feasible group refits from failures before computing dispersion or rankings."""
    valid_folds: list[dict[str, Any]] = []
    valid_shifts: list[np.ndarray] = []
    failed_folds: list[dict[str, Any]] = []
    for f, sh in zip(folds, infl_shifts, strict=True):
        if bool(f.get("converged_feasible")):
            valid_folds.append(f)
            valid_shifts.append(sh)
        else:
            failed_folds.append(f)
    if len(valid_folds) != len(folds) or not valid_shifts:
        return None, valid_folds, failed_folds
    shifts_mat = np.vstack(valid_shifts)
    ddof = 1 if len(valid_shifts) > 1 else 0
    param_disp = {
        k: {
            "frozen": round(float(x_win[i]), 6),
            "full_refit": round(float(x_full_refit[i]), 6),
            "min": round(float(np.min(x_full_refit[i] + shifts_mat[:, i])), 6),
            "max": round(float(np.max(x_full_refit[i] + shifts_mat[:, i])), 6),
            "sd": round(float(np.std(shifts_mat[:, i], ddof=ddof)), 6),
            "max_abs_shift_vs_full_refit": round(float(np.max(np.abs(shifts_mat[:, i]))), 6),
        }
        for i, k in enumerate(param_keys)
    }
    return param_disp, valid_folds, failed_folds


def run_cv_cli(args: argparse.Namespace) -> None:
    """Run zero-leakage LOLO/LOSO influence refitting and patient-grouped local 5-fold VitalDB stability."""
    t_start = time.perf_counter()
    refresh = bool(getattr(args, "refresh_at_defaults", False))
    if args.fit_json is None and not refresh:
        raise ValueError("Provide --fit-json or pass --refresh-at-defaults")
    fit_data: dict[str, Any] | None = (
        json.loads(args.fit_json.read_text(encoding="utf-8")) if args.fit_json is not None else None
    )
    if fit_data is not None:
        param_keys: list[str] = list(fit_data["param_keys"])
        base_ov: dict[str, Any] = dict(fit_data.get("base_override") or {})
        reg_lambda = float(fit_data["reg_lambda"])
        prior_map = fit_data.get("prior") or {}
        sigma_map = fit_data.get("sigma") or {}
    else:
        param_keys = (
            [p.strip() for p in args.params.split(",") if p.strip()]
            if getattr(args, "params", None)
            else list(DEFAULT_ACTIVE_PARAMS)
        )
        base_ov = {}
        reg_lambda = float(getattr(args, "reg_lambda", 0.5))
        prior_map = {}
        sigma_map = {}
    prior_def, sigma_def, lo, hi = get_prior_and_bounds(param_keys)
    prior = np.asarray([float(prior_map.get(k, prior_def[i])) for i, k in enumerate(param_keys)], dtype=float)
    sigma = np.asarray([float(sigma_map.get(k, sigma_def[i])) for i, k in enumerate(param_keys)], dtype=float)
    tiva_pool, sevo_ind_pool, sevo_ext_pool, tiva_maint_pool, sevo_maint_pool = _load_retained_pools()
    tiva_maint_ids = {int(item[0]["caseid"]) for item in tiva_maint_pool}
    sevo_maint_ids = {int(item[0]["caseid"]) for item in sevo_maint_pool}
    ref_path = getattr(args, "reference_json", CALIBRATION_REFERENCE_JSON)
    require_frozen = not bool(getattr(args, "allow_historical_reference", False))
    if require_frozen:
        ref_info = verify_production_reference(
            ref_path,
            tiva_ids={int(item[0]["caseid"]) for item in tiva_pool},
            tiva_maint_ids=tiva_maint_ids,
            sevo_ind_ids={int(item[0]["caseid"]) for item in sevo_ind_pool},
            sevo_ext_ids={int(item[0]["caseid"]) for item in sevo_ext_pool},
            sevo_maint_ids=sevo_maint_ids,
            check_source_fingerprint=False,
        )
    else:
        ref_info = load_calibration_reference(ref_path, require_frozen=False)
    ref_sha = ref_info.get("reference_file_sha256")
    frozen_peak_hr = float(ref_info["active_tiva_peak_30s_hr_bias"])
    if fit_data is not None:
        if fit_data.get("reference_file_sha256") is not None and ref_sha is not None and fit_data.get("reference_file_sha256") != ref_sha:
            raise ValueError(
                f"Fit JSON reference_file_sha256={fit_data.get('reference_file_sha256')!r} != {ref_path.name} {ref_sha!r}"
            )
        if fit_data.get("frozen_peak_hr") is not None and abs(float(fit_data["frozen_peak_hr"]) - frozen_peak_hr) > 1e-6:
            raise ValueError(
                f"Fit JSON frozen_peak_hr={fit_data['frozen_peak_hr']!r} != {ref_path.name} {frozen_peak_hr!r}"
            )
    current_fp = compute_sensitivity_fingerprint(
        base_ov or None, tiva_pool, sevo_ext_pool,
        sevo_ind_pool=sevo_ind_pool, tiva_maint_pool=tiva_maint_pool, sevo_maint_pool=sevo_maint_pool,
        frozen_peak_hr=frozen_peak_hr, reference_json=ref_path, require_frozen=require_frozen,
    )
    if fit_data is not None:
        fit_mode = _validate_cv_fit_artifact(
            fit_data, expected_fingerprint=current_fp, refresh_at_defaults=refresh,
        )
    else:
        fit_mode = str(getattr(args, "eval_mode", "final"))
    has_maint_c = fit_mode == "final"

    if refresh:
        print(f"Refreshing exact residuals and full local Jacobian ({fit_mode}) at shipped defaults...", flush=True)
        base_ov = {}
        win_ov: dict[str, Any] = {}
        x_win = np.asarray([get_param_scalar(k, None) for k in param_keys], dtype=float)
        fp_defaults = compute_sensitivity_fingerprint(
            None, tiva_pool, sevo_ext_pool,
            sevo_ind_pool=sevo_ind_pool, tiva_maint_pool=tiva_maint_pool, sevo_maint_pool=sevo_maint_pool,
            frozen_peak_hr=frozen_peak_hr, reference_json=ref_path, require_frozen=require_frozen,
        )
        with ProcessPoolExecutor(max_workers=args.workers) as ex_ref:
            win_ev = evaluate_joint_exact(
                win_ov, tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                mode=fit_mode, workers=args.workers, executor=ex_ref, frozen_peak_hr=frozen_peak_hr,
            )
            if not win_ev["all_ok"]:
                raise RuntimeError(
                    f"Shipped defaults failed guardrail verification (violation_score={win_ev['violation_score']:.5f}); "
                    "aborting CV refresh."
                )
            J_r, J_c, row_keys, prop_hr_jac = _compute_local_jacobian(
                param_keys, x_win, win_ev, base_ov, lo, hi, sigma,
                tiva_pool=tiva_pool, sevo_ind_pool=sevo_ind_pool, sevo_ext_pool=sevo_ext_pool,
                tiva_maint_ids=tiva_maint_ids, sevo_maint_ids=sevo_maint_ids,
                workers=args.workers, executor=ex_ref, frozen_peak_hr=frozen_peak_hr,
                jac_mode=str(getattr(args, "jac_mode", "central")), eval_mode=fit_mode,
            )
        r_win = np.asarray([float(win_ev["joint_residuals"][k]) for k in row_keys], dtype=float)
        c_win = _extract_linear_constraints(win_ev)
        hr_arm_ids = list(prop_hr_jac["arm_ids"])
        hr_err_win = np.asarray(prop_hr_jac["err_win"], dtype=float)
        hr_weights = np.asarray(prop_hr_jac["weights"], dtype=float)
        J_prop_hr = np.asarray(prop_hr_jac["J_hr"], dtype=float)
        J_scaled = J_r * sigma[None, :]
        s_vals = np.linalg.svd(J_scaled, compute_uv=False)
        kappa_win = float(s_vals[0] / s_vals[-1]) if len(s_vals) >= 2 and s_vals[-1] > 1e-12 else float("inf")
        print(f"  Shipped defaults ({fit_mode}) J={win_ev['J_joint']:.2f}, scaled kappa={kappa_win:.2f}, all_ok={win_ev['all_ok']}", flush=True)
        save_refreshed = getattr(args, "save_refreshed_fit", None)
        if save_refreshed is not None:
            write_json_atomic(
                save_refreshed,
                {
                    "generated": utc_date(),
                    "source_fit_json": str(args.fit_json) if args.fit_json is not None else None,
                    "fingerprint": fp_defaults,
                    "reference_file_sha256": ref_sha,
                    "feasible": bool(win_ev["all_ok"]),
                    "eval_mode": fit_mode,
                    "param_keys": param_keys,
                    "reg_lambda": reg_lambda,
                    "frozen_peak_hr": frozen_peak_hr,
                    "prior": {k: round(float(v), 6) for k, v in zip(param_keys, prior, strict=True)},
                    "sigma": {k: round(float(v), 6) for k, v in zip(param_keys, sigma, strict=True)},
                    "winner_params": {k: round(float(v), 6) for k, v in zip(param_keys, x_win, strict=True)},
                    "winner_override": win_ov,
                    "scaled_kappa": round(kappa_win, 2),
                    "winner_eval": _compact_eval(win_ev, float(reg_lambda * np.sum(((x_win - prior) / sigma) ** 2))),
                    "winner_jacobian": {
                        "mode": fit_mode,
                        "constraint_names": _linear_constraint_names(has_maint=has_maint_c),
                        "row_keys": row_keys,
                        "r_win": [round(float(v), 6) for v in r_win],
                        "J_r": [[round(float(val), 6) for val in row] for row in J_r],
                        "c_win": [round(float(v), 6) for v in c_win],
                        "J_c": [[round(float(val), 6) for val in row] for row in J_c],
                        "prop_hr_arms": hr_arm_ids,
                        "prop_hr_err_win": [round(float(v), 6) for v in hr_err_win],
                        "prop_hr_weights": [round(float(v), 6) for v in hr_weights],
                        "J_prop_hr": [[round(float(val), 6) for val in row] for row in J_prop_hr],
                    },
                },
            )
    else:
        assert fit_data is not None
        win_ov = dict(fit_data["winner_override"])
        x_win = np.asarray([float(fit_data["winner_params"][k]) for k in param_keys], dtype=float)
        jac_info = fit_data["winner_jacobian"]
        _validate_jacobian_schema(jac_info, has_maint=has_maint_c)
        row_keys = list(jac_info["row_keys"])
        r_win = np.asarray(jac_info["r_win"], dtype=float)
        J_r = np.asarray(jac_info["J_r"], dtype=float)
        if "J_prop_hr" not in jac_info:
            raise ValueError("fit_json lacks J_prop_hr; re-run fit or pass --refresh-at-defaults")
        c_win = np.asarray(jac_info["c_win"], dtype=float)
        J_c = np.asarray(jac_info["J_c"], dtype=float)
        hr_arm_ids = list(jac_info["prop_hr_arms"])
        hr_err_win = np.asarray(jac_info["prop_hr_err_win"], dtype=float)
        hr_weights = np.asarray(jac_info["prop_hr_weights"], dtype=float)
        J_prop_hr = np.asarray(jac_info["J_prop_hr"], dtype=float)
    # Full-data no-deletion constrained refit baseline (separates true leave-one-out influence from solver drift)
    x_full_refit, full_refit_diag = _solve_constrained_regularized_refit(
        x_win, r_win, J_r, c_win, J_c, prior, sigma, lo, hi, reg_lambda, frozen_peak_hr,
        has_maint=has_maint_c,
    )
    full_refit_ok = bool(full_refit_diag["success"] and full_refit_diag["slack"] <= 1e-3)
    full_refit_shift_vs_frozen = float(np.linalg.norm((x_full_refit - x_win) / sigma))
    print(
        f"No-deletion constrained refit (has_maint={has_maint_c}): success={full_refit_diag['success']}, "
        f"slack={full_refit_diag['slack']:.5f}, shift_vs_frozen={full_refit_shift_vs_frozen:.4f}sig",
        flush=True,
    )
    if not full_refit_ok:
        raise RuntimeError(
            f"Full-data no-deletion reference refit failed to converge feasibly: {full_refit_diag}"
        )

    # Map every literature residual row to its study and harmonized laboratory cluster
    lit_base = evaluate_anasim_literature(hemo_overrides=win_ov or None, workers=args.workers, include_sevo=True)
    row_to_study: dict[str, str] = {}
    row_to_cluster: dict[str, str] = {}
    arm_to_study: dict[str, str] = {}
    arm_to_cluster: dict[str, str] = {}
    for r in lit_base["tiva_rows"]:
        rk = f"TIVA/lit:{r['arm_id']}"
        row_to_study[rk] = str(r["study"])
        row_to_cluster[rk] = str(r["cluster"])
        arm_to_study[str(r["arm_id"])] = str(r["study"])
        arm_to_cluster[str(r["arm_id"])] = str(r["cluster"])
    for r in lit_base["sevo_rows"]:
        rk = f"SEVO/lit:{r['arm_id']}"
        row_to_study[rk] = str(r["study"])
        row_to_cluster[rk] = str(r["cluster"])
        arm_to_study[str(r["arm_id"])] = str(r["study"])
        arm_to_cluster[str(r["arm_id"])] = str(r["cluster"])

    # 1. Zero-leakage CONSTRAINED LOSO (34 studies) & LOLO (harmonized labs) refits
    def _group_refits(row_to_group: dict[str, str], arm_to_group: dict[str, str], label: str) -> dict[str, Any]:
        groups = sorted(set(row_to_group.values()))
        folds: list[dict[str, Any]] = []
        infl_shifts: list[np.ndarray] = []

        for grp in groups:
            _, drop, r_keep, J_keep, c_grp, J_c_grp, c_mask = _build_group_omission_system(
                grp,
                row_keys,
                r_win,
                J_r,
                c_win,
                J_c,
                hr_arm_ids,
                hr_err_win,
                hr_weights,
                J_prop_hr,
                row_to_group,
                arm_to_group,
                has_maint=has_maint_c,
            )

            x_refit, diag_g = _solve_constrained_regularized_refit(
                x_win, r_keep, J_keep, c_grp, J_c_grp, prior, sigma, lo, hi, reg_lambda, frozen_peak_hr,
                active_c_mask=c_mask, has_maint=has_maint_c,
            )
            dx_vs_win = x_refit - x_win
            dx_infl = x_refit - x_full_refit
            infl_shifts.append(dx_infl)
            oof_pred_r = r_win[drop] + J_r[drop] @ dx_vs_win
            conv_ok = bool(diag_g["success"] and diag_g["slack"] <= 1e-3)
            folds.append({
                "group": grp,
                "n_dropped_rows": int(np.sum(drop)),
                "retained_prop_hr_bias_at_win": round(float(c_grp[5]), 3),
                "converged_feasible": conv_ok,
                "solver_success": diag_g["success"],
                "solver_slack": diag_g["slack"],
                "max_lin_violation": diag_g["max_lin_violation"],
                "l2_sigma_shift_vs_full_refit": round(float(np.linalg.norm(dx_infl / sigma)), 4),
                "l2_sigma_shift_vs_frozen": round(float(np.linalg.norm(dx_vs_win / sigma)), 4),
                "max_rel_param_shift_vs_full_refit": round(
                    float(np.max(np.abs(dx_infl / np.maximum(np.abs(x_full_refit), sigma * 0.2)))), 4
                ),
                "in_sample_j_dropped": round(float(np.dot(r_win[drop], r_win[drop])), 3),
                "oof_lin_j_dropped": round(float(np.dot(oof_pred_r, oof_pred_r)), 3),
                "params": {k: round(float(v), 6) for k, v in zip(param_keys, x_refit, strict=True)},
            })
        param_disp, valid_folds, failed_folds = _summarize_group_refits(
            folds, infl_shifts, x_win, x_full_refit, param_keys,
        )
        all_ok_grp = len(failed_folds) == 0
        max_infl_str = (
            f"{max(f['l2_sigma_shift_vs_full_refit'] for f in valid_folds):.3f}sig"
            if valid_folds
            else "n/a"
        )
        oof_sum_str = (
            f"{sum(f['oof_lin_j_dropped'] for f in valid_folds):.2f} vs "
            f"in-sample {sum(f['in_sample_j_dropped'] for f in valid_folds):.2f}"
            if all_ok_grp
            else "invalid (failed folds excluded)"
        )
        print(
            f"{label}: {len(groups)} folds ({len(valid_folds)}/{len(groups)} converged feasible), "
            f"max L2 influence shift (vs full refit) = {max_infl_str}, "
            f"OOF linear J sum = {oof_sum_str}",
            flush=True,
        )
        return {
            "n_folds": len(groups),
            "n_converged_feasible": len(valid_folds),
            "all_converged_feasible": all_ok_grp,
            "full_refit_baseline": {
                "params": {k: round(float(v), 6) for k, v in zip(param_keys, x_full_refit, strict=True)},
                "l2_sigma_shift_vs_frozen": round(full_refit_shift_vs_frozen, 4),
                "solver": full_refit_diag,
            },
            "param_dispersion": param_disp,
            "failed_groups": failed_folds,
            "folds": valid_folds,
        }

    loso = _group_refits(row_to_study, arm_to_study, "LOSO (34 studies)")
    lolo = _group_refits(row_to_cluster, arm_to_cluster, "LOLO (harmonized labs)")

    # Exact simulator verification on the top-5 highest-influence CONVERGED LOLO clusters (ranked vs full refit!)
    top_lolo = sorted(lolo["folds"], key=lambda f: -f["l2_sigma_shift_vs_full_refit"])[:5]

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        top_lolo_exact: list[dict[str, Any]] = []
        for f in top_lolo:
            x_f = np.asarray([float(f["params"][k]) for k in param_keys], dtype=float)
            ov_f = vector_to_override(param_keys, x_f, base_ov)
            lit_f = evaluate_anasim_literature(hemo_overrides=ov_f, workers=args.workers, include_sevo=True, executor=executor)
            dropped_z = []
            for r in lit_f["tiva_rows"]:
                if r["cluster"] == f["group"]:
                    dropped_z.append((r["arm_id"], float(r["z_tau3"]), float(r["weight"])))
            for r in lit_f["sevo_rows"]:
                if r["cluster"] == f["group"]:
                    dropped_z.append((r["arm_id"], float(r["z_tau3"]), float(r["weight"])))
            exact_oof_j = sum(w * (z**2) for _, z, w in dropped_z)
            top_lolo_exact.append({
                "cluster": f["group"],
                "l2_sigma_shift_vs_full_refit": f["l2_sigma_shift_vs_full_refit"],
                "in_sample_j_dropped": f["in_sample_j_dropped"],
                "oof_lin_j_dropped": f["oof_lin_j_dropped"],
                "oof_exact_j_dropped": round(exact_oof_j, 3),
                "max_abs_z_dropped": round(max(abs(z) for _, z, _ in dropped_z), 3),
            })
            print(
                f"  Exact top-LOLO [{f['group']}]: infl={f['l2_sigma_shift_vs_full_refit']:.3f}sig, "
                f"in={f['in_sample_j_dropped']:.2f}, oof_lin={f['oof_lin_j_dropped']:.2f}, "
                f"oof_exact={exact_oof_j:.2f}, max|z|={top_lolo_exact[-1]['max_abs_z_dropped']:.2f}",
                flush=True,
            )

        # 2. Local 5-fold patient-grouped VitalDB stability check (linearized refit with exact out-of-fold replay)
        # When has_maint_c=True, include full open-supine TIVA maintenance and extended sevoflurane maintenance
        # so neither training residuals/constraints nor held-out evaluations leak across patient folds.
        sevo_active_pool = sevo_ext_pool if has_maint_c else sevo_ind_pool
        tiva_by_fold: dict[int, list[Any]] = {k: [] for k in range(5)}
        sevo_by_fold: dict[int, list[Any]] = {k: [] for k in range(5)}
        for item in tiva_pool:
            tiva_by_fold[_patient_fold_id(item[0], 5)].append(item)
        for item in sevo_active_pool:
            sevo_by_fold[_patient_fold_id(item[0], 5)].append(item)

        def _tiva_task(item: Any, ov: dict[str, Any]) -> tuple[str, Any, float, dict[str, Any], bool, bool]:
            ind_only = (not has_maint_c) or (int(item[0]["caseid"]) not in tiva_maint_ids)
            return ("tiva", item, 1.0, ov, ind_only, has_maint_c)

        def _sevo_task(item: Any, ov: dict[str, Any]) -> tuple[str, Any, float, dict[str, Any], bool, bool]:
            ind_only = (not has_maint_c) or (int(item[0]["caseid"]) not in sevo_maint_ids)
            return ("sevo", item, 1.0, ov, ind_only, False)

        # Replay winner once to get per-case residuals for exact fold-specific training VitalDB means/SEs
        win_tiva_tasks = [_tiva_task(item, win_ov) for item in tiva_pool]
        win_sevo_tasks = [_sevo_task(item, win_ov) for item in sevo_active_pool]
        all_win_res = _run_tasks_persistent(executor, win_tiva_tasks + win_sevo_tasks)
        win_tiva_rows = [r for r in all_win_res[: len(tiva_pool)] if "exclusion" not in r]
        win_sevo_all = all_win_res[len(tiva_pool) :]
        win_sevo_rows = [r for r in win_sevo_all if "exclusion" not in r]
        win_sevo_excls = [r for r in win_sevo_all if "exclusion" in r]
        tiva_fold_of_cid = {int(item[0]["caseid"]): _patient_fold_id(item[0], 5) for item in tiva_pool}
        sevo_fold_of_cid = {int(item[0]["caseid"]): _patient_fold_id(item[0], 5) for item in sevo_active_pool}

        cv_folds: list[dict[str, Any]] = []
        oof_tiva_rows: list[dict[str, Any]] = []
        oof_sevo_rows: list[dict[str, Any]] = []
        oof_sevo_excls: list[dict[str, Any]] = []

        for fold_k in range(5):
            # Recompute training-fold VitalDB induction AND maintenance residuals/constraints strictly from fold != k
            tr_tiva = [r for r in win_tiva_rows if tiva_fold_of_cid[int(r["caseid"])] != fold_k]
            tr_sevo_rows = [r for r in win_sevo_rows if sevo_fold_of_cid[int(r["caseid"])] != fold_k]
            tr_sevo_excls = [r for r in win_sevo_excls if sevo_fold_of_cid[int(r["caseid"])] != fold_k]
            tr_tm = extract_vitaldb_tiva_metrics({"rows": tr_tiva})
            tr_sm = extract_vitaldb_sevo_metrics({"rows": tr_sevo_rows, "exclusions": tr_sevo_excls})

            r_fold, c_fold = _build_training_fold_system(
                row_keys, r_win, c_win, tr_tm, tr_sm, has_maint=has_maint_c,
            )

            # Local linearized-Jacobian constrained refit on training folds + literature
            x_fold, diag_f = _solve_constrained_regularized_refit(
                x_win, r_fold, J_r, c_fold, J_c, prior, sigma, lo, hi, reg_lambda, frozen_peak_hr,
                has_maint=has_maint_c,
            )
            fold_conv_ok = bool(diag_f["success"] and diag_f["slack"] <= 1e-3)
            ov_fold = vector_to_override(param_keys, x_fold, base_ov)
            ho_tiva_pool = tiva_by_fold[fold_k]
            ho_sevo_pool = sevo_by_fold[fold_k]
            ho_tasks = (
                [_tiva_task(item, ov_fold) for item in ho_tiva_pool]
                + [_sevo_task(item, ov_fold) for item in ho_sevo_pool]
            )
            ho_res = _run_tasks_persistent(executor, ho_tasks)
            ho_tiva = [r for r in ho_res[: len(ho_tiva_pool)] if "exclusion" not in r]
            ho_sevo_all = ho_res[len(ho_tiva_pool) :]
            ho_sevo = [r for r in ho_sevo_all if "exclusion" not in r]
            ho_sevo_ex = [r for r in ho_sevo_all if "exclusion" in r]
            if fold_conv_ok:
                oof_tiva_rows.extend(ho_tiva)
                oof_sevo_rows.extend(ho_sevo)
                oof_sevo_excls.extend(ho_sevo_ex)
            ho_tm = extract_vitaldb_tiva_metrics({"rows": ho_tiva})
            ho_sm = extract_vitaldb_sevo_metrics({"rows": ho_sevo, "exclusions": ho_sevo_ex})
            l2_sh_full = float(np.linalg.norm((x_fold - x_full_refit) / sigma))
            l2_sh_win = float(np.linalg.norm((x_fold - x_win) / sigma))
            fold_entry: dict[str, Any] = {
                "fold": fold_k,
                "n_tiva_val": len(ho_tiva),
                "n_sevo_val": len(ho_sevo),
                "n_tiva_maint_val": int(ho_tm["open_supine_n"]),
                "n_sevo_maint_val": int(ho_sm["ext_maint_n"]),
                "converged_feasible": fold_conv_ok,
                "solver_success": diag_f["success"],
                "solver_slack": diag_f["slack"],
                "max_lin_violation": diag_f["max_lin_violation"],
                "l2_sigma_shift_vs_full_refit": round(l2_sh_full, 4),
                "l2_sigma_shift_vs_frozen": round(l2_sh_win, 4),
                "oof_tiva_overall_map": round(float(ho_tm["overall_map"][0]), 3),
                "oof_tiva_untreated_map": round(float(ho_tm["untreated_map"][0]), 3),
                "oof_tiva_hr_3_10m": round(float(ho_tm["hr_3_10m_median"][0]), 3),
                "oof_sevo_ind_map": round(float(ho_sm["induction_map"][0]), 3),
                "oof_sevo_untreated_map": round(float(ho_sm["untreated_induction_map"][0]), 3),
                "params": {k: round(float(v), 6) for k, v in zip(param_keys, x_fold, strict=True)},
            }
            maint_log = ""
            if has_maint_c:
                fold_entry["oof_tiva_maint_map"] = round(_as_float(ho_tm["open_supine_maint_map"][0]), 3)
                fold_entry["oof_tiva_surg_rise"] = round(_as_float(ho_tm["open_supine_surg_rise_err"][0]), 3)
                fold_entry["oof_sevo_ext_maint"] = round(_as_float(ho_sm["ext_maint_all_map"][0]), 3)
                maint_log = (
                    f", maint T={fold_entry['oof_tiva_maint_map']:+.2f}(n={fold_entry['n_tiva_maint_val']})/"
                    f"sR={fold_entry['oof_tiva_surg_rise']:+.2f}/"
                    f"S={fold_entry['oof_sevo_ext_maint']:+.2f}(n={fold_entry['n_sevo_maint_val']})"
                )
            cv_folds.append(fold_entry)
            print(
                f"  VitalDB 5-fold [{fold_k+1}/5]: shift={l2_sh_full:.3f}sig (vs full), "
                f"ok={fold_conv_ok}, "
                f"OOF TIVA MAP={ho_tm['overall_map'][0]:+.2f} (untr {ho_tm['untreated_map'][0]:+.2f}), "
                f"HR={ho_tm['hr_3_10m_median'][0]:+.2f}, Sevo={ho_sm['induction_map'][0]:+.2f} (untr {ho_sm['untreated_induction_map'][0]:+.2f}){maint_log}",
                flush=True,
            )

        all_cv_converged = all(f["converged_feasible"] for f in cv_folds)
        pooled_win_tm = extract_vitaldb_tiva_metrics({"rows": win_tiva_rows})
        pooled_win_sm = extract_vitaldb_sevo_metrics({"rows": win_sevo_rows, "exclusions": win_sevo_excls})
        pooled_oof_tm = extract_vitaldb_tiva_metrics({"rows": oof_tiva_rows}) if all_cv_converged else None
        pooled_oof_sm = extract_vitaldb_sevo_metrics({"rows": oof_sevo_rows, "exclusions": oof_sevo_excls}) if all_cv_converged else None

    valid_cv_folds = [f for f in cv_folds if f["converged_feasible"]]
    failed_cv_folds = [f for f in cv_folds if not f["converged_feasible"]]
    worst_tiva_untr: float | None = None
    worst_sevo_untr: float | None = None
    if all_cv_converged:
        _wt: float = max((float(f["oof_tiva_untreated_map"]) for f in valid_cv_folds), key=abs)
        _ws: float = max((float(f["oof_sevo_untreated_map"]) for f in valid_cv_folds), key=abs)
        worst_tiva_untr = round(_wt, 3)
        worst_sevo_untr = round(_ws, 3)

    pooled_oof_tiva_out: dict[str, Any] | None = (
        {
            "overall_map": [round(float(x), 3) for x in pooled_oof_tm["overall_map"]],
            "untreated_map": [round(float(x), 3) for x in pooled_oof_tm["untreated_map"]],
            "hr_3_10m_median": [round(float(x), 3) for x in pooled_oof_tm["hr_3_10m_median"]],
            "hr_3_10m_peak30s": [round(float(x), 3) for x in pooled_oof_tm["hr_3_10m_peak30s"]],
            "hr_pre_intub": [round(float(x), 3) for x in pooled_oof_tm["hr_pre_intub"]],
            "J_TIVA_vitaldb": round(float(pooled_oof_tm["J_TIVA_vitaldb"]), 3),
        }
        if pooled_oof_tm is not None
        else None
    )
    pooled_in_tiva_out: dict[str, Any] = {
        "overall_map": [round(float(x), 3) for x in pooled_win_tm["overall_map"]],
        "untreated_map": [round(float(x), 3) for x in pooled_win_tm["untreated_map"]],
        "hr_3_10m_median": [round(float(x), 3) for x in pooled_win_tm["hr_3_10m_median"]],
        "J_TIVA_vitaldb": round(float(pooled_win_tm["J_TIVA_vitaldb"]), 3),
    }
    pooled_oof_sevo_out: dict[str, Any] | None = (
        {
            "induction_map": [round(float(x), 3) for x in pooled_oof_sm["induction_map"]],
            "untreated_induction_map": [round(float(x), 3) for x in pooled_oof_sm["untreated_induction_map"]],
            "hr_pre_intub": [round(float(x), 3) for x in pooled_oof_sm["hr_pre_intub"]],
        }
        if pooled_oof_sm is not None
        else None
    )
    pooled_in_sevo_out: dict[str, Any] = {
        "induction_map": [round(float(x), 3) for x in pooled_win_sm["induction_map"]],
        "untreated_induction_map": [round(float(x), 3) for x in pooled_win_sm["untreated_induction_map"]],
    }
    if has_maint_c:
        pooled_in_tiva_out["open_supine_maint_map"] = [round(_as_float(x), 3) for x in pooled_win_tm["open_supine_maint_map"]]
        pooled_in_tiva_out["open_supine_surg_rise_err"] = [round(_as_float(x), 3) for x in pooled_win_tm["open_supine_surg_rise_err"]]
        pooled_in_sevo_out["ext_maint_all_map"] = [round(_as_float(x), 3) for x in pooled_win_sm["ext_maint_all_map"]]
        if pooled_oof_tiva_out is not None and pooled_oof_tm is not None:
            pooled_oof_tiva_out["open_supine_maint_map"] = [round(_as_float(x), 3) for x in pooled_oof_tm["open_supine_maint_map"]]
            pooled_oof_tiva_out["open_supine_surg_rise_err"] = [round(_as_float(x), 3) for x in pooled_oof_tm["open_supine_surg_rise_err"]]
        if pooled_oof_sevo_out is not None and pooled_oof_sm is not None:
            pooled_oof_sevo_out["ext_maint_all_map"] = [round(_as_float(x), 3) for x in pooled_oof_sm["ext_maint_all_map"]]

    out_payload = {
        "generated": utc_date(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "fit_json": str(args.fit_json) if args.fit_json is not None else None,
        "param_keys": param_keys,
        "vitaldb_5fold_local_stability": {
            "method": (
                "patient_grouped_local_stability_with_exact_oof_full_replay"
                if has_maint_c
                else "patient_grouped_local_stability_with_exact_oof_induction_replay"
            ),
            "includes_maintenance": has_maint_c,
            "note": (
                "Patient-grouped local stability analysis using the full-data local Jacobian around the fitted model "
                "with training-fold VitalDB "
                + ("induction and maintenance " if has_maint_c else "induction ")
                + "residuals and constraints; assesses local parameter stability on held-out patients, "
                "not independent end-to-end refitting from scratch."
            ),
            "all_folds_converged_feasible": all_cv_converged,
            "pooled_oof_valid": all_cv_converged,
            "n_tiva_oof": len(oof_tiva_rows),
            "n_sevo_oof": len(oof_sevo_rows),
            "n_tiva_maint_oof": int(pooled_oof_tm["open_supine_n"]) if pooled_oof_tm is not None else 0,
            "n_sevo_maint_oof": int(pooled_oof_sm["ext_maint_n"]) if pooled_oof_sm is not None else 0,
            "n_tiva_maint_in_sample": int(pooled_win_tm["open_supine_n"]),
            "n_sevo_maint_in_sample": int(pooled_win_sm["ext_maint_n"]),
            "n_folds_solver_converged": len(valid_cv_folds),
            "worst_fold_tiva_untreated_map": worst_tiva_untr,
            "worst_fold_sevo_untreated_map": worst_sevo_untr,
            "n_folds_tiva_untreated_within_2mmhg": sum(1 for f in valid_cv_folds if abs(f["oof_tiva_untreated_map"]) <= 2.0),
            "n_folds_sevo_untreated_within_2_5mmhg": sum(1 for f in valid_cv_folds if abs(f["oof_sevo_untreated_map"]) <= 2.5),
            "pooled_oof_tiva": pooled_oof_tiva_out,
            "pooled_in_sample_tiva": pooled_in_tiva_out,
            "pooled_oof_sevo": pooled_oof_sevo_out,
            "pooled_in_sample_sevo": pooled_in_sevo_out,
            "failed_folds": failed_cv_folds,
            "folds": valid_cv_folds,
        },
        "lolo": lolo,
        "lolo_top5_exact_verification": top_lolo_exact,
        "loso": loso,
    }
    if args.out is not None:
        write_json_atomic(args.out, out_payload)
        print(f"\nWrote CV/LOLO/LOSO report -> {args.out} in {out_payload['elapsed_min']:.1f} min", flush=True)
    else:
        print(json.dumps(sanitize_json(out_payload), indent=2, allow_nan=False))


def merge_nonlinear_cv_folds(fold_paths: list[Path]) -> dict[str, Any]:
    """Aggregate independent genuine nonlinear VitalDB training-fold fit outputs into pooled OOF metrics.

    Enforces exact reconciliation across folds: identical full_cohort_fingerprint, full-cohort ID
    coverage, strict patient/subject disjointness across folds, exact 1-to-1 match between declared
    held-out IDs and replayed OOF rows (including expected maintenance cases), and zero duplicates.
    """
    if not fold_paths:
        raise ValueError("merge_nonlinear_cv_folds requires at least one fold JSON")
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in fold_paths]
    ref = docs[0]
    param_keys = list(ref["param_keys"])
    reg_lambda = float(ref["reg_lambda"])
    eval_mode = str(ref["eval_mode"])
    base_ov = dict(ref.get("base_override") or {})
    frozen_pk = float(ref["frozen_peak_hr"])
    ref_sha = ref.get("reference_file_sha256")
    sigma_map = ref.get("sigma") or {}
    ho0 = ref.get("nonlinear_cv_holdout") or {}
    if ho0.get("type") != "vitaldb_fold":
        raise ValueError(f"{fold_paths[0]} does not contain a vitaldb_fold nonlinear_cv_holdout")
    n_folds = int(ho0["n_folds"])
    full_fp = ho0.get("full_cohort_fingerprint")
    if not full_fp:
        raise ValueError(f"{fold_paths[0]} missing required full_cohort_fingerprint in nonlinear_cv_holdout")
    exp_full_tiva = set(int(c) for c in ho0.get("full_tiva_caseids", []))
    exp_full_sevo = set(int(c) for c in ho0.get("full_sevo_caseids", []))
    exp_full_sevo_ind = set(int(c) for c in ho0.get("full_sevo_ind_caseids", []))
    if not exp_full_tiva or not exp_full_sevo or not exp_full_sevo_ind:
        raise ValueError(f"{fold_paths[0]} missing full_tiva_caseids/full_sevo_ind_caseids/full_sevo_caseids for coverage check")

    seen_folds: dict[int, dict[str, Any]] = {}
    seen_tiva_ids: set[int] = set()
    seen_sevo_ids: set[int] = set()
    seen_sevo_ind_ids: set[int] = set()
    seen_subjects: set[str] = set()
    for p, doc in zip(fold_paths, docs, strict=True):
        if list(doc["param_keys"]) != param_keys:
            raise ValueError(f"Fold {p} param_keys mismatch")
        if float(doc["reg_lambda"]) != reg_lambda or str(doc["eval_mode"]) != eval_mode:
            raise ValueError(f"Fold {p} reg_lambda/eval_mode mismatch")
        if dict(doc.get("base_override") or {}) != base_ov or float(doc["frozen_peak_hr"]) != frozen_pk:
            raise ValueError(f"Fold {p} base_override/frozen_peak_hr mismatch")
        if doc.get("reference_file_sha256") != ref_sha:
            raise ValueError(
                f"Fold {p} reference_file_sha256 mismatch: {doc.get('reference_file_sha256')!r} != {ref_sha!r}"
            )
        ho = doc.get("nonlinear_cv_holdout") or {}
        if ho.get("type") != "vitaldb_fold" or int(ho.get("n_folds", -1)) != n_folds:
            raise ValueError(f"Fold {p} missing or inconsistent vitaldb_fold holdout")
        if ho.get("full_cohort_fingerprint") != full_fp:
            raise ValueError(
                f"Fold {p} full_cohort_fingerprint mismatch: {ho.get('full_cohort_fingerprint')!r} != {full_fp!r}"
            )
        if (
            set(int(c) for c in ho.get("full_tiva_caseids", [])) != exp_full_tiva
            or set(int(c) for c in ho.get("full_sevo_ind_caseids", [])) != exp_full_sevo_ind
            or set(int(c) for c in ho.get("full_sevo_caseids", [])) != exp_full_sevo
        ):
            raise ValueError(f"Fold {p} full cohort caseid manifest mismatch")
        fk = int(ho["fold"])
        if fk in seen_folds:
            raise ValueError(f"Duplicate fold index {fk} in {p}")
        t_ids = set(int(c) for c in ho.get("ho_tiva_caseids", []))
        s_ids = set(int(c) for c in ho.get("ho_sevo_caseids", []))
        s_ind_ids = set(int(c) for c in ho.get("ho_sevo_ind_caseids", []))
        if not seen_tiva_ids.isdisjoint(t_ids) or not seen_sevo_ids.isdisjoint(s_ids):
            raise ValueError(f"Fold {fk} ({p}) overlaps held-out caseids with another fold")

        # Reconcile declared held-out IDs against actual replayed OOF rows (no silent drops, exclusions, or duplicates).
        rep_tiva = [int(r["caseid"]) for r in ho.get("oof_tiva_rows", [])]
        if len(rep_tiva) != len(set(rep_tiva)) or set(rep_tiva) != t_ids:
            raise ValueError(
                f"Fold {fk} ({p}) TIVA OOF replay mismatch: declared={len(t_ids)}, replayed={len(rep_tiva)} "
                f"(missing={sorted(t_ids - set(rep_tiva))[:5]}, extra={sorted(set(rep_tiva) - t_ids)[:5]})"
            )
        rep_sevo_rows = [int(r["caseid"]) for r in ho.get("oof_sevo_rows", [])]
        rep_sevo_excls = [int(r["caseid"]) for r in ho.get("oof_sevo_excls", [])]
        rep_sevo_all = rep_sevo_rows + rep_sevo_excls
        if len(rep_sevo_all) != len(set(rep_sevo_all)) or set(rep_sevo_all) != s_ids:
            raise ValueError(
                f"Fold {fk} ({p}) Sevo OOF replay mismatch: declared={len(s_ids)}, replayed={len(rep_sevo_all)} "
                f"(missing={sorted(s_ids - set(rep_sevo_all))[:5]}, extra={sorted(set(rep_sevo_all) - s_ids)[:5]})"
            )
        if set(rep_sevo_rows) != s_ind_ids:
            raise ValueError(
                f"Fold {fk} ({p}) Sevo induction OOF mismatch: declared={len(s_ind_ids)}, replayed={len(rep_sevo_rows)} "
                f"(lost={sorted(s_ind_ids - set(rep_sevo_rows))[:5]}, unexpected={sorted(set(rep_sevo_rows) - s_ind_ids)[:5]})"
            )

        # Require EXACT maintenance membership match on replayed OOF rows (no dropped or added maintenance cases).
        exp_t_maint = set(int(c) for c in ho.get("ho_tiva_maint_caseids", []))
        got_t_maint = {
            int(r["caseid"]) for r in ho.get("oof_tiva_rows", [])
            if not r.get("treated") and r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Open, supine"
        }
        if got_t_maint != exp_t_maint:
            raise ValueError(
                f"Fold {fk} ({p}) TIVA maintenance OOF mismatch: expected={len(exp_t_maint)}, got={len(got_t_maint)} "
                f"(missing={sorted(exp_t_maint - got_t_maint)[:5]}, extra={sorted(got_t_maint - exp_t_maint)[:5]})"
            )
        exp_s_maint = set(int(c) for c in ho.get("ho_sevo_maint_caseids", []))
        got_s_maint = {
            int(r["caseid"]) for r in ho.get("oof_sevo_rows", [])
            if not r.get("treated") and r.get("maintenance")
        }
        for r in ho.get("oof_sevo_excls", []):
            mnb = r.get("maintenance_no_bis")
            if mnb and mnb.get("maintenance"):
                got_s_maint.add(int(r["caseid"]))
        if got_s_maint != exp_s_maint:
            raise ValueError(
                f"Fold {fk} ({p}) Sevo maintenance OOF mismatch: expected={len(exp_s_maint)}, got={len(got_s_maint)} "
                f"(missing={sorted(exp_s_maint - got_s_maint)[:5]}, extra={sorted(got_s_maint - exp_s_maint)[:5]})"
            )

        # Verify strict subject-level disjointness across folds.
        fold_subjs = set(str(s) for s in ho.get("ho_subjectids", []))
        for r in list(ho.get("oof_tiva_rows", [])) + list(ho.get("oof_sevo_rows", [])) + list(ho.get("oof_sevo_excls", [])):
            if r.get("subjectid") is not None:
                fold_subjs.add(str(r["subjectid"]))
        if not seen_subjects.isdisjoint(fold_subjs):
            overlap = sorted(seen_subjects & fold_subjs)[:5]
            raise ValueError(f"Fold {fk} ({p}) shares subjectid(s) with another fold: {overlap}")

        seen_tiva_ids |= t_ids
        seen_sevo_ids |= s_ids
        seen_sevo_ind_ids |= s_ind_ids
        seen_subjects |= fold_subjs
        seen_folds[fk] = doc

    missing_folds = [k for k in range(n_folds) if k not in seen_folds]
    if missing_folds:
        raise ValueError(f"Incomplete nonlinear CV merge: missing fold(s) {missing_folds}")
    if seen_tiva_ids != exp_full_tiva or seen_sevo_ids != exp_full_sevo or seen_sevo_ind_ids != exp_full_sevo_ind:
        raise ValueError(
            f"Incomplete full-cohort OOF coverage: TIVA {len(seen_tiva_ids)}/{len(exp_full_tiva)}, "
            f"Sevo_ind {len(seen_sevo_ind_ids)}/{len(exp_full_sevo_ind)}, "
            f"Sevo_ext {len(seen_sevo_ids)}/{len(exp_full_sevo)}"
        )

    oof_tiva_rows: list[dict[str, Any]] = []
    oof_sevo_rows: list[dict[str, Any]] = []
    oof_sevo_excls: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    param_matrix: list[list[float]] = []
    all_feasible = True
    for fk in range(n_folds):
        doc = seen_folds[fk]
        ho = doc["nonlinear_cv_holdout"]
        feas = bool(doc.get("feasible"))
        all_feasible = all_feasible and feas
        params = doc.get("winner_params") or doc.get("best_infeasible_params") or {}
        param_matrix.append([float(params[k]) for k in param_keys])
        oof_tiva_rows.extend(ho.get("oof_tiva_rows", []))
        oof_sevo_rows.extend(ho.get("oof_sevo_rows", []))
        oof_sevo_excls.extend(ho.get("oof_sevo_excls", []))
        tm = ho["oof_tiva_metrics"]
        sm = ho["oof_sevo_metrics"]
        fold_summaries.append({
            "fold": fk,
            "feasible": feas,
            "n_tiva_oof": len(ho.get("oof_tiva_rows", [])),
            "n_sevo_oof": len(ho.get("oof_sevo_rows", [])),
            "oof_tiva_overall_map": round(float(tm["overall_map"][0]), 3),
            "oof_tiva_untreated_map": round(float(tm["untreated_map"][0]), 3),
            "oof_tiva_hr_3_10m": round(float(tm["hr_3_10m_median"][0]), 3),
            "oof_tiva_maint_map": round(_as_float(tm["open_supine_maint_map"][0]), 3),
            "oof_sevo_ind_map": round(float(sm["induction_map"][0]), 3),
            "oof_sevo_untreated_map": round(float(sm["untreated_induction_map"][0]), 3),
            "oof_sevo_ext_maint": round(_as_float(sm["ext_maint_all_map"][0]), 3),
            "params": params,
        })

    pooled_tm = extract_vitaldb_tiva_metrics({"rows": oof_tiva_rows})
    pooled_sm = extract_vitaldb_sevo_metrics({"rows": oof_sevo_rows, "exclusions": oof_sevo_excls})
    mat = np.asarray(param_matrix, dtype=float)
    param_stability = {
        k: {
            "mean": round(float(np.mean(mat[:, i])), 6),
            "sd": round(float(np.std(mat[:, i], ddof=1)), 6) if n_folds > 1 else 0.0,
            "min": round(float(np.min(mat[:, i])), 6),
            "max": round(float(np.max(mat[:, i])), 6),
            "sd_in_sigma": round(float(np.std(mat[:, i], ddof=1) / float(sigma_map[k])), 4) if (n_folds > 1 and k in sigma_map and float(sigma_map[k]) > 0) else None,
        }
        for i, k in enumerate(param_keys)
    }
    return sanitize_json({
        "generated": utc_date(),
        "method": "genuine_nonlinear_patient_grouped_kfold_cv",
        "n_folds": n_folds,
        "all_folds_feasible": all_feasible,
        "accepted": all_feasible,
        "reference_file_sha256": ref_sha,
        "param_keys": param_keys,
        "reg_lambda": reg_lambda,
        "eval_mode": eval_mode,
        "frozen_peak_hr": frozen_pk,
        "n_tiva_oof": len(oof_tiva_rows),
        "n_sevo_oof": len(oof_sevo_rows),
        "n_folds_tiva_untreated_within_2mmhg": sum(1 for f in fold_summaries if abs(f["oof_tiva_untreated_map"]) <= 2.0),
        "n_folds_sevo_untreated_within_2_5mmhg": sum(1 for f in fold_summaries if abs(f["oof_sevo_untreated_map"]) <= 2.5),
        "pooled_oof_tiva": pooled_tm,
        "pooled_oof_sevo": pooled_sm,
        "param_stability": param_stability,
        "folds": fold_summaries,
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_svd = sub.add_parser("svd", help="Analyze centered sensitivity JSON via SVD and guardrail sensitivity.")
    p_svd.add_argument("--sens", type=Path, required=True)
    p_svd.add_argument("--params", type=str, default=None, help="Optional comma-separated parameter subset.")
    p_svd.add_argument(
        "--standardize",
        choices=("prior_sigma", "half_span"),
        default="prior_sigma",
        help="Column scaling for SVD conditioning ('prior_sigma' matches optimizer coordinates).",
    )

    p_svd.add_argument("--reference-json", type=Path, default=CALIBRATION_REFERENCE_JSON, help="Immutable calibration reference JSON path.")
    p_svd.add_argument("--allow-historical-reference", action="store_true", help="Allow historical fallback when reference JSON is absent (diagnostic only).")

    p_fit = sub.add_parser("fit", help="Run damped regularized constrained Gauss-Newton fit.")
    p_fit.add_argument("--params", type=str, default=",".join(DEFAULT_ACTIVE_PARAMS), help="Comma-separated active parameter keys (defaults to the 11 SVD-selected parameters).")
    p_fit.add_argument("--center", type=str, default=None, help="JSON dict of starting base overrides.")
    p_fit.add_argument("--init-json", type=Path, default=None, help="Initialize x_curr from winner_params of an existing fit JSON while keeping HemodynamicConfig priors.")
    p_fit.add_argument("--eval-mode", choices=("quick", "final"), default="quick", help="Include full VitalDB maintenance cohorts inside GN iterations when set to 'final'.")
    p_fit.add_argument("--reg-lambda", type=float, default=0.5, help="L2 regularization strength toward physiological prior.")
    p_fit.add_argument("--iters", type=int, default=4, help="Maximum outer Gauss-Newton iterations.")
    p_fit.add_argument("--init-sens", type=Path, default=None, help="Reuse centered sensitivity JSON for iteration 1 Jacobian.")
    p_fit.add_argument("--jac-mode", choices=("central", "forward"), default="forward", help="Finite-difference mode for intermediate GN iterations.")
    p_fit.add_argument("--final-jacobian", action="store_true", help="Always recompute fresh local Jacobian (using --jac-mode) at winner for CV.")
    p_fit.add_argument("--reference-json", type=Path, default=CALIBRATION_REFERENCE_JSON, help="Immutable calibration reference JSON path.")
    p_fit.add_argument("--allow-historical-reference", action="store_true", help="Allow historical fallback when reference JSON is absent (diagnostic only).")
    p_fit.add_argument("--omit-vitaldb-fold", type=str, default=None, help="Hold out patient-grouped VitalDB fold K/N (e.g. 0/5) for genuine nonlinear CV.")
    p_fit.add_argument("--omit-study", type=str, default=None, help="Hold out one published literature study for exact nonlinear LOSO verification.")
    p_fit.add_argument("--omit-cluster", type=str, default=None, help="Hold out one harmonized literature lab cluster for exact nonlinear LOLO verification.")
    p_fit.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 8))
    p_fit.add_argument("--out", type=Path, required=True, help="Output JSON path for fit results and checkpoints.")

    p_cv = sub.add_parser("cv", help="Run local 5-fold patient-grouped VitalDB stability checks + LOLO/LOSO refitting.")
    p_cv.add_argument("--fit-json", type=Path, default=None, help="Optional saved fit JSON (omit with --refresh-at-defaults to evaluate shipped defaults directly).")
    p_cv.add_argument("--params", type=str, default=None, help="Optional comma-separated active parameter keys when --fit-json is omitted.")
    p_cv.add_argument("--eval-mode", choices=("quick", "final"), default="final", help="Evaluation mode when --fit-json is omitted.")
    p_cv.add_argument("--reg-lambda", type=float, default=0.5, help="Regularization strength when --fit-json is omitted.")
    p_cv.add_argument("--jac-mode", choices=("central", "forward"), default="central", help="Finite-difference mode when --refresh-at-defaults is used.")
    p_cv.add_argument("--refresh-at-defaults", action="store_true", help="Re-evaluate exact residuals & local Jacobian at shipped defaults while preserving pre-calibration priors.")
    p_cv.add_argument("--save-refreshed-fit", type=Path, default=None, help="Optional output path to save the refreshed fit/Jacobian JSON.")
    p_cv.add_argument("--reference-json", type=Path, default=CALIBRATION_REFERENCE_JSON, help="Immutable calibration reference JSON path.")
    p_cv.add_argument("--allow-historical-reference", action="store_true", help="Allow historical fallback when reference JSON is absent (diagnostic only).")
    p_cv.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 8))
    p_cv.add_argument("--out", type=Path, default=None, help="Optional output JSON path (prints JSON to stdout if omitted).")

    p_merge_cv = sub.add_parser("merge-nl-cv", help="Aggregate genuine nonlinear training-fold fit JSONs into pooled OOF metrics.")
    p_merge_cv.add_argument("--folds", type=Path, nargs="+", required=True, help="Fold output JSONs from `fit --omit-vitaldb-fold k/5`.")
    p_merge_cv.add_argument("--allow-infeasible", action="store_true", help="Exit 0 even if one or more folds are infeasible (diagnostic only).")
    p_merge_cv.add_argument("--out", type=Path, default=None, help="Optional output JSON path (prints JSON to stdout if omitted).")

    args = ap.parse_args()
    if args.cmd == "svd":
        run_svd_cli(args)
    elif args.cmd == "fit":
        run_fit_cli(args)
    elif args.cmd == "cv":
        run_cv_cli(args)
    elif args.cmd == "merge-nl-cv":
        merged = merge_nonlinear_cv_folds(list(args.folds))
        if args.out is not None:
            write_json_atomic(args.out, merged)
            print(f"Wrote merged genuine nonlinear CV report -> {args.out}", flush=True)
        else:
            print(json.dumps(sanitize_json(merged), indent=2, allow_nan=False))
        if not merged["all_folds_feasible"] and not args.allow_infeasible:
            raise SystemExit("Nonlinear CV rejected: all_folds_feasible is False (pass --allow-infeasible for diagnostic output)")


if __name__ == "__main__":
    main()
