"""Internal hemodynamic calibration target suite.

Evaluates all calibration targets and no-regression guardrails against either existing
result JSONs (default) or freshly run replays (--run), computes combined J_TIVA and
J_sevo composite scores, and optionally records/checks a frozen baseline snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.calibration.literature_runner import (  # noqa: E402
    PROP_ONLY_HR_BENCHMARKS,
    evaluate_anasim_literature,
)
from validation.stats import sanitize_json, utc_date, write_json_atomic  # noqa: E402
from validation.vitaldb.vitaldb_replay import estimate  # noqa: E402
from validation.vitaldb.vitaldb_replay import fit as fit_mixed  # noqa: E402

TIVA_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_tiva.json"
SEVO_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_sevo.json"
CMP_VDB_JSON = REPO_ROOT / "validation" / "comparison" / "results" / "compare_vitaldb_tiva.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
INTUB_FIT_DIR = RESULTS_DIR / "vitaldb_fit"
INTUB_CV_JSON = RESULTS_DIR / "vitaldb_intubation_cv.json"
BASELINE_JSON = RESULTS_DIR / "target_suite_baseline.json"
CALIBRATION_REFERENCE_JSON = RESULTS_DIR / "calibration_reference.json"

TAU_V = 2.0  # Discrepancy term for VitalDB targets (mmHg or bpm)
# Pre-recalibration frozen VitalDB TIVA 3-10 min peak-30s HR bias (bpm) and
# 795-case VitalDB post-intubation objective. Preserved as immutable historical
# non-regression references so re-freezing baselines cannot relax or circularize them.
HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS = -7.72
HISTORICAL_FROZEN_INTUBATION_OBJECTIVE = 6.393
HEMO_CONFIG_PATH = REPO_ROOT / "anasim" / "physiology" / "hemo_config.py"
NOISE_JSON_PATH = RESULTS_DIR / "vitaldb_bp_noise.json"
ART_NPZ_PATH = RESULTS_DIR / "vitaldb_art_sbp_residuals.npz"
CORE_HEMO_SOURCE_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_data.py",
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_replay.py",
    REPO_ROOT / "anasim" / "core" / "engine.py",
    REPO_ROOT / "anasim" / "core" / "runtime.py",
    REPO_ROOT / "anasim" / "monitors" / "arterial.py",
    REPO_ROOT / "anasim" / "patient" / "patient.py",
    REPO_ROOT / "anasim" / "patient" / "pk_models.py",
    REPO_ROOT / "anasim" / "patient" / "volatile_pk.py",
    REPO_ROOT / "anasim" / "patient" / "pd" / "anesthesia.py",
    REPO_ROOT / "anasim" / "patient" / "pd" / "nmba.py",
    REPO_ROOT / "anasim" / "physiology" / "disturbances.py",
    REPO_ROOT / "anasim" / "physiology" / "fluids.py",
    REPO_ROOT / "anasim" / "physiology" / "fluid_balance.py",
    HEMO_CONFIG_PATH,
    REPO_ROOT / "anasim" / "physiology" / "hemo_types.py",
    REPO_ROOT / "anasim" / "physiology" / "hemo_volume.py",
    REPO_ROOT / "anasim" / "physiology" / "hemodynamics.py",
    REPO_ROOT / "anasim" / "physiology" / "hemo_drugs.py",
    REPO_ROOT / "anasim" / "physiology" / "lung.py",
    REPO_ROOT / "anasim" / "physiology" / "respiration.py",
)
TIVA_SOURCE_PATHS: tuple[Path, ...] = CORE_HEMO_SOURCE_PATHS + (
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_tiva.py",
)
SEVO_SOURCE_PATHS: tuple[Path, ...] = CORE_HEMO_SOURCE_PATHS + (
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_sevo.py",
)
CMP_TIVA_SOURCE_PATHS: tuple[Path, ...] = TIVA_SOURCE_PATHS + (
    REPO_ROOT / "validation" / "comparison" / "adapters.py",
    REPO_ROOT / "validation" / "comparison" / "compare_vitaldb_tiva.py",
)
INTUB_SOURCE_PATHS: tuple[Path, ...] = TIVA_SOURCE_PATHS + (
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_sevo.py",
    REPO_ROOT / "validation" / "calibration" / "vitaldb_intubation_fit.py",
)
HEMO_SOURCE_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "validation" / "calibration" / "sensitivity.py",
    REPO_ROOT / "validation" / "calibration" / "literature_runner.py",
    REPO_ROOT / "validation" / "calibration" / "target_suite.py",
    REPO_ROOT / "validation" / "calibration" / "calibrate_gn.py",
    REPO_ROOT / "validation" / "calibration" / "vitaldb_intubation_fit.py",
    REPO_ROOT / "validation" / "comparison" / "adapters.py",
    REPO_ROOT / "validation" / "comparison" / "compare_vitaldb_tiva.py",
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_tiva.py",
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_sevo.py",
) + CORE_HEMO_SOURCE_PATHS


def compute_source_fingerprint() -> str:
    """Hash all calibration/physiology/replay source files, active pulse constants, and noise bank."""
    from dataclasses import asdict

    from anasim.patient.pd import anesthesia as anesthesia_pd
    from anasim.physiology import disturbances
    from anasim.physiology.hemo_config import HemodynamicConfig

    payload = {
        "hemo_config": asdict(HemodynamicConfig()),
        "disturbances": {
            "clinical_stretch": float(disturbances.CLINICAL_STRETCH),
            "clinical_intensity": float(disturbances.CLINICAL_INTENSITY),
            "tonic_svr_fraction": float(disturbances.PROFILE_SPECS["stim_sustained_surgery"].tonic_svr_fraction),
            "cv_opioid_hr_c50": float(anesthesia_pd.CV_OPIOID_HR_C50),
        },
        "noise_json_sha256": hashlib.sha256(NOISE_JSON_PATH.read_bytes()).hexdigest() if NOISE_JSON_PATH.exists() else "",
        "art_npz_sha256": hashlib.sha256(ART_NPZ_PATH.read_bytes()).hexdigest() if ART_NPZ_PATH.exists() else "",
        "source_sha256": {
            str(p.relative_to(REPO_ROOT)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "")
            for p in HEMO_SOURCE_PATHS
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:20]


def current_pulse_spec() -> dict[str, float]:
    """Return the complete active clinical intubation pulse specification."""
    from anasim.physiology import disturbances

    return {
        "stretch": float(disturbances.CLINICAL_STRETCH),
        "intensity": float(disturbances.CLINICAL_INTENSITY),
        "peak": 1.0,
        "plateau": 0.0,
        "delay": 0.0,
    }


def _validate_intubation_mech(mech: Any) -> list[str]:
    """Validate that an intubation artifact's mechanism matches the complete shipped clinical pulse exactly."""
    issues: list[str] = []
    if not isinstance(mech, dict) or not mech:
        return ["intubation mech missing or empty"]
    extra_top = sorted(set(mech.keys()) - {"pulse"})
    if extra_top:
        issues.append(f"intubation mech has unexpected top-level override(s): {extra_top}")
    pulse_cfg = mech.get("pulse")
    if not isinstance(pulse_cfg, dict) or not pulse_cfg:
        issues.append("intubation mech missing explicit 'pulse' dict")
        return issues
    exp = current_pulse_spec()
    allowed_keys = set(exp.keys())
    extra_pulse = sorted(set(pulse_cfg.keys()) - allowed_keys)
    if extra_pulse:
        issues.append(f"intubation pulse has unexpected modifier(s): {extra_pulse}")
    # stretch and intensity must be explicitly supplied and finite.
    for req_k in ("stretch", "intensity"):
        if req_k not in pulse_cfg:
            issues.append(f"intubation pulse missing required {req_k!r}")
            continue
        val = _as_float(pulse_cfg[req_k])
        if not math.isfinite(val) or abs(val - exp[req_k]) > 1e-6:
            issues.append(f"intubation pulse {req_k}={pulse_cfg[req_k]!r} != shipped {exp[req_k]!r}")
    # Optional modifiers (peak, plateau, delay) must match shipped defaults if present.
    for opt_k in ("peak", "plateau", "delay"):
        if opt_k in pulse_cfg:
            val = _as_float(pulse_cfg[opt_k])
            if not math.isfinite(val) or abs(val - exp[opt_k]) > 1e-6:
                issues.append(f"intubation pulse {opt_k}={pulse_cfg[opt_k]!r} != shipped {exp[opt_k]!r}")
    return issues


def _mean_se(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return (math.nan, math.nan)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, se


def _estimate_mean_se(
    rows: list[dict[str, Any]],
    rule: str = "primary",
    by_period: bool = False,
    *,
    fixed_ses: list[float] | None = None,
) -> list[tuple[float, float]]:
    if fixed_ses is not None:
        stats = np.array([row[rule]["stats"] for row in rows], dtype=float)
        if not by_period:
            stats = stats.sum(axis=1, keepdims=True)
        means, _, _ = fit_mixed(stats)
        return [(float(m), float(se)) for m, se in zip(means, fixed_ses, strict=True)]
    rng = np.random.default_rng(20261024)
    triples, _, _, _ = estimate(rows, rule, by_period, rng)
    out: list[tuple[float, float]] = []
    for m, lo, hi in triples:
        se = max(0.05, (hi - lo) / (2.0 * 1.96))
        out.append((float(m), float(se)))
    return out


def extract_vitaldb_tiva_metrics(
    tiva_data: dict[str, Any], *, fast_se_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = tiva_data["rows"]
    untreated = [r for r in rows if not r["treated"]]

    overall_m, overall_se = _estimate_mean_se(
        rows, fixed_ses=[fast_se_from["overall_map"][1]] if fast_se_from else None,
    )[0]
    untreated_m, untreated_se = _estimate_mean_se(
        untreated, fixed_ses=[fast_se_from["untreated_map"][1]] if fast_se_from else None,
    )[0]
    by_p = _estimate_mean_se(
        rows, by_period=True,
        fixed_ses=[0.5, fast_se_from["period_map"]["from 10 min"][1]] if fast_se_from else None,
    )
    from10_m, from10_se = by_p[1]

    # Stop-rule course window errors (1-2, 2-5, 5-10 min)
    period_errs: dict[str, tuple[float, float]] = {}
    for w_label in ("1-2 min", "2-5 min", "5-10 min"):
        vals = [r["window_err_stopped"][w_label] for r in rows if w_label in r.get("window_err_stopped", {})]
        period_errs[w_label] = _mean_se(vals)
    period_errs["from 10 min"] = (from10_m, from10_se)

    # Subgroups: age and hypertension
    subgroups: dict[str, tuple[float, float]] = {}
    for sg_key, sg_rows in (
        ("normotensive", [r for r in rows if not r["hypertensive"]]),
        ("hypertensive", [r for r in rows if r["hypertensive"]]),
        ("age_lt_45", [r for r in rows if r["age"] < 45]),
        ("age_45_59", [r for r in rows if 45 <= r["age"] < 60]),
        ("age_60_69", [r for r in rows if 60 <= r["age"] < 70]),
        ("age_ge_70", [r for r in rows if r["age"] >= 70]),
    ):
        subgroups[sg_key] = _estimate_mean_se(
            sg_rows, fixed_ses=[fast_se_from["subgroups"][sg_key][1]] if fast_se_from else None,
        )[0]

    # HR 3-10 min untreated + pre-intubation (60 s to intub) HR untreated
    hr_med_m, hr_med_se = _mean_se([r["hr"]["median_error"] for r in untreated if "hr" in r])
    hr_peak_m, hr_peak_se = _mean_se([
        r["hr"]["peak_error"] for r in untreated if "hr" in r and r["hr"].get("peak_error") is not None
    ])
    pre_hr_m, pre_hr_se = _mean_se([r["pre_intub_hr_error"] for r in untreated if r.get("pre_intub_hr_error") is not None])

    # Surgery: untreated open supine & laparoscopic rise (known miss)
    paired_open = [
        r for r in untreated
        if r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Open, supine"
    ]
    open_map_m, open_map_se = _mean_se([
        r["maintenance"]["map"]["predicted"] - r["maintenance"]["map"]["observed"] for r in paired_open
    ])
    open_hr_m, open_hr_se = _mean_se([
        r["maintenance"]["hr"]["predicted"] - r["maintenance"]["hr"]["observed"]
        for r in paired_open
        if isinstance(r["maintenance"].get("hr"), dict)
    ])
    open_rise_err_m, open_rise_err_se = _mean_se([
        (r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"])
        - (r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"])
        for r in paired_open
    ])
    open_rec_rise = float(np.mean([
        r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"] for r in paired_open
    ])) if paired_open else math.nan
    open_mod_rise = float(np.mean([
        r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"] for r in paired_open
    ])) if paired_open else math.nan

    paired_lap = [
        r for r in untreated
        if r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Laparoscopic or robotic, supine"
    ]
    lap_rec_rise = float(np.mean([
        r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"] for r in paired_lap
    ])) if paired_lap else math.nan
    lap_mod_rise = float(np.mean([
        r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"] for r in paired_lap
    ])) if paired_lap else math.nan

    # J_TIVA VitalDB component (7 MAP and HR targets; fail closed to +inf if any required term is non-finite)
    required_ind_keys = ("period_1_2m", "period_2_5m", "period_5_10m", "period_from_10m", "hr_3_10m_untreated")
    j_targets = {
        "period_1_2m": period_errs["1-2 min"],
        "period_2_5m": period_errs["2-5 min"],
        "period_5_10m": period_errs["5-10 min"],
        "period_from_10m": period_errs["from 10 min"],
        "open_supine_maint_map": (open_map_m, open_map_se),
        "open_supine_surg_rise": (open_rise_err_m, open_rise_err_se),
        "hr_3_10m_untreated": (hr_med_m, hr_med_se),
    }
    j_vdb = 0.0
    j_terms: dict[str, float] = {}
    for k, (m, se) in j_targets.items():
        req = k in required_ind_keys or (len(paired_open) > 0)
        if math.isfinite(m) and math.isfinite(se):
            term = (m**2) / (se**2 + TAU_V**2)
            j_vdb += term
            j_terms[k] = round(term, 4)
        elif req:
            j_vdb = float("inf")
    j_vdb = float(j_vdb)

    return {
        "n_retained": len(rows),
        "overall_map": [overall_m, overall_se],
        "untreated_map": [untreated_m, untreated_se],
        "subgroups": {k: [v[0], v[1]] for k, v in subgroups.items()},
        "period_map": {k: [v[0], v[1]] for k, v in period_errs.items()},
        "hr_3_10m_median": [hr_med_m, hr_med_se],
        "hr_3_10m_peak30s": [hr_peak_m, hr_peak_se],
        "hr_pre_intub": [pre_hr_m, pre_hr_se],
        "open_supine_n": len(paired_open),
        "open_supine_maint_map": [open_map_m, open_map_se],
        "open_supine_maint_hr": [open_hr_m, open_hr_se],
        "open_supine_surg_rise_err": [open_rise_err_m, open_rise_err_se],
        "open_supine_rise_mod_rec": [open_mod_rise, open_rec_rise],
        "lap_rise_mod_rec": [lap_mod_rise, lap_rec_rise],
        "J_TIVA_vitaldb": j_vdb,
        "J_TIVA_vitaldb_terms": j_terms,
    }


def extract_vitaldb_sevo_metrics(
    sevo_data: dict[str, Any], *, fast_se_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = sevo_data["rows"]
    untreated = [r for r in rows if not r["treated"]]

    ind_m, ind_se = _estimate_mean_se(
        rows, fixed_ses=[fast_se_from["induction_map"][1]] if fast_se_from else None,
    )[0]
    untreated_m, untreated_se = _estimate_mean_se(
        untreated, fixed_ses=[fast_se_from["untreated_induction_map"][1]] if fast_se_from else None,
    )[0]

    # Extended untreated surgery cohort (BIS-timed untreated + maintenance_no_bis in exclusions)
    ext_rows: list[dict[str, Any]] = []
    ext_hr_errs: list[float] = []
    for r in untreated:
        if r.get("maintenance"):
            m_val = r["maintenance"]["map"]
            if isinstance(m_val, dict):
                err = float(m_val["predicted"] - m_val["observed"])
            else:
                err = float(m_val)
            ext_rows.append({"procedure": r["procedure"], "map_err": err})
            h_val = r["maintenance"].get("hr")
            if isinstance(h_val, dict):
                ext_hr_errs.append(float(h_val["predicted"] - h_val["observed"]))
            elif h_val is not None:
                ext_hr_errs.append(float(h_val))
    for r in sevo_data.get("exclusions", []):
        mnb = r.get("maintenance_no_bis")
        if mnb and mnb.get("maintenance"):
            ext_rows.append({"procedure": mnb["procedure"], "map_err": float(mnb["maintenance"]["map"])})
            h_val = mnb["maintenance"].get("hr")
            if h_val is not None:
                ext_hr_errs.append(float(h_val))

    ext_all_m, ext_all_se = _mean_se([r["map_err"] for r in ext_rows])
    ext_hr_m, ext_hr_se = _mean_se(ext_hr_errs)
    ext_open_m, ext_open_se = _mean_se([r["map_err"] for r in ext_rows if r["procedure"] == "Open, supine"])
    ext_other_m, ext_other_se = _mean_se([r["map_err"] for r in ext_rows if r["procedure"] == "Other positions"])
    sevo_pre_hr_m, sevo_pre_hr_se = _mean_se([r["pre_intub_hr_error"] for r in untreated if r.get("pre_intub_hr_error") is not None])
    sevo_hr_0_5_m, sevo_hr_0_5_se = _mean_se([r["hr_errors"][0] for r in untreated if r.get("hr_errors") and r["hr_errors"][0] is not None])
    sevo_hr_5_10_m, sevo_hr_5_10_se = _mean_se([r["hr_errors"][1] for r in untreated if r.get("hr_errors") and len(r["hr_errors"]) > 1 and r["hr_errors"][1] is not None])

    if math.isfinite(ind_m) and math.isfinite(ind_se):
        j_vdb = (ind_m**2) / (ind_se**2 + TAU_V**2)
    else:
        j_vdb = float("inf")
    if len(ext_rows) > 0:
        if math.isfinite(ext_all_m) and math.isfinite(ext_all_se):
            j_vdb += (ext_all_m**2) / (ext_all_se**2 + TAU_V**2)
        else:
            j_vdb = float("inf")
    j_vdb = float(j_vdb)
    return {
        "n_retained": len(rows),
        "induction_map": [ind_m, ind_se],
        "untreated_induction_map": [untreated_m, untreated_se],
        "ext_maint_n": len(ext_rows),
        "ext_maint_all_map": [ext_all_m, ext_all_se],
        "ext_maint_all_hr": [ext_hr_m, ext_hr_se],
        "ext_maint_open_map": [ext_open_m, ext_open_se],
        "ext_maint_other_map": [ext_other_m, ext_other_se],
        "hr_pre_intub": [sevo_pre_hr_m, sevo_pre_hr_se],
        "hr_0_5m": [sevo_hr_0_5_m, sevo_hr_0_5_se],
        "hr_5_10m": [sevo_hr_5_10_m, sevo_hr_5_10_se],
        "J_sevo_vitaldb": j_vdb,
    }


def extract_intubation_metrics(intub_path: Path) -> dict[str, Any] | None:
    if not intub_path.exists():
        return None
    data = json.loads(intub_path.read_text(encoding="utf-8"))
    if "rows" in data:
        from validation.calibration import vitaldb_intubation_fit as vif

        rows = data["rows"]
        obj = float(vif.objective(rows))
        summ = vif.summarize(rows)
        pairs = [(str(r["cohort"]), int(r["caseid"])) for r in rows]
        has_duplicates = len(pairs) != len(set(pairs))
        recomputed_hash = hashlib.sha256(
            json.dumps(sorted([c, cid] for c, cid in set(pairs)), separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        stored_hash = data.get("caseids_sha256")
        stored_hash_mismatch = bool(stored_hash is not None and stored_hash != recomputed_hash)
        tiva_ids = [int(r["caseid"]) for r in rows if r.get("cohort") == "tiva"]
        sevo_bis_ids = [int(r["caseid"]) for r in rows if r.get("cohort") == "sevo" and not r.get("anchored")]
        anchor_val = _as_float(data.get("anchor_interval"))
        return {
            "source": str(intub_path.name),
            "is_raw_candidate": True,
            "n_cases": len(rows),
            "n_tiva": len(tiva_ids),
            "n_sevo_bis": len(sevo_bis_ids),
            "has_duplicate_rows": has_duplicates,
            "stored_hash_mismatch": stored_hash_mismatch,
            "caseids_sha256": recomputed_hash,
            "tiva_caseids_sha256": cohort_caseids_sha256(tiva_ids),
            "sevo_bis_caseids_sha256": cohort_caseids_sha256(sevo_bis_ids),
            "anchor_interval": anchor_val if math.isfinite(anchor_val) else None,
            "mech": data.get("mech"),
            "objective": round(obj, 3),
            "tiva_hr_min0": summ["tiva"]["hr_by_min_from_intubation_untreated"][0][0],
            "tiva_map_min1": summ["tiva"]["map_by_min_from_intubation"][1][0],
            "sevo_map_min1": summ["sevo"]["map_by_min_from_intubation"][1][0],
        }
    if "oof_selected_objective" in data and "oof_selected_summary" in data:
        summ = data["oof_selected_summary"]
        return {
            "source": str(intub_path.name),
            "is_raw_candidate": False,
            "n_cases": int(data.get("n_cases", 0)),
            "caseids_sha256": data.get("caseids_sha256"),
            "anchor_interval": _as_float(data.get("anchor_interval")),
            "mech": None,
            "objective": round(float(data["oof_selected_objective"]), 3),
            "tiva_hr_min0": float(summ["tiva"]["hr_by_min_from_intubation_untreated"]["0"][0]),
            "tiva_map_min1": float(summ["tiva"]["map_by_min_from_intubation"]["1"][0]),
            "sevo_map_min1": float(summ["sevo"]["map_by_min_from_intubation"]["1"][0]),
        }
    return None


def _as_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _finite_abs_le(val: float, tol: float) -> bool:
    return math.isfinite(val) and abs(val) <= tol


def _max_abs_finite(vals: list[float]) -> float:
    if not vals or any(not math.isfinite(v) for v in vals):
        return float("nan")
    return float(max(abs(v) for v in vals))


def evaluate_tiva_guardrails(
    tiva_m: dict[str, Any],
    *,
    lit_max_abs_z: float,
    prop_only_hr_summary: dict[str, Any] | None,
    sevo_ind_m: dict[str, Any] | None = None,
    baseline_peak_30s_hr: float | None = None,
    require_maint: bool = True,
    require_pre_intub_hr: bool = True,
    prop_hr_benchmarks: dict[str, tuple[float, float]] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Single shared fail-closed TIVA guardrail evaluator used by target_suite, sensitivity, and calibration."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, val: float, ok: bool, tol: str) -> None:
        v = round(val, 3) if math.isfinite(val) else float("nan")
        checks.append({"target": name, "value": v, "pass": bool(ok and math.isfinite(val)), "tolerance": tol})

    overall = _as_float(tiva_m["overall_map"][0])
    _add("VitalDB TIVA overall MAP", overall, _finite_abs_le(overall, 2.0), "±2 mmHg")
    max_sub = _max_abs_finite([_as_float(v[0]) for v in tiva_m["subgroups"].values()])
    _add("VitalDB TIVA max |subgroup MAP|", max_sub, _finite_abs_le(max_sub, 2.0), "±2 mmHg")
    untreated = _as_float(tiva_m["untreated_map"][0])
    _add("VitalDB TIVA untreated MAP", untreated, _finite_abs_le(untreated, 2.0), "±2 mmHg")
    max_per = _max_abs_finite([_as_float(v[0]) for v in tiva_m["period_map"].values()])
    _add("VitalDB TIVA max |period MAP|", max_per, _finite_abs_le(max_per, 3.0), "±3 mmHg")
    if require_maint:
        maint_m = _as_float(tiva_m["open_supine_maint_map"][0])
        rise_m = _as_float(tiva_m["open_supine_surg_rise_err"][0])
        _add("VitalDB TIVA open-supine maint MAP", maint_m, _finite_abs_le(maint_m, 3.0), "±3 mmHg")
        _add("VitalDB TIVA open-supine rise err", rise_m, _finite_abs_le(rise_m, 3.0), "±3 mmHg")
    hr_med = _as_float(tiva_m["hr_3_10m_median"][0])
    _add("VitalDB TIVA HR 3-10m untreated", hr_med, _finite_abs_le(hr_med, 2.0), "±2 bpm")
    if baseline_peak_30s_hr is not None:
        hr_pk = _as_float(tiva_m["hr_3_10m_peak30s"][0])
        base_pk = _as_float(baseline_peak_30s_hr)
        ok_pk = math.isfinite(hr_pk) and math.isfinite(base_pk) and hr_pk >= base_pk - 0.5
        _add(
            "VitalDB TIVA induction peak-30s HR",
            hr_pk,
            ok_pk,
            f">= {base_pk - 0.5:+.2f} bpm (vs {base_pk:+.2f})" if math.isfinite(base_pk) else "non-finite baseline",
        )
    if require_pre_intub_hr:
        pre_hr = _as_float(tiva_m["hr_pre_intub"][0])
        _add("VitalDB TIVA pre-intub HR (60s-int)", pre_hr, _finite_abs_le(pre_hr, 2.5), "±2.5 bpm")
    if sevo_ind_m is not None:
        s_ind = _as_float(sevo_ind_m["induction_map"][0])
        s_unt = _as_float(sevo_ind_m["untreated_induction_map"][0])
        _add("VitalDB Sevo induction MAP", s_ind, _finite_abs_le(s_ind, 2.5), "±2.5 mmHg")
        _add("VitalDB Sevo untreated induction MAP", s_unt, _finite_abs_le(s_unt, 2.5), "±2.5 mmHg")
        if require_pre_intub_hr:
            s_pre_hr = _as_float(sevo_ind_m["hr_pre_intub"][0])
            _add("VitalDB Sevo pre-intub HR (60s-int)", s_pre_hr, _finite_abs_le(s_pre_hr, 3.0), "±3.0 bpm")
    z_val = _as_float(lit_max_abs_z)
    _add("Literature TIVA max |z| (tau=3)", z_val, math.isfinite(z_val) and z_val <= 3.0, "<= 3.0 (aim <=2)")
    active_hr_benchmarks = PROP_ONLY_HR_BENCHMARKS if prop_hr_benchmarks is None else prop_hr_benchmarks
    if active_hr_benchmarks:
        expected_hr_arms = set(active_hr_benchmarks)
        expected_hr_weight = float(sum(w for _, w in active_hr_benchmarks.values()))
        ph_complete = False
        ph_bias = float("nan")
        ph_mae = float("nan")
        if isinstance(prop_only_hr_summary, dict):
            ph_bias = _as_float(prop_only_hr_summary.get("weighted_mean_hr_err_bpm"))
            ph_mae = _as_float(prop_only_hr_summary.get("weighted_hr_mae_bpm"))
            ph_weight = _as_float(prop_only_hr_summary.get("total_weight"))
            raw_arms = prop_only_hr_summary.get("arms")
            arm_list = [a for a in raw_arms if isinstance(a, dict)] if isinstance(raw_arms, list) else []
            seen_arms = {str(a.get("arm_id")) for a in arm_list}
            weights_match = (
                isinstance(raw_arms, list)
                and len(raw_arms) == len(arm_list) == len(expected_hr_arms)
                and seen_arms == expected_hr_arms
                and math.isfinite(ph_weight)
                and abs(ph_weight - expected_hr_weight) <= 1e-3
                and all(
                    abs(_as_float(a.get("weight")) - active_hr_benchmarks[str(a["arm_id"])][1]) <= 1e-3
                    and math.isfinite(_as_float(a.get("err_bpm")))
                    for a in arm_list
                )
            )
            ph_complete = (prop_only_hr_summary.get("complete") is True) and weights_match
        hr_ok = ph_complete and _finite_abs_le(ph_bias, 2.0) and math.isfinite(ph_mae) and ph_mae >= 0.0
        mae_txt = f" (MAE {ph_mae:.2f})" if math.isfinite(ph_mae) else " (MAE n/a)"
        status_note = "" if ph_complete else " [incomplete HR panel]"
        _add("Lit opioid-free propofol HR bias", ph_bias, hr_ok, f"±2.0 bpm{mae_txt}{status_note}")
    return all(c["pass"] for c in checks), checks


def evaluate_sevo_guardrails(
    sevo_m: dict[str, Any],
    *,
    lit_max_abs_z: float,
    require_ext_maint: bool = True,
    require_pre_intub_hr: bool = True,
) -> tuple[bool, list[dict[str, Any]]]:
    """Single shared fail-closed Sevo guardrail evaluator used by target_suite, sensitivity, and calibration."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, val: float, ok: bool, tol: str) -> None:
        v = round(val, 3) if math.isfinite(val) else float("nan")
        checks.append({"target": name, "value": v, "pass": bool(ok and math.isfinite(val)), "tolerance": tol})

    s_ind = _as_float(sevo_m["induction_map"][0])
    s_unt = _as_float(sevo_m["untreated_induction_map"][0])
    _add("VitalDB Sevo induction MAP", s_ind, _finite_abs_le(s_ind, 2.5), "±2.5 mmHg")
    _add("VitalDB Sevo untreated induction MAP", s_unt, _finite_abs_le(s_unt, 2.5), "±2.5 mmHg")
    if require_ext_maint:
        ext_m = _as_float(sevo_m["ext_maint_all_map"][0])
        _add("VitalDB Sevo ext-maint MAP", ext_m, _finite_abs_le(ext_m, 3.0), "±3.0 mmHg")
    if require_pre_intub_hr:
        s_pre_hr = _as_float(sevo_m["hr_pre_intub"][0])
        _add("VitalDB Sevo pre-intub HR (60s-int)", s_pre_hr, _finite_abs_le(s_pre_hr, 3.0), "±3.0 bpm")
    z_val = _as_float(lit_max_abs_z)
    _add("Literature Sevo max |z| (tau=3)", z_val, math.isfinite(z_val) and z_val <= 3.0, "<= 3.0 (aim <=2)")
    return all(c["pass"] for c in checks), checks


def cohort_caseids_sha256(caseids: Iterable[int]) -> str:
    """Return deterministic SHA-256 hex digest over sorted unique integer case IDs."""
    payload = json.dumps(sorted({int(c) for c in caseids}), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _replay_settings_issues(label: str, raw: dict[str, Any]) -> list[str]:
    """Verify VitalDB replay JSON was generated with default overrides and dt=1.0 s."""
    settings = raw.get("settings")
    if not isinstance(settings, dict):
        return [f"{label} missing settings block"]
    issues: list[str] = []
    dt = _as_float(settings.get("dt"))
    if not math.isfinite(dt) or abs(dt - 1.0) > 1e-6:
        issues.append(f"{label} settings.dt={settings.get('dt')!r} != 1.0")
    ov = settings.get("override")
    if ov not in (None, {}):
        issues.append(f"{label} settings.override={ov!r} must be empty for default baseline")
    return issues


def extract_cohort_provenance(
    tiva_data: dict[str, Any],
    sevo_data: dict[str, Any],
    cmp_data: dict[str, Any] | None = None,
    intub_m: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize exact retained cohort counts, maintenance manifests, settings, and hashes."""
    tiva_rows = tiva_data.get("rows", [])
    tiva_ids = [int(r["caseid"]) for r in tiva_rows]
    tiva_maint_ids = [
        int(r["caseid"]) for r in tiva_rows
        if not r.get("treated") and r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Open, supine"
    ]
    sevo_rows = sevo_data.get("rows", [])
    sevo_ind_ids = [int(r["caseid"]) for r in sevo_rows]
    sevo_ext_ids = list(sevo_ind_ids)
    sevo_maint_ids = [
        int(r["caseid"]) for r in sevo_rows
        if not r.get("treated") and r.get("maintenance")
    ]
    for r in sevo_data.get("exclusions", []):
        if "maintenance_no_bis" in r:
            cid = int(r["caseid"])
            sevo_ext_ids.append(cid)
            mnb = r.get("maintenance_no_bis")
            if isinstance(mnb, dict) and mnb.get("maintenance"):
                sevo_maint_ids.append(cid)
    raw_t = tiva_data.get("settings")
    t_set: dict[str, Any] = raw_t if isinstance(raw_t, dict) else {}
    raw_s = sevo_data.get("settings")
    s_set: dict[str, Any] = raw_s if isinstance(raw_s, dict) else {}
    prov: dict[str, Any] = {
        "source_fingerprint": compute_source_fingerprint(),
        "selected_pulse_spec": current_pulse_spec(),
        "tiva_n_retained": len(tiva_ids),
        "tiva_caseids_sha256": cohort_caseids_sha256(tiva_ids),
        "tiva_maint_n": len(tiva_maint_ids),
        "tiva_maint_caseids_sha256": cohort_caseids_sha256(tiva_maint_ids),
        "tiva_settings": {"dt": t_set.get("dt"), "override": t_set.get("override") or {}},
        "sevo_n_retained": len(sevo_ind_ids),
        "sevo_ind_caseids_sha256": cohort_caseids_sha256(sevo_ind_ids),
        "sevo_ext_n": len(set(sevo_ext_ids)),
        "sevo_caseids_sha256": cohort_caseids_sha256(sevo_ext_ids),
        "sevo_ext_maint_n": len(sevo_maint_ids),
        "sevo_maint_caseids_sha256": cohort_caseids_sha256(sevo_maint_ids),
        "sevo_settings": {"dt": s_set.get("dt"), "override": s_set.get("override") or {}},
    }
    if cmp_data is not None:
        prov["cmp_tiva_n"] = int(cmp_data.get("models", {}).get("anasim_default", {}).get("n", -1))
        prov["cmp_tiva_caseids_sha256"] = cmp_data.get("caseids_sha256")
    if intub_m is not None:
        prov["intubation_is_raw_candidate"] = bool(intub_m.get("is_raw_candidate"))
        prov["intubation_n_cases"] = int(intub_m.get("n_cases", 0))
        prov["intubation_caseids_sha256"] = intub_m.get("caseids_sha256")
        prov["intubation_tiva_caseids_sha256"] = intub_m.get("tiva_caseids_sha256")
        prov["intubation_sevo_bis_caseids_sha256"] = intub_m.get("sevo_bis_caseids_sha256")
        prov["intubation_anchor_interval"] = intub_m.get("anchor_interval")
        prov["intubation_mech"] = intub_m.get("mech")
    return prov


_REQUIRED_REFERENCE_PROV_KEYS: tuple[str, ...] = (
    "source_fingerprint",
    "selected_pulse_spec",
    "tiva_n_retained",
    "tiva_caseids_sha256",
    "tiva_maint_n",
    "tiva_maint_caseids_sha256",
    "sevo_n_retained",
    "sevo_ind_caseids_sha256",
    "sevo_ext_n",
    "sevo_caseids_sha256",
    "sevo_ext_maint_n",
    "sevo_maint_caseids_sha256",
    "intubation_n_cases",
    "intubation_caseids_sha256",
    "intubation_anchor_interval",
)


def reference_file_sha256(ref_path: Path = CALIBRATION_REFERENCE_JSON) -> str | None:
    """Return full SHA-256 hex digest of the calibration reference file bytes, or None if absent."""
    if not ref_path.exists():
        return None
    return hashlib.sha256(ref_path.read_bytes()).hexdigest()


def load_calibration_reference(
    ref_path: Path = CALIBRATION_REFERENCE_JSON,
    *,
    require_frozen: bool = False,
) -> dict[str, Any]:
    """Load the immutable calibration reference artifact (never ratcheted by target_suite_baseline.json).

    When ``require_frozen=True`` (the production calibration default), raises ``FileNotFoundError``
    rather than silently falling back to historical pre-recalibration thresholds (-7.72 bpm, 6.393).
    """
    default_ref: dict[str, Any] = {
        "source": "historical_default",
        "reference_file_sha256": None,
        "active_tiva_peak_30s_hr_bias": float(HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS),
        "active_intubation_objective": float(HISTORICAL_FROZEN_INTUBATION_OBJECTIVE),
        "historical_tiva_peak_30s_hr_bias": float(HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS),
        "historical_intubation_objective": float(HISTORICAL_FROZEN_INTUBATION_OBJECTIVE),
        "cohort_provenance": None,
    }
    if not ref_path.exists():
        if require_frozen:
            raise FileNotFoundError(
                f"Frozen calibration reference is required for production calibration but missing: {ref_path} "
                "(run target_suite.py --freeze-reference or pass --allow-historical-reference explicitly)"
            )
        return default_ref
    raw_bytes = ref_path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = json.loads(raw_bytes.decode("utf-8"))
    peak_hr = _as_float(raw.get("active_tiva_peak_30s_hr_bias"))
    intub_obj = _as_float(raw.get("active_intubation_objective"))
    if not math.isfinite(peak_hr) or not math.isfinite(intub_obj):
        raise ValueError(f"Invalid non-finite active thresholds in calibration reference {ref_path}")
    return {
        "source": str(ref_path.name),
        "reference_file_sha256": file_sha,
        "reference_id": raw.get("reference_id"),
        "created": raw.get("created"),
        "active_tiva_peak_30s_hr_bias": peak_hr,
        "active_intubation_objective": intub_obj,
        "historical_tiva_peak_30s_hr_bias": float(HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS),
        "historical_intubation_objective": float(HISTORICAL_FROZEN_INTUBATION_OBJECTIVE),
        "cohort_provenance": raw.get("cohort_provenance"),
        "note": raw.get("note"),
    }


def verify_production_reference(
    ref_path: Path = CALIBRATION_REFERENCE_JSON,
    *,
    tiva_ids: Iterable[int] | None = None,
    tiva_maint_ids: Iterable[int] | None = None,
    sevo_ind_ids: Iterable[int] | None = None,
    sevo_ext_ids: Iterable[int] | None = None,
    sevo_maint_ids: Iterable[int] | None = None,
    tiva_json: Path = TIVA_JSON,
    sevo_json: Path = SEVO_JSON,
    intub_json: Path | None = None,
    check_source_fingerprint: bool = False,
) -> dict[str, Any]:
    """Strict production preflight for sensitivity, GN fitting, SVD, and CV.

    Verifies the frozen calibration reference exists, carries complete provenance, and matches
    live retained induction/maintenance cohort manifests, replay settings (dt=1, default overrides),
    approved pulse spec, optional intubation artifact, and optional source fingerprint.
    """
    ref = load_calibration_reference(ref_path, require_frozen=True)
    ref_prov = ref.get("cohort_provenance")
    if not isinstance(ref_prov, dict):
        raise ValueError(f"Calibration reference {ref_path} is missing required cohort_provenance block")
    missing_keys = [k for k in _REQUIRED_REFERENCE_PROV_KEYS if ref_prov.get(k) is None]
    if missing_keys:
        raise ValueError(f"Calibration reference {ref_path} missing required provenance key(s): {missing_keys}")

    errs: list[str] = []
    if ref_prov.get("selected_pulse_spec") != current_pulse_spec():
        errs.append(
            f"selected_pulse_spec mismatch: ref={ref_prov.get('selected_pulse_spec')!r} != current={current_pulse_spec()!r}"
        )
    if check_source_fingerprint:
        cur_src_fp = compute_source_fingerprint()
        if ref_prov.get("source_fingerprint") != cur_src_fp:
            errs.append(
                f"source_fingerprint mismatch: ref={ref_prov.get('source_fingerprint')!r} != current={cur_src_fp!r}"
            )

    def _chk_ids(label: str, ids: Iterable[int] | None, n_key: str, hash_key: str) -> None:
        if ids is None:
            return
        uniq = {int(c) for c in ids}
        if len(uniq) != int(ref_prov[n_key]):
            errs.append(f"{label} count={len(uniq)} != ref {n_key}={ref_prov[n_key]}")
        h = cohort_caseids_sha256(uniq)
        if h != ref_prov[hash_key]:
            errs.append(f"{label} hash={h!r} != ref {hash_key}={ref_prov[hash_key]!r}")

    _chk_ids("TIVA induction", tiva_ids, "tiva_n_retained", "tiva_caseids_sha256")
    _chk_ids("TIVA maintenance", tiva_maint_ids, "tiva_maint_n", "tiva_maint_caseids_sha256")
    _chk_ids("Sevo induction", sevo_ind_ids, "sevo_n_retained", "sevo_ind_caseids_sha256")
    _chk_ids("Sevo extended", sevo_ext_ids, "sevo_ext_n", "sevo_caseids_sha256")
    _chk_ids("Sevo maintenance", sevo_maint_ids, "sevo_ext_maint_n", "sevo_maint_caseids_sha256")

    for lbl, jp in (("vitaldb_tiva.json", tiva_json), ("vitaldb_sevo.json", sevo_json)):
        if jp.exists():
            errs.extend(_replay_settings_issues(lbl, json.loads(jp.read_text(encoding="utf-8"))))

    cand_intub = intub_json if intub_json is not None else (INTUB_FIT_DIR / "current.json")
    if cand_intub.exists():
        im = extract_intubation_metrics(cand_intub)
        if im is None or not im.get("is_raw_candidate"):
            errs.append(f"{cand_intub.name} is not a raw candidate intubation replay")
        else:
            if im.get("has_duplicate_rows"):
                errs.append(f"{cand_intub.name} contains duplicate rows")
            if im.get("stored_hash_mismatch"):
                errs.append(f"{cand_intub.name} stored caseids_sha256 disagrees with rows")
            if int(im["n_cases"]) != int(ref_prov["intubation_n_cases"]):
                errs.append(f"{cand_intub.name} n_cases={im['n_cases']} != ref {ref_prov['intubation_n_cases']}")
            if im.get("caseids_sha256") != ref_prov.get("intubation_caseids_sha256"):
                errs.append(
                    f"{cand_intub.name} caseids_sha256={im.get('caseids_sha256')!r} != ref {ref_prov.get('intubation_caseids_sha256')!r}"
                )
            ref_anc = _as_float(ref_prov.get("intubation_anchor_interval"))
            cur_anc = _as_float(im.get("anchor_interval"))
            if not math.isfinite(cur_anc) or not math.isfinite(ref_anc) or abs(cur_anc - ref_anc) > 1e-6:
                errs.append(f"{cand_intub.name} anchor_interval={cur_anc!r} != ref {ref_anc!r}")
            errs.extend(_validate_intubation_mech(im.get("mech")))

    if errs:
        raise ValueError(
            f"Production calibration reference preflight failed ({ref_path}): " + "; ".join(errs)
        )
    return ref


def evaluate_suite(
    *,
    tiva_json: Path = TIVA_JSON,
    sevo_json: Path = SEVO_JSON,
    cmp_vdb_json: Path = CMP_VDB_JSON,
    intub_json: Path | None = None,
    hemo_overrides: dict[str, Any] | None = None,
    workers: int = 12,
    baseline: dict[str, Any] | None = None,
    ref_path: Path = CALIBRATION_REFERENCE_JSON,
) -> dict[str, Any]:
    del baseline  # Immutable calibration_reference.json governs active thresholds; baseline never ratchets limits.
    tiva_raw = json.loads(tiva_json.read_text(encoding="utf-8"))
    sevo_raw = json.loads(sevo_json.read_text(encoding="utf-8"))
    cmp_data = json.loads(cmp_vdb_json.read_text(encoding="utf-8"))
    tiva_m = extract_vitaldb_tiva_metrics(tiva_raw)
    sevo_m = extract_vitaldb_sevo_metrics(sevo_raw)
    cmp_m = cmp_data["models"]["anasim_default"]
    cmp_bias = float(cmp_m["ind_map_err"]["pt"])
    cmp_read_sd = float(cmp_m.get("read_sd", float("nan")))
    lit = evaluate_anasim_literature(hemo_overrides=hemo_overrides, workers=workers, include_sevo=True)
    intub_m = extract_intubation_metrics(intub_json) if intub_json is not None else None
    ref = load_calibration_reference(ref_path)
    cohort_prov = extract_cohort_provenance(tiva_raw, sevo_raw, cmp_data, intub_m)

    j_tiva = float(lit["tiva_summary"]["J_lit"] + tiva_m["J_TIVA_vitaldb"])
    j_sevo = float(lit["sevo_summary"]["J_lit"] + sevo_m["J_sevo_vitaldb"])

    # Evaluate target-suite guardrails using immutable active references from calibration_reference.json.
    prop_hr = lit.get("prop_only_hr_summary")
    base_peak = float(ref["active_tiva_peak_30s_hr_bias"])
    base_iobj = float(ref["active_intubation_objective"])
    _, tiva_checks = evaluate_tiva_guardrails(
        tiva_m,
        lit_max_abs_z=float(lit["tiva_summary"]["max_abs_z"]),
        prop_only_hr_summary=prop_hr,
        sevo_ind_m=None,
        baseline_peak_30s_hr=base_peak,
        require_maint=True,
        require_pre_intub_hr=True,
    )
    _, sevo_checks = evaluate_sevo_guardrails(
        sevo_m,
        lit_max_abs_z=float(lit["sevo_summary"]["max_abs_z"]),
        require_ext_maint=True,
        require_pre_intub_hr=True,
    )
    checks: list[dict[str, Any]] = list(tiva_checks) + list(sevo_checks)

    def _add(name: str, val: float, ok: bool, tol: str) -> None:
        v = round(val, 3) if math.isfinite(val) else float("nan")
        checks.append({"target": name, "value": v, "pass": bool(ok and math.isfinite(val)), "tolerance": tol})

    _add("compare_vitaldb_tiva AnaSim bias", cmp_bias, _finite_abs_le(cmp_bias, 3.0), "±3 mmHg")

    def _newest_mtime(paths: Iterable[Path]) -> float:
        return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)

    stale_inputs: list[str] = []
    for lbl, p, src_paths in (
        ("vitaldb_tiva.json", tiva_json, TIVA_SOURCE_PATHS),
        ("vitaldb_sevo.json", sevo_json, SEVO_SOURCE_PATHS),
        ("compare_vitaldb_tiva.json", cmp_vdb_json, CMP_TIVA_SOURCE_PATHS),
    ):
        newest_src = _newest_mtime(src_paths)
        if p.exists() and p.stat().st_mtime + 1.0 < newest_src:
            stale_inputs.append(lbl)

    provenance_mismatches: list[str] = []
    provenance_mismatches.extend(_replay_settings_issues("vitaldb_tiva.json", tiva_raw))
    provenance_mismatches.extend(_replay_settings_issues("vitaldb_sevo.json", sevo_raw))
    cmp_n = int(cohort_prov.get("cmp_tiva_n", -1))
    if cmp_n != int(tiva_m["n_retained"]):
        provenance_mismatches.append(
            f"compare_vitaldb_tiva n={cmp_n} != vitaldb_tiva n={int(tiva_m['n_retained'])}"
        )
    cmp_hash = cohort_prov.get("cmp_tiva_caseids_sha256")
    if not cmp_hash or cmp_hash != cohort_prov["tiva_caseids_sha256"]:
        provenance_mismatches.append(
            f"compare_vitaldb_tiva caseids_sha256={cmp_hash!r} != vitaldb_tiva {cohort_prov['tiva_caseids_sha256']!r}"
        )
    if intub_m is not None:
        if intub_m.get("has_duplicate_rows"):
            provenance_mismatches.append("intubation artifact contains duplicate (cohort, caseid) rows")
        if intub_m.get("stored_hash_mismatch"):
            provenance_mismatches.append("intubation stored caseids_sha256 disagrees with recomputed rows hash")
        if not intub_m.get("caseids_sha256"):
            provenance_mismatches.append("intubation artifact missing recomputed caseids_sha256")
        anc = intub_m.get("anchor_interval")
        if anc is None or not math.isfinite(_as_float(anc)):
            provenance_mismatches.append("intubation artifact missing finite anchor_interval")
        if intub_m.get("is_raw_candidate"):
            if intub_m.get("tiva_caseids_sha256") != cohort_prov["tiva_caseids_sha256"]:
                provenance_mismatches.append(
                    f"intubation tiva_caseids_sha256={intub_m.get('tiva_caseids_sha256')!r} != vitaldb_tiva {cohort_prov['tiva_caseids_sha256']!r}"
                )
            if intub_m.get("sevo_bis_caseids_sha256") != cohort_prov["sevo_ind_caseids_sha256"]:
                provenance_mismatches.append(
                    f"intubation sevo_bis_caseids_sha256={intub_m.get('sevo_bis_caseids_sha256')!r} != vitaldb_sevo {cohort_prov['sevo_ind_caseids_sha256']!r}"
                )
            provenance_mismatches.extend(_validate_intubation_mech(intub_m.get("mech")))
        else:
            provenance_mismatches.append("intubation artifact is a CV summary rather than a raw candidate replay")
    ref_prov = ref.get("cohort_provenance")
    if isinstance(ref_prov, dict):
        for key in (
            "tiva_n_retained",
            "tiva_caseids_sha256",
            "tiva_maint_n",
            "tiva_maint_caseids_sha256",
            "sevo_n_retained",
            "sevo_ind_caseids_sha256",
            "sevo_ext_n",
            "sevo_caseids_sha256",
            "sevo_ext_maint_n",
            "sevo_maint_caseids_sha256",
            "cmp_tiva_n",
            "cmp_tiva_caseids_sha256",
            "intubation_n_cases",
            "intubation_caseids_sha256",
            "intubation_tiva_caseids_sha256",
            "intubation_sevo_bis_caseids_sha256",
            "selected_pulse_spec",
        ):
            if key in ref_prov and cohort_prov.get(key) != ref_prov.get(key):
                provenance_mismatches.append(
                    f"ref {key}={ref_prov.get(key)!r} != current {cohort_prov.get(key)!r}"
                )
        if "intubation_anchor_interval" in ref_prov:
            ref_anc = _as_float(ref_prov.get("intubation_anchor_interval"))
            cur_anc = _as_float(cohort_prov.get("intubation_anchor_interval"))
            if not math.isfinite(cur_anc) or not math.isfinite(ref_anc) or abs(cur_anc - ref_anc) > 1e-6:
                provenance_mismatches.append(
                    f"ref intubation_anchor_interval={ref_anc!r} != current {cur_anc!r}"
                )

    intub_stale = False
    if intub_m is None:
        _add(
            "Post-intubation objective",
            math.nan,
            False,
            f"<= {base_iobj * 1.10:.2f} (MISSING intub JSON)",
        )
    else:
        iobj = float(intub_m["objective"])
        newest_intub_src = _newest_mtime(INTUB_SOURCE_PATHS)
        if intub_json is not None and intub_json.exists() and newest_intub_src > 0.0:
            intub_stale = intub_json.stat().st_mtime + 1.0 < newest_intub_src
        ok_intub = (
            math.isfinite(iobj)
            and math.isfinite(base_iobj)
            and iobj <= base_iobj * 1.10
            and not intub_stale
        )
        tol_str = f"<= {base_iobj * 1.10:.2f}" + (" (STALE intub JSON)" if intub_stale else "")
        _add("Post-intubation objective", iobj, ok_intub, tol_str)

    n_prov_issues = float(len(stale_inputs) + len(provenance_mismatches))
    issue_notes = stale_inputs + provenance_mismatches
    prov_tol = "0 stale/mismatched inputs" + (f" ({'; '.join(issue_notes)})" if issue_notes else "")
    _add("Input freshness & provenance", n_prov_issues, n_prov_issues == 0.0, prov_tol)

    ref_sha256 = (
        hashlib.sha256(ref_path.read_bytes()).hexdigest()
        if (ref_path.is_file() and ref.get("source") not in ("historical", "historical_default"))
        else None
    )

    return sanitize_json({
        "generated": utc_date(),
        "J_TIVA": round(j_tiva, 3),
        "J_sevo": round(j_sevo, 3),
        "reference_source": ref["source"],
        "reference_sha256": ref_sha256,
        "active_tiva_peak_30s_hr_bias": round(base_peak, 3),
        "active_intubation_objective": round(base_iobj, 3),
        "historical_tiva_peak_30s_hr_bias": HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS,
        "historical_intubation_objective": HISTORICAL_FROZEN_INTUBATION_OBJECTIVE,
        "cohort_provenance": cohort_prov,
        "intubation_stale": intub_stale,
        "stale_inputs": stale_inputs,
        "provenance_mismatches": provenance_mismatches,
        "vitaldb_tiva": tiva_m,
        "vitaldb_sevo": sevo_m,
        "compare_vitaldb_tiva_bias": round(cmp_bias, 3),
        "compare_vitaldb_tiva_read_sd": round(cmp_read_sd, 3),
        "intubation": intub_m,
        "literature_tiva_summary": lit["tiva_summary"],
        "literature_sevo_summary": lit["sevo_summary"],
        "co_sv_hr_summary": lit.get("co_sv_hr_summary"),
        "prop_only_hr_summary": prop_hr,
        "checks": checks,
        "known_misses": {
            "tiva_peak_30s_hr_err_bpm": round(tiva_m["hr_3_10m_peak30s"][0], 2),
            "lap_surg_rise_mod_vs_rec_mmhg": [round(x, 2) for x in tiva_m["lap_rise_mod_rec"]],
            "sevo_ext_maint_other_pos_mmhg": round(sevo_m["ext_maint_other_map"][0], 2),
        },
    })


def format_suite(res: dict[str, Any]) -> str:
    def _fmt(val: Any, spec: str, width: int = 0) -> str:
        fv = _as_float(val)
        if not math.isfinite(fv):
            return f"{'n/a':>{width}s}" if width else "n/a"
        return format(fv, spec)

    lines = [
        f"=== AnaSim Internal Target Suite ({res['generated']}) ===",
        f"J_TIVA = {_fmt(res['J_TIVA'], '.2f')}  (lit {_fmt(res['literature_tiva_summary']['J_lit'], '.2f')} + VitalDB {_fmt(res['vitaldb_tiva']['J_TIVA_vitaldb'], '.2f')})",
        f"J_sevo = {_fmt(res['J_sevo'], '.2f')}  (lit {_fmt(res['literature_sevo_summary']['J_lit'], '.2f')} + VitalDB {_fmt(res['vitaldb_sevo']['J_sevo_vitaldb'], '.2f')})",
        f"Reference ({res.get('reference_source', 'historical_default')}): "
        f"peak-30s HR active={_fmt(res.get('active_tiva_peak_30s_hr_bias'), '+.2f')} bpm "
        f"(historical {_fmt(res.get('historical_tiva_peak_30s_hr_bias'), '+.2f')}), "
        f"intubation active={_fmt(res.get('active_intubation_objective'), '.3f')} "
        f"(historical {_fmt(res.get('historical_intubation_objective'), '.3f')})",
        "",
        f"{'Target':<38s} {'Value':>9s} {'Status':>7s}  Tolerance",
    ]
    for c in res["checks"]:
        st = "PASS" if c["pass"] else "FAIL"
        lines.append(f"{c['target']:<38s} {_fmt(c['value'], '+9.2f', 9)} {st:>7s}  {c['tolerance']}")
    km = res["known_misses"]
    read_sd = _as_float(res.get("compare_vitaldb_tiva_read_sd"))
    if math.isfinite(read_sd):
        lines.append(f"\nVPC residual SD check (compare_vitaldb_tiva read_sd): {read_sd:.2f} mmHg")
    lines += [
        "",
        "Known misses (tracked, not gated):",
        f"  TIVA highest 30-s HR err (3-10 min): {_fmt(km['tiva_peak_30s_hr_err_bpm'], '+.2f')} bpm",
        f"  Laparoscopic surgical rise (mod vs rec): {_fmt(km['lap_surg_rise_mod_vs_rec_mmhg'][0], '.1f')} vs {_fmt(km['lap_surg_rise_mod_vs_rec_mmhg'][1], '.1f')} mmHg",
        f"  Sevo extended surgery other positions: {_fmt(km['sevo_ext_maint_other_pos_mmhg'], '+.2f')} mmHg",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="Re-run VitalDB TIVA, Sevo, compare_vitaldb_tiva, and intubation fit first.")
    ap.add_argument("--intub-name", default="current", help="Run name under validation/calibration/results/vitaldb_fit/ (falls back to vitaldb_intubation_cv.json).")
    ap.add_argument("--intub-json", type=Path, default=None, help="Explicit intubation fit or CV JSON path.")
    ap.add_argument("--override", type=str, default=None, help="JSON dict of HemodynamicConfig overrides for literature replay.")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--reference-json", type=Path, default=CALIBRATION_REFERENCE_JSON, help="Immutable calibration reference JSON path.")
    ap.add_argument("--freeze-reference", action="store_true", help="Write immutable calibration_reference.json from current fresh, cohort-matched inputs (refuses overwrite unless --overwrite-reference).")
    ap.add_argument("--overwrite-reference", action="store_true", help="Allow --freeze-reference to replace an existing reference JSON.")
    ap.add_argument("--reference-id", type=str, default="recalibration_v2", help="Identifier written into calibration_reference.json under --freeze-reference.")
    ap.add_argument("--save-baseline", action="store_true", help="Write approved frozen baseline JSON (requires all checks to pass unless --force-save-baseline).")
    ap.add_argument("--force-save-baseline", action="store_true", help="Allow --save-baseline even when a guardrail fails (diagnostic only).")
    ap.add_argument("--allow-fail", action="store_true", help="Exit 0 even when one or more checks fail (diagnostic inspection).")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    hemo_overrides = json.loads(args.override) if args.override else None
    if args.run and hemo_overrides:
        raise SystemExit("--override cannot be combined with --run (VitalDB CLIs use frozen defaults)")
    if (args.save_baseline or args.freeze_reference) and hemo_overrides:
        raise SystemExit("--save-baseline/--freeze-reference cannot be combined with --override (would mix overridden literature with cached VitalDB)")

    if args.run:
        py = sys.executable
        cmp_py = str(REPO_ROOT / "validation" / "comparison" / ".venv" / "bin" / "python")
        subprocess.run([py, "-m", "validation.vitaldb.vitaldb_tiva", "--workers", str(args.workers)], check=True)
        subprocess.run([py, "-m", "validation.vitaldb.vitaldb_sevo", "--workers", str(args.workers)], check=True)
        subprocess.run(
            [cmp_py, str(REPO_ROOT / "validation" / "comparison" / "compare_vitaldb_tiva.py"), "--workers", str(args.workers)],
            check=True,
        )
        from anasim.physiology import disturbances as _dist
        mech_json = json.dumps({"pulse": {"stretch": _dist.CLINICAL_STRETCH, "intensity": _dist.CLINICAL_INTENSITY}})
        subprocess.run(
            [
                py, "-m", "validation.calibration.vitaldb_intubation_fit", "run",
                "--name", args.intub_name, "--mech", mech_json, "--workers", str(args.workers),
            ],
            check=True,
        )

    if args.intub_json is not None:
        intub_path = args.intub_json
    else:
        cand_path = INTUB_FIT_DIR / f"{args.intub_name}.json"
        intub_path = cand_path if cand_path.exists() else INTUB_CV_JSON

    if args.freeze_reference:
        if args.reference_json.exists() and not args.overwrite_reference:
            raise SystemExit(
                f"Refusing to overwrite immutable reference {args.reference_json} without --overwrite-reference"
            )
        # Evaluate against historical default first so we verify freshness and cohort consistency cleanly.
        res_pre = evaluate_suite(
            intub_json=intub_path,
            hemo_overrides=None,
            workers=args.workers,
            ref_path=args.reference_json.with_name("__nonexistent_ref__.json"),
        )
        if res_pre.get("stale_inputs") or res_pre.get("intubation_stale"):
            raise SystemExit(
                f"Refusing --freeze-reference on stale inputs: stale={res_pre.get('stale_inputs')}, intub_stale={res_pre.get('intubation_stale')}"
            )
        if res_pre.get("intubation") is None or not res_pre["intubation"].get("is_raw_candidate"):
            raise SystemExit("Refusing --freeze-reference without a raw post-intubation candidate JSON (CV summaries excluded)")
        if res_pre.get("provenance_mismatches"):
            raise SystemExit(
                f"Refusing --freeze-reference with provenance mismatches: {res_pre['provenance_mismatches']}"
            )
        ref_payload = sanitize_json({
            "reference_id": args.reference_id,
            "created": utc_date(),
            "cohort_provenance": res_pre["cohort_provenance"],
            "active_tiva_peak_30s_hr_bias": round(float(res_pre["vitaldb_tiva"]["hr_3_10m_peak30s"][0]), 3),
            "active_intubation_objective": round(float(res_pre["intubation"]["objective"]), 3),
            "historical_tiva_peak_30s_hr_bias": HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS,
            "historical_intubation_objective": HISTORICAL_FROZEN_INTUBATION_OBJECTIVE,
            "note": (
                "Immutable non-regression reference frozen on the active calibration cohort. "
                "Target-suite baseline saves never modify this file."
            ),
        })
        write_json_atomic(args.reference_json, ref_payload)
        print(f"Froze immutable calibration reference to {args.reference_json}")

    res = evaluate_suite(
        intub_json=intub_path,
        hemo_overrides=hemo_overrides,
        workers=args.workers,
        ref_path=args.reference_json,
    )
    print(format_suite(res))
    all_pass = all(bool(c["pass"]) for c in res["checks"])
    if res.get("stale_inputs"):
        print(f"\nERROR: stale VitalDB/comparison JSON(s) older than physiology source: {', '.join(res['stale_inputs'])}")
    if res.get("provenance_mismatches"):
        print(f"\nERROR: cohort provenance mismatches: {'; '.join(res['provenance_mismatches'])}")

    if args.out is not None:
        write_json_atomic(args.out, res)
    if args.save_baseline:
        if (res.get("stale_inputs") or res.get("intubation_stale") or res.get("provenance_mismatches")) and not args.force_save_baseline:
            raise SystemExit("Refusing --save-baseline because inputs are stale or fail provenance checks.")
        if not all_pass and not args.force_save_baseline:
            raise SystemExit("Refusing --save-baseline because one or more guardrail checks failed.")
        write_json_atomic(BASELINE_JSON, res)
        print(f"\nSaved approved baseline to {BASELINE_JSON}")
    if not all_pass and not args.allow_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
