"""Internal hemodynamic calibration target suite.

Evaluates all calibration targets and no-regression guardrails against either existing
result JSONs (default) or freshly run replays (--run), computes combined J_TIVA and
J_sevo composite scores, and optionally records/checks a frozen baseline snapshot.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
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
from validation.stats import sanitize_json, utc_date  # noqa: E402
from validation.vitaldb.vitaldb_replay import estimate  # noqa: E402
from validation.vitaldb.vitaldb_replay import fit as fit_mixed  # noqa: E402

TIVA_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_tiva.json"
SEVO_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_sevo.json"
CMP_VDB_JSON = REPO_ROOT / "validation" / "comparison" / "results" / "compare_vitaldb_tiva.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
INTUB_FIT_DIR = RESULTS_DIR / "vitaldb_fit"
INTUB_CV_JSON = RESULTS_DIR / "vitaldb_intubation_cv.json"
BASELINE_JSON = RESULTS_DIR / "target_suite_baseline.json"

TAU_V = 2.0  # Discrepancy term for VitalDB targets (mmHg or bpm)
# Pre-recalibration frozen VitalDB TIVA 3-10 min peak-30s HR bias (bpm) and
# 795-case VitalDB post-intubation objective. Preserved as immutable historical
# non-regression references so re-freezing baselines cannot relax or circularize them.
HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS = -7.72
HISTORICAL_FROZEN_INTUBATION_OBJECTIVE = 6.393
HEMO_CONFIG_PATH = REPO_ROOT / "anasim" / "physiology" / "hemo_config.py"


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
    hr_peak_m, hr_peak_se = _mean_se([r["hr"]["peak_error"] for r in untreated if "hr" in r])
    pre_hr_m, pre_hr_se = _mean_se([r["pre_intub_hr_error"] for r in untreated if r.get("pre_intub_hr_error") is not None])

    # Surgery: untreated open supine (n=91) & laparoscopic rise (known miss)
    paired_open = [
        r for r in untreated
        if r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Open, supine"
    ]
    open_map_m, open_map_se = _mean_se([
        r["maintenance"]["map"]["predicted"] - r["maintenance"]["map"]["observed"] for r in paired_open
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
    for r in untreated:
        if r.get("maintenance"):
            m_val = r["maintenance"]["map"]
            if isinstance(m_val, dict):
                err = float(m_val["predicted"] - m_val["observed"])
            else:
                err = float(m_val)
            ext_rows.append({"procedure": r["procedure"], "map_err": err})
    for r in sevo_data.get("exclusions", []):
        mnb = r.get("maintenance_no_bis")
        if mnb and mnb.get("maintenance"):
            ext_rows.append({"procedure": mnb["procedure"], "map_err": float(mnb["maintenance"]["map"])})

    ext_all_m, ext_all_se = _mean_se([r["map_err"] for r in ext_rows])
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
        return {
            "source": str(intub_path.name),
            "n_cases": len(rows),
            "objective": round(obj, 3),
            "tiva_hr_min0": summ["tiva"]["hr_by_min_from_intubation_untreated"][0][0],
            "tiva_map_min1": summ["tiva"]["map_by_min_from_intubation"][1][0],
            "sevo_map_min1": summ["sevo"]["map_by_min_from_intubation"][1][0],
        }
    if "oof_selected_objective" in data and "oof_selected_summary" in data:
        summ = data["oof_selected_summary"]
        return {
            "source": str(intub_path.name),
            "n_cases": int(data.get("n_cases", 0)),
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
    expected_hr_arms = set(PROP_ONLY_HR_BENCHMARKS)
    expected_hr_weight = float(sum(w for _, w in PROP_ONLY_HR_BENCHMARKS.values()))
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
                abs(_as_float(a.get("weight")) - PROP_ONLY_HR_BENCHMARKS[str(a["arm_id"])][1]) <= 1e-3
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


def evaluate_suite(
    *,
    tiva_json: Path = TIVA_JSON,
    sevo_json: Path = SEVO_JSON,
    cmp_vdb_json: Path = CMP_VDB_JSON,
    intub_json: Path | None = None,
    hemo_overrides: dict[str, Any] | None = None,
    workers: int = 12,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tiva_m = extract_vitaldb_tiva_metrics(json.loads(tiva_json.read_text(encoding="utf-8")))
    sevo_m = extract_vitaldb_sevo_metrics(json.loads(sevo_json.read_text(encoding="utf-8")))
    cmp_data = json.loads(cmp_vdb_json.read_text(encoding="utf-8"))
    cmp_m = cmp_data["models"]["anasim_default"]
    cmp_bias = float(cmp_m["ind_map_err"]["pt"])
    cmp_read_sd = float(cmp_m.get("read_sd", float("nan")))
    lit = evaluate_anasim_literature(hemo_overrides=hemo_overrides, workers=workers, include_sevo=True)
    intub_m = extract_intubation_metrics(intub_json) if intub_json is not None else None

    j_tiva = float(lit["tiva_summary"]["J_lit"] + tiva_m["J_TIVA_vitaldb"])
    j_sevo = float(lit["sevo_summary"]["J_lit"] + sevo_m["J_sevo_vitaldb"])

    # Evaluate target-suite guardrails using the single shared fail-closed evaluators.
    # Preserve the historical pre-recalibration peak-30s HR reference so re-freezing cannot relax it.
    prop_hr = lit.get("prop_only_hr_summary")
    base_peak = HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS
    if baseline and "vitaldb_tiva" in baseline and "hr_3_10m_peak30s" in baseline["vitaldb_tiva"]:
        cand_pk = _as_float(baseline["vitaldb_tiva"]["hr_3_10m_peak30s"][0])
        if math.isfinite(cand_pk):
            base_peak = max(base_peak, cand_pk)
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
    intub_stale = False
    if intub_m is not None:
        iobj = float(intub_m["objective"])
        prior_iobj = (
            _as_float(baseline["intubation"]["objective"])
            if (baseline and baseline.get("intubation"))
            else math.nan
        )
        base_iobj = (
            min(HISTORICAL_FROZEN_INTUBATION_OBJECTIVE, prior_iobj)
            if math.isfinite(prior_iobj)
            else HISTORICAL_FROZEN_INTUBATION_OBJECTIVE
        )
        if intub_json is not None and intub_json.exists() and HEMO_CONFIG_PATH.exists():
            intub_stale = intub_json.stat().st_mtime + 1.0 < HEMO_CONFIG_PATH.stat().st_mtime
        ok_intub = (
            math.isfinite(iobj)
            and math.isfinite(base_iobj)
            and iobj <= base_iobj * 1.10
            and not intub_stale
        )
        tol_str = f"<= {base_iobj * 1.10:.2f}" + (" (STALE intub JSON)" if intub_stale else "")
        _add("Post-intubation objective", iobj, ok_intub, tol_str)

    return sanitize_json({
        "generated": utc_date(),
        "J_TIVA": round(j_tiva, 3),
        "J_sevo": round(j_sevo, 3),
        "historical_tiva_peak_30s_hr_bias": HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS,
        "historical_intubation_objective": HISTORICAL_FROZEN_INTUBATION_OBJECTIVE,
        "intubation_stale": intub_stale,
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
    ap.add_argument("--save-baseline", action="store_true", help="Write frozen baseline JSON.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    hemo_overrides = json.loads(args.override) if args.override else None
    if args.run and hemo_overrides:
        raise SystemExit("--override cannot be combined with --run (VitalDB CLIs use frozen defaults)")
    if args.save_baseline and hemo_overrides:
        raise SystemExit("--save-baseline cannot be combined with --override (would mix overridden literature with cached VitalDB)")

    if args.run:
        py = sys.executable
        cmp_py = str(REPO_ROOT / "validation" / "comparison" / ".venv" / "bin" / "python")
        subprocess.run([py, "-m", "validation.vitaldb.vitaldb_tiva", "--workers", str(args.workers)], check=True)
        subprocess.run([py, "-m", "validation.vitaldb.vitaldb_sevo", "--workers", str(args.workers)], check=True)
        subprocess.run([cmp_py, "validation/comparison/compare_vitaldb_tiva.py", "--workers", str(args.workers)], check=True)
        from anasim.physiology import disturbances as _dist
        mech_json = json.dumps({"pulse": {"stretch": _dist.CLINICAL_STRETCH, "intensity": _dist.CLINICAL_INTENSITY}})
        subprocess.run(
            [
                py, "-m", "validation.calibration.vitaldb_intubation_fit", "run",
                "--name", args.intub_name, "--mech", mech_json, "--workers", str(args.workers),
            ],
            check=True,
        )

    # Always load existing baseline (if present) so historical non-regression references
    # (peak-30s HR and post-intubation objective) are never circularized under --save-baseline.
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8")) if BASELINE_JSON.exists() else None
    if args.intub_json is not None:
        intub_path = args.intub_json
    else:
        cand_path = INTUB_FIT_DIR / f"{args.intub_name}.json"
        intub_path = cand_path if cand_path.exists() else INTUB_CV_JSON
    res = evaluate_suite(intub_json=intub_path, hemo_overrides=hemo_overrides, workers=args.workers, baseline=baseline)
    print(format_suite(res))

    if args.save_baseline:
        BASELINE_JSON.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_JSON.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nSaved frozen baseline to {BASELINE_JSON}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
