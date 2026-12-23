"""One-at-a-time (±25%) signed sensitivity analysis for AnaSim TIVA and sevoflurane calibration.

Evaluates parameter identifiability and local optimality across the TIVA and sevoflurane suites:
- Perturbs all 26 TIVA and surgical-stimulus parameters (splitting propofol age tables into
  all-age baseline vs elderly excess above age 65, stepping boundary parameter
  hr_feedback_anesthetic_depression = 1.0 downward only to 0.75, stepping zero-valued
  sl_remi_sv by ±0.03, and including CLINICAL_STRETCH, CLINICAL_INTENSITY,
  CV_OPIOID_HR_C50, and stim_sustained_surgery tonic_svr_fraction) plus all 10 sevoflurane
  and overlap parameters.
- Outputs signed standardized shifts (delta / sqrt(SE^2 + tau^2) for literature arms,
  delta / sqrt(SE^2 + tau_V^2) for VitalDB targets, including Age >= 70 and HTN contrasts),
  plus J_TIVA and J_sevo local-optimality diagnostics.
- Supports two passes:
  - --mode quick: literature arms + VitalDB induction-only (fast, for retuning guidance).
  - --mode final: literature arms + VitalDB induction + full-surgery maintenance (91 untreated
    open supine TIVA cases; 171 untreated extended VitalDB sevoflurane maintenance cases).
    With --merge-quick, reuses exact induction and literature outputs from sensitivity_quick.json
    and evaluates only the full-surgery maintenance subsets plus _tonic_svr_fraction.

Writes validation/calibration/results/sensitivity_<mode>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.patient.pd import anesthesia as anesthesia_pd  # noqa: E402
from anasim.physiology import disturbances  # noqa: E402
from anasim.physiology.hemo_config import HemodynamicConfig  # noqa: E402
from validation.calibration.literature_runner import (  # noqa: E402
    TAU_PRIMARY,
    evaluate_anasim_literature,
)
from validation.calibration.target_suite import (  # noqa: E402
    TAU_V,
    _mean_se,
    extract_vitaldb_sevo_metrics,
    extract_vitaldb_tiva_metrics,
)
from validation.stats import sanitize_json, utc_date  # noqa: E402
from validation.vitaldb import vitaldb_data, vitaldb_sevo, vitaldb_tiva  # noqa: E402
from validation.vitaldb.vitaldb_data import CACHE, domain_cases, numeric_track  # noqa: E402
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    _case_duration_key,
    hemo_worker_init,
)

# Per-worker caches persist across perturbations in the ProcessPoolExecutor.
_WORKER_TRACK_CACHE: dict[str, tuple[Any, Any]] = {}
_WORKER_TRACK_CACHE_DIR: Path | None = None
_WORKER_BIS_LATENCY: dict[int, float] = {}
# Main-process bis_latency cache shared into worker tasks so each case computes latency once.
_BIS_LATENCY_CACHE: dict[int, float] = {}


def _cached_numeric_track(tid: str) -> tuple[Any, Any]:
    global _WORKER_TRACK_CACHE_DIR
    if _WORKER_TRACK_CACHE_DIR != vitaldb_data.CACHE:
        _WORKER_TRACK_CACHE.clear()
        _WORKER_TRACK_CACHE_DIR = vitaldb_data.CACHE
    cached = _WORKER_TRACK_CACHE.get(tid)
    if cached is None:
        cached = numeric_track(tid)
        _WORKER_TRACK_CACHE[tid] = cached
    return cached


def _eval_persistent_case(
    task: tuple[str, Any, float, dict[str, Any], bool, bool, float | None],
) -> tuple[dict[str, Any], float | None]:
    cohort, item, dt, ov, ind_only, maint_open, cached_lat = task
    hemo_worker_init(ov, CACHE, ind_only, maint_open)
    if cohort == "tiva":
        return vitaldb_tiva.evaluate(item, dt, track_loader=_cached_numeric_track), None
    cid = int(item[0]["caseid"])
    if cached_lat is not None:
        _WORKER_BIS_LATENCY[cid] = cached_lat
    res = vitaldb_sevo.evaluate(
        item, dt, track_loader=_cached_numeric_track, bis_latency_cache=_WORKER_BIS_LATENCY,
    )
    return res, _WORKER_BIS_LATENCY.get(cid)


def _run_pool_persistent(
    executor: ProcessPoolExecutor | None,
    cohort: str,
    pool: list[Any],
    dt: float,
    override: dict[str, Any],
    *,
    induction_only: bool = False,
    maint_open_supine: bool = False,
) -> list[dict[str, Any]]:
    is_sevo = cohort == "sevo"
    if executor is None:
        out: list[dict[str, Any]] = []
        for item in pool:
            cid = int(item[0]["caseid"])
            res, lat = _eval_persistent_case(
                (cohort, item, dt, override, induction_only, maint_open_supine, _BIS_LATENCY_CACHE.get(cid) if is_sevo else None)
            )
            if is_sevo and lat is not None:
                _BIS_LATENCY_CACHE[cid] = lat
            out.append(res)
        return out
    order = sorted(range(len(pool)), key=lambda idx: _case_duration_key(pool[idx]), reverse=True)
    tasks = [
        (
            cohort,
            pool[idx],
            dt,
            override,
            induction_only,
            maint_open_supine,
            _BIS_LATENCY_CACHE.get(int(pool[idx][0]["caseid"])) if is_sevo else None,
        )
        for idx in order
    ]
    ordered_res = list(executor.map(_eval_persistent_case, tasks, chunksize=1))
    out = [{}] * len(pool)
    for orig_idx, (res, lat) in zip(order, ordered_res, strict=True):
        if is_sevo and lat is not None:
            _BIS_LATENCY_CACHE[int(pool[orig_idx][0]["caseid"])] = lat
        out[orig_idx] = res
    return out

TIVA_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_tiva.json"
SEVO_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_sevo.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    domain: str  # "tiva" or "sevo"
    base_desc: str
    low_override: dict[str, Any] | None
    high_override: dict[str, Any] | None


def build_param_specs() -> list[ParamSpec]:
    """Construct all 26 TIVA + 10 sevoflurane perturbation specifications from current defaults."""
    cfg = HemodynamicConfig()

    def _pm25(key: str, label: str, domain: str, val: float, field: str | None = None) -> ParamSpec:
        f = key if field is None else field
        return ParamSpec(
            key=key,
            label=label,
            domain=domain,
            base_desc=f"{val:g}",
            low_override={f: val * 0.75},
            high_override={f: val * 1.25},
        )

    ht = list(cfg.prop_cv_half_time_by_age)
    ht_low = [[a, t * 0.75] for a, t in ht]
    ht_high = [[a, t * 1.25] for a, t in ht]
    # Elderly excess above young/middle baseline (10.5 min at age 65 -> 19.8 min at 77.5)
    base_ht = ht[-2][1]
    eld_excess = ht[-1][1] - base_ht
    ht_eld_low = [[a, t] for a, t in ht[:-1]] + [[ht[-1][0], base_ht + 0.75 * eld_excess]]
    ht_eld_high = [[a, t] for a, t in ht[:-1]] + [[ht[-1][0], base_ht + 1.25 * eld_excess]]

    pot = list(cfg.prop_cv_potency_by_age)
    pot_excess = pot[-1][1] - 1.0
    pot_low = [[pot[0][0], pot[0][1]], [pot[-1][0], 1.0 + 0.75 * pot_excess]]
    pot_high = [[pot[0][0], pot[0][1]], [pot[-1][0], 1.0 + 1.25 * pot_excess]]

    tiva_specs = [
        _pm25("emax_prop_tpr", "Propofol Emax,TPR", "tiva", cfg.emax_prop_tpr),
        _pm25("ec50_prop_sv", "Propofol EC50,SV", "tiva", cfg.ec50_prop_sv),
        _pm25("emax_prop_sv_typ", "Propofol Emax,SV", "tiva", cfg.emax_prop_sv_typ),
        _pm25("age_emax_sv", "Propofol SV age slope", "tiva", cfg.age_emax_sv),
        _pm25("emax_remi_tpr", "Remifentanil Emax,TPR", "tiva", cfg.emax_remi_tpr),
        _pm25("sl_remi_hr", "Remifentanil direct HR slope", "tiva", cfg.sl_remi_hr),
        ParamSpec(
            key="sl_remi_sv",
            label="Remifentanil direct SV slope",
            domain="tiva",
            base_desc="0.0 (±0.03)",
            low_override={"sl_remi_sv": -0.03},
            high_override={"sl_remi_sv": +0.03},
        ),
        _pm25("int_tpr", "Propofol-opioid TPR int.", "tiva", cfg.int_tpr),
        _pm25("int_hr", "Propofol-opioid HR int. Emax", "tiva", cfg.int_hr),
        _pm25("ec50_int_hr", "Propofol-opioid HR int. EC50", "tiva", cfg.ec50_int_hr),
        _pm25("int_sv", "Propofol-opioid SV int. Emax", "tiva", cfg.int_sv),
        _pm25("ec50_int_sv", "Propofol-opioid SV int. EC50", "tiva", cfg.ec50_int_sv),
        ParamSpec(
            key="prop_cv_half_time_base",
            label="Propofol CV t1/2 (all ages)",
            domain="tiva",
            base_desc=f"{ht[0][1]:g}..{ht[-1][1]:g} min",
            low_override={"prop_cv_half_time_by_age": ht_low},
            high_override={"prop_cv_half_time_by_age": ht_high},
        ),
        ParamSpec(
            key="prop_cv_half_time_elderly",
            label="Propofol CV t1/2 (elderly excess)",
            domain="tiva",
            base_desc=f"+{eld_excess:.1f} min",
            low_override={"prop_cv_half_time_by_age": ht_eld_low},
            high_override={"prop_cv_half_time_by_age": ht_eld_high},
        ),
        ParamSpec(
            key="prop_cv_potency_elderly",
            label="Propofol CV potency (age >=70)",
            domain="tiva",
            base_desc=f"{pot[-1][1]:.2f}x",
            low_override={"prop_cv_potency_by_age": pot_low},
            high_override={"prop_cv_potency_by_age": pot_high},
        ),
        _pm25("opioid_cv_half_time", "Opioid CV t1/2", "tiva", cfg.opioid_cv_half_time),
        _pm25("opioid_cv_saturation", "Opioid CV saturation", "tiva", cfg.opioid_cv_saturation),
        _pm25("remi_vagal_hr", "Opioid vagal bradycardia", "tiva", cfg.remi_vagal_hr),
        _pm25("remi_vagal_c50", "Opioid vagal EC50", "tiva", cfg.remi_vagal_c50),
        ParamSpec(
            key="hr_feedback_anesthetic_depression",
            label="Reflex tachycardia suppression",
            domain="tiva",
            base_desc="1.0 (downward 0.75 only)",
            low_override={"hr_feedback_anesthetic_depression": 0.75},
            high_override=None,
        ),
        _pm25("propofol_sympathetic_pooling", "Sympathetic venous pooling", "tiva", cfg.propofol_sympathetic_pooling),
        _pm25("propofol_baseline_sensitivity", "Baseline MAP sensitivity", "tiva", cfg.propofol_baseline_sensitivity),
        _pm25("_clinical_stretch", "Intubation decay stretch", "tiva", float(disturbances.CLINICAL_STRETCH)),
        _pm25("_clinical_intensity", "Intubation stimulus intensity", "tiva", float(disturbances.CLINICAL_INTENSITY)),
        _pm25("_cv_opioid_hr_c50", "Intubation opioid HR C50", "tiva", float(anesthesia_pd.CV_OPIOID_HR_C50)),
        _pm25(
            "_tonic_svr_fraction",
            "Sustained surgery tonic SVR",
            "tiva",
            float(disturbances.PROFILE_SPECS["stim_sustained_surgery"].tonic_svr_fraction),
        ),
    ]

    sevo_specs = [
        _pm25("ke0_sevo", "Sevoflurane ke0", "sevo", cfg.ke0_sevo),
        _pm25("sevo_emax_tpr", "Sevoflurane Emax,TPR", "sevo", cfg.sevo_emax_tpr),
        _pm25("sevo_ec50_tpr", "Sevoflurane EC50,TPR", "sevo", cfg.sevo_ec50_tpr),
        _pm25("sevo_gamma_tpr", "Sevoflurane gamma,TPR", "sevo", cfg.sevo_gamma_tpr),
        _pm25("sevo_emax_sv", "Sevoflurane Emax,SV", "sevo", cfg.sevo_emax_sv),
        _pm25("sevo_ec50_sv", "Sevoflurane EC50,SV", "sevo", cfg.sevo_ec50_sv),
        _pm25("sevo_emax_hr", "Sevoflurane Emax,HR", "sevo", cfg.sevo_emax_hr),
        _pm25("sevo_ec50_hr", "Sevoflurane EC50,HR", "sevo", cfg.sevo_ec50_hr),
        _pm25("prop_sevo_overlap_p", "Propofol-sevo overlap p", "sevo", cfg.prop_sevo_overlap_p),
        _pm25("sevo_opioid_tpr_overlap", "Sevo-opioid TPR overlap", "sevo", cfg.sevo_opioid_tpr_overlap),
    ]
    return tiva_specs + sevo_specs


def _load_retained_pools() -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any]]:
    tiva_raw = json.loads(TIVA_JSON.read_text(encoding="utf-8"))
    tiva_ids = {int(r["caseid"]) for r in tiva_raw["rows"]}
    tiva_maint_ids = {
        int(r["caseid"]) for r in tiva_raw["rows"]
        if not r["treated"] and r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Open, supine"
    }
    tiva_pool = [
        item for item in domain_cases(vitaldb_tiva.REQUIRED, open_supine_only=False, cache=CACHE)
        if vitaldb_tiva.eligible(*item) and int(item[0]["caseid"]) in tiva_ids
    ]
    tiva_maint_pool = [item for item in tiva_pool if int(item[0]["caseid"]) in tiva_maint_ids]

    sevo_raw = json.loads(SEVO_JSON.read_text(encoding="utf-8"))
    sevo_ind_ids = {int(r["caseid"]) for r in sevo_raw["rows"]}
    sevo_ext_ids = set(sevo_ind_ids)
    sevo_maint_ids = {
        int(r["caseid"]) for r in sevo_raw["rows"]
        if not r["treated"] and r.get("maintenance")
    }
    for r in sevo_raw.get("exclusions", []):
        if "maintenance_no_bis" in r:
            sevo_ext_ids.add(int(r["caseid"]))
            if r["maintenance_no_bis"].get("maintenance"):
                sevo_maint_ids.add(int(r["caseid"]))
    sevo_all = [
        item for item in domain_cases(vitaldb_sevo.REQUIRED, open_supine_only=False, cache=CACHE)
        if vitaldb_sevo.eligible(*item) and int(item[0]["caseid"]) in sevo_ext_ids
    ]
    sevo_ind_pool = [item for item in sevo_all if int(item[0]["caseid"]) in sevo_ind_ids]
    sevo_maint_pool = [item for item in sevo_all if int(item[0]["caseid"]) in sevo_maint_ids]
    return tiva_pool, sevo_ind_pool, sevo_all, tiva_maint_pool, sevo_maint_pool


def _eval_tiva_maint_only(
    override: dict[str, Any] | None,
    tiva_maint_pool: list[Any],
    executor: ProcessPoolExecutor,
) -> tuple[int, float, float, float, float]:
    res = _run_pool_persistent(
        executor, "tiva", tiva_maint_pool, 1.0, override or {},
        induction_only=False, maint_open_supine=True,
    )
    paired = [r for r in res if "exclusion" not in r and r.get("maintenance") and r.get("before_incision")]
    om, ose = _mean_se([r["maintenance"]["map"]["predicted"] - r["maintenance"]["map"]["observed"] for r in paired])
    rm, rse = _mean_se([
        (r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"])
        - (r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"])
        for r in paired
    ])
    return len(paired), om, ose, rm, rse


def _eval_sevo_maint_only(
    override: dict[str, Any] | None,
    sevo_maint_pool: list[Any],
    executor: ProcessPoolExecutor,
) -> tuple[int, float, float]:
    res = _run_pool_persistent(
        executor, "sevo", sevo_maint_pool, 1.0, override or {},
        induction_only=False,
    )
    ext: list[float] = []
    for r in res:
        if "exclusion" not in r and not r["treated"] and r.get("maintenance"):
            m = r["maintenance"]["map"]
            ext.append(float(m["predicted"] - m["observed"]) if isinstance(m, dict) else float(m))
        elif r.get("maintenance_no_bis") and r["maintenance_no_bis"].get("maintenance"):
            ext.append(float(r["maintenance_no_bis"]["maintenance"]["map"]))
    em, ese = _mean_se(ext)
    return len(ext), em, ese


def _eval_tiva_config(
    override: dict[str, Any] | None,
    tiva_pool: list[Any],
    sevo_ind_pool: list[Any],
    *,
    mode: str,
    workers: int,
    run_sevo_ind: bool = True,
    executor: ProcessPoolExecutor | None = None,
    fast_tiva_se: dict[str, Any] | None = None,
    fast_sevo_se: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ov = override or {}
    lit = evaluate_anasim_literature(
        hemo_overrides=ov or None, workers=min(12, workers), include_sevo=False, executor=executor,
    )
    ind_only = mode == "quick"
    tiva_res = _run_pool_persistent(
        executor, "tiva", tiva_pool, 1.0, ov,
        induction_only=ind_only,
        maint_open_supine=(not ind_only),
    )
    tiva_rows = [r for r in tiva_res if "exclusion" not in r]
    tiva_m = extract_vitaldb_tiva_metrics({"rows": tiva_rows}, fast_se_from=fast_tiva_se)

    sevo_ind_m = None
    if run_sevo_ind:
        sevo_res = _run_pool_persistent(
            executor, "sevo", sevo_ind_pool, 1.0, ov, induction_only=True,
        )
        sevo_rows = [r for r in sevo_res if "exclusion" not in r]
        sevo_ind_m = extract_vitaldb_sevo_metrics({"rows": sevo_rows, "exclusions": []}, fast_se_from=fast_sevo_se)

    j_tiva = float(lit["tiva_summary"]["J_lit"] + tiva_m["J_TIVA_vitaldb"])
    return {
        "J_TIVA": j_tiva,
        "J_TIVA_lit": float(lit["tiva_summary"]["J_lit"]),
        "J_TIVA_vdb": float(tiva_m["J_TIVA_vitaldb"]),
        "max_abs_z": float(lit["tiva_summary"]["max_abs_z"]),
        "lit_rows": {r["arm_id"]: {"model_pct": r["model_pct"], "obs_pct": r["observed_pct"], "se_pct": r["se_pct"], "z3": r["z_tau3"]} for r in lit["tiva_rows"]},
        "tiva_vdb": tiva_m,
        "sevo_ind_vdb": sevo_ind_m,
    }


def _eval_sevo_config(
    override: dict[str, Any] | None,
    sevo_pool: list[Any],
    *,
    mode: str,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
    fast_sevo_se: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ov = override or {}
    lit = evaluate_anasim_literature(
        hemo_overrides=ov or None, workers=workers, include_tiva=False, include_sevo=True, executor=executor,
    )
    ind_only = mode == "quick"
    sevo_res = _run_pool_persistent(
        executor, "sevo", sevo_pool, 1.0, ov,
        induction_only=ind_only,
    )
    rows = [r for r in sevo_res if "exclusion" not in r]
    excls = [r for r in sevo_res if "exclusion" in r]
    sevo_m = extract_vitaldb_sevo_metrics({"rows": rows, "exclusions": excls}, fast_se_from=fast_sevo_se)
    j_vdb = sevo_m["J_sevo_vitaldb"] if not ind_only else float(
        (sevo_m["induction_map"][0] ** 2) / (sevo_m["induction_map"][1] ** 2 + TAU_V**2)
    )
    j_sevo = float(lit["sevo_summary"]["J_lit"] + j_vdb)
    return {
        "J_sevo": j_sevo,
        "J_sevo_lit": float(lit["sevo_summary"]["J_lit"]),
        "J_sevo_vdb": j_vdb,
        "max_abs_z": float(lit["sevo_summary"]["max_abs_z"]),
        "lit_rows": {r["arm_id"]: {"model_pct": r["model_pct"], "obs_pct": r["observed_pct"], "se_pct": r["se_pct"], "z3": r["z_tau3"]} for r in lit["sevo_rows"]},
        "sevo_vdb": sevo_m,
    }


def _tiva_target_vector(res: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Return {target_name: (value, denominator)} for signed standardized shift heat map."""
    out: dict[str, tuple[float, float]] = {}
    # Per-arm literature targets
    lr = res["lit_rows"]
    for aid, r in lr.items():
        out[f"lit:{aid}"] = (float(r["model_pct"]), math.hypot(float(r["se_pct"]), TAU_PRIMARY))
    vm = res["tiva_vdb"]
    for pk, label in (
        ("1-2 min", "vdb:1-2m"),
        ("2-5 min", "vdb:2-5m"),
        ("5-10 min", "vdb:5-10m"),
        ("from 10 min", "vdb:>=10m"),
    ):
        val, se = vm["period_map"][pk]
        out[label] = (float(val), math.hypot(float(se), TAU_V))
    out["vdb:overall"] = (float(vm["overall_map"][0]), math.hypot(float(vm["overall_map"][1]), TAU_V))
    out["vdb:untreated"] = (float(vm["untreated_map"][0]), math.hypot(float(vm["untreated_map"][1]), TAU_V))
    # Age >= 70 vs <45 and hypertensive vs normotensive contrasts
    a70, a70_se = vm["subgroups"]["age_ge_70"]
    a45, a45_se = vm["subgroups"]["age_lt_45"]
    out["vdb:age>=70"] = (float(a70), math.hypot(float(a70_se), TAU_V))
    out["vdb:age70-lt45"] = (float(a70 - a45), math.hypot(math.hypot(a70_se, a45_se), TAU_V))
    htn, htn_se = vm["subgroups"]["hypertensive"]
    ntn, ntn_se = vm["subgroups"]["normotensive"]
    out["vdb:htn"] = (float(htn), math.hypot(float(htn_se), TAU_V))
    out["vdb:htn-ntn"] = (float(htn - ntn), math.hypot(math.hypot(htn_se, ntn_se), TAU_V))
    hr_m, hr_se = vm["hr_3_10m_median"]
    out["vdb:hr_3-10m"] = (float(hr_m), math.hypot(float(hr_se), TAU_V))
    hr_pk, hr_pk_se = vm["hr_3_10m_peak30s"]
    out["vdb:hr_peak30s"] = (float(hr_pk), math.hypot(float(hr_pk_se), TAU_V))
    if math.isfinite(vm["open_supine_maint_map"][0]):
        om, ose = vm["open_supine_maint_map"]
        out["vdb:maint_open"] = (float(om), math.hypot(float(ose), TAU_V))
        rm, rse = vm["open_supine_surg_rise_err"]
        out["vdb:surg_rise"] = (float(rm), math.hypot(float(rse), TAU_V))
    if res.get("sevo_ind_vdb") is not None:
        sm, sse = res["sevo_ind_vdb"]["induction_map"]
        out["vdb:sevo_ind"] = (float(sm), math.hypot(float(sse), TAU_V))
    return out


def _sevo_target_vector(res: dict[str, Any]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for aid, r in res["lit_rows"].items():
        out[f"lit:{aid}"] = (float(r["model_pct"]), math.hypot(float(r["se_pct"]), TAU_PRIMARY))
    sm = res["sevo_vdb"]
    im, ise = sm["induction_map"]
    out["vdb:sevo_ind"] = (float(im), math.hypot(float(ise), TAU_V))
    um, use = sm["untreated_induction_map"]
    out["vdb:sevo_ind_untreated"] = (float(um), math.hypot(float(use), TAU_V))
    if math.isfinite(sm["ext_maint_all_map"][0]):
        em, ese = sm["ext_maint_all_map"]
        out["vdb:sevo_ext_maint"] = (float(em), math.hypot(float(ese), TAU_V))
    return out


def _signed_shifts(base_vec: dict[str, tuple[float, float]], pert_vec: dict[str, tuple[float, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, (b_val, denom) in base_vec.items():
        if k in pert_vec and math.isfinite(b_val) and math.isfinite(pert_vec[k][0]) and denom > 0.0:
            out[k] = round((pert_vec[k][0] - b_val) / denom, 4)
    return out


def _tiva_guardrail_ok(base_res: dict[str, Any], cand_res: dict[str, Any]) -> bool:
    vm = cand_res["tiva_vdb"]
    bvm = base_res["tiva_vdb"]
    if abs(vm["overall_map"][0]) > 2.0:
        return False
    if max(abs(v[0]) for v in vm["subgroups"].values()) > 2.0:
        return False
    if abs(vm["untreated_map"][0]) > abs(bvm["untreated_map"][0]) + 0.15:
        return False
    if max(abs(v[0]) for v in vm["period_map"].values()) > 3.0:
        return False
    if abs(vm["hr_3_10m_median"][0]) > 2.0:
        return False
    if math.isfinite(vm["hr_pre_intub"][0]) and abs(vm["hr_pre_intub"][0]) > 2.5:
        return False
    if math.isfinite(vm["open_supine_maint_map"][0]):
        if abs(vm["open_supine_maint_map"][0]) > 3.0 or abs(vm["open_supine_surg_rise_err"][0]) > 3.0:
            return False
    if cand_res.get("sevo_ind_vdb") is not None and base_res.get("sevo_ind_vdb") is not None:
        if abs(cand_res["sevo_ind_vdb"]["induction_map"][0]) > 2.5:
            return False
        if abs(cand_res["sevo_ind_vdb"]["untreated_induction_map"][0]) > abs(base_res["sevo_ind_vdb"]["untreated_induction_map"][0]) + 0.15:
            return False
    if cand_res["max_abs_z"] > max(3.0, base_res["max_abs_z"]) + 0.05:
        return False
    return True


def _sevo_guardrail_ok(base_res: dict[str, Any], cand_res: dict[str, Any]) -> bool:
    sm = cand_res["sevo_vdb"]
    bsm = base_res["sevo_vdb"]
    if abs(sm["induction_map"][0]) > 2.5:
        return False
    if abs(sm["untreated_induction_map"][0]) > abs(bsm["untreated_induction_map"][0]) + 0.15:
        return False
    if math.isfinite(sm["ext_maint_all_map"][0]) and abs(sm["ext_maint_all_map"][0]) > 3.0:
        return False
    if cand_res["max_abs_z"] > max(3.0, base_res["max_abs_z"]) + 0.05:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("quick", "final"), default="quick")
    ap.add_argument("--domain", choices=("both", "tiva", "sevo"), default="both")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--merge-quick", type=Path, default=None, help="Reuse exact induction & literature results from sensitivity_quick.json in final mode")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t_start = time.perf_counter()
    tiva_pool, sevo_ind_pool, sevo_ext_pool, tiva_maint_pool, sevo_maint_pool = _load_retained_pools()
    print(
        f"Loaded retained pools: TIVA={len(tiva_pool)} (maint={len(tiva_maint_pool)}), "
        f"Sevo_ind={len(sevo_ind_pool)}, Sevo_ext={len(sevo_ext_pool)} (maint={len(sevo_maint_pool)})",
        flush=True,
    )

    quick_data = json.loads(args.merge_quick.read_text(encoding="utf-8")) if args.merge_quick else None
    if quick_data is not None and args.mode != "final":
        raise SystemExit("--merge-quick is only valid with --mode final")

    specs = build_param_specs()
    out_path = args.out or (RESULTS_DIR / f"sensitivity_{args.mode}.json")
    payload: dict[str, Any] = {"generated": utc_date(), "mode": args.mode}

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.domain in ("both", "tiva"):
            tiva_specs = [
                s for s in specs
                if s.domain == "tiva" and (args.mode != "quick" or s.key != "_tonic_svr_fraction")
            ]
            t0 = time.perf_counter()
            if quick_data is not None:
                base_tiva = json.loads(json.dumps(quick_data["tiva"]["baseline"]))
                n_open, b_om, b_ose, b_rm, b_rse = _eval_tiva_maint_only(None, tiva_maint_pool, executor)
                b_maint_j = (b_om**2) / (b_ose**2 + TAU_V**2) + (b_rm**2) / (b_rse**2 + TAU_V**2)
                base_tiva["tiva_vdb"]["open_supine_n"] = n_open
                base_tiva["tiva_vdb"]["open_supine_maint_map"] = [b_om, b_ose]
                base_tiva["tiva_vdb"]["open_supine_surg_rise_err"] = [b_rm, b_rse]
                base_tiva["tiva_vdb"]["J_TIVA_vitaldb_terms"]["open_supine_maint_map"] = round((b_om**2) / (b_ose**2 + TAU_V**2), 4)
                base_tiva["tiva_vdb"]["J_TIVA_vitaldb_terms"]["open_supine_surg_rise"] = round((b_rm**2) / (b_rse**2 + TAU_V**2), 4)
                base_tiva["tiva_vdb"]["J_TIVA_vitaldb"] = float(base_tiva["tiva_vdb"]["J_TIVA_vitaldb"] + b_maint_j)
                base_tiva["J_TIVA_vdb"] = float(base_tiva["tiva_vdb"]["J_TIVA_vitaldb"])
                base_tiva["J_TIVA"] = float(base_tiva["J_TIVA_lit"] + base_tiva["J_TIVA_vdb"])
                quick_tiva_map = {p["key"]: p for p in quick_data["tiva"]["parameters"]}
            else:
                base_tiva = _eval_tiva_config(
                    None, tiva_pool, sevo_ind_pool, mode=args.mode, workers=args.workers, executor=executor,
                )
                quick_tiva_map = {}
            base_vec = _tiva_target_vector(base_tiva)
            print(
                f"TIVA baseline ({args.mode}): J_TIVA={base_tiva['J_TIVA']:.2f} "
                f"(lit {base_tiva['J_TIVA_lit']:.2f}, vdb {base_tiva['J_TIVA_vdb']:.2f}) ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

            tiva_entries: list[dict[str, Any]] = []
            best_rel = 0.0
            best_abs = 0.0
            best_move: dict[str, Any] | None = None

            for idx, spec in enumerate(tiva_specs, start=1):
                entry: dict[str, Any] = {
                    "key": spec.key, "label": spec.label, "base": spec.base_desc,
                    "low": None, "high": None,
                }
                for side, ov in (("low", spec.low_override), ("high", spec.high_override)):
                    if ov is None:
                        continue
                    t0 = time.perf_counter()
                    if quick_data is not None:
                        _, om, ose, rm, rse = _eval_tiva_maint_only(ov, tiva_maint_pool, executor)
                        maint_j = (om**2) / (ose**2 + TAU_V**2) + (rm**2) / (rse**2 + TAU_V**2)
                        if spec.key in quick_tiva_map and quick_tiva_map[spec.key].get(side) is not None:
                            q_side = quick_tiva_map[spec.key][side]
                            j_lit = float(q_side["J_TIVA_lit"])
                            j_vdb = float(q_side["J_TIVA_vdb"]) + maint_j
                            ok = bool(q_side["guardrails_ok"]) and abs(om) <= 3.0 and abs(rm) <= 3.0
                            shifts = dict(q_side["shifts"])
                        else:
                            # _tonic_svr_fraction affects only surgical maintenance (>15 min post-incision)
                            j_lit = float(quick_data["tiva"]["baseline"]["J_TIVA_lit"])
                            j_vdb = float(quick_data["tiva"]["baseline"]["J_TIVA_vdb"]) + maint_j
                            ok = abs(om) <= 3.0 and abs(rm) <= 3.0
                            shifts = {k: 0.0 for k in base_vec if k not in ("vdb:maint_open", "vdb:surg_rise")}
                        shifts["vdb:maint_open"] = round((om - base_vec["vdb:maint_open"][0]) / base_vec["vdb:maint_open"][1], 4)
                        shifts["vdb:surg_rise"] = round((rm - base_vec["vdb:surg_rise"][0]) / base_vec["vdb:surg_rise"][1], 4)
                        j_tot = j_lit + j_vdb
                    else:
                        run_sevo_ind = spec.key not in ("_tonic_svr_fraction",)
                        cand = _eval_tiva_config(
                            ov, tiva_pool, sevo_ind_pool, mode=args.mode, workers=args.workers,
                            run_sevo_ind=run_sevo_ind, executor=executor,
                            fast_tiva_se=base_tiva["tiva_vdb"], fast_sevo_se=base_tiva["sevo_ind_vdb"],
                        )
                        if not run_sevo_ind:
                            cand["sevo_ind_vdb"] = base_tiva["sevo_ind_vdb"]
                        c_vec = _tiva_target_vector(cand)
                        ok = _tiva_guardrail_ok(base_tiva, cand)
                        j_tot = float(cand["J_TIVA"])
                        j_lit = float(cand["J_TIVA_lit"])
                        j_vdb = float(cand["J_TIVA_vdb"])
                        shifts = _signed_shifts(base_vec, c_vec)
                    d_j = j_tot - base_tiva["J_TIVA"]
                    rel_j = d_j / base_tiva["J_TIVA"]
                    entry[side] = {
                        "override": ov,
                        "J_TIVA": round(j_tot, 3),
                        "J_TIVA_lit": round(j_lit, 3),
                        "J_TIVA_vdb": round(j_vdb, 3),
                        "delta_J": round(d_j, 3),
                        "rel_delta_J": round(rel_j, 4),
                        "guardrails_ok": ok,
                        "shifts": shifts,
                    }
                    if ok and (-d_j) > best_abs:
                        best_abs = -d_j
                        best_rel = -rel_j
                        best_move = {"key": spec.key, "side": side, "delta_J": round(d_j, 3), "rel_delta_J": round(rel_j, 4)}
                    print(
                        f"  [TIVA {idx:2d}/{len(tiva_specs)}] {spec.key:32s} {side:4s}: "
                        f"J={j_tot:6.2f} (dJ={d_j:+6.2f}, lit={j_lit:5.2f}, vdb={j_vdb:5.2f}) "
                        f"ok={ok} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                tiva_entries.append(entry)

            payload["tiva"] = {
                "baseline": base_tiva,
                "parameters": tiva_entries,
                "local_optimality": {
                    "max_guardrail_safe_abs_reduction": round(best_abs, 3),
                    "max_guardrail_safe_rel_reduction": round(best_rel, 4),
                    "best_move": best_move,
                },
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")

        if args.domain in ("both", "sevo"):
            sevo_specs = [s for s in specs if s.domain == "sevo"]
            sevo_pool = sevo_ext_pool if args.mode == "final" else sevo_ind_pool
            t0 = time.perf_counter()
            if quick_data is not None:
                base_sevo = json.loads(json.dumps(quick_data["sevo"]["baseline"]))
                n_ext, b_em, b_ese = _eval_sevo_maint_only(None, sevo_maint_pool, executor)
                b_maint_j = (b_em**2) / (b_ese**2 + TAU_V**2)
                base_sevo["sevo_vdb"]["ext_maint_n"] = n_ext
                base_sevo["sevo_vdb"]["ext_maint_all_map"] = [b_em, b_ese]
                base_sevo["sevo_vdb"]["J_sevo_vitaldb"] = float(base_sevo["J_sevo_vdb"] + b_maint_j)
                base_sevo["J_sevo_vdb"] = float(base_sevo["sevo_vdb"]["J_sevo_vitaldb"])
                base_sevo["J_sevo"] = float(base_sevo["J_sevo_lit"] + base_sevo["J_sevo_vdb"])
                quick_sevo_map = {p["key"]: p for p in quick_data["sevo"]["parameters"]}
            else:
                base_sevo = _eval_sevo_config(
                    None, sevo_pool, mode=args.mode, workers=args.workers, executor=executor,
                )
                quick_sevo_map = {}
            base_svec = _sevo_target_vector(base_sevo)
            print(
                f"SEVO baseline ({args.mode}): J_sevo={base_sevo['J_sevo']:.2f} "
                f"(lit {base_sevo['J_sevo_lit']:.2f}, vdb {base_sevo['J_sevo_vdb']:.2f}) ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

            sevo_entries: list[dict[str, Any]] = []
            s_best_rel = 0.0
            s_best_abs = 0.0
            s_best_move: dict[str, Any] | None = None

            for idx, spec in enumerate(sevo_specs, start=1):
                entry = {"key": spec.key, "label": spec.label, "base": spec.base_desc, "low": None, "high": None}
                for side, ov in (("low", spec.low_override), ("high", spec.high_override)):
                    if ov is None:
                        continue
                    t0 = time.perf_counter()
                    if quick_data is not None:
                        _, em, ese = _eval_sevo_maint_only(ov, sevo_maint_pool, executor)
                        q_side = quick_sevo_map[spec.key][side]
                        j_lit = float(q_side["J_sevo_lit"])
                        j_vdb = float(q_side["J_sevo_vdb"]) + (em**2) / (ese**2 + TAU_V**2)
                        ok = bool(q_side["guardrails_ok"]) and abs(em) <= 3.0
                        shifts = dict(q_side["shifts"])
                        shifts["vdb:sevo_ext_maint"] = round((em - base_svec["vdb:sevo_ext_maint"][0]) / base_svec["vdb:sevo_ext_maint"][1], 4)
                        j_tot = j_lit + j_vdb
                    else:
                        cand = _eval_sevo_config(
                            ov, sevo_pool, mode=args.mode, workers=args.workers,
                            executor=executor, fast_sevo_se=base_sevo["sevo_vdb"],
                        )
                        c_vec = _sevo_target_vector(cand)
                        ok = _sevo_guardrail_ok(base_sevo, cand)
                        j_tot = float(cand["J_sevo"])
                        j_lit = float(cand["J_sevo_lit"])
                        j_vdb = float(cand["J_sevo_vdb"])
                        shifts = _signed_shifts(base_svec, c_vec)
                    d_j = j_tot - base_sevo["J_sevo"]
                    rel_j = d_j / base_sevo["J_sevo"]
                    entry[side] = {
                        "override": ov,
                        "J_sevo": round(j_tot, 3),
                        "J_sevo_lit": round(j_lit, 3),
                        "J_sevo_vdb": round(j_vdb, 3),
                        "delta_J": round(d_j, 3),
                        "rel_delta_J": round(rel_j, 4),
                        "guardrails_ok": ok,
                        "shifts": shifts,
                    }
                    if ok and (-d_j) > s_best_abs:
                        s_best_abs = -d_j
                        s_best_rel = -rel_j
                        s_best_move = {"key": spec.key, "side": side, "delta_J": round(d_j, 3), "rel_delta_J": round(rel_j, 4)}
                    print(
                        f"  [SEVO {idx:2d}/{len(sevo_specs)}] {spec.key:32s} {side:4s}: "
                        f"J={j_tot:6.2f} (dJ={d_j:+6.2f}, lit={j_lit:5.2f}, vdb={j_vdb:5.2f}) "
                        f"ok={ok} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                sevo_entries.append(entry)

            payload["sevo"] = {
                "baseline": base_sevo,
                "parameters": sevo_entries,
                "local_optimality": {
                    "max_guardrail_safe_abs_reduction": round(s_best_abs, 3),
                    "max_guardrail_safe_rel_reduction": round(s_best_rel, 4),
                    "best_move": s_best_move,
                },
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} in {(time.perf_counter() - t_start) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
