"""Centered (±20%) Jacobian screening and shared residual evaluator for AnaSim calibration.

Provides:
- Shared persistent-worker VitalDB + published-literature evaluation helpers imported by
  ``validation/calibration/calibrate_gn.py`` (objective residuals, target vectors, cohort/code
  fingerprinting, and guardrail checks).
- Centered ±20% perturbation screening across TIVA, surgical-stimulus, and sevoflurane parameters
  (capturing cross-domain sevoflurane residuals on TIVA perturbations) for SVD identifiability and
  collinearity screening via ``calibrate_gn.py svd``.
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
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.patient.pd import anesthesia as anesthesia_pd  # noqa: E402
from anasim.physiology import disturbances  # noqa: E402
from anasim.physiology.hemo_config import HemodynamicConfig  # noqa: E402
from validation.calibration.literature_runner import (  # noqa: E402
    _SEVO_CANONICAL_KEYS,
    ART_NPZ,
    NOISE_JSON,
    PROP_ONLY_HR_BENCHMARKS,
    TAU_PRIMARY,
    build_tiva_arms,
    evaluate_anasim_literature,
)
from validation.calibration.target_suite import (  # noqa: E402
    BASELINE_JSON,
    HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS,
    TAU_V,
    _as_float,
    evaluate_sevo_guardrails,
    evaluate_tiva_guardrails,
    extract_vitaldb_sevo_metrics,
    extract_vitaldb_tiva_metrics,
)
from validation.stats import sanitize_json, utc_date  # noqa: E402
from validation.vitaldb import vitaldb_data, vitaldb_replay, vitaldb_sevo, vitaldb_tiva  # noqa: E402
from validation.vitaldb.vitaldb_data import CACHE, domain_cases, numeric_track  # noqa: E402
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    _case_duration_key,
    apply_hemo_override,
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
    prev_cache = vitaldb_data.CACHE
    prev_ind = vitaldb_replay._INDUCTION_ONLY
    prev_maint = vitaldb_replay._MAINT_OPEN_SUPINE_ONLY
    try:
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
    finally:
        vitaldb_data.CACHE = prev_cache
        vitaldb_replay._INDUCTION_ONLY = prev_ind
        vitaldb_replay._MAINT_OPEN_SUPINE_ONLY = prev_maint
        apply_hemo_override(None)


def _sim_duration_key(item: Any, ind_only: bool) -> float:
    """Sort key matching the actual simulated horizon (induction vs full surgery)."""
    if ind_only:
        case = item[0]
        try:
            return max(0.0, float(case.get("opstart", 0.0)) - float(case.get("anestart", 0.0)))
        except (TypeError, ValueError):
            return 0.0
    return _case_duration_key(item)


def _run_tasks_persistent(
    executor: ProcessPoolExecutor | None,
    task_specs: list[tuple[str, Any, float, dict[str, Any], bool, bool]],
) -> list[dict[str, Any]]:
    """Run heterogeneous (cohort, item, dt, override, ind_only, maint_open) tasks longest-first."""
    if not task_specs:
        return []
    if executor is None:
        out: list[dict[str, Any]] = []
        for cohort, item, dt, override, ind_only, maint_open in task_specs:
            is_sevo = cohort == "sevo"
            cid = int(item[0]["caseid"])
            res, lat = _eval_persistent_case(
                (cohort, item, dt, override, ind_only, maint_open, _BIS_LATENCY_CACHE.get(cid) if is_sevo else None)
            )
            if is_sevo and lat is not None:
                _BIS_LATENCY_CACHE[cid] = lat
            out.append(res)
        return out
    order = sorted(
        range(len(task_specs)),
        key=lambda idx: _sim_duration_key(task_specs[idx][1], task_specs[idx][4]),
        reverse=True,
    )
    tasks = []
    for idx in order:
        cohort, item, dt, override, ind_only, maint_open = task_specs[idx]
        is_sevo = cohort == "sevo"
        tasks.append((
            cohort,
            item,
            dt,
            override,
            ind_only,
            maint_open,
            _BIS_LATENCY_CACHE.get(int(item[0]["caseid"])) if is_sevo else None,
        ))
    ordered_res = list(executor.map(_eval_persistent_case, tasks, chunksize=1))
    out = [{}] * len(task_specs)
    for orig_idx, (res, lat) in zip(order, ordered_res, strict=True):
        cohort, item = task_specs[orig_idx][0], task_specs[orig_idx][1]
        if cohort == "sevo" and lat is not None:
            _BIS_LATENCY_CACHE[int(item[0]["caseid"])] = lat
        out[orig_idx] = res
    return out


def _run_pool_persistent(
    executor: ProcessPoolExecutor | None,
    cohort: str,
    pool: list[Any],
    dt: float,
    override: dict[str, Any],
    *,
    induction_only: bool = False,
    maint_open_supine: bool = False,
    maint_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    task_specs = [
        (
            cohort,
            item,
            dt,
            override,
            induction_only or (maint_ids is not None and int(item[0]["caseid"]) not in maint_ids),
            maint_open_supine,
        )
        for item in pool
    ]
    return _run_tasks_persistent(executor, task_specs)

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


_FINGERPRINT_SOURCE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "validation" / "calibration" / "sensitivity.py",
    REPO_ROOT / "validation" / "calibration" / "literature_runner.py",
    REPO_ROOT / "validation" / "calibration" / "target_suite.py",
    REPO_ROOT / "validation" / "comparison" / "adapters.py",
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_data.py",
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_tiva.py",
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_sevo.py",
    REPO_ROOT / "validation" / "vitaldb" / "vitaldb_replay.py",
    REPO_ROOT / "anasim" / "core" / "engine.py",
    REPO_ROOT / "anasim" / "core" / "runtime.py",
    REPO_ROOT / "anasim" / "patient" / "patient.py",
    REPO_ROOT / "anasim" / "patient" / "pk_models.py",
    REPO_ROOT / "anasim" / "patient" / "volatile_pk.py",
    REPO_ROOT / "anasim" / "patient" / "pd" / "anesthesia.py",
    REPO_ROOT / "anasim" / "physiology" / "disturbances.py",
    REPO_ROOT / "anasim" / "physiology" / "fluids.py",
    REPO_ROOT / "anasim" / "physiology" / "fluid_balance.py",
    REPO_ROOT / "anasim" / "physiology" / "hemo_config.py",
    REPO_ROOT / "anasim" / "physiology" / "hemo_types.py",
    REPO_ROOT / "anasim" / "physiology" / "hemo_volume.py",
    REPO_ROOT / "anasim" / "physiology" / "hemodynamics.py",
    REPO_ROOT / "anasim" / "physiology" / "hemo_drugs.py",
    REPO_ROOT / "anasim" / "physiology" / "respiration.py",
)


def _load_frozen_peak_hr() -> float:
    """Return canonical non-regression peak-30s HR reference (never looser than historical -7.72 bpm)."""
    ref = float(HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS)
    if not BASELINE_JSON.exists():
        return ref
    try:
        data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        val = _as_float(data["vitaldb_tiva"]["hr_3_10m_peak30s"][0])
        return max(ref, val) if math.isfinite(val) else ref
    except (KeyError, TypeError, ValueError, OSError):
        return ref


def _hash_array(arr: Any) -> str:
    if arr is None:
        return ""
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _serialize_slice(sl: slice | None) -> tuple[Any, Any, Any] | None:
    if sl is None:
        return None
    return (sl.start, sl.stop, sl.step)


def compute_sensitivity_fingerprint(
    base_override: dict[str, Any] | None,
    tiva_pool: list[Any],
    sevo_ext_pool: list[Any],
    *,
    sevo_ind_pool: list[Any] | None = None,
    tiva_maint_pool: list[Any] | None = None,
    sevo_maint_pool: list[Any] | None = None,
) -> str:
    """Hash config, base override, perturbation specs, full TIVA/Sevo replay specs, source code, noise files, and cohorts."""
    noise_sha = hashlib.sha256(NOISE_JSON.read_bytes()).hexdigest() if NOISE_JSON.exists() else ""
    art_sha = hashlib.sha256(ART_NPZ.read_bytes()).hexdigest() if ART_NPZ.exists() else ""
    source_shas = {
        str(p.relative_to(REPO_ROOT)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "")
        for p in _FINGERPRINT_SOURCE_FILES
    }
    param_specs = [
        (s.key, s.domain, s.low_override, s.high_override)
        for s in build_param_specs(base_override=base_override)
    ]
    tiva_arm_specs = [
        {
            "arm_id": a.arm_id,
            "study": a.study,
            "group": a.group,
            "cluster": a.cluster,
            "n": int(a.n),
            "weight": round(float(a.weight), 6),
            "observed_pct": round(float(a.observed_pct), 6),
            "se_pct": round(float(a.se_pct), 6),
            "metric_channel": a.metric_channel,
            "operator": a.operator,
            "spec": asdict(a.spec),
            "u_prop_sha256": _hash_array(a.u_prop),
            "u_remi_sha256": _hash_array(a.u_remi),
            "concomitant_opioids": bool(a.concomitant_opioids),
            "vent_start_s": a.vent_start_s,
            "airway_mode": a.airway_mode,
            "peep": a.peep,
            "vent_rr": a.vent_rr,
            "vent_vt_l": a.vent_vt_l,
            "vent_ie": a.vent_ie,
            "fgf_o2": a.fgf_o2,
            "fgf_air": a.fgf_air,
            "initial_fgf_o2": a.initial_fgf_o2,
            "initial_fgf_air": a.initial_fgf_air,
            "preload_crystalloid_ml": a.preload_crystalloid_ml,
            "preload_colloid_ml": a.preload_colloid_ml,
            "preload_settle_s": a.preload_settle_s,
            "maintenance_fluid_ml_hr": a.maintenance_fluid_ml_hr,
            "intub_s": a.intub_s,
            "extra_boluses": a.extra_boluses,
            "baseline_slice": _serialize_slice(a.baseline_slice),
            "eval_slice": _serialize_slice(a.eval_slice),
            "settle_vent_before_t0": bool(a.settle_vent_before_t0),
        }
        for a in build_tiva_arms()
    ]
    payload = {
        "hemo_config": asdict(HemodynamicConfig()),
        "base_override": base_override or {},
        "param_specs": param_specs,
        "disturbances": {
            "clinical_stretch": float(disturbances.CLINICAL_STRETCH),
            "clinical_intensity": float(disturbances.CLINICAL_INTENSITY),
            "tonic_svr_fraction": float(disturbances.PROFILE_SPECS["stim_sustained_surgery"].tonic_svr_fraction),
            "cv_opioid_hr_c50": float(anesthesia_pd.CV_OPIOID_HR_C50),
        },
        "source_sha256": source_shas,
        "noise_sha256": noise_sha,
        "art_npz_sha256": art_sha,
        "frozen_peak_hr": _load_frozen_peak_hr(),
        "tiva_caseids": sorted(int(item[0]["caseid"]) for item in tiva_pool),
        "tiva_maint_caseids": sorted(int(item[0]["caseid"]) for item in tiva_maint_pool) if tiva_maint_pool is not None else [],
        "sevo_ind_caseids": sorted(int(item[0]["caseid"]) for item in sevo_ind_pool) if sevo_ind_pool is not None else [],
        "sevo_caseids": sorted(int(item[0]["caseid"]) for item in sevo_ext_pool),
        "sevo_maint_caseids": sorted(int(item[0]["caseid"]) for item in sevo_maint_pool) if sevo_maint_pool is not None else [],
        "tiva_arms": tiva_arm_specs,
        "prop_only_hr_benchmarks": sorted(PROP_ONLY_HR_BENCHMARKS.items()),
        "sevo_keys": list(_SEVO_CANONICAL_KEYS),
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def build_param_specs(
    base_override: dict[str, Any] | None = None,
    *,
    step_rel: float = 0.20,
) -> list[ParamSpec]:
    """Construct all TIVA and sevoflurane OAT perturbation specs (±20% default) centered on defaults + base_override."""
    base_ov = dict(base_override or {})
    hemo_field_names = set(HemodynamicConfig.__dataclass_fields__)
    base_hemo_fields = {
        k: vitaldb_replay._to_tuples(v) for k, v in base_ov.items() if k in hemo_field_names
    }
    cfg = replace(HemodynamicConfig(), **base_hemo_fields) if base_hemo_fields else HemodynamicConfig()

    def _merge(patch: dict[str, Any]) -> dict[str, Any]:
        merged = dict(base_ov)
        merged.update(patch)
        return merged

    def _pm(
        key: str,
        label: str,
        domain: str,
        val: float,
        field: str | None = None,
        *,
        min_val: float | None = None,
        max_val: float | None = None,
        step_abs: float | None = None,
    ) -> ParamSpec:
        f = key if field is None else field
        if step_abs is not None:
            lo = val - step_abs
            hi = val + step_abs
        elif val < 0.0:
            lo = val * (1.0 + step_rel)
            hi = val * (1.0 - step_rel)
        elif val > 0.0:
            lo = val * (1.0 - step_rel)
            hi = val * (1.0 + step_rel)
        else:
            raise ValueError(f"Parameter {key!r} has base value 0.0 and requires explicit step_abs")
        if min_val is not None:
            lo = max(min_val, lo)
        if max_val is not None:
            hi = min(max_val, hi)
        lo = round(lo, 8)
        hi = round(hi, 8)
        low_ov = _merge({f: lo}) if abs(lo - val) > 1e-12 else None
        high_ov = _merge({f: hi}) if abs(hi - val) > 1e-12 else None
        if low_ov is not None and high_ov is None:
            desc = f"{val:g} (downward {lo:g} only)"
        elif low_ov is None and high_ov is not None:
            desc = f"{val:g} (upward {hi:g} only)"
        else:
            desc = f"{val:g}"
        return ParamSpec(
            key=key,
            label=label,
            domain=domain,
            base_desc=desc,
            low_override=low_ov,
            high_override=high_ov,
        )

    ht = list(cfg.prop_cv_half_time_by_age)
    ht_low = [[a, round(t * (1.0 - step_rel), 6)] for a, t in ht]
    ht_high = [[a, round(t * (1.0 + step_rel), 6)] for a, t in ht]
    # Elderly excess above age-65 baseline half-time (default 11.06 min at age 65 -> 20.86 min at 77.5)
    base_ht = ht[-2][1]
    eld_excess = ht[-1][1] - base_ht
    ht_eld_low = [[a, t] for a, t in ht[:-1]] + [[ht[-1][0], round(base_ht + (1.0 - step_rel) * eld_excess, 6)]]
    ht_eld_high = [[a, t] for a, t in ht[:-1]] + [[ht[-1][0], round(base_ht + (1.0 + step_rel) * eld_excess, 6)]]

    pot = list(cfg.prop_cv_potency_by_age)
    pot_excess = pot[-1][1] - 1.0
    pot_low = [[pot[0][0], pot[0][1]], [pot[-1][0], round(1.0 + (1.0 - step_rel) * pot_excess, 6)]]
    pot_high = [[pot[0][0], pot[0][1]], [pot[-1][0], round(1.0 + (1.0 + step_rel) * pot_excess, 6)]]

    clin_stretch = float(base_ov.get("_clinical_stretch", disturbances.CLINICAL_STRETCH))
    clin_intensity = float(base_ov.get("_clinical_intensity", disturbances.CLINICAL_INTENSITY))
    cv_op_hr_c50 = float(base_ov.get("_cv_opioid_hr_c50", anesthesia_pd.CV_OPIOID_HR_C50))
    tonic_svr = float(
        base_ov.get("_tonic_svr_fraction", disturbances.PROFILE_SPECS["stim_sustained_surgery"].tonic_svr_fraction)
    )

    tiva_specs = [
        _pm("emax_prop_tpr", "Propofol Emax,TPR", "tiva", cfg.emax_prop_tpr, min_val=-0.95, max_val=0.0),
        _pm("ec50_prop_sv", "Propofol EC50,SV", "tiva", cfg.ec50_prop_sv, min_val=0.05),
        _pm("emax_prop_sv_typ", "Propofol Emax,SV", "tiva", cfg.emax_prop_sv_typ, min_val=-0.95, max_val=0.0),
        _pm("age_emax_sv", "Propofol SV age slope", "tiva", cfg.age_emax_sv, min_val=0.0),
        _pm("emax_remi_tpr", "Remifentanil Emax,TPR", "tiva", cfg.emax_remi_tpr, min_val=-0.95, max_val=0.0),
        _pm("sl_remi_hr", "Remifentanil direct HR slope", "tiva", cfg.sl_remi_hr, max_val=0.0, step_abs=0.005 if abs(cfg.sl_remi_hr) < 1e-12 else None),
        _pm("sl_remi_sv", "Remifentanil direct SV slope", "tiva", cfg.sl_remi_sv, step_abs=0.03),
        _pm("int_tpr", "Propofol-opioid TPR int.", "tiva", cfg.int_tpr, min_val=0.0, max_val=1.5, step_abs=0.05 if abs(cfg.int_tpr) < 1e-12 else None),
        _pm("int_hr", "Propofol-opioid HR int. Emax", "tiva", cfg.int_hr, min_val=-0.5, max_val=0.0, step_abs=0.02 if abs(cfg.int_hr) < 1e-12 else None),
        _pm("ec50_int_hr", "Propofol-opioid HR int. EC50", "tiva", cfg.ec50_int_hr, min_val=0.1),
        _pm("int_sv", "Propofol-opioid SV int. Emax", "tiva", cfg.int_sv, min_val=-0.5, max_val=0.0, step_abs=0.02 if abs(cfg.int_sv) < 1e-12 else None),
        _pm("ec50_int_sv", "Propofol-opioid SV int. EC50", "tiva", cfg.ec50_int_sv, min_val=0.1),
        _pm(
            "prop_symp_hr_emax",
            "Propofol direct cardiac symp. Emax",
            "tiva",
            cfg.prop_symp_hr_emax,
            min_val=-0.5,
            max_val=0.0,
            step_abs=0.06 if abs(cfg.prop_symp_hr_emax) < 1e-12 else None,
        ),
        _pm("prop_symp_hr_c50", "Propofol direct cardiac symp. C50", "tiva", cfg.prop_symp_hr_c50, min_val=0.3, max_val=4.0),
        _pm("prop_symp_hr_gamma", "Propofol direct cardiac symp. gamma", "tiva", cfg.prop_symp_hr_gamma, min_val=0.8, max_val=4.0),
        ParamSpec(
            key="prop_cv_half_time_base",
            label="Propofol CV t1/2 (all ages)",
            domain="tiva",
            base_desc=f"{ht[0][1]:g}..{ht[-1][1]:g} min",
            low_override=_merge({"prop_cv_half_time_by_age": ht_low}),
            high_override=_merge({"prop_cv_half_time_by_age": ht_high}),
        ),
        ParamSpec(
            key="prop_cv_half_time_elderly",
            label="Propofol CV t1/2 (elderly excess)",
            domain="tiva",
            base_desc=f"+{eld_excess:.1f} min",
            low_override=_merge({"prop_cv_half_time_by_age": ht_eld_low}),
            high_override=_merge({"prop_cv_half_time_by_age": ht_eld_high}),
        ),
        ParamSpec(
            key="prop_cv_potency_elderly",
            label="Propofol CV potency (age >=70)",
            domain="tiva",
            base_desc=f"{pot[-1][1]:.2f}x",
            low_override=_merge({"prop_cv_potency_by_age": pot_low}),
            high_override=_merge({"prop_cv_potency_by_age": pot_high}),
        ),
        _pm("opioid_cv_half_time", "Opioid CV t1/2", "tiva", cfg.opioid_cv_half_time, min_val=0.2),
        _pm("opioid_cv_saturation", "Opioid CV saturation", "tiva", cfg.opioid_cv_saturation, min_val=0.5),
        _pm("remi_vagal_hr", "Opioid vagal bradycardia", "tiva", cfg.remi_vagal_hr, min_val=0.0, max_val=0.45, step_abs=0.02 if abs(cfg.remi_vagal_hr) < 1e-12 else None),
        _pm("remi_vagal_c50", "Opioid vagal EC50", "tiva", cfg.remi_vagal_c50, min_val=0.5),
        _pm(
            "hr_feedback_anesthetic_depression",
            "Reflex tachycardia suppression",
            "tiva",
            cfg.hr_feedback_anesthetic_depression,
            min_val=0.0,
            max_val=1.0,
        ),
        _pm(
            "baro_tachy_anesthetic_depression",
            "Fast baroreflex tachy. depression",
            "tiva",
            cfg.baro_tachy_anesthetic_depression,
            min_val=0.0,
            max_val=1.0,
        ),
        _pm("propofol_sympathetic_pooling", "Sympathetic venous pooling", "tiva", cfg.propofol_sympathetic_pooling, min_val=0.0, max_val=0.62),
        _pm("propofol_baseline_sensitivity", "Baseline MAP sensitivity", "tiva", cfg.propofol_baseline_sensitivity, min_val=0.0),
        _pm(
            "vasodil_refill_pv_per_mmhg",
            "Vasodilatory plasma refill slope",
            "tiva",
            cfg.vasodil_refill_pv_per_mmhg,
            min_val=0.0,
            max_val=0.01,
            step_abs=0.001 if abs(cfg.vasodil_refill_pv_per_mmhg) < 1e-12 else None,
        ),
        _pm("_clinical_stretch", "Intubation decay stretch", "tiva", clin_stretch, min_val=0.2),
        _pm("_clinical_intensity", "Intubation stimulus intensity", "tiva", clin_intensity, min_val=0.2),
        _pm("_cv_opioid_hr_c50", "Intubation opioid HR C50", "tiva", cv_op_hr_c50, min_val=0.5),
        _pm("_tonic_svr_fraction", "Sustained surgery tonic SVR", "tiva", tonic_svr, min_val=0.0, max_val=1.0, step_abs=0.05 if abs(tonic_svr) < 1e-12 else None),
    ]

    sevo_specs = [
        _pm("ke0_sevo", "Sevoflurane ke0", "sevo", cfg.ke0_sevo, min_val=0.05),
        _pm("sevo_emax_tpr", "Sevoflurane Emax,TPR", "sevo", cfg.sevo_emax_tpr, min_val=-0.95, max_val=0.0),
        _pm("sevo_ec50_tpr", "Sevoflurane EC50,TPR", "sevo", cfg.sevo_ec50_tpr, min_val=0.1),
        _pm("sevo_gamma_tpr", "Sevoflurane gamma,TPR", "sevo", cfg.sevo_gamma_tpr, min_val=0.5),
        _pm("sevo_emax_sv", "Sevoflurane Emax,SV", "sevo", cfg.sevo_emax_sv, min_val=-0.95, max_val=0.0),
        _pm("sevo_ec50_sv", "Sevoflurane EC50,SV", "sevo", cfg.sevo_ec50_sv, min_val=0.1),
        _pm("sevo_emax_hr", "Sevoflurane Emax,HR", "sevo", cfg.sevo_emax_hr, min_val=-0.5, max_val=0.0),
        _pm("sevo_ec50_hr", "Sevoflurane EC50,HR", "sevo", cfg.sevo_ec50_hr, min_val=0.1),
        _pm("prop_sevo_overlap_p", "Propofol-sevo overlap p", "sevo", cfg.prop_sevo_overlap_p, min_val=1.0),
        _pm("sevo_opioid_tpr_overlap", "Sevo-opioid TPR overlap", "sevo", cfg.sevo_opioid_tpr_overlap, min_val=0.0, max_val=1.0),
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
    tiva_maint_ids: set[int] | None = None,
) -> dict[str, Any]:
    ov = override or {}
    lit = evaluate_anasim_literature(
        hemo_overrides=ov or None,
        workers=min(12, workers),
        include_sevo=bool(run_sevo_ind),
        executor=executor,
    )
    ind_only = mode == "quick"
    # Dispatch TIVA and Sevo-induction cases in a single longest-first pool pass so short induction
    # cases backfill idle workers during the tail of the longest open-supine maintenance surgeries.
    combined_tasks: list[tuple[str, Any, float, dict[str, Any], bool, bool]] = [
        (
            "tiva",
            item,
            1.0,
            ov,
            ind_only or (tiva_maint_ids is not None and int(item[0]["caseid"]) not in tiva_maint_ids),
            not ind_only,
        )
        for item in tiva_pool
    ]
    if run_sevo_ind:
        combined_tasks.extend(
            ("sevo", item, 1.0, ov, True, False)
            for item in sevo_ind_pool
        )
    combined_res = _run_tasks_persistent(executor, combined_tasks)
    tiva_res = combined_res[:len(tiva_pool)]
    tiva_rows = [r for r in tiva_res if "exclusion" not in r]
    tiva_m = extract_vitaldb_tiva_metrics({"rows": tiva_rows}, fast_se_from=fast_tiva_se)

    sevo_ind_m = None
    if run_sevo_ind:
        sevo_res = combined_res[len(tiva_pool):]
        sevo_rows = [r for r in sevo_res if "exclusion" not in r]
        sevo_ind_m = extract_vitaldb_sevo_metrics({"rows": sevo_rows, "exclusions": []}, fast_se_from=fast_sevo_se)

    j_tiva = float(lit["tiva_summary"]["J_lit"] + tiva_m["J_TIVA_vitaldb"])
    out: dict[str, Any] = {
        "J_TIVA": j_tiva,
        "J_TIVA_lit": float(lit["tiva_summary"]["J_lit"]),
        "J_TIVA_vdb": float(tiva_m["J_TIVA_vitaldb"]),
        "max_abs_z": float(lit["tiva_summary"]["max_abs_z"]),
        "lit_rows": {
            r["arm_id"]: {
                "model_pct": r["model_pct"],
                "obs_pct": r["observed_pct"],
                "se_pct": r["se_pct"],
                "weight": float(r["weight"]),
                "z3": r["z_tau3"],
                "hr_delta_bpm": r.get("hr_delta_bpm"),
            }
            for r in lit["tiva_rows"]
        },
        "prop_only_hr_summary": lit.get("prop_only_hr_summary"),
        "tiva_vdb": tiva_m,
        "sevo_ind_vdb": sevo_ind_m,
    }
    if run_sevo_ind and "sevo_rows" in lit:
        out["J_sevo_lit"] = float(lit["sevo_summary"]["J_lit"])
        out["sevo_lit_rows"] = {
            r["arm_id"]: {
                "model_pct": r["model_pct"],
                "obs_pct": r["observed_pct"],
                "se_pct": r["se_pct"],
                "weight": float(r["weight"]),
                "z3": r["z_tau3"],
            }
            for r in lit["sevo_rows"]
        }
    return out


def _safe_vdb_term(val: float, se: float) -> float:
    return float((val**2) / (se**2 + TAU_V**2)) if (math.isfinite(val) and math.isfinite(se)) else float("inf")


def _eval_sevo_config(
    override: dict[str, Any] | None,
    sevo_pool: list[Any],
    *,
    mode: str,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
    fast_sevo_se: dict[str, Any] | None = None,
    sevo_maint_ids: set[int] | None = None,
) -> dict[str, Any]:
    ov = override or {}
    lit = evaluate_anasim_literature(
        hemo_overrides=ov or None, workers=workers, include_tiva=False, include_sevo=True, executor=executor,
    )
    ind_only = mode == "quick"
    sevo_res = _run_pool_persistent(
        executor, "sevo", sevo_pool, 1.0, ov,
        induction_only=ind_only,
        maint_ids=None if ind_only else sevo_maint_ids,
    )
    rows = [r for r in sevo_res if "exclusion" not in r]
    excls = [r for r in sevo_res if "exclusion" in r]
    sevo_m = extract_vitaldb_sevo_metrics({"rows": rows, "exclusions": excls}, fast_se_from=fast_sevo_se)
    j_vdb = sevo_m["J_sevo_vitaldb"] if not ind_only else _safe_vdb_term(
        float(sevo_m["induction_map"][0]), float(sevo_m["induction_map"][1])
    )
    j_sevo = float(lit["sevo_summary"]["J_lit"] + j_vdb)
    return {
        "J_sevo": j_sevo,
        "J_sevo_lit": float(lit["sevo_summary"]["J_lit"]),
        "J_sevo_vdb": j_vdb,
        "max_abs_z": float(lit["sevo_summary"]["max_abs_z"]),
        "lit_rows": {
            r["arm_id"]: {
                "model_pct": r["model_pct"],
                "obs_pct": r["observed_pct"],
                "se_pct": r["se_pct"],
                "weight": float(r["weight"]),
                "z3": r["z_tau3"],
            }
            for r in lit["sevo_rows"]
        },
        "sevo_vdb": sevo_m,
    }


def _tiva_target_vector(res: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Return {target_name: (value, denominator)} for signed standardized shift heat map."""
    out: dict[str, tuple[float, float]] = {}
    # Per-arm literature targets
    lr = res["lit_rows"]
    for aid, r in lr.items():
        out[f"lit:{aid}"] = (float(r["model_pct"]), math.hypot(float(r["se_pct"]), TAU_PRIMARY))
    ph = res.get("prop_only_hr_summary")
    if ph and math.isfinite(_as_float(ph.get("weighted_mean_hr_err_bpm"))):
        out["lit:prop_only_hr_bias"] = (_as_float(ph["weighted_mean_hr_err_bpm"]), TAU_V)
        out["lit:prop_only_hr_mae"] = (_as_float(ph["weighted_hr_mae_bpm"]), TAU_V)
    vm = res["tiva_vdb"]
    for pk, label in (
        ("1-2 min", "vdb:1-2m"),
        ("2-5 min", "vdb:2-5m"),
        ("5-10 min", "vdb:5-10m"),
        ("from 10 min", "vdb:>=10m"),
    ):
        val, se = _as_float(vm["period_map"][pk][0]), _as_float(vm["period_map"][pk][1])
        out[label] = (val, math.hypot(se, TAU_V))
    out["vdb:overall"] = (_as_float(vm["overall_map"][0]), math.hypot(_as_float(vm["overall_map"][1]), TAU_V))
    out["vdb:untreated"] = (_as_float(vm["untreated_map"][0]), math.hypot(_as_float(vm["untreated_map"][1]), TAU_V))
    # Age >= 70 vs <45 and hypertensive vs normotensive contrasts
    a70, a70_se = _as_float(vm["subgroups"]["age_ge_70"][0]), _as_float(vm["subgroups"]["age_ge_70"][1])
    a45, a45_se = _as_float(vm["subgroups"]["age_lt_45"][0]), _as_float(vm["subgroups"]["age_lt_45"][1])
    out["vdb:age>=70"] = (a70, math.hypot(a70_se, TAU_V))
    out["vdb:age70-lt45"] = (a70 - a45, math.hypot(math.hypot(a70_se, a45_se), TAU_V))
    htn, htn_se = _as_float(vm["subgroups"]["hypertensive"][0]), _as_float(vm["subgroups"]["hypertensive"][1])
    ntn, ntn_se = _as_float(vm["subgroups"]["normotensive"][0]), _as_float(vm["subgroups"]["normotensive"][1])
    out["vdb:htn"] = (htn, math.hypot(htn_se, TAU_V))
    out["vdb:htn-ntn"] = (htn - ntn, math.hypot(math.hypot(htn_se, ntn_se), TAU_V))
    hr_m, hr_se = _as_float(vm["hr_3_10m_median"][0]), _as_float(vm["hr_3_10m_median"][1])
    out["vdb:hr_3-10m"] = (hr_m, math.hypot(hr_se, TAU_V))
    hr_pk, hr_pk_se = _as_float(vm["hr_3_10m_peak30s"][0]), _as_float(vm["hr_3_10m_peak30s"][1])
    out["vdb:hr_peak30s"] = (hr_pk, math.hypot(hr_pk_se, TAU_V))
    ph_m, ph_se = _as_float(vm["hr_pre_intub"][0]), _as_float(vm["hr_pre_intub"][1])
    if math.isfinite(ph_m):
        out["vdb:hr_pre_intub"] = (ph_m, math.hypot(ph_se, TAU_V))
    om, ose = _as_float(vm["open_supine_maint_map"][0]), _as_float(vm["open_supine_maint_map"][1])
    rm, rse = _as_float(vm["open_supine_surg_rise_err"][0]), _as_float(vm["open_supine_surg_rise_err"][1])
    if math.isfinite(om) and math.isfinite(rm):
        out["vdb:maint_open"] = (om, math.hypot(ose, TAU_V))
        out["vdb:surg_rise"] = (rm, math.hypot(rse, TAU_V))
    if res.get("sevo_ind_vdb") is not None:
        sm, sse = _as_float(res["sevo_ind_vdb"]["induction_map"][0]), _as_float(res["sevo_ind_vdb"]["induction_map"][1])
        out["vdb:sevo_ind"] = (sm, math.hypot(sse, TAU_V))
        su, suse = _as_float(res["sevo_ind_vdb"]["untreated_induction_map"][0]), _as_float(res["sevo_ind_vdb"]["untreated_induction_map"][1])
        out["vdb:sevo_ind_untreated"] = (su, math.hypot(suse, TAU_V))
        sh, shse = _as_float(res["sevo_ind_vdb"]["hr_pre_intub"][0]), _as_float(res["sevo_ind_vdb"]["hr_pre_intub"][1])
        if math.isfinite(sh):
            out["vdb:sevo_hr_pre_intub"] = (sh, math.hypot(shse, TAU_V))
    return out


def _sevo_target_vector(res: dict[str, Any]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for aid, r in res["lit_rows"].items():
        out[f"lit:{aid}"] = (_as_float(r["model_pct"]), math.hypot(_as_float(r["se_pct"]), TAU_PRIMARY))
    sm = res["sevo_vdb"]
    im, ise = _as_float(sm["induction_map"][0]), _as_float(sm["induction_map"][1])
    out["vdb:sevo_ind"] = (im, math.hypot(ise, TAU_V))
    um, use = _as_float(sm["untreated_induction_map"][0]), _as_float(sm["untreated_induction_map"][1])
    out["vdb:sevo_ind_untreated"] = (um, math.hypot(use, TAU_V))
    sh, shse = _as_float(sm["hr_pre_intub"][0]), _as_float(sm["hr_pre_intub"][1])
    if math.isfinite(sh):
        out["vdb:sevo_hr_pre_intub"] = (sh, math.hypot(shse, TAU_V))
    em, ese = _as_float(sm["ext_maint_all_map"][0]), _as_float(sm["ext_maint_all_map"][1])
    if math.isfinite(em):
        out["vdb:sevo_ext_maint"] = (em, math.hypot(ese, TAU_V))
    return out


def _tiva_objective_residuals(
    res: dict[str, Any],
    *,
    include_maint: bool | None = None,
) -> dict[str, float]:
    """Exact objective-weighted residual vector r such that sum(r**2) == J_TIVA."""
    out: dict[str, float] = {}
    for aid, r in res["lit_rows"].items():
        w = _as_float(r.get("weight", 1.0))
        denom = math.hypot(_as_float(r["se_pct"]), TAU_PRIMARY)
        out[f"lit:{aid}"] = math.sqrt(w) * (_as_float(r["model_pct"]) - _as_float(r["obs_pct"])) / denom
    vm = res["tiva_vdb"]
    for pk, label in (
        ("1-2 min", "vdb:1-2m"),
        ("2-5 min", "vdb:2-5m"),
        ("5-10 min", "vdb:5-10m"),
        ("from 10 min", "vdb:>=10m"),
    ):
        val, se = _as_float(vm["period_map"][pk][0]), _as_float(vm["period_map"][pk][1])
        out[label] = val / math.hypot(se, TAU_V)
    hr_m, hr_se = _as_float(vm["hr_3_10m_median"][0]), _as_float(vm["hr_3_10m_median"][1])
    out["vdb:hr_3-10m"] = hr_m / math.hypot(hr_se, TAU_V)
    om = _as_float(vm["open_supine_maint_map"][0])
    ose = _as_float(vm["open_supine_maint_map"][1])
    rm = _as_float(vm["open_supine_surg_rise_err"][0])
    rse = _as_float(vm["open_supine_surg_rise_err"][1])
    want_maint = (math.isfinite(om) and math.isfinite(rm)) if include_maint is None else bool(include_maint)
    if want_maint:
        out["vdb:maint_open"] = om / math.hypot(ose, TAU_V)
        out["vdb:surg_rise"] = rm / math.hypot(rse, TAU_V)
    return out


def _tiva_cross_sevo_objective_residuals(res: dict[str, Any]) -> dict[str, float]:
    """Cross-domain sevoflurane objective residuals (sevo lit + sevo induction) evaluated on TIVA runs."""
    out: dict[str, float] = {}
    sevo_lit = res.get("sevo_lit_rows")
    if isinstance(sevo_lit, dict):
        for aid, r in sevo_lit.items():
            w = _as_float(r.get("weight", 1.0))
            denom = math.hypot(_as_float(r["se_pct"]), TAU_PRIMARY)
            out[f"sevo_lit:{aid}"] = math.sqrt(w) * (_as_float(r["model_pct"]) - _as_float(r["obs_pct"])) / denom
    sevo_ind = res.get("sevo_ind_vdb")
    if isinstance(sevo_ind, dict) and "induction_map" in sevo_ind:
        im, ise = _as_float(sevo_ind["induction_map"][0]), _as_float(sevo_ind["induction_map"][1])
        out["vdb:sevo_ind"] = im / math.hypot(ise, TAU_V)
    return out


def _sevo_objective_residuals(
    res: dict[str, Any],
    *,
    include_maint: bool | None = None,
) -> dict[str, float]:
    """Exact objective-weighted residual vector r such that sum(r**2) == J_sevo."""
    out: dict[str, float] = {}
    for aid, r in res["lit_rows"].items():
        w = _as_float(r.get("weight", 1.0))
        denom = math.hypot(_as_float(r["se_pct"]), TAU_PRIMARY)
        out[f"lit:{aid}"] = math.sqrt(w) * (_as_float(r["model_pct"]) - _as_float(r["obs_pct"])) / denom
    sm = res["sevo_vdb"]
    im, ise = _as_float(sm["induction_map"][0]), _as_float(sm["induction_map"][1])
    out["vdb:sevo_ind"] = im / math.hypot(ise, TAU_V)
    em = _as_float(sm["ext_maint_all_map"][0])
    ese = _as_float(sm["ext_maint_all_map"][1])
    want_maint = math.isfinite(em) if include_maint is None else bool(include_maint)
    if want_maint:
        out["vdb:sevo_ext_maint"] = em / math.hypot(ese, TAU_V)
    return out


def _objective_shifts(base_r: dict[str, float], pert_r: dict[str, float]) -> dict[str, float]:
    return {
        k: round(pert_r[k] - base_r[k], 5)
        for k in base_r
        if k in pert_r and math.isfinite(base_r[k]) and math.isfinite(pert_r[k])
    }


def _signed_shifts(base_vec: dict[str, tuple[float, float]], pert_vec: dict[str, tuple[float, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, (b_val, denom) in base_vec.items():
        if k in pert_vec and math.isfinite(b_val) and math.isfinite(pert_vec[k][0]) and denom > 0.0:
            out[k] = round((pert_vec[k][0] - b_val) / denom, 4)
    return out


def _tiva_guardrail_ok(
    base_res: dict[str, Any],
    cand_res: dict[str, Any],
    *,
    frozen_peak_hr: float | None = None,
    require_maint: bool | None = None,
) -> bool:
    cand_base_pk = _as_float(base_res["tiva_vdb"]["hr_3_10m_peak30s"][0])
    hist_pk = float(HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS)
    if frozen_peak_hr is not None:
        base_pk = max(hist_pk, _as_float(frozen_peak_hr))
    else:
        base_pk = max(hist_pk, cand_base_pk) if math.isfinite(cand_base_pk) else hist_pk
    req_maint = (
        math.isfinite(_as_float(base_res["tiva_vdb"]["open_supine_maint_map"][0]))
        if require_maint is None
        else bool(require_maint)
    )
    ok, _ = evaluate_tiva_guardrails(
        cand_res["tiva_vdb"],
        lit_max_abs_z=_as_float(cand_res["max_abs_z"]),
        prop_only_hr_summary=cand_res.get("prop_only_hr_summary"),
        sevo_ind_m=cand_res.get("sevo_ind_vdb"),
        baseline_peak_30s_hr=base_pk,
        require_maint=req_maint,
        require_pre_intub_hr=True,
    )
    return ok


def _sevo_guardrail_ok(
    base_res: dict[str, Any],
    cand_res: dict[str, Any],
    *,
    require_maint: bool | None = None,
) -> bool:
    req_maint = (
        math.isfinite(_as_float(base_res["sevo_vdb"]["ext_maint_all_map"][0]))
        if require_maint is None
        else bool(require_maint)
    )
    ok, _ = evaluate_sevo_guardrails(
        cand_res["sevo_vdb"],
        lit_max_abs_z=_as_float(cand_res["max_abs_z"]),
        require_ext_maint=req_maint,
        require_pre_intub_hr=True,
    )
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("quick", "final"), default="quick")
    ap.add_argument("--domain", choices=("both", "tiva", "sevo"), default="both")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--base-override", type=str, default=None, help="JSON dict of base overrides to center perturbations around")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base_ov: dict[str, Any] = json.loads(args.base_override) if args.base_override else {}

    t_start = time.perf_counter()
    tiva_pool, sevo_ind_pool, sevo_ext_pool, tiva_maint_pool, sevo_maint_pool = _load_retained_pools()
    tiva_maint_ids = {int(item[0]["caseid"]) for item in tiva_maint_pool}
    sevo_maint_ids = {int(item[0]["caseid"]) for item in sevo_maint_pool}
    fingerprint = compute_sensitivity_fingerprint(
        base_ov or None,
        tiva_pool,
        sevo_ext_pool,
        sevo_ind_pool=sevo_ind_pool,
        tiva_maint_pool=tiva_maint_pool,
        sevo_maint_pool=sevo_maint_pool,
    )
    frozen_peak_hr = _load_frozen_peak_hr()
    print(
        f"Loaded retained pools: TIVA={len(tiva_pool)} (maint={len(tiva_maint_pool)}), "
        f"Sevo_ind={len(sevo_ind_pool)}, Sevo_ext={len(sevo_ext_pool)} (maint={len(sevo_maint_pool)}) "
        f"[fp={fingerprint}]",
        flush=True,
    )

    specs = build_param_specs(base_override=base_ov or None)
    if (args.domain != "both" or bool(base_ov)) and args.out is None:
        raise SystemExit(
            "Partial or --base-override runs require explicit --out "
            "to avoid overwriting canonical sensitivity_<mode>.json"
        )
    out_path = args.out or (RESULTS_DIR / f"sensitivity_{args.mode}.json")
    payload: dict[str, Any] = {"generated": utc_date(), "mode": args.mode, "fingerprint": fingerprint}
    if base_ov:
        payload["base_override"] = base_ov

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.domain in ("both", "tiva"):
            tiva_specs = [
                s for s in specs
                if s.domain == "tiva" and (args.mode != "quick" or s.key != "_tonic_svr_fraction")
            ]
            t0 = time.perf_counter()
            base_tiva = _eval_tiva_config(
                base_ov or None, tiva_pool, sevo_ind_pool, mode=args.mode, workers=args.workers,
                executor=executor, tiva_maint_ids=tiva_maint_ids,
            )
            base_vec = _tiva_target_vector(base_tiva)
            req_maint = args.mode == "final"
            base_r = _tiva_objective_residuals(base_tiva, include_maint=req_maint)
            base_cross_r = _tiva_cross_sevo_objective_residuals(base_tiva)
            base_tiva_ok = _tiva_guardrail_ok(
                base_tiva, base_tiva, frozen_peak_hr=frozen_peak_hr, require_maint=req_maint
            )
            print(
                f"TIVA baseline ({args.mode}): J_TIVA={base_tiva['J_TIVA']:.2f} "
                f"(lit {base_tiva['J_TIVA_lit']:.2f}, vdb {base_tiva['J_TIVA_vdb']:.2f}, ok={base_tiva_ok}) "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

            tiva_entries: list[dict[str, Any]] = []
            for idx, spec in enumerate(tiva_specs, start=1):
                entry: dict[str, Any] = {
                    "key": spec.key, "label": spec.label, "base": spec.base_desc,
                    "low": None, "high": None,
                }
                for side, ov in (("low", spec.low_override), ("high", spec.high_override)):
                    if ov is None:
                        continue
                    t0 = time.perf_counter()
                    cand = _eval_tiva_config(
                        ov, tiva_pool, sevo_ind_pool, mode=args.mode, workers=args.workers,
                        run_sevo_ind=True, executor=executor,
                        fast_tiva_se=base_tiva["tiva_vdb"], fast_sevo_se=base_tiva["sevo_ind_vdb"],
                        tiva_maint_ids=tiva_maint_ids,
                    )
                    c_vec = _tiva_target_vector(cand)
                    c_r = _tiva_objective_residuals(cand, include_maint=req_maint)
                    ok = _tiva_guardrail_ok(
                        base_tiva, cand, frozen_peak_hr=frozen_peak_hr, require_maint=req_maint
                    )
                    j_tot = float(cand["J_TIVA"])
                    j_lit = float(cand["J_TIVA_lit"])
                    j_vdb = float(cand["J_TIVA_vdb"])
                    shifts = _signed_shifts(base_vec, c_vec)
                    obj_shifts = _objective_shifts(base_r, c_r)
                    cross_obj_shifts: dict[str, float] | None = None
                    if base_cross_r:
                        c_cross = _tiva_cross_sevo_objective_residuals(cand)
                        cross_obj_shifts = _objective_shifts(base_cross_r, c_cross)
                    d_j = j_tot - base_tiva["J_TIVA"]
                    rel_j = d_j / base_tiva["J_TIVA"]
                    side_payload: dict[str, Any] = {
                        "override": ov,
                        "J_TIVA": round(j_tot, 3),
                        "J_TIVA_lit": round(j_lit, 3),
                        "J_TIVA_vdb": round(j_vdb, 3),
                        "delta_J": round(d_j, 3),
                        "rel_delta_J": round(rel_j, 4),
                        "guardrails_ok": ok,
                        "shifts": shifts,
                        "obj_shifts": obj_shifts,
                    }
                    if cross_obj_shifts is not None:
                        side_payload["cross_sevo_obj_shifts"] = cross_obj_shifts
                    entry[side] = side_payload
                    print(
                        f"  [TIVA {idx:2d}/{len(tiva_specs)}] {spec.key:32s} {side:4s}: "
                        f"J={j_tot:6.2f} (dJ={d_j:+6.2f}, lit={j_lit:5.2f}, vdb={j_vdb:5.2f}) "
                        f"ok={ok} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                tiva_entries.append(entry)

            tiva_out: dict[str, Any] = {
                "baseline": base_tiva,
                "baseline_obj_residuals": {k: round(v, 5) for k, v in base_r.items()},
                "parameters": tiva_entries,
            }
            if base_cross_r:
                tiva_out["baseline_cross_sevo_obj_residuals"] = {k: round(v, 5) for k, v in base_cross_r.items()}
            payload["tiva"] = tiva_out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")

        if args.domain in ("both", "sevo"):
            sevo_specs = [s for s in specs if s.domain == "sevo"]
            sevo_pool = sevo_ext_pool if args.mode == "final" else sevo_ind_pool
            t0 = time.perf_counter()
            base_sevo = _eval_sevo_config(
                base_ov or None, sevo_pool, mode=args.mode, workers=args.workers,
                executor=executor, sevo_maint_ids=sevo_maint_ids,
            )
            base_svec = _sevo_target_vector(base_sevo)
            req_maint_sevo = args.mode == "final"
            base_sr = _sevo_objective_residuals(base_sevo, include_maint=req_maint_sevo)
            base_sevo_ok = _sevo_guardrail_ok(base_sevo, base_sevo, require_maint=req_maint_sevo)
            print(
                f"SEVO baseline ({args.mode}): J_sevo={base_sevo['J_sevo']:.2f} "
                f"(lit {base_sevo['J_sevo_lit']:.2f}, vdb {base_sevo['J_sevo_vdb']:.2f}, ok={base_sevo_ok}) "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

            sevo_entries: list[dict[str, Any]] = []
            for idx, spec in enumerate(sevo_specs, start=1):
                entry = {"key": spec.key, "label": spec.label, "base": spec.base_desc, "low": None, "high": None}
                for side, ov in (("low", spec.low_override), ("high", spec.high_override)):
                    if ov is None:
                        continue
                    t0 = time.perf_counter()
                    cand = _eval_sevo_config(
                        ov, sevo_pool, mode=args.mode, workers=args.workers,
                        executor=executor, fast_sevo_se=base_sevo["sevo_vdb"],
                        sevo_maint_ids=sevo_maint_ids,
                    )
                    c_vec = _sevo_target_vector(cand)
                    c_r = _sevo_objective_residuals(cand, include_maint=req_maint_sevo)
                    ok = _sevo_guardrail_ok(base_sevo, cand, require_maint=req_maint_sevo)
                    j_tot = float(cand["J_sevo"])
                    j_lit = float(cand["J_sevo_lit"])
                    j_vdb = float(cand["J_sevo_vdb"])
                    shifts = _signed_shifts(base_svec, c_vec)
                    obj_shifts = _objective_shifts(base_sr, c_r)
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
                        "obj_shifts": obj_shifts,
                    }
                    print(
                        f"  [SEVO {idx:2d}/{len(sevo_specs)}] {spec.key:32s} {side:4s}: "
                        f"J={j_tot:6.2f} (dJ={d_j:+6.2f}, lit={j_lit:5.2f}, vdb={j_vdb:5.2f}) "
                        f"ok={ok} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                sevo_entries.append(entry)

            payload["sevo"] = {
                "baseline": base_sevo,
                "baseline_obj_residuals": {k: round(v, 5) for k, v in base_sr.items()},
                "parameters": sevo_entries,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} in {(time.perf_counter() - t_start) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
