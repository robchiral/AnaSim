"""Strictly out-of-sample external head-to-head comparison on DOSE-I (opioid-free propofol sedation).

Evaluates AnaSim (calibrated default and uncalibrated Su 2023 ablation), PAS 2.0 (VitalDB
and Su 2023), and AReS (released 5-s and diagnostic 1-s baseline-anchored) on identical
recorded propofol bolus histories from the DOSE-I German endoscopy/bronchoscopy procedural
sedation cohort (Garbe et al., 2026, Zenodo DOI 10.5281/zenodo.18483292).

None of the six simulator configurations was calibrated on DOSE-I, providing a real-world
out-of-sample test of single-drug propofol identifiability alongside the in-sample
published propofol-only studies.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.core.state import SimulationConfig  # noqa: E402
from validation.comparison.adapters import (  # noqa: E402
    RESULTS_DIR,
    SU_2023_HEMO_OVERRIDES,
    PatientSpec,
    bootstrap_ci,
    replay_hemo_ares,
    replay_hemo_pas,
)
from validation.dose_i.dose_i_data import (  # noqa: E402
    CACHE_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_WORKERS,
    SOURCE,
    patient_from_dose_i,
)
from validation.dose_i.dose_i_sedation import (  # noqa: E402
    DEFAULT_FIO2,
    DEFAULT_MAINTENANCE_FLUID_ML_HR,
    _in_intervals,
    collect_sedation_tasks,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    STOP,
    apply_hemo_override,
    cuff_model,
    step_headless,
)

DOSE_I_MODELS: list[tuple[str, str]] = [
    ("anasim_default", "AnaSim (default, VitalDB-cal)"),
    ("pas_vitaldb", "PAS 2.0 (VitalDB)"),
    ("anasim_su", "AnaSim (Su 2023 uncalibrated)"),
    ("pas_su", "PAS 2.0 (Su 2023)"),
    ("ares_shipped", "AReS (as shipped, t_s=5 s)"),
    ("ares_corrected", "AReS (anchored-base, exact 1 s)"),
]

BOLUS_PULSE_S = 10.0


def _replay_dose_i_anasim(
    payload: dict[str, Any],
    grid: np.ndarray,
    u_prop: np.ndarray,
    *,
    hemo_overrides: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Run headless spontaneous-breathing AnaSim sedation replay on a uniform 1-s propofol rate grid."""
    subj = payload["subject"]
    baseline_map = float(payload["baseline_map"])
    baseline_hr = float(payload["baseline_hr"])
    baseline_rr_obs = float(payload["baseline_rr_obs"])
    use_obs_rr = bool(payload["use_observed_baseline_rr"])
    fio2 = float(payload["fio2"])
    b_rr = float(np.clip(baseline_rr_obs, 8.0, 28.0)) if (use_obs_rr and payload["has_rr_eval"]) else 12.0

    pat = patient_from_dose_i(
        subj,
        baseline_map=baseline_map,
        baseline_hr=baseline_hr,
        baseline_rr=b_rr,
        position=str(payload.get("position", "supine")),
    )
    if hemo_overrides:
        apply_hemo_override(hemo_overrides)
    try:
        eng = SimulationEngine(
            pat,
            SimulationConfig(
                mode="awake",
                dt=1.0,
                concomitant_opioids=False,
                sevoflurane_enabled=False,
                rng_seed=1,
                maintenance_fluid_ml_hr=DEFAULT_MAINTENANCE_FLUID_ML_HR,
            ),
        )
    finally:
        if hemo_overrides:
            apply_hemo_override(None)

    eng.start()
    if fio2 <= 0.215:
        eng.set_airway_mode("None")
    else:
        eng.set_airway_mode("Mask")
        eng.set_bag_mask_ventilation(False, p_max=0.0)
        o2_flow = float(np.clip(6.0 * (fio2 - 0.21) / 0.79, 0.2, 6.0))
        air_flow = max(0.0, 6.0 - o2_flow)
        eng.set_fgf(o2_flow, air_flow)

    n = len(grid)
    out_map = np.empty(n, dtype=float)
    out_sbp = np.empty(n, dtype=float)
    out_hr = np.empty(n, dtype=float)
    out_map[0] = eng.state.map
    out_sbp[0] = eng.state.sbp
    out_hr[0] = eng.state.hr

    for i in range(1, n):
        eng.infusion_rates["propofol"] = float(u_prop[i - 1])
        step_headless(eng, 1.0)
        out_map[i] = eng.state.map
        out_sbp[i] = eng.state.sbp
        out_hr[i] = eng.state.hr

    return {"map": out_map, "sbp": out_sbp, "hr": out_hr}


def _eval_dose_i_case(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker: run all six simulator configurations on one DOSE-I subject."""
    subj = payload["subject"]
    prop_boluses = [(float(t), float(d)) for t, d in payload["prop_boluses"]]
    endo_intervals = [(float(a), float(b)) for a, b in payload["endo_intervals"]]
    t_record_end = float(payload["t_record_end"])
    baseline_map = float(payload["baseline_map"])
    baseline_hr = float(payload["baseline_hr"])

    # Uniform 1-s grid aligned to multiples of 5 s so AReS t_s=5 s receives identical propofol mass.
    t_start = -60.0
    t_stop = float(math.ceil((t_record_end + 10.0) / 5.0) * 5.0)
    grid = np.arange(t_start, t_stop + 1.0, 1.0, dtype=float)
    n = len(grid)

    u_prop = np.zeros(n, dtype=float)
    for t_b, dose_mg in prop_boluses:
        idx0 = int(round((t_b - t_start) / 5.0) * 5)
        idx0 = max(0, min(n - int(BOLUS_PULSE_S) - 1, idx0))
        idx1 = idx0 + int(BOLUS_PULSE_S)
        u_prop[idx0:idx1] += dose_mg / BOLUS_PULSE_S
    u_remi = np.zeros(n, dtype=float)

    spec = PatientSpec(
        age=float(subj["age"]),
        height_cm=float(subj["height_cm"]),
        weight_kg=float(subj["weight_kg"]),
        sex=str(subj["sex"]).strip().lower(),
        baseline_map=baseline_map,
        baseline_hr=baseline_hr,
    )

    traces = {
        "anasim_default": _replay_dose_i_anasim(payload, grid, u_prop),
        "anasim_su": _replay_dose_i_anasim(payload, grid, u_prop, hemo_overrides=SU_2023_HEMO_OVERRIDES),
        "pas_vitaldb": replay_hemo_pas(
            spec, u_prop, u_remi, dt=1.0, hemo_model="VitalDB", opiate=False, dist_profile=None,
        ),
        "pas_su": replay_hemo_pas(
            spec, u_prop, u_remi, dt=1.0, hemo_model="Su", opiate=False, dist_profile=None,
        ),
        "ares_shipped": replay_hemo_ares(
            spec, u_prop, u_remi, dt=1.0, opiates=False, intub_s=None, mode="as_shipped", t_s=5,
        ),
        "ares_corrected": replay_hemo_ares(
            spec, u_prop, u_remi, dt=1.0, opiates=False, intub_s=None, mode="corrected",
        ),
    }

    bp_t = np.asarray(payload["bp_t"], dtype=float)
    bp_map = np.asarray(payload["bp_map"], dtype=float)
    bp_sbp = np.asarray(payload["bp_sbp"], dtype=float)
    hr_t = np.asarray(payload["hr_t"], dtype=float)
    hr_v = np.asarray(payload["hr_v"], dtype=float)
    t_endo_last = endo_intervals[-1][1] if endo_intervals else float("inf")

    has_map = bool(payload["has_map_eval"])
    t_ev = np.array([], dtype=float)
    rec_map = np.array([], dtype=float)
    stop_end = 0
    if has_map:
        t_pre_bp_s = float(payload["t_pre_bp_s"])
        eval_mask = bp_t >= max(60.0, t_pre_bp_s + 30.0)
        if eval_mask.any():
            t_ev = bp_t[eval_mask]
            rec_map = bp_map[eval_mask]
            rec_sbp = bp_sbp[eval_mask]
            rec_hr_at_bp = (
                np.interp(t_ev, hr_t, hr_v, left=np.nan, right=np.nan)
                if len(hr_t) >= 2
                else np.full_like(t_ev, np.nan)
            )
            trigger = np.flatnonzero(
                (rec_map < STOP[0])
                | (np.isfinite(rec_sbp) & (rec_sbp < STOP[1]))
                | (np.isfinite(rec_hr_at_bp) & (rec_hr_at_bp < STOP[2]))
            )
            stop_end = int(trigger[0]) + 1 if len(trigger) else len(t_ev)
        else:
            has_map = False

    has_hr = bool(payload["has_hr_eval"])
    hr_eval_mask = (hr_t >= 60.0) & (hr_t <= t_record_end)
    if not hr_eval_mask.any():
        has_hr = False

    out_models: dict[str, Any] = {}
    for key, tr in traces.items():
        m_out: dict[str, Any] = {
            "map_err_all": math.nan,
            "map_err_stop": math.nan,
            "mae_all": math.nan,
            "mae_stop": math.nan,
            "rmse_stop": math.nan,
            "mdpe_stop": math.nan,
            "mdape_stop": math.nan,
            "hr_err": math.nan,
            "hr_mae": math.nan,
            "win_err_stop": {},
            "win_err_all": {},
            "nadir_rec_pct": math.nan,
            "nadir_mod_pct": math.nan,
        }
        if has_map:
            pred_map = cuff_model(t_ev, grid, tr["map"])
            err_all = pred_map - rec_map
            err_stop = err_all[:stop_end]
            p_s, m_s = pred_map[:stop_end], rec_map[:stop_end]
            pe = 100.0 * (m_s - p_s) / np.maximum(p_s, 1e-3)
            t_s = t_ev[:stop_end]

            win_stop: dict[str, float] = {}
            win_all: dict[str, float] = {}
            for label, ma, ms in (
                ("1-5 min", (t_ev >= 60.0) & (t_ev < 300.0), (t_s >= 60.0) & (t_s < 300.0)),
                ("5-10 min", (t_ev >= 300.0) & (t_ev < 600.0), (t_s >= 300.0) & (t_s < 600.0)),
                ("10-20 min", (t_ev >= 600.0) & (t_ev < 1200.0), (t_s >= 600.0) & (t_s < 1200.0)),
                ("during endoscopy", _in_intervals(t_ev, endo_intervals), _in_intervals(t_s, endo_intervals)),
                ("post-endoscopy", t_ev > t_endo_last, t_s > t_endo_last),
            ):
                if ma.any():
                    win_all[label] = float(err_all[ma].mean())
                if ms.any():
                    win_stop[label] = float(err_stop[ms].mean())

            m_out.update(
                {
                    "map_err_all": float(err_all.mean()),
                    "map_err_stop": float(err_stop.mean()),
                    "mae_all": float(np.mean(np.abs(err_all))),
                    "mae_stop": float(np.mean(np.abs(err_stop))),
                    "rmse_stop": float(np.sqrt(np.mean(err_stop ** 2))),
                    "mdpe_stop": float(np.median(pe)),
                    "mdape_stop": float(np.median(np.abs(pe))),
                    "win_err_stop": win_stop,
                    "win_err_all": win_all,
                    "nadir_rec_pct": float(100.0 * (rec_map.min() / baseline_map - 1.0)),
                    "nadir_mod_pct": float(100.0 * (pred_map.min() / baseline_map - 1.0)),
                }
            )
        if has_hr:
            pred_hr = np.interp(hr_t[hr_eval_mask], grid, tr["hr"])
            err_hr = pred_hr - hr_v[hr_eval_mask]
            m_out["hr_err"] = float(err_hr.mean())
            m_out["hr_mae"] = float(np.mean(np.abs(err_hr)))
        out_models[key] = m_out

    return {
        "subject_id": subj["subject_id"],
        "has_map": has_map,
        "has_hr": has_hr,
        "beta_blocker": bool(subj.get("drugs_bblocker")),
        "chronic_opioid": bool(subj.get("drugs_opioids")),
        "is_bronchoscopy": bool(subj.get("is_bronchoscopy")),
        "age": float(subj["age"]),
        "bmi": float(subj["bmi"]),
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "n_bp_all": len(t_ev) if has_map else 0,
        "n_bp_stop": int(stop_end) if has_map else 0,
        "models": out_models,
    }


def _paired_bootstrap(
    rows: list[dict[str, Any]],
    comp_key: str,
    ref_key: str = "anasim_default",
    *,
    field: str = "map_err_stop",
    mae_field: str = "mae_stop",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired patient-level bootstrap for MAE and absolute-bias differences (comparator minus reference)."""
    a_err = np.array([r["models"][ref_key][field] for r in rows], dtype=float)
    b_err = np.array([r["models"][comp_key][field] for r in rows], dtype=float)
    a_mae = np.array([r["models"][ref_key][mae_field] for r in rows], dtype=float)
    b_mae = np.array([r["models"][comp_key][mae_field] for r in rows], dtype=float)
    n = len(rows)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    mae_diff_pt = float(np.mean(b_mae - a_mae))
    mae_boots = np.mean(b_mae[idx] - a_mae[idx], axis=1)
    abs_bias_pt = float(abs(np.mean(b_err)) - abs(np.mean(a_err)))
    abs_bias_boots = np.abs(np.mean(b_err[idx], axis=1)) - np.abs(np.mean(a_err[idx], axis=1))
    bias_diff_pt = float(np.mean(b_err - a_err))
    bias_boots = np.mean(b_err[idx] - a_err[idx], axis=1)

    return {
        "n": n,
        "mae_diff": [mae_diff_pt, float(np.percentile(mae_boots, 2.5)), float(np.percentile(mae_boots, 97.5))],
        "abs_bias_diff": [
            abs_bias_pt,
            float(np.percentile(abs_bias_boots, 2.5)),
            float(np.percentile(abs_bias_boots, 97.5)),
        ],
        "bias_diff": [bias_diff_pt, float(np.percentile(bias_boots, 2.5)), float(np.percentile(bias_boots, 97.5))],
    }


def _summarize_models(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    map_rows = [r for r in rows if r["has_map"]]
    hr_rows = [r for r in rows if r["has_hr"]]
    no_bb_map = [r for r in map_rows if not r["beta_blocker"]]
    no_bb_hr = [r for r in hr_rows if not r["beta_blocker"]]

    summary: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for key, label in DOSE_I_MODELS:
        m_stop = np.array([r["models"][key]["map_err_stop"] for r in map_rows], dtype=float)
        m_all = np.array([r["models"][key]["map_err_all"] for r in map_rows], dtype=float)
        mae_s = np.array([r["models"][key]["mae_stop"] for r in map_rows], dtype=float)
        mae_a = np.array([r["models"][key]["mae_all"] for r in map_rows], dtype=float)
        rmse_s = np.array([r["models"][key]["rmse_stop"] for r in map_rows], dtype=float)
        mdpe_s = np.array([r["models"][key]["mdpe_stop"] for r in map_rows], dtype=float)
        mdape_s = np.array([r["models"][key]["mdape_stop"] for r in map_rows], dtype=float)
        hr_all = np.array([r["models"][key]["hr_err"] for r in hr_rows], dtype=float)
        hr_mae = np.array([r["models"][key]["hr_mae"] for r in hr_rows], dtype=float)
        hr_map_sub = np.array([r["models"][key]["hr_err"] for r in map_rows if r["has_hr"]], dtype=float)
        m_nobb = np.array([r["models"][key]["map_err_stop"] for r in no_bb_map], dtype=float)
        hr_nobb = np.array([r["models"][key]["hr_err"] for r in no_bb_hr], dtype=float)

        wins: dict[str, Any] = {}
        for w in ("1-5 min", "5-10 min", "10-20 min", "during endoscopy", "post-endoscopy"):
            vals = np.array(
                [r["models"][key]["win_err_stop"][w] for r in map_rows if w in r["models"][key]["win_err_stop"]],
                dtype=float,
            )
            if len(vals) >= 3:
                wins[w] = {"n": len(vals), "bias": list(bootstrap_ci(vals, n_boot=2000, seed=seed))}

        age_strata: dict[str, Any] = {}
        for a_lbl, pred in (
            ("Age < 50", lambda a: a < 50.0),
            ("Age 50-69", lambda a: 50.0 <= a < 70.0),
            ("Age >= 70", lambda a: a >= 70.0),
        ):
            sub_a = np.array([r["models"][key]["map_err_stop"] for r in map_rows if pred(r["age"])], dtype=float)
            if len(sub_a) >= 3:
                age_strata[a_lbl] = {"n": len(sub_a), "bias": list(bootstrap_ci(sub_a, n_boot=2000, seed=seed))}

        summary[key] = {
            "label": label,
            "n_map": len(map_rows),
            "n_hr": len(hr_rows),
            "map_bias_stop": list(bootstrap_ci(m_stop, n_boot=2000, seed=seed)),
            "map_bias_all": list(bootstrap_ci(m_all, n_boot=2000, seed=seed)),
            "map_mae_stop": list(bootstrap_ci(mae_s, n_boot=2000, seed=seed)),
            "map_mae_all": list(bootstrap_ci(mae_a, n_boot=2000, seed=seed)),
            "map_rmse_stop": list(bootstrap_ci(rmse_s, n_boot=2000, seed=seed)),
            "mdpe_stop": list(bootstrap_ci(mdpe_s, stat="median", n_boot=2000, seed=seed)),
            "mdape_stop": list(bootstrap_ci(mdape_s, stat="median", n_boot=2000, seed=seed)),
            "no_beta_blocker_map_bias_stop": list(bootstrap_ci(m_nobb, n_boot=2000, seed=seed)),
            "hr_bias_all": list(bootstrap_ci(hr_all, n_boot=2000, seed=seed)),
            "hr_mae_all": list(bootstrap_ci(hr_mae, n_boot=2000, seed=seed)),
            "hr_bias_map_subset": list(bootstrap_ci(hr_map_sub, n_boot=2000, seed=seed)),
            "no_beta_blocker_hr_bias": list(bootstrap_ci(hr_nobb, n_boot=2000, seed=seed)),
            "windows_stop": wins,
            "age_strata_stop": age_strata,
            "nadir_rec_pct_median": float(np.median([r["models"][key]["nadir_rec_pct"] for r in map_rows])),
            "nadir_mod_pct_median": float(np.median([r["models"][key]["nadir_mod_pct"] for r in map_rows])),
        }
        if key != "anasim_default":
            paired[key] = {
                "stop": _paired_bootstrap(map_rows, key, field="map_err_stop", mae_field="mae_stop", seed=seed),
                "all": _paired_bootstrap(map_rows, key, field="map_err_all", mae_field="mae_all", seed=seed),
            }
    return {
        "n_subjects": len(rows),
        "n_map": len(map_rows),
        "n_hr": len(hr_rows),
        "n_no_beta_blocker_map": len(no_bb_map),
        "n_no_beta_blocker_hr": len(no_bb_hr),
        "models": summary,
        "paired_vs_anasim_default": paired,
    }


def _fmt_ci(vals: list[float], *, signed: bool = False, digits: int = 1) -> str:
    pt, lo, hi = vals
    if not math.isfinite(pt):
        return "-"
    s = "+" if signed else ""
    return f"{pt:{s}.{digits}f} ({lo:{s}.{digits}f} to {hi:{s}.{digits}f})"


def _build_markdown(out: dict[str, Any]) -> str:
    s = out["strict"]
    lines = [
        "# Head-to-head external simulator comparison on DOSE-I (opioid-free propofol sedation)",
        "",
        f"Generated {out['generated']}. Out-of-sample for all six simulator configurations.",
        "",
        "## Methods",
        "",
        "Replays identical propofol bolus trajectories (10-s pulses, zero opioids, no intubation",
        "or surgical disturbance) across adult endoscopic and bronchoscopic sedation recordings",
        "inside AnaSim's patient domain (excluding propofol extravasation `PARA`). Primary MAP",
        f"evaluation uses strict pre-drug NIBP (`t < 0 s`, n={s['n_map']}; VitalDB stopping rule",
        "`MAP < 65`, `SBP < 90`, or `HR < 45` plus unstopped sensitivity). ECG HR is evaluated",
        f"across all subjects with pre-drug HR (n={s['n_hr']}). Confidence intervals use 2,000",
        "patient-level percentile bootstrap resamples.",
        "",
        f"## 1. Opioid-free propofol MAP prediction (strict pre-drug NIBP, n={s['n_map']})",
        "",
        "| Simulator | Stop-rule bias (95% CI) | Unstopped bias (95% CI) | Stop-rule MAE (95% CI) | 1-5 min | 5-10 min | 10-20 min | Med. nadir rec / mod |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for key, label in DOSE_I_MODELS:
        m = s["models"][key]
        w = m["windows_stop"]
        w15 = f"{w['1-5 min']['bias'][0]:+.1f}" if "1-5 min" in w else "-"
        w510 = f"{w['5-10 min']['bias'][0]:+.1f}" if "5-10 min" in w else "-"
        w1020 = f"{w['10-20 min']['bias'][0]:+.1f}" if "10-20 min" in w else "-"
        lines.append(
            f"| {label} | {_fmt_ci(m['map_bias_stop'], signed=True)} | "
            f"{_fmt_ci(m['map_bias_all'], signed=True)} | {_fmt_ci(m['map_mae_stop'])} | "
            f"{w15} | {w510} | {w1020} | {m['nadir_rec_pct_median']:+.0f}% / {m['nadir_mod_pct_median']:+.0f}% |"
        )

    lines += [
        "",
        "### Age-stratified stop-rule MAP bias (mmHg, strict pre-drug NIBP)",
        "",
        "| Simulator | Age < 50 | Age 50-69 | Age >= 70 |",
        "|---|---|---|---|",
    ]
    for key, label in DOSE_I_MODELS:
        ag = s["models"][key].get("age_strata_stop", {})
        c1 = _fmt_ci(ag["Age < 50"]["bias"], signed=True) if "Age < 50" in ag else "-"
        c2 = _fmt_ci(ag["Age 50-69"]["bias"], signed=True) if "Age 50-69" in ag else "-"
        c3 = _fmt_ci(ag["Age >= 70"]["bias"], signed=True) if "Age >= 70" in ag else "-"
        lines.append(f"| {label} | {c1} | {c2} | {c3} |")

    lines += [
        "",
        "### Paired patient-level differences vs AnaSim (default, VitalDB-cal) — comparator minus AnaSim",
        "",
        "| Comparator | Stop-rule |bias| diff (95% CI) | Stop-rule MAE diff (95% CI) | Unstopped |bias| diff (95% CI) |",
        "|---|---|---|---|",
    ]
    for key, label in DOSE_I_MODELS:
        if key == "anasim_default":
            continue
        p = s["paired_vs_anasim_default"][key]
        lines.append(
            f"| {label} | {_fmt_ci(p['stop']['abs_bias_diff'], signed=True)} | "
            f"{_fmt_ci(p['stop']['mae_diff'], signed=True)} | "
            f"{_fmt_ci(p['all']['abs_bias_diff'], signed=True)} |"
        )

    lines += [
        "",
        f"## 2. ECG heart rate prediction (n={s['n_hr']}; no beta-blocker n={s['n_no_beta_blocker_hr']})",
        "",
        "| Simulator | HR bias, all (95% CI) | HR MAE, all (95% CI) | HR bias, no beta-blocker (95% CI) |",
        "|---|---|---|---|",
    ]
    for key, label in DOSE_I_MODELS:
        m = s["models"][key]
        lines.append(
            f"| {label} | {_fmt_ci(m['hr_bias_all'], signed=True)} | "
            f"{_fmt_ci(m['hr_mae_all'])} | {_fmt_ci(m['no_beta_blocker_hr_bias'], signed=True)} |"
        )

    if "cuff" in out:
        c = out["cuff"]
        lines += [
            "",
            f"## 3. Cuff-window baseline sensitivity (`t <= +30 s`, n={c['n_map']})",
            "",
            "| Simulator | Stop-rule bias (95% CI) | Unstopped bias (95% CI) | Stop-rule MAE (95% CI) |",
            "|---|---|---|---|",
        ]
        for key, label in DOSE_I_MODELS:
            m = c["models"][key]
            lines.append(
                f"| {label} | {_fmt_ci(m['map_bias_stop'], signed=True)} | "
                f"{_fmt_ci(m['map_bias_all'], signed=True)} | {_fmt_ci(m['map_mae_stop'])} |"
            )

    lines += ["", SOURCE]
    return "\n".join(lines) + "\n"


def run(
    *,
    cache_dir: Path = CACHE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = RESULTS_DIR,
    workers: int = DEFAULT_WORKERS,
    include_cuff_sensitivity: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "source": SOURCE,
        "bolus_pulse_s": BOLUS_PULSE_S,
        "fio2_anasim": DEFAULT_FIO2,
    }

    windows = ("strict", "cuff") if include_cuff_sensitivity else ("strict",)
    for bw in windows:
        tasks, total_n, exclusions = collect_sedation_tasks(
            cache_dir=cache_dir,
            raw_dir=raw_dir,
            baseline_window=bw,
            fio2=DEFAULT_FIO2,
            bolus_dur_s=0.0,
            endoscopy_stimulus="none",
            use_observed_baseline_rr=True,
            position_mode="clinical",
        )
        if bw == "cuff":
            # Only subjects with MAP evaluation needed for cuff-window MAP sensitivity.
            tasks = [t for t in tasks if t["has_map_eval"]]
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_eval_dose_i_case, tasks, chunksize=4))
        else:
            rows = [_eval_dose_i_case(t) for t in tasks]
        summary = _summarize_models(rows, seed=42)
        summary["total_subjects_screened"] = total_n
        summary["exclusions"] = dict(sorted(exclusions.items()))
        out[bw] = summary

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "compare_dose_i.json"
    md_path = output_dir / "compare_dose_i.md"
    json_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    md_path.write_text(_build_markdown(out))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--strict-only", action="store_true")
    args = parser.parse_args()
    out = run(
        cache_dir=args.cache_dir,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        workers=args.workers,
        include_cuff_sensitivity=not args.strict_only,
    )
    print(
        f"Wrote compare_dose_i report: strict n_map={out['strict']['n_map']} "
        f"n_hr={out['strict']['n_hr']}"
    )


if __name__ == "__main__":
    main()
