"""Head-to-head TIVA hemodynamics on VitalDB (induction and untreated open supine surgery).

Explicitly separates two calibration tiers:
- Uncalibrated literature tier (zero VitalDB tuning):
  * AnaSim (Su 2023 ablation)
  * PAS 2.0 (Su 2023)
  * AReS (as shipped, t_s=5 s)
  * AReS (baseline/dt-corrected diagnostic)
- VitalDB-calibrated tier (VitalDB is the development cohort for BOTH):
  * AnaSim (default, VitalDB-calibrated)
  * PAS 2.0 (VitalDB model + VitalDB disturbances)

Reuses exact cohort screening, cuff scoring, stop-rule censoring, and patient-offset likelihood
estimation from ``validation/vitaldb/vitaldb_tiva.py`` and ``vitaldb_replay.py``.
"""

from __future__ import annotations

import argparse
import functools
import math
import sys
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.calibration.target_suite import cohort_caseids_sha256  # noqa: E402
from validation.comparison.adapters import (  # noqa: E402
    RESULTS_DIR,
    SU_2023_HEMO_OVERRIDES,
    PatientSpec,
    bootstrap_ci,
    fmt_ci,
    replay_hemo_anasim,
    replay_hemo_ares,
    replay_hemo_pas,
)
from validation.stats import write_json_atomic  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    DEFAULT_WORKERS,
    SOURCE,
    Excluded,
    amount,
    domain_cases,
    is_legacy_hemo_core,
    numeric_track,
    optional_float,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    STOP,
    cuff_model,
    estimate,
    procedure,
    score_cuff_summary,
    treated,
    window_medians,
)
from validation.vitaldb.vitaldb_tiva import (  # noqa: E402
    INTUBATION_S,
    REQUIRED,
    eligible,
    peak,
    prepare_tiva_case,
)

MODEL_SPECS: list[tuple[str, str, str]] = [
    ("anasim_default", "AnaSim (calibrated)", "VitalDB-calibrated"),
    ("pas_vitaldb", "PAS 2.0 (VitalDB)", "VitalDB-calibrated"),
    ("anasim_su", "AnaSim (Su)", "Volunteer parameters"),
    ("pas_su", "PAS 2.0 (Su)", "Volunteer parameters"),
    ("ares_shipped", "AReS (as released, t_s=5 s)", "Volunteer parameters"),
    ("ares_corrected", "AReS (anchored-base, exact 1 s)", "Volunteer parameters"),
]


def _score_model(
    row: dict[str, Any],
    patient,
    case: dict[str, Any],
    *,
    times: np.ndarray,
    cuff_map: np.ndarray,
    cuff_sbp: np.ndarray,
    cuff_hr: np.ndarray,
    grid: np.ndarray,
    map_arr: np.ndarray,
    hr_arr: np.ndarray,
    onset: float,
    incision: float,
    baseline_map: float,
    tracks: dict[str, str],
    load,
    has_maintenance: bool,
    maintenance: tuple[float, float],
) -> dict[str, Any]:
    pred_2d = np.column_stack([map_arr, hr_arr, np.zeros_like(map_arr)])
    summary = score_cuff_summary(
        row,
        patient,
        case,
        times=times,
        cuff_map=cuff_map,
        cuff_sbp=cuff_sbp,
        cuff_hr=cuff_hr,
        grid=grid,
        predicted_map=map_arr,
        onset=onset,
        incision=incision,
        baseline_map=baseline_map,
    )
    # Add per-patient MAE, RMSE, MDPE, MDAPE on stop-rule-censored induction readings
    mod_cuff = cuff_model(times, grid, map_arr)
    err = mod_cuff - cuff_map
    trigger = np.flatnonzero((cuff_map < STOP[0]) | (cuff_sbp < STOP[1]) | (cuff_hr < STOP[2]))
    stop_end = int(trigger[0]) + 1 if len(trigger) else len(err)
    e_stop = err[:stop_end]
    p_stop = mod_cuff[:stop_end]
    m_stop = cuff_map[:stop_end]
    pe = 100.0 * (m_stop - p_stop) / np.maximum(p_stop, 1e-3)
    summary["ind_mae"] = float(np.mean(np.abs(e_stop)))
    summary["ind_rmse"] = float(np.sqrt(np.mean(e_stop ** 2)))
    summary["ind_mdpe"] = float(np.median(pe))
    summary["ind_mdape"] = float(np.median(np.abs(pe)))

    hr_time, hr_value = load(tracks["Solar8000/HR"])
    win = (hr_time >= onset + 180.0) & (hr_time < min(onset + 600.0, incision)) & (hr_value >= 40) & (hr_value <= 160)
    if win.sum() >= 30:
        t_win = hr_time[win]
        obs_hr = hr_value[win]
        model_hr = np.interp(t_win, grid, hr_arr)
        hr_summary: dict[str, Any] = dict(median_error=float(np.median(model_hr - obs_hr)))
        mod_pk = peak(model_hr, times=t_win, max_span_s=30.0)
        obs_pk = peak(obs_hr, times=t_win, max_span_s=30.0)
        if math.isfinite(mod_pk) and math.isfinite(obs_pk):
            hr_summary["peak_error"] = mod_pk - obs_pk
        summary["hr"] = hr_summary
    if has_maintenance:
        summary["before_incision"] = window_medians(tracks, grid, pred_2d, onset + 600.0, incision, track_loader=load)
        summary["maintenance"] = window_medians(tracks, grid, pred_2d, *maintenance, track_loader=load)
    return summary


def _evaluate_case(args: tuple[tuple[dict[str, Any], dict[str, str]], bool]) -> dict[str, Any]:
    candidate, include_ares = args
    case, tracks = candidate
    row: dict[str, Any] = dict(
        caseid=int(case["caseid"]),
        subjectid=int(case["subjectid"]),
        treated=treated(case),
        procedure=procedure(case),
        department=case["department"],
        asa=case["asa"],
        hypertensive=case["preop_htn"] == "1",
        legacy_core=is_legacy_hemo_core(case),
    )
    load = functools.cache(numeric_track)
    try:
        prep = prepare_tiva_case(
            case, tracks, dt=1.0, induction_only=False, maint_open_supine=True, track_loader=load,
        )
        onset = prep["onset"]
        opstart, opend = prep["opstart"], prep["opend"]
        incision, full_end = prep["incision"], prep["full_end"]
        times, cuff_map, cuff_sbp, cuff_hr = prep["times"], prep["cuff_map"], prep["cuff_sbp"], prep["cuff_hr"]
        baseline_map, baseline_hr = prep["baseline_map"], prep["baseline_hr"]
        patient = prep["patient"]
        maintenance, has_maintenance = prep["maintenance"], prep["has_maintenance"]
        grid = prep["grid"]
        u_prop = np.zeros(len(grid), dtype=float)
        u_prop[:-1] = prep["propofol_mg_s"]
        u_remi = np.zeros(len(grid), dtype=float)
        u_remi[:-1] = prep["remi_ug_s"]

        t0 = float(grid[0])
        intub_rel = onset + INTUBATION_S - t0
        surg_rel = opstart - t0 if opstart < full_end else None
        surg_end_rel = opend - t0 if opend < full_end else None
        vent_rel = onset + 90.0 - t0
        ebl = amount(case, "intraop_ebl")
        bleed_rate = ebl / max(1.0, (opend - opstart) / 60.0) if ebl else 0.0
        span_start = min(float(case["anestart"]), opstart)
        span_end = max(float(case["aneend"]), opend)
        duration_h = max(1.0, (span_end - span_start) / 3600.0)
        cryst_opt = optional_float(case, "intraop_crystalloid")
        fluid_rate = (1.0 * patient.weight) if cryst_opt is None else (cryst_opt / duration_h)

        sex = "male" if case["sex"] == "M" else "female"
        spec = PatientSpec(
            age=float(case["age"]),
            height_cm=float(case["height"]),
            weight_kg=float(case["weight"]),
            sex=sex,
            baseline_map=baseline_map,
            baseline_hr=baseline_hr,
            baseline_hb=optional_float(case, "preop_hb"),
            renal_function=patient.renal_function,
        )

        # Evaluate all simulator variants on identical input arrays
        traces: dict[str, dict[str, np.ndarray]] = {
            "anasim_default": replay_hemo_anasim(
                spec, u_prop, u_remi, dt=1.0,
                vent_start_s=vent_rel, intub_s=intub_rel,
                surgery_start_s=surg_rel, surgery_end_s=surg_end_rel,
                bleed_rate_ml_min=bleed_rate, maintenance_fluid_ml_hr=fluid_rate,
            ),
            "anasim_su": replay_hemo_anasim(
                spec, u_prop, u_remi, dt=1.0,
                hemo_overrides=SU_2023_HEMO_OVERRIDES,
                vent_start_s=vent_rel, intub_s=intub_rel,
                surgery_start_s=surg_rel, surgery_end_s=surg_end_rel,
                bleed_rate_ml_min=bleed_rate, maintenance_fluid_ml_hr=fluid_rate,
            ),
            "pas_su": replay_hemo_pas(
                spec, u_prop, u_remi, dt=1.0, hemo_model="Su",
            ),
            "pas_vitaldb": replay_hemo_pas(
                spec, u_prop, u_remi, dt=1.0, hemo_model="VitalDB",
                dist_profile="VitalDB", intub_s=intub_rel, surgery_start_s=surg_rel,
            ),
        }
        if include_ares:
            traces["ares_shipped"] = replay_hemo_ares(
                spec, u_prop, u_remi, dt=1.0,
                intub_s=intub_rel, surgery_start_s=surg_rel, mode="as_shipped", t_s=5,
            )
            traces["ares_corrected"] = replay_hemo_ares(
                spec, u_prop, u_remi, dt=1.0,
                intub_s=intub_rel, surgery_start_s=surg_rel, mode="corrected",
            )

        scored: dict[str, Any] = {}
        for key, tr in traces.items():
            scored[key] = _score_model(
                row, patient, case,
                times=times, cuff_map=cuff_map, cuff_sbp=cuff_sbp, cuff_hr=cuff_hr,
                grid=grid, map_arr=tr["map"], hr_arr=tr["hr"],
                onset=onset, incision=incision, baseline_map=baseline_map,
                tracks=tracks, load=load,
                has_maintenance=has_maintenance, maintenance=maintenance,
            )
    except Excluded as error:
        return {**row, "exclusion": str(error)}

    return {**row, "age": float(case["age"]), "models": scored}


def _summarize_model(rows: list[dict[str, Any]], key: str, rng: np.random.Generator) -> dict[str, Any]:
    mrows = [r["models"][key] for r in rows if key in r["models"]]
    if not mrows:
        return {}
    [(err_mean, err_lo, err_hi)], pat_sd, read_sd, _ = estimate(mrows, "primary", False, rng)
    mae = bootstrap_ci([r["ind_mae"] for r in mrows], stat="mean")
    rmse = bootstrap_ci([r["ind_rmse"] for r in mrows], stat="mean")
    mdpe = bootstrap_ci([r["ind_mdpe"] for r in mrows], stat="median")
    mdape = bootstrap_ci([r["ind_mdape"] for r in mrows], stat="median")

    course_out: dict[str, tuple[float, float]] = {}
    for label in ("1-2 min", "2-5 min", "lowest in 10 min", "10 min before incision"):
        pairs = [r["course"][label] for r in mrows if label in r["course"]]
        if pairs:
            arr = np.asarray(pairs, dtype=float)
            course_out[label] = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))

    untreated = [r for r in mrows if not r["treated"]]
    hr_list = [r["hr"]["median_error"] for r in untreated if "hr" in r]
    hr_ci = bootstrap_ci(hr_list, stat="mean") if hr_list else (float("nan"), float("nan"), float("nan"))

    paired_open = [
        r for r in untreated
        if r.get("maintenance") and r.get("before_incision") and r["procedure"] == "Open, supine"
    ]
    if paired_open:
        surg_map_err = bootstrap_ci(
            [r["maintenance"]["map"]["predicted"] - r["maintenance"]["map"]["observed"] for r in paired_open], stat="mean"
        )
        surg_hr_err = bootstrap_ci(
            [r["maintenance"]["hr"]["predicted"] - r["maintenance"]["hr"]["observed"] for r in paired_open], stat="mean"
        )
        rec_rise = float(np.mean([r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"] for r in paired_open]))
        mod_rise = float(np.mean([r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"] for r in paired_open]))
    else:
        surg_map_err = surg_hr_err = (float("nan"), float("nan"), float("nan"))
        rec_rise = mod_rise = float("nan")

    return {
        "n": len(mrows),
        "ind_map_err": {"pt": float(err_mean), "lo": float(err_lo), "hi": float(err_hi)},
        "pat_sd": float(pat_sd),
        "read_sd": float(read_sd),
        "ind_mae": {"pt": mae[0], "lo": mae[1], "hi": mae[2]},
        "ind_rmse": {"pt": rmse[0], "lo": rmse[1], "hi": rmse[2]},
        "ind_mdpe": {"pt": mdpe[0], "lo": mdpe[1], "hi": mdpe[2]},
        "ind_mdape": {"pt": mdape[0], "lo": mdape[1], "hi": mdape[2]},
        "course_med_pct": course_out,
        "ind_hr_err": {"pt": hr_ci[0], "lo": hr_ci[1], "hi": hr_ci[2], "n": len(hr_list)},
        "surg_open_n": len(paired_open),
        "surg_open_map_err": {"pt": surg_map_err[0], "lo": surg_map_err[1], "hi": surg_map_err[2]},
        "surg_open_hr_err": {"pt": surg_hr_err[0], "lo": surg_hr_err[1], "hi": surg_hr_err[2]},
        "surg_open_rec_rise": rec_rise,
        "surg_open_mod_rise": mod_rise,
    }


def _render_report(rows: list[dict[str, Any]], exclusions: Counter[str], eligible_count: int) -> tuple[str, dict[str, Any]]:
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    models_summary: dict[str, Any] = {}
    for key, _, _ in MODEL_SPECS:
        s = _summarize_model(rows, key, np.random.default_rng(20261128))
        if s:
            models_summary[key] = s

    lines = [
        "# Head-to-head VitalDB TIVA hemodynamic comparison: AnaSim vs PAS 2.0 vs AReS",
        "",
        f"Generated {date}. Identical propofol and remifentanil pump delivery across {len(rows)} of {eligible_count} eligible VitalDB TIVA cases. Because PAS 2.0 and AReS omit ventilation and fluid inputs, AnaSim uses simplified ventilation, fluid, and blood-loss inputs and models with an intubation response use a fixed 4-min intubation time (explaining differences from full VitalDB replays in `vitaldb_tiva.md`). Results separate VitalDB-calibrated and volunteer-parameter tiers; external comparisons are in `compare_mover.md`, `compare_dose_i.md`, and `compare_bis.md`.",
        "",
        "## Propofol to incision (stopping-rule MAP error, predicted minus measured)",
        "",
        "| Tier | Model | MAP error (mmHg, 95% CI) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | No-vasoactive HR err (bpm) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label, tier in MODEL_SPECS:
        if key not in models_summary:
            continue
        s = models_summary[key]
        lines.append(
            f"| {tier} | {label} "
            f"| {fmt_ci(s['ind_map_err']['pt'], s['ind_map_err']['lo'], s['ind_map_err']['hi'], 1)} "
            f"| {fmt_ci(s['ind_mae']['pt'], s['ind_mae']['lo'], s['ind_mae']['hi'], 1)} "
            f"| {fmt_ci(s['ind_rmse']['pt'], s['ind_rmse']['lo'], s['ind_rmse']['hi'], 1)} "
            f"| {fmt_ci(s['ind_mdpe']['pt'], s['ind_mdpe']['lo'], s['ind_mdpe']['hi'], 1)} "
            f"| {fmt_ci(s['ind_mdape']['pt'], s['ind_mdape']['lo'], s['ind_mdape']['hi'], 1)} "
            f"| {fmt_ci(s['ind_hr_err']['pt'], s['ind_hr_err']['lo'], s['ind_hr_err']['hi'], 1)} |"
        )

    lines += ["", "## Median fall in MAP from pre-induction (all readings without stopping)", ""]
    lines += [
        "| Model | 1-2 min | 2-5 min | Lowest in 10 min | 10 min before incision |",
        "|---|---:|---:|---:|---:|",
    ]
    first_key = next(iter(models_summary))
    c_rec = models_summary[first_key]["course_med_pct"]
    lines.append(
        "| **Measured (VitalDB)** | "
        + " | ".join(f"{c_rec[k][0]:.0f}%" if k in c_rec else "-" for k in ("1-2 min", "2-5 min", "lowest in 10 min", "10 min before incision"))
        + " |"
    )
    for key, label, _ in MODEL_SPECS:
        if key not in models_summary:
            continue
        cm = models_summary[key]["course_med_pct"]
        lines.append(
            f"| {label} | "
            + " | ".join(f"{cm[k][1]:.0f}%" if k in cm else "-" for k in ("1-2 min", "2-5 min", "lowest in 10 min", "10 min before incision"))
            + " |"
        )

    lines += ["", "## Open supine surgical maintenance without vasoactive drugs", ""]
    lines += [
        "| Tier | Model | n | Surgery MAP err (mmHg) | Surgery HR err (bpm) | Measured / Predicted surgical rise (mmHg) |",
        "|---|---|---:|---|---|---|",
    ]
    for key, label, tier in MODEL_SPECS:
        if key not in models_summary:
            continue
        s = models_summary[key]
        lines.append(
            f"| {tier} | {label} | {s['surg_open_n']} "
            f"| {fmt_ci(s['surg_open_map_err']['pt'], s['surg_open_map_err']['lo'], s['surg_open_map_err']['hi'], 1)} "
            f"| {fmt_ci(s['surg_open_hr_err']['pt'], s['surg_open_hr_err']['lo'], s['surg_open_hr_err']['hi'], 1)} "
            f"| +{s['surg_open_rec_rise']:.1f} / {s['surg_open_mod_rise']:+.1f} |"
        )

    lines += ["", f"Source: {SOURCE}", ""]
    caseids_sha = cohort_caseids_sha256(int(r["caseid"]) for r in rows)
    payload = {
        "generated": date,
        "eligible": eligible_count,
        "retained": len(rows),
        "caseids_sha256": caseids_sha,
        "exclusions": dict(exclusions),
        "models": models_summary,
    }
    return "\n".join(lines), payload


def _work_duration(ct: tuple[dict[str, Any], dict[str, str]]) -> float:
    """Estimated replay duration (s): only untreated Open, supine cases replay surgical maintenance."""
    case = ct[0]
    end_key = "opend" if (not treated(case) and procedure(case) == "Open, supine") else "opstart"
    return float(case.get(end_key) or 0) - float(case.get("anestart") or 0)


def _evaluate_case_indexed(
    args: tuple[int, tuple[dict[str, Any], dict[str, str]], bool],
) -> tuple[int, dict[str, Any]]:
    orig_idx, candidate, include_ares = args
    return orig_idx, _evaluate_case((candidate, include_ares))


def _evaluate_candidates(
    candidates: list[tuple[dict[str, Any], dict[str, str]]],
    *,
    include_ares: bool,
    workers: int,
    limit: int = 0,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Evaluate candidates longest-first for worker balance while restoring original candidate order."""
    orig_order = list(enumerate(candidates))
    scheduled = sorted(orig_order, key=lambda item: _work_duration(item[1]), reverse=True)
    work = [(orig_idx, cand, include_ares) for orig_idx, cand in scheduled]

    retained_by_idx: dict[int, dict[str, Any]] = {}
    exclusions: Counter[str] = Counter()

    def _consume(results_iter: Iterable[tuple[int, dict[str, Any]]]) -> None:
        for screened, (orig_idx, res) in enumerate(results_iter, 1):
            if "exclusion" in res:
                exclusions[res["exclusion"]] += 1
            else:
                retained_by_idx[orig_idx] = res
                if len(retained_by_idx) % 50 == 0:
                    print(
                        f"progress: retained={len(retained_by_idx)} screened={screened}/{len(candidates)}",
                        file=sys.stderr,
                        flush=True,
                    )
                if limit and len(retained_by_idx) >= limit:
                    break

    if workers <= 1:
        _consume(_evaluate_case_indexed(item) for item in work)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            _consume(pool.map(_evaluate_case_indexed, work, chunksize=1))

    rows = [retained_by_idx[idx] for idx in sorted(retained_by_idx)]
    return rows, exclusions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on retained cases (0=all)")
    parser.add_argument("--skip-ares", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    candidates = domain_cases(REQUIRED, open_supine_only=False, eligible_fn=eligible, cache=CACHE)
    rows, exclusions = _evaluate_candidates(
        candidates,
        include_ares=not args.skip_ares,
        workers=args.workers,
        limit=args.limit,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    md, payload = _render_report(rows, exclusions, len(candidates))
    (args.output / "compare_vitaldb_tiva.md").write_text(md, encoding="utf-8")
    write_json_atomic(args.output / "compare_vitaldb_tiva.json", payload)
    print(md)


if __name__ == "__main__":
    main()
