"""Head-to-head TIVA hemodynamics on VitalDB (n=511 induction, n=91 untreated open supine surgery).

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
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    DEFAULT_WORKERS,
    REMI_UG_PER_ML,
    SOURCE,
    Excluded,
    amount,
    delivered_volume,
    domain_cases,
    is_legacy_hemo_core,
    numeric_track,
    optional_float,
    patient_from_case,
    time_grid,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    STOP,
    cuff_model,
    delivery,
    estimate,
    pre_induction,
    procedure,
    readings,
    score_cuff_summary,
    treated,
    window_medians,
)
from validation.vitaldb.vitaldb_tiva import INTUBATION_S, REQUIRED, eligible, peak  # noqa: E402

MODEL_SPECS: list[tuple[str, str, str]] = [
    ("anasim_default", "AnaSim (default, calibrated)", "VitalDB-calibrated"),
    ("pas_vitaldb", "PAS 2.0 (VitalDB + VitalDB dist)", "VitalDB-calibrated"),
    ("anasim_su", "AnaSim (Su 2023 uncalibrated)", "Literature-only"),
    ("pas_su", "PAS 2.0 (Su 2023)", "Literature-only"),
    ("ares_shipped", "AReS (as shipped, t_s=5 s)", "Literature-only"),
    ("ares_corrected", "AReS (anchored-base, exact 1 s)", "Literature-only"),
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
        model_hr = np.interp(hr_time[win], grid, hr_arr)
        summary["hr"] = dict(
            median_error=float(np.median(model_hr - hr_value[win])),
            peak_error=peak(model_hr) - peak(hr_value[win]),
        )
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
        rate, volume, remi, remi_name, start, end, onset, stop = delivery(tracks, track_loader=load)
        opstart, opend = float(case["opstart"]), float(case["opend"])
        incision = min(opstart, stop, end)
        if incision - onset < 300:
            raise Excluded("less than five minutes from induction to incision")
        times, cuff_map, cuff_sbp, cuff_hr = readings(tracks, onset, incision, track_loader=load)
        if not len(times):
            raise Excluded("no cuff reading between induction and incision")
        baseline_map, baseline_hr = pre_induction(tracks, onset, track_loader=load)
        patient = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)
        maintenance = (opstart + 900.0, min(opend, stop, end))
        has_maintenance = incision == opstart and maintenance[1] - maintenance[0] >= 600
        full_end = maintenance[1] if has_maintenance else incision
        grid = time_grid(max(start, onset - 60.0), full_end, 1.0)
        propofol_mg = delivered_volume(rate, grid) * 20.0
        measured = np.interp(grid[-1], *volume) - np.interp(grid[0], *volume)
        if abs(propofol_mg[-1] - propofol_mg[0] - 20.0 * measured) > 20.0 * max(0.5, 0.05 * measured):
            raise Excluded("infusion rate and volume disagree by more than five percent or 0.5 mL")
        remi_ug = delivered_volume(remi, grid) * REMI_UG_PER_ML[remi_name]
        step_dt = np.diff(grid)
        u_prop = np.zeros(len(grid), dtype=float)
        u_prop[:-1] = np.diff(propofol_mg) / step_dt
        u_remi = np.zeros(len(grid), dtype=float)
        u_remi[:-1] = np.diff(remi_ug) / step_dt

        t0 = float(grid[0])
        intub_rel = onset + INTUBATION_S - t0
        surg_rel = opstart - t0 if opstart < full_end else None
        surg_end_rel = opend - t0 if opend < full_end else None
        vent_rel = onset + 90.0 - t0
        ebl = amount(case, "intraop_ebl")
        bleed_rate = ebl / max(1.0, (opend - opstart) / 60.0) if ebl else 0.0
        duration_h = max(1.0, (float(case["aneend"]) - float(case["anestart"])) / 3600.0)
        fluid_rate = amount(case, "intraop_crystalloid") / duration_h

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

    # Course % falls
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
    rng = np.random.default_rng(20261128)
    models_summary: dict[str, Any] = {}
    for key, _, _ in MODEL_SPECS:
        s = _summarize_model(rows, key, rng)
        if s:
            models_summary[key] = s

    lines = [
        "# Head-to-head VitalDB TIVA hemodynamic comparison: AnaSim vs PAS 2.0 vs AReS",
        "",
        f"Generated {date}.",
        "",
        "## Methods & Calibration Provenance",
        "",
        "Replays identical recorded propofol and remifentanil pump delivery across all eligible unique-subject",
        f"VitalDB TIVA cases (n={len(rows)} of {eligible_count} domain candidates) with recorded pre-induction cuff MAP",
        "and HR. Because **both AnaSim (default) and PAS 2.0 (`VitalDB`) were calibrated on VitalDB**, results are",
        "grouped into a **VitalDB-calibrated development tier** and an **uncalibrated literature-only tier**",
        "(including AnaSim with Su 2023 uncalibrated hemodynamic overrides). Pure out-of-sample external comparison",
        "is evaluated separately on MOVER (`compare_mover.md`).",
        "",
        "## Propofol to incision (stop-rule censored MAP error, model minus recorded)",
        "",
        "| Tier | Model | MAP error (mmHg, 95% CI) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | Untreated HR err (bpm) |",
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
        "| **Recorded (VitalDB)** | "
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

    lines += ["", "## Untreated open supine surgical maintenance", ""]
    lines += [
        "| Tier | Model | n | Surgery MAP err (mmHg) | Surgery HR err (bpm) | Recorded / Model surgical rise (mmHg) |",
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
    payload = {
        "generated": date,
        "eligible": eligible_count,
        "retained": len(rows),
        "exclusions": dict(exclusions),
        "models": models_summary,
    }
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on retained cases (0=all)")
    parser.add_argument("--skip-ares", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    candidates = [
        (case, tracks)
        for case, tracks in domain_cases(REQUIRED, open_supine_only=False, cache=CACHE)
        if eligible(case, tracks)
    ]
    # Schedule longest cases first (chunksize=1) to prevent straggler workers on multi-hour surgeries.
    candidates.sort(
        key=lambda ct: float(ct[0].get("opend") or 0) - float(ct[0].get("anestart") or 0),
        reverse=True,
    )
    rows: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()

    work = [(cand, not args.skip_ares) for cand in candidates]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for idx, res in enumerate(pool.map(_evaluate_case, work, chunksize=1), 1):
            if "exclusion" in res:
                exclusions[res["exclusion"]] += 1
            else:
                rows.append(res)
                if len(rows) % 50 == 0:
                    print(f"progress: retained={len(rows)} screened={idx}/{len(candidates)}", file=sys.stderr, flush=True)
                if args.limit and len(rows) >= args.limit:
                    break

    args.output.mkdir(parents=True, exist_ok=True)
    md, payload = _render_report(rows, exclusions, len(candidates))
    (args.output / "compare_vitaldb_tiva.md").write_text(md, encoding="utf-8")
    (args.output / "compare_vitaldb_tiva.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
