"""Head-to-head BIS comparison on VitalDB TIVA (n=218; untouched by calibration for all models).

Evaluates AnaSim (Eleveld 2018 + 15 s display filter), PAS 2.0 (Eleveld PK/PD and Eleveld PK +
Bouillon BIS), and AReS (Eleveld PK/PD, Surface & No-interaction, both as shipped at t_s=5 s and
as exact 1-s continuous lsim diagnostic) on the exact VitalDB TIVA cohort from
``validation/vitaldb/vitaldb_anesthetics.py``.
"""

from __future__ import annotations

import argparse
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
    PatientSpec,
    bootstrap_ci,
    fmt_ci,
    replay_bis_anasim,
    replay_bis_ares,
    replay_bis_pas,
    varvel_case_metrics,
)
from validation.vitaldb.vitaldb_anesthetics import (  # noqa: E402
    PHASE_MIN_SECONDS,
    SAMPLE_SECONDS,
    SQI_MIN,
    TIVA_TRACKS,
)
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    DEFAULT_WORKERS,
    REMI_RATES,
    REMI_UG_PER_ML,
    SOURCE,
    Excluded,
    amount,
    delivered_volume,
    domain_cases,
    held,
    numeric_track,
    optional_float,
    time_grid,
)
from validation.vitaldb.vitaldb_replay import delivery  # noqa: E402

MODEL_SPECS: list[tuple[str, str]] = [
    ("anasim", "AnaSim (Eleveld + 15 s filter)"),
    ("pas_eleveld", "PAS 2.0 (Eleveld PK/PD)"),
    ("pas_bouillon", "PAS 2.0 (Eleveld PK + Bouillon BIS)"),
    ("ares_shipped_surface", "AReS (as shipped, t_s=5 s, Surface)"),
    ("ares_shipped_nointer", "AReS (as shipped, t_s=5 s, No interaction)"),
    ("ares_exact_surface", "AReS (exact 1 s diag, Surface)"),
    ("ares_exact_nointer", "AReS (exact 1 s diag, No interaction)"),
    ("const_40", "Constant BIS = 40 comparator"),
]


def _eligible(case: dict[str, Any], tracks: dict[str, str]) -> bool:
    return (
        all(t in tracks for t in TIVA_TRACKS)
        and any(n in tracks for n in REMI_RATES)
        and all(
            amount(case, key) == 0
            for key in ("intraop_ppf", "intraop_mdz", "intraop_ftn")
        )
        and not any(f"Orchestra/{d}_RATE" in tracks for d in ("DEX2", "DEX4"))
    )


def _phase_metrics_all(
    sample: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
    valid: np.ndarray,
    intervals: dict[str, tuple[float, float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for phase, (t0, t1) in {"all": (sample[0], sample[-1] + SAMPLE_SECONDS), **intervals}.items():
        mask = valid & (sample >= t0) & (sample < t1)
        if mask.sum() * SAMPLE_SECONDS < PHASE_MIN_SECONDS:
            continue
        m = varvel_case_metrics(sample[mask], predicted[mask], observed[mask])
        m["minutes"] = float(mask.sum() * SAMPLE_SECONDS / 60.0)
        out[phase] = m
    if "all" not in out or out["all"]["minutes"] < 10.0:
        raise Excluded("less than ten minutes of usable endpoint measurements")
    return out


def _evaluate_case(candidate: tuple[dict[str, Any], dict[str, str]]) -> dict[str, Any]:
    case, tracks = candidate
    cid = int(case["caseid"])
    sid = int(case["subjectid"])
    try:
        rate, volume, remi, remi_name, start, end, onset, stop = delivery(
            tracks,
            max_gap_s=5.0,
            require_gas_before_onset=True,
            track_loader=numeric_track,
        )
        bis_series = numeric_track(tracks["BIS/BIS"])
        sqi_series = numeric_track(tracks["BIS/SQI"])
        end = min(end, float(bis_series[0][-1]), float(sqi_series[0][-1]))
        if end - onset < 900:
            raise Excluded("short replay interval")
        grid = time_grid(start, end, 1.0)
        prop_vol = delivered_volume(rate, grid)
        measured = np.interp(grid[-1], *volume) - np.interp(grid[0], *volume)
        if abs((prop_vol[-1] - prop_vol[0]) - measured) > max(0.5, 0.05 * measured):
            raise Excluded("infusion rate and volume disagree by more than five percent or 0.5 mL")
        remi_vol = delivered_volume(remi, grid)
        step_dt = np.diff(grid)
        u_prop = np.zeros(len(grid), dtype=float)
        u_prop[:-1] = np.diff(prop_vol) * 20.0 / step_dt
        u_remi = np.zeros(len(grid), dtype=float)
        u_remi[:-1] = np.diff(remi_vol) * REMI_UG_PER_ML[remi_name] / step_dt

        sample = np.arange(onset, end, SAMPLE_SECONDS)
        observed = held(bis_series, sample, 2.0)
        sqi = held(sqi_series, sample, 2.0)
        valid = np.isfinite(observed) & (observed >= 0) & (observed <= 100) & (sqi >= SQI_MIN) & (sqi <= 100)
        opstart, opend = float(case["opstart"]), float(case["opend"])
        intervals = dict(
            induction=(onset, min(onset + 600.0, opstart)),
            maintenance=(max(onset + 600.0, opstart), min(stop, opend)),
            emergence=(max(stop, opend), end),
        )
        if valid.sum() * SAMPLE_SECONDS < 600.0:
            raise Excluded("less than ten minutes of usable endpoint measurements")

        sex = "male" if case["sex"] == "M" else "female"
        spec = PatientSpec(
            age=float(case["age"]),
            height_cm=float(case["height"]),
            weight_kg=float(case["weight"]),
            sex=sex,
            baseline_hb=optional_float(case, "preop_hb"),
        )

        preds_grid: dict[str, np.ndarray] = {
            "anasim": replay_bis_anasim(spec, 1.0, u_prop, concomitant_opioids=True),
            "pas_eleveld": replay_bis_pas(spec, 1.0, u_prop, model_propo="Eleveld", model_bis="Eleveld", opiate=True),
            "pas_bouillon": replay_bis_pas(
                spec, 1.0, u_prop, u_remi, model_propo="Eleveld", model_remi="Eleveld", model_bis="Bouillon", opiate=True
            ),
            "ares_shipped_surface": replay_bis_ares(
                spec, 1.0, u_prop, u_remi, interaction_name="SURFACE", remi_model_name="ELEVELD", opiates=True, mode="as_shipped"
            ),
            "ares_shipped_nointer": replay_bis_ares(
                spec, 1.0, u_prop, u_remi, interaction_name="NO_INTERACTION", remi_model_name="ELEVELD", opiates=True, mode="as_shipped"
            ),
            "ares_exact_surface": replay_bis_ares(
                spec, 1.0, u_prop, u_remi, interaction_name="SURFACE", remi_model_name="MINTO", opiates=True, mode="exact_1s"
            ),
            "ares_exact_nointer": replay_bis_ares(
                spec, 1.0, u_prop, u_remi, interaction_name="NO_INTERACTION", remi_model_name="MINTO", opiates=True, mode="exact_1s"
            ),
            "const_40": np.full(len(grid), 40.0, dtype=float),
        }

        models_out: dict[str, Any] = {}
        for key, trace in preds_grid.items():
            pred_s = np.interp(sample, grid, trace)
            models_out[key] = _phase_metrics_all(sample, observed, pred_s, valid, intervals)
    except Excluded as exc:
        return {"caseid": cid, "subjectid": sid, "exclusion": str(exc)}

    return {
        "caseid": cid,
        "subjectid": sid,
        "age": float(case["age"]),
        "bmi": float(case["weight"]) / (float(case["height"]) / 100.0) ** 2,
        "sex": case["sex"],
        "models": models_out,
    }


def _summarize_phase(rows: list[dict[str, Any]], model_key: str, phase: str) -> dict[str, Any]:
    sub = [r["models"][model_key][phase] for r in rows if phase in r["models"][model_key]]
    out: dict[str, Any] = {"n": len(sub)}
    for metric in ("bias", "mae", "rmse", "mdpe", "mdape", "wobble", "divergence"):
        vals = [m[metric] for m in sub]
        stat = "median" if metric in ("mdpe", "mdape", "wobble", "divergence") else "mean"
        pt, lo, hi = bootstrap_ci(vals, stat=stat)
        out[metric] = {"pt": pt, "lo": lo, "hi": hi}
    return out


def _render_report(rows: list[dict[str, Any]], exclusions: Counter[str], eligible_count: int) -> tuple[str, dict[str, Any]]:
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    summary: dict[str, Any] = {
        "generated": date,
        "eligible": eligible_count,
        "retained": len(rows),
        "exclusions": dict(exclusions),
        "phases": {},
        "age_subgroups": {},
        "paired_mae_vs_anasim": {},
    }
    lines = [
        "# Head-to-head BIS comparison: AnaSim vs PAS 2.0 vs AReS (VitalDB TIVA)",
        "",
        f"Generated {date}.",
        "",
        "## Methods",
        "",
        "Evaluates propofol-remifentanil BIS predictions across all eligible unique-subject VitalDB TIVA",
        "recordings inside AnaSim's adult domain (SQI >= 90, exact recorded pump rates checked against",
        "unwrapped cumulative volume within 5% or 0.5 mL). **None of the three simulators had its BIS",
        "PK/PD parameters calibrated on VitalDB**, making this a clean out-of-sample benchmark across",
        "all three platforms. Errors are predicted minus measured (BIS points); Varvel metrics use the",
        "standard clinical convention PE = 100 * (measured - predicted) / predicted with patient-level",
        "medians and 1,000-resample percentile bootstrap 95% CIs.",
        "",
        "AReS is evaluated both **as shipped** (public `Simulator`, `t_s = 5 s`, Eleveld PK/PD) and in an",
        "**exact 1 s diagnostic** mode that removes AReS's upstream `t = np.arange(0, t_s, 1)` 1-second-per-step",
        "integration truncation (and uses Minto remifentanil PK to avoid AReS's Eleveld `V3` parenthesis bug).",
        "",
        f"Screened domain candidates: {eligible_count}. Retained: **n={len(rows)}**.",
        "",
        "## All-phase performance (n=" + str(len(rows)) + ")",
        "",
        "| Model | Bias (BIS) | MAE (BIS) | RMSE (BIS) | MDPE (%) | MDAPE (%) | Wobble (%) | Divergence (%/h) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for phase in ("all", "induction", "maintenance", "emergence"):
        summary["phases"][phase] = {}
        for key, _ in MODEL_SPECS:
            summary["phases"][phase][key] = _summarize_phase(rows, key, phase)

    for key, label in MODEL_SPECS:
        s = summary["phases"]["all"][key]
        lines.append(
            f"| {label} | {fmt_ci(s['bias']['pt'], s['bias']['lo'], s['bias']['hi'])} "
            f"| {fmt_ci(s['mae']['pt'], s['mae']['lo'], s['mae']['hi'])} "
            f"| {fmt_ci(s['rmse']['pt'], s['rmse']['lo'], s['rmse']['hi'])} "
            f"| {fmt_ci(s['mdpe']['pt'], s['mdpe']['lo'], s['mdpe']['hi'], 1)} "
            f"| {fmt_ci(s['mdape']['pt'], s['mdape']['lo'], s['mdape']['hi'], 1)} "
            f"| {fmt_ci(s['wobble']['pt'], s['wobble']['lo'], s['wobble']['hi'], 1)} "
            f"| {fmt_ci(s['divergence']['pt'], s['divergence']['lo'], s['divergence']['hi'], 1)} |"
        )

    lines += ["", "## Phase breakdown (MAE and Bias in BIS points)", ""]
    lines += [
        "| Model | Induction Bias / MAE | Maintenance Bias / MAE | Emergence Bias / MAE |",
        "|---|---|---|---|",
    ]
    for key, label in MODEL_SPECS:
        cells = []
        for ph in ("induction", "maintenance", "emergence"):
            s = summary["phases"][ph][key]
            cells.append(f"{s['bias']['pt']:+.2f} / {s['mae']['pt']:.2f} (n={s['n']})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += ["", "## Paired all-phase MAE difference vs AnaSim (competitor minus AnaSim; >0 favors AnaSim)", ""]
    lines += [
        "| Comparator | Paired MAE diff (BIS, 95% CI) | AnaSim lower MAE (n / N) |",
        "|---|---|---|",
    ]
    ana_maes = np.array([r["models"]["anasim"]["all"]["mae"] for r in rows])
    for key, label in MODEL_SPECS[1:]:
        comp_maes = np.array([r["models"][key]["all"]["mae"] for r in rows])
        diff = comp_maes - ana_maes
        pt, lo, hi = bootstrap_ci(diff, stat="mean")
        wins = int(np.sum(ana_maes < comp_maes))
        summary["paired_mae_vs_anasim"][key] = {"pt": pt, "lo": lo, "hi": hi, "anasim_wins": wins, "n": len(rows)}
        lines.append(f"| {label} | {fmt_ci(pt, lo, hi)} | {wins} / {len(rows)} ({100.0 * wins / len(rows):.1f}%) |")

    lines += ["", "## Age stratification (all-phase Bias / MAE in BIS points)", ""]
    age_bins = [
        ("Age < 45", lambda r: r["age"] < 45),
        ("Age 45-59", lambda r: 45 <= r["age"] < 60),
        ("Age 60-69", lambda r: 60 <= r["age"] < 70),
        ("Age >= 70", lambda r: r["age"] >= 70),
    ]
    lines += [
        "| Subgroup | n | AnaSim | PAS (Eleveld) | PAS (Bouillon) | AReS (shipped, Surface) | AReS (exact 1 s, Surface) |",
        "|---|---:|---|---|---|---|---|",
    ]
    for bin_label, pred in age_bins:
        sub = [r for r in rows if pred(r)]
        summary["age_subgroups"][bin_label] = {"n": len(sub)}
        vals = []
        for k in ("anasim", "pas_eleveld", "pas_bouillon", "ares_shipped_surface", "ares_exact_surface"):
            s = _summarize_phase(sub, k, "all")
            summary["age_subgroups"][bin_label][k] = s
            vals.append(f"{s['bias']['pt']:+.1f} / {s['mae']['pt']:.1f}")
        lines.append(f"| {bin_label} | {len(sub)} | " + " | ".join(vals) + " |")

    lines += ["", f"Source: {SOURCE}", ""]
    return "\n".join(lines), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on retained cases (0=all)")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    candidates = [
        (case, tracks)
        for case, tracks in domain_cases(TIVA_TRACKS, open_supine_only=False, cache=CACHE)
        if _eligible(case, tracks)
    ]
    rows: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for res in pool.map(_evaluate_case, candidates):
            if "exclusion" in res:
                exclusions[res["exclusion"]] += 1
            else:
                rows.append(res)
                if args.limit and len(rows) >= args.limit:
                    break

    args.output.mkdir(parents=True, exist_ok=True)
    md, summary = _render_report(rows, exclusions, len(candidates))
    (args.output / "compare_bis.md").write_text(md, encoding="utf-8")
    (args.output / "compare_bis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
