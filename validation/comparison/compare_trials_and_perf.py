"""Head-to-head prospective clinical trials and computational performance benchmark.

Compares AnaSim (calibrated default & uncalibrated Su 2023 reference), PAS 2.0 (Su & VitalDB),
and AReS (as shipped & baseline/dt-corrected) on:
1. All 20 eligible primary-literature TIVA studies (2 remifentanil-only [3 arms],
   11 propofol-only [15 arms], 7 propofol + remifentanil [12 arms]; 30 arms total) using protocol-matched replays, frozen VitalDB measurement-noise
   operators, trial-level weighting (w_i = 1 / k), continuous discrepancy-aware z statistics
   (tau = 3 primary; tau = 0 and 5 sensitivity), and weighted method-of-moments residual tau_hat.
2. All 5 eligible N2O-free sevoflurane volunteer studies (8 non-redundant steady-state endpoints)
   for AnaSim (calibrated default vs Su 2023 reference).
3. Standardized 60-minute TIVA wall-clock execution speed and real-time factor.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.core.state import SimulationConfig  # noqa: E402
from validation.calibration.literature_runner import (  # noqa: E402
    TAU_PRIMARY,
    TivaArmSpec,
    _replay_tiva_anasim_arm,
    build_tiva_arms,
    compute_z,
    load_vitaldb_noise,
    run_sevo_studies_anasim,
    score_tiva_trace,
    summarize_scored_rows,
)
from validation.comparison.adapters import (  # noqa: E402
    RESULTS_DIR,
    SU_2023_HEMO_OVERRIDES,
    PatientSpec,
    replay_hemo_anasim,
    replay_hemo_ares,
    replay_hemo_pas,
)
from validation.stats import sanitize_json  # noqa: E402

MODEL_ORDER = (
    "AnaSim (default)",
    "AnaSim (Su 2023)",
    "PAS (Su)",
    "PAS (VitalDB)",
    "AReS (shipped)",
    "AReS (corrected)",
)

DISPLAY_LABELS = {
    "AnaSim (default)": "AnaSim (calibrated)",
    "AnaSim (Su 2023)": "AnaSim (Su)",
    "PAS (Su)": "PAS 2.0 (Su)",
    "PAS (VitalDB)": "PAS 2.0 (VitalDB)",
    "AReS (shipped)": "AReS (as released)",
    "AReS (corrected)": "AReS (corrected)",
}


def _run_six_simulators_arm(task: tuple[TivaArmSpec, dict[str, Any]]) -> dict[str, Any]:
    """Run one TivaArmSpec across all six simulator configurations using identical schedules and operators."""
    arm, noise = task
    sim_traces: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]] = {}

    sim_traces["AnaSim (default)"] = _replay_tiva_anasim_arm(arm, hemo_overrides=None)
    sim_traces["AnaSim (Su 2023)"] = _replay_tiva_anasim_arm(arm, hemo_overrides=SU_2023_HEMO_OVERRIDES)

    def _run_pas(hemo_model: str, use_dist: bool) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
        res = replay_hemo_pas(
            arm.spec,
            arm.u_prop,
            arm.u_remi,
            hemo_model=hemo_model,
            opiate=arm.concomitant_opioids,
            dist_profile="VitalDB" if (use_dist and arm.intub_s is not None) else None,
            intub_s=arm.intub_s if use_dist else None,
        )
        res_alt = (
            replay_hemo_pas(
                arm.spec,
                arm.crossover_u_prop_alt,
                arm.u_remi,
                hemo_model=hemo_model,
                opiate=arm.concomitant_opioids,
            )
            if arm.crossover_u_prop_alt is not None
            else None
        )
        return res, res_alt

    def _run_ares(mode: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
        res = replay_hemo_ares(
            arm.spec,
            arm.u_prop,
            arm.u_remi,
            opiates=arm.concomitant_opioids,
            intub_s=arm.intub_s,
            mode=mode,
        )
        res_alt = (
            replay_hemo_ares(
                arm.spec,
                arm.crossover_u_prop_alt,
                arm.u_remi,
                opiates=arm.concomitant_opioids,
                intub_s=arm.intub_s,
                mode=mode,
            )
            if arm.crossover_u_prop_alt is not None
            else None
        )
        return res, res_alt

    sim_traces["PAS (Su)"] = _run_pas("Su", use_dist=False)
    sim_traces["PAS (VitalDB)"] = _run_pas("VitalDB", use_dist=True)
    sim_traces["AReS (shipped)"] = _run_ares("as_shipped")
    sim_traces["AReS (corrected)"] = _run_ares("corrected")

    results: dict[str, dict[str, float]] = {}
    for model_name in MODEL_ORDER:
        res, res_alt = sim_traces[model_name]
        scored = score_tiva_trace(arm, res, noise, res_alt=res_alt)
        scored["z_tau3"] = compute_z(scored["model_pct"], arm.observed_pct, arm.se_pct, TAU_PRIMARY)
        scored["z_tau0"] = compute_z(scored["model_pct"], arm.observed_pct, arm.se_pct, 0.0)
        scored["z_tau5"] = compute_z(scored["model_pct"], arm.observed_pct, arm.se_pct, 5.0)
        results[model_name] = scored

    return {
        "arm_id": arm.arm_id,
        "name": arm.name,
        "study": arm.study,
        "group": arm.group,
        "cluster": arm.cluster,
        "n": arm.n,
        "weight": arm.weight,
        "endpoint": arm.endpoint_label,
        "metric_channel": arm.metric_channel,
        "operator": arm.operator,
        "observed": arm.observed_str,
        "observed_val": arm.observed_pct,
        "observed_pct": arm.observed_pct,
        "se_pct": arm.se_pct,
        "metric_key": "model_pct",
        "unit": "%",
        "results": results,
    }


def run_prospective_trials(
    workers: int = 8,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Replay all TIVA arms across six simulators and all sevoflurane endpoints for AnaSim."""
    noise = load_vitaldb_noise()
    arms = build_tiva_arms()
    tasks = [(arm, noise) for arm in arms]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            trials = list(pool.map(_run_six_simulators_arm, tasks))
    else:
        trials = [_run_six_simulators_arm(t) for t in tasks]

    map_trials = [tr for tr in trials if tr["metric_channel"].lower() == "map"]

    def _summarize_subset(subset: list[dict[str, Any]], model_name: str) -> dict[str, Any]:
        flat_rows = [
            {
                "weight": tr["weight"],
                "cluster": tr["cluster"],
                "observed_pct": tr["observed_pct"],
                "se_pct": tr["se_pct"],
                "model_pct": tr["results"][model_name]["model_pct"],
            }
            for tr in subset
        ]
        return summarize_scored_rows(flat_rows, tau=TAU_PRIMARY)

    # All-arms summaries (AnaSim outputs both MAP and SAP; PAS 2.0 and AReS are scored on MAP arms only).
    tiva_summaries: dict[str, Any] = {}
    tiva_map_summaries: dict[str, Any] = {}
    for model_name in MODEL_ORDER:
        tiva_map_summaries[model_name] = _summarize_subset(map_trials, model_name)
        if model_name.startswith("AnaSim"):
            tiva_summaries[model_name] = _summarize_subset(trials, model_name)
        else:
            tiva_summaries[model_name] = tiva_map_summaries[model_name]

    # Sevoflurane benchmark (AnaSim calibrated default vs Su 2023 reference)
    sevo_cal = run_sevo_studies_anasim(hemo_overrides=None)
    sevo_ref = run_sevo_studies_anasim(hemo_overrides=SU_2023_HEMO_OVERRIDES)
    sevo_trials: list[dict[str, Any]] = []
    for rc, rr in zip(sevo_cal, sevo_ref, strict=True):
        sevo_trials.append({
            "arm_id": rc["arm_id"],
            "name": rc["name"],
            "study": rc["study"],
            "cluster": rc["cluster"],
            "n": rc["n"],
            "weight": rc["weight"],
            "metric_channel": rc["metric_channel"],
            "observed": rc["observed_str"],
            "observed_pct": rc["observed_pct"],
            "se_pct": rc["se_pct"],
            "results": {
                "AnaSim (default)": {
                    "model_pct": rc["model_pct"],
                    "et_sevo_pct": rc["et_sevo_pct"],
                    "z_tau3": compute_z(rc["model_pct"], rc["observed_pct"], rc["se_pct"], TAU_PRIMARY),
                    "z_tau0": compute_z(rc["model_pct"], rc["observed_pct"], rc["se_pct"], 0.0),
                    "z_tau5": compute_z(rc["model_pct"], rc["observed_pct"], rc["se_pct"], 5.0),
                },
                "AnaSim (Su 2023)": {
                    "model_pct": rr["model_pct"],
                    "et_sevo_pct": rr["et_sevo_pct"],
                    "z_tau3": compute_z(rr["model_pct"], rr["observed_pct"], rr["se_pct"], TAU_PRIMARY),
                    "z_tau0": compute_z(rr["model_pct"], rr["observed_pct"], rr["se_pct"], 0.0),
                    "z_tau5": compute_z(rr["model_pct"], rr["observed_pct"], rr["se_pct"], 5.0),
                },
            },
        })
    sevo_summaries = {
        "AnaSim (default)": summarize_scored_rows(sevo_cal, tau=TAU_PRIMARY),
        "AnaSim (Su 2023)": summarize_scored_rows(sevo_ref, tau=TAU_PRIMARY),
    }
    return trials, tiva_summaries, tiva_map_summaries, sevo_trials, sevo_summaries


# ---------------------------------------------------------------------------
# Computational performance benchmark (60-min TIVA simulation)
# ---------------------------------------------------------------------------

def run_performance_benchmark(repeats: int = 3) -> list[dict[str, Any]]:
    sim_s = 3600
    spec = PatientSpec(age=45.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    u_p = np.zeros(sim_s, dtype=float)
    u_p[:20] = 2.0 * 75.0 / 20.0
    u_p[20:] = 6.0 * 75.0 / 3600.0
    u_r = np.full(sim_s, 0.15 * 75.0 / 60.0)
    u_n = np.zeros(sim_s, dtype=float)
    u_n[1200:2400] = 3.0 / 60.0

    def _bench(fn) -> tuple[float, float]:
        times = []
        for _ in range(repeats):
            t0 = perf_counter()
            fn()
            times.append(perf_counter() - t0)
        med = float(np.median(times))
        return med, sim_s / med

    results: list[dict[str, Any]] = []

    sec, rtf = _bench(lambda: replay_hemo_anasim(spec, u_p, u_r, u_nore_ug_s=u_n, dt=1.0, vent_start_s=60.0))
    results.append({"simulator": "AnaSim (full multi-system engine, headless, dt=1 s)", "wall_s": sec, "rtf": rtf})

    def _ana_monitors():
        eng = SimulationEngine(spec.to_anasim_patient(), SimulationConfig(mode="awake", dt=1.0, rng_seed=1))
        eng.start()
        for t in range(sim_s):
            if t == 60:
                eng.set_airway_mode("ETT")
                eng.set_vent_settings(rr=12, vt=0.55, peep=5.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
            eng.infusion_rates["propofol"] = float(u_p[t])
            eng.infusion_rates["remi"] = float(u_r[t])
            eng.infusion_rates["nore"] = float(u_n[t])
            eng.step(1.0)

    sec, rtf = _bench(_ana_monitors)
    results.append({"simulator": "AnaSim (full engine + 100 Hz monitor waveforms, dt=1 s)", "wall_s": sec, "rtf": rtf})

    sec, rtf = _bench(lambda: replay_hemo_pas(spec, u_p, u_r, u_nore_ug_s=u_n, dt=1.0, hemo_model="Su"))
    results.append({"simulator": "PAS 2.0 (PK + Su hemo full_sim, dt=1 s)", "wall_s": sec, "rtf": rtf})

    sec, rtf = _bench(lambda: replay_hemo_ares(spec, u_p, u_r, u_nore_ug_s=u_n, dt=1.0, mode="as_shipped", t_s=5))
    results.append({"simulator": "AReS (as released Simulator, t_s=5 s)", "wall_s": sec, "rtf": rtf})

    return results


def _render_report(
    trials: list[dict[str, Any]],
    tiva_summaries: dict[str, Any],
    tiva_map_summaries: dict[str, Any],
    sevo_trials: list[dict[str, Any]],
    sevo_summaries: dict[str, Any],
    perf_rows: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    n_tiva_studies = len(dict.fromkeys(tr["study"] for tr in trials))
    n_tiva_arms = len(trials)
    map_trials = [tr for tr in trials if tr["metric_channel"].lower() == "map"]
    n_map_studies = len(dict.fromkeys(tr["study"] for tr in map_trials))
    n_map_arms = len(map_trials)
    n_sevo_studies = len(dict.fromkeys(st["study"] for st in sevo_trials))
    n_sevo_arms = len(sevo_trials)
    lines = [
        "# Head-to-head published clinical studies and performance benchmark",
        "",
        f"Generated {date}. These 20 TIVA studies (30 arms) and 5 N₂O-free sevoflurane studies (8 endpoints) served as calibration constraints for AnaSim (calibrated). All endpoints are expressed as percentage change from baseline with protocol-matched airway, PEEP, fluid preload, TCI models, and empirical VitalDB measurement-noise operators (cuff within-patient SD 6.02 mmHg for Morley 2010; detrended 90-s VitalDB `ART_SBP` residuals for Sjøen 2023, 2024, and 2026 nadirs). Discrepancy-adjusted standardized errors use `z = (predicted - measured) / sqrt(SE^2 + tau^2)` at `tau = 3` percentage points, with equal study weight `w_i = 1 / k` across `k` arms per study. PAS 2.0 and AReS output MAP only and are omitted from SAP-only arms.",
        "",
        f"## 1. Published TIVA clinical studies ({n_tiva_studies} studies, {n_tiva_arms} arms)",
        "",
        "| Study | n (w) | Reported | AnaSim (calibrated) | AnaSim (Su) | PAS 2.0 (Su) | PAS 2.0 (VitalDB) | AReS (as released) | AReS (corrected) |",
        "|---|---:|---|---|---|---|---|---|---|",
    ]
    for tr in trials:
        cells = []
        for m in MODEL_ORDER:
            r = tr["results"][m]
            v = r["model_pct"]
            z3 = r["z_tau3"]
            if tr["metric_channel"] == "sbp" and not m.startswith("AnaSim"):
                cells.append("—")
            else:
                cells.append(f"{v:+.1f}% (z={z3:+.2f})")
        lines.append(
            f"| {tr['name']} | {tr['n']} ({tr['weight']:.2f}) | {tr['observed']} | " + " | ".join(cells) + " |"
        )

    lines += [
        "",
        f"### Summary across all {n_tiva_studies} TIVA studies ({n_tiva_arms} arms; AnaSim configurations)",
        "",
        "| Simulator | J_TIVA_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \\|z\\|<=2 | \\|z\\|<=3 | max \\|z\\| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("AnaSim (default)", "AnaSim (Su 2023)"):
        s = tiva_summaries[m]
        lines.append(
            f"| {DISPLAY_LABELS[m]} | {s['J_lit']:.2f} | {s['J_lit_per_study']:.2f} | {s['J_lit_cluster_per_cluster']:.2f} | "
            f"{s['tau_hat_mom']:.2f} | {s['weighted_mean_bias_pct']:+.2f} | "
            f"{s['n_abs_z_le_2']}/{s['n_arms']} | {s['n_abs_z_le_3']}/{s['n_arms']} | {s['max_abs_z']:.2f} |"
        )

    lines += [
        "",
        f"### Summary across matched MAP-reporting TIVA studies ({n_map_studies} studies, {n_map_arms} arms; all simulators)",
        "",
        "| Simulator | J_TIVA_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \\|z\\|<=2 | \\|z\\|<=3 | max \\|z\\| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODEL_ORDER:
        s = tiva_map_summaries[m]
        lines.append(
            f"| {DISPLAY_LABELS[m]} | {s['J_lit']:.2f} | {s['J_lit_per_study']:.2f} | {s['J_lit_cluster_per_cluster']:.2f} | "
            f"{s['tau_hat_mom']:.2f} | {s['weighted_mean_bias_pct']:+.2f} | "
            f"{s['n_abs_z_le_2']}/{s['n_arms']} | {s['n_abs_z_le_3']}/{s['n_arms']} | {s['max_abs_z']:.2f} |"
        )

    lines += [
        "",
        f"## 2. Published N₂O-free sevoflurane studies ({n_sevo_studies} studies, {n_sevo_arms} steady-state endpoints)",
        "",
        "| Study | n (w) | Reported | AnaSim (calibrated) | AnaSim (Su) |",
        "|---|---:|---|---|---|",
    ]
    for st in sevo_trials:
        rc = st["results"]["AnaSim (default)"]
        rr = st["results"]["AnaSim (Su 2023)"]
        lines.append(
            f"| {st['name']} | {st['n']} ({st['weight']:.2f}) | {st['observed']} | "
            f"{rc['model_pct']:+.1f}% (z={rc['z_tau3']:+.2f}, ET {rc['et_sevo_pct']:.2f}%) | "
            f"{rr['model_pct']:+.1f}% (z={rr['z_tau3']:+.2f}, ET {rr['et_sevo_pct']:.2f}%) |"
        )

    lines += [
        "",
        "| Simulator | J_sevo_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \\|z\\|<=2 | \\|z\\|<=3 | max \\|z\\| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("AnaSim (default)", "AnaSim (Su 2023)"):
        s = sevo_summaries[m]
        lines.append(
            f"| {DISPLAY_LABELS[m]} | {s['J_lit']:.2f} | {s['J_lit_per_study']:.2f} | {s['J_lit_cluster_per_cluster']:.2f} | "
            f"{s['tau_hat_mom']:.2f} | {s['weighted_mean_bias_pct']:+.2f} | "
            f"{s['n_abs_z_le_2']}/{s['n_arms']} | {s['n_abs_z_le_3']}/{s['n_arms']} | {s['max_abs_z']:.2f} |"
        )

    lines += [
        "",
        "## 3. Computational performance (60-minute TIVA patient simulation)",
        "",
        "| Simulator configuration | Wall-clock time (s) | Real-time factor (x) |",
        "|---|---:|---:|",
    ]
    for r in perf_rows:
        sim_label = r["simulator"].replace("as shipped", "as released")
        lines.append(f"| {sim_label} | {r['wall_s']:.3f} | {r['rtf']:.0f}x |")
    lines.append("")

    payload = sanitize_json({
        "generated": date,
        "tau_primary": TAU_PRIMARY,
        "prospective_trials": trials,
        "tiva_summary": tiva_summaries,
        "tiva_summary_map_arms": tiva_map_summaries,
        "sevoflurane_trials": sevo_trials,
        "sevoflurane_summary": sevo_summaries,
        "performance": perf_rows,
    })
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8))
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    trials, tiva_summaries, tiva_map_summaries, sevo_trials, sevo_summaries = run_prospective_trials(workers=args.workers)
    perf_rows = run_performance_benchmark(repeats=args.repeats)

    args.output.mkdir(parents=True, exist_ok=True)
    md, payload = _render_report(trials, tiva_summaries, tiva_map_summaries, sevo_trials, sevo_summaries, perf_rows)
    (args.output / "compare_trials_and_perf.md").write_text(md, encoding="utf-8")
    (args.output / "compare_trials_and_perf.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
