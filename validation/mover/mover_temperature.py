"""External MOVER validation of intraoperative core temperature trajectories.

Mirrors `vitaldb_temperature.py` on UCI Health EPIC general anesthesia cases (converting
Fahrenheit flowsheet probes to Celsius), testing AnaSim's frozen `ThermalModel` across
30-, 60-, and 120-minute post-equilibration windows and wide US BMI strata (<22 to >=40 kg/m²).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from validation.mover.mover_data import (
    CACHE_DIR,
    DEFAULT_MOVER_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE,
    TEMP_SOURCE_NAMES,
    WARMING_DISPLAY_NAMES,
    classify_warming_and_temp_site,
    f_to_c,
    fmt_mean_ci,
    load_cohort,
    load_flowsheet_subset,
    load_flowsheet_values_all_splits,
    mean_ci,
    patient_from_mover,
    utc_date,
    write_results,
)
from validation.mover.mover_data import (
    sec_from as _sec_from,
)
from validation.stats import simulate_thermal_response


def _simulate_thermal(
    patient: Any,
    *,
    t0: float,
    elapsed_since_ind_s: float,
    fluid_ml_hr: float,
    active_warming: bool,
    warmer_target_c: float = 43.0,
    fluid_temp_c: float = 22.0,
) -> tuple[float, float, float]:
    """Return modeled `(d30, d60, d120)` °C change from equilibrated starting temperature `t0`."""
    d30, d60, d120 = simulate_thermal_response(
        patient,
        t0=t0,
        elapsed_since_ind_s=elapsed_since_ind_s,
        fluid_ml_hr=fluid_ml_hr,
        active_warming=active_warming,
        warmer_target_c=warmer_target_c,
        fluid_temp_c=fluid_temp_c,
        horizons_min=(30, 60, 120),
    )
    return float(d30), float(d60), float(d120)


def _evaluate_case(payload: dict[str, Any]) -> dict[str, Any] | None:
    row = payload["row"]
    t_s = np.asarray(payload["t_s"], dtype=float)
    temp_c = np.asarray(payload["temp_c"], dtype=float)
    fluid_ml_hr = float(payload["fluid_ml_hr"])
    has_forced_air = bool(payload.get("has_forced_air", False))
    has_fluid_warmer = bool(payload.get("has_fluid_warmer", False))
    has_warmed_room = bool(payload.get("has_warmed_room", False))
    has_warming_charted = bool(
        payload.get("has_warming_charted", has_forced_air or has_fluid_warmer or has_warmed_room)
    )
    temp_site_group = str(payload.get("temp_site_group", "Uncharted"))
    warmer_target_c = float(payload.get("warmer_target_c", 43.0))

    ok = np.flatnonzero(temp_c >= 35.5)
    if len(ok) == 0:
        return None
    t_eq = float(t_s[ok[0]]) + 300.0
    w0 = temp_c[(t_s >= t_eq) & (t_s < t_eq + 300.0)]
    w30 = temp_c[(t_s >= t_eq + 1800.0) & (t_s < t_eq + 2100.0)]
    w60 = temp_c[(t_s >= t_eq + 3600.0) & (t_s < t_eq + 3900.0)]
    w120 = temp_c[(t_s >= t_eq + 7200.0) & (t_s < t_eq + 7500.0)]
    if len(w0) < 3 or len(w30) < 3 or len(w60) < 3:
        return None
    t0 = float(np.median(w0))
    if not (35.5 <= t0 <= 38.0):
        return None

    obs_d30 = float(np.median(w30)) - t0
    obs_d60 = float(np.median(w60)) - t0
    obs_d120 = float(np.median(w120)) - t0 if len(w120) >= 3 else float("nan")
    elapsed_ind = float(max(300.0, t_eq))
    infusate_c = 37.0 if has_fluid_warmer else 22.0

    patient = patient_from_mover(row, baseline_temp=t0, use_preop_labs=False)
    unw_d30, unw_d60, unw_d120 = _simulate_thermal(
        patient, t0=t0, elapsed_since_ind_s=elapsed_ind, fluid_ml_hr=fluid_ml_hr, active_warming=False, fluid_temp_c=22.0
    )
    wrm_d30, wrm_d60, wrm_d120 = _simulate_thermal(
        patient,
        t0=t0,
        elapsed_since_ind_s=elapsed_ind,
        fluid_ml_hr=fluid_ml_hr,
        active_warming=True,
        warmer_target_c=warmer_target_c,
        fluid_temp_c=22.0,
    )
    _, wrm38_d60, _ = _simulate_thermal(
        patient,
        t0=t0,
        elapsed_since_ind_s=elapsed_ind,
        fluid_ml_hr=fluid_ml_hr,
        active_warming=True,
        warmer_target_c=38.0,
        fluid_temp_c=22.0,
    )
    if not has_warming_charted:
        mat_d30 = mat_d60 = mat_d120 = mat38_d60 = float("nan")
    elif has_fluid_warmer:
        mat_d30, mat_d60, mat_d120 = _simulate_thermal(
            patient,
            t0=t0,
            elapsed_since_ind_s=elapsed_ind,
            fluid_ml_hr=fluid_ml_hr,
            active_warming=has_forced_air,
            warmer_target_c=warmer_target_c,
            fluid_temp_c=infusate_c,
        )
        _, mat38_d60, _ = _simulate_thermal(
            patient,
            t0=t0,
            elapsed_since_ind_s=elapsed_ind,
            fluid_ml_hr=fluid_ml_hr,
            active_warming=has_forced_air,
            warmer_target_c=38.0,
            fluid_temp_c=infusate_c,
        )
    elif has_forced_air:
        mat_d30, mat_d60, mat_d120 = wrm_d30, wrm_d60, wrm_d120
        mat38_d60 = wrm38_d60
    else:
        mat_d30, mat_d60, mat_d120 = unw_d30, unw_d60, unw_d120
        mat38_d60 = unw_d60

    return {
        "log_id": row["log_id"],
        "age": float(row["age"]),
        "bmi": float(row["bmi"]),
        "approach": str(row["approach"]),
        "temp_site_group": temp_site_group,
        "has_forced_air": has_forced_air,
        "has_fluid_warmer": has_fluid_warmer,
        "has_warmed_room": has_warmed_room,
        "has_warming_charted": has_warming_charted,
        "t0": round(t0, 2),
        "obs_d30": obs_d30,
        "obs_d60": obs_d60,
        "obs_d120": obs_d120,
        "unw_d30": unw_d30,
        "unw_d60": unw_d60,
        "unw_d120": unw_d120,
        "wrm_d30": wrm_d30,
        "wrm_d60": wrm_d60,
        "wrm_d120": wrm_d120,
        "wrm38_d60": wrm38_d60,
        "mat_d30": mat_d30,
        "mat_d60": mat_d60,
        "mat_d120": mat_d120,
        "mat38_d60": mat38_d60,
    }


def run(
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    output_dir: Path = RESULTS_DIR,
    max_cases: int = 800,
    workers: int = DEFAULT_WORKERS,
    seed: int = 42,
    warmer_target_c: float = 43.0,
) -> dict[str, Any]:
    cohort = load_cohort(
        mover_dir,
        cache_dir,
        where="has_cpb = 0 AND asa <= 3 AND t_induction IS NOT NULL",
    )
    # Require procedure duration >= 80 min so 60-min post-equilibration window is likely present.
    long_cases = [r for r in cohort if _sec_from(r["t_an_stop"], r["t_induction"]) >= 4800.0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(long_cases))
    sampled = [long_cases[int(i)] for i in perm[: max_cases * 2]]
    ids = [r["log_id"] for r in sampled]

    an_windows = {
        r["log_id"]: (r["t_an_start"], r["t_an_stop"])
        for r in sampled
        if r.get("t_an_start") is not None and r.get("t_an_stop") is not None
    }
    temp_rows = load_flowsheet_subset("Temp", ids, ("Temp",), mover_dir=mover_dir)
    vol_rows = load_flowsheet_subset("Volume", ids, ("Volume",), mover_dir=mover_dir)
    tsrc_rows = load_flowsheet_subset("Extra", ids, TEMP_SOURCE_NAMES, mover_dir=mover_dir, split="intraop")
    warm_rows = load_flowsheet_values_all_splits(
        "Extra", ids, WARMING_DISPLAY_NAMES, mover_dir=mover_dir, an_windows=an_windows,
    )

    tasks: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for row in sampled:
        if len(tasks) >= max_cases:
            break
        lid = row["log_id"]
        t_ind = row["t_induction"]
        pts: list[tuple[float, float]] = []
        for ts, _name, val in temp_rows.get(lid, []):
            try:
                raw_v = float(val)
            except ValueError:
                continue
            c = f_to_c(raw_v)
            if c is None or not (34.0 <= c <= 39.0):
                continue
            t_s = _sec_from(ts, t_ind)
            if 0.0 <= t_s <= 14400.0:
                pts.append((t_s, c))
        if len(pts) < 40:
            exclusions["insufficient valid temperature readings"] += 1
            continue
        pts.sort()
        t_arr = np.array([p[0] for p in pts], dtype=float)
        c_arr = np.array([p[1] for p in pts], dtype=float)
        if float(t_arr[-1] - t_arr[0]) < 4200.0:
            exclusions["temperature span under 70 min"] += 1
            continue

        # Approximate crystalloid infusion rate from intraop Volume records (deduplicated, capped to plausible range).
        vol_sum = 0.0
        seen_vol: set[tuple[Any, str, str]] = set()
        for ts, name, val in vol_rows.get(lid, []):
            key = (ts, name, val)
            if key in seen_vol:
                continue
            seen_vol.add(key)
            try:
                v = float(val)
            except ValueError:
                continue
            if 0.0 < v <= 2000.0:
                vol_sum += v
        dur_h = max(1.0, _sec_from(row["t_an_stop"], t_ind) / 3600.0)
        fluid_ml_hr = float(np.clip(vol_sum / dur_h, 0.0, 2000.0)) if vol_sum > 0 else 400.0
        warm_meta = classify_warming_and_temp_site(warm_rows.get(lid, []), tsrc_rows.get(lid, []))
        tasks.append(
            {
                "row": row,
                "t_s": t_arr.tolist(),
                "temp_c": c_arr.tolist(),
                "fluid_ml_hr": fluid_ml_hr,
                "has_forced_air": warm_meta["has_forced_air"],
                "has_fluid_warmer": warm_meta["has_fluid_warmer"],
                "has_warmed_room": warm_meta["has_warmed_room"],
                "has_warming_charted": warm_meta["has_warming_charted"],
                "temp_site_group": warm_meta["temp_site_group"],
                "warmer_target_c": warmer_target_c,
            }
        )

    results: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_evaluate_case, tasks, chunksize=8):
                if res is not None:
                    results.append(res)
    else:
        for t in tasks:
            res = _evaluate_case(t)
            if res is not None:
                results.append(res)

    n_core = sum(1 for r in results if r["temp_site_group"] == "Core")
    n_fa = sum(1 for r in results if r["has_forced_air"])
    n_fw = sum(1 for r in results if r["has_fluid_warmer"])
    n_wr = sum(1 for r in results if r["has_warmed_room"] and not r["has_forced_air"])
    n_uncharted = sum(1 for r in results if not r["has_warming_charted"])
    lines = [
        "# MOVER external evaluation: intraoperative core temperature",
        "",
        f"Generated {utc_date()}. External `ThermalModel` evaluation with fixed AnaSim parameters across non-CPB ASA 1-3 cases lasting at least 80 min. Compares predicted and measured 60-min temperature changes after equilibration, starting 5 min after the first reading >= 35.5 °C, alongside measured 30- and 120-min means. Primary active-warming simulation assumes Bair Hugger High ({warmer_target_c:.0f} °C; 38 °C Medium reported as sensitivity since actual device settings are unavailable in MOVER). Probe site is restricted strictly to `intraop` flowsheets (esophageal, nasal, bladder, core, or rectal vs any other charted site); warming checklists are time-bounded around the surgery window and stratified into forced-air warming, fluid warmer only, warmed room, active warming off, and warming uncharted. Primary matched predictions and biases score only cases with charted warming (`has_warming_charted == True`); `Warming uncharted` cases are excluded from matched error scores and reported separately with their `[unwarmed, forced-air warmed]` simulated range. Bias is predicted minus measured with 500-resample patient bootstrap 95% CIs.",
        "",
        f"Sampled long-case candidates: {len(sampled)} (capped at {max_cases} valid tasks). Retained with >= 60 min curve: {len(results)} "
        f"(verified core probe: {n_core}; forced-air warming: {n_fa}; fluid warmer: {n_fw}; "
        f"warmed room without forced air: {n_wr}; warming uncharted: {n_uncharted}).",
        "",
        "## 60-minute post-equilibration core temperature change (°C)",
        "",
        f"| Subgroup | n | Measured d60 (95% CI) | Matched pred d60 ({warmer_target_c:.0f} °C) | Matched bias (95% CI) | 38 °C sens. bias | Unwarmed / Forced-air d60 | Measured d30 | Measured d120 (n) |",
        "|---|---:|---|---|---|---|---|---|---|",
    ]

    def _is_fluid_warmer_only(r: dict[str, Any]) -> bool:
        return (
            r["has_warming_charted"]
            and not r["has_forced_air"]
            and r["has_fluid_warmer"]
            and not r["has_warmed_room"]
        )

    def _is_warmed_room(r: dict[str, Any]) -> bool:
        return r["has_warming_charted"] and not r["has_forced_air"] and r["has_warmed_room"]

    def _is_active_warming_off(r: dict[str, Any]) -> bool:
        return (
            r["has_warming_charted"]
            and not r["has_forced_air"]
            and not r["has_fluid_warmer"]
            and not r["has_warmed_room"]
        )

    summary_groups: dict[str, Any] = {}
    groups = [
        ("All cases", results),
        ("All cases (warming charted)", [r for r in results if r["has_warming_charted"]]),
        ("Core probe (all)", [r for r in results if r["temp_site_group"] == "Core"]),
        ("Core probe + warming charted", [r for r in results if r["temp_site_group"] == "Core" and r["has_warming_charted"]]),
        ("Core probe + forced-air warming", [r for r in results if r["temp_site_group"] == "Core" and r["has_forced_air"]]),
        ("Core probe + fluid warmer only", [r for r in results if r["temp_site_group"] == "Core" and _is_fluid_warmer_only(r)]),
        ("Core probe + warmed room", [r for r in results if r["temp_site_group"] == "Core" and _is_warmed_room(r)]),
        ("Core probe + active warming off", [r for r in results if r["temp_site_group"] == "Core" and _is_active_warming_off(r)]),
        ("Core probe + warming uncharted", [r for r in results if r["temp_site_group"] == "Core" and not r["has_warming_charted"]]),
        ("Peripheral probe", [r for r in results if r["temp_site_group"] == "Peripheral"]),
        ("Forced-air warming (all)", [r for r in results if r["has_forced_air"]]),
        ("Fluid warmer only", [r for r in results if _is_fluid_warmer_only(r)]),
        ("Warmed room", [r for r in results if _is_warmed_room(r)]),
        ("Active warming off", [r for r in results if _is_active_warming_off(r)]),
        ("Warming uncharted", [r for r in results if not r["has_warming_charted"]]),
        ("Fluid warmer documented", [r for r in results if r["has_fluid_warmer"]]),
        ("BMI under 22", [r for r in results if r["bmi"] < 22.0]),
        ("BMI 22-26.9", [r for r in results if 22.0 <= r["bmi"] < 27.0]),
        ("BMI 27-31.9", [r for r in results if 27.0 <= r["bmi"] < 32.0]),
        ("BMI 32-39.9", [r for r in results if 32.0 <= r["bmi"] < 40.0]),
        ("BMI 40 and over", [r for r in results if r["bmi"] >= 40.0]),
        ("Age under 50", [r for r in results if r["age"] < 50.0]),
        ("Age 50-69", [r for r in results if 50.0 <= r["age"] < 70.0]),
        ("Age 70 and over", [r for r in results if r["age"] >= 70.0]),
        ("Open", [r for r in results if r["approach"] == "Open"]),
        ("Laparoscopic or robotic", [r for r in results if r["approach"] == "Laparoscopic or robotic"]),
    ]
    for label, sub in groups:
        if len(sub) < 5:
            continue
        ci60 = mean_ci([r["obs_d60"] for r in sub], seed=seed)
        matched_sub = [r for r in sub if r["has_warming_charted"] and np.isfinite(r["mat_d60"])]
        if len(matched_sub) >= 5:
            mat60_val = float(np.mean([r["mat_d60"] for r in matched_sub]))
            mb_ci = mean_ci([r["mat_d60"] - r["obs_d60"] for r in matched_sub], seed=seed)
            mb38_ci = mean_ci([r["mat38_d60"] - r["obs_d60"] for r in matched_sub], seed=seed)
            mat60: float | None = mat60_val
            mat_bias_ci: tuple[float, float, float] | None = mb_ci
            mat38_bias_ci: tuple[float, float, float] | None = mb38_ci
            mat_mae: float | None = float(np.mean([abs(r["mat_d60"] - r["obs_d60"]) for r in matched_sub]))
            mat60_cell = f"{mat60_val:+.2f}"
            mat_bias_cell = fmt_mean_ci(mb_ci, digits=2)
            mat38_bias_cell = fmt_mean_ci(mb38_ci, digits=2)
        else:
            mat60 = None
            mat_bias_ci = None
            mat38_bias_ci = None
            mat_mae = None
            mat60_cell = "-"
            mat_bias_cell = "-"
            mat38_bias_cell = "-"
        unw60 = float(np.mean([r["unw_d60"] for r in sub]))
        wrm60 = float(np.mean([r["wrm_d60"] for r in sub]))
        wrm38_60 = float(np.mean([r["wrm38_d60"] for r in sub]))
        obs30 = float(np.mean([r["obs_d30"] for r in sub]))
        d120_vals = [r["obs_d120"] for r in sub if np.isfinite(r["obs_d120"])]
        d120_cell = f"{np.mean(d120_vals):+.2f} ({len(d120_vals)})" if len(d120_vals) >= 5 else "-"
        lines.append(
            f"| {label} | {len(sub)} | {fmt_mean_ci(ci60, digits=2)} | "
            f"{mat60_cell} | {mat_bias_cell} | {mat38_bias_cell} | "
            f"{unw60:+.2f} / {wrm60:+.2f} | {obs30:+.2f} | {d120_cell} |"
        )
        summary_groups[label] = {
            "n": len(sub),
            "n_matched": len(matched_sub),
            "obs_d60_ci": ci60,
            "matched_d60": mat60,
            "matched_bias_ci": mat_bias_ci,
            "matched_38c_bias_ci": mat38_bias_ci,
            "matched_mae": mat_mae,
            "unwarmed_d60": unw60,
            "warmed_d60": wrm60,
            "warmed_38c_d60": wrm38_60,
            "obs_d30": obs30,
            "obs_d120": float(np.mean(d120_vals)) if len(d120_vals) >= 5 else None,
            "n_d120": len(d120_vals),
        }

    if results:
        inside = sum(
            1
            for r in results
            if min(r["unw_d60"], r["wrm_d60"]) - 0.1 <= r["obs_d60"] <= max(r["unw_d60"], r["wrm_d60"]) + 0.1
        )
        uncharted_res = [r for r in results if not r["has_warming_charted"]]
        uncharted_note = ""
        if uncharted_res:
            in_unch = sum(
                1
                for r in uncharted_res
                if min(r["unw_d60"], r["wrm_d60"]) - 0.1 <= r["obs_d60"] <= max(r["unw_d60"], r["wrm_d60"]) + 0.1
            )
            uncharted_note = (
                f" Warming uncharted within [unwarmed, forced-air warmed] ± 0.1 °C: "
                f"{100.0 * in_unch / len(uncharted_res):.1f}% ({in_unch}/{len(uncharted_res)})."
            )
        lines.extend(
            [
                "",
                f"Median equilibrated starting core temperature: {np.median([r['t0'] for r in results]):.2f} °C. "
                f"Share within [unwarmed, forced-air warmed] ± 0.1 °C at 60 min: "
                f"{100.0 * inside / len(results):.1f}% ({inside}/{len(results)}).{uncharted_note}",
            ]
        )

    exc_text = "; ".join(f"{reason}: {cnt}" for reason, cnt in sorted(exclusions.items()))
    lines.extend(["", f"Exclusions: {exc_text}.", "", SOURCE])

    payload = {
        "generated": utc_date(),
        "warmer_target_c": warmer_target_c,
        "retained": len(results),
        "groups": summary_groups,
        "exclusions": dict(exclusions),
    }
    write_results("mover_temperature", lines, payload, output_dir=output_dir)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="MOVER external core temperature validation.")
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--max-cases", type=int, default=800)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmer-target-c", type=float, default=43.0)
    args = parser.parse_args()
    out = run(
        mover_dir=args.mover_dir,
        cache_dir=args.cache,
        output_dir=args.output,
        max_cases=args.max_cases,
        workers=args.workers,
        seed=args.seed,
        warmer_target_c=args.warmer_target_c,
    )
    print(f"Wrote mover_temperature report: retained={out['retained']}")


if __name__ == "__main__":
    main()
