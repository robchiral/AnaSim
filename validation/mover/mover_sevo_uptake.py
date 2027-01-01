"""External MOVER validation of sevoflurane uptake and washout (SEV In -> SEV ET).

Replays 1-minute recorded inspired sevoflurane (`SEV In`) through AnaSim's frozen
`VolatilePK` model without fitting parameters, evaluating uptake, maintenance, and
emergence washout across BMI (including severe obesity), age, and sex strata.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from anasim.patient.volatile_pk import VolatilePK
from anasim.physiology.respiration import RespiratoryModel
from validation.mover.mover_data import (
    CACHE_DIR,
    DEFAULT_MOVER_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE,
    extract_vent_series,
    fmt_mean_ci,
    load_cohort,
    load_flowsheet_subset,
    mean_ci,
    median_iqr,
    patient_from_mover,
    utc_date,
    write_results,
)
from validation.mover.mover_data import (
    sec_from as _sec_from,
)

_GAS_NAMES = ("SEV In", "SEV ET", "ISO In", "DES In", "ETN2O", "FIN20 (%)")
_SEVO_VENT_NAMES = ("SET TV", "Exhaled TV (ml)", "Set Resp Rate", "Expired Min Volume (MV)")


def _build_va_grid(
    vent: dict[str, list[float]] | None,
    grid: np.ndarray,
    *,
    default_vt_l: float,
    vd_deadspace: float,
    alveolar_eff: float = 1.0,
) -> tuple[np.ndarray, bool, float, float]:
    """Build per-step alveolar ventilation (L/min) from 1-min recorded TV/MV/RR on `grid`."""
    default_va = max(0.5, 12.0 * max(0.15, default_vt_l - vd_deadspace) * alveolar_eff)
    if not vent or not vent.get("t_s"):
        return np.full(len(grid), default_va, dtype=float), False, default_vt_l, 12.0

    t_v = np.asarray(vent["t_s"], dtype=float)
    exh_tv = np.asarray(vent["exh_tv_l"], dtype=float)
    set_tv = np.asarray(vent["set_tv_l"], dtype=float)
    set_rr = np.asarray(vent["set_rr"], dtype=float)
    mv = np.asarray(vent["mv_l_min"], dtype=float)

    t_pts: list[float] = []
    vt_pts: list[float] = []
    rr_pts: list[float] = []
    cur_vt = default_vt_l
    cur_rr = 12.0
    for i in range(len(t_v)):
        got_any = False
        if np.isfinite(exh_tv[i]) and 0.15 <= exh_tv[i] <= 1.2:
            cur_vt = float(exh_tv[i])
            got_any = True
        elif np.isfinite(set_tv[i]) and 0.15 <= set_tv[i] <= 1.2:
            cur_vt = float(set_tv[i])
            got_any = True
        if np.isfinite(mv[i]) and mv[i] >= 1.0 and np.isfinite(exh_tv[i]) and 0.15 <= exh_tv[i] <= 1.2:
            cur_rr = float(np.clip(mv[i] / exh_tv[i], 4.0, 30.0))
            got_any = True
        elif np.isfinite(set_rr[i]) and 4.0 <= set_rr[i] <= 30.0:
            cur_rr = float(set_rr[i])
            got_any = True
        if got_any:
            t_pts.append(float(t_v[i]))
            vt_pts.append(cur_vt)
            rr_pts.append(cur_rr)

    if len(t_pts) < 3:
        return np.full(len(grid), default_va, dtype=float), False, default_vt_l, 12.0

    t_arr = np.asarray(t_pts, dtype=float)
    vt_arr = np.asarray(vt_pts, dtype=float)
    rr_arr = np.asarray(rr_pts, dtype=float)
    idx = np.clip(np.searchsorted(t_arr, grid, side="right") - 1, 0, len(t_arr) - 1)
    vt_g = vt_arr[idx]
    rr_g = rr_arr[idx]
    va_g = np.maximum(0.5, rr_g * np.maximum(0.05, vt_g - vd_deadspace) * alveolar_eff)
    return va_g, True, float(np.median(vt_arr)), float(np.median(rr_arr))


def _simulate_sevo_case(payload: dict[str, Any]) -> dict[str, Any] | None:
    row = payload["row"]
    t_s = np.asarray(payload["t_s"], dtype=float)
    fi_pct = np.asarray(payload["fi_pct"], dtype=float)
    et_pct = np.asarray(payload["et_pct"], dtype=float)

    # Identify first sustained sevoflurane onset (Fi >= 0.3%).
    on_idx = np.flatnonzero(fi_pct >= 0.3)
    if len(on_idx) == 0:
        return None
    # Require a zero-agent pre-onset baseline (avoid mid-anesthetic recordings where EtSevo is already >= 0.2%).
    if on_idx[0] == 0:
        if np.isfinite(et_pct[0]) and et_pct[0] >= 0.2:
            return None
    elif np.isfinite(et_pct[on_idx[0] - 1]) and et_pct[on_idx[0] - 1] >= 0.2:
        return None
    t_on = float(t_s[on_idx[0]])
    t_end = float(t_s[-1])
    if t_end - t_on < 1800.0:
        return None

    # Replay on a 5-s step grid with piecewise-linear 1-min FiSevo.
    # Start one adjacent pre-onset sample earlier (up to 120 s) so the initial
    # ramp into t_on is integrated rather than starting predicted EtSevo at 0.
    t_prev = float(t_s[on_idx[0] - 1]) if on_idx[0] > 0 else t_on
    t_start = t_prev if (0.0 < t_on - t_prev <= 120.0) else t_on
    grid = np.arange(t_start, t_end + 1.0, 5.0)
    fi_grid = np.interp(grid, t_s, fi_pct, left=0.0, right=float(fi_pct[-1]))

    patient = patient_from_mover(row, baseline_map=90.0, baseline_hr=70.0, use_preop_labs=True)
    resp = RespiratoryModel(patient)
    resp.set_airway_mode("ETT")
    pk = VolatilePK(
        patient,
        "Sevoflurane",
        lambda_b_g=0.686,
        lambda_t_b_vrg=1.70,
        mac_40=1.80,
        lambda_t_b_mus=3.13,
        lambda_t_b_fat=47.5,
        hepatic_clearance_l_min=0.055,
    )
    pk.frc = resp.gas_volume_l
    default_vt = min(0.60, 0.008 * patient.predicted_body_weight())
    alv_eff = (1.0 - resp.copd_alveolar_deadspace) * (1.0 - resp.ppv_alveolar_deadspace)
    alv_ds = 1.0 - alv_eff
    va_grid, has_rec_vent, med_vt_l, med_rr = _build_va_grid(
        payload.get("vent"),
        grid,
        default_vt_l=default_vt,
        vd_deadspace=resp.vd_deadspace,
        alveolar_eff=alv_eff,
    )
    co_l_min = max(2.5, 2.6 * patient.bsa)

    pred_grid = np.zeros(len(grid), dtype=float)
    for i, dt in enumerate(np.diff(grid), start=1):
        pk.step(float(dt), float(fi_grid[i - 1] / 100.0), float(va_grid[i - 1]), co_l_min, alveolar_deadspace=alv_ds)
        pred_grid[i] = 100.0 * pk.state.p_et

    # Score at recorded 1-min timestamps from onset onward.
    valid = (t_s >= t_on) & np.isfinite(et_pct) & (et_pct >= 0.0) & (et_pct <= 8.0)
    t_v = t_s[valid]
    obs_v = et_pct[valid]
    fi_v = fi_pct[valid]
    pred_v = np.interp(t_v, grid, pred_grid)
    diff = pred_v - obs_v

    uptake = (t_v >= t_on) & (t_v < t_on + 900.0) & (obs_v >= 0.1)
    maint = (t_v >= t_on + 900.0) & (fi_v >= 0.4) & (obs_v >= 0.4)
    # Washout: after maintenance peak, Fi drops below 0.2% while EtSevo washes out (>= 0.1%).
    last_hi = np.flatnonzero(fi_v >= 0.5)
    t_wash_start = float(t_v[last_hi[-1]]) if len(last_hi) else t_end
    washout = (t_v > t_wash_start) & (fi_v < 0.2) & (obs_v >= 0.1)

    if maint.sum() < 15:
        return None

    return {
        "log_id": row["log_id"],
        "age": float(row["age"]),
        "bmi": float(row["bmi"]),
        "sex": str(row["sex"]),
        "asa": int(row["asa"]) if row.get("asa") is not None else 0,
        "has_rec_vent": has_rec_vent,
        "med_vt_ml": med_vt_l * 1000.0,
        "med_rr": med_rr,
        "uptake_bias": float(diff[uptake].mean()) if uptake.sum() >= 3 else float("nan"),
        "uptake_mae": float(np.abs(diff[uptake]).mean()) if uptake.sum() >= 3 else float("nan"),
        "maint_bias": float(diff[maint].mean()),
        "maint_mae": float(np.abs(diff[maint]).mean()),
        "maint_rec_med": float(np.median(obs_v[maint])),
        "maint_mod_med": float(np.median(pred_v[maint])),
        "washout_bias": float(diff[washout].mean()) if washout.sum() >= 3 else float("nan"),
        "washout_mae": float(np.abs(diff[washout]).mean()) if washout.sum() >= 3 else float("nan"),
    }


def run(
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    output_dir: Path = RESULTS_DIR,
    max_cases: int = 500,
    workers: int = DEFAULT_WORKERS,
    seed: int = 42,
) -> dict[str, Any]:
    cohort = load_cohort(
        mover_dir,
        cache_dir,
        where="has_cpb = 0 AND has_olv = 0 AND has_lma = 0 AND copd = 0 AND asa <= 3 AND t_induction IS NOT NULL",
    )
    rng = np.random.default_rng(seed)
    # Stratified oversampling so BMI >= 35 is heavily represented alongside lean/normal/overweight.
    buckets: dict[str, list[dict[str, Any]]] = {"lt25": [], "25_30": [], "30_35": [], "ge35": []}
    for r in cohort:
        b = float(r["bmi"])
        if b < 25.0:
            buckets["lt25"].append(r)
        elif b < 30.0:
            buckets["25_30"].append(r)
        elif b < 35.0:
            buckets["30_35"].append(r)
        else:
            buckets["ge35"].append(r)

    per_bucket = max(40, (max_cases * 2) // 4)
    bucket_draws: list[list[dict[str, Any]]] = []
    for key in ("lt25", "25_30", "30_35", "ge35"):
        arr = buckets[key]
        perm = rng.permutation(len(arr))
        bucket_draws.append([arr[int(i)] for i in perm[:per_bucket]])
    sampled: list[dict[str, Any]] = []
    max_draw = max((len(draw) for draw in bucket_draws), default=0)
    for idx in range(max_draw):
        for draw in bucket_draws:
            if idx < len(draw):
                sampled.append(draw[idx])

    sampled_ids = [r["log_id"] for r in sampled]
    gas_rows = load_flowsheet_subset("Gas", sampled_ids, _GAS_NAMES, mover_dir=mover_dir)
    extra_rows = load_flowsheet_subset("Extra", sampled_ids, _SEVO_VENT_NAMES, mover_dir=mover_dir)

    tasks: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for row in sampled:
        if len(tasks) >= max_cases:
            break
        lid = row["log_id"]
        t_ref = row["t_induction"]
        fi_vals: dict[float, list[float]] = {}
        et_vals: dict[float, list[float]] = {}
        bad_gas = False
        for ts, name, val in gas_rows.get(lid, []):
            try:
                v = float(val)
            except ValueError:
                continue
            if not np.isfinite(v) or v < 0:
                continue
            if name in ("ISO In", "DES In") and v >= 0.1:
                bad_gas = True
                break
            if name in ("ETN2O", "FIN20 (%)") and v >= 2.0:
                bad_gas = True
                break
            t_s = _sec_from(ts, t_ref)
            if not (-300.0 <= t_s <= 14400.0):
                continue
            if name == "SEV In" and v <= 10.0:
                fi_vals.setdefault(t_s, []).append(v)
            elif name == "SEV ET" and v <= 10.0:
                et_vals.setdefault(t_s, []).append(v)
        if bad_gas:
            exclusions["isoflurane, desflurane, or nitrous oxide exposure"] += 1
            continue
        common_t = sorted(set(fi_vals) & set(et_vals))
        if len(common_t) < 30:
            exclusions["less than 30 paired 1-min SEV In/ET samples"] += 1
            continue
        t_arr = np.array(common_t, dtype=float)
        if np.max(np.diff(t_arr)) > 300.0:
            exclusions["gas recording gap over 5 min"] += 1
            continue
        fi_arr = np.array([float(np.median(fi_vals[t])) for t in common_t], dtype=float)
        et_arr = np.array([float(np.median(et_vals[t])) for t in common_t], dtype=float)
        if float(fi_arr.max()) < 0.6 or float(et_arr.max()) < 0.4:
            exclusions["insufficient sevoflurane administration"] += 1
            continue
        vent = extract_vent_series(extra_rows.get(lid, []), (), t_ref, t_min_s=-300.0, t_max_s=14400.0)
        tasks.append(
            {"row": row, "t_s": t_arr.tolist(), "fi_pct": fi_arr.tolist(), "et_pct": et_arr.tolist(), "vent": vent}
        )

    results: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_simulate_sevo_case, tasks, chunksize=8):
                if res is not None:
                    results.append(res)
    else:
        for t in tasks:
            res = _simulate_sevo_case(t)
            if res is not None:
                results.append(res)

    n_rec_vent = sum(1 for r in results if r.get("has_rec_vent"))
    med_vt = float(np.median([r["med_vt_ml"] for r in results])) if results else 0.0
    med_rr = float(np.median([r["med_rr"] for r in results])) if results else 0.0
    lines = [
        "# MOVER external evaluation: sevoflurane uptake and washout",
        "",
        f"Generated {utc_date()}. External `VolatilePK` evaluation with fixed AnaSim parameters across BMI-stratified non-CPB, non-OLV, non-LMA, non-COPD ASA 1-3 cases without isoflurane, desflurane, or N₂O. Uses linearly interpolated 1-min `SEV In` vs `SEV ET`, recorded ventilation in {n_rec_vent}/{len(results)} cases (median VT {med_vt:.0f} mL and RR {med_rr:.1f}/min), and a fixed cardiac index of 2.6 L/min/m². Errors are predicted minus measured in vol% with 500-resample patient bootstrap 95% CIs.",
        "",
        f"Screened candidates: {len(sampled)}. Retained: {len(results)}.",
        "",
        "## End-tidal sevoflurane error (vol%)",
        "",
        "| Subgroup | n | Measured / Predicted EtSevo (vol%) | Maintenance bias (95% CI) | Maintenance MAE (95% CI) | Uptake 0-15m bias | Washout bias |",
        "|---|---:|---|---|---|---|---|",
    ]

    def emit(label: str, sub: list[dict[str, Any]]) -> dict[str, Any] | None:
        if len(sub) < 5:
            return None
        rec_m = float(np.median([r["maint_rec_med"] for r in sub]))
        mod_m = float(np.median([r["maint_mod_med"] for r in sub]))
        m_bias = mean_ci([r["maint_bias"] for r in sub], seed=seed)
        m_mae = mean_ci([r["maint_mae"] for r in sub], seed=seed)
        up_vals = [r["uptake_bias"] for r in sub if np.isfinite(r["uptake_bias"])]
        wa_vals = [r["washout_bias"] for r in sub if np.isfinite(r["washout_bias"])]
        up_s = fmt_mean_ci(mean_ci(up_vals, seed=seed), digits=2) if len(up_vals) >= 5 else "-"
        wa_s = fmt_mean_ci(mean_ci(wa_vals, seed=seed), digits=2) if len(wa_vals) >= 5 else "-"
        lines.append(
            f"| {label} | {len(sub)} | {rec_m:.2f} / {mod_m:.2f} | "
            f"{fmt_mean_ci(m_bias, digits=2)} | {fmt_mean_ci(m_mae, digits=2)} | {up_s} | {wa_s} |"
        )
        return {
            "n": len(sub),
            "rec_med": rec_m,
            "mod_med": mod_m,
            "maint_bias": m_bias,
            "maint_mae": m_mae,
            "uptake_bias": mean_ci(up_vals, seed=seed) if up_vals else None,
            "washout_bias": mean_ci(wa_vals, seed=seed) if wa_vals else None,
        }

    summary_groups: dict[str, Any] = {}
    for label, sub in (
        ("All patients", results),
        ("BMI under 25", [r for r in results if r["bmi"] < 25]),
        ("BMI 25-29.9", [r for r in results if 25 <= r["bmi"] < 30]),
        ("BMI 30-34.9", [r for r in results if 30 <= r["bmi"] < 35]),
        ("BMI 35 and over", [r for r in results if r["bmi"] >= 35]),
        ("Age under 45", [r for r in results if r["age"] < 45]),
        ("Age 45-64", [r for r in results if 45 <= r["age"] < 65]),
        ("Age 65 and over", [r for r in results if r["age"] >= 65]),
        ("Female", [r for r in results if r["sex"] == "female"]),
        ("Male", [r for r in results if r["sex"] == "male"]),
    ):
        stat = emit(label, sub)
        if stat is not None:
            summary_groups[label] = stat

    exc_text = "; ".join(f"{reason}: {cnt}" for reason, cnt in sorted(exclusions.items()))
    lines.extend(["", f"Exclusions: {exc_text}.", "", SOURCE])

    cohort_summary = {
        "n": len(results),
        "age_med_iqr": [round(x, 1) for x in median_iqr([r["age"] for r in results])],
        "female_pct": round(
            100.0 * sum(1 for r in results if str(r["sex"]).lower().startswith("f")) / max(1, len(results)),
            1,
        ),
        "bmi_med_iqr": [round(x, 1) for x in median_iqr([r["bmi"] for r in results])],
        "asa_1_2_n": int(sum(1 for r in results if r.get("asa") in (1, 2))),
        "asa_3_plus_n": int(sum(1 for r in results if (r.get("asa") or 0) >= 3)),
    }
    payload = {
        "generated": utc_date(),
        "retained": len(results),
        "cohort_summary": cohort_summary,
        "groups": summary_groups,
        "exclusions": dict(exclusions),
    }
    write_results("mover_sevo_uptake", lines, payload, output_dir=output_dir)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="MOVER external sevoflurane uptake validation.")
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--max-cases", type=int, default=500)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = run(
        mover_dir=args.mover_dir,
        cache_dir=args.cache,
        output_dir=args.output,
        max_cases=args.max_cases,
        workers=args.workers,
        seed=args.seed,
    )
    print(f"Wrote mover_sevo_uptake report: retained={out['retained']}")


if __name__ == "__main__":
    main()
