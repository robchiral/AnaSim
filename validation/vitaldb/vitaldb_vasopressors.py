"""Validate continuous norepinephrine and phenylephrine infusions against VitalDB arterial-line tracks.

Replays eligible unique-subject domain cases (ASA 1-4, no transfusion, EBL <= 1500 mL) that
record Orchestra/NEPI_RATE (20 mcg/mL) or Orchestra/PHEN_RATE (100 mcg/mL) alongside
Solar8000/ART_MBP and HR. Compares:
1. Active-infusion steady-state MAP and HR error with recorded pressor vs a zero-pressor
   counterfactual replay of the exact same case.
2. Acute rate step-ups (infusion onset or >= 2x increase after >= 3 min at stable lower rate),
   comparing recorded vs model delta MAP and delta HR over +2 to +5 min.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.vitaldb import vitaldb_data  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    DEFAULT_WORKERS,
    Excluded,
    amount,
    domain_cases,
    held,
    numeric_track,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    SAMPLE_SECONDS,
    is_base_hemo_case,
    is_sevo_anesthetic,
    is_tiva_anesthetic,
    mean_ci,
    prepare_anesthetic_replay,
    procedure,
    report_footer,
    report_header,
    run_hemo_pool,
    run_hemodynamic_replay,
    unwrap_syringe_volume,
)

# VitalDB Orchestra standard syringe concentrations (Lee 2022a).
PRESSOR_SPECS = {
    "nore": ("Orchestra/NEPI_RATE", "Orchestra/NEPI_VOL", 20.0),    # mcg/mL
    "phenyl": ("Orchestra/PHEN_RATE", "Orchestra/PHEN_VOL", 100.0),  # mcg/mL
}
OTHER_VASO = ("EPI", "DOPA", "DOBU", "VASO", "NTG", "NPS", "MRN", "DTZ", "AMD", "PGE1", "DEX2", "DEX4")


def _active_pressor(tracks: dict[str, str]) -> str | None:
    has_ne = "Orchestra/NEPI_RATE" in tracks
    has_pe = "Orchestra/PHEN_RATE" in tracks
    if has_ne == has_pe:
        return None  # Require single continuous pressor for clean attribution
    return "nore" if has_ne else "phenyl"


def _unwrap_zero_resets(values: np.ndarray) -> np.ndarray:
    """Unwrap cumulative syringe-pump volume across genuine syringe resets to zero."""
    return unwrap_syringe_volume(values, zero_resets_only=True)


def eligible(case: dict[str, str], tracks: dict[str, str]) -> bool:
    if _active_pressor(tracks) is None:
        return False
    if "Solar8000/ART_MBP" not in tracks or "Solar8000/HR" not in tracks:
        return False
    if not is_base_hemo_case(
        case, tracks, excluded_infusions=OTHER_VASO, max_ebl=1500.0, asa_levels=("1", "2", "3", "4"),
    ):
        return False
    return is_tiva_anesthetic(case, tracks) or is_sevo_anesthetic(case, tracks, allow_zero_propofol=True)


def _find_step_ups(
    grid: np.ndarray,
    rate_ml_h: np.ndarray,
    *,
    min_step_ml_h: float,
    t_min: float,
    t_max: float,
) -> list[tuple[float, float, float]]:
    """Find isolated acute vasopressor starts or >= 2x step-ups anchored to the pump change."""
    events: list[tuple[float, float, float]] = []
    sample = np.arange(t_min, t_max, 10.0)
    if len(sample) < 60:
        return events
    sampled_rate = np.interp(sample, grid[:-1], rate_ml_h)
    last_t = -1e9
    for idx in range(18, len(sample) - 30):
        t_now = float(sample[idx])
        if t_now - last_t < 600.0:
            continue
        # Detect an acute pump increase at idx first so gradual ramps and pre-change ticks are excluded.
        prev_r = float(sampled_rate[idx - 1])
        now_r = float(sampled_rate[idx])
        if now_r - prev_r < min_step_ml_h:
            continue
        pre = sampled_rate[idx - 18:idx]
        if float(np.ptp(pre)) > 1.0:
            continue
        pre_r = float(np.median(pre))
        if now_r - pre_r < min_step_ml_h or (pre_r > 0.5 and now_r < 2.0 * pre_r):
            continue
        post = sampled_rate[idx:idx + 30]
        post_r = float(np.median(post))
        if post_r - pre_r >= min_step_ml_h and (pre_r <= 0.5 or post_r >= 2.0 * pre_r):
            if float(np.min(post)) >= pre_r + 0.5 * min_step_ml_h:
                events.append((t_now, pre_r, post_r))
                last_t = t_now
    return events


def evaluate(candidate: tuple[dict[str, str], dict[str, str]], dt: float) -> dict[str, Any]:
    case, tracks = candidate
    drug = _active_pressor(tracks)
    assert drug is not None
    rate_tname, vol_tname, ug_per_ml = PRESSOR_SPECS[drug]
    is_tiva = "Orchestra/PPF20_RATE" in tracks
    row: dict[str, Any] = dict(
        caseid=int(case["caseid"]),
        subjectid=int(case["subjectid"]),
        drug=drug,
        modality="TIVA" if is_tiva else "Sevoflurane",
        procedure=procedure(case),
        asa=case["asa"],
        hypertensive=case["preop_htn"] == "1",
        bolus_phe=amount(case, "intraop_phe"),
        bolus_eph=amount(case, "intraop_eph"),
    )
    load = functools.cache(numeric_track)
    try:
        opstart, opend = float(case["opstart"]), float(case["opend"])
        if opend - opstart < 900.0:
            raise Excluded("short surgery")
        if "Primus/INSP_DES" in tracks:
            try:
                if float(np.max(load(tracks["Primus/INSP_DES"])[1])) > 0.5:
                    raise Excluded("desflurane exposure")
            except Excluded as err:
                if str(err) == "desflurane exposure":
                    raise
        p_rate_track = load(tracks[rate_tname])
        if np.max(p_rate_track[1]) < 1.0 or np.any((p_rate_track[1] < 0) | (p_rate_track[1] > 200)):
            raise Excluded("inactive or implausible pressor rate")
        setup = prepare_anesthetic_replay(
            case, tracks, is_tiva=is_tiva, dt=dt, load=load,
            intubation_tiva_s=240.0,
            intubation_sevo_s=210.0,
            min_post_opstart_s=600.0,
            extra_end_s=float(p_rate_track[0][-1]),
            allow_art_baseline=True,
            unwrap_zero_resets_only=True,
        )
        patient = setup["patient"]
        grid = setup["grid"]
        step_dt = setup["step_dt"]
        onset = setup["onset"]
        full_end = setup["full_end"]
        vent_prof = setup["vent_prof"]
        row["ett_source"] = vent_prof["ett_source"]
        row["vent_tracks_used"] = vent_prof["vent_tracks_used"]

        # Hold pressor rate across grid (zero before pump starts).
        p_rate_ml_h = np.nan_to_num(held(p_rate_track, grid[:-1], 60.0), nan=0.0)
        p_rate_ml_h = np.clip(p_rate_ml_h, 0.0, 200.0)
        p_ug_s = p_rate_ml_h * ug_per_ml / 3600.0
        if vol_tname in tracks:
            vol_t, vol_v = load(tracks[vol_tname])
            vol_unwrapped = _unwrap_zero_resets(vol_v)
            int_vol = float(np.sum(p_rate_ml_h * step_dt) / 3600.0)
            rec_vol = float(np.interp(grid[-1], vol_t, vol_unwrapped) - np.interp(grid[0], vol_t, vol_unwrapped))
            if rec_vol > 1.0 and abs(int_vol - rec_vol) > max(1.0, 0.15 * rec_vol):
                raise Excluded("pressor rate and volume disagree")

        # Verify active-infusion arterial-line window before running dual full-case replays.
        art_track = load(tracks["Solar8000/ART_MBP"])
        hr_track = load(tracks["Solar8000/HR"])
        sample = np.arange(max(opstart + 600.0, onset + 600.0), full_end, SAMPLE_SECONDS)
        if len(sample) < 60:
            raise Excluded("short active window")
        s_rate = np.interp(sample, grid[:-1], p_rate_ml_h)
        s_map = held(art_track, sample, 30.0)
        s_hr = held(hr_track, sample, 30.0)
        active = (
            (s_rate >= 1.0)
            & np.isfinite(s_map) & (s_map > 35) & (s_map < 150)
            & np.isfinite(s_hr) & (s_hr > 35) & (s_hr < 150)
        )
        if active.sum() * SAMPLE_SECONDS < 300.0:
            raise Excluded("less than 5 min active infusion with arterial line")

        pred_with = run_hemodynamic_replay(
            case, patient, grid, onset=onset, events=setup["events"],
            propofol_mg_s=setup["propofol_mg_s"], remi_ug_s=setup["remi_ug_s"],
            inspired_sevo=setup["inspired"], vasopressor_ug_s={drug: p_ug_s},
            vent_schedule=vent_prof,
        )
        pred_without = run_hemodynamic_replay(
            case, patient, grid, onset=onset, events=setup["events"],
            propofol_mg_s=setup["propofol_mg_s"], remi_ug_s=setup["remi_ug_s"],
            inspired_sevo=setup["inspired"],
            vent_schedule=vent_prof,
        )

        ts = sample[active]
        mod_w_map = np.interp(ts, grid, pred_with[:, 0])
        mod_w_hr = np.interp(ts, grid, pred_with[:, 1])
        mod_0_map = np.interp(ts, grid, pred_without[:, 0])
        mod_0_hr = np.interp(ts, grid, pred_without[:, 1])
        med_rate_ug_kg_min = float(np.median(s_rate[active]) * ug_per_ml / 60.0 / patient.weight)

        # Acute step-ups inside the arterial-line surgery window (excluding incision transition).
        min_step = 2.0 if drug == "nore" else 4.0
        step_results = []
        for t_step, pre_r, post_r in _find_step_ups(
            grid, p_rate_ml_h, min_step_ml_h=min_step, t_min=opstart + 600.0, t_max=full_end - 360.0,
        ):
            pre_grid = np.arange(t_step - 180.0, t_step, SAMPLE_SECONDS)
            post_grid = np.arange(t_step + 120.0, t_step + 300.0, SAMPLE_SECONDS)
            pre_m = held(art_track, pre_grid, 30.0)
            post_m = held(art_track, post_grid, 30.0)
            pre_h = held(hr_track, pre_grid, 30.0)
            post_h = held(hr_track, post_grid, 30.0)
            vp = np.isfinite(pre_m) & (pre_m > 35) & (pre_m < 150) & np.isfinite(pre_h)
            vq = np.isfinite(post_m) & (post_m > 35) & (post_m < 150) & np.isfinite(post_h)
            if vp.sum() < 12 or vq.sum() < 12:
                continue
            obs_dmap = float(np.median(post_m[vq]) - np.median(pre_m[vp]))
            obs_dhr = float(np.median(post_h[vq]) - np.median(pre_h[vp]))
            mod_dmap = float(
                np.median(np.interp(post_grid[vq], grid, pred_with[:, 0]))
                - np.median(np.interp(pre_grid[vp], grid, pred_with[:, 0]))
            )
            mod_dhr = float(
                np.median(np.interp(post_grid[vq], grid, pred_with[:, 1]))
                - np.median(np.interp(pre_grid[vp], grid, pred_with[:, 1]))
            )
            step_results.append(dict(
                delta_ug_kg_min=round((post_r - pre_r) * ug_per_ml / 60.0 / patient.weight, 4),
                obs_dmap=obs_dmap,
                mod_dmap=mod_dmap,
                obs_dhr=obs_dhr,
                mod_dhr=mod_dhr,
            ))
    except Excluded as error:
        return {**row, "exclusion": str(error)}

    return {
        **row,
        "age": float(patient.age),
        "weight": float(patient.weight),
        "active_min": round(float(active.sum() * SAMPLE_SECONDS / 60.0), 1),
        "median_rate_ug_kg_min": round(med_rate_ug_kg_min, 4),
        "obs_map": float(np.median(s_map[active])),
        "obs_hr": float(np.median(s_hr[active])),
        "with_map": float(np.median(mod_w_map)),
        "with_hr": float(np.median(mod_w_hr)),
        "without_map": float(np.median(mod_0_map)),
        "without_hr": float(np.median(mod_0_hr)),
        "steps": step_results,
    }


def _clustered_mean_ci(
    groups: list[list[float]],
    rng: np.random.Generator,
    *,
    n_boot: int = 500,
) -> str:
    """Event-weighted mean with a patient-clustered bootstrap 95% CI."""
    flat = [v for g in groups for v in g]
    if not flat:
        return "-"
    mean = float(np.mean(flat))
    if len(groups) < 2:
        return f"{mean:+.1f}"
    sums = np.array([float(np.sum(g)) for g in groups], dtype=float)
    counts = np.array([len(g) for g in groups], dtype=float)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{mean:+.1f} ({lo:+.1f} to {hi:+.1f})"


def report(data: dict[str, Any], settings: dict[str, Any]) -> str:
    rng = np.random.default_rng(settings["seed"])
    rows = data["rows"]
    lines = report_header("VitalDB continuous vasopressor infusions", settings) + [
        "Single continuous Orchestra norepinephrine at 20 µg/mL or phenylephrine at 100 µg/mL with arterial catheter MAP and ECG HR in ASA 1-4 cases without RBC/FFP transfusion or EBL over 1500 mL. Replays pair recorded infusions with no-vasopressor counterfactuals because steady-state errors are confounded by indication. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs (patient-clustered bootstrap CIs for step-ups).",
        "",
        f"Eligible candidates: {data['eligible']}. Retained: {len(rows)}.", "",
        "## Active infusion steady state (predicted minus measured)", "",
        "| Drug | n | Median rate (µg/kg/min) | MAP err WITH vasopressor (mmHg) | MAP err WITHOUT vasopressor (mmHg) | Predicted MAP gain (mmHg) | HR err WITH (bpm) | HR delta WITH-WITHOUT (bpm) |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for drug, label in (("nore", "Norepinephrine"), ("phenyl", "Phenylephrine")):
        g = [r for r in rows if r["drug"] == drug]
        if not g:
            continue
        med_r = float(np.median([r["median_rate_ug_kg_min"] for r in g]))
        err_w = [r["with_map"] - r["obs_map"] for r in g]
        err_0 = [r["without_map"] - r["obs_map"] for r in g]
        gain = [r["with_map"] - r["without_map"] for r in g]
        hr_w = [r["with_hr"] - r["obs_hr"] for r in g]
        hr_d = [r["with_hr"] - r["without_hr"] for r in g]
        lines.append(
            f"| {label} | {len(g)} | {med_r:.3f} | {mean_ci(err_w, rng, include_n=False)} | "
            f"{mean_ci(err_0, rng, include_n=False)} | {mean_ci(gain, rng, include_n=False)} | "
            f"{mean_ci(hr_w, rng, include_n=False)} | {mean_ci(hr_d, rng, include_n=False)} |"
        )

    lines += ["", "## Acute infusion step-ups (+2 to +5 min vs preceding 3 min)", ""]
    any_steps = False
    for drug, label in (("nore", "Norepinephrine"), ("phenyl", "Phenylephrine")):
        patient_rows = [r for r in rows if r["drug"] == drug and r.get("steps")]
        steps = [s for r in patient_rows for s in r["steps"]]
        if not steps:
            continue
        any_steps = True
        med_d = float(np.median([s["delta_ug_kg_min"] for s in steps]))
        obs_dmap_groups = [[s["obs_dmap"] for s in r["steps"]] for r in patient_rows]
        mod_dmap_groups = [[s["mod_dmap"] for s in r["steps"]] for r in patient_rows]
        obs_dhr_groups = [[s["obs_dhr"] for s in r["steps"]] for r in patient_rows]
        mod_dhr_groups = [[s["mod_dhr"] for s in r["steps"]] for r in patient_rows]
        lines.append(
            f"- **{label}** ({len(steps)} step-ups in {len(patient_rows)} patients, median +{med_d:.3f} µg/kg/min): "
            f"measured dMAP {_clustered_mean_ci(obs_dmap_groups, rng)} vs "
            f"predicted dMAP {_clustered_mean_ci(mod_dmap_groups, rng)} mmHg; "
            f"measured dHR {_clustered_mean_ci(obs_dhr_groups, rng)} vs "
            f"predicted dHR {_clustered_mean_ci(mod_dhr_groups, rng)} bpm."
        )
    if not any_steps:
        lines.append("No isolated step-ups met the 3-minute quiet-baseline criteria.")

    lines += report_footer(data["exclusions"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--override", default="{}", help="JSON HemodynamicConfig fields")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    vitaldb_data.CACHE = args.cache
    override = json.loads(args.override)

    pool: list[tuple[dict[str, str], dict[str, str]]] = []
    seen_subjects: set[str] = set()
    for case, trk in domain_cases([], open_supine_only=False, deduplicate_subjects=False, cache=args.cache):
        if not eligible(case, trk):
            continue
        subj = case.get("subjectid", "")
        if subj and subj in seen_subjects:
            continue
        if subj:
            seen_subjects.add(subj)
        pool.append((case, trk))
    results = run_hemo_pool(evaluate, pool, args.dt, args.workers, override, args.cache)
    rows = [r for r in results if "exclusion" not in r]
    exclusions = [r for r in results if "exclusion" in r]
    data = dict(eligible=len(pool), rows=rows, exclusions=exclusions)
    settings = dict(generated=datetime.now(UTC).date().isoformat(), dt=args.dt, seed=args.seed, override=override)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / "vitaldb_vasopressors"
    stem.with_suffix(".json").write_text(json.dumps(dict(settings=settings, **data), indent=2, allow_nan=False) + "\n")
    stem.with_suffix(".md").write_text(report(data, settings))
    print(f"Report: {stem.with_suffix('.md')} (retained {len(rows)}/{len(pool)}, excl {dict(Counter(r['exclusion'] for r in exclusions))})", flush=True)


if __name__ == "__main__":
    main()
