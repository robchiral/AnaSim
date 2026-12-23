"""Monte Carlo Inter-Patient Variability (IIV) Visual Predictive Check (VPC) on VitalDB and MOVER TIVA.

Compares observed population percentiles (5th, 25th, 50th, 75th, 95th) and inter-patient SD
of induction MAP change (%) against AnaSim population-typical (eta=0) and Monte Carlo IIV
(``patient_variability=True``) predictions across VitalDB TIVA and MOVER TIVA.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import zlib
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
from anasim.patient.patient import Patient  # noqa: E402
from validation.mover.mover_data import CACHE_DIR as MOVER_CACHE_DIR  # noqa: E402
from validation.mover.mover_data import DEFAULT_MOVER_DIR, patient_from_mover  # noqa: E402
from validation.mover.mover_induction import (  # noqa: E402
    build_tiva_pulse_rates,
    collect_induction_tasks,
    parse_induction_meds,
    sample_mover_bp,
)
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE as VITALDB_CACHE,
)
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    DEFAULT_WORKERS,
    Excluded,
    domain_cases,
    numeric_track,
    patient_from_case,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    INTUBATION_PROFILE,
    cuff_model,
    induction_ventilation_profile,
    run_hemodynamic_replay,
    step_headless,
)
from validation.vitaldb.vitaldb_tiva import (  # noqa: E402
    INTUBATION_S,
    REQUIRED,
    eligible,
    prepare_tiva_case,
)

DEFAULT_OUTPUT = REPO_ROOT / "validation" / "comparison" / "results" / "iiv_vpc.json"
# Reading-level residual error (mmHg) added to each simulated cuff reading in IIV replicates. Zero reproduces the IIV-only intervals.
RESIDUAL_SD = 0.0


def _set_residual_sd(sd: float) -> None:
    global RESIDUAL_SD
    RESIDUAL_SD = sd


def _with_residual(
    values: np.ndarray,
    seed: int,
    *,
    total_len: int | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    if RESIDUAL_SD <= 0.0:
        return values
    n_draws = len(values) if total_len is None else total_len
    noise = np.random.default_rng(seed).normal(0.0, RESIDUAL_SD, n_draws)
    if mask is not None:
        noise = noise[mask]
    return values + noise


def _trim_grid_len(grid: np.ndarray, last_time: float) -> int:
    """Shortest prefix length of ``grid`` covering ``last_time`` for backward-window interpolation."""
    return min(len(grid), int(np.searchsorted(grid, last_time, side="left")) + 1)


def _replay_induction_map(
    patient: Patient,
    grid: np.ndarray,
    u_prop: np.ndarray,
    u_remi: np.ndarray,
    *,
    vent_s: float,
    intub_s: float,
    fluid_ml_hr: float,
    variability: bool,
    seed: int,
) -> np.ndarray:
    eng = SimulationEngine(
        patient,
        SimulationConfig(
            mode="awake",
            concomitant_opioids=True,
            dt=1.0,
            patient_variability=variability,
            rng_seed=seed,
            maintenance_fluid_ml_hr=fluid_ml_hr,
        ),
    )
    eng.start()
    eng.set_airway_mode("Mask")
    eng.set_fgf(6.0, 0.0)
    vt = min(0.6, 0.008 * patient.predicted_body_weight())
    vent_on = False
    intub_done = False
    out_map = np.empty(len(grid), dtype=float)
    out_map[0] = eng.state.map
    for i, dt in enumerate(np.diff(grid), start=1):
        now = float(grid[i - 1])
        if not vent_on and now >= vent_s:
            eng.set_airway_mode("ETT")
            eng.set_vent_settings(rr=12, vt=vt, peep=5.0, ie="1:2", mode="VCV")
            eng.set_vent_power(True)
            eng.set_fgf(1.0, 1.0)
            vent_on = True
        if not intub_done and now >= intub_s:
            eng.start_disturbance(INTUBATION_PROFILE)
            intub_done = True
        eng.infusion_rates["propofol"] = float(u_prop[i - 1])
        eng.infusion_rates["remi"] = float(u_remi[i - 1])
        step_headless(eng, float(dt))
        out_map[i] = eng.state.map
    return out_map


def _vitaldb_windows(seconds: np.ndarray, pct_vals: np.ndarray, incision_rel: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for label, lo, hi in (("1-2 min", 60.0, 120.0), ("2-5 min", 120.0, 300.0)):
        sel = (seconds >= lo) & (seconds < hi)
        if sel.any():
            out[label] = float(pct_vals[sel].mean())
    early = seconds < 600.0
    if early.any():
        out["lowest in 10 min"] = float(pct_vals[early].min())
    late = seconds >= max(300.0, incision_rel - 600.0)
    if late.any():
        out["10 min before incision"] = float(pct_vals[late].mean())
    return out


def _shard_batch_size(n_steps: int, n_reps: int, *, target_steps: int = 12_000, max_batch: int = 25) -> int:
    """Choose replicate shard size targeting ~12k simulation seconds per worker task."""
    if n_reps <= 1:
        return max(1, n_reps)
    return max(1, min(n_reps, max_batch, round(target_steps / max(1, n_steps))))


def _prepare_vitaldb_vpc_case(candidate: tuple[dict[str, Any], dict[str, str]]) -> dict[str, Any] | None:
    case, tracks = candidate
    load = functools.cache(numeric_track)
    try:
        prep = prepare_tiva_case(case, tracks, dt=1.0, induction_only=True, track_loader=load)
        onset = prep["onset"]
        incision = prep["incision"]
        times, cuff_map = prep["times"], prep["cuff_map"]
        baseline_map, baseline_hr = prep["baseline_map"], prep["baseline_hr"]
        patient = prep["patient"]
        grid = prep["grid"]
        u_prop, u_remi = prep["propofol_mg_s"], prep["remi_ug_s"]
        seconds = times - onset
        incision_rel = incision - onset
        used_mask = (seconds < 600.0) | (seconds >= max(300.0, incision_rel - 600.0))
        cid = int(case["caseid"])
        if not used_mask.any():
            return {"caseid": cid, "empty": True, "obs": {}, "typ": {}}
        used_times = times[used_mask]
        used_seconds = seconds[used_mask]
        stop_len = _trim_grid_len(grid, float(np.max(used_times)))
        sim_grid = grid[:stop_len]
        sim_prop = u_prop[:stop_len - 1]
        sim_remi = u_remi[:stop_len - 1]
        vt_default = min(0.6, 0.008 * patient.predicted_body_weight())
        vent_prof = induction_ventilation_profile(
            tracks, onset, incision,
            default_vt_l=vt_default, default_intubation_s=INTUBATION_S, grid=sim_grid, track_loader=load,
        )
        events = [(vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE))]
    except Excluded:
        return None

    obs_pct = 100.0 * (cuff_map[used_mask] / baseline_map - 1.0)
    obs_win = _vitaldb_windows(used_seconds, obs_pct, incision_rel)

    typ_map = run_hemodynamic_replay(
        case, patient, sim_grid, onset=onset, events=events,
        propofol_mg_s=sim_prop, remi_ug_s=sim_remi, vent_schedule=vent_prof,
        patient_variability=False, rng_seed=1,
    )[:, 0]
    typ_cuff = cuff_model(used_times, sim_grid, typ_map)
    typ_win = _vitaldb_windows(used_seconds, 100.0 * (typ_cuff / baseline_map - 1.0), incision_rel)

    return {
        "caseid": cid,
        "empty": False,
        "case": case,
        "onset": onset,
        "incision_rel": incision_rel,
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "used_times": used_times,
        "used_seconds": used_seconds,
        "used_mask": used_mask,
        "n_all_times": len(times),
        "sim_grid": sim_grid,
        "sim_prop": sim_prop,
        "sim_remi": sim_remi,
        "vent_prof": vent_prof,
        "obs": obs_win,
        "typ": typ_win,
    }


def _run_vitaldb_rep_shard(
    args: tuple[int, dict[str, Any], int, int],
) -> tuple[int, int, list[dict[str, float]]]:
    case_idx, prep, rep_start, rep_end = args
    cid = prep["caseid"]
    case = prep["case"]
    onset = prep["onset"]
    incision_rel = prep["incision_rel"]
    baseline_map = prep["baseline_map"]
    baseline_hr = prep["baseline_hr"]
    used_times = prep["used_times"]
    used_seconds = prep["used_seconds"]
    used_mask = prep["used_mask"]
    n_all_times = prep["n_all_times"]
    sim_grid = prep["sim_grid"]
    sim_prop = prep["sim_prop"]
    sim_remi = prep["sim_remi"]
    vent_prof = prep["vent_prof"]
    events = [(vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE))]

    rep_wins: list[dict[str, float]] = []
    for rep in range(rep_start, rep_end):
        pat_rep = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)
        rep_map = run_hemodynamic_replay(
            case, pat_rep, sim_grid, onset=onset, events=events,
            propofol_mg_s=sim_prop, remi_ug_s=sim_remi, vent_schedule=vent_prof,
            patient_variability=True, rng_seed=1000 * cid + rep + 1,
        )[:, 0]
        rep_cuff = _with_residual(
            cuff_model(used_times, sim_grid, rep_map),
            7919 * cid + rep,
            total_len=n_all_times,
            mask=used_mask,
        )
        rep_wins.append(_vitaldb_windows(used_seconds, 100.0 * (rep_cuff / baseline_map - 1.0), incision_rel))
    return case_idx, rep_start, rep_wins


def _eval_vitaldb_vpc_case(args: tuple[tuple[dict[str, Any], dict[str, str]], int]) -> dict[str, Any] | None:
    candidate, n_reps = args
    prep = _prepare_vitaldb_vpc_case(candidate)
    if prep is None:
        return None
    if prep["empty"]:
        return {"caseid": prep["caseid"], "obs": {}, "typ": {}, "reps": [{} for _ in range(n_reps)]}
    _, _, rep_wins = _run_vitaldb_rep_shard((0, prep, 0, n_reps))
    return {"caseid": prep["caseid"], "obs": prep["obs"], "typ": prep["typ"], "reps": rep_wins}


def _mover_wins(t_eval: np.ndarray, m_eval: np.ndarray, baseline_map: float) -> dict[str, float]:
    pct = 100.0 * (m_eval / baseline_map - 1.0)
    out: dict[str, float] = {}
    for label, lo, hi, inclusive_hi in (
        ("1-2 min", 60.0, 120.0, False),
        ("2-5 min", 120.0, 300.0, False),
        ("5-10 min", 300.0, 600.0, True),
    ):
        sel = (t_eval >= lo) & (t_eval <= hi if inclusive_hi else t_eval < hi)
        if sel.any():
            out[label] = float(pct[sel].mean())
    out["lowest in 10 min"] = float(pct.min())
    return out


def _prepare_mover_vpc_case(payload: dict[str, Any]) -> dict[str, Any] | None:
    row = payload["row"]
    meds = payload["meds"]
    bp_t = np.asarray(payload["bp_t"], dtype=float)
    bp_map = np.asarray(payload["bp_map"], dtype=float)
    is_aline = bool(payload["is_aline"])
    t_intub_s = float(payload["t_intub_s"])
    t_eval_end = float(payload["t_eval_end"])
    first_pressor_s = payload["first_pressor_s"]
    baseline_map = float(payload["baseline_map"])
    baseline_hr = float(payload["baseline_hr"])
    weight_kg = float(row["weight_kg"])

    parsed = parse_induction_meds(meds, weight_kg, t_eval_end)
    if parsed is None:
        return None
    med_boluses, prop_inf_ev, remi_inf_ev, _ = parsed

    eval_mask = (bp_t >= 60.0) & (bp_t <= t_eval_end)
    if first_pressor_s is not None:
        eval_mask &= bp_t <= float(first_pressor_s)
    if eval_mask.sum() < 1:
        return None

    t_start = -120.0
    t_stop = float(np.ceil(t_eval_end / 5.0) * 5.0 + 10.0)
    full_grid = np.arange(t_start, t_stop + 1.0, 1.0)
    u_prop_full, u_remi_full = build_tiva_pulse_rates(
        full_grid[:-1], med_boluses, prop_inf_ev, remi_inf_ev, t_start=t_start,
    )

    t_eval = bp_t[eval_mask]
    rec_map = bp_map[eval_mask]
    stop_len = _trim_grid_len(full_grid, float(np.max(t_eval)))
    grid = full_grid[:stop_len]
    u_prop = u_prop_full[:stop_len - 1]
    u_remi = u_remi_full[:stop_len - 1]

    obs_win = _mover_wins(t_eval, rec_map, baseline_map)
    pat0 = patient_from_mover(row, baseline_map=baseline_map, baseline_hr=baseline_hr, use_preop_labs=True)
    typ_map = _replay_induction_map(
        pat0, grid, u_prop, u_remi,
        vent_s=t_intub_s, intub_s=t_intub_s, fluid_ml_hr=150.0,
        variability=False, seed=1,
    )
    typ_win = _mover_wins(t_eval, sample_mover_bp(t_eval, grid, typ_map, is_aline=is_aline), baseline_map)

    return {
        "log_id": row["log_id"],
        "row": row,
        "is_aline": is_aline,
        "t_intub_s": t_intub_s,
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "t_eval": t_eval,
        "grid": grid,
        "u_prop": u_prop,
        "u_remi": u_remi,
        "obs": obs_win,
        "typ": typ_win,
    }


def _run_mover_rep_shard(
    args: tuple[int, dict[str, Any], int, int, bool],
) -> tuple[int, int, list[dict[str, float]], list[dict[str, float]]]:
    case_idx, prep, rep_start, rep_end, include_no_noise = args
    row = prep["row"]
    is_aline = prep["is_aline"]
    t_intub_s = prep["t_intub_s"]
    baseline_map = prep["baseline_map"]
    baseline_hr = prep["baseline_hr"]
    t_eval = prep["t_eval"]
    grid = prep["grid"]
    u_prop = prep["u_prop"]
    u_remi = prep["u_remi"]

    lid_hash = zlib.crc32(str(row["log_id"]).encode("utf-8")) % 100_000
    rep_wins: list[dict[str, float]] = []
    rep_wins_no_noise: list[dict[str, float]] = []
    for rep in range(rep_start, rep_end):
        pat_r = patient_from_mover(row, baseline_map=baseline_map, baseline_hr=baseline_hr, use_preop_labs=True)
        r_map = _replay_induction_map(
            pat_r, grid, u_prop, u_remi,
            vent_s=t_intub_s, intub_s=t_intub_s, fluid_ml_hr=150.0,
            variability=True, seed=1000 * lid_hash + rep + 1,
        )
        sampled = sample_mover_bp(t_eval, grid, r_map, is_aline=is_aline)
        rep_wins.append(_mover_wins(t_eval, _with_residual(sampled, 7919 * lid_hash + rep), baseline_map))
        if include_no_noise:
            rep_wins_no_noise.append(_mover_wins(t_eval, sampled, baseline_map))
    return case_idx, rep_start, rep_wins, rep_wins_no_noise


def _eval_mover_vpc_case(args: tuple[dict[str, Any], int, bool]) -> dict[str, Any] | None:
    payload, n_reps, include_no_noise = args
    prep = _prepare_mover_vpc_case(payload)
    if prep is None:
        return None
    _, _, rep_wins, rep_wins_no_noise = _run_mover_rep_shard((0, prep, 0, n_reps, include_no_noise))
    out: dict[str, Any] = {"log_id": prep["log_id"], "obs": prep["obs"], "typ": prep["typ"], "reps": rep_wins}
    if include_no_noise:
        out["reps_no_noise"] = rep_wins_no_noise
    return out


def _summarize_vpc(
    rows: list[dict[str, Any]],
    windows: tuple[str, ...],
    *,
    reps_key: str = "reps",
) -> dict[str, Any]:
    out: dict[str, Any] = {"n_patients": len(rows), "windows": {}}
    for w in windows:
        obs_vals = np.array([r["obs"][w] for r in rows if w in r["obs"]], dtype=float)
        typ_vals = np.array([r["typ"][w] for r in rows if w in r["typ"]], dtype=float)
        iiv_pool = np.array([rep[w] for r in rows for rep in r[reps_key] if w in rep], dtype=float)
        if not len(obs_vals):
            continue
        # Patient-level empirical coverage inside each patient's simulated IIV 5-95% and 25-75% range
        in_90 = 0
        in_50 = 0
        n_cov = 0
        for r in rows:
            if w not in r["obs"]:
                continue
            r_vals = np.array([rep[w] for rep in r[reps_key] if w in rep], dtype=float)
            if len(r_vals) < 5:
                continue
            n_cov += 1
            o = r["obs"][w]
            if np.percentile(r_vals, 5) <= o <= np.percentile(r_vals, 95):
                in_90 += 1
            if np.percentile(r_vals, 25) <= o <= np.percentile(r_vals, 75):
                in_50 += 1

        def _pcts(arr: np.ndarray) -> dict[str, float]:
            q = np.percentile(arr, [5, 25, 50, 75, 95])
            return {
                "p05": float(q[0]),
                "p25": float(q[1]),
                "p50": float(q[2]),
                "p75": float(q[3]),
                "p95": float(q[4]),
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr, ddof=1)),
            }

        out["windows"][w] = {
            "n": len(obs_vals),
            "observed": _pcts(obs_vals),
            "typical": _pcts(typ_vals),
            "iiv_pooled": _pcts(iiv_pool),
            "patient_50pi_coverage_pct": float(100.0 * in_50 / n_cov) if n_cov else float("nan"),
            "patient_90pi_coverage_pct": float(100.0 * in_90 / n_cov) if n_cov else float("nan"),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vitaldb-reps", type=int, default=10)
    parser.add_argument("--mover-reps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--cohort", choices=("both", "vitaldb", "mover"), default="both")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--residual-sd", type=float, default=0.0, help="Per-reading residual error SD (mmHg)")
    parser.add_argument(
        "--mover-no-noise-output",
        type=Path,
        default=None,
        help="Optional path to also write the zero-residual MOVER summary from the same simulated trajectories",
    )
    args = parser.parse_args()

    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    result["generated"] = datetime.now(UTC).strftime("%Y-%m-%d")
    result["residual_sd"] = args.residual_sd

    if args.cohort in ("both", "vitaldb"):
        result["vitaldb_reps"] = args.vitaldb_reps
        v_cands = [
            (case, tracks)
            for case, tracks in domain_cases(REQUIRED, open_supine_only=False, cache=VITALDB_CACHE)
            if eligible(case, tracks)
        ]
        v_cands.sort(key=lambda ct: float(ct[0]["opstart"]) - float(ct[0]["anestart"]), reverse=True)
        with ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            initializer=_set_residual_sd,
            initargs=(args.residual_sd,),
        ) as pool:
            v_prepped = [p for p in pool.map(_prepare_vitaldb_vpc_case, v_cands, chunksize=4) if p is not None]
            v_rows: list[dict[str, Any]] = [
                {
                    "caseid": p["caseid"],
                    "obs": p["obs"],
                    "typ": p["typ"],
                    "reps": [{} for _ in range(args.vitaldb_reps)],
                }
                for p in v_prepped
            ]
            shards: list[tuple[int, int, dict[str, Any], int, int]] = []
            for case_idx, p in enumerate(v_prepped):
                if p["empty"]:
                    continue
                n_steps = len(p["sim_grid"])
                batch = _shard_batch_size(n_steps, args.vitaldb_reps)
                for rep_start in range(0, args.vitaldb_reps, batch):
                    rep_end = min(args.vitaldb_reps, rep_start + batch)
                    shards.append((n_steps * (rep_end - rep_start), case_idx, p, rep_start, rep_end))
            shards.sort(key=lambda item: item[0], reverse=True)
            shard_args = [(case_idx, p, rep_start, rep_end) for _, case_idx, p, rep_start, rep_end in shards]
            for case_idx, rep_start, rep_wins in pool.map(_run_vitaldb_rep_shard, shard_args, chunksize=1):
                v_rows[case_idx]["reps"][rep_start : rep_start + len(rep_wins)] = rep_wins
        result["vitaldb_tiva"] = _summarize_vpc(
            v_rows, ("1-2 min", "2-5 min", "lowest in 10 min", "10 min before incision"),
        )

    if args.cohort in ("both", "mover"):
        result["mover_reps"] = args.mover_reps
        m_tasks, _, _, _ = collect_induction_tasks(
            mover_dir=DEFAULT_MOVER_DIR,
            cache_dir=MOVER_CACHE_DIR,
            tiva_cases=0,
            include_sevo_aline=False,
            arms=("tiva",),
            load_vent=False,
        )
        include_no_noise = args.mover_no_noise_output is not None
        with ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            initializer=_set_residual_sd,
            initargs=(args.residual_sd,),
        ) as pool:
            m_prepped = [p for p in pool.map(_prepare_mover_vpc_case, m_tasks, chunksize=2) if p is not None]
            m_rows: list[dict[str, Any]] = [
                {
                    "log_id": p["log_id"],
                    "obs": p["obs"],
                    "typ": p["typ"],
                    "reps": [{} for _ in range(args.mover_reps)],
                    **({"reps_no_noise": [{} for _ in range(args.mover_reps)]} if include_no_noise else {}),
                }
                for p in m_prepped
            ]
            m_shards: list[tuple[int, int, dict[str, Any], int, int, bool]] = []
            for case_idx, p in enumerate(m_prepped):
                n_steps = len(p["grid"])
                batch = _shard_batch_size(n_steps, args.mover_reps)
                for rep_start in range(0, args.mover_reps, batch):
                    rep_end = min(args.mover_reps, rep_start + batch)
                    m_shards.append((n_steps * (rep_end - rep_start), case_idx, p, rep_start, rep_end, include_no_noise))
            m_shards.sort(key=lambda item: item[0], reverse=True)
            m_shard_args = [
                (case_idx, p, rep_start, rep_end, inc_nn)
                for _, case_idx, p, rep_start, rep_end, inc_nn in m_shards
            ]
            for case_idx, rep_start, rep_wins, rep_wins_nn in pool.map(_run_mover_rep_shard, m_shard_args, chunksize=1):
                m_rows[case_idx]["reps"][rep_start : rep_start + len(rep_wins)] = rep_wins
                if include_no_noise:
                    m_rows[case_idx]["reps_no_noise"][rep_start : rep_start + len(rep_wins_nn)] = rep_wins_nn
        mover_windows = ("1-2 min", "2-5 min", "5-10 min", "lowest in 10 min")
        result["mover_tiva"] = _summarize_vpc(m_rows, mover_windows)
        if args.mover_no_noise_output is not None:
            nn_path: Path = args.mover_no_noise_output
            nn_path.parent.mkdir(parents=True, exist_ok=True)
            nn_result: dict[str, Any] = json.loads(nn_path.read_text(encoding="utf-8")) if nn_path.exists() else {}
            nn_result["generated"] = result["generated"]
            nn_result["residual_sd"] = 0.0
            nn_result["mover_reps"] = args.mover_reps
            nn_result["mover_tiva"] = _summarize_vpc(m_rows, mover_windows, reps_key="reps_no_noise")
            nn_path.write_text(json.dumps(nn_result, indent=2), encoding="utf-8")
            print(f"Wrote {nn_path}")

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for cohort_name in ("vitaldb_tiva", "mover_tiva"):
        if cohort_name not in result:
            continue
        c = result[cohort_name]
        print(f"\n=== {cohort_name} (n={c['n_patients']}) ===")
        for w, s in c["windows"].items():
            o, t, v = s["observed"], s["typical"], s["iiv_pooled"]
            print(
                f"  {w:22s} (n={s['n']:3d}): "
                f"Obs p50={o['p50']:+.1f}% [p05..p95={o['p05']:+.1f}..{o['p95']:+.1f}, SD={o['sd']:.1f}] | "
                f"Typ SD={t['sd']:.1f} | "
                f"IIV p50={v['p50']:+.1f}% [p05..p95={v['p05']:+.1f}..{v['p95']:+.1f}, SD={v['sd']:.1f}] | "
                f"Cov50={s['patient_50pi_coverage_pct']:.1f}% Cov90={s['patient_90pi_coverage_pct']:.1f}%"
            )


if __name__ == "__main__":
    main()
