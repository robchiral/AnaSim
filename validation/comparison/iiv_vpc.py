"""Monte Carlo Inter-Patient Variability (IIV) Visual Predictive Check (VPC) on VitalDB and MOVER TIVA.

Compares observed population percentiles (5th, 25th, 50th, 75th, 95th) and inter-patient SD
of induction MAP change (%) against AnaSim population-typical (eta=0) and Monte Carlo IIV
(``patient_variability=True``) predictions across VitalDB TIVA and MOVER TIVA.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import sys
import zlib
from collections.abc import Sequence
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
from validation.calibration.target_suite import (  # noqa: E402
    cohort_caseids_sha256,
    compute_source_fingerprint,
)
from validation.mover.mover_data import CACHE_DIR as MOVER_CACHE_DIR  # noqa: E402
from validation.mover.mover_data import (  # noqa: E402
    DEFAULT_MOVER_DIR,
    build_induction_vent_schedule,
    patient_from_mover,
)
from validation.mover.mover_induction import (  # noqa: E402
    _piecewise_rate,
    apply_induction_vent_step,
    collect_induction_tasks,
    parse_induction_meds,
    sample_mover_bp,
)
from validation.stats import compute_phase8_execution_fingerprint, write_json_atomic  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE as VITALDB_CACHE,
)
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    DEFAULT_WORKERS,
    Excluded,
    domain_cases,
    numeric_track,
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
VITALDB_VPC_WINDOWS: tuple[str, ...] = ("1-2 min", "2-5 min", "lowest in 10 min", "10 min before incision")
MOVER_VPC_WINDOWS: tuple[str, ...] = ("1-2 min", "2-5 min", "5-10 min", "lowest in 10 min")
SHARD_FORMAT_VERSION = "raw_readings_v1"
MOVER_PROTOCOL = "full_recorded_inputs"

# Reading-level residual error (mmHg) added to each simulated reading in IIV replicates. Zero reproduces the IIV-only intervals.
RESIDUAL_SD = 0.0

_SEED_TAG_VITALDB_SIM = 1
_SEED_TAG_VITALDB_RES = 2
_SEED_TAG_MOVER_SIM = 3
_SEED_TAG_MOVER_RES = 4


def _derive_seed(tag: int, case_key: int, rep: int) -> int:
    """Derive a collision-free deterministic non-negative int seed independent of worker sharding."""
    return int(np.random.SeedSequence([tag, case_key, rep]).generate_state(1, dtype=np.uint64)[0])


def _set_residual_sd(sd: float) -> None:
    global RESIDUAL_SD
    RESIDUAL_SD = sd


def _require_int(val: Any, context: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{context} must be an integer, got {val!r}")
    return int(val)


def _require_finite_float(val: Any, context: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{context} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{context} must be finite, got {val!r}")
    return out


def _with_residual(
    values: np.ndarray,
    seed: int,
    *,
    residual_sd: float | None = None,
    total_len: int | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    sd = RESIDUAL_SD if residual_sd is None else float(residual_sd)
    if sd <= 0.0:
        return values
    n_draws = len(values) if total_len is None else total_len
    noise = np.random.default_rng(seed).normal(0.0, sd, n_draws)
    if mask is not None:
        noise = noise[mask]
    return values + noise


def _trim_grid_len(grid: np.ndarray, last_time: float) -> int:
    """Shortest prefix length of ``grid`` covering ``last_time`` for backward-window interpolation."""
    return min(len(grid), int(np.searchsorted(grid, last_time, side="left")) + 1)


def _replay_mover_induction(
    patient: Patient,
    grid: np.ndarray,
    med_boluses: Sequence[tuple[float, str, float]],
    prop_rate: np.ndarray,
    remi_rate: np.ndarray,
    vent_sched: dict[str, np.ndarray],
    *,
    t_intub_s: float,
    has_opioid: bool,
    variability: bool,
    seed: int,
    stop_at_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run full recorded-input MOVER TIVA induction replay matching ``mover_induction._simulate_case``."""
    eng = SimulationEngine(
        patient,
        SimulationConfig(
            mode="awake",
            concomitant_opioids=has_opioid,
            patient_variability=variability,
            rng_seed=seed,
            maintenance_fluid_ml_hr=150.0,
        ),
    )
    eng.start()
    eng.set_airway_mode("Mask")
    eng.set_fgf(6.0, 0.0)

    ordered_boluses = sorted(med_boluses, key=lambda x: x[0])
    bolus_idx = 0
    n_boluses = len(ordered_boluses)
    v_state: dict[str, Any] = {
        "intubated": False,
        "bag_key": (False, 0.0, 0.0),
        "vent_key": None,
        "fgf_key": None,
    }
    m_arr = np.empty(len(grid), dtype=float)
    h_arr = np.empty(len(grid), dtype=float)
    m_arr[0] = eng.state.map
    h_arr[0] = eng.state.hr

    for i, dt in enumerate(np.diff(grid), start=1):
        now = float(grid[i - 1])
        while bolus_idx < n_boluses and ordered_boluses[bolus_idx][0] <= now:
            _, generic_name, dose = ordered_boluses[bolus_idx]
            bolus_idx += 1
            eng.give_drug_bolus(generic_name, dose)
        apply_induction_vent_step(eng, vent_sched, i - 1, now, t_intub_s, v_state)
        eng.infusion_rates["propofol"] = float(prop_rate[i - 1])
        eng.infusion_rates["remi"] = float(remi_rate[i - 1])
        step_headless(eng, float(dt))
        m_arr[i] = eng.state.map
        h_arr[i] = eng.state.hr
        if stop_at_s is not None and grid[i] >= stop_at_s:
            m_arr[i + 1 :] = m_arr[i]
            h_arr[i + 1 :] = h_arr[i]
            break
    return m_arr, h_arr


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


def _screen_vitaldb_vpc_case(candidate: tuple[dict[str, Any], dict[str, str]]) -> dict[str, Any] | None:
    """Screen one VitalDB TIVA candidate and compute exact simulation step count without simulating."""
    case, tracks = candidate
    load = functools.cache(numeric_track)
    try:
        prep = prepare_tiva_case(case, tracks, dt=1.0, induction_only=True, track_loader=load)
        onset = prep["onset"]
        incision = prep["incision"]
        times, cuff_map = prep["times"], prep["cuff_map"]
        baseline_map = prep["baseline_map"]
        grid = prep["grid"]
        seconds = times - onset
        incision_rel = incision - onset
        used_mask = (seconds < 600.0) | (seconds >= max(300.0, incision_rel - 600.0))
        cid = int(case["caseid"])
        if not used_mask.any():
            return {"caseid": cid, "empty": True, "n_steps": 0, "obs_windows": []}
        used_times = times[used_mask]
        used_seconds = seconds[used_mask]
        stop_len = _trim_grid_len(grid, float(np.max(used_times)))
        obs_pct = 100.0 * (cuff_map[used_mask] / baseline_map - 1.0)
        obs_win = _vitaldb_windows(used_seconds, obs_pct, incision_rel)
        return {
            "caseid": cid,
            "empty": False,
            "n_steps": int(stop_len),
            "obs_windows": sorted(obs_win.keys()),
        }
    except Excluded:
        return None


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
            return {
                "caseid": cid,
                "empty": True,
                "used_seconds": np.array([], dtype=float),
                "used_mask": used_mask,
                "n_all_times": len(times),
                "incision_rel": float(incision_rel),
                "baseline_map": float(baseline_map),
                "obs": {},
                "typ": {},
            }
        used_times = times[used_mask]
        used_seconds = seconds[used_mask]
        stop_len = _trim_grid_len(grid, float(np.max(used_times)))
        sim_grid = grid[:stop_len]
        sim_prop = u_prop[: stop_len - 1]
        sim_remi = u_remi[: stop_len - 1]
        vt_default = min(0.6, 0.008 * patient.predicted_body_weight())
        vent_prof = induction_ventilation_profile(
            tracks,
            onset,
            incision,
            default_vt_l=vt_default,
            default_intubation_s=INTUBATION_S,
            grid=sim_grid,
            track_loader=load,
        )
        events = [(vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE))]
    except Excluded:
        return None

    obs_pct = 100.0 * (cuff_map[used_mask] / baseline_map - 1.0)
    obs_win = _vitaldb_windows(used_seconds, obs_pct, incision_rel)

    typ_map = run_hemodynamic_replay(
        case,
        patient,
        sim_grid,
        onset=onset,
        events=events,
        propofol_mg_s=sim_prop,
        remi_ug_s=sim_remi,
        vent_schedule=vent_prof,
        patient_variability=False,
        rng_seed=1,
    )[:, 0]
    typ_cuff = cuff_model(used_times, sim_grid, typ_map)
    typ_win = _vitaldb_windows(used_seconds, 100.0 * (typ_cuff / baseline_map - 1.0), incision_rel)

    return {
        "caseid": cid,
        "empty": False,
        "case": case,
        "patient": patient,
        "onset": onset,
        "incision_rel": float(incision_rel),
        "baseline_map": float(baseline_map),
        "baseline_hr": float(baseline_hr),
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
) -> tuple[int, int, list[list[float]]]:
    """Run IIV replicate simulations for one VitalDB case slice and return pre-noise cuff readings."""
    case_idx, prep, rep_start, rep_end = args
    cid = prep["caseid"]
    case = prep["case"]
    patient = prep["patient"]
    onset = prep["onset"]
    used_times = prep["used_times"]
    sim_grid = prep["sim_grid"]
    sim_prop = prep["sim_prop"]
    sim_remi = prep["sim_remi"]
    vent_prof = prep["vent_prof"]
    events = [(vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE))]

    rep_readings: list[list[float]] = []
    for rep in range(rep_start, rep_end):
        # SimulationEngine.__init__ shallow-copies patient before setting patient.variability.
        rep_map = run_hemodynamic_replay(
            case,
            patient,
            sim_grid,
            onset=onset,
            events=events,
            propofol_mg_s=sim_prop,
            remi_ug_s=sim_remi,
            vent_schedule=vent_prof,
            patient_variability=True,
            rng_seed=_derive_seed(_SEED_TAG_VITALDB_SIM, cid, rep),
        )[:, 0]
        rep_readings.append(cuff_model(used_times, sim_grid, rep_map).tolist())
    return case_idx, rep_start, rep_readings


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


def _screen_mover_vpc_case(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Screen one MOVER TIVA payload and compute observed windows without running AnaSim."""
    row = payload["row"]
    bp_t = np.asarray(payload["bp_t"], dtype=float)
    bp_map = np.asarray(payload["bp_map"], dtype=float)
    t_eval_end = float(payload["t_eval_end"])
    first_pressor_s = payload["first_pressor_s"]
    baseline_map = float(payload["baseline_map"])
    weight_kg = float(row["weight_kg"])

    if parse_induction_meds(payload["meds"], weight_kg, t_eval_end) is None:
        return None
    eval_mask = (bp_t >= 60.0) & (bp_t <= t_eval_end)
    if first_pressor_s is not None:
        eval_mask &= bp_t <= float(first_pressor_s)
    if eval_mask.sum() < 1:
        return None
    t_eval = bp_t[eval_mask]
    rec_map = bp_map[eval_mask]
    obs_win = _mover_wins(t_eval, rec_map, baseline_map)
    return {
        "log_id": str(row["log_id"]),
        "obs_windows": sorted(obs_win.keys()),
    }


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
    med_boluses, prop_inf_ev, remi_inf_ev, earliest_s = parsed

    eval_mask = (bp_t >= 60.0) & (bp_t <= t_eval_end)
    if first_pressor_s is not None:
        eval_mask &= bp_t <= float(first_pressor_s)
    if eval_mask.sum() < 1:
        return None

    t_eval = bp_t[eval_mask]
    rec_map = bp_map[eval_mask]

    earliest_s = max(-3600.0, float(np.floor(earliest_s / 5.0) * 5.0))
    t_stop = float(np.ceil(t_eval_end / 5.0) * 5.0 + 10.0)
    pre_grid = np.arange(earliest_s, -60.0, 5.0) if earliest_s < -60.0 else np.array([], dtype=float)
    ind_grid = np.arange(-60.0, t_stop + 1.0, 1.0)
    full_grid = np.concatenate([pre_grid, ind_grid]) if len(pre_grid) else ind_grid
    stop_len = _trim_grid_len(full_grid, float(np.max(t_eval)))
    grid = full_grid[:stop_len]

    prop_rate = _piecewise_rate(prop_inf_ev, grid)
    remi_rate = _piecewise_rate(remi_inf_ev, grid)
    has_opioid = (
        any(d in ("Fentanyl", "Remifentanil", "Hydromorphone", "Morphine") for _, d, _ in med_boluses)
        or bool(remi_inf_ev)
    )
    t_pre_bp_s = float(payload.get("t_pre_bp_s", -60.0))
    default_vt = min(
        0.6,
        0.008 * patient_from_mover(row, baseline_map=baseline_map, baseline_hr=baseline_hr, use_preop_labs=False).predicted_body_weight(),
    )
    vent_sched = build_induction_vent_schedule(payload.get("vent"), grid, t_intub_s, default_vt_l=default_vt)
    med_boluses_sorted = sorted(med_boluses, key=lambda x: x[0])

    # Anchor pre-induction baseline once on the typical patient when holding-area premedication precedes t_pre_bp_s.
    b_map_use, b_hr_use = baseline_map, baseline_hr
    if any(t_b < t_pre_bp_s for t_b, _, _ in med_boluses_sorted):
        pat_pre = patient_from_mover(row, baseline_map=baseline_map, baseline_hr=baseline_hr, use_preop_labs=True)
        pre_m, pre_h = _replay_mover_induction(
            pat_pre,
            grid,
            med_boluses_sorted,
            prop_rate,
            remi_rate,
            vent_sched,
            t_intub_s=t_intub_s,
            has_opioid=has_opioid,
            variability=False,
            seed=1,
            stop_at_s=t_pre_bp_s,
        )
        m_at_pre = float(np.interp(t_pre_bp_s, grid, pre_m))
        h_at_pre = float(np.interp(t_pre_bp_s, grid, pre_h))
        if abs(baseline_map - m_at_pre) > 1.0 or abs(baseline_hr - h_at_pre) > 1.0:
            b_map_use = float(np.clip(baseline_map + (baseline_map - m_at_pre) * 1.10, 55.0, 175.0))
            b_hr_use = float(np.clip(baseline_hr + (baseline_hr - h_at_pre) * 1.05, 40.0, 145.0))

    obs_win = _mover_wins(t_eval, rec_map, baseline_map)
    pat0 = patient_from_mover(row, baseline_map=b_map_use, baseline_hr=b_hr_use, use_preop_labs=True)
    typ_map, _ = _replay_mover_induction(
        pat0,
        grid,
        med_boluses_sorted,
        prop_rate,
        remi_rate,
        vent_sched,
        t_intub_s=t_intub_s,
        has_opioid=has_opioid,
        variability=False,
        seed=1,
    )
    typ_win = _mover_wins(t_eval, sample_mover_bp(t_eval, grid, typ_map, is_aline=is_aline), baseline_map)

    return {
        "log_id": str(row["log_id"]),
        "row": row,
        "patient": pat0,
        "is_aline": is_aline,
        "t_intub_s": t_intub_s,
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "b_map_use": b_map_use,
        "b_hr_use": b_hr_use,
        "t_eval": t_eval,
        "grid": grid,
        "med_boluses": med_boluses_sorted,
        "prop_rate": prop_rate,
        "remi_rate": remi_rate,
        "vent_sched": vent_sched,
        "has_opioid": has_opioid,
        "obs": obs_win,
        "typ": typ_win,
    }


def _run_mover_rep_shard(
    args: tuple[int, dict[str, Any], int, int],
) -> tuple[int, int, list[list[float]]]:
    """Run IIV replicate simulations for one MOVER case slice and return pre-noise sampled readings."""
    case_idx, prep, rep_start, rep_end = args
    log_id = str(prep["log_id"])
    patient = prep["patient"]
    is_aline = prep["is_aline"]
    t_intub_s = prep["t_intub_s"]
    t_eval = prep["t_eval"]
    grid = prep["grid"]
    med_boluses = prep["med_boluses"]
    prop_rate = prep["prop_rate"]
    remi_rate = prep["remi_rate"]
    vent_sched = prep["vent_sched"]
    has_opioid = prep["has_opioid"]

    lid_crc = zlib.crc32(log_id.encode("utf-8")) & 0xFFFFFFFF
    rep_readings: list[list[float]] = []
    for rep in range(rep_start, rep_end):
        # SimulationEngine.__init__ shallow-copies patient before setting patient.variability.
        r_map, _ = _replay_mover_induction(
            patient,
            grid,
            med_boluses,
            prop_rate,
            remi_rate,
            vent_sched,
            t_intub_s=t_intub_s,
            has_opioid=has_opioid,
            variability=True,
            seed=_derive_seed(_SEED_TAG_MOVER_SIM, lid_crc, rep),
        )
        rep_readings.append(sample_mover_bp(t_eval, grid, r_map, is_aline=is_aline).tolist())
    return case_idx, rep_start, rep_readings


def _validate_window_dict(
    obj: Any,
    valid_windows: set[str],
    *,
    context: str,
    expected_keys: set[str] | None = None,
) -> dict[str, float]:
    if not isinstance(obj, dict):
        raise ValueError(f"{context} must be a dict, got {type(obj).__name__}")
    keys = set(obj.keys())
    unknown = keys - valid_windows
    if unknown:
        raise ValueError(f"{context} has unknown window key(s): {sorted(unknown)}")
    if expected_keys is not None and keys != expected_keys:
        raise ValueError(
            f"{context} window keys {sorted(keys)} != expected {sorted(expected_keys)}"
        )
    return {k: _require_finite_float(v, f"{context}[{k!r}]") for k, v in obj.items()}


def _vitaldb_row_windows_from_readings(
    raw_row: dict[str, Any],
    *,
    residual_sd: float,
    expected_reps: int,
) -> dict[str, Any]:
    """Validate a raw VitalDB reading row and derive per-replicate window summaries with residual noise."""
    if not isinstance(raw_row, dict):
        raise ValueError(f"VitalDB shard row must be a dict, got {type(raw_row).__name__}")
    cid = _require_int(raw_row.get("caseid"), "VitalDB row caseid")
    empty = raw_row.get("empty")
    if not isinstance(empty, bool):
        raise ValueError(f"VitalDB caseid={cid} empty flag must be bool, got {empty!r}")
    valid_win = set(VITALDB_VPC_WINDOWS)
    obs = _validate_window_dict(raw_row.get("obs"), valid_win, context=f"VitalDB caseid={cid} obs")
    typ = _validate_window_dict(
        raw_row.get("typ"), valid_win, context=f"VitalDB caseid={cid} typ", expected_keys=set(obs.keys())
    )
    rep_readings = raw_row.get("rep_readings")
    if not isinstance(rep_readings, list):
        raise ValueError(f"VitalDB caseid={cid} rep_readings must be a list")

    if empty:
        if obs or typ:
            raise ValueError(f"VitalDB caseid={cid} marked empty=True but has non-empty obs/typ")
        used_seconds_raw = raw_row.get("used_seconds", [])
        if not isinstance(used_seconds_raw, list) or len(used_seconds_raw) != 0:
            raise ValueError(f"VitalDB caseid={cid} empty=True must have empty used_seconds")
        if len(rep_readings) != 0:
            raise ValueError(f"VitalDB caseid={cid} empty=True must have empty rep_readings, got {len(rep_readings)}")
        return {"caseid": cid, "obs": {}, "typ": {}, "reps": []}

    if not obs:
        raise ValueError(f"VitalDB caseid={cid} empty=False has empty obs windows")
    used_seconds_raw = raw_row.get("used_seconds")
    if not isinstance(used_seconds_raw, list) or len(used_seconds_raw) == 0:
        raise ValueError(f"VitalDB caseid={cid} non-empty row must have non-empty used_seconds list")
    used_seconds = np.array(
        [_require_finite_float(v, f"VitalDB caseid={cid} used_seconds[{i}]") for i, v in enumerate(used_seconds_raw)],
        dtype=float,
    )
    used_mask_raw = raw_row.get("used_mask")
    n_all_times = _require_int(raw_row.get("n_all_times"), f"VitalDB caseid={cid} n_all_times")
    if not isinstance(used_mask_raw, list) or len(used_mask_raw) != n_all_times:
        raise ValueError(
            f"VitalDB caseid={cid} used_mask length {len(used_mask_raw) if isinstance(used_mask_raw, list) else None} "
            f"!= n_all_times={n_all_times}"
        )
    if not all(isinstance(b, bool) for b in used_mask_raw):
        raise ValueError(f"VitalDB caseid={cid} used_mask must contain booleans")
    used_mask = np.array(used_mask_raw, dtype=bool)
    if int(used_mask.sum()) != len(used_seconds):
        raise ValueError(
            f"VitalDB caseid={cid} sum(used_mask)={int(used_mask.sum())} != len(used_seconds)={len(used_seconds)}"
        )
    incision_rel = _require_finite_float(raw_row.get("incision_rel"), f"VitalDB caseid={cid} incision_rel")
    baseline_map = _require_finite_float(raw_row.get("baseline_map"), f"VitalDB caseid={cid} baseline_map")
    if baseline_map <= 0.0:
        raise ValueError(f"VitalDB caseid={cid} baseline_map must be > 0, got {baseline_map}")

    if len(rep_readings) != expected_reps:
        raise ValueError(
            f"VitalDB caseid={cid} has {len(rep_readings)} replicates != expected {expected_reps}"
        )

    obs_keys = set(obs.keys())
    rep_wins: list[dict[str, float]] = []
    for rep, readings in enumerate(rep_readings):
        if not isinstance(readings, list) or len(readings) != len(used_seconds):
            raise ValueError(
                f"VitalDB caseid={cid} rep {rep} reading count "
                f"{len(readings) if isinstance(readings, list) else None} != len(used_seconds)={len(used_seconds)}"
            )
        readings_arr = np.array(
            [
                _require_finite_float(v, f"VitalDB caseid={cid} rep {rep} reading[{j}]")
                for j, v in enumerate(readings)
            ],
            dtype=float,
        )
        rep_cuff = _with_residual(
            readings_arr,
            _derive_seed(_SEED_TAG_VITALDB_RES, cid, rep),
            residual_sd=residual_sd,
            total_len=n_all_times,
            mask=used_mask,
        )
        win = _vitaldb_windows(used_seconds, 100.0 * (rep_cuff / baseline_map - 1.0), incision_rel)
        rep_wins.append(
            _validate_window_dict(
                win, valid_win, context=f"VitalDB caseid={cid} rep {rep}", expected_keys=obs_keys
            )
        )
    return {"caseid": cid, "obs": obs, "typ": typ, "reps": rep_wins}


def _mover_row_windows_from_readings(
    raw_row: dict[str, Any],
    *,
    residual_sd: float,
    expected_reps: int,
    include_no_noise: bool,
) -> dict[str, Any]:
    """Validate a raw MOVER reading row and derive noisy (and optional zero-noise) window summaries."""
    if not isinstance(raw_row, dict):
        raise ValueError(f"MOVER shard row must be a dict, got {type(raw_row).__name__}")
    lid = raw_row.get("log_id")
    if not isinstance(lid, str) or not lid:
        raise ValueError(f"MOVER row log_id must be a non-empty string, got {lid!r}")
    valid_win = set(MOVER_VPC_WINDOWS)
    obs = _validate_window_dict(raw_row.get("obs"), valid_win, context=f"MOVER log_id={lid!r} obs")
    if not obs:
        raise ValueError(f"MOVER log_id={lid!r} has empty obs windows")
    obs_keys = set(obs.keys())
    typ = _validate_window_dict(
        raw_row.get("typ"), valid_win, context=f"MOVER log_id={lid!r} typ", expected_keys=obs_keys
    )
    t_eval_raw = raw_row.get("t_eval")
    if not isinstance(t_eval_raw, list) or len(t_eval_raw) == 0:
        raise ValueError(f"MOVER log_id={lid!r} must have non-empty t_eval list")
    t_eval = np.array(
        [_require_finite_float(v, f"MOVER log_id={lid!r} t_eval[{i}]") for i, v in enumerate(t_eval_raw)],
        dtype=float,
    )
    baseline_map = _require_finite_float(raw_row.get("baseline_map"), f"MOVER log_id={lid!r} baseline_map")
    if baseline_map <= 0.0:
        raise ValueError(f"MOVER log_id={lid!r} baseline_map must be > 0, got {baseline_map}")

    rep_readings = raw_row.get("rep_readings")
    if not isinstance(rep_readings, list) or len(rep_readings) != expected_reps:
        raise ValueError(
            f"MOVER log_id={lid!r} has {len(rep_readings) if isinstance(rep_readings, list) else None} "
            f"replicates != expected {expected_reps}"
        )

    lid_crc = zlib.crc32(lid.encode("utf-8")) & 0xFFFFFFFF
    rep_wins: list[dict[str, float]] = []
    rep_wins_nn: list[dict[str, float]] = []
    for rep, readings in enumerate(rep_readings):
        if not isinstance(readings, list) or len(readings) != len(t_eval):
            raise ValueError(
                f"MOVER log_id={lid!r} rep {rep} reading count "
                f"{len(readings) if isinstance(readings, list) else None} != len(t_eval)={len(t_eval)}"
            )
        readings_arr = np.array(
            [
                _require_finite_float(v, f"MOVER log_id={lid!r} rep {rep} reading[{j}]")
                for j, v in enumerate(readings)
            ],
            dtype=float,
        )
        noisy = _with_residual(
            readings_arr,
            _derive_seed(_SEED_TAG_MOVER_RES, lid_crc, rep),
            residual_sd=residual_sd,
        )
        win = _mover_wins(t_eval, noisy, baseline_map)
        rep_wins.append(
            _validate_window_dict(
                win, valid_win, context=f"MOVER log_id={lid!r} rep {rep}", expected_keys=obs_keys
            )
        )
        if include_no_noise:
            win_nn = _mover_wins(t_eval, readings_arr, baseline_map)
            rep_wins_nn.append(
                _validate_window_dict(
                    win_nn, valid_win, context=f"MOVER log_id={lid!r} no-noise rep {rep}", expected_keys=obs_keys
                )
            )
    out: dict[str, Any] = {"log_id": lid, "obs": obs, "typ": typ, "reps": rep_wins}
    if include_no_noise:
        out["reps_no_noise"] = rep_wins_nn
    return out


def _eval_mover_vpc_case(args: tuple[dict[str, Any], int, bool]) -> dict[str, Any] | None:
    payload, n_reps, include_no_noise = args
    prep = _prepare_mover_vpc_case(payload)
    if prep is None:
        return None
    _, _, rep_readings = _run_mover_rep_shard((0, prep, 0, n_reps))
    raw_row = {
        "log_id": prep["log_id"],
        "obs": prep["obs"],
        "typ": prep["typ"],
        "t_eval": prep["t_eval"].tolist(),
        "baseline_map": float(prep["baseline_map"]),
        "rep_readings": rep_readings,
    }
    return _mover_row_windows_from_readings(
        raw_row,
        residual_sd=RESIDUAL_SD,
        expected_reps=n_reps,
        include_no_noise=include_no_noise,
    )


def _summarize_vpc(
    rows: list[dict[str, Any]],
    windows: tuple[str, ...],
    *,
    reps_key: str = "reps",
    expected_reps: int | None = None,
) -> dict[str, Any]:
    if expected_reps is not None and (_require_int(expected_reps, "expected_reps") < 1):
        raise ValueError(f"expected_reps must be >= 1, got {expected_reps!r}")
    valid_windows = set(windows)

    validated_rows: list[tuple[dict[str, float], dict[str, float], list[dict[str, float]]]] = []
    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"VPC row {idx} must be a dict, got {type(r).__name__}")
        row_label = r.get("caseid", r.get("log_id", idx))
        obs = _validate_window_dict(r.get("obs"), valid_windows, context=f"row {row_label} obs")
        obs_keys = set(obs.keys())
        typ = _validate_window_dict(
            r.get("typ"), valid_windows, context=f"row {row_label} typ", expected_keys=obs_keys
        )
        if not obs_keys:
            # Legitimate empty-observation patient: preserved in n_patients, excluded from per-window denominators.
            if reps_key in r:
                raw_reps = r[reps_key]
                if not isinstance(raw_reps, list):
                    raise ValueError(f"row {row_label} {reps_key} must be a list")
                for rep_idx, rep in enumerate(raw_reps):
                    if not isinstance(rep, dict) or len(rep) != 0:
                        raise ValueError(
                            f"empty-observation row {row_label} {reps_key}[{rep_idx}] must be empty dict"
                        )
            validated_rows.append((obs, typ, []))
            continue

        if reps_key not in r or not isinstance(r[reps_key], list):
            raise ValueError(f"row {row_label} missing list field {reps_key!r}")
        raw_reps = r[reps_key]
        if len(raw_reps) < 1:
            raise ValueError(f"row {row_label} {reps_key} must contain at least 1 replicate")
        if expected_reps is not None and len(raw_reps) != expected_reps:
            raise ValueError(
                f"row {row_label} {reps_key} has {len(raw_reps)} replicates != expected {expected_reps}"
            )
        checked_reps = [
            _validate_window_dict(
                rep,
                valid_windows,
                context=f"row {row_label} {reps_key}[{rep_idx}]",
                expected_keys=obs_keys,
            )
            for rep_idx, rep in enumerate(raw_reps)
        ]
        validated_rows.append((obs, typ, checked_reps))

    out: dict[str, Any] = {"n_patients": len(validated_rows), "windows": {}}
    for w in windows:
        obs_vals = np.array([obs[w] for obs, _, _ in validated_rows if w in obs], dtype=float)
        typ_vals = np.array([typ[w] for obs, typ, _ in validated_rows if w in obs], dtype=float)
        iiv_pool = np.array(
            [rep[w] for obs, _, reps in validated_rows if w in obs for rep in reps],
            dtype=float,
        )
        if not len(obs_vals):
            continue
        # Patient-level empirical coverage inside each patient's simulated IIV 5-95% and 25-75% range
        in_90 = 0
        in_50 = 0
        n_cov = 0
        for obs, _, reps in validated_rows:
            if w not in obs:
                continue
            r_vals = np.array([rep[w] for rep in reps], dtype=float)
            if len(r_vals) < 5:
                continue
            n_cov += 1
            o = obs[w]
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


def _print_cohort_summary(cohort_name: str, cohort_data: dict[str, Any]) -> None:
    print(f"\n=== {cohort_name} (n={cohort_data['n_patients']}) ===", flush=True)
    for w, s in cohort_data["windows"].items():
        o, t, v = s["observed"], s["typical"], s["iiv_pooled"]
        print(
            f"  {w:22s} (n={s['n']:3d}): "
            f"Obs p50={o['p50']:+.1f}% [p05..p95={o['p05']:+.1f}..{o['p95']:+.1f}, SD={o['sd']:.1f}] | "
            f"Typ SD={t['sd']:.1f} | "
            f"IIV p50={v['p50']:+.1f}% [p05..p95={v['p05']:+.1f}..{v['p95']:+.1f}, SD={v['sd']:.1f}] | "
            f"Cov50={s['patient_50pi_coverage_pct']:.1f}% Cov90={s['patient_90pi_coverage_pct']:.1f}%",
            flush=True,
        )


def _logids_sha256(log_ids: Sequence[str]) -> str:
    return hashlib.sha256(",".join(sorted({str(x) for x in log_ids})).encode("utf-8")).hexdigest()[:16]


def _assign_greedy_shards(
    screened: Sequence[dict[str, Any]],
    num_shards: int,
) -> tuple[list[list[int]], list[int]]:
    """Assign retained cases to ``num_shards`` shards via exact greedy longest-processing-time-first."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    ordered = sorted(screened, key=lambda item: (-int(item["n_steps"]), int(item["caseid"])))
    shards: list[list[int]] = [[] for _ in range(num_shards)]
    shard_steps: list[int] = [0 for _ in range(num_shards)]
    for item in ordered:
        best = min(range(num_shards), key=lambda idx: (shard_steps[idx], idx))
        shards[best].append(int(item["caseid"]))
        shard_steps[best] += int(item["n_steps"])
    return shards, shard_steps


def build_manifest(
    manifest_path: Path,
    *,
    num_shards: int,
    workers: int,
    cohort: str = "both",
    source_fingerprint: str | None = None,
    execution_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Screen VitalDB/MOVER cohorts without simulating and write a greedy load-balanced manifest JSON."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    fp = compute_source_fingerprint() if source_fingerprint is None else source_fingerprint
    exec_fp = compute_phase8_execution_fingerprint(REPO_ROOT) if execution_fingerprint is None else execution_fingerprint
    manifest: dict[str, Any] = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "source_fingerprint": fp,
        "phase8_execution_fingerprint": exec_fp,
        "num_shards": int(num_shards),
    }

    if cohort in ("both", "vitaldb"):
        v_cands = list(
            domain_cases(REQUIRED, open_supine_only=False, eligible_fn=eligible, cache=VITALDB_CACHE)
        )
        if workers <= 1:
            v_screened = [s for c in v_cands if (s := _screen_vitaldb_vpc_case(c)) is not None]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                v_screened = [s for s in pool.map(_screen_vitaldb_vpc_case, v_cands, chunksize=8) if s is not None]
        cids = [int(item["caseid"]) for item in v_screened]
        if len(cids) != len(set(cids)):
            raise ValueError("Duplicate caseid encountered while building VitalDB manifest")
        shards, shard_steps = _assign_greedy_shards(v_screened, num_shards)
        manifest["vitaldb"] = {
            "n_patients": len(v_screened),
            "cohort_caseids_sha256": cohort_caseids_sha256(cids),
            "shards": shards,
            "shard_steps": shard_steps,
            "expected_window_counts": {
                w: sum(1 for item in v_screened if w in item["obs_windows"])
                for w in VITALDB_VPC_WINDOWS
            },
        }

    if cohort in ("both", "mover"):
        m_tasks, _, _, _ = collect_induction_tasks(
            mover_dir=DEFAULT_MOVER_DIR,
            cache_dir=MOVER_CACHE_DIR,
            tiva_cases=0,
            include_sevo_aline=False,
            arms=("tiva",),
            load_vent=True,
        )
        m_screened = [s for t in m_tasks if (s := _screen_mover_vpc_case(t)) is not None]
        m_screened.sort(key=lambda item: str(item["log_id"]))
        log_ids = [str(item["log_id"]) for item in m_screened]
        if len(log_ids) != len(set(log_ids)):
            raise ValueError("Duplicate log_id encountered while building MOVER manifest")
        manifest["mover"] = {
            "n_patients": len(m_screened),
            "cohort_logids_sha256": _logids_sha256(log_ids),
            "mover_protocol": MOVER_PROTOCOL,
            "log_ids": log_ids,
            "expected_window_counts": {
                w: sum(1 for item in m_screened if w in item["obs_windows"])
                for w in MOVER_VPC_WINDOWS
            },
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(manifest_path, manifest)
    return manifest


def _load_manifest(
    manifest_path: Path,
    *,
    expected_source_fingerprint: str,
    expected_execution_fingerprint: str | None = None,
) -> dict[str, Any]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest {manifest_path} must be a JSON object")
    fp = raw.get("source_fingerprint")
    if fp != expected_source_fingerprint:
        raise ValueError(
            f"Manifest {manifest_path} source_fingerprint={fp!r} != expected {expected_source_fingerprint!r}"
        )
    if expected_execution_fingerprint is not None:
        efp = raw.get("phase8_execution_fingerprint")
        if efp != expected_execution_fingerprint:
            raise ValueError(
                f"Manifest {manifest_path} phase8_execution_fingerprint={efp!r} != expected {expected_execution_fingerprint!r}"
            )
    return raw


def _validate_manifest_window_counts(
    summary: dict[str, Any],
    expected_wc: Any,
    windows: tuple[str, ...],
    *,
    label: str,
) -> None:
    if not isinstance(expected_wc, dict):
        raise ValueError(f"Manifest {label} expected_window_counts must be a JSON object")
    unknown_keys = set(expected_wc.keys()) - set(windows)
    if unknown_keys:
        raise ValueError(f"Manifest {label} expected_window_counts has unknown key(s): {sorted(unknown_keys)}")
    expected_counts = {
        w: _require_int(expected_wc.get(w, 0), f"manifest {label} expected_window_counts[{w!r}]")
        for w in windows
    }
    actual_counts = {
        w: int(summary["windows"][w]["n"]) if w in summary["windows"] else 0
        for w in windows
    }
    if actual_counts != expected_counts:
        raise ValueError(f"{label} window counts {actual_counts} != manifest expected {expected_counts}")


def _prepare_result_state(
    out_path: Path,
    *,
    cohort: str,
    residual_sd: float,
    source_fingerprint: str,
    execution_fingerprint: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Initialize output dict safely without mixing stale simulations across runs."""
    if cohort == "both" or overwrite or not out_path.exists():
        return {}
    existing = json.loads(out_path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict):
        raise ValueError(f"Existing IIV VPC output is not a JSON object: {out_path}")
    other_key = "vitaldb_tiva" if cohort == "mover" else "mover_tiva"
    if other_key not in existing:
        return {}
    mismatches: list[str] = []
    existing_fp = existing.get("source_fingerprint")
    if existing_fp != source_fingerprint:
        mismatches.append(f"source_fingerprint={existing_fp!r} != current {source_fingerprint!r}")
    if execution_fingerprint is not None:
        existing_efp = existing.get("phase8_execution_fingerprint")
        if existing_efp != execution_fingerprint:
            mismatches.append(
                f"phase8_execution_fingerprint={existing_efp!r} != current {execution_fingerprint!r}"
            )
    existing_sd = float(existing.get("residual_sd", float("nan")))
    if not math.isfinite(existing_sd) or abs(existing_sd - float(residual_sd)) > 1e-6:
        mismatches.append(f"residual_sd={existing_sd!r} != current {residual_sd!r}")
    other_block = existing.get(other_key)
    if isinstance(other_block, dict):
        ob_fp = other_block.get("source_fingerprint")
        if ob_fp is not None and ob_fp != source_fingerprint:
            mismatches.append(f"{other_key}.source_fingerprint={ob_fp!r} != current {source_fingerprint!r}")
        if execution_fingerprint is not None:
            ob_efp = other_block.get("phase8_execution_fingerprint")
            if ob_efp != execution_fingerprint:
                mismatches.append(
                    f"{other_key}.phase8_execution_fingerprint={ob_efp!r} != current {execution_fingerprint!r}"
                )
        ob_sd = other_block.get("residual_sd")
        if ob_sd is not None and (not math.isfinite(float(ob_sd)) or abs(float(ob_sd) - float(residual_sd)) > 1e-6):
            mismatches.append(f"{other_key}.residual_sd={ob_sd!r} != current {residual_sd!r}")
        if other_key == "mover_tiva":
            ob_proto = other_block.get("mover_protocol")
            if ob_proto != MOVER_PROTOCOL:
                mismatches.append(
                    f"mover_tiva.mover_protocol={ob_proto!r} != current {MOVER_PROTOCOL!r}"
                )
    if mismatches:
        raise ValueError(
            f"Refusing to merge --cohort {cohort} into incompatible existing checkpoint {out_path} "
            f"({'; '.join(mismatches)}). Rerun with --cohort both or pass --overwrite."
        )
    return existing


def _build_vitaldb_summary(
    v_rows: list[dict[str, Any]],
    *,
    source_fingerprint: str,
    execution_fingerprint: str,
    residual_sd: float,
    vitaldb_reps: int,
) -> dict[str, Any]:
    ordered = sorted(v_rows, key=lambda r: int(r["caseid"]))
    v_summary = _summarize_vpc(ordered, VITALDB_VPC_WINDOWS, expected_reps=vitaldb_reps)
    v_summary["cohort_caseids_sha256"] = cohort_caseids_sha256([int(r["caseid"]) for r in ordered])
    v_summary["source_fingerprint"] = source_fingerprint
    v_summary["phase8_execution_fingerprint"] = execution_fingerprint
    v_summary["residual_sd"] = float(residual_sd)
    v_summary["reps"] = int(vitaldb_reps)
    return v_summary


def _build_mover_summaries(
    m_rows: list[dict[str, Any]],
    *,
    source_fingerprint: str,
    execution_fingerprint: str,
    residual_sd: float,
    mover_reps: int,
    generated: str,
    include_no_noise: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    ordered = sorted(m_rows, key=lambda r: str(r["log_id"]))
    m_hash = _logids_sha256([str(r["log_id"]) for r in ordered])
    m_summary = _summarize_vpc(ordered, MOVER_VPC_WINDOWS, expected_reps=mover_reps)
    m_summary["cohort_logids_sha256"] = m_hash
    m_summary["source_fingerprint"] = source_fingerprint
    m_summary["phase8_execution_fingerprint"] = execution_fingerprint
    m_summary["residual_sd"] = float(residual_sd)
    m_summary["reps"] = int(mover_reps)
    m_summary["mover_protocol"] = MOVER_PROTOCOL
    nn_result: dict[str, Any] | None = None
    if include_no_noise:
        nn_summary = _summarize_vpc(
            ordered, MOVER_VPC_WINDOWS, reps_key="reps_no_noise", expected_reps=mover_reps
        )
        nn_summary["cohort_logids_sha256"] = m_hash
        nn_summary["source_fingerprint"] = source_fingerprint
        nn_summary["phase8_execution_fingerprint"] = execution_fingerprint
        nn_summary["residual_sd"] = 0.0
        nn_summary["reps"] = int(mover_reps)
        nn_summary["mover_protocol"] = MOVER_PROTOCOL
        nn_result = {
            "generated": generated,
            "status": "complete",
            "source_fingerprint": source_fingerprint,
            "phase8_execution_fingerprint": execution_fingerprint,
            "residual_sd": 0.0,
            "mover_reps": int(mover_reps),
            "mover_tiva": nn_summary,
        }
    return m_summary, nn_result


def _run_vitaldb_rows_raw(
    v_cands: list[tuple[dict[str, Any], dict[str, str]]],
    *,
    vitaldb_reps: int,
    workers: int,
) -> list[dict[str, Any]]:
    def _build_rows(
        v_prepped: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[tuple[int, dict[str, Any], int, int]]]:
        v_raw_rows: list[dict[str, Any]] = [
            {
                "caseid": int(p["caseid"]),
                "empty": bool(p["empty"]),
                "obs": p["obs"],
                "typ": p["typ"],
                "used_seconds": p["used_seconds"].tolist(),
                "used_mask": p["used_mask"].tolist(),
                "n_all_times": int(p["n_all_times"]),
                "incision_rel": float(p["incision_rel"]),
                "baseline_map": float(p["baseline_map"]),
                "rep_readings": [] if p["empty"] else [[] for _ in range(vitaldb_reps)],
            }
            for p in v_prepped
        ]
        shards: list[tuple[int, int, dict[str, Any], int, int]] = []
        for case_idx, p in enumerate(v_prepped):
            if p["empty"]:
                continue
            n_steps = len(p["sim_grid"])
            batch = _shard_batch_size(n_steps, vitaldb_reps)
            for rep_start in range(0, vitaldb_reps, batch):
                rep_end = min(vitaldb_reps, rep_start + batch)
                shards.append((n_steps * (rep_end - rep_start), case_idx, p, rep_start, rep_end))
        shards.sort(key=lambda item: item[0], reverse=True)
        shard_args = [(case_idx, p, rep_start, rep_end) for _, case_idx, p, rep_start, rep_end in shards]
        return v_raw_rows, shard_args

    if workers <= 1:
        v_prepped = [p for c in v_cands if (p := _prepare_vitaldb_vpc_case(c)) is not None]
        v_raw_rows, shard_args = _build_rows(v_prepped)
        for arg in shard_args:
            case_idx, rep_start, rep_readings = _run_vitaldb_rep_shard(arg)
            v_raw_rows[case_idx]["rep_readings"][rep_start : rep_start + len(rep_readings)] = rep_readings
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            v_prepped = [p for p in pool.map(_prepare_vitaldb_vpc_case, v_cands, chunksize=4) if p is not None]
            v_raw_rows, shard_args = _build_rows(v_prepped)
            for case_idx, rep_start, rep_readings in pool.map(_run_vitaldb_rep_shard, shard_args, chunksize=1):
                v_raw_rows[case_idx]["rep_readings"][rep_start : rep_start + len(rep_readings)] = rep_readings
    v_raw_rows.sort(key=lambda r: int(r["caseid"]))
    return v_raw_rows


def _run_vitaldb_rows(
    v_cands: list[tuple[dict[str, Any], dict[str, str]]],
    *,
    vitaldb_reps: int,
    residual_sd: float,
    workers: int,
) -> list[dict[str, Any]]:
    raw_rows = _run_vitaldb_rows_raw(v_cands, vitaldb_reps=vitaldb_reps, workers=workers)
    return [
        _vitaldb_row_windows_from_readings(r, residual_sd=residual_sd, expected_reps=vitaldb_reps)
        for r in raw_rows
    ]


def _run_mover_rows_raw(
    m_tasks: list[dict[str, Any]],
    *,
    mover_reps: int,
    workers: int,
) -> list[dict[str, Any]]:
    def _build_rows(
        m_prepped: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[tuple[int, dict[str, Any], int, int]]]:
        m_raw_rows: list[dict[str, Any]] = [
            {
                "log_id": str(p["log_id"]),
                "obs": p["obs"],
                "typ": p["typ"],
                "t_eval": p["t_eval"].tolist(),
                "baseline_map": float(p["baseline_map"]),
                "rep_readings": [[] for _ in range(mover_reps)],
            }
            for p in m_prepped
        ]
        m_shards: list[tuple[int, int, dict[str, Any], int, int]] = []
        for case_idx, p in enumerate(m_prepped):
            n_steps = len(p["grid"])
            batch = _shard_batch_size(n_steps, mover_reps)
            for rep_start in range(0, mover_reps, batch):
                rep_end = min(mover_reps, rep_start + batch)
                m_shards.append((n_steps * (rep_end - rep_start), case_idx, p, rep_start, rep_end))
        m_shards.sort(key=lambda item: item[0], reverse=True)
        m_shard_args = [
            (case_idx, p, rep_start, rep_end)
            for _, case_idx, p, rep_start, rep_end in m_shards
        ]
        return m_raw_rows, m_shard_args

    if workers <= 1:
        m_prepped = [p for t in m_tasks if (p := _prepare_mover_vpc_case(t)) is not None]
        m_raw_rows, m_shard_args = _build_rows(m_prepped)
        for arg in m_shard_args:
            case_idx, rep_start, rep_readings = _run_mover_rep_shard(arg)
            m_raw_rows[case_idx]["rep_readings"][rep_start : rep_start + len(rep_readings)] = rep_readings
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            m_prepped = [p for p in pool.map(_prepare_mover_vpc_case, m_tasks, chunksize=2) if p is not None]
            m_raw_rows, m_shard_args = _build_rows(m_prepped)
            for case_idx, rep_start, rep_readings in pool.map(_run_mover_rep_shard, m_shard_args, chunksize=1):
                m_raw_rows[case_idx]["rep_readings"][rep_start : rep_start + len(rep_readings)] = rep_readings
    m_raw_rows.sort(key=lambda r: str(r["log_id"]))
    return m_raw_rows


def _run_mover_rows(
    m_tasks: list[dict[str, Any]],
    *,
    mover_reps: int,
    residual_sd: float,
    workers: int,
    include_no_noise: bool,
) -> list[dict[str, Any]]:
    raw_rows = _run_mover_rows_raw(m_tasks, mover_reps=mover_reps, workers=workers)
    return [
        _mover_row_windows_from_readings(
            r,
            residual_sd=residual_sd,
            expected_reps=mover_reps,
            include_no_noise=include_no_noise,
        )
        for r in raw_rows
    ]


def merge_shards(
    vitaldb_shard_paths: Sequence[Path],
    *,
    output_path: Path,
    residual_sd: float = 0.0,
    mover_shard_path: Path | None = None,
    mover_no_noise_output: Path | None = None,
    manifest_path: Path | None = None,
    expected_source_fingerprint: str | None = None,
    expected_execution_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Validate raw-reading VitalDB/MOVER shards, apply deferred residual noise, and write canonical VPC outputs."""
    if not vitaldb_shard_paths:
        raise ValueError("At least one VitalDB shard path is required for --merge-shards")
    rsd = _require_finite_float(residual_sd, "residual_sd")
    if rsd < 0.0:
        raise ValueError(f"residual_sd must be >= 0, got {rsd!r}")

    ref_num_shards: int | None = None
    ref_fp: str | None = None
    ref_exec_fp: str | None = None
    ref_v_reps: int | None = None
    seen_indices: set[int] = set()
    seen_caseids: set[int] = set()
    v_rows: list[dict[str, Any]] = []

    for shard_path in vitaldb_shard_paths:
        raw = json.loads(Path(shard_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("cohort") != "vitaldb":
            raise ValueError(f"Expected a VitalDB shard JSON object in {shard_path}")
        if raw.get("format") != SHARD_FORMAT_VERSION:
            raise ValueError(
                f"VitalDB shard {shard_path} format={raw.get('format')!r} != {SHARD_FORMAT_VERSION!r}"
            )
        num_shards = _require_int(raw.get("num_shards"), f"{shard_path} num_shards")
        shard_index = _require_int(raw.get("shard_index"), f"{shard_path} shard_index")
        if num_shards < 1 or not (0 <= shard_index < num_shards):
            raise ValueError(
                f"Invalid shard metadata in {shard_path}: shard_index={shard_index}, num_shards={num_shards}"
            )
        fp = raw.get("source_fingerprint")
        if not isinstance(fp, str) or not fp:
            raise ValueError(f"VitalDB shard {shard_path} missing valid source_fingerprint")
        efp = raw.get("phase8_execution_fingerprint")
        if not isinstance(efp, str) or not efp:
            raise ValueError(f"VitalDB shard {shard_path} missing valid phase8_execution_fingerprint")
        v_reps = _require_int(raw.get("vitaldb_reps"), f"{shard_path} vitaldb_reps")
        if v_reps < 1:
            raise ValueError(f"Invalid vitaldb_reps={v_reps!r} in {shard_path}")
        if expected_source_fingerprint is not None and fp != expected_source_fingerprint:
            raise ValueError(
                f"VitalDB shard {shard_path} source_fingerprint={fp!r} != expected {expected_source_fingerprint!r}"
            )
        if expected_execution_fingerprint is not None and efp != expected_execution_fingerprint:
            raise ValueError(
                f"VitalDB shard {shard_path} phase8_execution_fingerprint={efp!r} != expected {expected_execution_fingerprint!r}"
            )
        if ref_num_shards is None:
            ref_num_shards, ref_fp, ref_exec_fp, ref_v_reps = num_shards, fp, efp, v_reps
        else:
            if num_shards != ref_num_shards:
                raise ValueError(f"VitalDB shard {shard_path} num_shards={num_shards} != {ref_num_shards}")
            if fp != ref_fp:
                raise ValueError(f"VitalDB shard {shard_path} source_fingerprint={fp!r} != {ref_fp!r}")
            if efp != ref_exec_fp:
                raise ValueError(
                    f"VitalDB shard {shard_path} phase8_execution_fingerprint={efp!r} != {ref_exec_fp!r}"
                )
            if v_reps != ref_v_reps:
                raise ValueError(f"VitalDB shard {shard_path} vitaldb_reps={v_reps} != {ref_v_reps}")
        if shard_index in seen_indices:
            raise ValueError(f"Duplicate VitalDB shard_index={shard_index} (found again in {shard_path})")
        seen_indices.add(shard_index)
        rows = raw.get("rows")
        if not isinstance(rows, list):
            raise ValueError(f"VitalDB shard {shard_path} missing rows list")
        for r in rows:
            converted = _vitaldb_row_windows_from_readings(
                r, residual_sd=rsd, expected_reps=ref_v_reps
            )
            cid = int(converted["caseid"])
            if cid in seen_caseids:
                raise ValueError(f"Duplicate caseid={cid} across VitalDB shards (found in {shard_path})")
            seen_caseids.add(cid)
            v_rows.append(converted)

    assert ref_num_shards is not None and ref_fp is not None and ref_exec_fp is not None and ref_v_reps is not None
    missing_indices = sorted(set(range(ref_num_shards)) - seen_indices)
    if missing_indices:
        raise ValueError(
            f"Missing VitalDB shard index(es) {missing_indices} (expected all 0..{ref_num_shards - 1})"
        )
    if not v_rows:
        raise ValueError("VitalDB shards contain zero rows")

    manifest: dict[str, Any] | None = None
    if manifest_path is not None:
        manifest = _load_manifest(
            manifest_path,
            expected_source_fingerprint=ref_fp,
            expected_execution_fingerprint=ref_exec_fp,
        )
        m_num_shards = _require_int(manifest.get("num_shards"), f"{manifest_path} num_shards")
        if m_num_shards != ref_num_shards:
            raise ValueError(
                f"Manifest {manifest_path} num_shards={m_num_shards} != VitalDB shards num_shards={ref_num_shards}"
            )

    generated = datetime.now(UTC).strftime("%Y-%m-%d")
    v_summary = _build_vitaldb_summary(
        v_rows,
        source_fingerprint=ref_fp,
        execution_fingerprint=ref_exec_fp,
        residual_sd=rsd,
        vitaldb_reps=ref_v_reps,
    )

    if manifest is not None:
        mv = manifest.get("vitaldb")
        if not isinstance(mv, dict):
            raise ValueError(f"Manifest {manifest_path} missing vitaldb block")
        mv_shards = mv.get("shards")
        if not isinstance(mv_shards, list) or len(mv_shards) != ref_num_shards:
            raise ValueError(f"Manifest {manifest_path} vitaldb.shards invalid for num_shards={ref_num_shards}")
        manifest_cids: list[int] = []
        for s_idx, bucket in enumerate(mv_shards):
            if not isinstance(bucket, list):
                raise ValueError(f"Manifest {manifest_path} vitaldb.shards[{s_idx}] must be a list")
            for c in bucket:
                manifest_cids.append(_require_int(c, f"manifest vitaldb.shards[{s_idx}] entry"))
        manifest_cid_set = set(manifest_cids)
        if len(manifest_cid_set) != len(manifest_cids):
            raise ValueError(f"Manifest {manifest_path} contains duplicate VitalDB caseids")
        mv_n = _require_int(mv.get("n_patients"), f"{manifest_path} vitaldb.n_patients")
        if mv_n != len(manifest_cid_set):
            raise ValueError(f"Manifest {manifest_path} vitaldb.n_patients={mv_n} != {len(manifest_cid_set)} listed")
        if v_summary["n_patients"] != mv_n:
            raise ValueError(f"VitalDB n_patients={v_summary['n_patients']} != manifest {mv_n}")
        if seen_caseids != manifest_cid_set:
            missing_c = sorted(manifest_cid_set - seen_caseids)[:10]
            extra_c = sorted(seen_caseids - manifest_cid_set)[:10]
            raise ValueError(
                f"VitalDB caseid set mismatch vs manifest (missing={missing_c}, extra={extra_c})"
            )
        mv_hash = mv.get("cohort_caseids_sha256")
        if v_summary["cohort_caseids_sha256"] != mv_hash:
            raise ValueError(
                f"VitalDB cohort_caseids_sha256={v_summary['cohort_caseids_sha256']!r} != manifest {mv_hash!r}"
            )
        _validate_manifest_window_counts(
            v_summary, mv.get("expected_window_counts"), VITALDB_VPC_WINDOWS, label="vitaldb"
        )

    result: dict[str, Any] = {
        "generated": generated,
        "status": "partial",
        "source_fingerprint": ref_fp,
        "phase8_execution_fingerprint": ref_exec_fp,
        "residual_sd": float(rsd),
        "vitaldb_reps": int(ref_v_reps),
        "vitaldb_tiva": v_summary,
    }

    if mover_shard_path is not None:
        m_raw = json.loads(Path(mover_shard_path).read_text(encoding="utf-8"))
        if not isinstance(m_raw, dict) or m_raw.get("cohort") != "mover":
            raise ValueError(f"Expected a MOVER shard JSON object in {mover_shard_path}")
        if m_raw.get("format") != SHARD_FORMAT_VERSION:
            raise ValueError(
                f"MOVER shard {mover_shard_path} format={m_raw.get('format')!r} != {SHARD_FORMAT_VERSION!r}"
            )
        m_fp = m_raw.get("source_fingerprint")
        if not isinstance(m_fp, str) or m_fp != ref_fp:
            raise ValueError(f"MOVER shard {mover_shard_path} source_fingerprint={m_fp!r} != VitalDB {ref_fp!r}")
        m_efp = m_raw.get("phase8_execution_fingerprint")
        if not isinstance(m_efp, str) or m_efp != ref_exec_fp:
            raise ValueError(
                f"MOVER shard {mover_shard_path} phase8_execution_fingerprint={m_efp!r} != VitalDB {ref_exec_fp!r}"
            )
        m_proto = m_raw.get("mover_protocol")
        if m_proto != MOVER_PROTOCOL:
            raise ValueError(
                f"MOVER shard {mover_shard_path} mover_protocol={m_proto!r} != expected {MOVER_PROTOCOL!r}"
            )
        m_reps = _require_int(m_raw.get("mover_reps"), f"{mover_shard_path} mover_reps")
        if m_reps < 1:
            raise ValueError(f"Invalid mover_reps={m_reps!r} in {mover_shard_path}")
        raw_m_rows = m_raw.get("rows")
        if not isinstance(raw_m_rows, list) or len(raw_m_rows) == 0:
            raise ValueError(f"MOVER shard {mover_shard_path} must contain a non-empty rows list")
        want_nn = mover_no_noise_output is not None
        seen_logids: set[str] = set()
        m_rows: list[dict[str, Any]] = []
        for r in raw_m_rows:
            converted = _mover_row_windows_from_readings(
                r, residual_sd=rsd, expected_reps=m_reps, include_no_noise=want_nn
            )
            lid = str(converted["log_id"])
            if lid in seen_logids:
                raise ValueError(f"Duplicate log_id={lid!r} in MOVER shard {mover_shard_path}")
            seen_logids.add(lid)
            m_rows.append(converted)

        m_summary, nn_result = _build_mover_summaries(
            m_rows,
            source_fingerprint=ref_fp,
            execution_fingerprint=ref_exec_fp,
            residual_sd=rsd,
            mover_reps=m_reps,
            generated=generated,
            include_no_noise=want_nn,
        )

        if manifest is not None:
            mm = manifest.get("mover")
            if not isinstance(mm, dict):
                raise ValueError(f"Manifest {manifest_path} missing mover block")
            if mm.get("mover_protocol") != MOVER_PROTOCOL:
                raise ValueError(
                    f"Manifest {manifest_path} mover.mover_protocol={mm.get('mover_protocol')!r} != expected {MOVER_PROTOCOL!r}"
                )
            mm_lids_raw = mm.get("log_ids")
            if not isinstance(mm_lids_raw, list) or not all(isinstance(x, str) and x for x in mm_lids_raw):
                raise ValueError(f"Manifest {manifest_path} mover.log_ids must be a list of non-empty strings")
            mm_lid_set = set(mm_lids_raw)
            if len(mm_lid_set) != len(mm_lids_raw):
                raise ValueError(f"Manifest {manifest_path} contains duplicate MOVER log_ids")
            mm_n = _require_int(mm.get("n_patients"), f"{manifest_path} mover.n_patients")
            if mm_n != len(mm_lid_set):
                raise ValueError(f"Manifest {manifest_path} mover.n_patients={mm_n} != {len(mm_lid_set)} listed")
            if m_summary["n_patients"] != mm_n:
                raise ValueError(f"MOVER n_patients={m_summary['n_patients']} != manifest {mm_n}")
            if seen_logids != mm_lid_set:
                missing_l = sorted(mm_lid_set - seen_logids)[:10]
                extra_l = sorted(seen_logids - mm_lid_set)[:10]
                raise ValueError(
                    f"MOVER log_id set mismatch vs manifest (missing={missing_l}, extra={extra_l})"
                )
            mm_hash = mm.get("cohort_logids_sha256")
            if m_summary["cohort_logids_sha256"] != mm_hash:
                raise ValueError(
                    f"MOVER cohort_logids_sha256={m_summary['cohort_logids_sha256']!r} != manifest {mm_hash!r}"
                )
            _validate_manifest_window_counts(
                m_summary, mm.get("expected_window_counts"), MOVER_VPC_WINDOWS, label="mover"
            )

        result["mover_reps"] = int(m_reps)
        result["mover_tiva"] = m_summary
        result["status"] = "complete"
        if mover_no_noise_output is not None and nn_result is not None:
            mover_no_noise_output.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(mover_no_noise_output, nn_result)
    elif mover_no_noise_output is not None:
        raise ValueError("--mover-no-noise-output with --merge-shards requires --mover-shard")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vitaldb-reps", type=int, default=10)
    parser.add_argument("--mover-reps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--cohort", choices=("both", "vitaldb", "mover"), default="both")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--residual-sd", type=float, default=0.0, help="Per-reading residual error SD (mmHg)")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start from an empty output file even for single-cohort runs (ignoring any existing file).",
    )
    parser.add_argument(
        "--mover-no-noise-output",
        type=Path,
        default=None,
        help="Optional path to also write the zero-residual MOVER summary from the same simulated trajectories",
    )
    parser.add_argument(
        "--include-no-noise",
        action="store_true",
        help="Retained for CLI compatibility; raw-reading shards always preserve zero-residual trajectories.",
    )
    parser.add_argument(
        "--build-manifest",
        type=Path,
        default=None,
        help="Screen VitalDB/MOVER cohorts without simulating and write a greedy load-balanced manifest JSON.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest JSON path from --build-manifest for shard workers and --merge-shards validation.",
    )
    parser.add_argument("--shard-index", type=int, default=None, help="0-based VitalDB shard index (for multi-job sharding)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of VitalDB shards (default 1)")
    parser.add_argument("--shard-output", type=Path, default=None, help="Write raw per-cohort reading shard JSON to this path")
    parser.add_argument(
        "--merge-shards",
        type=Path,
        nargs="+",
        default=None,
        help="Merge VitalDB shard JSON files (with optional --mover-shard) into canonical --output JSON",
    )
    parser.add_argument(
        "--mover-shard",
        type=Path,
        default=None,
        help="Optional MOVER shard JSON path to merge alongside --merge-shards",
    )
    args = parser.parse_args()

    src_fp = compute_source_fingerprint()
    exec_fp = compute_phase8_execution_fingerprint(REPO_ROOT)

    if args.build_manifest is not None:
        if (
            args.merge_shards is not None
            or args.shard_output is not None
            or args.shard_index is not None
            or args.manifest is not None
            or args.mover_shard is not None
        ):
            parser.error(
                "--build-manifest cannot be combined with --merge-shards, --shard-output, --shard-index, --manifest, or --mover-shard"
            )
        if args.num_shards < 1:
            parser.error("--num-shards must be >= 1")
        manifest = build_manifest(
            args.build_manifest,
            num_shards=int(args.num_shards),
            workers=int(args.workers),
            cohort=args.cohort,
            source_fingerprint=src_fp,
            execution_fingerprint=exec_fp,
        )
        parts = [
            f"source_fingerprint={src_fp}",
            f"phase8_execution_fingerprint={exec_fp}",
            f"num_shards={manifest['num_shards']}",
        ]
        if "vitaldb" in manifest:
            v = manifest["vitaldb"]
            s_steps = v["shard_steps"]
            parts.append(
                f"vitaldb n={v['n_patients']} hash={v['cohort_caseids_sha256']} "
                f"shard_steps=[min={min(s_steps) if s_steps else 0}, max={max(s_steps) if s_steps else 0}]"
            )
        if "mover" in manifest:
            m = manifest["mover"]
            parts.append(f"mover n={m['n_patients']} hash={m['cohort_logids_sha256']}")
        print(f"Wrote manifest to {args.build_manifest} ({'; '.join(parts)})", flush=True)
        return

    if args.merge_shards is not None:
        if args.shard_output is not None or args.shard_index is not None or args.num_shards != 1:
            parser.error("--merge-shards cannot be combined with --shard-output, --shard-index, or --num-shards")
        merged = merge_shards(
            args.merge_shards,
            output_path=args.output,
            residual_sd=float(args.residual_sd),
            mover_shard_path=args.mover_shard,
            mover_no_noise_output=args.mover_no_noise_output,
            manifest_path=args.manifest,
            expected_source_fingerprint=src_fp,
            expected_execution_fingerprint=exec_fp,
        )
        print(f"Merged shards into {args.output} (status={merged['status']})", flush=True)
        if args.mover_no_noise_output is not None:
            print(f"Wrote {args.mover_no_noise_output}", flush=True)
        _print_cohort_summary("vitaldb_tiva", merged["vitaldb_tiva"])
        if "mover_tiva" in merged:
            _print_cohort_summary("mover_tiva", merged["mover_tiva"])
        return

    if args.mover_shard is not None:
        parser.error("--mover-shard requires --merge-shards")
    if args.num_shards < 1:
        parser.error("--num-shards must be >= 1")
    if args.num_shards > 1:
        if args.cohort != "vitaldb":
            parser.error("--num-shards > 1 requires --cohort vitaldb")
        if args.shard_index is None or not (0 <= args.shard_index < args.num_shards):
            parser.error(f"--shard-index must satisfy 0 <= K < {args.num_shards}")
        if args.shard_output is None:
            parser.error("--shard-output is required when --num-shards > 1")
    else:
        if args.shard_index is not None and args.shard_index != 0:
            parser.error("--shard-index must be 0 when --num-shards == 1")
        if args.shard_output is not None and args.cohort == "both":
            parser.error("--shard-output requires --cohort vitaldb or --cohort mover")

    if args.manifest is not None and args.shard_output is None:
        parser.error("--manifest requires --shard-output or --merge-shards")

    if args.shard_output is not None:
        args.shard_output.parent.mkdir(parents=True, exist_ok=True)
        if args.cohort == "vitaldb":
            k = 0 if args.shard_index is None else int(args.shard_index)
            n_shards = int(args.num_shards)
            v_cands = list(
                domain_cases(REQUIRED, open_supine_only=False, eligible_fn=eligible, cache=VITALDB_CACHE)
            )
            expected_cid_set: set[int] | None = None
            if args.manifest is not None:
                manifest = _load_manifest(
                    args.manifest,
                    expected_source_fingerprint=src_fp,
                    expected_execution_fingerprint=exec_fp,
                )
                m_num_shards = _require_int(manifest.get("num_shards"), f"{args.manifest} num_shards")
                if m_num_shards != n_shards:
                    raise ValueError(
                        f"Manifest {args.manifest} num_shards={m_num_shards} != --num-shards {n_shards}"
                    )
                mv = manifest.get("vitaldb")
                if not isinstance(mv, dict) or not isinstance(mv.get("shards"), list) or len(mv["shards"]) != n_shards:
                    raise ValueError(f"Manifest {args.manifest} has invalid vitaldb.shards for num_shards={n_shards}")
                shard_cids = [_require_int(c, f"manifest vitaldb.shards[{k}]") for c in mv["shards"][k]]
                expected_cid_set = set(shard_cids)
                if len(expected_cid_set) != len(shard_cids):
                    raise ValueError(f"Manifest {args.manifest} vitaldb.shards[{k}] contains duplicate caseids")
                v_slice = [ct for ct in v_cands if int(ct[0]["caseid"]) in expected_cid_set]
                found_cids = {int(ct[0]["caseid"]) for ct in v_slice}
                if found_cids != expected_cid_set:
                    missing = sorted(expected_cid_set - found_cids)[:10]
                    raise ValueError(
                        f"VitalDB shard {k} missing {len(expected_cid_set - found_cids)} manifest caseid(s): {missing}"
                    )
                v_slice.sort(
                    key=lambda ct: (-(float(ct[0]["opstart"]) - float(ct[0]["anestart"])), int(ct[0]["caseid"])),
                )
            else:
                v_cands.sort(
                    key=lambda ct: (-(float(ct[0]["opstart"]) - float(ct[0]["anestart"])), int(ct[0]["caseid"])),
                )
                v_slice = v_cands[k::n_shards]

            v_raw_rows = _run_vitaldb_rows_raw(
                v_slice,
                vitaldb_reps=args.vitaldb_reps,
                workers=args.workers,
            )
            if expected_cid_set is not None:
                got_cids = {int(r["caseid"]) for r in v_raw_rows}
                if got_cids != expected_cid_set:
                    missing = sorted(expected_cid_set - got_cids)[:10]
                    raise ValueError(
                        f"VitalDB shard {k} retained caseids mismatch manifest (missing={missing})"
                    )
            shard_payload = {
                "format": SHARD_FORMAT_VERSION,
                "cohort": "vitaldb",
                "shard_index": k,
                "num_shards": n_shards,
                "source_fingerprint": src_fp,
                "phase8_execution_fingerprint": exec_fp,
                "vitaldb_reps": int(args.vitaldb_reps),
                "rows": v_raw_rows,
            }
            write_json_atomic(args.shard_output, shard_payload)
            print(
                f"Wrote VitalDB raw shard {k}/{n_shards} to {args.shard_output} (n_cases={len(v_raw_rows)})",
                flush=True,
            )
            return

        m_tasks, _, _, _ = collect_induction_tasks(
            mover_dir=DEFAULT_MOVER_DIR,
            cache_dir=MOVER_CACHE_DIR,
            tiva_cases=0,
            include_sevo_aline=False,
            arms=("tiva",),
            load_vent=True,
        )
        expected_lid_set: set[str] | None = None
        if args.manifest is not None:
            manifest = _load_manifest(
                args.manifest,
                expected_source_fingerprint=src_fp,
                expected_execution_fingerprint=exec_fp,
            )
            mm = manifest.get("mover")
            if not isinstance(mm, dict) or not isinstance(mm.get("log_ids"), list):
                raise ValueError(f"Manifest {args.manifest} missing valid mover.log_ids")
            if mm.get("mover_protocol") != MOVER_PROTOCOL:
                raise ValueError(
                    f"Manifest {args.manifest} mover.mover_protocol={mm.get('mover_protocol')!r} != expected {MOVER_PROTOCOL!r}"
                )
            mm_lids = [str(x) for x in mm["log_ids"]]
            expected_lid_set = set(mm_lids)
            if len(expected_lid_set) != len(mm_lids):
                raise ValueError(f"Manifest {args.manifest} mover.log_ids contains duplicates")
            screened_lids = {
                item["log_id"] for t in m_tasks if (item := _screen_mover_vpc_case(t)) is not None
            }
            if screened_lids != expected_lid_set:
                missing_l = sorted(expected_lid_set - screened_lids)[:10]
                extra_l = sorted(screened_lids - expected_lid_set)[:10]
                raise ValueError(
                    f"MOVER cohort log_ids mismatch manifest (missing={missing_l}, extra={extra_l})"
                )
            m_tasks = [t for t in m_tasks if str(t["row"]["log_id"]) in expected_lid_set]

        m_raw_rows = _run_mover_rows_raw(
            m_tasks,
            mover_reps=args.mover_reps,
            workers=args.workers,
        )
        if expected_lid_set is not None:
            got_lids = {str(r["log_id"]) for r in m_raw_rows}
            if got_lids != expected_lid_set:
                missing_l = sorted(expected_lid_set - got_lids)[:10]
                raise ValueError(f"MOVER retained log_ids mismatch manifest (missing={missing_l})")
        mover_shard_payload = {
            "format": SHARD_FORMAT_VERSION,
            "cohort": "mover",
            "source_fingerprint": src_fp,
            "phase8_execution_fingerprint": exec_fp,
            "mover_reps": int(args.mover_reps),
            "mover_protocol": MOVER_PROTOCOL,
            "rows": m_raw_rows,
        }
        write_json_atomic(args.shard_output, mover_shard_payload)
        print(
            f"Wrote MOVER raw shard to {args.shard_output} (n_cases={len(m_raw_rows)}, protocol={MOVER_PROTOCOL})",
            flush=True,
        )
        return

    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = _prepare_result_state(
        out_path,
        cohort=args.cohort,
        residual_sd=float(args.residual_sd),
        source_fingerprint=src_fp,
        execution_fingerprint=exec_fp,
        overwrite=args.overwrite,
    )
    result["generated"] = datetime.now(UTC).strftime("%Y-%m-%d")
    result["source_fingerprint"] = src_fp
    result["phase8_execution_fingerprint"] = exec_fp
    result["residual_sd"] = float(args.residual_sd)

    if args.cohort in ("both", "vitaldb"):
        result["vitaldb_reps"] = args.vitaldb_reps
        v_cands = list(
            domain_cases(REQUIRED, open_supine_only=False, eligible_fn=eligible, cache=VITALDB_CACHE)
        )
        v_cands.sort(
            key=lambda ct: (-(float(ct[0]["opstart"]) - float(ct[0]["anestart"])), int(ct[0]["caseid"])),
        )
        v_rows = _run_vitaldb_rows(
            v_cands,
            vitaldb_reps=args.vitaldb_reps,
            residual_sd=float(args.residual_sd),
            workers=args.workers,
        )
        v_summary = _build_vitaldb_summary(
            v_rows,
            source_fingerprint=src_fp,
            execution_fingerprint=exec_fp,
            residual_sd=float(args.residual_sd),
            vitaldb_reps=args.vitaldb_reps,
        )
        result["vitaldb_tiva"] = v_summary
        result["status"] = "partial" if args.cohort == "both" else (
            "complete" if "mover_tiva" in result else "partial"
        )
        write_json_atomic(out_path, result)
        print(
            f"Checkpointed vitaldb_tiva to {out_path} (n={v_summary['n_patients']}, "
            f"hash={v_summary['cohort_caseids_sha256']}, status={result['status']})",
            flush=True,
        )
        _print_cohort_summary("vitaldb_tiva", v_summary)

    if args.cohort in ("both", "mover"):
        result["mover_reps"] = args.mover_reps
        m_tasks, _, _, _ = collect_induction_tasks(
            mover_dir=DEFAULT_MOVER_DIR,
            cache_dir=MOVER_CACHE_DIR,
            tiva_cases=0,
            include_sevo_aline=False,
            arms=("tiva",),
            load_vent=True,
        )
        include_no_noise = bool(args.include_no_noise or args.mover_no_noise_output is not None)
        m_rows = _run_mover_rows(
            m_tasks,
            mover_reps=args.mover_reps,
            residual_sd=float(args.residual_sd),
            workers=args.workers,
            include_no_noise=include_no_noise,
        )
        m_summary, nn_result = _build_mover_summaries(
            m_rows,
            source_fingerprint=src_fp,
            execution_fingerprint=exec_fp,
            residual_sd=float(args.residual_sd),
            mover_reps=args.mover_reps,
            generated=result["generated"],
            include_no_noise=args.mover_no_noise_output is not None,
        )
        result["mover_tiva"] = m_summary
        if args.mover_no_noise_output is not None and nn_result is not None:
            nn_path: Path = args.mover_no_noise_output
            nn_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(nn_path, nn_result)
            print(f"Wrote {nn_path}", flush=True)

    result["status"] = "complete" if ("vitaldb_tiva" in result and "mover_tiva" in result) else "partial"
    write_json_atomic(out_path, result)
    print(f"Wrote {out_path} (status={result['status']})", flush=True)
    if args.cohort in ("both", "mover") and "mover_tiva" in result:
        _print_cohort_summary("mover_tiva", result["mover_tiva"])


if __name__ == "__main__":
    main()
