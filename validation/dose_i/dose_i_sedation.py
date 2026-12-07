"""External DOSE-I validation of opioid-free propofol procedural sedation.

Replays frozen AnaSim parameters (no refitting) across adult endoscopic sedation
recordings with exact propofol bolus timestamps, spontaneous breathing on
supplemental oxygen, intermittent oscillometric NIBP, 1-Hz ECG HR / RR / SpO2,
and clinical MOAA/S + loss/return of consciousness (SOC) annotations.

Use `--dry-run` to inspect cohort eligibility, exclusions, demographics, dosing,
and monitoring availability without executing any AnaSim simulation.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from validation.dose_i.dose_i_data import (
    CACHE_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE,
    demographics_in_domain,
    fmt_mean_ci,
    fmt_med_iqr,
    load_events,
    load_numerics,
    load_subjects,
    mean_ci,
    median_iqr,
    patient_from_dose_i,
    utc_date,
    write_results,
)
from validation.vitaldb.vitaldb_replay import (
    STOP,
    cuff_model,
    step_headless,
)

# Default assumed inspired O2 fraction for routine endoscopy nasal cannula (3-4 L/min O2).
DEFAULT_FIO2 = 0.35
DEFAULT_MAINTENANCE_FLUID_ML_HR = 100.0


def _extract_endoscopy_intervals(
    endo_events: list[tuple[float, float]],
    t_end: float,
) -> list[tuple[float, float]]:
    """Pair `(t_s, 1.0)` start and `(t_s, 0.0)` stop events into `[start, end]` intervals."""
    intervals: list[tuple[float, float]] = []
    cur_start: float | None = None
    for t_s, state in sorted(endo_events, key=lambda x: x[0]):
        if state >= 0.5 and cur_start is None:
            cur_start = t_s
        elif state < 0.5 and cur_start is not None:
            if t_s > cur_start:
                intervals.append((cur_start, t_s))
            cur_start = None
    if cur_start is not None and t_end > cur_start:
        intervals.append((cur_start, t_end))
    return intervals


def _in_intervals(times: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(len(times), dtype=bool)
    for lo, hi in intervals:
        mask |= (times >= lo) & (times <= hi)
    return mask


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties via average ranks); NaN if single class."""
    valid = np.isfinite(y_true) & np.isfinite(y_score)
    y = y_true[valid].astype(int)
    s = y_score[valid].astype(float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def collect_sedation_tasks(
    *,
    cache_dir: Path = CACHE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    baseline_window: str = "strict",
    exclude_chf: bool = False,
    exclude_chronic_opioids: bool = False,
    fio2: float = DEFAULT_FIO2,
    bolus_dur_s: float = 0.0,
    endoscopy_stimulus: str = "none",
    use_observed_baseline_rr: bool = True,
    position_mode: str = "clinical",
) -> tuple[list[dict[str, Any]], int, Counter[str]]:
    """Screen DOSE-I subjects and assemble standardized replay payloads (no simulation run).

    `baseline_window`:
      - `"strict"`: primary NIBP MAP baseline requires a valid cuff reading strictly before
        the first propofol bolus (`t < 0 s`, n=65).
      - `"cuff"`: allows a first cuff reading posting up to `+30 s` after the first propofol
        bolus (`t <= +30 s`, n=96), reflecting the ~30-40 s oscillometric cuff cycle.
    Subjects lacking a qualifying baseline NIBP are still retained for HR, RR, SpO2, and
    MOAA/S / LOC evaluation (flagged `has_map_eval=False`).
    """
    if baseline_window not in ("strict", "cuff"):
        raise ValueError("baseline_window must be 'strict' or 'cuff'")
    if endoscopy_stimulus not in ("none", "sustained"):
        raise ValueError("endoscopy_stimulus must be 'none' or 'sustained'")
    if position_mode not in ("clinical", "supine"):
        raise ValueError("position_mode must be 'clinical' or 'supine'")

    subjects = load_subjects(cache_dir=cache_dir, raw_dir=raw_dir)
    all_sids = [s["subject_id"] for s in subjects]
    numerics_by_sid = load_numerics(all_sids, cache_dir=cache_dir, raw_dir=raw_dir)
    events_by_sid = load_events(all_sids, cache_dir=cache_dir, raw_dir=raw_dir)

    exclusions: Counter[str] = Counter()
    tasks: list[dict[str, Any]] = []
    nibp_max_pre_s = 0.0 if baseline_window == "strict" else 30.0

    for subj in subjects:
        sid = subj["subject_id"]
        age = subj.get("age")
        wt = subj.get("weight_kg")
        ht = subj.get("height_cm")
        sex = (subj.get("sex") or "").strip().lower()
        if age is None or wt is None or ht is None or sex not in ("male", "female"):
            exclusions["missing demographics"] += 1
            continue
        if not demographics_in_domain(float(age), float(wt), float(ht)):
            exclusions["outside AnaSim adult patient domain"] += 1
            continue
        if bool(subj.get("has_para")):
            exclusions["propofol extravasation (PARA)"] += 1
            continue
        if exclude_chf and bool(subj.get("conditions_chf")):
            exclusions["NYHA III-IV CHF excluded"] += 1
            continue
        if exclude_chronic_opioids and bool(subj.get("drugs_opioids")):
            exclusions["chronic opioid use excluded"] += 1
            continue

        evs = events_by_sid.get(sid, [])
        prop_raw = [
            (float(e["t_s"]), float(e["value_num"]))
            for e in evs
            if e["kind"] == "propofol" and e["value_num"] is not None and float(e["value_num"]) > 0.0
        ]
        if not prop_raw:
            exclusions["no propofol bolus recorded"] += 1
            continue
        midaz_raw = [
            (float(e["t_s"]), float(e["value_num"]))
            for e in evs
            if e["kind"] == "midazolam" and e["value_num"] is not None and float(e["value_num"]) > 0.0
        ]
        if midaz_raw:
            exclusions["concomitant midazolam recorded"] += 1
            continue

        prop_raw.sort(key=lambda x: x[0])
        t_prop0 = prop_raw[0][0]
        prop_boluses = [(t - t_prop0, d) for t, d in prop_raw]

        nums = numerics_by_sid.get(sid, {})
        t_num = nums.get("t_s", np.array([], dtype=float))
        if len(t_num) == 0:
            exclusions["no numeric monitor track"] += 1
            continue
        t_rel = t_num - t_prop0
        t_record_end = float(max(t_rel[-1], prop_boluses[-1][0] + 60.0))

        # Endoscopy intervals relative to first propofol bolus.
        endo_raw = [
            (float(e["t_s"]) - t_prop0, float(e["value_num"]))
            for e in evs
            if e["kind"] == "endoscopy" and e["value_num"] is not None
        ]
        endo_intervals = _extract_endoscopy_intervals(endo_raw, t_record_end)

        # MOAA/S and SOC annotations relative to first propofol bolus.
        moaas_pts = sorted(
            (float(e["t_s"]) - t_prop0, float(e["value_num"]))
            for e in evs
            if e["kind"] == "moaas" and e["value_num"] is not None
        )
        soc_pts = sorted(
            (float(e["t_s"]) - t_prop0, float(e["value_num"]))
            for e in evs
            if e["kind"] == "soc" and e["value_num"] is not None
        )

        # NIBP readings (mean, sys, dia).
        nm = nums["nibp_mean"]
        ns = nums["nibp_sys"]
        nd = nums["nibp_dia"]
        nibp_valid = np.isfinite(nm) & (nm >= 35.0) & (nm <= 180.0)
        bp_t = t_rel[nibp_valid]
        bp_map = nm[nibp_valid]
        bp_sbp = np.where(np.isfinite(ns[nibp_valid]) & (ns[nibp_valid] >= 50.0) & (ns[nibp_valid] <= 260.0), ns[nibp_valid], np.nan)
        bp_dbp = np.where(np.isfinite(nd[nibp_valid]) & (nd[nibp_valid] >= 20.0) & (nd[nibp_valid] <= 160.0), nd[nibp_valid], np.nan)

        strict_pre = (bp_t >= -300.0) & (bp_t < 0.0) & (bp_map >= 50.0) & (bp_map <= 150.0)
        cuff_pre = (bp_t >= -300.0) & (bp_t <= 30.0) & (bp_map >= 50.0) & (bp_map <= 150.0)
        chosen_pre = strict_pre if baseline_window == "strict" else cuff_pre

        has_strict_pre_nibp = bool(strict_pre.any())
        has_cuff_pre_nibp = bool(cuff_pre.any())
        if chosen_pre.any():
            baseline_map = float(bp_map[chosen_pre][-1])
            t_pre_bp_s = float(bp_t[chosen_pre][-1])
            post_mask = bp_t >= max(60.0, t_pre_bp_s + 30.0)
            has_map_eval = bool(post_mask.any())
        else:
            baseline_map = 90.0
            t_pre_bp_s = float("nan")
            has_map_eval = False

        # ECG HR (fallback to PLETH_HR where ECG_HR is NaN).
        ecg_hr = nums["ecg_hr"]
        pleth_hr = nums["pleth_hr"]
        hr_comb = np.where(np.isfinite(ecg_hr), ecg_hr, pleth_hr)
        hr_valid = np.isfinite(hr_comb) & (hr_comb >= 30.0) & (hr_comb <= 180.0)
        hr_t = t_rel[hr_valid]
        hr_v = hr_comb[hr_valid]
        pre_hr = (hr_t >= -120.0) & (hr_t < 0.0) & (hr_v >= 40.0) & (hr_v <= 140.0)
        if pre_hr.sum() >= 3:
            baseline_hr = float(np.median(hr_v[pre_hr]))
            has_hr_eval = bool((hr_t >= 60.0).sum() >= 30)
        else:
            baseline_hr = 70.0
            has_hr_eval = False

        # ECG-derived RR.
        rr_raw = nums["rr"]
        rr_valid = np.isfinite(rr_raw) & (rr_raw >= 0.0) & (rr_raw <= 45.0)
        rr_t = t_rel[rr_valid]
        rr_v = rr_raw[rr_valid]
        pre_rr = (rr_t >= -120.0) & (rr_t < 0.0) & (rr_v >= 6.0) & (rr_v <= 35.0)
        if pre_rr.sum() >= 3:
            baseline_rr_obs = float(np.median(rr_v[pre_rr]))
            has_rr_eval = bool((rr_t >= 60.0).sum() >= 30)
        else:
            baseline_rr_obs = 12.0
            has_rr_eval = False

        # SpO2.
        sp_raw = nums["spo2"]
        sp_valid = np.isfinite(sp_raw) & (sp_raw >= 50.0) & (sp_raw <= 100.0)
        sp_t = t_rel[sp_valid]
        sp_v = sp_raw[sp_valid]
        pre_sp = (sp_t >= -120.0) & (sp_t < 0.0) & (sp_v >= 80.0) & (sp_v <= 100.0)
        if pre_sp.sum() >= 3:
            baseline_spo2 = float(np.median(sp_v[pre_sp]))
            has_spo2_eval = bool((sp_t >= 60.0).sum() >= 30)
        else:
            baseline_spo2 = float("nan")
            has_spo2_eval = False

        tasks.append(
            {
                "subject": subj,
                "t_prop0": float(t_prop0),
                "t_record_end": t_record_end,
                "prop_boluses": prop_boluses,
                "endo_intervals": endo_intervals,
                "moaas_t": [p[0] for p in moaas_pts],
                "moaas_v": [p[1] for p in moaas_pts],
                "soc_t": [p[0] for p in soc_pts],
                "soc_v": [p[1] for p in soc_pts],
                "bp_t": bp_t.tolist(),
                "bp_map": bp_map.tolist(),
                "bp_sbp": bp_sbp.tolist(),
                "bp_dbp": bp_dbp.tolist(),
                "hr_t": hr_t.tolist(),
                "hr_v": hr_v.tolist(),
                "rr_t": rr_t.tolist(),
                "rr_v": rr_v.tolist(),
                "sp_t": sp_t.tolist(),
                "sp_v": sp_v.tolist(),
                "baseline_window": baseline_window,
                "nibp_max_pre_s": nibp_max_pre_s,
                "has_strict_pre_nibp": has_strict_pre_nibp,
                "has_cuff_pre_nibp": has_cuff_pre_nibp,
                "has_map_eval": has_map_eval,
                "baseline_map": baseline_map,
                "t_pre_bp_s": t_pre_bp_s,
                "has_hr_eval": has_hr_eval,
                "baseline_hr": baseline_hr,
                "has_rr_eval": has_rr_eval,
                "baseline_rr_obs": baseline_rr_obs,
                "use_observed_baseline_rr": bool(use_observed_baseline_rr),
                "has_spo2_eval": has_spo2_eval,
                "baseline_spo2": baseline_spo2,
                "fio2": float(fio2),
                "bolus_dur_s": float(bolus_dur_s),
                "endoscopy_stimulus": endoscopy_stimulus,
                "position": (
                    "left_lateral"
                    if (position_mode == "clinical" and not bool(subj["is_bronchoscopy"]))
                    else "supine"
                ),
            }
        )

    return tasks, len(subjects), exclusions


def _simulate_case(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker: run headless frozen-parameter AnaSim propofol sedation replay for one DOSE-I subject."""
    subj = payload["subject"]
    prop_boluses: list[tuple[float, float]] = [(float(t), float(d)) for t, d in payload["prop_boluses"]]
    endo_intervals: list[tuple[float, float]] = [(float(a), float(b)) for a, b in payload["endo_intervals"]]
    t_record_end = float(payload["t_record_end"])
    baseline_map = float(payload["baseline_map"])
    baseline_hr = float(payload["baseline_hr"])
    baseline_rr_obs = float(payload["baseline_rr_obs"])
    use_obs_rr = bool(payload["use_observed_baseline_rr"])
    fio2 = float(payload["fio2"])
    bolus_dur_s = float(payload["bolus_dur_s"])
    endo_stim = str(payload["endoscopy_stimulus"])

    b_rr = float(np.clip(baseline_rr_obs, 8.0, 28.0)) if (use_obs_rr and payload["has_rr_eval"]) else 12.0
    pat = patient_from_dose_i(
        subj,
        baseline_map=baseline_map,
        baseline_hr=baseline_hr,
        baseline_rr=b_rr,
        position=str(payload.get("position", "supine")),
    )
    eng = SimulationEngine(
        pat,
        SimulationConfig(
            mode="awake",
            concomitant_opioids=False,
            sevoflurane_enabled=False,
            rng_seed=1,
            maintenance_fluid_ml_hr=DEFAULT_MAINTENANCE_FLUID_ML_HR,
        ),
    )
    eng.start()
    if fio2 <= 0.215:
        eng.set_airway_mode("None")
    else:
        eng.set_airway_mode("Mask")
        # Open APL valve (p_max=0) so spontaneous breathing receives supplemental O2 with zero CPAP.
        eng.set_bag_mask_ventilation(False, p_max=0.0)
        o2_flow = float(np.clip(6.0 * (fio2 - 0.21) / 0.79, 0.2, 6.0))
        air_flow = max(0.0, 6.0 - o2_flow)
        eng.set_fgf(o2_flow, air_flow)

    t_sim_start = -60.0
    t_sim_end = float(math.ceil(t_record_end) + 10.0)
    grid = np.arange(t_sim_start, t_sim_end + 1.0, 1.0, dtype=float)

    prop_rate = np.zeros(len(grid), dtype=float)
    pending_boluses: list[tuple[float, float]] = []
    if bolus_dur_s > 0.0:
        for t_b, dose_mg in prop_boluses:
            mask = (grid >= t_b) & (grid < t_b + bolus_dur_s)
            if mask.any():
                prop_rate[mask] += dose_mg / float(mask.sum())
    else:
        pending_boluses = sorted(prop_boluses, key=lambda x: x[0])

    # Optional sustained disturbance toggle during Endoscopy intervals.
    stim_events: list[tuple[float, bool]] = []
    if endo_stim == "sustained":
        for a, b in endo_intervals:
            stim_events.append((a, True))
            stim_events.append((b, False))
        stim_events.sort(key=lambda x: x[0])

    mod_map = np.empty(len(grid), dtype=float)
    mod_sbp = np.empty(len(grid), dtype=float)
    mod_hr = np.empty(len(grid), dtype=float)
    mod_rr = np.empty(len(grid), dtype=float)
    mod_spo2 = np.empty(len(grid), dtype=float)
    mod_loc = np.empty(len(grid), dtype=float)
    mod_bis = np.empty(len(grid), dtype=float)
    mod_ce = np.empty(len(grid), dtype=float)

    def _snap(idx: int) -> None:
        mod_map[idx] = eng.state.map
        mod_sbp[idx] = eng.state.sbp
        mod_hr[idx] = eng.state.hr
        mod_rr[idx] = eng.state.rr
        mod_spo2[idx] = eng.state.spo2
        mod_loc[idx] = eng.state.loc
        mod_bis[idx] = eng.state.bis
        mod_ce[idx] = eng.state.propofol_ce

    _snap(0)
    for i in range(1, len(grid)):
        now = float(grid[i - 1])
        dt = float(grid[i] - grid[i - 1])
        while pending_boluses and pending_boluses[0][0] <= now:
            _, dose_mg = pending_boluses.pop(0)
            eng.give_drug_bolus("Propofol", dose_mg)
        while stim_events and stim_events[0][0] <= now:
            _, start_flag = stim_events.pop(0)
            if start_flag:
                eng.start_disturbance("stim_sustained_surgery")
            else:
                eng.stop_disturbance()
        if bolus_dur_s > 0.0:
            eng.infusion_rates["propofol"] = float(prop_rate[i - 1])
        step_headless(eng, dt)
        _snap(i)

    # --- 1. NIBP MAP & SBP scoring ---
    bp_t = np.asarray(payload["bp_t"], dtype=float)
    bp_map = np.asarray(payload["bp_map"], dtype=float)
    bp_sbp = np.asarray(payload["bp_sbp"], dtype=float)
    hr_t = np.asarray(payload["hr_t"], dtype=float)
    hr_v = np.asarray(payload["hr_v"], dtype=float)
    rr_t = np.asarray(payload["rr_t"], dtype=float)
    rr_v = np.asarray(payload["rr_v"], dtype=float)
    sp_t = np.asarray(payload["sp_t"], dtype=float)
    sp_v = np.asarray(payload["sp_v"], dtype=float)

    t_endo_first = endo_intervals[0][0] if endo_intervals else float("inf")
    t_endo_last = endo_intervals[-1][1] if endo_intervals else float("inf")

    mean_map_err = math.nan
    mean_map_err_stopped = math.nan
    mean_sbp_err = math.nan
    n_bp_eval = 0
    course: dict[str, tuple[float, float]] = {}
    window_err: dict[str, float] = {}
    window_err_stopped: dict[str, float] = {}

    if payload["has_map_eval"]:
        t_pre_bp_s = float(payload["t_pre_bp_s"])
        eval_mask = bp_t >= max(60.0, t_pre_bp_s + 30.0)
        if eval_mask.any():
            t_ev = bp_t[eval_mask]
            rec_map = bp_map[eval_mask]
            rec_sbp = bp_sbp[eval_mask]
            pred_map = cuff_model(t_ev, grid, mod_map)
            err_map = pred_map - rec_map
            n_bp_eval = len(err_map)
            mean_map_err = float(err_map.mean())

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
            stop_end = int(trigger[0]) + 1 if len(trigger) else len(err_map)
            err_map_s = err_map[:stop_end]
            t_ev_s = t_ev[:stop_end]
            mean_map_err_stopped = float(err_map_s.mean())

            sbp_ok = np.isfinite(rec_sbp)
            if sbp_ok.any():
                pred_sbp = cuff_model(t_ev[sbp_ok], grid, mod_sbp)
                mean_sbp_err = float((pred_sbp - rec_sbp[sbp_ok]).mean())

            rec_pct = 100.0 * (rec_map / baseline_map - 1.0)
            mod_pct = 100.0 * (pred_map / baseline_map - 1.0)
            win_masks: list[tuple[str, np.ndarray, np.ndarray]] = [
                ("1-5 min", (t_ev >= 60.0) & (t_ev < 300.0), (t_ev_s >= 60.0) & (t_ev_s < 300.0)),
                ("5-10 min", (t_ev >= 300.0) & (t_ev < 600.0), (t_ev_s >= 300.0) & (t_ev_s < 600.0)),
                ("10-20 min", (t_ev >= 600.0) & (t_ev < 1200.0), (t_ev_s >= 600.0) & (t_ev_s < 1200.0)),
                ("pre-endoscopy", (t_ev >= 60.0) & (t_ev < t_endo_first), (t_ev_s >= 60.0) & (t_ev_s < t_endo_first)),
                ("during endoscopy", _in_intervals(t_ev, endo_intervals), _in_intervals(t_ev_s, endo_intervals)),
                ("post-endoscopy", t_ev > t_endo_last, t_ev_s > t_endo_last),
            ]
            for label, m, ms in win_masks:
                if m.any():
                    course[label] = (float(rec_pct[m].mean()), float(mod_pct[m].mean()))
                    window_err[label] = float(err_map[m].mean())
                if ms.any():
                    window_err_stopped[label] = float(err_map_s[ms].mean())
            m10 = t_ev <= 600.0
            if m10.any():
                course["lowest in 10 min"] = (float(rec_pct[m10].min()), float(mod_pct[m10].min()))
            course["lowest overall"] = (float(rec_pct.min()), float(mod_pct.min()))

    # --- 2. ECG HR scoring ---
    mean_hr_err = math.nan
    hr_window_err: dict[str, float] = {}
    if payload["has_hr_eval"]:
        hm = hr_t >= 60.0
        if hm.any():
            h_t = hr_t[hm]
            h_err = np.interp(h_t, grid, mod_hr) - hr_v[hm]
            mean_hr_err = float(h_err.mean())
            for label, lo, hi in (("1-5 min", 60.0, 300.0), ("5-10 min", 300.0, 600.0), ("10-20 min", 600.0, 1200.0)):
                wm = (h_t >= lo) & (h_t < hi)
                if wm.any():
                    hr_window_err[label] = float(h_err[wm].mean())

    # --- 3. Spontaneous RR and SpO2 scoring ---
    mean_rr_err = math.nan
    mean_drr_err = math.nan
    if payload["has_rr_eval"]:
        rm = rr_t >= 60.0
        if rm.any():
            r_mod = np.interp(rr_t[rm], grid, mod_rr)
            r_obs = rr_v[rm]
            mean_rr_err = float((r_mod - r_obs).mean())
            mean_drr_err = float(((r_mod - b_rr) - (r_obs - baseline_rr_obs)).mean())

    mean_spo2_err = math.nan
    nadir_spo2_obs = math.nan
    nadir_spo2_mod = math.nan
    if payload["has_spo2_eval"]:
        sm = sp_t >= 60.0
        if sm.any():
            s_mod = np.interp(sp_t[sm], grid, mod_spo2)
            s_obs = sp_v[sm]
            mean_spo2_err = float((s_mod - s_obs).mean())
            nadir_spo2_obs = float(np.percentile(s_obs, 1.0))
            nadir_spo2_mod = float(np.percentile(s_mod, 1.0))

    # --- 4. Clinical consciousness (LOC vs MOAA/S <= 1 and SOC == 0) ---
    moaas_t = np.asarray(payload["moaas_t"], dtype=float)
    moaas_v = np.asarray(payload["moaas_v"], dtype=float)
    mo_post = moaas_t >= 0.0
    loc_brier = math.nan
    loc_cal_bias = math.nan
    loc_by_moaas: dict[int, float] = {}
    bis_by_moaas: dict[int, float] = {}
    moaas_pairs: list[tuple[int, float]] = []
    if mo_post.any():
        mt = moaas_t[mo_post]
        mv = moaas_v[mo_post]
        p_loc = np.interp(mt, grid, mod_loc)
        p_bis = np.interp(mt, grid, mod_bis)
        y_loc = (mv <= 1.5).astype(float)
        loc_brier = float(np.mean((p_loc - y_loc) ** 2))
        loc_cal_bias = float(np.mean(p_loc) - np.mean(y_loc))
        for lvl in (5, 4, 3, 2, 1):
            lm = np.abs(mv - lvl) < 0.25
            if lm.any():
                loc_by_moaas[lvl] = float(p_loc[lm].mean())
                bis_by_moaas[lvl] = float(p_bis[lm].mean())
        moaas_pairs = [(int(y), float(p)) for y, p in zip(y_loc, p_loc, strict=True)]

    soc_t = np.asarray(payload["soc_t"], dtype=float)
    soc_v = np.asarray(payload["soc_v"], dtype=float)
    obs_loc_times = soc_t[(soc_v < 0.5) & (soc_t >= 0.0)]
    obs_first_loc_s = float(obs_loc_times[0]) if len(obs_loc_times) else math.nan
    mod_loc_hits = np.flatnonzero((grid >= 0.0) & (mod_loc >= 0.5))
    mod_first_loc_s = float(grid[int(mod_loc_hits[0])]) if len(mod_loc_hits) else math.nan
    loc_onset_err_s = (
        mod_first_loc_s - obs_first_loc_s
        if (math.isfinite(obs_first_loc_s) and math.isfinite(mod_first_loc_s))
        else math.nan
    )

    return {
        "subject_id": subj["subject_id"],
        "age": float(subj["age"]),
        "bmi": float(subj["bmi"]),
        "sex": str(subj["sex"]),
        "asa": int(subj["asa"]),
        "drugs_bblocker": bool(subj["drugs_bblocker"]),
        "drugs_opioids": bool(subj["drugs_opioids"]),
        "conditions_sas": bool(subj["conditions_sas"]),
        "conditions_chf": bool(subj["conditions_chf"]),
        "is_bronchoscopy": bool(subj["is_bronchoscopy"]),
        "has_strict_pre_nibp": bool(payload["has_strict_pre_nibp"]),
        "has_cuff_pre_nibp": bool(payload["has_cuff_pre_nibp"]),
        "has_map_eval": bool(payload["has_map_eval"]) and n_bp_eval > 0,
        "has_hr_eval": bool(payload["has_hr_eval"]) and math.isfinite(mean_hr_err),
        "has_rr_eval": bool(payload["has_rr_eval"]) and math.isfinite(mean_rr_err),
        "has_spo2_eval": bool(payload["has_spo2_eval"]) and math.isfinite(mean_spo2_err),
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "baseline_rr_obs": baseline_rr_obs,
        "total_propofol_mg": float(sum(d for _, d in prop_boluses)),
        "n_boluses": len(prop_boluses),
        "n_bp_eval": n_bp_eval,
        "mean_map_err": mean_map_err,
        "mean_map_err_stopped": mean_map_err_stopped,
        "mean_sbp_err": mean_sbp_err,
        "mean_hr_err": mean_hr_err,
        "hr_window_err": hr_window_err,
        "mean_rr_err": mean_rr_err,
        "mean_drr_err": mean_drr_err,
        "mean_spo2_err": mean_spo2_err,
        "nadir_spo2_obs": nadir_spo2_obs,
        "nadir_spo2_mod": nadir_spo2_mod,
        "loc_brier": loc_brier,
        "loc_cal_bias": loc_cal_bias,
        "loc_by_moaas": loc_by_moaas,
        "bis_by_moaas": bis_by_moaas,
        "moaas_pairs": moaas_pairs,
        "obs_first_loc_s": obs_first_loc_s,
        "mod_first_loc_s": mod_first_loc_s,
        "loc_onset_err_s": loc_onset_err_s,
        "course": course,
        "window_err": window_err,
        "window_err_stopped": window_err_stopped,
    }


def format_dry_run_summary(
    tasks: list[dict[str, Any]],
    n_total: int,
    exclusions: Counter[str],
    *,
    baseline_window: str,
    fio2: float,
    endoscopy_stimulus: str,
) -> str:
    """Format cohort eligibility, demographics, dosing, and monitoring summary (no simulation)."""
    map_tasks = [t for t in tasks if t["has_map_eval"]]
    strict_tasks = [t for t in tasks if t["has_strict_pre_nibp"]]
    cuff_tasks = [t for t in tasks if t["has_cuff_pre_nibp"]]
    hr_tasks = [t for t in tasks if t["has_hr_eval"]]
    rr_tasks = [t for t in tasks if t["has_rr_eval"]]
    sp_tasks = [t for t in tasks if t["has_spo2_eval"]]

    def _demo_block(label: str, sub: list[dict[str, Any]]) -> list[str]:
        if not sub:
            return [f"  {label}: n=0"]
        ages = [float(t["subject"]["age"]) for t in sub]
        bmis = [float(t["subject"]["bmi"]) for t in sub]
        wts = [float(t["subject"]["weight_kg"]) for t in sub]
        sexes = Counter(str(t["subject"]["sex"]) for t in sub)
        asas = Counter(int(t["subject"]["asa"]) for t in sub)
        first_prop = [float(t["prop_boluses"][0][1]) for t in sub]
        tot_prop = [float(sum(d for _, d in t["prop_boluses"])) for t in sub]
        n_bol = [len(t["prop_boluses"]) for t in sub]
        bb = sum(1 for t in sub if t["subject"]["drugs_bblocker"])
        op = sum(1 for t in sub if t["subject"]["drugs_opioids"])
        chf = sum(1 for t in sub if t["subject"]["conditions_chf"])
        sas = sum(1 for t in sub if t["subject"]["conditions_sas"])
        bronch = sum(1 for t in sub if t["subject"]["is_bronchoscopy"])
        return [
            f"  {label} (n={len(sub)}):",
            f"    Age: {fmt_med_iqr(median_iqr(ages), 1, ' y')} | Weight: {fmt_med_iqr(median_iqr(wts), 1, ' kg')} | BMI: {fmt_med_iqr(median_iqr(bmis), 1, ' kg/m²')}",
            f"    Sex: {dict(sexes)} | ASA: {dict(sorted(asas.items()))} | GI={len(sub) - bronch}, Bronch/EBUS={bronch}",
            f"    Home meds/dx: beta-blocker={bb}, chronic opioid={op}, SAS={sas}, CHF(NYHA III-IV)={chf}",
            f"    Propofol: first bolus {fmt_med_iqr(median_iqr(first_prop), 0, ' mg')}, total {fmt_med_iqr(median_iqr(tot_prop), 0, ' mg')}, boluses/case {fmt_med_iqr(median_iqr(n_bol), 0)}",
        ]

    lines = [
        "=== DOSE-I External Validation — DRY RUN (NO SIMULATION EXECUTED) ===",
        f"Total records in cache: {n_total} | Eligible in-domain no-PARA subjects: {len(tasks)}",
        f"Config: baseline_window={baseline_window}, fio2={fio2:.2f}, endoscopy_stimulus={endoscopy_stimulus}",
        f"Exclusions: {dict(sorted(exclusions.items()))}",
        "",
        "Outcome eligibility counts:",
        f"  NIBP MAP ({baseline_window} baseline + post >=60s): {len(map_tasks)} "
        f"(strict <0s pre-drug: {len(strict_tasks)}, cuff <=+30s: {len(cuff_tasks)})",
        f"  ECG/Pleth HR (pre + >=30s post): {len(hr_tasks)}/{len(tasks)}",
        f"  ECG-derived RR (pre + >=30s post): {len(rr_tasks)}/{len(tasks)}",
        f"  Pulse oximetry SpO2 (pre + >=30s post): {len(sp_tasks)}/{len(tasks)}",
        f"  MOAA/S assessments present: {sum(1 for t in tasks if t['moaas_t'])}/{len(tasks)} "
        f"(SOC/LOC transition present: {sum(1 for t in tasks if any(v < 0.5 for v in t['soc_v']))}/{len(tasks)})",
        "",
        "Cohort summaries:",
        *_demo_block("All eligible subjects", tasks),
        *_demo_block(f"NIBP MAP-eligible ({baseline_window})", map_tasks),
    ]
    if map_tasks:
        b_maps = [t["baseline_map"] for t in map_tasks]
        n_post = [
            sum(1 for x in t["bp_t"] if x >= max(60.0, float(t["t_pre_bp_s"]) + 30.0))
            for t in map_tasks
        ]
        lines.append(
            f"    Baseline MAP: {fmt_med_iqr(median_iqr(b_maps), 1, ' mmHg')} | "
            f"Post-drug NIBP readings/subject: {fmt_med_iqr(median_iqr(n_post), 0)}"
        )
    lines.append("\nDry-run complete: zero AnaSim simulations were run.")
    return "\n".join(lines)


def _format_report(
    results: list[dict[str, Any]],
    n_total: int,
    exclusions: Counter[str],
    *,
    baseline_window: str,
    fio2: float,
    bolus_dur_s: float,
    endoscopy_stimulus: str,
    use_observed_baseline_rr: bool,
    position_mode: str,
) -> tuple[list[str], dict[str, Any]]:
    map_res = [r for r in results if r["has_map_eval"]]
    hr_res = [r for r in results if r["has_hr_eval"]]
    rr_res = [r for r in results if r["has_rr_eval"]]
    sp_res = [r for r in results if r["has_spo2_eval"]]
    pos_desc = (
        "left lateral decubitus for GI endoscopy and supine for bronchoscopy/EBUS"
        if position_mode == "clinical"
        else "supine for all procedures"
    )

    lines = [
        "# DOSE-I external validation: opioid-free propofol procedural sedation",
        "",
        f"Generated {utc_date()}. Frozen AnaSim parameters (no refitting on DOSE-I).",
        "",
        "## Methods",
        "",
        "Replays adult gastrointestinal and bronchoscopic procedural sedation recordings inside AnaSim's",
        "supported domain (age 18-85, weight 50-200 kg, height 150-200 cm, BMI 18-60 kg/m², excluding",
        "propofol extravasation `PARA`) using recorded propofol bolus timestamps (`concomitant_opioids=False`,",
        f"`sevoflurane_enabled=False`, spontaneous breathing on assumed FiO2={fio2:.2f} with zero CPAP,",
        f"positioning={pos_desc}, bolus duration={bolus_dur_s:.0f} s, endoscopy stimulus=`{endoscopy_stimulus}`,",
        f"baseline NIBP criterion=`{baseline_window}`, observed baseline RR={use_observed_baseline_rr}).",
        "NIBP readings are compared against model MAP averaged over the preceding 40 s cuff window,",
        "both unstopped and censored at VitalDB's stop rule (`MAP < 65`, `SBP < 90`, or `HR < 45`).",
        "EtCO2 and proprietary Medtronic BIS are not recorded in DOSE-I; clinical sedation depth is",
        "evaluated via `SimulationState.loc` against bedside MOAA/S <= 1 and SOC = 0 transitions.",
        "",
        f"Total DOSE-I records: {n_total}. Eligible in-domain no-PARA subjects: {len(results)}.",
        f"Evaluated: NIBP MAP {len(map_res)}, HR {len(hr_res)}, RR {len(rr_res)}, SpO2 {len(sp_res)}.",
        "",
        f"## Hemodynamics: NIBP MAP and ECG HR (MAP n={len(map_res)}, HR n={len(hr_res)})",
        "",
        "| Subgroup | n (MAP) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | SBP err (mmHg) | n (HR) | HR err (bpm) |",
        "|---|---:|---|---|---|---:|---|",
    ]

    def _add_hemo_row(label: str, pred: Any) -> None:
        m_sub = [r for r in map_res if pred(r)]
        h_sub = [r for r in hr_res if pred(r)]
        if len(m_sub) < 3 and len(h_sub) < 3:
            return
        m_all = fmt_mean_ci(mean_ci([r["mean_map_err"] for r in m_sub])) if len(m_sub) >= 3 else "-"
        m_stp = fmt_mean_ci(mean_ci([r["mean_map_err_stopped"] for r in m_sub])) if len(m_sub) >= 3 else "-"
        s_all = fmt_mean_ci(mean_ci([r["mean_sbp_err"] for r in m_sub if math.isfinite(r["mean_sbp_err"])])) if len(m_sub) >= 3 else "-"
        h_all = fmt_mean_ci(mean_ci([r["mean_hr_err"] for r in h_sub])) if len(h_sub) >= 3 else "-"
        lines.append(f"| {label} | {len(m_sub)} | {m_all} | {m_stp} | {s_all} | {len(h_sub)} | {h_all} |")

    _add_hemo_row("All", lambda r: True)
    _add_hemo_row("Strict pre-drug NIBP (<0 s)", lambda r: r["has_strict_pre_nibp"])
    _add_hemo_row("No beta-blocker", lambda r: not r["drugs_bblocker"])
    _add_hemo_row("Chronic beta-blocker", lambda r: r["drugs_bblocker"])
    _add_hemo_row("No chronic opioid", lambda r: not r["drugs_opioids"])
    _add_hemo_row("Chronic home opioid", lambda r: r["drugs_opioids"])
    _add_hemo_row("Age under 50", lambda r: r["age"] < 50)
    _add_hemo_row("Age 50-64", lambda r: 50 <= r["age"] < 65)
    _add_hemo_row("Age 65-74", lambda r: 65 <= r["age"] < 75)
    _add_hemo_row("Age 75 and over", lambda r: r["age"] >= 75)
    _add_hemo_row("BMI under 25", lambda r: r["bmi"] < 25)
    _add_hemo_row("BMI 25-29.9", lambda r: 25 <= r["bmi"] < 30)
    _add_hemo_row("BMI 30 and over", lambda r: r["bmi"] >= 30)
    _add_hemo_row("ASA 1-2", lambda r: r["asa"] <= 2)
    _add_hemo_row("ASA 3", lambda r: r["asa"] >= 3)
    _add_hemo_row("GI endoscopy", lambda r: not r["is_bronchoscopy"])
    _add_hemo_row("Bronchoscopy / EBUS", lambda r: r["is_bronchoscopy"])

    lines.extend(
        [
            "",
            "Time-course change in MAP from baseline (median, IQR) and window MAP error (model minus recorded):",
            "",
            "| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for key in (
        "pre-endoscopy",
        "1-5 min",
        "5-10 min",
        "10-20 min",
        "during endoscopy",
        "post-endoscopy",
        "lowest in 10 min",
        "lowest overall",
    ):
        pairs = [r["course"][key] for r in map_res if key in r["course"]]
        errs = [r["window_err"][key] for r in map_res if key in r["window_err"]]
        errs_s = [r["window_err_stopped"][key] for r in map_res if key in r["window_err_stopped"]]
        if not pairs:
            continue
        arr = np.asarray(pairs, dtype=float)
        rec_s = fmt_med_iqr(median_iqr(arr[:, 0]), digits=0, suffix="%")
        mod_s = fmt_med_iqr(median_iqr(arr[:, 1]), digits=0, suffix="%")
        err_s = fmt_mean_ci(mean_ci(errs)) if errs else "-"
        err_stp_s = fmt_mean_ci(mean_ci(errs_s)) if errs_s else "-"
        lines.append(f"| {key} | {len(pairs)} | {rec_s} | {mod_s} | {err_s} | {err_stp_s} |")

    # --- Clinical consciousness (LOC vs MOAA/S / SOC) ---
    all_pairs = [p for r in results for p in r["moaas_pairs"]]
    y_all = np.asarray([p[0] for p in all_pairs], dtype=float) if all_pairs else np.array([])
    p_all = np.asarray([p[1] for p in all_pairs], dtype=float) if all_pairs else np.array([])
    auroc_loc = _binary_auroc(y_all, p_all) if len(all_pairs) else math.nan
    brier_vals = [r["loc_brier"] for r in results if math.isfinite(r["loc_brier"])]
    cal_vals = [r["loc_cal_bias"] for r in results if math.isfinite(r["loc_cal_bias"])]
    onset_errs = [r["loc_onset_err_s"] for r in results if math.isfinite(r["loc_onset_err_s"])]

    lines.extend(
        [
            "",
            f"## Sedation depth: P(LOC) vs MOAA/S <= 1 and SOC transitions (n={len(results)})",
            "",
            f"- Pooled AUROC (`SimulationState.loc` vs `MOAA/S <= 1`, {len(all_pairs)} assessments): {auroc_loc:.3f}" if math.isfinite(auroc_loc) else "- Pooled AUROC: -",
            f"- Subject-level Brier score: {fmt_mean_ci(mean_ci(brier_vals), digits=3)} | calibration bias (pred - obs): {fmt_mean_ci(mean_ci(cal_vals), digits=3)}",
            f"- First LOC onset error (model `loc >= 0.5` minus recorded `SOC = 0`, n={len(onset_errs)}): {fmt_mean_ci(mean_ci(onset_errs), digits=1)} s (median {fmt_med_iqr(median_iqr(onset_errs), digits=0, suffix=' s')})",
            "",
            "| MOAA/S level | Subjects | Mean model P(LOC) | Mean model BIS |",
            "|---|---:|---|---|",
        ]
    )
    for lvl in (5, 4, 3, 2, 1):
        lv_loc = [r["loc_by_moaas"][lvl] for r in results if lvl in r["loc_by_moaas"]]
        lv_bis = [r["bis_by_moaas"][lvl] for r in results if lvl in r["bis_by_moaas"]]
        if lv_loc:
            lines.append(
                f"| MOAA/S {lvl} | {len(lv_loc)} | {fmt_mean_ci(mean_ci(lv_loc), digits=2)} | "
                f"{fmt_mean_ci(mean_ci(lv_bis), digits=1)} |"
            )

    # --- Spontaneous respiration (RR and SpO2) ---
    rr_errs = [r["mean_rr_err"] for r in rr_res]
    drr_errs = [r["mean_drr_err"] for r in rr_res]
    sp_errs = [r["mean_spo2_err"] for r in sp_res]
    sp_nadir_obs = [r["nadir_spo2_obs"] for r in sp_res if math.isfinite(r["nadir_spo2_obs"])]
    sp_nadir_mod = [r["nadir_spo2_mod"] for r in sp_res if math.isfinite(r["nadir_spo2_mod"])]
    lines.extend(
        [
            "",
            f"## Spontaneous ventilation and oxygenation (RR n={len(rr_res)}, SpO2 n={len(sp_res)})",
            "",
            f"- RR error (model minus ECG-derived RR): {fmt_mean_ci(mean_ci(rr_errs))} /min; delta-from-baseline RR error: {fmt_mean_ci(mean_ci(drr_errs))} /min.",
            f"- SpO2 error (model at FiO2={fio2:.2f} minus recorded): {fmt_mean_ci(mean_ci(sp_errs))} %; "
            f"1st-percentile SpO2 median observed {fmt_med_iqr(median_iqr(sp_nadir_obs), 1, '%')} vs model {fmt_med_iqr(median_iqr(sp_nadir_mod), 1, '%')}.",
            "",
            "## Exclusions during cohort screening",
            "",
        ]
    )
    for reason, cnt in sorted(exclusions.items()):
        lines.append(f"- {reason}: {cnt}")
    lines.extend(["", SOURCE])

    payload = {
        "generated": utc_date(),
        "config": {
            "baseline_window": baseline_window,
            "fio2": fio2,
            "bolus_dur_s": bolus_dur_s,
            "endoscopy_stimulus": endoscopy_stimulus,
            "use_observed_baseline_rr": use_observed_baseline_rr,
            "position_mode": position_mode,
        },
        "counts": {
            "total": n_total,
            "eligible": len(results),
            "map": len(map_res),
            "hr": len(hr_res),
            "rr": len(rr_res),
            "spo2": len(sp_res),
        },
        "metrics": {
            "map_err_all": mean_ci([r["mean_map_err"] for r in map_res]),
            "map_err_stopped": mean_ci([r["mean_map_err_stopped"] for r in map_res]),
            "sbp_err_all": mean_ci([r["mean_sbp_err"] for r in map_res if math.isfinite(r["mean_sbp_err"])]),
            "hr_err": mean_ci([r["mean_hr_err"] for r in hr_res]),
            "rr_err": mean_ci(rr_errs),
            "drr_err": mean_ci(drr_errs),
            "spo2_err": mean_ci(sp_errs),
            "loc_auroc": auroc_loc,
            "loc_brier": mean_ci(brier_vals),
            "loc_cal_bias": mean_ci(cal_vals),
            "loc_onset_err_s": mean_ci(onset_errs),
            "window_err": {
                k: mean_ci([r["window_err"][k] for r in map_res if k in r["window_err"]])
                for k in ("pre-endoscopy", "1-5 min", "5-10 min", "10-20 min", "during endoscopy", "post-endoscopy")
                if any(k in r["window_err"] for r in map_res)
            },
            "window_err_stopped": {
                k: mean_ci([r["window_err_stopped"][k] for r in map_res if k in r["window_err_stopped"]])
                for k in ("pre-endoscopy", "1-5 min", "5-10 min", "10-20 min", "during endoscopy", "post-endoscopy")
                if any(k in r["window_err_stopped"] for r in map_res)
            },
        },
        "exclusions": dict(exclusions),
    }
    return lines, payload


def run(
    *,
    cache_dir: Path = CACHE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = RESULTS_DIR,
    baseline_window: str = "strict",
    exclude_chf: bool = False,
    exclude_chronic_opioids: bool = False,
    fio2: float = DEFAULT_FIO2,
    bolus_dur_s: float = 0.0,
    endoscopy_stimulus: str = "none",
    use_observed_baseline_rr: bool = True,
    position_mode: str = "clinical",
    workers: int = DEFAULT_WORKERS,
    stem: str = "dose_i_sedation",
    dry_run: bool = False,
) -> dict[str, Any]:
    tasks, n_total, exclusions = collect_sedation_tasks(
        cache_dir=cache_dir,
        raw_dir=raw_dir,
        baseline_window=baseline_window,
        exclude_chf=exclude_chf,
        exclude_chronic_opioids=exclude_chronic_opioids,
        fio2=fio2,
        bolus_dur_s=bolus_dur_s,
        endoscopy_stimulus=endoscopy_stimulus,
        use_observed_baseline_rr=use_observed_baseline_rr,
        position_mode=position_mode,
    )
    if dry_run:
        summary_text = format_dry_run_summary(
            tasks,
            n_total,
            exclusions,
            baseline_window=baseline_window,
            fio2=fio2,
            endoscopy_stimulus=endoscopy_stimulus,
        )
        print(summary_text)
        return {
            "dry_run": True,
            "total": n_total,
            "eligible": len(tasks),
            "map_eligible": sum(1 for t in tasks if t["has_map_eval"]),
            "hr_eligible": sum(1 for t in tasks if t["has_hr_eval"]),
            "rr_eligible": sum(1 for t in tasks if t["has_rr_eval"]),
            "spo2_eligible": sum(1 for t in tasks if t["has_spo2_eval"]),
            "exclusions": dict(exclusions),
        }

    results: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_simulate_case, tasks, chunksize=4):
                results.append(res)
    else:
        for t in tasks:
            results.append(_simulate_case(t))

    lines, payload = _format_report(
        results,
        n_total,
        exclusions,
        baseline_window=baseline_window,
        fio2=fio2,
        bolus_dur_s=bolus_dur_s,
        endoscopy_stimulus=endoscopy_stimulus,
        use_observed_baseline_rr=use_observed_baseline_rr,
        position_mode=position_mode,
    )
    write_results(stem, lines, payload, output_dir=output_dir)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="DOSE-I external propofol sedation validation.")
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--baseline-window", choices=("strict", "cuff"), default="strict")
    parser.add_argument("--exclude-chf", action="store_true")
    parser.add_argument("--exclude-chronic-opioids", action="store_true")
    parser.add_argument("--fio2", type=float, default=DEFAULT_FIO2)
    parser.add_argument("--bolus-dur-s", type=float, default=0.0)
    parser.add_argument("--endoscopy-stimulus", choices=("none", "sustained"), default="none")
    parser.add_argument("--default-baseline-rr", action="store_true", help="Use AnaSim default 12/min instead of pre-drug ECG RR.")
    parser.add_argument(
        "--position-mode",
        choices=("clinical", "supine"),
        default="clinical",
        help="Patient position mapping: clinical (left_lateral GI endoscopy, supine bronchoscopy) or all supine.",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--stem", type=str, default="dose_i_sedation")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse cohort inputs and print eligibility/demographics/dosing summary without running AnaSim.",
    )
    args = parser.parse_args()
    out = run(
        cache_dir=args.cache,
        raw_dir=args.raw_dir,
        output_dir=args.output,
        baseline_window=args.baseline_window,
        exclude_chf=args.exclude_chf,
        exclude_chronic_opioids=args.exclude_chronic_opioids,
        fio2=args.fio2,
        bolus_dur_s=args.bolus_dur_s,
        endoscopy_stimulus=args.endoscopy_stimulus,
        use_observed_baseline_rr=not args.default_baseline_rr,
        position_mode=args.position_mode,
        workers=args.workers,
        stem=args.stem,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"Wrote {args.stem} report: counts={out['counts']}")


if __name__ == "__main__":
    main()
