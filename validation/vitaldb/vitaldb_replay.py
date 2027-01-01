"""Shared VitalDB delivery validation, engine replay, cuff scoring, and CV helpers."""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from anasim.core.engine import SimulationEngine
from anasim.core.monitors import BIS_DISPLAY_TAU_S
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pd import BISModel
from anasim.patient.pd import anesthesia as anesthesia_pd
from anasim.patient.pk_models import PropofolPKEleveld
from anasim.physiology import disturbances, hemodynamics
from validation.stats import fmt_mean_ci as _fmt_mean_ci
from validation.stats import mean_ci as _stats_mean_ci
from validation.stats import write_json_atomic
from validation.vitaldb import vitaldb_data
from validation.vitaldb.vitaldb_data import (
    CACHE,
    DEFAULT_WORKERS,
    REMI_RATES,
    REMI_UG_PER_ML,
    SOURCE,
    VASOACTIVE,
    Excluded,
    amount,
    covered,
    delivered_volume,
    domain_cases,
    held,
    is_track_cached,
    kfold_splits,
    numeric_track,
    optional_float,
    patient_from_case,
    time_grid,
)

INDUCTION_VENT_TRACKS: tuple[str, ...] = (
    "Primus/SET_TV_L",
    "Primus/SET_INTER_PEEP",
    "Primus/TV",
    "Primus/PPLAT_MBAR",
    "Primus/PEEP_MBAR",
    "Primus/RR_CO2",
)

SAMPLE_SECONDS = 5.0
SQI_MIN = 90.0
PHASE_MIN_SECONDS = 60.0
TIVA_TRACKS = [
    "Orchestra/PPF20_RATE", "Orchestra/PPF20_VOL", "BIS/BIS",
    "BIS/SQI", "Primus/MAC", "Primus/FIN2O",
]
# Clinical replays use the VitalDB-fitted intubation response.
INTUBATION_PROFILE = "stim_intubation_clinical"
CUFF_WINDOW_S = 40.0  # An oscillometric reading posts at the end of cuff deflation
STOP = (65.0, 90.0, 45.0)  # MAP, SBP, and HR below which treatment could follow
SENSITIVITY = (70.0, 100.0, 45.0)
PERIODS = ((0.0, 600.0), (600.0, np.inf))  # Seconds after propofol onset
BOOTSTRAP = 500
COURSE = (
    ("1-2 min", 60.0, 120.0),
    ("2-5 min", 120.0, 300.0),
    ("5-10 min", 300.0, 600.0),
    ("6-10 min", 360.0, 600.0),
)

__all__ = [
    "BOOTSTRAP",
    "COURSE",
    "CUFF_WINDOW_S",
    "INDUCTION_VENT_TRACKS",
    "INTUBATION_PROFILE",
    "PERIODS",
    "PHASE_MIN_SECONDS",
    "REMI_RATES",
    "REMI_UG_PER_ML",
    "SAMPLE_SECONDS",
    "SENSITIVITY",
    "SOURCE",
    "SQI_MIN",
    "STOP",
    "TIVA_TRACKS",
    "VASOACTIVE",
    "RecordedSevo",
    "amount",
    "apply_hemo_override",
    "check_induction_volume_integrity",
    "course",
    "course_table",
    "cuff_model",
    "cv_grid_lines",
    "cv_hemodynamic_grid",
    "cv_hemodynamic_stability",
    "cv_stability_lines",
    "delivered_volume_zeropad",
    "delivery",
    "estimate",
    "expand_override_grid",
    "fit",
    "gas_clean_end",
    "has_desflurane",
    "hemo_period_line",
    "hemo_subgroup_rows",
    "hemo_summary_table_lines",
    "hemo_worker_init",
    "induction_only_mode",
    "induction_ventilation_profile",
    "is_base_hemo_case",
    "is_sevo_anesthetic",
    "is_tiva_anesthetic",
    "maint_open_supine_only",
    "mean_ci",
    "pre_anesthetic_baseline",
    "pre_induction",
    "prepare_anesthetic_replay",
    "procedure",
    "readings",
    "remifentanil_onset",
    "replay_propofol",
    "report_footer",
    "report_header",
    "rule_stats",
    "run_hemo_cli",
    "run_hemo_pool",
    "run_hemodynamic_replay",
    "score_cuff_summary",
    "series_gap_free_end",
    "step_headless",
    "surgery_subgroup_table_lines",
    "tiva_eligible",
    "treated",
    "unwrap_syringe_volume",
    "window_medians",
]

_VASOACTIVE_AND_DEX: tuple[str, ...] = (*VASOACTIVE, "DEX2", "DEX4")


def is_base_hemo_case(
    case: dict[str, str],
    tracks: dict[str, str],
    *,
    excluded_infusions: Sequence[str] = _VASOACTIVE_AND_DEX,
    max_ebl: float = 500.0,
    asa_levels: Sequence[str] = ("1", "2", "3"),
) -> bool:
    """Common VitalDB hemodynamic screen for infusions, transfusion, blood loss, airway, ASA, and HTN."""
    return (
        not any(f"Orchestra/{drug}_RATE" in tracks for drug in excluded_infusions)
        and not str(case.get("lmasize", "")).strip()
        and amount(case, "intraop_rbc") == 0
        and amount(case, "intraop_ffp") == 0
        and amount(case, "intraop_ebl") <= max_ebl
        and case["asa"] in asa_levels
        and case["preop_htn"] in ("0", "1")
    )


def is_tiva_anesthetic(
    case: dict[str, str],
    tracks: dict[str, str],
    *,
    require_tracks: bool = True,
) -> bool:
    """Return True when tracks and drug totals match a propofol-remifentanil TIVA case."""
    if require_tracks and not (
        "Orchestra/PPF20_RATE" in tracks
        and "Orchestra/PPF20_VOL" in tracks
        and "Primus/MAC" in tracks
        and "Primus/FIN2O" in tracks
    ):
        return False
    return (
        any(name in tracks for name in REMI_RATES)
        and all(amount(case, key) == 0 for key in ("intraop_ppf", "intraop_mdz", "intraop_ftn", "intraop_epi"))
    )


def is_sevo_anesthetic(
    case: dict[str, str],
    tracks: dict[str, str],
    *,
    require_tracks: bool = True,
    require_exp_sevo: bool = False,
    allow_zero_propofol: bool = False,
) -> bool:
    """Return True when tracks and drug totals match a bolus-propofol sevoflurane case."""
    if "Orchestra/PPF20_RATE" in tracks:
        return False
    if require_tracks and not ("Primus/INSP_SEVO" in tracks and "Primus/FIN2O" in tracks):
        return False
    if require_exp_sevo and "Primus/EXP_SEVO" not in tracks:
        return False
    weight = float(case["weight"])
    ppf = amount(case, "intraop_ppf")
    ppf_ok = (0.0 <= ppf <= 3.0 * weight) if allow_zero_propofol else (0.0 < ppf <= 3.0 * weight)
    return (
        ppf_ok
        and amount(case, "intraop_ftn") <= 3.0 * weight
        and amount(case, "intraop_mdz") == 0
        and amount(case, "intraop_epi") == 0
    )


def unwrap_syringe_volume(values: np.ndarray) -> np.ndarray:
    """Unwrap cumulative syringe-pump volume across genuine syringe swaps and Orchestra rollover glitches.

    Fresenius Orchestra ``PPF20_VOL`` drops by ~47.360 mL (0xFF00 -> 0x4600 uL) at every
    65.280 mL multiple and jumps back +47.360 mL at 65.536 mL. Genuine syringe swaps reset
    the counter near zero (<= 0.5 mL). Bridges the transient -47.36 mL plateau without
    double-counting the pre-drop total, accumulates genuine zero-resets, and ignores
    small non-zero telemetry dips.
    """
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr.copy()
    total = np.empty_like(arr)
    offset = 0.0
    prev_clean = float(arr[0])
    total[0] = prev_clean
    glitch_shift = 0.0
    for index in range(1, len(arr)):
        cur = float(arr[index])
        if glitch_shift > 0.0:
            # Inside a transient Orchestra -47.36 mL glitch window until counter recovers near prev_clean.
            if cur >= prev_clean - 1.0:
                glitch_shift = 0.0
                prev_clean = max(prev_clean, cur)
                total[index] = cur + offset
            elif cur <= 0.5:
                # Genuine syringe reset occurred inside glitch window.
                offset += prev_clean
                glitch_shift = 0.0
                prev_clean = cur
                total[index] = cur + offset
            else:
                repaired = cur + glitch_shift
                prev_clean = max(prev_clean, repaired)
                total[index] = max(total[index - 1], repaired + offset)
            continue

        drop = prev_clean - cur
        if drop > 0.25:
            if cur <= 0.5:
                offset += prev_clean
                prev_clean = cur
                total[index] = cur + offset
            elif 45.0 <= drop <= 49.0 and cur > 1.0:
                # Fresenius Orchestra 65.280 mL counter-drop glitch (~47.36 mL).
                glitch_shift = drop
                total[index] = max(total[index - 1], cur + glitch_shift + offset)
            else:
                # Small non-zero dip or ramp-down: do not fabricate a syringe swap.
                total[index] = cur + offset
        else:
            prev_clean = max(prev_clean, cur)
            total[index] = cur + offset
    return total


def check_induction_volume_integrity(
    rate: tuple[np.ndarray, np.ndarray],
    raw_volume: tuple[np.ndarray, np.ndarray],
    unwrapped_volume: tuple[np.ndarray, np.ndarray],
    start: float,
    onset: float,
    incision: float,
) -> None:
    """Reconcile propofol rate vs volume locally during early induction and reject ramp-downs."""
    t0 = max(start, onset - 60.0)
    t1 = min(incision, onset + 300.0)
    if t1 - t0 < 30.0:
        return
    grid_5m = time_grid(t0, t1, 1.0)
    int_5m = float(delivered_volume(rate, grid_5m)[-1] - delivered_volume(rate, grid_5m)[0])
    vol_5m = float(np.interp(t1, *unwrapped_volume) - np.interp(t0, *unwrapped_volume))
    if abs(int_5m - vol_5m) > max(1.5, 0.15 * max(0.0, vol_5m)):
        raise Excluded("propofol rate and volume disagree in first 5 min")

    # Reject smooth cumulative-volume ramp-downs during [onset, t1] (aborted starts / negative drift),
    # ignoring genuine zero-reset syringe swaps and Orchestra -47.36 mL counter glitches.
    vt, vv = raw_volume
    mask = (vt >= onset) & (vt <= t1)
    if mask.sum() >= 3:
        sub = vv[mask]
        neg_sum = 0.0
        for idx in range(1, len(sub)):
            dv = float(sub[idx] - sub[idx - 1])
            if dv < 0.0:
                is_zero_reset = float(sub[idx]) <= 0.5 and float(sub[idx - 1]) > 0.5
                is_orch_glitch = 45.0 <= -dv <= 49.0 and float(sub[idx]) > 1.0
                if not is_zero_reset and not is_orch_glitch:
                    neg_sum += dv
        if neg_sum < -0.5:
            raise Excluded("propofol volume ramp-down during induction")


def delivered_volume_zeropad(rate: tuple[np.ndarray, np.ndarray], grid: np.ndarray) -> np.ndarray:
    """Integrate recorded mL/h on ``grid``, assuming zero delivery outside the recorded span."""
    time, values = rate
    if len(time) < 2:
        return np.zeros(len(grid), dtype=float)
    cumulative = np.r_[0.0, np.cumsum(values[:-1] * np.diff(time) / 3600.0)]
    return np.interp(grid, time, cumulative, left=0.0, right=float(cumulative[-1]))


def remifentanil_onset(remi: tuple[np.ndarray, np.ndarray], fallback: float) -> float:
    """First timestamp with recorded remifentanil infusion rate > 0.1 mL/h."""
    active = np.flatnonzero(remi[1] > 0.1)
    return float(remi[0][active[0]]) if len(active) else fallback


def series_gap_free_end(
    series_list: Sequence[tuple[np.ndarray, np.ndarray]],
    start: float,
    end: float,
    max_gap_s: float,
) -> float:
    """Return latest timestamp <= ``end`` up to which every series is gap-free from ``start``."""
    valid_end = float(end)
    for t, _ in series_list:
        if len(t) == 0 or t[0] > start + max_gap_s:
            return start
        valid_end = min(valid_end, float(t[-1]))
        in_win = (t >= start) & (t <= valid_end)
        ts = t[in_win]
        if len(ts) == 0:
            return start
        if ts[0] > start + max_gap_s:
            return start
        gaps = np.flatnonzero(np.diff(ts) > max_gap_s)
        if len(gaps):
            valid_end = min(valid_end, float(ts[gaps[0]]))
    return valid_end


def gas_clean_end(
    gases: dict[str, tuple[np.ndarray, np.ndarray]],
    start: float,
    end: float,
) -> float:
    """Return latest timestamp <= ``end`` before volatile (MAC > 0.05) or N2O (FIN2O > 1) exposure."""
    valid_end = float(end)
    for name, thresh in (("Primus/MAC", 0.05), ("Primus/FIN2O", 1.0)):
        if name not in gases:
            continue
        t, v = gases[name]
        bad = (t >= start) & (t <= valid_end) & (v > thresh)
        if bad.any():
            valid_end = min(valid_end, float(t[np.flatnonzero(bad)[0]]))
    return valid_end


def has_desflurane(
    tracks: dict[str, str],
    start: float,
    end: float,
    *,
    threshold_pct: float = 0.5,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> bool:
    """Return True if inspired or expired desflurane exceeds ``threshold_pct`` within [start, end]."""
    load = numeric_track if track_loader is None else track_loader
    for des_name in ("Primus/INSP_DES", "Primus/EXP_DES"):
        if des_name not in tracks:
            continue
        try:
            t, v = load(tracks[des_name])
        except Excluded:
            continue
        in_win = (t >= start) & (t <= end)
        if in_win.any() and float(np.max(v[in_win])) > threshold_pct:
            return True
        prev = int(np.searchsorted(t, start, side="right")) - 1
        if prev >= 0 and float(start - t[prev]) <= 30.0 and float(v[prev]) > threshold_pct:
            return True
    return False


def treated(case: dict[str, Any]) -> bool:
    return amount(case, "intraop_eph") > 0 or amount(case, "intraop_phe") > 0


def procedure(case: dict[str, Any]) -> str:
    if case.get("position") != "Supine":
        return "Other positions"
    return "Open, supine" if case.get("approach") == "Open" else "Laparoscopic or robotic, supine"


def delivery(
    tracks: dict[str, str],
    *,
    max_gap_s: float = 30.0,
    require_gas_before_onset: bool = False,
    horizon_end: float | None = None,
    require_remi_zero_start: bool = True,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
):
    """Validated propofol and remifentanil pump histories.

    Rates are held across gaps up to ``max_gap_s``, genuine syringe resets continue from the
    prior total, and Fresenius Orchestra -47.36 mL counter-drop glitches are bridged. When
    ``horizon_end`` is supplied, gas-exposure and gap checks are scoped to ``[start, horizon_end]``
    so late maintenance artifacts do not invalidate a clean induction.
    """
    rate, raw_volume = track_loader(tracks["Orchestra/PPF20_RATE"]), track_loader(tracks["Orchestra/PPF20_VOL"])
    if raw_volume[1][0] > 0.05 or raw_volume[1][0] < 0 or rate[1][0] != 0:
        raise Excluded("propofol delivery began before recording")
    volume = (raw_volume[0], unwrap_syringe_volume(raw_volume[1]))
    if np.any((rate[1] < 0) | (rate[1] > 1500)) or volume[1][-1] < 5:
        raise Excluded("invalid or insufficient propofol delivery")
    active = np.flatnonzero(rate[1] > 0.1)
    if not len(active):
        raise Excluded("no recorded propofol infusion")
    onset = float(rate[0][active[0]])
    stop = float(rate[0][active[-1] + 1]) if active[-1] + 1 < len(rate[0]) else float(rate[0][-1])
    if onset - rate[0][0] < 30:
        raise Excluded("less than thirty seconds of zero delivery before induction")
    remi_name = next(name for name in REMI_RATES if name in tracks)
    remi = track_loader(tracks[remi_name])
    if require_remi_zero_start and remi[1][0] > 0.05:
        raise Excluded("remifentanil delivery began before recording")
    if np.any((remi[1] < 0) | (remi[1] > 1500)) or np.max(remi[1]) <= 0:
        raise Excluded("invalid or absent remifentanil delivery")
    gases = {name: track_loader(tracks[name]) for name in ("Primus/MAC", "Primus/FIN2O")}
    start = max(rate[0][0], volume[0][0], remi[0][0])
    if onset - start < 30:
        raise Excluded("delivery history starts too late for induction")
    end = min(rate[0][-1], volume[0][-1], remi[0][-1])
    if require_gas_before_onset:
        end = min(end, gases["Primus/MAC"][0][-1], gases["Primus/FIN2O"][0][-1])
    check_end = min(end, stop, float(horizon_end)) if horizon_end is not None else end
    for name, thresh in (("Primus/MAC", 0.05), ("Primus/FIN2O", 1.0)):
        gt, gv = gases[name]
        in_h = (gt >= start) & (gt <= check_end)
        if in_h.any() and np.max(gv[in_h]) > thresh:
            raise Excluded("recorded volatile or nitrous oxide exposure")
    if require_gas_before_onset:
        for name in ("Primus/MAC", "Primus/FIN2O"):
            if gases[name][0][0] > onset:
                raise Excluded("gas monitoring began after propofol induction")
            covered(gases[name], onset, check_end, 30.0)
    for series in (rate, volume, remi):
        covered(series, start, check_end, max_gap_s)
    return rate, volume, remi, remi_name, start, end, onset, stop


def pre_induction(
    tracks: dict[str, str],
    onset: float,
    *,
    allow_art_baseline: bool = False,
    return_bp_time: bool = False,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
):
    """Last cuff MAP within 15 min before ``onset`` (or awake arterial MAP if enabled), and median HR in the preceding 2 min."""
    baseline_map: float | None = None
    bp_time: float | None = None
    if "Solar8000/NIBP_MBP" in tracks:
        try:
            nibp = track_loader(tracks["Solar8000/NIBP_MBP"])
            sel = (nibp[0] >= onset - 900) & (nibp[0] < onset) & (nibp[1] >= 50) & (nibp[1] <= 150)
            if sel.any():
                baseline_map = float(nibp[1][sel][-1])
                bp_time = float(nibp[0][sel][-1])
        except Excluded:
            if not allow_art_baseline:
                raise
    if baseline_map is None and allow_art_baseline and "Solar8000/ART_MBP" in tracks:
        art = track_loader(tracks["Solar8000/ART_MBP"])
        sel_recent = (art[0] >= onset - 120) & (art[0] < onset) & (art[1] >= 50) & (art[1] <= 150)
        sel_any = (art[0] >= onset - 900) & (art[0] < onset) & (art[1] >= 50) & (art[1] <= 150)
        if sel_recent.sum() >= 5:
            baseline_map = float(np.median(art[1][sel_recent]))
            bp_time = float(art[0][sel_recent][-1])
        elif sel_any.sum() >= 5:
            baseline_map = float(np.median(art[1][sel_any][-30:]))
            bp_time = float(art[0][sel_any][-1])
    if baseline_map is None:
        raise Excluded("no cuff MAP within 15 minutes before induction")
    hr = track_loader(tracks["Solar8000/HR"])
    rates = hr[1][(hr[0] >= onset - 120) & (hr[0] < onset) & (hr[1] >= 40) & (hr[1] <= 140)]
    if len(rates) < 5:
        raise Excluded("insufficient HR before induction")
    if return_bp_time:
        return baseline_map, float(np.median(rates)), float(bp_time if bp_time is not None else onset)
    return baseline_map, float(np.median(rates))


def pre_anesthetic_baseline(
    tracks: dict[str, str],
    onset: float,
    remi: tuple[np.ndarray, np.ndarray] | None,
    remi_name: str | None,
    *,
    allow_art_baseline: bool = False,
    max_pre_bp_remi_ug: float = 5.0,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
) -> tuple[float, float, str, float]:
    """Anchor baseline before the first anesthetic (propofol or remifentanil) when available.

    Returns ``(baseline_map, baseline_hr, baseline_timing, pre_baseline_remi_ug)``.
    Excludes cases whose only baseline BP was recorded after > ``max_pre_bp_remi_ug`` of
    remifentanil had already been delivered.
    """
    remi_t0 = remifentanil_onset(remi, onset) if remi is not None else onset
    first_anest = min(onset, remi_t0)
    if first_anest < onset - 1e-6:
        try:
            b_map, b_hr = pre_induction(
                tracks, first_anest, allow_art_baseline=allow_art_baseline, track_loader=track_loader,
            )
            return b_map, b_hr, "pre_anesthetic", 0.0
        except Excluded:
            pass
    b_map, b_hr, bp_time = pre_induction(
        tracks, onset, allow_art_baseline=allow_art_baseline, return_bp_time=True, track_loader=track_loader,
    )
    pre_remi_ug = 0.0
    if remi is not None and remi_name is not None and remi_t0 < bp_time:
        # Cuff MAP averages the preceding CUFF_WINDOW_S; evaluate remifentanil delivered before bp_time.
        t_lo = max(float(remi[0][0]), remi_t0 - 1.0)
        if bp_time > t_lo:
            g_pre = time_grid(t_lo, bp_time, 1.0)
            vol_pre = delivered_volume_zeropad(remi, g_pre)
            pre_remi_ug = float((vol_pre[-1] - vol_pre[0]) * REMI_UG_PER_ML[remi_name])
    if pre_remi_ug > max_pre_bp_remi_ug:
        raise Excluded("baseline measured after remifentanil onset")
    timing = "pre_anesthetic" if first_anest >= onset - 1e-6 else "pre_propofol_unmedicated_bp"
    return b_map, b_hr, timing, pre_remi_ug


def readings(
    tracks: dict[str, str],
    start: float,
    end: float,
    *,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
):
    """Cuff readings in [start, end), detecting changes in MBP, SBP, or DBP and filtering PP < 12 mmHg."""
    time, value = track_loader(tracks["Solar8000/NIBP_MBP"])
    if len(time) < 2:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    changed = np.r_[False, np.diff(value) != 0]

    sbp_track = track_loader(tracks["Solar8000/NIBP_SBP"])
    dbp_track = None
    if "Solar8000/NIBP_DBP" in tracks:
        try:
            dbp_track = track_loader(tracks["Solar8000/NIBP_DBP"])
        except Excluded:
            dbp_track = None

    for extra_track in (sbp_track, dbp_track):
        if extra_track is None or len(extra_track[0]) < 2:
            continue
        tx, vx = extra_track
        ch_t = tx[np.r_[False, np.diff(vx) != 0]]
        if len(ch_t):
            idx = np.clip(np.searchsorted(time, ch_t, side="left"), 0, len(time) - 1)
            close = np.abs(time[idx] - ch_t) <= 6.0
            changed[idx[close]] = True

    # Debounce staggered MBP/SBP/DBP monitor packets within the same cuff inflation cycle (<= 10 s).
    cand_idx = np.flatnonzero(changed)
    cycle_idx: list[int] = []
    i = 0
    while i < len(cand_idx):
        j = i
        while j + 1 < len(cand_idx) and time[cand_idx[j + 1]] - time[cand_idx[i]] <= 10.0:
            j += 1
        pick = int(cand_idx[j])
        if not cycle_idx or (time[pick] - time[cycle_idx[-1]] >= 20.0):
            cycle_idx.append(pick)
        i = j + 1

    if not cycle_idx:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    c_idx = np.asarray(cycle_idx, dtype=int)
    c_time = time[c_idx]
    c_val = value[c_idx]
    sel = (c_time >= start) & (c_time < end) & (c_val > 30) & (c_val < 160)
    times = c_time[sel]
    vals = c_val[sel]
    def _held_near(track: tuple[np.ndarray, np.ndarray], t_arr: np.ndarray) -> np.ndarray:
        if len(t_arr) == 0 or len(track[0]) == 0:
            return np.full(len(t_arr), np.nan)
        t_last = float(track[0][-1])
        q = np.where((t_arr <= t_last) & (t_arr + 2.0 > t_last), t_last, t_arr + 2.0)
        return held(track, q, 10.0)

    sbp = _held_near(sbp_track, times)
    if dbp_track is not None and len(times):
        dbp = _held_near(dbp_track, times)
        pp_bad = np.isfinite(sbp) & np.isfinite(dbp) & ((sbp - dbp) < 12.0)
        if np.any(pp_bad):
            keep = ~pp_bad
            times, vals, sbp = times[keep], vals[keep], sbp[keep]
    hr = held(track_loader(tracks["Solar8000/HR"]), times, 30.0)
    return times, vals, sbp, hr


def cuff_model(times: np.ndarray, grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Model values averaged over the measurement window before each cuff reading posts."""
    return np.interp(times[:, None] + np.linspace(-CUFF_WINDOW_S, 0.0, 9), grid, values).mean(axis=1)


def rule_stats(errors, seconds, cuff_map, cuff_sbp, cuff_hr, limits):
    """Error counts, sums, and squares by period, ending at the first reading that could prompt treatment."""
    # NaN SBP or HR never triggers.
    trigger = np.flatnonzero((cuff_map < limits[0]) | (cuff_sbp < limits[1]) | (cuff_hr < limits[2]))
    end = trigger[0] + 1 if len(trigger) else len(errors)
    periods = [errors[:end][(seconds[:end] >= low) & (seconds[:end] < high)] for low, high in PERIODS]
    return dict(
        stopped=bool(len(trigger)),
        stats=[[len(part), float(part.sum()), float(np.square(part).sum())] for part in periods],
    )


def course(seconds, cuff_map, model_map, baseline_map, incision_s):
    """Recorded and model change from pre-induction MAP (%) at standard points, without stopping."""
    recorded, model = 100.0 * (cuff_map / baseline_map - 1.0), 100.0 * (model_map / baseline_map - 1.0)
    out = {}
    for name, low, high in COURSE:
        sel = (seconds >= low) & (seconds < high)
        if sel.any():
            out[name] = (float(recorded[sel].mean()), float(model[sel].mean()))
    early = seconds < 600.0
    if early.any():
        out["lowest in 10 min"] = (float(recorded[early].min()), float(model[early].min()))
    late = seconds >= max(300.0, incision_s - 600.0)
    if late.any():
        out["10 min before incision"] = (float(recorded[late].mean()), float(model[late].mean()))
    return out


def window_errors(errors, seconds, cuff_map, cuff_sbp, cuff_hr, limits):
    """Per-patient mean MAP errors (mmHg) in each COURSE window, unstopped and stop-rule censored."""
    trigger = np.flatnonzero((cuff_map < limits[0]) | (cuff_sbp < limits[1]) | (cuff_hr < limits[2]))
    end = int(trigger[0]) + 1 if len(trigger) else len(errors)
    unstopped: dict[str, float] = {}
    stopped: dict[str, float] = {}
    for name, low, high in COURSE:
        sel = (seconds >= low) & (seconds < high)
        if sel.any():
            unstopped[name] = float(errors[sel].mean())
        sel_s = (seconds[:end] >= low) & (seconds[:end] < high)
        if sel_s.any():
            stopped[name] = float(errors[:end][sel_s].mean())
    return unstopped, stopped


def course_table(rows, group="", rng: np.random.Generator | None = None):
    has_win_err = any("window_err" in r for r in rows)
    lines = [
        "",
        f"Change in MAP from pre-induction, all readings without stopping{group}, median (IQR):",
        "",
    ]
    if has_win_err:
        lines += [
            "| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |",
            "|---|---:|---|---|---|---|",
        ]
    else:
        lines += [
            "| Measure | Patients | Measured | Predicted |",
            "|---|---:|---|---|",
        ]
    names = tuple(name for name, _, _ in COURSE) + ("lowest in 10 min", "10 min before incision")
    for name in names:
        pairs = np.array([r["course"][name] for r in rows if name in r["course"]])
        if not len(pairs):
            continue
        cells = [f"{np.median(x):.0f}% ({np.percentile(x, 25):.0f} to {np.percentile(x, 75):.0f})" for x in pairs.T]
        if has_win_err:
            u_vals = [r["window_err"][name] for r in rows if name in r.get("window_err", {})]
            s_vals = [r["window_err_stopped"][name] for r in rows if name in r.get("window_err_stopped", {})]
            if u_vals and rng is not None:
                u_cell = mean_ci(u_vals, rng, include_n=False)
            elif u_vals:
                u_cell = f"{np.mean(u_vals):.1f}"
            else:
                u_cell = "-"
            if s_vals and rng is not None:
                s_cell = mean_ci(s_vals, rng, include_n=False)
            elif s_vals:
                s_cell = f"{np.mean(s_vals):.1f}"
            else:
                s_cell = "-"
            lines.append(f"| {name} | {len(pairs)} | {cells[0]} | {cells[1]} | {u_cell} | {s_cell} |")
        else:
            lines.append(f"| {name} | {len(pairs)} | {cells[0]} | {cells[1]} |")
    return lines


def window_medians(
    tracks: dict[str, str],
    grid: np.ndarray,
    predicted: np.ndarray,
    t0: float,
    t1: float,
    *,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
):
    """Recorded and model medians of MAP (arterial with PP >= 12 filter and NIBP fallback) and HR over 5-s samples in [t0, t1)."""
    sample = np.arange(t0, t1, SAMPLE_SECONDS)
    if not len(sample):
        return None
    out: dict[str, dict[str, float]] = {}

    # Prefer arterial MAP when >= 300 s of pulsatile (PP >= 12 mmHg) samples exist, else fall back to NIBP.
    map_done = False
    if "Solar8000/ART_MBP" in tracks:
        try:
            art_vals = held(track_loader(tracks["Solar8000/ART_MBP"]), sample, 30.0)
            valid = np.isfinite(art_vals) & (art_vals > 30) & (art_vals < 160)
            if "Solar8000/ART_SBP" in tracks and "Solar8000/ART_DBP" in tracks:
                try:
                    art_sbp = held(track_loader(tracks["Solar8000/ART_SBP"]), sample, 30.0)
                    art_dbp = held(track_loader(tracks["Solar8000/ART_DBP"]), sample, 30.0)
                    has_pp = np.isfinite(art_sbp) & np.isfinite(art_dbp)
                    valid &= (~has_pp) | ((art_sbp - art_dbp) >= 12.0)
                except Excluded:
                    pass
            if valid.sum() * SAMPLE_SECONDS >= 300:
                out["map"] = dict(
                    observed=float(np.median(art_vals[valid])),
                    predicted=float(np.median(np.interp(sample[valid], grid, predicted[:, 0]))),
                )
                map_done = True
        except Excluded:
            pass
    if not map_done and "Solar8000/NIBP_MBP" in tracks:
        try:
            nibp_vals = held(track_loader(tracks["Solar8000/NIBP_MBP"]), sample, 30.0)
            valid = np.isfinite(nibp_vals) & (nibp_vals > 30) & (nibp_vals < 160)
            if valid.sum() * SAMPLE_SECONDS >= 300:
                out["map"] = dict(
                    observed=float(np.median(nibp_vals[valid])),
                    predicted=float(np.median(np.interp(sample[valid], grid, predicted[:, 0]))),
                )
        except Excluded:
            pass

    if "Solar8000/HR" in tracks:
        try:
            hr_vals = held(track_loader(tracks["Solar8000/HR"]), sample, 30.0)
            valid = np.isfinite(hr_vals) & (hr_vals > 30) & (hr_vals < 160)
            if valid.sum() * SAMPLE_SECONDS >= 300:
                out["hr"] = dict(
                    observed=float(np.median(hr_vals[valid])),
                    predicted=float(np.median(np.interp(sample[valid], grid, predicted[:, 1]))),
                )
        except Excluded:
            pass
    return out if len(out) == 2 else None


def step_headless(engine: SimulationEngine, dt: float) -> bool:
    """Advance the full engine without 100 Hz monitor waveform rendering, honoring MAX_SIMULATION_TIME_S."""
    advanced, _reached_limit = engine._advance_step(dt, update_monitors=False)
    return advanced


_INDUCTION_ONLY = False
_MAINT_OPEN_SUPINE_ONLY = False


def induction_only_mode() -> bool:
    """Whether worker evaluation should stop at incision (used by pre-incision CV grid sweeps)."""
    return _INDUCTION_ONLY


def maint_open_supine_only() -> bool:
    """Whether worker evaluation restricts surgical maintenance replay to untreated open supine cases."""
    return _MAINT_OPEN_SUPINE_ONLY


def _load_optional_track(
    tracks: dict[str, str],
    name: str,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]],
    *,
    cached_only: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load a declared optional numeric track (only skipping uncached tracks if cached_only=True)."""
    if name not in tracks:
        return None
    tid = tracks[name]
    is_default_loader = (
        track_loader is numeric_track
        or getattr(track_loader, "__wrapped__", None) is numeric_track
    )
    if cached_only and is_default_loader and not is_track_cached(tid):
        return None
    try:
        return track_loader(tid)
    except Excluded:
        return None


def _first_vent_set_onset(
    series: tuple[np.ndarray, np.ndarray] | None,
    onset: float,
    hi_ett: float,
    min_val: float,
) -> float | None:
    """First time in [onset + 60, hi_ett) that a Primus ventilator setting turns on."""
    if series is None:
        return None
    t, v = series
    valid = np.isfinite(v) & (v >= min_val)
    if not valid.any():
        return None
    tv = t[valid]
    if tv[0] >= onset + 30.0:
        in_win = tv[(tv >= onset + 60.0) & (tv < hi_ett)]
        return float(in_win[0]) if len(in_win) else None
    # Track already had packets before induction (e.g., pre-case checkout); require a >= 20 s gap.
    gaps = np.flatnonzero(np.diff(tv) >= 20.0) + 1
    cands = tv[gaps]
    in_win = cands[(cands >= onset + 60.0) & (cands < hi_ett)]
    return float(in_win[0]) if len(in_win) else None


def _causal_track_on_grid(
    series: tuple[np.ndarray, np.ndarray] | None,
    grid: np.ndarray,
    start_t: float,
    lo: float,
    hi: float,
    *,
    scale: float = 1.0,
    fallback: float,
) -> tuple[np.ndarray, bool]:
    """Strictly causal zero-order hold of valid track readings from start_t onward."""
    if series is None:
        return np.full(len(grid), fallback, dtype=float), False
    t, v = series
    scaled = v * scale
    valid = (t >= start_t - 5.0) & np.isfinite(scaled) & (scaled >= lo) & (scaled <= hi)
    if not valid.any():
        return np.full(len(grid), fallback, dtype=float), False
    tf, vf = t[valid], scaled[valid]
    idx = np.searchsorted(tf, grid, side="right") - 1
    clipped = np.maximum(idx, 0)
    out = np.where(idx >= 0, vf[clipped], fallback)
    return out.astype(float), True


def _causal_peep_on_grid(
    set_peep: tuple[np.ndarray, np.ndarray] | None,
    peep_meas: tuple[np.ndarray, np.ndarray] | None,
    grid: np.ndarray,
    start_t: float,
    *,
    fallback: float,
) -> np.ndarray:
    """Strictly causal zero-order hold of PEEP on grid using set PEEP, else measured PEEP, else fallback."""
    out = np.full(len(grid), fallback, dtype=float)
    meas_vals, has_meas = _causal_track_on_grid(
        peep_meas, grid, start_t, 0.0, 15.0, fallback=float("nan"),
    )
    if has_meas:
        valid_meas = np.isfinite(meas_vals)
        out[valid_meas] = meas_vals[valid_meas]
    set_vals, has_set = _causal_track_on_grid(
        set_peep, grid, start_t, 0.0, 15.0, fallback=float("nan"),
    )
    if has_set:
        valid_set = np.isfinite(set_vals)
        out[valid_set] = set_vals[valid_set]
    return out


def confirm_vent_set_onset(
    t_set: float,
    lo_confirm: float,
    hi_confirm: float,
    tv: tuple[np.ndarray, np.ndarray] | None,
    pplat: tuple[np.ndarray, np.ndarray] | None,
) -> float | None:
    """Confirm a Primus SET_* onset with measured mechanical breaths (TV >= 300 mL & PPLAT >= 8 cmH2O).

    Prevents false-early intubation triggers when ventilator settings are pre-adjusted before ETT.
    When TV or PPLAT is absent, accepts ``t_set`` directly.
    """
    if tv is None or pplat is None:
        return float(t_set)
    check_hi = min(hi_confirm, t_set + 60.0)
    chk_grid = np.arange(max(lo_confirm, t_set - 15.0), max(t_set + 5.0, check_hi), SAMPLE_SECONDS)
    g_tv_c = held(tv, chk_grid, 15.0) if len(chk_grid) else np.array([])
    g_pp_c = held(pplat, chk_grid, 15.0) if len(chk_grid) else np.array([])
    confirmed = np.isfinite(g_tv_c) & (g_tv_c >= 300.0) & np.isfinite(g_pp_c) & (g_pp_c >= 8.0)
    if confirmed.any():
        return float(t_set)
    fwd_grid = np.arange(t_set, hi_confirm, SAMPLE_SECONDS)
    if len(fwd_grid) >= 2:
        g_tv_f = held(tv, fwd_grid, 15.0)
        g_pp_f = held(pplat, fwd_grid, 15.0)
        ok_f = np.isfinite(g_tv_f) & (g_tv_f >= 300.0) & np.isfinite(g_pp_f) & (g_pp_f >= 8.0)
        if ok_f.any():
            return float(fwd_grid[int(np.flatnonzero(ok_f)[0])])
    return None


def induction_ventilation_profile(
    tracks: dict[str, str],
    onset: float,
    incision: float,
    *,
    default_vt_l: float,
    default_intubation_s: float,
    grid: np.ndarray | None = None,
    default_peep: float = 5.0,
    default_rr: float = 12.0,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
    cached_only: bool = False,
) -> dict[str, Any]:
    """Infer pre-intubation bag-mask onset, ETT/ventilator onset, and causal ventilator settings from Primus tracks."""
    hi_ett = min(onset + 480.0, incision)
    loaded = {
        name: _load_optional_track(tracks, name, track_loader, cached_only=cached_only)
        for name in INDUCTION_VENT_TRACKS
    }
    vent_tracks_used = [name for name in INDUCTION_VENT_TRACKS if loaded[name] is not None]
    set_tv = loaded["Primus/SET_TV_L"]
    set_peep = loaded["Primus/SET_INTER_PEEP"]
    tv = loaded["Primus/TV"]
    pplat = loaded["Primus/PPLAT_MBAR"]
    peep_meas = loaded["Primus/PEEP_MBAR"]
    rr = loaded["Primus/RR_CO2"]

    # 1. Mechanical ventilation / ETT onset (confirm SET_* packets with actual ventilation when TV/PPLAT exist).
    set_cands = [
        t_cand
        for t_cand in (
            _first_vent_set_onset(set_tv, onset, hi_ett, 0.2),
            _first_vent_set_onset(set_peep, onset, hi_ett, 0.0),
        )
        if t_cand is not None
    ]
    ett_s: float | None = None
    ett_source = "default"
    if set_cands:
        t_set = min(set_cands)
        confirmed_t = confirm_vent_set_onset(t_set, onset + 60.0, hi_ett, tv, pplat)
        if confirmed_t is not None:
            ett_s = confirmed_t
            ett_source = "primus_set"
    if ett_s is None and tv is not None and pplat is not None and hi_ett > onset + 90.0:
        sample = np.arange(onset + 60.0, hi_ett, SAMPLE_SECONDS)
        if len(sample) >= 6:
            g_tv = held(tv, sample, 15.0)
            g_pp = held(pplat, sample, 15.0)
            for idx in range(len(sample) - 5):
                w_tv = g_tv[idx:idx + 6]
                w_pp = g_pp[idx:idx + 6]
                if (
                    np.all(np.isfinite(w_tv))
                    and np.all(np.isfinite(w_pp))
                    and np.all(w_tv >= 300.0)
                    and np.all(w_pp >= 8.0)
                    and float(np.max(w_tv) - np.min(w_tv)) <= 45.0
                ):
                    ett_s = float(sample[idx])
                    ett_source = "primus_tv"
                    break
    if ett_s is None:
        ett_s = min(onset + default_intubation_s, max(onset + 60.0, incision - 10.0))

    # 2. Pre-intubation positive-pressure bag-mask ventilation in [onset + 30, ett_s).
    bag_s: float | None = None
    bag_vt = float(np.clip(default_vt_l * 0.8, 0.25, 0.60))
    bag_rr = 10.0
    bag_active: np.ndarray | None = None
    bag_vt_grid: np.ndarray | None = None
    bag_rr_grid: np.ndarray | None = None
    if pplat is not None and tv is not None:
        if ett_s > onset + 35.0:
            bag_grid = np.arange(onset + 30.0, ett_s, SAMPLE_SECONDS)
            if len(bag_grid):
                g_pp = held(pplat, bag_grid, 15.0)
                g_tv = held(tv, bag_grid, 15.0)
                active = np.isfinite(g_pp) & (g_pp >= 8.0) & np.isfinite(g_tv) & (g_tv >= 150.0)
                if active.any():
                    bag_s = float(bag_grid[int(np.flatnonzero(active)[0])])
                    bag_vt = float(np.clip(np.median(g_tv[active]) / 1000.0, 0.25, 0.70))
                    if rr is not None:
                        g_rr = held(rr, bag_grid[active], 15.0)
                        valid_rr = g_rr[np.isfinite(g_rr) & (g_rr >= 6.0) & (g_rr <= 24.0)]
                        if len(valid_rr):
                            bag_rr = float(np.clip(np.median(valid_rr), 6.0, 24.0))
    elif ett_s > onset + 90.0:
        bag_s = onset + 90.0

    # 3. Causal pre-ETT mask ventilation and post-ETT ventilator settings (VT, RR, PEEP) on grid.
    vent_vt: np.ndarray | None = None
    vent_rr: np.ndarray | None = None
    vent_peep: np.ndarray | None = None
    initial_peep = float(default_peep)
    # Laryngoscopy/intubation precedes Primus mechanical ventilator switch-on by ~30 s.
    intub_s = max(onset + 30.0, ett_s - 30.0) if ett_source in ("primus_set", "primus_tv") else ett_s

    if grid is not None:
        bag_active = np.zeros(len(grid), dtype=bool)
        bag_vt_grid = np.full(len(grid), float(np.clip(default_vt_l * 0.8, 0.25, 0.60)), dtype=float)
        bag_rr_grid = np.full(len(grid), 12.0, dtype=float)
        if pplat is not None and tv is not None:
            if bag_s is not None and intub_s > bag_s:
                pre_mask = (grid >= bag_s) & (grid < intub_s)
                if pre_mask.any():
                    pre_t = grid[pre_mask]
                    g_pp = held(pplat, pre_t, 25.0)
                    g_tv = held(tv, pre_t, 25.0)
                    active_g = (
                        (np.isfinite(g_pp) & (g_pp >= 8.0))
                        | (np.isfinite(g_tv) & (g_tv >= 150.0))
                    )
                    bag_active[pre_mask] = active_g
                    if active_g.any():
                        vt_pre, _ = _causal_track_on_grid(
                            tv, pre_t, onset + 30.0, 0.25, 0.70, scale=1.0 / 1000.0,
                            fallback=float(np.clip(default_vt_l * 0.8, 0.25, 0.60)),
                        )
                        rr_pre, _ = _causal_track_on_grid(
                            rr, pre_t, onset + 30.0, 6.0, 24.0, fallback=12.0,
                        )
                        bag_vt_grid[pre_mask] = vt_pre
                        bag_rr_grid[pre_mask] = rr_pre
        elif bag_s is not None and intub_s > bag_s:
            fallback_mask = (grid >= bag_s) & (grid < intub_s)
            bag_active[fallback_mask] = True
            bag_vt_grid[fallback_mask] = bag_vt
            bag_rr_grid[fallback_mask] = bag_rr

        vent_vt, _ = _causal_track_on_grid(
            tv, grid, ett_s, 0.25, 0.80, scale=1.0 / 1000.0, fallback=default_vt_l,
        )
        vent_rr, _ = _causal_track_on_grid(
            rr, grid, ett_s, 6.0, 24.0, fallback=default_rr,
        )
        vent_peep = _causal_peep_on_grid(
            set_peep, peep_meas, grid, ett_s, fallback=default_peep,
        )
        post_idx = np.flatnonzero(grid >= ett_s)
        if len(post_idx):
            initial_peep = float(vent_peep[int(post_idx[0])])

    return {
        "bag_s": bag_s,
        "bag_vt": bag_vt,
        "bag_rr": bag_rr,
        "bag_active": bag_active,
        "bag_vt_grid": bag_vt_grid,
        "bag_rr_grid": bag_rr_grid,
        "intub_s": intub_s,
        "ett_s": ett_s,
        "ett_source": ett_source,
        "vent_tracks_used": vent_tracks_used,
        "initial_peep": initial_peep,
        "vent_vt": vent_vt,
        "vent_rr": vent_rr,
        "vent_peep": vent_peep,
    }


def prepare_anesthetic_replay(
    case: dict[str, str],
    tracks: dict[str, str],
    *,
    is_tiva: bool,
    dt: float,
    load: Callable[[str], tuple[np.ndarray, np.ndarray]],
    intubation_tiva_s: float = 240.0,
    intubation_sevo_s: float = 210.0,
    min_post_opstart_s: float = 600.0,
    require_post_opstart_offset_s: float = 0.0,
    extra_end_s: float | None = None,
    allow_art_baseline: bool = False,
) -> dict[str, Any]:
    """Build shared TIVA or sevoflurane inputs, grid, ventilation schedule, and events for VitalDB replays."""
    opstart, opend = float(case["opstart"]), float(case["opend"])
    if is_tiva:
        raw_vol = load(tracks["Orchestra/PPF20_VOL"])
        rate, volume, remi, remi_name, start, end, onset, stop = delivery(
            tracks,
            horizon_end=min(opstart, opend),
            track_loader=load,
        )
        gases = {name: load(tracks[name]) for name in ("Primus/MAC", "Primus/FIN2O")}
        valid_end = min(
            series_gap_free_end((rate, volume, remi), start, end, 30.0),
            gas_clean_end(gases, start, end),
        )
        end_candidates = [opend, stop, valid_end]
        if extra_end_s is not None:
            end_candidates.append(extra_end_s)
        full_end = min(end_candidates)
        if opstart - onset < 300.0 or full_end - (opstart + require_post_opstart_offset_s) < min_post_opstart_s:
            raise Excluded("insufficient induction or surgery duration")
        check_induction_volume_integrity(rate, raw_vol, volume, start, onset, min(opstart, full_end))
        has_ftn = amount(case, "intraop_ftn") > 0
        if has_ftn:
            try:
                baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                    tracks, onset - 120.0, remi, remi_name, allow_art_baseline=allow_art_baseline, track_loader=load,
                )
                ftn_base_source = "pre_fentanyl"
            except Excluded:
                baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                    tracks, onset, remi, remi_name, allow_art_baseline=allow_art_baseline, track_loader=load,
                )
                ftn_base_source = "post_assumed_fentanyl_fallback"
        else:
            baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                tracks, onset, remi, remi_name, allow_art_baseline=allow_art_baseline, track_loader=load,
            )
            ftn_base_source = "no_fentanyl"
        patient = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)
        remi_t0 = remifentanil_onset(remi, onset)
        replay_start = max(start, min(onset - 60.0, remi_t0 - 5.0))
        grid = time_grid(replay_start, full_end, dt)
        propofol_mg = delivered_volume(rate, grid) * 20.0
        measured = np.interp(grid[-1], *volume) - np.interp(grid[0], *volume)
        if abs(propofol_mg[-1] - propofol_mg[0] - 20.0 * measured) > 20.0 * max(0.5, 0.05 * measured):
            raise Excluded("infusion rate and volume disagree")
        remi_ug = delivered_volume(remi, grid) * REMI_UG_PER_ML[remi_name]
        step_dt = np.diff(grid)
        propofol_mg_s = np.diff(propofol_mg) / step_dt
        remi_ug_s = np.diff(remi_ug) / step_dt
        inspired: np.ndarray | None = None
        vent_prof = induction_ventilation_profile(
            tracks, onset, opstart,
            default_vt_l=min(0.6, 0.008 * patient.predicted_body_weight()),
            default_intubation_s=intubation_tiva_s, grid=grid, track_loader=load,
        )
        events: list[tuple[float, Any]] = [
            (vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE)),
            (opstart, lambda e: e.start_disturbance("stim_sustained_surgery")),
            (opend, lambda e: e.stop_disturbance()),
        ]
    else:
        gases = {name: load(tracks[name]) for name in ("Primus/INSP_SEVO", "Primus/FIN2O")}
        for des_name in ("Primus/INSP_DES", "Primus/EXP_DES"):
            if des_name in tracks:
                try:
                    _dt_des, des_v = load(tracks[des_name])
                    if np.max(des_v) > 0.5:
                        raise Excluded("recorded desflurane exposure")
                except Excluded as exc:
                    if "desflurane" in str(exc):
                        raise
        if np.max(gases["Primus/FIN2O"][1]) > 1:
            raise Excluded("nitrous oxide exposure")
        sevo_t, sevo_v = gases["Primus/INSP_SEVO"]
        pos = sevo_t[sevo_v > 0.5]
        if not len(pos) or np.any((sevo_v < 0) | (sevo_v > 8)):
            raise Excluded("insufficient or invalid sevoflurane")
        first_sevo = float(pos[0])
        onset = min(first_sevo - 60.0, opstart - 300.0)
        end_candidates = [opend, float(sevo_t[-1])]
        if extra_end_s is not None:
            end_candidates.append(extra_end_s)
        full_end = min(end_candidates)
        if opstart - onset < 300.0 or full_end - (opstart + require_post_opstart_offset_s) < min_post_opstart_s:
            raise Excluded("insufficient induction or surgery duration")
        covered(gases["Primus/INSP_SEVO"], first_sevo, full_end, 30.0)
        remi_name = next((name for name in REMI_RATES if name in tracks), None)
        remi = None
        if remi_name:
            remi = load(tracks[remi_name])
            if np.any((remi[1] < 0) | (remi[1] > 1500)):
                raise Excluded("invalid remifentanil delivery")
            if remi[1][0] > 0.05:
                raise Excluded("remifentanil delivery began before recording")
        if amount(case, "intraop_ftn") <= 0 and (remi is None or float(np.max(remi[1])) <= 0.1):
            raise Excluded("no recorded opioid administration")
        has_ftn = amount(case, "intraop_ftn") > 0
        if has_ftn:
            try:
                baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                    tracks, onset - 120.0, remi, remi_name, allow_art_baseline=allow_art_baseline, track_loader=load,
                )
                ftn_base_source = "pre_fentanyl"
            except Excluded:
                baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                    tracks, onset, remi, remi_name, allow_art_baseline=allow_art_baseline, track_loader=load,
                )
                ftn_base_source = "post_assumed_fentanyl_fallback"
        else:
            baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                tracks, onset, remi, remi_name, allow_art_baseline=allow_art_baseline, track_loader=load,
            )
            ftn_base_source = "no_fentanyl"
        patient = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)
        remi_t0 = remifentanil_onset(remi, onset) if remi is not None else onset
        grid = time_grid(min(onset - 180.0, remi_t0 - 5.0), full_end, dt)
        step_dt = np.diff(grid)
        if remi_name and remi is not None:
            remi_ug = delivered_volume_zeropad(remi, grid) * REMI_UG_PER_ML[remi_name]
            remi_ug_s = np.diff(remi_ug) / step_dt
        else:
            remi_ug_s = np.zeros(len(step_dt), dtype=float)
        inspired = np.nan_to_num(held(gases["Primus/INSP_SEVO"], grid, 30.0))
        propofol_rate = amount(case, "intraop_ppf") / 20.0
        propofol_mg_s = np.where((grid[:-1] >= onset) & (grid[:-1] < onset + 20.0), propofol_rate, 0.0)
        vent_prof = induction_ventilation_profile(
            tracks, onset, opstart,
            default_vt_l=min(0.6, 0.008 * patient.predicted_body_weight()),
            default_intubation_s=intubation_sevo_s, grid=grid, track_loader=load,
        )
        events = [
            (vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE)),
            (opstart, lambda e: e.start_disturbance("stim_sustained_surgery")),
            (opend, lambda e: e.stop_disturbance()),
        ]
        if amount(case, "intraop_ftn"):
            events.append((onset - 120.0, lambda e: e.give_drug_bolus("fentanyl", amount(case, "intraop_ftn"))))

    ebl = amount(case, "intraop_ebl")
    if ebl:
        bleed = ebl / max(1.0, (opend - opstart) / 60.0)
        events += [(opstart, lambda e: e.start_hemorrhage(bleed)), (opend, lambda e: e.stop_hemorrhage())]

    return {
        "patient": patient,
        "grid": grid,
        "step_dt": step_dt,
        "onset": onset,
        "full_end": full_end,
        "propofol_mg_s": propofol_mg_s,
        "remi_ug_s": remi_ug_s,
        "inspired": inspired,
        "vent_prof": vent_prof,
        "events": events,
        "fentanyl_baseline_source": ftn_base_source,
    }


class RecordedSevo:
    """Drive volatile uptake and monitor inspired state with recorded inspired gas."""

    def __init__(self, engine: SimulationEngine, *, fixed_co: float | None = None):
        self._pk = engine.pk_sevo
        self._fi_pct = 0.0
        pk = self._pk
        pk._recorded_fi_agent = 0.0
        preview, step, commit = pk.preview_exchange, pk.step, pk.commit_integration

        def sevo_preview(dt, _fi, va, co, *args, **kwargs):
            fi = self._fi_pct / 100.0
            if "circuit_fi_agent" in kwargs:
                kwargs["circuit_fi_agent"] = fi
            return preview(dt, fi, va, co if fixed_co is None else fixed_co, *args, **kwargs)

        def sevo_step(dt, _fi, va, co, **kwargs):
            return step(dt, self._fi_pct / 100.0, va, co if fixed_co is None else fixed_co, **kwargs)

        def sevo_commit(result, dt, temp_c=37.0):
            # The machine projects its own inspired concentration after preview.
            commit(result, dt, temp_c=temp_c)
            engine.state.fi_sevo = self._fi_pct

        pk.preview_exchange = sevo_preview  # type: ignore[assignment,method-assign]
        pk.step = sevo_step  # type: ignore[assignment,method-assign]
        pk.commit_integration = sevo_commit  # type: ignore[method-assign]

    @property
    def fi_pct(self) -> float:
        return self._fi_pct

    @fi_pct.setter
    def fi_pct(self, value: float) -> None:
        val = float(value)
        self._fi_pct = val
        self._pk._recorded_fi_agent = val / 100.0


def run_hemodynamic_replay(
    case: dict[str, Any],
    patient: Patient,
    grid: np.ndarray,
    *,
    onset: float,
    events: Sequence[tuple[float, Callable[[SimulationEngine], Any]]],
    propofol_mg_s: np.ndarray,
    remi_ug_s: np.ndarray,
    inspired_sevo: np.ndarray | None = None,
    vasopressor_ug_s: dict[str, np.ndarray] | None = None,
    extra_outputs: bool = False,
    include_rap: bool = False,
    forced_air_warming: bool = True,
    bag_mask_time: float | None = None,
    ett_time: float | None = None,
    vent_schedule: dict[str, Any] | None = None,
    patient_variability: bool = False,
    rng_seed: int = 1,
) -> np.ndarray:
    """Drive the full AnaSim engine with recorded anesthetic delivery, fluids, blood loss, and surgery.

    Returns an array of shape ``(len(grid), 3)`` with columns ``[map, hr, et_sevo]``,
    ``(len(grid), 7)`` with ``[map, hr, et_sevo, co, sv, svr, temp_c]`` when
    ``extra_outputs=True``, or ``(len(grid), 8)`` appending ``rap`` when both
    ``extra_outputs=True`` and ``include_rap=True``.
    """
    anestart_val = float(case["anestart"])
    aneend_val = float(case["aneend"])
    opstart_opt = optional_float(case, "opstart")
    opend_opt = optional_float(case, "opend")
    span_start = min(anestart_val, opstart_opt) if opstart_opt is not None else anestart_val
    span_end = max(aneend_val, opend_opt) if opend_opt is not None else aneend_val
    duration_h = max(1.0, (span_end - span_start) / 3600.0)
    cryst_opt = optional_float(case, "intraop_crystalloid")
    maint_fluid_ml_hr = (1.0 * patient.weight) if cryst_opt is None else (cryst_opt / duration_h)
    engine = SimulationEngine(
        patient,
        SimulationConfig(
            mode="awake",
            concomitant_opioids=True,
            patient_variability=patient_variability,
            rng_seed=rng_seed,
            maintenance_fluid_ml_hr=maint_fluid_ml_hr,
        ),
    )
    engine.start()
    engine.set_airway_mode("Mask")
    engine.set_fgf(6.0, 0.0)
    if forced_air_warming:
        engine.set_bair_hugger(38.0)

    sevo = RecordedSevo(engine) if inspired_sevo is not None else None

    colloid_ml_min = amount(case, "intraop_colloid") / duration_h / 60.0
    vt_default = min(0.6, 0.008 * patient.predicted_body_weight())
    pending = sorted(events, key=lambda event: event[0])
    sched_bag_active = sched_bag_vt = sched_bag_rr = None
    if vent_schedule is not None:
        bag_s = vent_schedule.get("bag_s")
        bag_vt = float(vent_schedule.get("bag_vt", min(0.5, 0.8 * vt_default)))
        bag_rr = float(vent_schedule.get("bag_rr", 10.0))
        ett_s = float(vent_schedule["ett_s"])
        bag_stop_s = float(vent_schedule.get("bag_stop_s", vent_schedule.get("intub_s", ett_s)))
        sched_bag_active = vent_schedule.get("bag_active")
        sched_bag_vt = vent_schedule.get("bag_vt_grid")
        sched_bag_rr = vent_schedule.get("bag_rr_grid")
        sched_vt = vent_schedule.get("vent_vt")
        sched_rr = vent_schedule.get("vent_rr")
        sched_peep = vent_schedule.get("vent_peep")
    elif ett_time is not None:
        ett_s = float(ett_time)
        bag_stop_s = ett_s
        bag_s = (
            float(bag_mask_time)
            if bag_mask_time is not None
            else (onset + 90.0 if ett_s > onset + 90.0 else None)
        )
        bag_vt = min(0.5, 0.8 * vt_default)
        bag_rr = 10.0
        sched_vt = sched_rr = sched_peep = None
    else:
        bag_s = None
        bag_vt = min(0.5, 0.8 * vt_default)
        bag_rr = 10.0
        ett_s = onset + 90.0
        bag_stop_s = ett_s
        sched_vt = sched_rr = sched_peep = None

    use_bag_grid = sched_bag_active is not None and len(sched_bag_active) == len(grid)
    bagged, ventilated = False, False
    next_colloid = max(onset, opstart_opt) if opstart_opt is not None else onset
    bag_key: tuple[bool, float, float] = (False, 0.0, 0.0)
    vent_key: tuple[float, float, float] | None = None
    next_vent_check = ett_s
    ncols = (8 if include_rap else 7) if extra_outputs else 3
    out = np.empty((len(grid), ncols), dtype=float)
    if extra_outputs:
        if include_rap:
            out[0] = (
                engine.state.map, engine.state.hr, engine.state.et_sevo,
                engine.state.co, engine.state.sv, engine.state.svr, engine.state.temp_c,
                engine.hemo.state.rap,
            )
        else:
            out[0] = (
                engine.state.map, engine.state.hr, engine.state.et_sevo,
                engine.state.co, engine.state.sv, engine.state.svr, engine.state.temp_c,
            )
    else:
        out[0] = engine.state.map, engine.state.hr, engine.state.et_sevo
    for i, dt in enumerate(np.diff(grid), start=1):
        now = grid[i - 1]
        while pending and pending[0][0] <= now:
            pending.pop(0)[1](engine)
        if not ventilated:
            if now < ett_s:
                if use_bag_grid and sched_bag_active is not None:
                    b_on = bool(sched_bag_active[i - 1]) and now < bag_stop_s
                    b_vt = float(sched_bag_vt[i - 1]) if sched_bag_vt is not None else bag_vt
                    b_rr = float(sched_bag_rr[i - 1]) if sched_bag_rr is not None else bag_rr
                    new_bag_key = (True, round(b_vt * 40.0) / 40.0, round(b_rr)) if b_on else (False, 0.0, 0.0)
                    if new_bag_key != bag_key:
                        if b_on:
                            engine.set_two_hand_mask(True)
                            engine.set_bag_mask_ventilation(True, rr=b_rr, vt=b_vt, p_max=20.0)
                        else:
                            engine.set_two_hand_mask(False)
                            engine.set_bag_mask_ventilation(False, p_max=0.0)
                        bag_key = new_bag_key
                        bagged = b_on
                else:
                    if not bagged and bag_s is not None and now >= bag_s and now < bag_stop_s:
                        engine.set_two_hand_mask(True)
                        engine.set_bag_mask_ventilation(True, rr=bag_rr, vt=bag_vt, p_max=20.0)
                        bagged = True
                    elif bagged and now >= bag_stop_s:
                        engine.set_two_hand_mask(False)
                        engine.set_bag_mask_ventilation(False, p_max=0.0)
                        bagged = False
            if now >= ett_s:
                cur_vt = float(sched_vt[i - 1]) if sched_vt is not None else vt_default
                cur_rr = float(sched_rr[i - 1]) if sched_rr is not None else 12.0
                cur_peep = float(sched_peep[i - 1]) if sched_peep is not None else 5.0
                engine.set_airway_mode("ETT")
                engine.set_vent_settings(rr=cur_rr, vt=cur_vt, peep=cur_peep, ie="1:2", mode="VCV")
                engine.set_vent_power(True)
                engine.set_fgf(1.0, 1.0)
                ventilated = True
                bagged = False
                bag_key = (False, 0.0, 0.0)
                vent_key = (round(cur_vt * 40.0) / 40.0, round(cur_rr), round(cur_peep * 2.0) / 2.0)
                next_vent_check = now + 30.0
        elif sched_vt is not None and now >= next_vent_check:
            cur_vt = float(sched_vt[i - 1])
            cur_rr = float(sched_rr[i - 1]) if sched_rr is not None else 12.0
            cur_peep = float(sched_peep[i - 1]) if sched_peep is not None else 5.0
            new_key = (round(cur_vt * 40.0) / 40.0, round(cur_rr), round(cur_peep * 2.0) / 2.0)
            if new_key != vent_key:
                engine.set_vent_settings(rr=cur_rr, vt=cur_vt, peep=cur_peep, ie="1:2", mode="VCV")
                vent_key = new_key
            next_vent_check = now + 30.0
        if colloid_ml_min and now >= next_colloid:
            engine.give_albumin(colloid_ml_min * 5.0)
            next_colloid += 300.0
        if sevo is not None and inspired_sevo is not None:
            sevo.fi_pct = float(inspired_sevo[i - 1])
        engine.infusion_rates["propofol"] = float(propofol_mg_s[i - 1])
        engine.infusion_rates["remi"] = float(remi_ug_s[i - 1])
        if vasopressor_ug_s:
            for drug_key, rate_arr in vasopressor_ug_s.items():
                engine.infusion_rates[drug_key] = float(rate_arr[i - 1])
        target_time = round(engine.state.time + float(dt), 9)
        advanced = step_headless(engine, float(dt))
        if not advanced or engine.state.time + 1e-6 < target_time:
            raise Excluded("trajectory truncated at 12-hour simulation limit")
        if extra_outputs:
            if include_rap:
                out[i] = (
                    engine.state.map, engine.state.hr, engine.state.et_sevo,
                    engine.state.co, engine.state.sv, engine.state.svr, engine.state.temp_c,
                    engine.hemo.state.rap,
                )
            else:
                out[i] = (
                    engine.state.map, engine.state.hr, engine.state.et_sevo,
                    engine.state.co, engine.state.sv, engine.state.svr, engine.state.temp_c,
                )
        else:
            out[i] = engine.state.map, engine.state.hr, engine.state.et_sevo
    return out


_ORIG_HEMO_INIT = hemodynamics.HemodynamicModel.__init__
_ORIG_INTUB_CLINICAL = disturbances.PROFILE_SPECS["stim_intubation_clinical"]
_ORIG_SURGERY_SPEC = disturbances.PROFILE_SPECS["stim_sustained_surgery"]
_ORIG_ANESTH_ATTRS = {
    "CV_OPIOID_PRESSURE_C50": anesthesia_pd.CV_OPIOID_PRESSURE_C50,
    "CV_OPIOID_PRESSURE_GAMMA": anesthesia_pd.CV_OPIOID_PRESSURE_GAMMA,
    "CV_OPIOID_PRESSURE_PROP_ALPHA": anesthesia_pd.CV_OPIOID_PRESSURE_PROP_ALPHA,
    "CV_OPIOID_PRESSURE_PROP_C50": anesthesia_pd.CV_OPIOID_PRESSURE_PROP_C50,
    "CV_OPIOID_HR_C50": anesthesia_pd.CV_OPIOID_HR_C50,
    "CV_OPIOID_HR_GAMMA": anesthesia_pd.CV_OPIOID_HR_GAMMA,
    "CV_OPIOID_HR_PROP_ALPHA": anesthesia_pd.CV_OPIOID_HR_PROP_ALPHA,
    "CV_OPIOID_HR_PROP_C50": anesthesia_pd.CV_OPIOID_HR_PROP_C50,
    "CV_OPIOID_HR_PROP_GAMMA": anesthesia_pd.CV_OPIOID_HR_PROP_GAMMA,
}


def _to_tuples(val: Any) -> Any:
    if isinstance(val, list):
        return tuple(_to_tuples(v) for v in val)
    return val


def _restore_module_overrides() -> None:
    disturbances.PROFILE_SPECS["stim_intubation_clinical"] = _ORIG_INTUB_CLINICAL
    disturbances.PROFILE_SPECS["stim_sustained_surgery"] = _ORIG_SURGERY_SPEC
    for attr, orig in _ORIG_ANESTH_ATTRS.items():
        setattr(anesthesia_pd, attr, orig)


_HEMO_CONFIG_KEYS: frozenset[str] = frozenset(hemodynamics.HemodynamicConfig.__dataclass_fields__)


def apply_hemo_override(override: dict[str, Any] | None) -> None:
    """Configure process-local HemodynamicConfig and stimulus/anesthesia constant overrides."""
    global _ACTIVE_HEMO_OVERRIDE
    if not override:
        _restore_module_overrides()
        hemodynamics.HemodynamicModel.__init__ = _ORIG_HEMO_INIT  # type: ignore[method-assign]
        _ACTIVE_HEMO_OVERRIDE = None
        return

    # Parse and validate every key/value before mutating any module globals so an
    # invalid override can never leave partial process-wide state behind.
    hemo_fields: dict[str, Any] = {}
    anest_pd_fields: dict[str, float] = {}
    stretch = None
    plateau = None
    intensity = None
    tonic_svr = None
    _anest_pd_attr = {
        "_cv_opioid_pressure_c50": "CV_OPIOID_PRESSURE_C50",
        "_cv_opioid_pressure_gamma": "CV_OPIOID_PRESSURE_GAMMA",
        "_cv_opioid_pressure_prop_alpha": "CV_OPIOID_PRESSURE_PROP_ALPHA",
        "_cv_opioid_pressure_prop_c50": "CV_OPIOID_PRESSURE_PROP_C50",
        "_cv_opioid_hr_c50": "CV_OPIOID_HR_C50",
        "_cv_opioid_hr_gamma": "CV_OPIOID_HR_GAMMA",
        "_cv_opioid_hr_prop_alpha": "CV_OPIOID_HR_PROP_ALPHA",
        "_cv_opioid_hr_prop_c50": "CV_OPIOID_HR_PROP_C50",
        "_cv_opioid_hr_prop_gamma": "CV_OPIOID_HR_PROP_GAMMA",
    }
    for k, v in override.items():
        if k == "_clinical_stretch":
            stretch = float(v)
        elif k == "_clinical_plateau":
            plateau = float(v)
        elif k == "_clinical_intensity":
            intensity = float(v)
        elif k == "_tonic_svr_fraction":
            tonic_svr = float(v)
        elif k in _anest_pd_attr:
            anest_pd_fields[_anest_pd_attr[k]] = float(v)
        elif k in _HEMO_CONFIG_KEYS:
            hemo_fields[k] = _to_tuples(v)
        else:
            raise ValueError(f"Unknown hemodynamic override key: {k!r}")

    _restore_module_overrides()
    hemodynamics.HemodynamicModel.__init__ = _ORIG_HEMO_INIT  # type: ignore[method-assign]
    for attr_name, fval in anest_pd_fields.items():
        setattr(anesthesia_pd, attr_name, fval)

    if stretch is not None or plateau is not None or intensity is not None:
        base_pts = disturbances.PROFILE_SPECS["stim_intubation_pulse"].points.copy()
        s_val = disturbances.CLINICAL_STRETCH if stretch is None else stretch
        p_val = 0.0 if plateau is None else plateau
        i_val = disturbances.CLINICAL_INTENSITY if intensity is None else intensity
        peak_t = 45.0
        base_pts[:, 0] = np.where(base_pts[:, 0] > peak_t, peak_t + (base_pts[:, 0] - peak_t) * s_val, base_pts[:, 0])
        if p_val > 0.0:
            level = p_val * np.array([36.0, 0.46, 14.7])
            after = base_pts[:, 0] >= peak_t + 45.0 * s_val
            base_pts[after, 2:] = np.maximum(base_pts[after, 2:], level)
        disturbances.PROFILE_SPECS["stim_intubation_clinical"] = replace(
            _ORIG_INTUB_CLINICAL, points=base_pts, finite=p_val <= 0.0, sympathetic_intensity=i_val,
        )
    if tonic_svr is not None:
        disturbances.PROFILE_SPECS["stim_sustained_surgery"] = replace(
            _ORIG_SURGERY_SPEC, tonic_svr_fraction=tonic_svr,
        )

    _ACTIVE_HEMO_OVERRIDE = dict(override) if override else None

    if not hemo_fields:
        return

    def init(self, patient, config=None):
        _ORIG_HEMO_INIT(self, patient, replace(config or hemodynamics.HemodynamicConfig(), **hemo_fields))

    hemodynamics.HemodynamicModel.__init__ = init  # type: ignore[method-assign]


_ACTIVE_HEMO_OVERRIDE: dict[str, Any] | None = None


@contextlib.contextmanager
def hemo_override_context(override: dict[str, Any] | None) -> Iterator[None]:
    """Nestable context manager that applies a process-local override (or defaults) and restores prior state on exit."""
    prev_override = dict(_ACTIVE_HEMO_OVERRIDE) if _ACTIVE_HEMO_OVERRIDE is not None else None
    try:
        apply_hemo_override(override or None)
        yield
    finally:
        apply_hemo_override(prev_override)


def expand_override_grid(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a JSON dict of {field: [v1, v2, ...]} into a Cartesian list of override dicts."""
    if not spec:
        return []
    keys = list(spec.keys())
    values = [v if isinstance(v, list) else [v] for v in spec.values()]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values)]


def fit(stats: np.ndarray):
    """Maximum-likelihood mean errors by period, patient SD, and reading SD.

    Errors are normal with a patient-level offset and independent reading
    noise, so a patient's covariance is compound symmetric.
    """
    count = np.asarray(stats[..., 0], dtype=float)
    total = np.asarray(stats[..., 1], dtype=float)
    squares = np.asarray(stats[..., 2], dtype=float)
    n = count.sum(axis=1)
    n_obs = float(n.sum())
    periods = count.shape[1]
    c_col = count.sum(axis=0)
    t_col = total.sum(axis=0)
    t_row = total.sum(axis=1)
    total_sq = float(squares.sum())
    pos = c_col > 0.0
    c_pos = count[:, pos] if np.any(pos) else np.empty((len(n), 0), dtype=float)
    c_diag = np.diag(c_col[pos]) if np.any(pos) else np.empty((0, 0), dtype=float)

    def _eval_rho(rho: float) -> tuple[float, np.ndarray, float]:
        a = rho / (1.0 + n * rho) if rho > 0.0 else np.zeros_like(n)
        mean = np.full(periods, np.nan, dtype=float)
        if c_pos.shape[1] == 1:
            p_idx = int(np.flatnonzero(pos)[0])
            col = c_pos[:, 0]
            denom = float(c_col[p_idx] - np.dot(a, col * col))
            mean[p_idx] = (float(t_col[p_idx] - np.dot(a, col * t_row))) / denom if denom > 0.0 else np.nan
        elif c_pos.shape[1] > 1:
            mat = c_diag - (c_pos.T * a) @ c_pos
            rhs = t_col[pos] - (c_pos.T * a) @ t_row
            mean[pos] = np.linalg.solve(mat, rhs)
        mean_pos = np.where(np.isfinite(mean[pos]), mean[pos], 0.0) if c_pos.shape[1] > 0 else np.empty(0, dtype=float)
        residual = t_row - (c_pos @ mean_pos if c_pos.shape[1] > 0 else 0.0)
        residual_sq = (
            total_sq
            - 2.0 * float(np.dot(mean_pos, t_col[pos]))
            + float(np.dot(mean_pos * mean_pos, c_col[pos]))
        )
        q_num = max(1e-30, residual_sq - float(np.dot(a, residual * residual)))
        within = q_num / max(1.0, n_obs)
        nll = 0.5 * (n_obs * math.log(within) + float(np.sum(np.log1p(n * rho))) + n_obs)
        return nll, mean, within

    from scipy.optimize import minimize_scalar

    result = minimize_scalar(
        lambda log_rho: _eval_rho(math.exp(log_rho))[0],
        bounds=(-20.0, 20.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    best_rho = math.exp(float(result.x))
    best_nll, best_mean, best_within = _eval_rho(best_rho)
    zero_nll, zero_mean, zero_within = _eval_rho(0.0)
    if zero_nll < best_nll:
        best_rho, best_mean, best_within = 0.0, zero_mean, zero_within
    return best_mean, float(math.sqrt(best_rho * best_within)), float(math.sqrt(best_within))


def estimate(rows, rule, by_period, rng):
    """Fitted mean errors with patient-bootstrap 95% intervals."""
    stats = np.array([row[rule]["stats"] for row in rows])
    if not by_period:
        stats = stats.sum(axis=1, keepdims=True)
    means, between, within = fit(stats)
    boot = np.array([fit(stats[rng.integers(0, len(stats), len(stats))])[0] for _ in range(BOOTSTRAP)])
    low = np.full(boot.shape[1], np.nan, dtype=float)
    high = np.full(boot.shape[1], np.nan, dtype=float)
    for col in range(boot.shape[1]):
        valid = boot[:, col]
        valid = valid[np.isfinite(valid)]
        if len(valid):
            low[col], high[col] = np.percentile(valid, [2.5, 97.5])
    return [(float(m), float(lo), float(hi)) for m, lo, hi in zip(means, low, high, strict=True)], between, within, int(stats[..., 0].sum())


def _hemo_stratum(row: dict[str, Any]) -> tuple[bool, bool, int]:
    age_bin = 0 if row.get("age", 40.0) < 45 else (1 if row.get("age", 40.0) < 60 else (2 if row.get("age", 40.0) < 70 else 3))
    return (bool(row.get("treated")), bool(row.get("hypertensive")), age_bin)


def cv_hemodynamic_stability(rows: list[dict[str, Any]], *, n_folds: int = 5, seed: int = 20261024, rule: str = "primary") -> dict[str, Any] | None:
    """Fold-by-fold mixed-effects mean error across patient-grouped stratified folds."""
    if len(rows) < max(n_folds * 2, 10):
        return None
    splits = kfold_splits(
        rows,
        n_folds=n_folds,
        seed=seed,
        group_key=lambda r: r.get("subjectid", r["caseid"]),
        strata=_hemo_stratum,
    )
    fold_means = []
    for _, val_idx in splits:
        val_stats = np.array([rows[i][rule]["stats"] for i in val_idx]).sum(axis=1, keepdims=True)
        mean, _, _ = fit(val_stats)
        fold_means.append(float(mean[0]))
    return {
        "n_folds": n_folds,
        "fold_means": fold_means,
        "mean": float(np.mean(fold_means)),
        "sd": float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0,
        "min": float(np.min(fold_means)),
        "max": float(np.max(fold_means)),
    }


def _cv_period_score(raw_stats: np.ndarray) -> tuple[float, float, list[float]]:
    """Return `(objective, pooled_mean, period_means)` preventing early-vs-late bias cancellation."""
    pooled = float(fit(raw_stats.sum(axis=1, keepdims=True))[0][0])
    if raw_stats.shape[1] >= 2 and bool(np.all(raw_stats[..., 0].sum(axis=0) >= 5)):
        per_means = [float(m) for m in fit(raw_stats)[0]]
        return float(sum(abs(m) for m in per_means)), pooled, per_means
    return abs(pooled), pooled, [pooled]


def cv_hemodynamic_grid(
    candidate_results: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    *,
    n_folds: int = 5,
    seed: int = 20261024,
    rule: str = "primary",
) -> dict[str, Any]:
    """Select the lowest period-balanced |bias| hemodynamic override inside each training fold and score out-of-fold."""
    if not candidate_results:
        raise ValueError("candidate_results must be non-empty")
    common_ids = sorted(set.intersection(*(set(r["caseid"] for r in rows) for _, rows in candidate_results)))
    indexed = [
        (override, {r["caseid"]: r for r in rows if r["caseid"] in common_ids})
        for override, rows in candidate_results
    ]
    ref_rows = [indexed[0][1][cid] for cid in common_ids]
    splits = kfold_splits(
        ref_rows,
        n_folds=n_folds,
        seed=seed,
        group_key=lambda r: r.get("subjectid", r["caseid"]),
        strata=_hemo_stratum,
    )
    oof_rows: list[dict[str, Any]] = []
    fold_choices: list[dict[str, Any]] = []
    for fold_num, (train_idx, val_idx) in enumerate(splits, start=1):
        train_ids = [ref_rows[i]["caseid"] for i in train_idx]
        val_ids = [ref_rows[i]["caseid"] for i in val_idx]
        best_score = float("inf")
        best_override: dict[str, Any] = {}
        best_map: dict[int, dict[str, Any]] = {}
        best_train_mean = 0.0
        for override, row_map in indexed:
            tr_raw = np.array([row_map[cid][rule]["stats"] for cid in train_ids])
            score, tr_mean, _ = _cv_period_score(tr_raw)
            if score < best_score:
                best_score = score
                best_override = override
                best_map = row_map
                best_train_mean = tr_mean
        val_stats = np.array([best_map[cid][rule]["stats"] for cid in val_ids]).sum(axis=1, keepdims=True)
        val_mean = float(fit(val_stats)[0][0])
        oof_rows.extend(best_map[cid] for cid in val_ids)
        fold_choices.append(
            dict(fold=fold_num, override=best_override, train_mean=best_train_mean, val_mean=val_mean, n_val=len(val_ids))
        )
    rng = np.random.default_rng(seed)
    [(oof_mean, oof_lo, oof_hi)], oof_between, oof_within, oof_readings = estimate(oof_rows, rule, False, rng)
    oof_raw = np.array([r[rule]["stats"] for r in oof_rows])
    _, _, oof_period_means = _cv_period_score(oof_raw)
    full_scores: list[dict[str, Any]] = []
    for override, row_map in indexed:
        all_raw = np.array([row_map[cid][rule]["stats"] for cid in common_ids])
        obj, mean_err, per_means = _cv_period_score(all_raw)
        full_scores.append(
            dict(override=override, mean_error=mean_err, period_means=per_means, objective=obj)
        )
    best_full = min(full_scores, key=lambda s: float(s["objective"]))
    return {
        "n_folds": n_folds,
        "n_cases": len(common_ids),
        "oof_mean": float(oof_mean),
        "oof_ci": [float(oof_lo), float(oof_hi)],
        "oof_period_means": oof_period_means,
        "oof_patient_sd": oof_between,
        "oof_reading_sd": oof_within,
        "oof_readings": oof_readings,
        "fold_choices": fold_choices,
        "full_scores": full_scores,
        "best_full": best_full,
    }


def hemo_subgroup_rows(rows: list[dict[str, Any]], *, legacy_label: str) -> list[tuple[str, list[dict[str, Any]]]]:
    """Standard stratified subgroup breakdown for expanded hemodynamic reports."""
    return [
        ("All patients", rows),
        (legacy_label, [r for r in rows if r.get("legacy_core")]),
        ("No vasoactive drug", [r for r in rows if not r["treated"]]),
        ("Vasoactive-treated", [r for r in rows if r["treated"]]),
        ("Normotensive", [r for r in rows if not r.get("hypertensive")]),
        ("Hypertensive", [r for r in rows if r.get("hypertensive")]),
        ("ASA 1-2", [r for r in rows if r.get("asa") in ("1", "2")]),
        ("ASA 3", [r for r in rows if r.get("asa") == "3"]),
        ("BMI under 30", [r for r in rows if r.get("bmi", 0.0) < 30.0]),
        ("BMI 30 and over", [r for r in rows if r.get("bmi", 0.0) >= 30.0]),
        ("Open, supine", [r for r in rows if r.get("procedure") == "Open, supine"]),
        ("Laparoscopic or robotic, supine", [r for r in rows if r.get("procedure") == "Laparoscopic or robotic, supine"]),
        ("Other positions", [r for r in rows if r.get("procedure") == "Other positions"]),
        ("Age under 45", [r for r in rows if r["age"] < 45]),
        ("Age 45-59", [r for r in rows if 45 <= r["age"] < 60]),
        ("Age 60-69", [r for r in rows if 60 <= r["age"] < 70]),
        ("Age 70 and over", [r for r in rows if r["age"] >= 70]),
    ]


def mean_ci(values, rng, *, n_boot: int = BOOTSTRAP, digits: int = 1, include_n: bool = True) -> str:
    arr = np.asarray(values, dtype=float)
    triple = _stats_mean_ci(arr, n_boot=n_boot, rng=rng)
    text = _fmt_mean_ci(triple, digits=digits)
    return f"{text}, n={int(np.sum(np.isfinite(arr)))}" if include_n else text


def format_vent_note(rows: Sequence[dict[str, Any]], *, fallback_intubation_s: float) -> str:
    """Format the shared induction bag-mask and ETT ventilator summary sentence."""
    bag_vals = [r["bag_s_rel"] for r in rows if r.get("bag_s_rel") is not None]
    ett_vals = [r["ett_s_rel"] for r in rows if r.get("ett_s_rel") is not None]
    peep_vals = [r["initial_peep"] for r in rows if r.get("initial_peep") is not None]
    n_primus_ett = sum(1 for r in rows if r.get("ett_source") in ("primus_set", "primus_tv"))
    if ett_vals and bag_vals and peep_vals:
        return (
            f"Pre-intubation bag-mask ventilation starts once Primus plateau pressure reaches 8 cmH₂O and TV reaches 150 mL, "
            f"median {np.median(bag_vals):.0f} s in {len(bag_vals)}/{len(rows)} cases, and pauses for laryngoscopy stimulation "
            f"30 s before mechanical ventilator onset. ETT ventilation replays recorded VT, RR, and PEEP, median "
            f"{np.median(peep_vals):.0f} cmH₂O, starting at Primus ventilator onset, median {np.median(ett_vals):.0f} s, "
            f"detected in {n_primus_ett}/{len(rows)} cases with a {fallback_intubation_s:.0f} s fallback."
        )
    return f"Intubation stimulation and ETT mechanical ventilation start {fallback_intubation_s / 60:.1f} minutes after propofol."


def report_header(title: str, settings: dict[str, Any]) -> list[str]:
    return [f"# {title}", "", f"Generated {settings['generated']}.", ""]


def cv_stability_lines(stability: dict[str, Any] | None) -> list[str]:
    if not stability:
        return []
    fold_str = ", ".join(f"{m:.1f}" for m in stability["fold_means"])
    fold_prefix = "Fivefold" if stability["n_folds"] == 5 else f"{stability['n_folds']}-fold"
    return [
        "",
        f"{fold_prefix} stratified fold means: {fold_str} mmHg "
        f"(mean {stability['mean']:.1f}, SD {stability['sd']:.1f}).",
    ]


def cv_grid_lines(cv_grid: dict[str, Any] | None) -> list[str]:
    if not cv_grid:
        return []
    fold_prefix = "Fivefold" if cv_grid["n_folds"] == 5 else f"{cv_grid['n_folds']}-fold"
    return [
        "",
        "## Cross-validated parameter grid",
        "",
        f"{fold_prefix} out-of-fold MAP error across {cv_grid['n_cases']} patients: "
        f"{cv_grid['oof_mean']:.1f} ({cv_grid['oof_ci'][0]:.1f} to {cv_grid['oof_ci'][1]:.1f}) mmHg "
        f"(patient SD {cv_grid['oof_patient_sd']:.1f}, reading SD {cv_grid['oof_reading_sd']:.1f}).",
        f"Best full-cohort candidate: `{json.dumps(cv_grid['best_full']['override'])}` "
        f"(mean error {cv_grid['best_full']['mean_error']:.2f} mmHg).",
        "",
        "| Fold | Selected override | Train mean (mmHg) | Val mean (mmHg) | n_val |",
        "|---:|---|---:|---:|---:|",
        *(
            f"| {fc['fold']} | `{json.dumps(fc['override'])}` | {fc['train_mean']:.2f} | {fc['val_mean']:.2f} | {fc['n_val']} |"
            for fc in cv_grid["fold_choices"]
        ),
    ]


def report_footer(exclusions: list[dict[str, Any]]) -> list[str]:
    counts = sorted(Counter(r["exclusion"] for r in exclusions).items())
    exc_line = "Exclusions: " + ("; ".join(f"{reason}: {count}" for reason, count in counts) if counts else "none") + "."
    return [
        "",
        exc_line,
        "",
        f"Source: [VitalDB]({SOURCE}), Lee et al., *Scientific Data* 2022, CC BY 4.0.",
        "",
    ]


def score_cuff_summary(
    row: dict[str, Any],
    patient: Patient,
    case: dict[str, Any],
    *,
    times: np.ndarray,
    cuff_map: np.ndarray,
    cuff_sbp: np.ndarray,
    cuff_hr: np.ndarray,
    grid: np.ndarray,
    predicted_map: np.ndarray,
    onset: float,
    incision: float,
    baseline_map: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standard pre-incision cuff summary fields shared by TIVA and sevoflurane replays."""
    model_map = cuff_model(times, grid, predicted_map)
    errors, seconds = model_map - cuff_map, times - onset
    summary: dict[str, Any] = {
        **row,
        "age": float(patient.age),
        "bmi": round(float(patient.bmi), 2),
        "baseline_map": baseline_map,
        "has_preop_hb": optional_float(case, "preop_hb") is not None,
        "has_preop_cr": patient.creatinine_clearance_ml_min is not None,
        "readings": len(times),
        **(extra or {}),
        "median_error": float(np.median(errors)),
    }
    for rule, limits in (("primary", STOP), ("sensitivity", SENSITIVITY)):
        summary[rule] = rule_stats(errors, seconds, cuff_map, cuff_sbp, cuff_hr, limits)
    summary["posting"] = rule_stats(
        np.interp(times, grid, predicted_map) - cuff_map, seconds, cuff_map, cuff_sbp, cuff_hr, STOP,
    )
    summary["course"] = course(seconds, cuff_map, model_map, baseline_map, incision - onset)
    win_u, win_s = window_errors(errors, seconds, cuff_map, cuff_sbp, cuff_hr, STOP)
    summary["window_err"] = win_u
    summary["window_err_stopped"] = win_s
    return summary


def surgery_subgroup_table_lines(
    rows: Sequence[dict[str, Any]],
    rng: np.random.Generator,
    *,
    with_rise: bool = False,
) -> list[str]:
    """Render untreated surgery MAP/HR errors (and optional pre-incision-to-surgery MAP rise) by procedure."""
    groups = [
        ("All without vasoactive drugs", list(rows)),
        ("Open, supine", [r for r in rows if r.get("procedure") == "Open, supine"]),
        (
            "Laparoscopic or robotic, supine",
            [r for r in rows if r.get("procedure") == "Laparoscopic or robotic, supine"],
        ),
        ("Other positions", [r for r in rows if r.get("procedure") == "Other positions"]),
    ]
    if with_rise:
        lines = [
            "| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) | Measured rise, mmHg | Predicted rise, mmHg |",
            "|---|---:|---|---|---|---|",
        ]
    else:
        lines = [
            "| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |",
            "|---|---:|---|---|",
        ]
    for label, group in groups:
        if len(group) < 3:
            continue
        if with_rise:
            map_err = [r["maintenance"]["map"]["predicted"] - r["maintenance"]["map"]["observed"] for r in group]
            hr_err = [r["maintenance"]["hr"]["predicted"] - r["maintenance"]["hr"]["observed"] for r in group]
            rec_rise = [r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"] for r in group]
            mod_rise = [r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"] for r in group]
            lines.append(
                f"| {label} | {len(group)} | {mean_ci(map_err, rng, include_n=False)} | "
                f"{mean_ci(hr_err, rng, include_n=False)} | {mean_ci(rec_rise, rng, include_n=False)} | "
                f"{mean_ci(mod_rise, rng, include_n=False)} |"
            )
        else:
            map_err = [
                (r["maintenance"]["map"]["predicted"] - r["maintenance"]["map"]["observed"])
                if isinstance(r["maintenance"]["map"], dict)
                else r["maintenance"]["map"]
                for r in group
            ]
            hr_err = [
                (r["maintenance"]["hr"]["predicted"] - r["maintenance"]["hr"]["observed"])
                if isinstance(r["maintenance"]["hr"], dict)
                else r["maintenance"]["hr"]
                for r in group
            ]
            lines.append(
                f"| {label} | {len(group)} | {mean_ci(map_err, rng, include_n=False)} | "
                f"{mean_ci(hr_err, rng, include_n=False)} |"
            )
    return lines


def hemo_summary_table_lines(
    groups: Sequence[tuple[str, list[dict[str, Any]]]], rng: np.random.Generator,
) -> list[str]:
    """Render the standard stratified MAP error table."""
    lines = [
        "| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for label, group in groups:
        if len(group) < 5:
            continue
        [(mean, low, high)], between, within, used = estimate(group, "primary", False, rng)
        lines.append(
            f"| {label} | {len(group)} | {used} | {mean:.1f} ({low:.1f} to {high:.1f}) | {between:.1f} | {within:.1f} |"
        )
    return lines


def hemo_period_line(rows: list[dict[str, Any]], rng: np.random.Generator) -> list[str]:
    """Render the before-10-min / from-10-min summary line."""
    by_period, _, _, _ = estimate(rows, "primary", True, rng)
    return [
        "",
        "By time after propofol, all patients: "
        + "; ".join(
            f"{name} {m:.1f} ({lo:.1f} to {hi:.1f})"
            for name, (m, lo, hi) in zip(("before 10 min", "from 10 min"), by_period, strict=True)
        )
        + " mmHg.",
    ]


def hemo_worker_init(
    override: dict[str, Any],
    cache: Path,
    induction_only: bool = False,
    maint_open_supine: bool = False,
) -> None:
    global _INDUCTION_ONLY, _MAINT_OPEN_SUPINE_ONLY
    _INDUCTION_ONLY = induction_only
    _MAINT_OPEN_SUPINE_ONLY = maint_open_supine
    vitaldb_data.CACHE = cache
    apply_hemo_override(override)


def _case_duration_key(item: Any) -> float:
    case = item[0]
    try:
        return float(case.get("opend", 0.0)) - float(case.get("anestart", 0.0))
    except (TypeError, ValueError):
        return 0.0


def run_hemo_pool(
    evaluate_fn: Callable[[Any, float], dict[str, Any]],
    pool: Sequence[Any],
    dt: float,
    workers: int,
    override: dict[str, Any],
    cache: Path,
    *,
    induction_only: bool = False,
    maint_open_supine: bool = False,
) -> list[dict[str, Any]]:
    if workers <= 1:
        global _INDUCTION_ONLY, _MAINT_OPEN_SUPINE_ONLY
        prev_cache = vitaldb_data.CACHE
        prev_ind = _INDUCTION_ONLY
        prev_maint = _MAINT_OPEN_SUPINE_ONLY
        try:
            hemo_worker_init(override, cache, induction_only, maint_open_supine)
            return [evaluate_fn(item, dt) for item in pool]
        finally:
            vitaldb_data.CACHE = prev_cache
            _INDUCTION_ONLY = prev_ind
            _MAINT_OPEN_SUPINE_ONLY = prev_maint
            apply_hemo_override(None)
    # Schedule longest cases first with chunksize=1 to avoid straggler workers.
    order = sorted(range(len(pool)), key=lambda idx: _case_duration_key(pool[idx]), reverse=True)
    ordered_pool = [pool[idx] for idx in order]
    with ProcessPoolExecutor(
        workers,
        initializer=hemo_worker_init,
        initargs=(override, cache, induction_only, maint_open_supine),
    ) as executor:
        ordered_results = list(executor.map(evaluate_fn, ordered_pool, [dt] * len(ordered_pool), chunksize=1))
    results: list[dict[str, Any]] = [{}] * len(pool)
    for orig_idx, res in zip(order, ordered_results, strict=True):
        results[orig_idx] = res
    return results


def run_hemo_cli(
    *,
    description: str,
    stem_name: str,
    required_tracks: Sequence[str],
    eligible_fn: Callable[[dict[str, str], dict[str, str]], bool],
    evaluate_fn: Callable[[Any, float], dict[str, Any]],
    report_fn: Callable[[dict[str, Any], dict[str, Any]], str],
    default_output: Path,
    extra_pool_fn: Callable[
        [list[tuple[dict[str, str], dict[str, str]]], Path],
        list[tuple[dict[str, str], dict[str, str]]],
    ] | None = None,
) -> None:
    """Shared CLI entrypoint for VitalDB hemodynamic replay scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--override", default="{}", help="JSON HemodynamicConfig fields for model comparisons")
    parser.add_argument("--cv-grid", default="{}", help="JSON dict of {field: [values]} for k-fold CV parameter sweep")
    parser.add_argument("--folds", type=int, default=5, help="Patient-grouped stratified CV folds")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--induction-only", action="store_true", help="Stop replay at incision (skip surgery)")
    parser.add_argument("--maint-open-supine-only", action="store_true", help="Replay maintenance only for untreated open supine cases")
    parser.add_argument("--retained-ids", type=Path, default=None, help="Optional JSON list (or result JSON) of caseids to replay")
    args = parser.parse_args()
    vitaldb_data.CACHE = args.cache
    override = json.loads(args.override)
    grid_spec = json.loads(args.cv_grid)

    allowed_ids: set[int] | None = None
    if args.retained_ids is not None:
        raw_ids = json.loads(args.retained_ids.read_text(encoding="utf-8"))
        if isinstance(raw_ids, dict) and "rows" in raw_ids:
            allowed_ids = {int(r["caseid"]) for r in raw_ids["rows"]}
            for r in raw_ids.get("exclusions", []):
                if "maintenance_no_bis" in r:
                    allowed_ids.add(int(r["caseid"]))
        else:
            allowed_ids = {int(x) for x in raw_ids}

    full_primary_pool = domain_cases(
        required_tracks, open_supine_only=False, eligible_fn=eligible_fn, cache=args.cache,
    )
    extra_pool: list[tuple[dict[str, str], dict[str, str]]] = (
        extra_pool_fn(full_primary_pool, args.cache)
        if (extra_pool_fn is not None and not args.induction_only)
        else []
    )
    primary_pool = [
        (case, trk)
        for case, trk in full_primary_pool
        if allowed_ids is None or int(case["caseid"]) in allowed_ids
    ]
    filtered_extra = [
        (case, trk)
        for case, trk in extra_pool
        if allowed_ids is None or int(case["caseid"]) in allowed_ids
    ]
    pool = primary_pool + filtered_extra
    results = run_hemo_pool(
        evaluate_fn, pool, args.dt, args.workers, override, args.cache,
        induction_only=args.induction_only,
        maint_open_supine=args.maint_open_supine_only,
    )
    rows = [r for r in results if "exclusion" not in r]
    exclusions = [r for r in results if "exclusion" in r]
    data: dict[str, Any] = dict(
        eligible=len(primary_pool),
        rows=rows,
        exclusions=exclusions,
        cv_stability=cv_hemodynamic_stability(rows, n_folds=args.folds, seed=args.seed),
    )
    if extra_pool_fn is not None:
        data["eligible_no_bis_maint"] = len(filtered_extra)
    if grid_spec:
        retained_ids = {r["caseid"] for r in rows}
        retained_pool = [item for item in pool if int(item[0]["caseid"]) in retained_ids]
        candidates = expand_override_grid(grid_spec)
        candidate_results = []
        for cand in candidates:
            merged = {**override, **cand}
            if merged == override:
                candidate_results.append((merged, rows))
            else:
                cand_res = run_hemo_pool(
                    evaluate_fn, retained_pool, args.dt, args.workers, merged, args.cache, induction_only=True,
                )
                candidate_results.append((merged, [r for r in cand_res if "exclusion" not in r]))
        data["cv_grid"] = cv_hemodynamic_grid(candidate_results, n_folds=args.folds, seed=args.seed)

    settings = dict(
        generated=datetime.now(UTC).date().isoformat(),
        dt=args.dt,
        seed=args.seed,
        folds=args.folds,
        override=override,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / stem_name
    write_json_atomic(stem.with_suffix(".json"), dict(settings=settings, **data))
    stem.with_suffix(".md").write_text(report_fn(data, settings))
    print(f"Report: {stem.with_suffix('.md')}", flush=True)


def tiva_eligible(case: dict[str, Any], tracks: dict[str, str]) -> bool:
    """Domain TIVA cases with propofol/remifentanil pumps, BIS/gas tracks, and no adjunct boluses."""
    return (
        all(name in tracks for name in TIVA_TRACKS)
        and any(name in tracks for name in REMI_RATES)
        and all(amount(case, key) == 0 for key in ("intraop_ppf", "intraop_mdz", "intraop_ftn"))
        and not any(f"Orchestra/{drug}_RATE" in tracks for drug in ("DEX2", "DEX4"))
    )


def replay_propofol(patient: Patient, grid: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Replay PPF20 (20 mg/mL; PK input mg/s, Ce mcg/mL) and return smoothed BIS."""
    pk = PropofolPKEleveld(patient, concomitant_opioids=True)
    bis = BISModel(patient)
    predicted = np.empty(len(grid))
    smooth = predicted[0] = bis.baseline
    for i, dt in enumerate(np.diff(grid), start=1):
        pk.step(float(dt), float((volume[i] - volume[i - 1]) * 20.0 / dt))
        target = bis.step(float(dt), pk.state.ce)
        smooth += -math.expm1(-dt / BIS_DISPLAY_TAU_S) * (target - smooth)
        predicted[i] = smooth
    return predicted
