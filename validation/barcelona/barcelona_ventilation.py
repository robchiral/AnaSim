"""Out-of-sample respiratory waveform and expiratory time-constant check on Barcelona SICU.

Screens all 145 paired 125 Hz airway-pressure (`AWP_WAV`, cmH2O) and flow (`FLOW_WAV`, L/min)
recordings in `barcelona-sicu-signals/1.0.0` (Hospital Clínic de Barcelona surgical ICU)
for steady 2-minute segments with:
  1. Recoverable ventilator settings and mode (volume-controlled vs pressure-controlled),
  2. Balanced inspiratory and expiratory tidal volumes (`|VTi - VTe| / VTe <= 8%`),
  3. Evidence of passive breathing (regular mandatory timing, zero logged spontaneous rate
     when `VENT_RR_SPONT` is present, no negative pre-inspiratory trigger scoop, smooth
     inspiratory profile, and monotonic passive expiratory decay without cough surges).

No AnaSim parameters are fitted to Barcelona SICU. Matched-mechanics simulations use
frozen AnaSim ventilator, tissue viscoelasticity (Jonson 1993), tube/valve resistance,
airway sensor, and capnograph parameters to evaluate airway pressure and flow breath
shapes, peak expiratory flow, Guttmann (1995) 5-slice passive expiratory time constants,
and capnogram morphology out of sample.
"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import anasim.machine.ventilator as ventilator_mod  # noqa: E402
from anasim.machine.ventilator import AnesthesiaVentilator  # noqa: E402
from anasim.monitors.airway import AirwaySensor  # noqa: E402
from anasim.monitors.capno import Capnograph  # noqa: E402
from anasim.physiology.resp_mech import RespiratoryMechanics  # noqa: E402
from validation.barcelona.barcelona_data import (  # noqa: E402
    CACHE_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE_URL,
    PhysioNetClient,
    discover_paired_ventilator_records,
    load_cached_session,
    load_physionet_credentials,
    reconstruct_waveform_times,
    stream_and_cache_ventilator_sessions,
)
from validation.stats import (  # noqa: E402
    fmt_med_iqr,
    median_iqr,
    utc_date,
    write_results,
)

LEAD_SAMPLES = 5
WINDOW_SEC = 120.0
STRIDE_SEC = 60.0

# Guttmann et al. (1995) five equal volume slices after the post-peak flow inflection point (IP)
SLICE_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass
class ScreenedWindow:
    """One screened 2-minute passive mechanical ventilation window from a `.vital` session."""

    session_stem: str
    rel_path: str
    mode: str  # "VCV" or "PCV"
    t0: float
    srate: float
    n_breaths: int
    rr: float
    ti: float
    t_flow: float
    pause_pct: float
    peep: float
    ppeak: float
    pplat: float
    p_insp_above_peep: float
    vti_ml: float
    vte_ml: float
    vol_imbalance_pct: float
    cv_ttot: float
    cv_vte: float
    paw_tpl: np.ndarray  # cmH2O
    flow_tpl: np.ndarray  # L/s (BTPS volume-balanced for closed cyclic template)
    flow_raw_tpl: np.ndarray  # L/s (unscaled raw sensor template)
    co2_tpl: np.ndarray | None  # mmHg cyclic template if CO2 waveform present
    rec_metrics: dict[str, Any]


def _align_uniform_pair(
    w_paw: dict[str, Any],
    w_flow: dict[str, Any],
    w_co2: dict[str, Any] | None = None,
) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray | None]]:
    """Extract contiguous gap-free `(t_start, srate, paw_cmh2o, flow_l_s, co2_mmhg)` segments."""
    srate = float(w_paw["srate"])
    if srate <= 10.0 or abs(srate - float(w_flow["srate"])) > 1.0:
        return []
    dt = 1.0 / srate
    t_paw = reconstruct_waveform_times(w_paw["block_dt"], w_paw["block_len"], srate)
    t_flw = reconstruct_waveform_times(w_flow["block_dt"], w_flow["block_len"], srate)
    v_paw = np.asarray(w_paw["values"], dtype=np.float64)
    v_flw = np.asarray(w_flow["values"], dtype=np.float64) / 60.0  # L/min -> L/s
    if len(t_paw) < int(WINDOW_SEC * srate) or len(t_flw) < int(WINDOW_SEC * srate):
        return []

    t_min = max(float(t_paw[0]), float(t_flw[0]))
    t_max = min(float(t_paw[-1]), float(t_flw[-1]))
    if t_max - t_min < WINDOW_SEC:
        return []

    # Snap both series onto uniform grid indices from t_min
    n_grid = round((t_max - t_min) * srate) + 1
    paw_grid = np.full(n_grid, np.nan, dtype=np.float64)
    flw_grid = np.full(n_grid, np.nan, dtype=np.float64)

    idx_p = np.rint((t_paw - t_min) * srate).astype(np.int64)
    ok_p = (idx_p >= 0) & (idx_p < n_grid) & np.isfinite(v_paw)
    paw_grid[idx_p[ok_p]] = v_paw[ok_p]

    idx_f = np.rint((t_flw - t_min) * srate).astype(np.int64)
    ok_f = (idx_f >= 0) & (idx_f < n_grid) & np.isfinite(v_flw)
    flw_grid[idx_f[ok_f]] = v_flw[ok_f]

    co2_grid: np.ndarray | None = None
    if w_co2 is not None and float(w_co2["srate"]) > 10.0:
        sr_c = float(w_co2["srate"])
        t_c = reconstruct_waveform_times(w_co2["block_dt"], w_co2["block_len"], sr_c)
        v_c = np.asarray(w_co2["values"], dtype=np.float64)
        ok_c = np.isfinite(t_c) & np.isfinite(v_c) & (v_c >= -2.0)
        if int(ok_c.sum()) > int(WINDOW_SEC * sr_c * 0.8):
            t_cv, v_cv = t_c[ok_c], v_c[ok_c]
            t_target = t_min + np.arange(n_grid, dtype=np.float64) * dt
            # Interpolate onto uniform grid, masking gaps > 0.5 s in the CO2 stream
            c_interp = np.interp(t_target, t_cv, v_cv, left=np.nan, right=np.nan)
            ins = np.searchsorted(t_cv, t_target)
            ins_lo = np.clip(ins - 1, 0, len(t_cv) - 1)
            ins_hi = np.clip(ins, 0, len(t_cv) - 1)
            nearest_gap = np.minimum(np.abs(t_target - t_cv[ins_lo]), np.abs(t_cv[ins_hi] - t_target))
            c_interp[nearest_gap > 0.25] = np.nan
            co2_grid = c_interp

    # Treat Philips disconnected rail sentinels (-10 cmH2O, -130 L/min) as invalid samples
    valid = np.isfinite(paw_grid) & np.isfinite(flw_grid) & (paw_grid > -9.5) & (flw_grid > -2.08)
    min_len = int(WINDOW_SEC * srate)
    segments: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray | None]] = []

    # Find runs where invalid streaks are at most 2 samples
    bad = ~valid
    # Dilate bad runs of length >= 3
    gap_break = np.zeros(n_grid, dtype=bool)
    if n_grid >= 3:
        run3 = bad[:-2] & bad[1:-1] & bad[2:]
        for off in (0, 1, 2):
            gap_break[off : n_grid - 2 + off] |= run3

    starts = np.flatnonzero(~gap_break & np.concatenate(([True], gap_break[:-1])))
    ends = np.flatnonzero(~gap_break & np.concatenate((gap_break[1:], [True])))
    for s, e in zip(starts, ends, strict=True):
        seg_len = int(e - s + 1)
        if seg_len < min_len:
            continue
        p_seg = paw_grid[s : e + 1].copy()
        f_seg = flw_grid[s : e + 1].copy()
        for arr in (p_seg, f_seg):
            nans = ~np.isfinite(arr)
            if np.any(nans) and not np.all(nans):
                x = np.arange(len(arr))
                arr[nans] = np.interp(x[nans], x[~nans], arr[~nans])
        c_seg: np.ndarray | None = None
        if co2_grid is not None:
            c_sub = co2_grid[s : e + 1].copy()
            if np.isfinite(c_sub).mean() >= 0.95:
                nans_c = ~np.isfinite(c_sub)
                if np.any(nans_c):
                    xc = np.arange(len(c_sub))
                    c_sub[nans_c] = np.interp(xc[nans_c], xc[~nans_c], c_sub[~nans_c])
                c_seg = c_sub
        segments.append((t_min + s * dt, srate, p_seg, f_seg, c_seg))
    return segments


def _numeric_window_stats(
    numerics: dict[str, dict[str, Any]],
    name: str,
    t0: float,
    t1: float,
) -> tuple[float, float] | None:
    """Return `(median, iqr)` of a 1-Hz numeric track inside `[t0, t1]`, or None if absent."""
    trk = numerics.get(name)
    if trk is None:
        return None
    t = trk["t"]
    v = trk["v"]
    sub = v[(t >= t0) & (t <= t1)]
    sub = sub[np.isfinite(sub)]
    if len(sub) < 5:
        return None
    q25, q50, q75 = np.percentile(sub, [25.0, 50.0, 75.0])
    return float(q50), float(q75 - q25)


def compute_expiratory_time_constants(
    flow_exp_l_s: np.ndarray,
    dt: float,
) -> dict[str, float]:
    """Compute peak expiratory flow and Guttmann (1995) 5-slice expiratory time constants (ms).

    `flow_exp_l_s` is the expiratory portion of the breath template (`t >= ti`), where
    expiratory flow is negative (`L/s`). Following Guttmann et al. (Eur Respir J 1995),
    early inertial expiration up to the post-peak flow inflection point (IP, maximum
    4-sample decay slope after peak expiratory flow) is excluded, and the remaining
    expired volume from IP to end-expiration is split into five equal slices (`i = 1..5`).
    Within each slice, linear regression `dv_rem / dq` yields `tau_E,i` (`ms`).
    """
    q = np.maximum(0.0, -np.asarray(flow_exp_l_s, dtype=np.float64))
    if len(q) < 12:
        return {"q_peak_l_s": math.nan, "tau_e_mean_ms": math.nan}

    peak_idx = int(np.argmax(q[: max(4, min(len(q), int(0.6 / dt)))]))
    q_peak = float(q[peak_idx])
    if q_peak < 0.10:
        return {"q_peak_l_s": q_peak, "tau_e_mean_ms": math.nan}

    v_exp_cum = np.cumsum(q) * dt
    vte = float(v_exp_cum[-1])
    if vte < 0.15:
        return {"q_peak_l_s": q_peak, "tau_e_mean_ms": math.nan}

    # Inflection point (IP): steepest 4-sample negative slope following peak expiratory flow
    # (Guttmann 1995 p. 116), bounded to early expiration so >= 55% of VTe remains post-IP.
    win_n = min(4, max(2, len(q) - peak_idx - 2))
    search_end = min(len(q) - win_n, peak_idx + max(4, int(0.35 / dt)))
    ip_idx = peak_idx
    best_drop = -1.0
    for k in range(peak_idx, max(peak_idx + 1, search_end)):
        if v_exp_cum[k + win_n // 2] > 0.45 * vte:
            break
        drop = float(q[k] - q[k + win_n - 1])
        if drop > best_drop:
            best_drop = drop
            ip_idx = k + win_n // 2

    q_post = q[ip_idx:]
    # Trim trailing end-expiratory zero-flow pause samples so duplicate (0, 0) points
    # at frac_expired == 1.0 do not bias Slice 5 regression or inflate its R^2.
    active_nz = np.flatnonzero(q_post > 1e-4)
    if len(active_nz) == 0:
        return {"q_peak_l_s": q_peak, "tau_e_mean_ms": math.nan}
    q_post = q_post[: int(active_nz[-1]) + 1]
    v_post_cum = np.cumsum(q_post) * dt
    v_post_tot = float(v_post_cum[-1])
    if len(q_post) < 6 or v_post_tot < 0.10:
        return {"q_peak_l_s": q_peak, "tau_e_mean_ms": math.nan}
    v_rem = v_post_tot - v_post_cum
    frac_expired = v_post_cum / v_post_tot

    out: dict[str, float] = {
        "q_peak_l_s": q_peak,
        "t_peak_exp_ms": 1000.0 * peak_idx * dt,
        "ip_vte_pct": 100.0 * float(v_exp_cum[ip_idx]) / vte,
    }
    slice_taus: list[float] = []
    slice_r2s: list[float] = []
    for idx in range(5):
        lo, hi = SLICE_EDGES[idx], SLICE_EDGES[idx + 1]
        mask = (frac_expired >= lo) & (frac_expired <= hi)
        if int(mask.sum()) < 3:
            t_dense = np.linspace(0.0, (len(q_post) - 1) * dt, max(60, 4 * len(q_post)))
            t_orig = np.arange(len(q_post)) * dt
            q_d = np.interp(t_dense, t_orig, q_post)
            f_d = np.interp(t_dense, t_orig, frac_expired)
            v_d = np.interp(t_dense, t_orig, v_rem)
            m_d = (f_d >= lo) & (f_d <= hi)
            q_s, v_s = q_d[m_d], v_d[m_d]
        else:
            q_s, v_s = q_post[mask], v_rem[mask]

        if len(q_s) < 3 or float(np.ptp(q_s)) < 0.01:
            tau_ms = math.nan
            r2 = math.nan
        else:
            slope, intercept = np.polyfit(q_s, v_s, 1)
            pred = slope * q_s + intercept
            ss_tot = float(np.sum((v_s - np.mean(v_s)) ** 2))
            ss_res = float(np.sum((v_s - pred) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
            tau_ms = float(1000.0 * slope) if 30.0 <= 1000.0 * slope <= 4000.0 else math.nan
        out[f"tau_e_s{idx + 1}_ms"] = tau_ms
        out[f"r2_s{idx + 1}"] = r2
        if math.isfinite(tau_ms):
            slice_taus.append(tau_ms)
        if math.isfinite(r2):
            slice_r2s.append(r2)

    out["tau_e_mean_ms"] = float(np.mean(slice_taus)) if len(slice_taus) == 5 else math.nan
    out["tau_e_s5_s1_ratio"] = (
        out["tau_e_s5_ms"] / out["tau_e_s1_ms"]
        if math.isfinite(out.get("tau_e_s1_ms", math.nan))
        and math.isfinite(out.get("tau_e_s5_ms", math.nan))
        and out["tau_e_s1_ms"] > 0
        else math.nan
    )
    out["exp_min_r2"] = float(min(slice_r2s)) if len(slice_r2s) == 5 else math.nan
    # End-expiratory flow at last 3 samples
    out["q_end_exp_ml_s"] = float(1000.0 * np.median(q[-3:]))
    return out


def _capnogram_metrics(co2_cyclic: np.ndarray, dt: float) -> dict[str, float] | None:
    """Measure fall 90-10%, rise 10-90%, duty cycle, and Phase III slope from one cyclic CO2 breath."""
    n = len(co2_cyclic)
    if n < 60:
        return None
    lo, hi = np.percentile(co2_cyclic, [3.0, 97.0])
    amp = float(hi - lo)
    # Barcelona SICU Philips IntelliVue bridge exports `CO2` on a 0-100 normalized scale
    # (inspired baseline ~12.5-13.2 while 1-Hz `AWAY_CO2_INSP_MIN == 0 mmHg`); all four
    # timing/slope metrics below are normalized by `amp` and invariant to linear scale/offset.
    if amp < 12.0 or lo > 30.0:
        return None
    above = co2_cyclic > (lo + 0.5 * amp)
    below = ~above
    if not np.any(below) or not np.any(above):
        return None
    # Roll so the midpoint of the longest below-50% inspired trough is at t = 0,
    # keeping rise, Phase III plateau, and fall contiguous without wrap-around.
    start_above = int(np.flatnonzero(above)[0])
    below_lin = np.roll(below, -start_above)
    padded = np.concatenate(([False], below_lin, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    if len(starts) == 0:
        return None
    best = int(np.argmax(ends - starts))
    trough_mid = (start_above + int(starts[best] + ends[best]) // 2) % n
    y = np.roll(co2_cyclic, -trough_mid)
    t = np.arange(n, dtype=np.float64) * dt
    period = n * dt

    def cross_fwd(frac: float, rising: bool, start: int = 0) -> float:
        level = lo + frac * amp
        for i in range(max(0, start), n - 1):
            if (y[i] < level <= y[i + 1]) if rising else (y[i] > level >= y[i + 1]):
                denom = y[i + 1] - y[i]
                return float(t[i] + ((level - y[i]) / denom if abs(denom) > 1e-12 else 0.0) * dt)
        return math.nan

    def cross_bwd(frac: float, rising: bool, end: int, stop: int = 0) -> float:
        level = lo + frac * amp
        for i in range(min(n - 2, end), max(0, stop) - 1, -1):
            if (y[i] < level <= y[i + 1]) if rising else (y[i] > level >= y[i + 1]):
                denom = y[i + 1] - y[i]
                return float(t[i] + ((level - y[i]) / denom if abs(denom) > 1e-12 else 0.0) * dt)
        return math.nan

    r50 = cross_fwd(0.5, True, 0)
    if not math.isfinite(r50):
        return None
    r50_idx = int(r50 / dt)
    r10 = cross_bwd(0.1, True, r50_idx, 0)
    r90 = cross_fwd(0.9, True, r50_idx)
    if not (math.isfinite(r10) and math.isfinite(r90) and r90 > r10):
        return None
    after_rise = min(n - 2, int(r90 / dt) + 1)
    f50 = cross_fwd(0.5, False, after_rise)
    if not (math.isfinite(f50) and f50 > r50):
        return None
    f50_idx = int(f50 / dt)
    f90 = cross_bwd(0.9, False, f50_idx, after_rise)
    f10 = cross_fwd(0.1, False, f50_idx)
    if not (math.isfinite(f90) and math.isfinite(f10) and f10 > f90):
        return None
    plat = (t > r90 + 0.25) & (t < f90 - 0.15)
    if int(plat.sum()) < 8:
        return None
    slope_pct_s = float(100.0 * np.polyfit(t[plat], y[plat], 1)[0] / amp)
    return {
        "etco2_mmhg": float(hi),
        "fall_s": float(f10 - f90),
        "rise_s": float(r90 - r10),
        "duty": float((f50 - r50) / period),
        "slope_pct_s": slope_pct_s,
    }


def _paw_onset_template(
    paw: np.ndarray,
    srate: float,
    n_tpl: int,
) -> tuple[np.ndarray, list[int]] | None:
    """Align airway-pressure breaths at their own physical departure from PEEP.

    Philips IntelliVue VueLink / IntelliBridge serial ventilator bridges introduce a
    device-specific inter-channel packet offset (~0-165 ms) between `AWP_WAV` and
    `FLOW_WAV`. Aligning each channel on its own valve-opening transition avoids
    distorting phase boundaries without fitting any time shift to AnaSim.
    """
    peep_p, peak_p = np.percentile(paw, [10.0, 99.0])
    if peak_p - peep_p < 4.0:
        return None
    level = peep_p + 0.30 * (peak_p - peep_p)
    walk_max = max(6, round(0.32 * srate))
    min_gap = round(0.65 * n_tpl)
    p_onsets: list[int] = []
    for idx in np.flatnonzero((paw[:-1] < level) & (paw[1:] >= level)):
        j = int(idx)
        while j > 0 and paw[j - 1] > peep_p + 0.35 and int(idx) - j < walk_max:
            j -= 1
        if p_onsets and j - p_onsets[-1] < min_gap:
            continue
        if j >= LEAD_SAMPLES and j - LEAD_SAMPLES + n_tpl <= len(paw):
            p_onsets.append(j)
    if len(p_onsets) < 3:
        return None
    stack = np.asarray([paw[j - LEAD_SAMPLES : j - LEAD_SAMPLES + n_tpl] for j in p_onsets], dtype=np.float64)
    return np.median(stack, axis=0), p_onsets


def _screen_candidate_window(
    session_stem: str,
    rel_path: str,
    t0: float,
    srate: float,
    paw: np.ndarray,
    flow: np.ndarray,
    co2: np.ndarray | None,
    numerics: dict[str, dict[str, Any]],
) -> tuple[ScreenedWindow | None, str]:
    """Evaluate one 120-s window against all passive, zero-leak, recoverable-settings rules."""
    dt = 1.0 / srate
    t1 = t0 + len(paw) * dt

    # 1. Check logged spontaneous RR or changing settings when numeric trends exist
    spont = _numeric_window_stats(numerics, "VENT_RR_SPONT", t0, t1)
    if spont is not None and (spont[0] > 0.2 or spont[1] > 0.5):
        return None, "active_spont_rr"
    peep_num = _numeric_window_stats(numerics, "PEEP_CMH2O", t0, t1)
    if peep_num is not None and peep_num[1] > 0.6:
        return None, "unstable_settings"
    rr_num = _numeric_window_stats(numerics, "VENT_RR", t0, t1)
    if rr_num is not None and rr_num[1] > 1.2:
        return None, "unstable_settings"

    # 2. Detect inspiratory onsets from paired flow (> +0.08 L/s sustained) and pressure
    peep_est, p99 = np.percentile(paw, [10.0, 99.0])
    if not (-0.5 <= peep_est <= 25.0) or (p99 - peep_est) < 4.0 or p99 > 60.0:
        return None, "pressure_range"

    # Trigger flow crossing +0.08 L/s (4.8 L/min) with next 0.24 s mean flow > +0.12 L/s
    hold_n = max(3, round(0.24 * srate))
    raw_cross = np.flatnonzero((flow[:-hold_n] <= 0.08) & (flow[1 : len(flow) - hold_n + 1] > 0.08))
    onsets: list[int] = []
    min_gap = round(1.5 * srate)  # max RR ~40/min
    for idx in raw_cross:
        if onsets and idx - onsets[-1] < min_gap:
            continue
        if float(np.mean(flow[idx + 1 : idx + 1 + hold_n])) < 0.12:
            continue
        # Walk back up to 10 samples to true zero-flow onset
        j = int(idx)
        while j > 0 and flow[j] > 0.015 and int(idx) - j < 10:
            j -= 1
        if j >= LEAD_SAMPLES:
            onsets.append(j)

    if len(onsets) < 11:
        return None, "too_few_breaths"

    periods_samp = np.diff(onsets)
    periods_s = periods_samp * dt
    med_period = float(np.median(periods_s))
    rr = 60.0 / med_period
    if not (6.0 <= rr <= 35.0):
        return None, "rr_range"

    cv_ttot = float(np.std(periods_s) / med_period)
    if cv_ttot > 0.06:
        return None, "irregular_timing"

    # 3. Measure per-breath VTi, VTe, Ti, t_flow on FLOW_WAV, and align AWP_WAV at its own PEEP departure
    n_tpl = round(med_period * srate)
    paw_aligned = _paw_onset_template(paw, srate, n_tpl)
    if paw_aligned is None or len(paw_aligned[1]) < 10:
        return None, "too_few_clean_breaths"
    paw_tpl, p_onsets = paw_aligned
    paw_stack = np.asarray(
        [paw[j - LEAD_SAMPLES : j - LEAD_SAMPLES + n_tpl] for j in p_onsets],
        dtype=np.float64,
    )

    # Check pre-onset pressure on AWP_WAV's own physical onset for negative patient-trigger effort scoops
    for j in p_onsets:
        pre_p = paw[max(0, j - round(0.16 * srate)) : j + 1]
        tail_p = paw[j + round(0.75 * n_tpl) : min(len(paw), j - LEAD_SAMPLES + n_tpl)]
        if len(tail_p) >= 5 and float(np.min(pre_p)) < float(np.median(tail_p)) - 0.65:
            return None, "patient_trigger_scoop"

    vtis: list[float] = []
    vtes: list[float] = []
    tis: list[float] = []
    tflows: list[float] = []
    flow_breaths: list[np.ndarray] = []

    for b_idx in range(len(onsets) - 1):
        s = onsets[b_idx]
        e = onsets[b_idx + 1]
        if s < LEAD_SAMPLES or s - LEAD_SAMPLES + n_tpl > len(flow):
            continue
        f_b = flow[s:e]
        # Expiratory onset: first drop below -0.08 L/s after >= 0.35 s of inspiration
        min_ti_n = max(4, round(0.35 * srate))
        exp_candidates = np.flatnonzero(f_b[min_ti_n:] < -0.08)
        if len(exp_candidates) == 0:
            continue
        ti_n = int(min_ti_n + exp_candidates[0])
        while ti_n > min_ti_n and f_b[ti_n - 1] < -0.01:
            ti_n -= 1
        ti_s = ti_n * dt
        if not (0.4 <= ti_s <= 0.75 * (e - s) * dt):
            continue

        pos_insp = np.flatnonzero(f_b[:ti_n] > 0.04)
        if len(pos_insp) < 4:
            continue
        tflow_n = int(pos_insp[-1] + 1)
        tflow_s = min(ti_s, tflow_n * dt)

        vti = float(np.sum(np.maximum(0.0, f_b[:ti_n])) * dt * 1000.0)
        vte = float(np.sum(np.maximum(0.0, -f_b[ti_n:])) * dt * 1000.0)
        if vti < 200.0 or vte < 200.0 or vti > 1200.0 or vte > 1200.0:
            continue

        vtis.append(vti)
        vtes.append(vte)
        tis.append(ti_s)
        tflows.append(tflow_s)
        flow_breaths.append(flow[s - LEAD_SAMPLES : s - LEAD_SAMPLES + n_tpl])

    if len(flow_breaths) < 10:
        return None, "too_few_clean_breaths"

    med_vti = float(np.median(vtis))
    med_vte = float(np.median(vtes))
    vol_imb = abs(med_vti - med_vte) / max(1.0, med_vte)
    if vol_imb > 0.08:
        return None, "volume_imbalance_leak"

    cv_vte = float(np.std(vtes) / med_vte)
    cv_ti = float(np.std(tis) / float(np.median(tis)))
    if cv_vte > 0.08 or cv_ti > 0.08:
        return None, "variable_breaths"

    # 4. Construct median templates and verify breath-to-breath template coherence (passivity)
    flow_stack = np.asarray(flow_breaths, dtype=np.float64)
    flow_raw_tpl = np.median(flow_stack, axis=0)

    # Breath-to-breath IQR across the stack must be tight (rejects intermittent dyssynchrony/coughs)
    paw_span = max(4.0, float(np.max(paw_tpl) - np.min(paw_tpl)))
    flow_span = max(0.3, float(np.max(flow_raw_tpl) - np.min(flow_raw_tpl)))
    paw_iqr_norm = float(np.median(np.percentile(paw_stack, 75, axis=0) - np.percentile(paw_stack, 25, axis=0)) / paw_span)
    flw_iqr_norm = float(np.median(np.percentile(flow_stack, 75, axis=0) - np.percentile(flow_stack, 25, axis=0)) / flow_span)
    if paw_iqr_norm > 0.08 or flw_iqr_norm > 0.07:
        return None, "dyssynchronous_breath_dispersion"

    t_tpl = (np.arange(len(paw_tpl), dtype=np.float64) - LEAD_SAMPLES) * dt
    med_ti = float(np.median(tis))
    med_tflow = min(med_ti, float(np.median(tflows)))
    pause_frac = max(0.0, (med_ti - med_tflow) / med_ti) if med_ti > 0 else 0.0
    if pause_frac < 0.03:
        pause_frac = 0.0
        med_tflow = med_ti

    peep_val = float(np.median(paw_tpl[t_tpl > med_ti + 0.65 * (t_tpl[-1] - med_ti)]))
    insp_mask = (t_tpl >= 0.0) & (t_tpl <= med_ti)
    ppeak = float(np.max(paw_tpl[insp_mask]))
    if ppeak - peep_val < 4.0:
        return None, "pressure_range"

    # Balance small (<8%) BTPS/RQ expiratory scale offset on flow_tpl while keeping flow_raw_tpl intact
    exp_mask = t_tpl >= med_ti
    vti_tpl = float(np.sum(np.maximum(0.0, flow_raw_tpl[insp_mask])) * dt * 1000.0)
    vte_tpl = float(np.sum(np.maximum(0.0, -flow_raw_tpl[exp_mask])) * dt * 1000.0)
    if vti_tpl < 200.0 or vte_tpl < 200.0 or abs(vti_tpl - vte_tpl) / vte_tpl > 0.08:
        return None, "volume_imbalance_leak"
    flow_tpl = flow_raw_tpl.copy()
    flow_tpl[exp_mask] *= vti_tpl / vte_tpl

    # 5. Classify mode (VCV constant-flow vs PCV pressure-controlled decelerating-flow) & check passivity
    mid_flow_mask = (t_tpl >= 0.25 * med_tflow) & (t_tpl <= 0.85 * med_tflow)
    if int(mid_flow_mask.sum()) < 4:
        return None, "short_insp"
    q_insp = flow_tpl[insp_mask]
    q_mid = flow_tpl[mid_flow_mask]
    q_peak_insp = float(np.max(q_insp))
    q_med_mid = float(np.median(q_mid))
    q_end_flow = float(np.median(flow_tpl[(t_tpl >= 0.78 * med_tflow) & (t_tpl <= 0.90 * med_tflow)]))
    flow_flatness = float((np.percentile(q_mid, 75) - np.percentile(q_mid, 25)) / max(0.05, q_med_mid))

    t_ppeak = float(t_tpl[insp_mask][int(np.argmax(paw_tpl[insp_mask]))])
    mid_paw = paw_tpl[(t_tpl >= 0.38 * med_ti) & (t_tpl <= 0.90 * med_ti)]
    paw_flat_iqr = float(np.percentile(mid_paw, 75) - np.percentile(mid_paw, 25)) if len(mid_paw) >= 4 else 99.0

    is_vcv = (
        flow_flatness <= 0.14
        and q_end_flow >= 0.78 * q_peak_insp
        and abs(t_ppeak - med_tflow) <= 0.14
    )
    q_late_pcv = float(np.median(flow_tpl[(t_tpl >= 0.78 * med_ti) & (t_tpl <= 0.92 * med_ti)]))
    is_pcv = (
        not is_vcv
        and paw_flat_iqr <= 1.2
        and q_late_pcv <= 0.72 * q_peak_insp
    )
    if not (is_vcv or is_pcv):
        return None, "unclassified_or_assisted_mode"

    mode = "VCV" if is_vcv else "PCV"
    if is_pcv:
        pause_frac = 0.0
        med_tflow = med_ti
    if is_vcv:
        # Refine VCV end-of-flow time at the 50%-of-plateau falling edge so ICU valve
        # stop ramps (70-120 ms) do not inflate `t_flow` and underestimate pause duration.
        half_q = 0.5 * q_med_mid
        above_half = np.flatnonzero((t_tpl >= 0.0) & (t_tpl <= med_ti) & (flow_tpl > half_q))
        if len(above_half) >= 4:
            last_hi = int(above_half[-1])
            if last_hi + 1 < len(flow_tpl) and t_tpl[last_hi + 1] <= med_ti + 1e-9:
                f_hi, f_lo = float(flow_tpl[last_hi]), float(flow_tpl[last_hi + 1])
                frac = (f_hi - half_q) / (f_hi - f_lo) if f_hi > f_lo + 1e-9 else 0.0
                med_tflow = min(med_ti, float(t_tpl[last_hi] + max(0.0, min(1.0, frac)) * dt))
            else:
                med_tflow = min(med_ti, float(t_tpl[last_hi]))
            pause_frac = max(0.0, (med_ti - med_tflow) / med_ti) if med_ti > 0 else 0.0
            if pause_frac < 0.03:
                pause_frac = 0.0
                med_tflow = med_ti
        # Check linear/smooth passive Paw ramp during constant flow (reject inspiratory Pmus scoop)
        ramp_m = (t_tpl >= 0.20 * med_tflow) & (t_tpl <= 0.90 * med_tflow)
        if int(ramp_m.sum()) >= 5:
            tr, pr = t_tpl[ramp_m], paw_tpl[ramp_m]
            sl, ic = np.polyfit(tr, pr, 1)
            ss_t = float(np.sum((pr - np.mean(pr)) ** 2))
            r2_ramp = 1.0 - float(np.sum((pr - (sl * tr + ic)) ** 2)) / ss_t if ss_t > 1e-9 else 0.0
            if sl <= 0.5 or r2_ramp < 0.93:
                return None, "nonpassive_insp_scoop"
        if pause_frac >= 0.04:
            plat_m = (t_tpl >= med_tflow + 0.45 * (med_ti - med_tflow)) & (t_tpl <= med_ti - 0.5 * dt)
            pplat = float(np.mean(paw_tpl[plat_m])) if np.any(plat_m) else math.nan
        else:
            pplat_num = _numeric_window_stats(numerics, "PPLAT_CMH2O", t0, t1)
            pplat = pplat_num[0] if (pplat_num is not None and peep_val + 2.0 < pplat_num[0] < ppeak) else math.nan
        p_insp_above_peep = 0.0
    else:
        # Check monotonic flow decay after peak inspiratory flow in PCV
        pk_i = int(np.argmax(q_insp))
        post_pk = q_insp[pk_i:]
        if len(post_pk) >= 5 and float(np.max(np.diff(post_pk))) > 0.08 * q_peak_insp:
            return None, "nonpassive_pcv_hump"
        pplat = math.nan
        p_insp_above_peep = float(np.median(mid_paw) - peep_val)
        if p_insp_above_peep < 4.0:
            return None, "pressure_range"

    # 6. Expiratory passivity & Guttmann (1995) 5-slice time constants
    exp_flow = flow_tpl[exp_mask]
    q_exp_mag = np.maximum(0.0, -exp_flow)
    pk_e = int(np.argmax(q_exp_mag[: max(4, min(len(q_exp_mag), int(0.6 * srate)))]))
    post_e = q_exp_mag[pk_e:]
    # Reject secondary expiratory cough/strain surges after peak expiratory flow
    if len(post_e) >= 6:
        running_min = np.minimum.accumulate(post_e)
        rebound = float(np.max(post_e - running_min))
        if rebound > max(0.06, 0.10 * float(q_exp_mag[pk_e])):
            return None, "expiratory_cough_or_effort"

    exp_metrics = compute_expiratory_time_constants(exp_flow, dt)
    if not math.isfinite(exp_metrics.get("tau_e_mean_ms", math.nan)) or exp_metrics.get("exp_min_r2", 0.0) < 0.88:
        return None, "nonexponential_expiration"

    # Optional CO2 cyclic breath metrics if capnography waveform is present
    co2_tpl: np.ndarray | None = None
    capno_m: dict[str, float] | None = None
    if co2 is not None and len(co2) >= n_tpl * 4:
        c_onsets = [j for j in onsets if j >= LEAD_SAMPLES and j - LEAD_SAMPLES + n_tpl <= len(co2)]
        if len(c_onsets) >= 4:
            co2_cyc = np.median(
                np.asarray([co2[j - LEAD_SAMPLES : j - LEAD_SAMPLES + n_tpl] for j in c_onsets], dtype=np.float64),
                axis=0,
            )
            capno_m = _capnogram_metrics(co2_cyc, dt)
            if capno_m is not None:
                et_num = _numeric_window_stats(numerics, "AWAY_CO2_ET", t0, t1)
                if et_num is not None and 10.0 <= et_num[0] <= 90.0:
                    capno_m["etco2_mmhg"] = float(et_num[0])
                elif capno_m["etco2_mmhg"] > 65.0:
                    capno_m["etco2_mmhg"] = 38.0
                co2_tpl = co2_cyc

    rexp_m = (t_tpl >= med_ti + 0.16) & (t_tpl <= med_ti + 0.50) & (flow_tpl < -0.15)
    r_exp_circuit = (
        float(np.median((paw_tpl[rexp_m] - peep_val) / (-flow_tpl[rexp_m])))
        if np.any(rexp_m)
        else math.nan
    )

    rec_metrics: dict[str, Any] = {
        **exp_metrics,
        "q_insp_l_s": q_med_mid if is_vcv else q_peak_insp,
        "r_exp_circuit": r_exp_circuit,
        "paw_iqr_norm": paw_iqr_norm,
        "flw_iqr_norm": flw_iqr_norm,
        "capnogram": capno_m,
    }

    return (
        ScreenedWindow(
            session_stem=session_stem,
            rel_path=rel_path,
            mode=mode,
            t0=t0,
            srate=srate,
            n_breaths=len(flow_breaths),
            rr=rr,
            ti=med_ti,
            t_flow=med_tflow,
            pause_pct=100.0 * pause_frac,
            peep=peep_val,
            ppeak=ppeak,
            pplat=pplat,
            p_insp_above_peep=p_insp_above_peep,
            vti_ml=vti_tpl,
            vte_ml=vte_tpl,
            vol_imbalance_pct=100.0 * vol_imb,
            cv_ttot=cv_ttot,
            cv_vte=cv_vte,
            paw_tpl=paw_tpl,
            flow_tpl=flow_tpl,
            flow_raw_tpl=flow_raw_tpl,
            co2_tpl=co2_tpl,
            rec_metrics=rec_metrics,
        ),
        "accepted",
    )


def screen_session(npz_path: Path) -> dict[str, Any]:
    """Screen all 2-minute candidate windows in one cached `.npz` session; keep best VCV and/or PCV window."""
    sess = load_cached_session(npz_path)
    waves = sess["waveforms"]
    w_paw = waves.get("AWP_WAV")
    w_flw = waves.get("FLOW_WAV")
    if w_paw is None or w_flw is None:
        return {
            "stem": npz_path.stem,
            "rel_path": sess["rel_path"],
            "category": "missing_tracks",
            "windows": [],
            "reasons": ["missing_tracks"],
        }
    va = np.asarray(w_paw["values"], dtype=np.float64)
    vf = np.asarray(w_flw["values"], dtype=np.float64)
    min_live_a = round(WINDOW_SEC * float(w_paw["srate"]))
    min_live_f = round(WINDOW_SEC * float(w_flw["srate"]))
    live_a = np.isfinite(va) & (va > -9.5)
    live_f = np.isfinite(vf) & (vf > -125.0)
    if int(live_a.sum()) < min_live_a or int(live_f.sum()) < min_live_f:
        return {
            "stem": npz_path.stem,
            "rel_path": sess["rel_path"],
            "category": "disconnected_or_short",
            "windows": [],
            "reasons": ["disconnected_or_short"],
        }
    vf_live = vf[live_f]
    if float(np.percentile(vf_live, 95) - np.percentile(vf_live, 5)) < 5.0:
        return {
            "stem": npz_path.stem,
            "rel_path": sess["rel_path"],
            "category": "hfnc_continuous_flow",
            "windows": [],
            "reasons": ["hfnc_continuous_flow"],
        }

    spont_trk = sess["numerics"].get("VENT_RR_SPONT")
    has_zero_spont = True
    if spont_trk is not None and len(spont_trk["v"]) > 0:
        sv = spont_trk["v"][np.isfinite(spont_trk["v"])]
        has_zero_spont = bool(len(sv) == 0 or np.any(sv <= 0.2))

    w_co2 = waves.get("CO2")
    segments = _align_uniform_pair(w_paw, w_flw, w_co2)
    if not segments:
        return {
            "stem": npz_path.stem,
            "rel_path": sess["rel_path"],
            "category": "disconnected_or_short",
            "windows": [],
            "reasons": ["short_or_gapped"],
        }

    best_by_mode: dict[str, tuple[float, ScreenedWindow]] = {}
    reasons: list[str] = []

    for t_seg, srate, paw_seg, flw_seg, co2_seg in segments:
        win_n = round(WINDOW_SEC * srate)
        stride_n = round(STRIDE_SEC * srate)
        for start in range(0, len(paw_seg) - win_n + 1, stride_n):
            end = start + win_n
            c_sub = co2_seg[start:end] if co2_seg is not None else None
            win, reason = _screen_candidate_window(
                npz_path.stem,
                sess["rel_path"],
                t_seg + start / srate,
                srate,
                paw_seg[start:end],
                flw_seg[start:end],
                c_sub,
                sess["numerics"],
            )
            if win is None:
                reasons.append(reason)
                continue
            pause_bonus = -0.04 if (win.mode == "VCV" and win.pause_pct >= 4.0) else 0.0
            score = win.cv_ttot + win.cv_vte + win.rec_metrics["flw_iqr_norm"] + pause_bonus
            prev = best_by_mode.get(win.mode)
            if prev is None or score < prev[0]:
                best_by_mode[win.mode] = (score, win)

    chosen = [pair[1] for pair in best_by_mode.values()]
    category = (
        "eligible_passive"
        if chosen
        else ("spontaneous_weaning_only" if not has_zero_spont else "controlled_rejected_passivity")
    )
    return {
        "stem": npz_path.stem,
        "rel_path": sess["rel_path"],
        "category": category,
        "windows": chosen,
        "reasons": reasons,
    }


# --- Out-of-sample AnaSim simulation & mechanics matching --------------------


def _extract_sim_template(
    paw: np.ndarray,
    flow_l_s: np.ndarray,
    rr: float,
    srate: float,
    target_len: int,
    co2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Align simulated `paw` and `flow_l_s` by the exact same onset rules as `_screen_candidate_window`."""
    paw_aligned = _paw_onset_template(paw, srate, target_len)
    if paw_aligned is None:
        return None
    hold_n = max(3, round(0.24 * srate))
    raw_cross = np.flatnonzero((flow_l_s[:-hold_n] <= 0.08) & (flow_l_s[1 : len(flow_l_s) - hold_n + 1] > 0.08))
    min_gap = round(0.65 * target_len)
    onsets: list[int] = []
    for idx in raw_cross:
        if onsets and int(idx) - onsets[-1] < min_gap:
            continue
        j = int(idx)
        while j > 0 and flow_l_s[j] > 0.015 and int(idx) - j < 10:
            j -= 1
        if j >= LEAD_SAMPLES and j - LEAD_SAMPLES + target_len <= len(flow_l_s):
            onsets.append(j)
    if len(onsets) < 3:
        return None
    p_onsets = paw_aligned[1][-4:]
    f_onsets = onsets[-4:]
    p_stack = np.asarray([paw[j - LEAD_SAMPLES : j - LEAD_SAMPLES + target_len] for j in p_onsets], dtype=np.float64)
    f_stack = np.asarray([flow_l_s[j - LEAD_SAMPLES : j - LEAD_SAMPLES + target_len] for j in f_onsets], dtype=np.float64)
    c_med: np.ndarray | None = None
    if co2 is not None and len(co2) == len(flow_l_s):
        c_stack = np.asarray([co2[j - LEAD_SAMPLES : j - LEAD_SAMPLES + target_len] for j in f_onsets], dtype=np.float64)
        c_med = np.median(c_stack, axis=0)
    return np.median(p_stack, axis=0), np.median(f_stack, axis=0), c_med


def _configure_lung(
    compliance_l: float,
    r_int: float,
    *,
    viscoelastic: bool,
    ett_rohrer: bool,
) -> RespiratoryMechanics:
    """Build `RespiratoryMechanics` using either linear lumped R or AnaSim's sex-averaged adult ETT Rohrer profile."""
    lung = RespiratoryMechanics(compliance=compliance_l, resistance=r_int)
    if not viscoelastic:
        lung.viscoelastic_ratio = 0.0
    if ett_rohrer and hasattr(lung, "configure_airway_device"):
        lung.configure_airway_device("ETT", sex="neutral")
    return lung


def simulate_window(
    win: ScreenedWindow,
    r_int: float,
    compliance_l: float,
    *,
    viscoelastic: bool = True,
    ett_rohrer: bool = True,
    peep_valve: float | None = None,
    settle_s: float = 24.0,
    substeps: int = 4,
    with_capno: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run AnaSim's ventilator + `AirwaySensor` (+ optional `Capnograph`) at the window's settings."""
    lung = _configure_lung(compliance_l, r_int, viscoelastic=viscoelastic, ett_rohrer=ett_rohrer)
    vent = AnesthesiaVentilator()
    ti_frac = min(0.80, max(0.10, win.ti * win.rr / 60.0))
    ie_ratio = ti_frac / (1.0 - ti_frac)
    if win.mode == "VCV":
        vent.update_settings(
            rr=win.rr,
            tv=win.vti_ml,
            peep=max(0.0, win.peep),
            ie=ie_ratio,
            mode="VCV",
            pause=win.pause_pct,
            p_max=80.0,
        )
    else:
        vent.update_settings(
            rr=win.rr,
            peep=max(0.0, win.peep),
            p_insp=max(4.0, win.p_insp_above_peep),
            ie=ie_ratio,
            mode="PCV",
            p_max=80.0,
        )

    sensor = AirwaySensor()
    capno = Capnograph(0.150) if (with_capno and win.co2_tpl is not None) else None
    etco2_target = (
        float(win.rec_metrics["capnogram"]["etco2_mmhg"])
        if (capno is not None and win.rec_metrics.get("capnogram"))
        else 38.0
    )

    wave_dt = 1.0 / win.srate
    dt = wave_dt / substeps
    total_s = settle_s + 7.5 * (60.0 / win.rr)
    paw_out: list[float] = []
    flw_out: list[float] = []
    co2_out: list[float] = []
    prev_vol: float | None = None

    orig_pv = ventilator_mod.PEEP_VALVE
    if peep_valve is not None:
        ventilator_mod.PEEP_VALVE = peep_valve
    try:
        for k in range(round(total_s / dt)):
            before = vent.volume
            vent.step(dt, lung, "vent")
            dv = vent.volume - before
            p_s, f_l_min, _ = sensor.step(dt, vent.paw, vent.volume, dv)
            c_val = 0.0
            if capno is not None:
                c_val = capno.step(dt, 0.0 if prev_vol is None else vent.volume - prev_vol, etco2_target)
                prev_vol = vent.volume
            if k % substeps == substeps - 1:
                paw_out.append(p_s)
                flw_out.append(f_l_min / 60.0)
                if capno is not None:
                    co2_out.append(c_val)
    finally:
        if peep_valve is not None:
            ventilator_mod.PEEP_VALVE = orig_pv

    start = round(settle_s * win.srate)
    co2_arr = np.asarray(co2_out[start:], dtype=np.float64) if capno is not None else None
    return (
        np.asarray(paw_out[start:], dtype=np.float64),
        np.asarray(flw_out[start:], dtype=np.float64),
        co2_arr,
    )


def evaluate_window(
    win: ScreenedWindow,
    *,
    viscoelastic: bool = True,
    ett_rohrer: bool = True,
    peep_valve: float | None = None,
) -> dict[str, Any] | None:
    """Identify case `(R_int, C)` from inspiration ONLY, then score full `Paw`, `Flow`, and `tau_E` out of sample."""
    dt = 1.0 / win.srate
    n_tpl = len(win.paw_tpl)
    t_tpl = (np.arange(n_tpl, dtype=np.float64) - LEAD_SAMPLES) * dt
    insp_m = (t_tpl >= 0.0) & (t_tpl <= win.ti)
    exp_m = (t_tpl > win.ti) & (t_tpl <= min(t_tpl[-1], win.ti + 2.5))

    # Initial guess from single-compartment linear equation of motion over inspiration
    vol_insp = np.cumsum(np.maximum(0.0, win.flow_tpl)) * dt
    vol_insp -= vol_insp[LEAD_SAMPLES]
    if win.mode == "VCV" and math.isfinite(win.pplat) and win.pplat > win.peep + 1.5 and win.ppeak > win.pplat + 0.3:
        q_i = max(0.15, win.vti_ml / 1000.0 / max(0.2, win.t_flow))
        c_init = max(0.012, min(0.150, (win.vti_ml / 1000.0) / (win.pplat - win.peep)))
        r_tot_init = max(1.0, min(45.0, (win.ppeak - win.pplat) / q_i))
    else:
        A = np.column_stack([win.flow_tpl[insp_m], np.maximum(0.0, vol_insp[insp_m])])
        y = win.paw_tpl[insp_m] - win.peep
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r_tot_init = float(np.clip(coef[0], 2.0, 45.0))
        elast_init = float(np.clip(coef[1], 7.0, 90.0))
        c_init = 1.0 / elast_init

    # Fit `(r_int, c_l)` ONLY to inspiratory observables:
    # - In VCV: inspiratory Paw(t) over [0.04 s, ti] (so passive expiratory Flow(t) & Paw(t) are 100% unconditioned!)
    # - In PCV: inspiratory Flow(t) over [0.04 s, ti] (since Paw(t) is servo-controlled in PCV, leaving expiration 100% unconditioned!)
    fit_mask = (t_tpl >= 0.04) & (t_tpl <= win.ti)
    r_seed = max(0.5, r_tot_init - (4.5 if ett_rohrer else 0.0))
    x0 = np.array([math.log(r_seed), math.log(c_init)], dtype=np.float64)

    def residual(x: np.ndarray) -> np.ndarray:
        r_try = math.exp(float(x[0]))
        c_try = math.exp(float(x[1]))
        paw_s, flw_s, _ = simulate_window(
            win,
            r_try,
            c_try,
            viscoelastic=viscoelastic,
            ett_rohrer=ett_rohrer,
            peep_valve=peep_valve,
            settle_s=16.0,
            substeps=2,
        )
        tpls = _extract_sim_template(paw_s, flw_s, win.rr, win.srate, n_tpl)
        if tpls is None:
            return np.full(int(fit_mask.sum()), 50.0)
        p_t, f_t, _ = tpls
        if win.mode == "VCV":
            return (p_t[fit_mask] - win.paw_tpl[fit_mask])
        return 25.0 * (f_t[fit_mask] - win.flow_tpl[fit_mask])

    sol = least_squares(
        residual,
        x0,
        bounds=([math.log(0.3), math.log(0.010)], [math.log(50.0), math.log(0.160)]),
        diff_step=2e-3,
        xtol=1e-3,
        ftol=1e-3,
        max_nfev=30,
    )
    r_fit, c_fit = math.exp(float(sol.x[0])), math.exp(float(sol.x[1]))

    paw_sim, flw_sim, co2_sim = simulate_window(
        win,
        r_fit,
        c_fit,
        viscoelastic=viscoelastic,
        ett_rohrer=ett_rohrer,
        peep_valve=peep_valve,
        settle_s=24.0,
        substeps=4,
        with_capno=True,
    )
    tpls = _extract_sim_template(paw_sim, flw_sim, win.rr, win.srate, n_tpl, co2=co2_sim)
    if tpls is None:
        return None
    paw_st, flw_st, co2_st = tpls

    # Score Paw and Flow RMSE across whole breath, inspiration, strictly out-of-sample
    # passive expiration, and VitalDB-equivalent phase segments.
    paw_err = paw_st - win.paw_tpl
    flw_err = flw_st - win.flow_tpl  # L/s
    flw_raw_err = flw_st - win.flow_raw_tpl

    seg_masks = {
        "onset": (t_tpl >= 0.0) & (t_tpl < min(0.15, win.t_flow)),
        "ramp": (t_tpl >= 0.15) & (t_tpl < max(0.15, win.t_flow - 0.05)),
        "end_flow": (t_tpl >= max(0.0, win.t_flow - 0.05)) & (t_tpl < min(win.ti, win.t_flow + 0.10)),
        "pause": (t_tpl >= win.t_flow + 0.10) & (t_tpl < win.ti),
        "exp_fall": (t_tpl >= win.ti) & (t_tpl < win.ti + 0.22),
        "exp_tail": (t_tpl >= win.ti + 0.22) & (t_tpl <= min(t_tpl[-1], win.ti + 2.5)),
    }
    seg_paw = {
        f"paw_rmse_{name}": float(np.sqrt(np.mean(paw_err[m] ** 2))) if int(m.sum()) >= 3 else math.nan
        for name, m in seg_masks.items()
    }
    seg_flw = {
        f"flow_rmse_{name}_l_s": float(np.sqrt(np.mean(flw_err[m] ** 2))) if int(m.sum()) >= 3 else math.nan
        for name, m in seg_masks.items()
    }

    sim_exp = compute_expiratory_time_constants(flw_st[t_tpl >= win.ti], dt)

    capno_sim_m: dict[str, float] | None = None
    if co2_st is not None:
        capno_sim_m = _capnogram_metrics(co2_st, dt)

    return {
        "session_stem": win.session_stem,
        "mode": win.mode,
        "has_pause": win.pause_pct >= 4.0,
        "r_int_fit": r_fit,
        "c_ml_fit": 1000.0 * c_fit,
        "r_exp_circuit": float(win.rec_metrics.get("r_exp_circuit", math.nan)),
        "rec_ip_vte_pct": float(win.rec_metrics.get("ip_vte_pct", math.nan)),
        "paw_rmse_whole": float(np.sqrt(np.mean(paw_err**2))),
        "paw_rmse_insp": float(np.sqrt(np.mean(paw_err[insp_m] ** 2))),
        "paw_rmse_exp": float(np.sqrt(np.mean(paw_err[exp_m] ** 2))),
        "flow_rmse_whole_l_s": float(np.sqrt(np.mean(flw_err**2))),
        "flow_rmse_exp_l_s": float(np.sqrt(np.mean(flw_err[exp_m] ** 2))),
        "flow_raw_rmse_exp_l_s": float(np.sqrt(np.mean(flw_raw_err[exp_m] ** 2))),
        **seg_paw,
        **seg_flw,
        "rec_q_peak_exp_l_s": float(win.rec_metrics["q_peak_l_s"]),
        "sim_q_peak_exp_l_s": float(sim_exp["q_peak_l_s"]),
        "rec_tau_e_mean_ms": float(win.rec_metrics["tau_e_mean_ms"]),
        "sim_tau_e_mean_ms": float(sim_exp.get("tau_e_mean_ms", math.nan)),
        "rec_tau_s5_s1": float(win.rec_metrics.get("tau_e_s5_s1_ratio", math.nan)),
        "sim_tau_s5_s1": float(sim_exp.get("tau_e_s5_s1_ratio", math.nan)),
        **{f"rec_tau_s{k}_ms": float(win.rec_metrics.get(f"tau_e_s{k}_ms", math.nan)) for k in range(1, 6)},
        **{f"sim_tau_s{k}_ms": float(sim_exp.get(f"tau_e_s{k}_ms", math.nan)) for k in range(1, 6)},
        "rec_capno": win.rec_metrics.get("capnogram"),
        "sim_capno": capno_sim_m,
    }


def _eval_task(args: tuple[ScreenedWindow, bool, bool, float | None]) -> dict[str, Any] | None:
    win, viscoelastic, ett_rohrer, peep_valve = args
    return evaluate_window(win, viscoelastic=viscoelastic, ett_rohrer=ett_rohrer, peep_valve=peep_valve)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--download", action="store_true", help="Stream missing sessions from PhysioNet")
    parser.add_argument("--dry-run", action="store_true", help="Screen cached recordings without running simulations")
    args = parser.parse_args()

    sessions_dir = args.cache / "sessions"
    cached_files = sorted(sessions_dir.glob("*.npz")) if sessions_dir.is_dir() else []
    if args.download or len(cached_files) < 145:
        if args.download:
            user, pw = load_physionet_credentials()
            client = PhysioNetClient(user, pw)
            del user, pw
            matched = discover_paired_ventilator_records(client, cache_dir=args.cache, workers=args.workers)
            cached_files = stream_and_cache_ventilator_sessions(
                client, matched, cache_dir=args.cache, workers=min(6, args.workers),
            )
        elif not cached_files:
            raise FileNotFoundError(
                f"No cached Barcelona sessions under {sessions_dir}. Run with --download first."
            )

    print(f"Screening {len(cached_files)} paired AWP_WAV + FLOW_WAV Barcelona SICU recordings...", flush=True)
    pool_ctx = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext(None)
    with pool_ctx as pool:
        screened_sessions = (
            list(pool.map(screen_session, cached_files, chunksize=2))
            if pool is not None
            else [screen_session(p) for p in cached_files]
        )

    windows: list[ScreenedWindow] = []
    sessions_with_passive = 0
    category_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    for res in screened_sessions:
        cat = res["category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
        if res["windows"]:
            sessions_with_passive += 1
            windows.extend(res["windows"])
        else:
            top_reason = res["reasons"][0] if res["reasons"] else "no_window"
            reason_counts[top_reason] = reason_counts.get(top_reason, 0) + 1

    vcv_wins = [w for w in windows if w.mode == "VCV"]
    pcv_wins = [w for w in windows if w.mode == "PCV"]
    print(
        f"Screened {len(cached_files)} recordings -> {sessions_with_passive} recordings yielded "
        f"{len(windows)} passive zero-leak windows ({len(vcv_wins)} VCV, {len(pcv_wins)} PCV).",
        flush=True,
    )
    print("Cohort waterfall:", category_counts, flush=True)
    if args.dry_run or not windows:
        print("Rejection breakdown (recordings with 0 passive windows):", reason_counts)
        return

    with (ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext(None)) as pool:
        prod_tasks = [(w, True, True, None) for w in windows]
        servo_tasks = [(w, True, True, 0.0) for w in windows]
        lin_servo_tasks = [(w, True, False, 0.0) for w in windows]
        lin_tasks = [(w, True, False, None) for w in windows]
        single_tasks = [(w, False, False, None) for w in windows]
        all_tasks = prod_tasks + servo_tasks + lin_servo_tasks + lin_tasks + single_tasks
        raw_out = (
            list(pool.map(_eval_task, all_tasks, chunksize=2))
            if pool is not None
            else [_eval_task(t) for t in all_tasks]
        )

    n_w = len(windows)
    prod_rows = [r for r in raw_out[:n_w] if r is not None]
    servo_rows = [r for r in raw_out[n_w : 2 * n_w] if r is not None]
    lin_servo_rows = [r for r in raw_out[2 * n_w : 3 * n_w] if r is not None]
    lin_rows = [r for r in raw_out[3 * n_w : 4 * n_w] if r is not None]
    single_rows = [r for r in raw_out[4 * n_w :] if r is not None]

    def _by_mode(rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
        return [r for r in rows if r["mode"] == mode]

    lines = [
        "# Barcelona surgical ICU respiratory waveform validation",
        "",
        f"Generated {utc_date()}. External evaluation of fixed AnaSim models against 125 Hz `AWP_WAV`/`FLOW_WAV` and 62.5 Hz `CO2` from [Barcelona SICU 1.0.0]({SOURCE_URL}), CC BY 4.0. Values are median (IQR).",
        "",
        f"Screened **{len(cached_files)}** paired sessions out of 4,349. Excluded {category_counts.get('disconnected_or_short', 0)} disconnected or under 2 min, {category_counts.get('hfnc_continuous_flow', 0)} HFNC, {category_counts.get('spontaneous_weaning_only', 0)} spontaneous weaning, and {category_counts.get('controlled_rejected_passivity', 0)} effort, leak, or non-stationary sessions, leaving **{sessions_with_passive}** sessions and **{len(windows)}** steady 2-minute windows: **{len(vcv_wins)}** VCV and **{len(pcv_wins)}** PCV.",
        "",
        "## Recorded settings",
        "",
        "| Mode | Windows | RR (/min) | VTi (mL) | \\|VTi - VTe\\|/VTe (%) | Ti (s) | Pause (% of Ti) | PEEP (cmH₂O) | Peak Paw (cmH₂O) | Exp circuit R (cmH₂O/(L/s)) |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ]
    for label, sub in (("VCV", vcv_wins), ("PCV", pcv_wins)):
        if not sub:
            continue
        lines.append(
            f"| {label} | {len(sub)} | "
            f"{fmt_med_iqr(median_iqr([w.rr for w in sub]), 1)} | "
            f"{fmt_med_iqr(median_iqr([w.vti_ml for w in sub]), 0)} | "
            f"{fmt_med_iqr(median_iqr([w.vol_imbalance_pct for w in sub]), 1)} | "
            f"{fmt_med_iqr(median_iqr([w.ti for w in sub]), 2)} | "
            f"{fmt_med_iqr(median_iqr([w.pause_pct for w in sub]), 0)} | "
            f"{fmt_med_iqr(median_iqr([w.peep for w in sub]), 1)} | "
            f"{fmt_med_iqr(median_iqr([w.ppeak for w in sub]), 1)} | "
            f"{fmt_med_iqr(median_iqr([w.rec_metrics.get('r_exp_circuit', math.nan) for w in sub]), 2)} |"
        )

    lines += [
        "",
        "## Breath shape and passive expiration",
        "",
        f"R and C are identified from inspiration alone, leaving passive expiration unconditioned. Measured ICU expiratory circuit R is **{fmt_med_iqr(median_iqr([r['r_exp_circuit'] for r in prod_rows]), 2)} cmH₂O/(L/s)**; the table shows both AnaSim's frozen OR valve (`PEEP_VALVE = 7.0`) and a zero-orifice ICU valve reference (`PEEP_VALVE = 0`).",
        "",
        "| Mode | Model | n | Whole Paw RMSE (cmH₂O) | Exp Paw RMSE (cmH₂O) | Whole Flow RMSE (L/s) | Exp Flow RMSE (L/s) | Recorded Peak Exp Flow (L/s) | Simulated Peak Exp Flow (L/s) |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    for mode_name in ("VCV", "PCV"):
        for tag, rows_src in (
            ("Single compartment (linear R, OR valve)", _by_mode(single_rows, mode_name)),
            ("Viscoelastic (linear R, OR valve)", _by_mode(lin_rows, mode_name)),
            ("Viscoelastic (linear R, ICU valve)", _by_mode(lin_servo_rows, mode_name)),
            ("AnaSim OR workstation (Rohrer ETT)", _by_mode(prod_rows, mode_name)),
            ("AnaSim + zero-orifice ICU valve (Rohrer ETT)", _by_mode(servo_rows, mode_name)),
        ):
            if not rows_src:
                continue
            lines.append(
                f"| {mode_name} | {tag} | {len(rows_src)} | "
                f"{fmt_med_iqr(median_iqr([r['paw_rmse_whole'] for r in rows_src]), 2)} | "
                f"{fmt_med_iqr(median_iqr([r['paw_rmse_exp'] for r in rows_src]), 2)} | "
                f"{fmt_med_iqr(median_iqr([r['flow_rmse_whole_l_s'] for r in rows_src]), 3)} | "
                f"{fmt_med_iqr(median_iqr([r['flow_rmse_exp_l_s'] for r in rows_src]), 3)} | "
                f"{fmt_med_iqr(median_iqr([r['rec_q_peak_exp_l_s'] for r in rows_src]), 2)} | "
                f"{fmt_med_iqr(median_iqr([r['sim_q_peak_exp_l_s'] for r in rows_src]), 2)} |"
            )

    prod_vcv = _by_mode(prod_rows, "VCV")
    single_vcv = _by_mode(single_rows, "VCV")
    if prod_vcv:
        lines += [
            "",
            "### VCV breath-shape RMSE by phase (VitalDB segment definitions)",
            "",
            "| Segment | Single compartment Paw (cmH₂O) | AnaSim OR Paw (cmH₂O) | AnaSim OR Flow (L/s) |",
            "|---|---|---|---|",
        ]
        for seg_key, seg_label in (
            ("onset", "onset (0 to 0.15 s)"),
            ("ramp", "ramp (0.15 s to t_flow - 0.05 s)"),
            ("end_flow", "end_flow (t_flow - 0.05 s to +0.10 s)"),
            ("pause", "pause (t_flow + 0.10 s to Ti)"),
            ("exp_fall", "exp_fall (Ti to Ti + 0.22 s)"),
            ("exp_tail", "exp_tail (Ti + 0.22 s to min(end, Ti + 2.5 s))"),
        ):
            lines.append(
                f"| {seg_label} | "
                f"{fmt_med_iqr(median_iqr([r[f'paw_rmse_{seg_key}'] for r in single_vcv]), 2)} | "
                f"{fmt_med_iqr(median_iqr([r[f'paw_rmse_{seg_key}'] for r in prod_vcv]), 2)} | "
                f"{fmt_med_iqr(median_iqr([r[f'flow_rmse_{seg_key}_l_s'] for r in prod_vcv]), 3)} |"
            )
        lines.append(
            f"| whole | "
            f"{fmt_med_iqr(median_iqr([r['paw_rmse_whole'] for r in single_vcv]), 2)} | "
            f"{fmt_med_iqr(median_iqr([r['paw_rmse_whole'] for r in prod_vcv]), 2)} | "
            f"{fmt_med_iqr(median_iqr([r['flow_rmse_whole_l_s'] for r in prod_vcv]), 3)} |"
        )

    lines += [
        "",
        "## Passive expiratory time constants (Guttmann 1995 five-slice partition)",
        "",
        f"Excludes early inertial expiration up to the post-peak flow inflection point, median {fmt_med_iqr(median_iqr([r['rec_ip_vte_pct'] for r in prod_rows]), 1)}% of `VTe`, then divides the remaining `VTe` into five equal 20% slices in milliseconds.",
        "",
        "| Slice (`% post-IP VTe`) | Recorded τE (ms) | Viscoelastic, linear R + ICU valve (ms) | AnaSim OR workstation (ms) | AnaSim Rohrer ETT + ICU valve (ms) |",
        "|---|---|---|---|---|",
    ]
    for s_idx in range(1, 6):
        lo_p = round(100 * SLICE_EDGES[s_idx - 1])
        hi_p = round(100 * SLICE_EDGES[s_idx])
        lines.append(
            f"| Slice {s_idx} ({lo_p} to {hi_p}%) | "
            f"{fmt_med_iqr(median_iqr([r[f'rec_tau_s{s_idx}_ms'] for r in prod_rows]), 0)} | "
            f"{fmt_med_iqr(median_iqr([r[f'sim_tau_s{s_idx}_ms'] for r in lin_servo_rows]), 0)} | "
            f"{fmt_med_iqr(median_iqr([r[f'sim_tau_s{s_idx}_ms'] for r in prod_rows]), 0)} | "
            f"{fmt_med_iqr(median_iqr([r[f'sim_tau_s{s_idx}_ms'] for r in servo_rows]), 0)} |"
        )
    lines.append(
        f"| 5-slice mean τE | "
        f"{fmt_med_iqr(median_iqr([r['rec_tau_e_mean_ms'] for r in prod_rows]), 0)} | "
        f"{fmt_med_iqr(median_iqr([r['sim_tau_e_mean_ms'] for r in lin_servo_rows]), 0)} | "
        f"{fmt_med_iqr(median_iqr([r['sim_tau_e_mean_ms'] for r in prod_rows]), 0)} | "
        f"{fmt_med_iqr(median_iqr([r['sim_tau_e_mean_ms'] for r in servo_rows]), 0)} |"
    )
    lines.append(
        f"| Late / early ratio (Slice 5 / Slice 1) | "
        f"{fmt_med_iqr(median_iqr([r['rec_tau_s5_s1'] for r in prod_rows]), 2)} | "
        f"{fmt_med_iqr(median_iqr([r['sim_tau_s5_s1'] for r in lin_servo_rows]), 2)} | "
        f"{fmt_med_iqr(median_iqr([r['sim_tau_s5_s1'] for r in prod_rows]), 2)} | "
        f"{fmt_med_iqr(median_iqr([r['sim_tau_s5_s1'] for r in servo_rows]), 2)} |"
    )

    capno_pairs = [r for r in prod_rows if r.get("rec_capno") and r.get("sim_capno")]
    if len(capno_pairs) >= 3:
        lines += [
            "",
            f"## Capnogram shape (`n = {len(capno_pairs)}` windows with simultaneous `CO2` waveform)",
            "",
            "| Feature | Measured | Predicted | Paired difference (predicted minus measured) |",
            "|---|---|---|---|",
        ]
        for key, label, digits in (
            ("fall_s", "Fall 90 to 10% (s)", 2),
            ("rise_s", "Rise 10 to 90% (s)", 2),
            ("duty", "Share of breath above 50%", 2),
            ("slope_pct_s", "Phase III slope (% of plateau/s)", 1),
        ):
            rec_v = [r["rec_capno"][key] for r in capno_pairs]
            sim_v = [r["sim_capno"][key] for r in capno_pairs]
            diff_v = [s - rc for s, rc in zip(sim_v, rec_v, strict=True)]
            lines.append(
                f"| {label} | {fmt_med_iqr(median_iqr(rec_v), digits)} | "
                f"{fmt_med_iqr(median_iqr(sim_v), digits)} | "
                f"{fmt_med_iqr(median_iqr(diff_v), digits)} |"
            )

    payload = {
        "generated_utc": utc_date(),
        "n_paired_recordings": len(cached_files),
        "cohort_waterfall": category_counts,
        "n_eligible_recordings": sessions_with_passive,
        "n_windows": len(windows),
        "n_vcv": len(vcv_wins),
        "n_pcv": len(pcv_wins),
        "rejection_counts": reason_counts,
        "production_summary": {
            "paw_rmse_whole_med_iqr": median_iqr([r["paw_rmse_whole"] for r in prod_rows]),
            "paw_rmse_exp_med_iqr": median_iqr([r["paw_rmse_exp"] for r in prod_rows]),
            "flow_rmse_whole_med_iqr": median_iqr([r["flow_rmse_whole_l_s"] for r in prod_rows]),
            "flow_rmse_exp_med_iqr": median_iqr([r["flow_rmse_exp_l_s"] for r in prod_rows]),
            "rec_tau_e_mean_ms": median_iqr([r["rec_tau_e_mean_ms"] for r in prod_rows]),
            "sim_tau_e_mean_ms": median_iqr([r["sim_tau_e_mean_ms"] for r in prod_rows]),
            "rec_tau_s5_s1": median_iqr([r["rec_tau_s5_s1"] for r in prod_rows]),
            "sim_tau_s5_s1": median_iqr([r["sim_tau_s5_s1"] for r in prod_rows]),
        },
        "servo_valve_summary": {
            "paw_rmse_whole_med_iqr": median_iqr([r["paw_rmse_whole"] for r in servo_rows]),
            "paw_rmse_exp_med_iqr": median_iqr([r["paw_rmse_exp"] for r in servo_rows]),
            "flow_rmse_whole_med_iqr": median_iqr([r["flow_rmse_whole_l_s"] for r in servo_rows]),
            "flow_rmse_exp_med_iqr": median_iqr([r["flow_rmse_exp_l_s"] for r in servo_rows]),
            "sim_tau_e_mean_ms": median_iqr([r["sim_tau_e_mean_ms"] for r in servo_rows]),
            "sim_tau_s5_s1": median_iqr([r["sim_tau_s5_s1"] for r in servo_rows]),
        },
    }
    md_path, _ = write_results("barcelona_ventilation", lines, payload, output_dir=args.output)
    print("\n".join(lines))
    print(f"\nWrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
