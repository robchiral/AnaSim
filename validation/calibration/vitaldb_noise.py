"""Extract empirical VitalDB cuff (NIBP vs ART) and arterial SBP/MAP noise parameters.

Model-free extraction used to freeze measurement-noise operators for nadir literature endpoints:
1. Cuff error decomposition (Solar8000/NIBP_MBP minus 40-s pre-reading mean Solar8000/ART_MBP)
   on clean, hemodynamically stable arterial segments: overall bias, between-patient SD,
   within-patient (reading-to-reading) SD, MAP level-dependent slope (60-110 mmHg), and
   independent cross-check from repeated pre-induction cuff readings.
2. Empirical detrended 6-min Solar8000/ART_SBP and ART_MBP residual segments from clean
   post-intubation, pre-incision windows at a 90 s Gaussian smoothing bandwidth, preserving
   short-lag autocorrelation for Sjøen's 10-s window / 5-s slide nadir operator, plus 1-min
   ART_MBP fluctuation SD for Sitsen 2021.

Writes:
  - validation/calibration/results/vitaldb_bp_noise.json
  - validation/calibration/results/vitaldb_art_sbp_residuals.npz
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.stats import utc_date, write_json_atomic  # noqa: E402
from validation.vitaldb import vitaldb_sevo  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    REMI_RATES,
    Excluded,
    _load_catalog,
    amount,
    is_track_cached,
    numeric_track,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    CUFF_WINDOW_S,
    delivery,
    fit,
    remifentanil_onset,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TIVA_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_tiva.json"
SEVO_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_sevo.json"

OUT_JSON = RESULTS_DIR / "vitaldb_bp_noise.json"
OUT_NPZ = RESULTS_DIR / "vitaldb_art_sbp_residuals.npz"

PAIR_TRACKS = (
    "Solar8000/NIBP_MBP",
    "Solar8000/ART_MBP",
    "Solar8000/ART_SBP",
    "Solar8000/ART_DBP",
)


def _gaussian_smooth_reflect(y: np.ndarray, fwhm_s: float) -> np.ndarray:
    """Centered Gaussian smoother (sigma = fwhm / 2.355) on a 1-s grid with reflection padding."""
    sigma = fwhm_s / 2.354820045
    radius = max(3, round(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(y, (radius, radius), mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def _fit_random_effects_ci(
    per_patient_errors: list[np.ndarray],
    *,
    n_boot: int = 500,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Fit compound-symmetric normal random effects with patient-bootstrap 95% CIs."""
    stats = np.array(
        [[[len(e), float(e.sum()), float((e**2).sum())]] for e in per_patient_errors if len(e) > 0],
        dtype=float,
    )
    means, between, within = fit(stats)
    rng = np.random.default_rng(seed)
    n_pat = len(stats)
    boot_m = np.empty(n_boot, dtype=float)
    boot_b = np.empty(n_boot, dtype=float)
    boot_w = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_pat, size=n_pat)
        m_i, b_i, w_i = fit(stats[idx])
        boot_m[b] = float(m_i[0])
        boot_b[b] = float(b_i)
        boot_w[b] = float(w_i)
    return {
        "n_patients": int(n_pat),
        "n_pairs": int(stats[..., 0].sum()),
        "bias_mmhg": float(means[0]),
        "bias_ci95": [float(np.percentile(boot_m, 2.5)), float(np.percentile(boot_m, 97.5))],
        "between_patient_sd_mmhg": float(between),
        "between_patient_sd_ci95": [float(np.percentile(boot_b, 2.5)), float(np.percentile(boot_b, 97.5))],
        "within_patient_sd_mmhg": float(within),
        "within_patient_sd_ci95": [float(np.percentile(boot_w, 2.5)), float(np.percentile(boot_w, 97.5))],
        "total_sd_mmhg": float(math.hypot(between, within)),
    }


def _detect_cuff_cycles(tracks: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Return timestamps and MAP values of actual new NIBP cuff cycles (not held 2-s repeats).

    Detects transitions where any of NIBP_MBP, NIBP_SBP, or NIBP_DBP updates (avoiding
    selection bias against zero-change NIBP_MBP repeats), debounced by 45 s to collapse
    staggered 2-4 s multi-field monitor packets from the same cuff inflation.
    """
    t_m, v_m = numeric_track(tracks["Solar8000/NIBP_MBP"])
    if len(t_m) < 1:
        return np.empty(0), np.empty(0)
    changed = np.r_[True, np.diff(v_m) != 0]

    # Incorporate SBP and DBP transitions mapped onto the MBP timeline so exact-repeat MBP cycles remain.
    for extra_key in ("Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP"):
        if extra_key in tracks and is_track_cached(tracks[extra_key]):
            try:
                t_x, v_x = numeric_track(tracks[extra_key])
            except Excluded:
                continue
            if len(t_x) < 2:
                continue
            ch_t = t_x[np.r_[False, np.diff(v_x) != 0]]
            if len(ch_t):
                idx = np.searchsorted(t_m, ch_t, side="left")
                idx = np.clip(idx, 0, len(t_m) - 1)
                close = np.abs(t_m[idx] - ch_t) <= 6.0
                changed[idx[close]] = True

    cand_idx = np.flatnonzero(changed)
    if not len(cand_idx):
        return np.empty(0), np.empty(0)

    # Debounce staggered field updates within a single cuff cycle: take the last update within 10 s
    # and require >= 45 s between distinct cuff cycles.
    out_t: list[float] = []
    out_v: list[float] = []
    i = 0
    while i < len(cand_idx):
        j = i
        while j + 1 < len(cand_idx) and t_m[cand_idx[j + 1]] - t_m[cand_idx[i]] <= 10.0:
            j += 1
        t_cur = float(t_m[cand_idx[j]])
        v_cur = float(v_m[cand_idx[j]])
        if not out_t or (t_cur - out_t[-1] >= 45.0):
            out_t.append(t_cur)
            out_v.append(v_cur)
        i = j + 1
    return np.asarray(out_t, dtype=float), np.asarray(out_v, dtype=float)


def _extract_cuff_pairs_for_case(tracks: dict[str, str]) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (art_map_40s, err = nibp - art_40s, n_outliers_rejected) for clean stable segments."""
    t_nibp, v_nibp = _detect_cuff_cycles(tracks)
    t_map, v_map = numeric_track(tracks["Solar8000/ART_MBP"])
    t_sbp, v_sbp = numeric_track(tracks["Solar8000/ART_SBP"])
    t_dbp, v_dbp = numeric_track(tracks["Solar8000/ART_DBP"])

    art_vals: list[float] = []
    err_vals: list[float] = []
    n_outliers = 0

    for t_c, nibp_v in zip(t_nibp, v_nibp, strict=True):
        if not (35.0 <= nibp_v <= 180.0):
            continue
        i0 = int(np.searchsorted(t_map, t_c - CUFF_WINDOW_S, side="left"))
        i1 = int(np.searchsorted(t_map, t_c, side="right"))
        if i1 - i0 < 15:
            continue
        tm_w = t_map[i0:i1]
        vm_w = v_map[i0:i1]
        if tm_w[0] > t_c - CUFF_WINDOW_S + 6.0 or tm_w[-1] < t_c - 6.0:
            continue
        if np.any(np.diff(tm_w) > 6.0):
            continue
        if np.any((vm_w < 35.0) | (vm_w > 180.0)):
            continue
        if float(np.std(vm_w)) > 3.0 or float(np.ptp(vm_w)) > 10.0:
            continue
        if len(vm_w) > 1 and float(np.max(np.abs(np.diff(vm_w)))) > 8.0:
            continue

        # Check arterial pulse pressure >= 15 mmHg across the 40-s window on aligned timestamps.
        s0 = int(np.searchsorted(t_sbp, t_c - CUFF_WINDOW_S, side="left"))
        s1 = int(np.searchsorted(t_sbp, t_c, side="right"))
        d0 = int(np.searchsorted(t_dbp, t_c - CUFF_WINDOW_S, side="left"))
        d1 = int(np.searchsorted(t_dbp, t_c, side="right"))
        if s1 - s0 < 15 or d1 - d0 < 15:
            continue
        ts_w, sbp_w = t_sbp[s0:s1], v_sbp[s0:s1]
        td_w, dbp_w = t_dbp[d0:d1], v_dbp[d0:d1]
        if (
            ts_w[0] > t_c - CUFF_WINDOW_S + 6.0 or ts_w[-1] < t_c - 6.0 or np.any(np.diff(ts_w) > 6.0)
            or td_w[0] > t_c - CUFF_WINDOW_S + 6.0 or td_w[-1] < t_c - 6.0 or np.any(np.diff(td_w) > 6.0)
        ):
            continue
        if np.any((sbp_w < 50.0) | (sbp_w > 240.0)) or np.any((dbp_w < 20.0) | (dbp_w > 140.0)):
            continue
        sbp_at_m = np.interp(tm_w, ts_w, sbp_w)
        dbp_at_m = np.interp(tm_w, td_w, dbp_w)
        if float(np.min(sbp_at_m - dbp_at_m)) < 15.0:
            continue

        art_mean = float(np.mean(vm_w))
        err = float(nibp_v - art_mean)
        if abs(err) > 40.0:
            n_outliers += 1
            continue
        art_vals.append(art_mean)
        err_vals.append(err)

    return np.asarray(art_vals, dtype=float), np.asarray(err_vals, dtype=float), n_outliers


def _case_induction_onset(
    cid: int,
    tm: dict[str, str],
    case: dict[str, str] | None,
    *,
    sevo_onset_by_id: dict[int, float] | None = None,
) -> tuple[float | None, bool]:
    """Return (propofol_onset_s, is_tiva) using shared pump or BIS-derived Sevo reconstruction."""
    opstart: float | None = None
    if case is not None:
        try:
            opstart = float(case["opstart"])
        except (KeyError, TypeError, ValueError):
            opstart = None
    if "Orchestra/PPF20_RATE" in tm and is_track_cached(tm["Orchestra/PPF20_RATE"]):
        try:
            _, _, _, _, _, _, onset, _ = delivery(tm, horizon_end=opstart, track_loader=numeric_track)
            return float(onset), True
        except Excluded:
            return None, True
    if sevo_onset_by_id is not None and cid in sevo_onset_by_id:
        return float(sevo_onset_by_id[cid]), False
    if case is not None and "BIS/BIS" in tm and is_track_cached(tm["BIS/BIS"]):
        try:
            return vitaldb_sevo.reconstruct_sevo_onset(case, tm, track_loader=numeric_track), False
        except Excluded:
            return None, False
    return None, False


def _extract_preinduction_cuff_pairs(
    case_ids: list[int],
    trks: dict[int, dict[str, str]],
    case_by_id: dict[int, dict[str, str]],
    *,
    sevo_onset_by_id: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Cross-check within-patient cuff SD from repeated strictly pre-induction NIBP readings."""
    diffs: list[float] = []
    n_cases = 0
    for cid in case_ids:
        tm = trks.get(cid, {})
        if "Solar8000/NIBP_MBP" not in tm or not is_track_cached(tm["Solar8000/NIBP_MBP"]):
            continue
        case = case_by_id.get(cid)
        onset, is_tiva = _case_induction_onset(cid, tm, case, sevo_onset_by_id=sevo_onset_by_id)
        if onset is None:
            continue
        cutoff = onset if is_tiva else onset - vitaldb_sevo.BIS_LAG_S
        if case is not None and amount(case, "intraop_ftn") > 0:
            cutoff = min(cutoff, onset - vitaldb_sevo.FENTANYL_LEAD_S)
        remi_name = next((name for name in REMI_RATES if name in tm and is_track_cached(tm[name])), None)
        if remi_name is not None:
            try:
                remi = numeric_track(tm[remi_name])
                cutoff = min(cutoff, remifentanil_onset(remi, onset))
            except Excluded:
                pass
        try:
            tn, vn = _detect_cuff_cycles(tm)
        except Excluded:
            continue
        mask = (tn >= cutoff - 900.0) & (tn <= cutoff) & (vn >= 45.0) & (vn <= 160.0)
        keep_t, keep_v = tn[mask], vn[mask]
        if len(keep_v) < 2:
            continue
        n_cases += 1
        arr = np.asarray(keep_v, dtype=float)
        for k in range(len(arr) - 1):
            if 45.0 <= keep_t[k + 1] - keep_t[k] <= 600.0:
                d = float(arr[k + 1] - arr[k])
                if abs(d) <= 40.0:
                    diffs.append(d)
    d_arr = np.asarray(diffs, dtype=float)
    q75, q25 = np.percentile(d_arr, [75.0, 25.0]) if len(d_arr) else (math.nan, math.nan)
    return {
        "n_cases_with_repeated_preinduction_cuff": int(n_cases),
        "n_consecutive_pairs": len(d_arr),
        "mean_diff_mmhg": float(d_arr.mean()) if len(d_arr) else math.nan,
        "sd_implied_within_mmhg": float(d_arr.std(ddof=1) / math.sqrt(2.0)) if len(d_arr) > 1 else math.nan,
        "iqr_implied_within_mmhg": float((q75 - q25) / (1.3489795 * math.sqrt(2.0))) if len(d_arr) > 1 else math.nan,
    }


def _extract_clean_arterial_segments(
    case_ids: list[int],
    trks: dict[int, dict[str, str]],
    case_by_id: dict[int, dict[str, str]],
    *,
    window_mode: str,
    seg_len_s: int = 360,
    sevo_onset_by_id: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Extract clean 1-s interpolated ART_SBP and ART_MBP segments of length ``seg_len_s`` (6 min).

    Using 360 s supplies both a 55-5 s baseline window (60 s) and a 0-300 s post-bolus
    window (300 s) directly from contiguous real arterial recordings.
    """
    sbp_segs: list[np.ndarray] = []
    map_segs: list[np.ndarray] = []
    used_cids: list[int] = []

    for cid in case_ids:
        tm = trks.get(cid, {})
        if not all(k in tm and is_track_cached(tm[k]) for k in ("Solar8000/ART_SBP", "Solar8000/ART_DBP", "Solar8000/ART_MBP")):
            continue
        case = case_by_id.get(cid)
        if case is None:
            continue
        try:
            opstart = float(case["opstart"])
            opend = float(case["opend"])
        except (KeyError, TypeError, ValueError):
            continue

        if window_mode == "post_intub_pre_incision":
            onset, _ = _case_induction_onset(cid, tm, case, sevo_onset_by_id=sevo_onset_by_id)
            if onset is None:
                continue
            win_start = onset + 300.0
            win_end = opstart - 30.0
        elif window_mode == "maintenance":
            win_start = opstart + 900.0
            win_end = opend - 300.0
        else:
            raise ValueError(window_mode)

        if win_end - win_start < seg_len_s:
            continue

        try:
            ts, vs = numeric_track(tm["Solar8000/ART_SBP"])
            td, vd = numeric_track(tm["Solar8000/ART_DBP"])
            tmap, vmap = numeric_track(tm["Solar8000/ART_MBP"])
        except Excluded:
            continue

        # Slide in 60-s steps to find the cleanest contiguous segment (at most 1 per case to stay independent).
        best_score = math.inf
        best_pair: tuple[np.ndarray, np.ndarray] | None = None
        t0 = win_start
        while t0 + seg_len_s <= win_end:
            t1 = t0 + seg_len_s
            is0 = int(np.searchsorted(ts, t0, side="left"))
            is1 = int(np.searchsorted(ts, t1, side="right"))
            id0 = int(np.searchsorted(td, t0, side="left"))
            id1 = int(np.searchsorted(td, t1, side="right"))
            im0 = int(np.searchsorted(tmap, t0, side="left"))
            im1 = int(np.searchsorted(tmap, t1, side="right"))
            if is1 - is0 >= seg_len_s // 3 and id1 - id0 >= seg_len_s // 3 and im1 - im0 >= seg_len_s // 3:
                ts_w, vs_w = ts[is0:is1], vs[is0:is1]
                td_w, vd_w = td[id0:id1], vd[id0:id1]
                tm_w, vm_w = tmap[im0:im1], vmap[im0:im1]
                ok_cov = (
                    ts_w[0] <= t0 + 6.0 and ts_w[-1] >= t1 - 6.0 and not np.any(np.diff(ts_w) > 6.0)
                    and td_w[0] <= t0 + 6.0 and td_w[-1] >= t1 - 6.0 and not np.any(np.diff(td_w) > 6.0)
                    and tm_w[0] <= t0 + 6.0 and tm_w[-1] >= t1 - 6.0 and not np.any(np.diff(tm_w) > 6.0)
                )
                if ok_cov:
                    grid = t0 + np.arange(seg_len_s, dtype=float)
                    s_g = np.interp(grid, ts_w, vs_w)
                    d_g = np.interp(grid, td_w, vd_w)
                    m_g = np.interp(grid, tm_w, vm_w)
                    pp_g = s_g - d_g
                    ok_phys = (
                        bool(np.all((s_g >= 55.0) & (s_g <= 220.0)))
                        and bool(np.all((d_g >= 25.0) & (d_g <= 130.0)))
                        and bool(np.all((m_g >= 40.0) & (m_g <= 170.0)))
                        and bool(np.all(pp_g >= 15.0))
                        and float(np.max(np.abs(np.diff(vs_w)))) <= 15.0
                        and float(np.max(np.abs(np.diff(vm_w)))) <= 12.0
                    )
                    if ok_phys:
                        trend = _gaussian_smooth_reflect(s_g, 90.0)
                        drift = float(np.std(trend))
                        if drift <= 8.0 and drift < best_score:
                            best_score = drift
                            best_pair = (s_g, m_g)
            t0 += 60.0

        if best_pair is not None:
            sbp_segs.append(best_pair[0])
            map_segs.append(best_pair[1])
            used_cids.append(cid)

    if not sbp_segs:
        return np.empty((0, seg_len_s)), np.empty((0, seg_len_s)), []
    return np.stack(sbp_segs, axis=0), np.stack(map_segs, axis=0), used_cids


def _analyze_arterial_residuals(
    sbp_segs: np.ndarray,
    map_segs: np.ndarray,
    bandwidths: tuple[int, ...] = (90,),
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Detrend 360-s arterial segments at the configured smoothing bandwidth(s) and quantify Sjøen/Sitsen noise stats."""
    summary: dict[str, Any] = {"n_segments": len(sbp_segs), "seg_len_s": int(sbp_segs.shape[1]) if len(sbp_segs) else 0}
    arrays: dict[str, np.ndarray] = {}
    if len(sbp_segs) == 0:
        return summary, arrays

    for bw in bandwidths:
        sbp_res = np.stack([seg - _gaussian_smooth_reflect(seg, float(bw)) for seg in sbp_segs], axis=0)
        map_res = np.stack([seg - _gaussian_smooth_reflect(seg, float(bw)) for seg in map_segs], axis=0)
        arrays[f"sbp_res_bw{bw}"] = sbp_res.astype(np.float32)
        arrays[f"map_res_bw{bw}"] = map_res.astype(np.float32)

        # 2-s subsampled AR(1) diagnostic (Solar8000 native 2-s cadence)
        r2 = sbp_res[:, ::2]
        sd_1s = float(np.std(sbp_res))
        sd_2s = float(np.std(r2))
        x0 = r2[:, :-1].ravel()
        x1 = r2[:, 1:].ravel()
        phi1_2s = float(np.dot(x0, x1) / np.dot(x0, x0))

        # Sjøen operator on pure noise (0-60s = baseline 5-55s; 60-360s = 0-300s post-bolus)
        # 10-s sliding mean with 5-s stride over 300 s -> 59 windows (starts at 0, 5, ..., 290)
        base_n = sbp_res[:, 5:55].mean(axis=1)  # 50-s baseline window (55-5 s pre-bolus)
        post = sbp_res[:, 60:360]
        win10 = np.lib.stride_tricks.sliding_window_view(post, 10, axis=1).mean(axis=2)[:, ::5]
        # Pure-noise nadir shift: min(10-s window) - baseline_50s
        nadir_shift_mmhg = win10.min(axis=1) - base_n
        # Also 10-s window SD and 1-min MAP average SD (for Sitsen 2021)
        win10_sd = float(np.std(win10))
        map_1min = map_res[:, 60:360].reshape(len(map_res), 5, 60).mean(axis=2)
        map_1min_sd = float(np.std(map_1min))

        summary[f"bw_{bw}s"] = {
            "sbp_1s_sd_mmhg": sd_1s,
            "sbp_2s_sd_mmhg": sd_2s,
            "sbp_2s_ar1_phi": phi1_2s,
            "sbp_10s_mean_sd_mmhg": win10_sd,
            "sbp_50s_base_sd_mmhg": float(np.std(base_n)),
            "sjoen_pure_noise_nadir_mean_mmhg": float(np.mean(nadir_shift_mmhg)),
            "sjoen_pure_noise_nadir_median_mmhg": float(np.median(nadir_shift_mmhg)),
            "sjoen_pure_noise_nadir_sd_mmhg": float(np.std(nadir_shift_mmhg, ddof=1)),
            "sjoen_pure_noise_nadir_pct_of_130": float(100.0 * np.mean(nadir_shift_mmhg) / 130.0),
            "map_1min_avg_sd_mmhg": map_1min_sd,
        }
    return summary, arrays


def main() -> None:
    tiva_rows = json.loads(TIVA_JSON.read_text(encoding="utf-8"))["rows"]
    sevo_rows = json.loads(SEVO_JSON.read_text(encoding="utf-8"))["rows"]
    tiva_ids = sorted({int(r["caseid"]) for r in tiva_rows})
    sevo_ids = sorted({int(r["caseid"]) for r in sevo_rows})
    sevo_onset_by_id = {
        int(r["caseid"]): float(r["onset_s"])
        for r in sevo_rows
        if r.get("onset_s") is not None and math.isfinite(float(r["onset_s"]))
    }
    retained_ids = sorted(set(tiva_ids) | set(sevo_ids))

    trks, cases = _load_catalog(CACHE, 0, 0)
    case_by_id = {int(c["caseid"]): c for c in cases}

    # 1. Cuff error decomposition on retained TIVA + Sevo cases with paired arterial lines
    per_pat_art: list[np.ndarray] = []
    per_pat_err: list[np.ndarray] = []
    per_pat_cohort: list[str] = []
    total_outliers = 0

    for cid in retained_ids:
        tm = trks.get(cid, {})
        if not all(k in tm and is_track_cached(tm[k]) for k in PAIR_TRACKS):
            continue
        try:
            a, e, n_out = _extract_cuff_pairs_for_case(tm)
        except Excluded:
            continue
        total_outliers += n_out
        if len(e) > 0:
            per_pat_art.append(a)
            per_pat_err.append(e)
            per_pat_cohort.append("tiva" if cid in set(tiva_ids) else "sevo")

    cuff_all = _fit_random_effects_ci(per_pat_err)
    cuff_tiva = _fit_random_effects_ci(
        [e for e, c in zip(per_pat_err, per_pat_cohort, strict=True) if c == "tiva"]
    )
    cuff_sevo = _fit_random_effects_ci(
        [e for e, c in zip(per_pat_err, per_pat_cohort, strict=True) if c == "sevo"]
    )

    # Level-dependent slope across ART_MBP 60-110 mmHg (overall OLS and within-patient fixed-effects)
    all_art = np.concatenate(per_pat_art)
    all_err = np.concatenate(per_pat_err)
    in_rng = (all_art >= 60.0) & (all_art <= 110.0)
    x_ols = all_art[in_rng] - 85.0
    y_ols = all_err[in_rng]
    ols_slope, ols_intercept = np.polyfit(x_ols, y_ols, 1)

    # Within-patient demeaned slope across ART_MBP 60-110 mmHg (removes between-patient offset)
    wx_list: list[np.ndarray] = []
    wy_list: list[np.ndarray] = []
    for a, e in zip(per_pat_art, per_pat_err, strict=True):
        m = (a >= 60.0) & (a <= 110.0)
        if m.sum() >= 2:
            wx_list.append(a[m] - a[m].mean())
            wy_list.append(e[m] - e[m].mean())
    wx = np.concatenate(wx_list)
    wy = np.concatenate(wy_list)
    within_slope = float(np.dot(wx, wy) / np.dot(wx, wx))

    # Mean bias by ART_MBP bin
    bins = [(0.0, 70.0, "<70"), (70.0, 85.0, "70-85"), (85.0, 100.0, "85-100"), (100.0, 300.0, ">=100")]
    by_bin: dict[str, Any] = {}
    for lo, hi, label in bins:
        m = (all_art >= lo) & (all_art < hi)
        by_bin[label] = {
            "n_pairs": int(m.sum()),
            "mean_err_mmhg": float(all_err[m].mean()) if m.any() else math.nan,
            "sd_err_mmhg": float(all_err[m].std(ddof=1)) if m.sum() > 1 else math.nan,
        }

    # Independent cross-check from repeated pre-induction cuff readings across all retained TIVA + Sevo cases
    preind_check = _extract_preinduction_cuff_pairs(
        retained_ids, trks, case_by_id, sevo_onset_by_id=sevo_onset_by_id,
    )

    # 2. Clean 6-min arterial segments (post-intubation pre-incision primary; 90-s Gaussian bandwidth)
    sbp_pre, map_pre, cids_pre = _extract_clean_arterial_segments(
        retained_ids, trks, case_by_id, window_mode="post_intub_pre_incision", seg_len_s=360,
        sevo_onset_by_id=sevo_onset_by_id,
    )
    art_pre_summary, art_pre_arrays = _analyze_arterial_residuals(sbp_pre, map_pre, bandwidths=(90,))

    sbp_maint, map_maint, cids_maint = _extract_clean_arterial_segments(
        retained_ids, trks, case_by_id, window_mode="maintenance", seg_len_s=360,
        sevo_onset_by_id=sevo_onset_by_id,
    )
    art_maint_summary, art_maint_arrays = _analyze_arterial_residuals(sbp_maint, map_maint, bandwidths=(90,))
    use_pre_primary = len(sbp_pre) >= 30
    if not use_pre_primary and "bw_90s" not in art_maint_summary:
        raise RuntimeError(
            f"Insufficient clean arterial noise segments: pre_incision={len(sbp_pre)} (<30) and maintenance={len(sbp_maint)}"
        )

    payload: dict[str, Any] = {
        "generated": utc_date(),
        "cuff_vs_art_40s": {
            "cohort": "retained VitalDB TIVA + Sevo cases with paired arterial lines",
            "filters": {
                "art_window_s": CUFF_WINDOW_S,
                "min_samples": 15,
                "min_pulse_pressure_mmhg": 15.0,
                "max_art_std_mmhg": 3.0,
                "max_art_ptp_mmhg": 10.0,
                "max_art_step_jump_mmhg": 8.0,
                "max_abs_err_mmhg": 40.0,
                "outliers_rejected": int(total_outliers),
            },
            "combined": cuff_all,
            "tiva_only": cuff_tiva,
            "sevo_only": cuff_sevo,
            "level_slope_60_110": {
                "n_pairs": int(in_rng.sum()),
                "ols_slope_per_mmhg": float(ols_slope),
                "ols_bias_at_85_mmhg": float(ols_intercept),
                "within_patient_slope_per_mmhg": within_slope,
                "by_art_map_bin": by_bin,
            },
        },
        "preinduction_cuff_crosscheck": preind_check,
        "arterial_sbp_noise_pre_incision": art_pre_summary,
        "arterial_sbp_noise_maintenance": art_maint_summary,
        "recommended_fixed_operators": {
            "morley_cuff_reading_sd_mmhg": cuff_all["within_patient_sd_mmhg"],
            "morley_cuff_within_slope_per_mmhg": within_slope,
            "sjoen_primary_residual_source": "pre_incision_bw90" if use_pre_primary else "maintenance_bw90",
            "sjoen_primary_bandwidth_s": 90,
            "sitsen_1min_art_map_sd_mmhg": (
                art_pre_summary["bw_90s"]["map_1min_avg_sd_mmhg"]
                if use_pre_primary
                else art_maint_summary["bw_90s"]["map_1min_avg_sd_mmhg"]
            ),
        },
    }

    write_json_atomic(OUT_JSON, payload)

    npz_dict: dict[str, np.ndarray] = {}
    for k, v in art_pre_arrays.items():
        npz_dict[f"pre_{k}"] = v
    if not use_pre_primary:
        for k, v in art_maint_arrays.items():
            npz_dict[f"maint_{k}"] = v
    npz_dict["pre_caseids"] = np.asarray(cids_pre, dtype=np.int32)
    npz_dict["maint_caseids"] = np.asarray(cids_maint, dtype=np.int32)
    savez_compressed: Any = np.savez_compressed
    savez_compressed(OUT_NPZ, **npz_dict)

    print(f"Wrote {OUT_JSON} and {OUT_NPZ}")
    print("\n=== CUFF vs 40-s ART_MBP (COMBINED TIVA+SEVO) ===")
    print(json.dumps(payload["cuff_vs_art_40s"]["combined"], indent=2))
    print("\n=== LEVEL SLOPE (60-110 mmHg) ===")
    print(json.dumps(payload["cuff_vs_art_40s"]["level_slope_60_110"], indent=2))
    print("\n=== PRE-INDUCTION REPEATED CUFF CROSS-CHECK ===")
    print(json.dumps(payload["preinduction_cuff_crosscheck"], indent=2))
    print("\n=== ARTERIAL SBP NOISE (POST-INTUB PRE-INCISION) ===")
    print(json.dumps(payload["arterial_sbp_noise_pre_incision"], indent=2))
    print("\n=== ARTERIAL SBP NOISE (MAINTENANCE SENSITIVITY) ===")
    print(json.dumps(payload["arterial_sbp_noise_maintenance"], indent=2))


if __name__ == "__main__":
    main()
