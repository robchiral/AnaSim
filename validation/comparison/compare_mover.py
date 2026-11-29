"""Strictly out-of-sample external head-to-head comparison on MOVER (UCI Health, USA).

None of AnaSim (TIVA induction / norepinephrine), PAS 2.0 (Su / VitalDB / Beloeil / Li),
or AReS (Su / Joachim) was calibrated on MOVER. Evaluates both shared clinical endpoints:
1. MOVER TIVA induction (propofol + remifentanil, n=37): MAP and HR errors across 1-10 min.
2. MOVER isolated norepinephrine infusion starts (1-min invasive A-line, n=22): peak and late
   dMAP and dHR responses.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.comparison.adapters import (  # noqa: E402
    RESULTS_DIR,
    SU_2023_HEMO_OVERRIDES,
    PatientSpec,
    bootstrap_ci,
    fmt_ci,
    replay_hemo_anasim,
    replay_hemo_ares,
    replay_hemo_pas,
)
from validation.mover.mover_data import (  # noqa: E402
    CACHE_DIR,
    DEFAULT_MOVER_DIR,
    DEFAULT_WORKERS,
    SOURCE,
    VASOACTIVE_DRUGS,
    load_cohort,
    load_flowsheet_subset,
    load_meds_for_logs,
    patient_from_mover,
)
from validation.mover.mover_induction import (  # noqa: E402
    _BOLUS_MAP,
    _BP_NAMES,
    _EXCLUDED_NON_VASO,
    _HR_NAMES,
    _SEVO_NAMES,
    _extract_bp_series,
    _extract_gas_series,
    _extract_hr_series,
    _piecewise_rate,
    _sec_from,
)
from validation.mover.mover_vasopressors import (  # noqa: E402
    _COMPETING_DRUGS,
    _extract_minute_series,
    _settle_anesthetized_engine,
)
from validation.vitaldb.vitaldb_replay import CUFF_WINDOW_S, STOP, step_headless  # noqa: E402

TIVA_MODELS: list[tuple[str, str]] = [
    ("anasim_default", "AnaSim (default, VitalDB-cal)"),
    ("pas_vitaldb", "PAS 2.0 (VitalDB + VitalDB dist)"),
    ("anasim_su", "AnaSim (Su 2023 uncalibrated)"),
    ("pas_su", "PAS 2.0 (Su 2023)"),
    ("ares_shipped", "AReS (as shipped, t_s=5 s)"),
    ("ares_corrected", "AReS (anchored-base, exact 1 s)"),
]

NORE_MODELS: list[tuple[str, str]] = [
    ("anasim", "AnaSim (Li PK + mechanistic alpha/beta)"),
    ("pas_beloeil", "PAS 2.0 (Beloeil PK/PD)"),
    ("pas_li", "PAS 2.0 (Li PK + Beloeil PD)"),
    ("ares_shipped", "AReS (Joachim, as shipped t_s=5 s)"),
    ("ares_corrected", "AReS (Joachim, anchored-base exact 1 s)"),
]


def _spec_from_mover_row(row: dict[str, Any], baseline_map: float, baseline_hr: float) -> PatientSpec:
    pat = patient_from_mover(row, baseline_map=baseline_map, baseline_hr=baseline_hr, use_preop_labs=True)
    return PatientSpec(
        age=float(pat.age),
        height_cm=float(pat.height),
        weight_kg=float(pat.weight),
        sex=pat.sex,
        baseline_map=baseline_map,
        baseline_hr=baseline_hr,
        baseline_hb=float(pat.baseline_hb),
        renal_function=float(pat.renal_function),
    )


# ---------------------------------------------------------------------------
# Part 1: MOVER TIVA Induction (n=37)
# ---------------------------------------------------------------------------

def _collect_mover_tiva_tasks(mover_dir: Path, cache_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    cohort = load_cohort(
        mover_dir,
        cache_dir,
        where="has_cpb = 0 AND has_olv = 0 AND has_lma = 0 AND t_induction IS NOT NULL AND t_intubation IS NOT NULL",
    )
    eligible = [r for r in cohort if 0.0 <= _sec_from(r["t_intubation"], r["t_induction"]) <= 600.0]
    meds_by_log = load_meds_for_logs([r["log_id"] for r in eligible], mover_dir, cache_dir)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(eligible))

    tiva_cands = []
    for idx in order:
        row = eligible[int(idx)]
        t_ind = row["t_induction"]
        rel_meds = [{**m, "t_s": _sec_from(m["ts"], t_ind)} for m in meds_by_log.get(row["log_id"], [])]
        win_meds = [m for m in rel_meds if -900.0 <= m["t_s"] <= 660.0]
        if any(m["drug"] in _EXCLUDED_NON_VASO for m in win_meds):
            continue
        pressor_times = [
            m["t_s"] for m in win_meds if m["drug"] in VASOACTIVE_DRUGS and (m["kind"] == "bolus" or m["val"] > 0)
        ]
        if any(t < 60.0 for t in pressor_times):
            continue
        first_pressor = min(pressor_times) if pressor_times else None
        has_prop_inf = any(
            m["drug"] == "propofol" and m["kind"] == "infusion" and m["val"] > 0 and -120.0 <= m["t_s"] <= 300.0
            for m in rel_meds
        )
        has_remi_inf = any(
            m["drug"] == "remifentanil" and m["kind"] == "infusion" and m["val"] > 0 and -120.0 <= m["t_s"] <= 300.0
            for m in rel_meds
        )
        if row["asa"] <= 3 and has_prop_inf and has_remi_inf:
            tiva_cands.append((row, rel_meds, first_pressor))

    cand_ids = [r["log_id"] for r, _, _ in tiva_cands]
    bp_rows = load_flowsheet_subset("BP", cand_ids, _BP_NAMES, mover_dir=mover_dir)
    hr_rows = load_flowsheet_subset("HR", cand_ids, _HR_NAMES, mover_dir=mover_dir)
    gas_rows = load_flowsheet_subset("Gas", cand_ids, _SEVO_NAMES, mover_dir=mover_dir)

    tasks: list[dict[str, Any]] = []
    for row, rel_meds, first_pressor in tiva_cands:
        lid = row["log_id"]
        t_ind = row["t_induction"]
        _sev_t, sev_in, max_other, max_n2o = _extract_gas_series(gas_rows.get(lid, []), t_ind)
        if max_other >= 0.2 or max_n2o >= 5.0 or (len(sev_in) and float(sev_in.max()) >= 0.2):
            continue
        bp_t, bp_map, bp_sbp, is_aline = _extract_bp_series(bp_rows.get(lid, []), t_ind)
        pre_bp = (bp_t >= -900.0) & (bp_t < 0.0) & (bp_map >= 50.0) & (bp_map <= 150.0)
        if not pre_bp.any():
            continue
        baseline_map = float(bp_map[pre_bp][-1])
        t_pre_bp_s = float(bp_t[pre_bp][-1])
        hr_t, hr_v = _extract_hr_series(hr_rows.get(lid, []), t_ind)
        pre_hr = (hr_t >= -300.0) & (hr_t < 0.0) & (hr_v >= 40.0) & (hr_v <= 140.0)
        if not pre_hr.any():
            continue
        baseline_hr = float(np.median(hr_v[pre_hr]))
        t_intub_s = _sec_from(row["t_intubation"], t_ind)
        t_ready_s = _sec_from(row["t_ready"], t_ind) if row.get("t_ready") is not None else 600.0
        t_eval_end = min(600.0, max(t_intub_s + 180.0, min(600.0, t_ready_s + 180.0)))
        tasks.append({
            "row": row,
            "meds": rel_meds,
            "bp_t": bp_t.tolist(),
            "bp_map": bp_map.tolist(),
            "bp_sbp": bp_sbp.tolist(),
            "is_aline": is_aline,
            "hr_t": hr_t.tolist(),
            "hr_v": hr_v.tolist(),
            "t_intub_s": t_intub_s,
            "t_ready_s": t_ready_s,
            "t_eval_end": t_eval_end,
            "first_pressor_s": first_pressor,
            "baseline_map": baseline_map,
            "baseline_hr": baseline_hr,
            "t_pre_bp_s": t_pre_bp_s,
        })
    return tasks


def _eval_mover_tiva_case(payload: dict[str, Any]) -> dict[str, Any] | None:
    row = payload["row"]
    meds = payload["meds"]
    bp_t = np.asarray(payload["bp_t"], dtype=float)
    bp_map = np.asarray(payload["bp_map"], dtype=float)
    bp_sbp = np.asarray(payload["bp_sbp"], dtype=float)
    is_aline = bool(payload["is_aline"])
    hr_t = np.asarray(payload["hr_t"], dtype=float)
    hr_v = np.asarray(payload["hr_v"], dtype=float)
    t_intub_s = float(payload["t_intub_s"])
    t_eval_end = float(payload["t_eval_end"])
    first_pressor_s = payload["first_pressor_s"]
    baseline_map = float(payload["baseline_map"])
    baseline_hr = float(payload["baseline_hr"])
    weight_kg = float(row["weight_kg"])

    med_boluses: list[tuple[float, str, float]] = []
    prop_inf_ev: list[tuple[float, float]] = []
    remi_inf_ev: list[tuple[float, float]] = []

    for m in meds:
        t_s = float(m["t_s"])
        if t_s > t_eval_end + 30.0 or t_s < -3600.0:
            continue
        drug, kind, val = m["drug"], m["kind"], float(m["val"])
        if kind == "bolus" and drug in _BOLUS_MAP:
            if drug == "propofol" and val > 500.0:
                return None
            if drug == "fentanyl" and val > 1000.0:
                return None
            if drug == "midazolam" and val > 15.0:
                return None
            med_boluses.append((t_s, _BOLUS_MAP[drug], val))
        elif kind == "infusion":
            if drug == "propofol":
                rate_mg_s = val * weight_kg / 60000.0 if m["unit"] == "mcg/kg/min" else (val / 60000.0 if m["unit"] == "mcg/min" else 0.0)
                if rate_mg_s > 2.5:
                    return None
                prop_inf_ev.append((t_s, rate_mg_s))
            elif drug == "remifentanil":
                rate_ug_s = val * weight_kg / 60.0 if m["unit"] == "mcg/kg/min" else (val / 60.0 if m["unit"] == "mcg/min" else 0.0)
                if rate_ug_s > 5.0:
                    return None
                remi_inf_ev.append((t_s, rate_ug_s))

    eval_mask = (bp_t >= 60.0) & (bp_t <= t_eval_end)
    if first_pressor_s is not None:
        eval_mask &= bp_t < float(first_pressor_s)
    if eval_mask.sum() < 2:
        return None

    # Uniform 1-s grid over [-120, t_stop]; convert propofol and remifentanil boluses to 20-s pulses
    # so AnaSim, PAS 2.0, and AReS receive identical delivery trajectories.
    t_start = -120.0
    t_stop = float(np.ceil(t_eval_end / 5.0) * 5.0 + 10.0)
    grid = np.arange(t_start, t_stop + 1.0, 1.0)
    u_prop = _piecewise_rate(prop_inf_ev, grid)
    u_remi = _piecewise_rate(remi_inf_ev, grid)
    bolus_dur_s = 20.0
    for t_b, gname, dose in med_boluses:
        if gname == "Propofol" and t_b >= t_start:
            mask = (grid >= t_b) & (grid < t_b + bolus_dur_s)
            if mask.any():
                u_prop[mask] += dose / float(mask.sum())
        elif gname == "Remifentanil" and t_b >= t_start:
            mask = (grid >= t_b) & (grid < t_b + bolus_dur_s)
            if mask.any():
                u_remi[mask] += dose / float(mask.sum())

    intub_rel = t_intub_s - t_start
    spec = _spec_from_mover_row(row, baseline_map, baseline_hr)

    # Run all six simulator variants on strictly identical propofol + remifentanil delivery traces
    # (no unshared adjunct boluses, since PAS 2.0 and AReS do not model midazolam or fentanyl).
    traces = {
        "anasim_default": replay_hemo_anasim(
            spec, u_prop, u_remi, dt=1.0, vent_start_s=intub_rel, intub_s=intub_rel,
        ),
        "anasim_su": replay_hemo_anasim(
            spec, u_prop, u_remi, dt=1.0, hemo_overrides=SU_2023_HEMO_OVERRIDES,
            vent_start_s=intub_rel, intub_s=intub_rel,
        ),
        "pas_su": replay_hemo_pas(spec, u_prop, u_remi, dt=1.0, hemo_model="Su"),
        "pas_vitaldb": replay_hemo_pas(
            spec, u_prop, u_remi, dt=1.0, hemo_model="VitalDB",
            dist_profile="VitalDB", intub_s=intub_rel, surgery_start_s=None,
        ),
        "ares_shipped": replay_hemo_ares(
            spec, u_prop, u_remi, dt=1.0, intub_s=intub_rel, mode="as_shipped", t_s=5,
        ),
        "ares_corrected": replay_hemo_ares(
            spec, u_prop, u_remi, dt=1.0, intub_s=intub_rel, mode="corrected",
        ),
    }

    t_eval = bp_t[eval_mask]
    rec_map = bp_map[eval_mask]
    rec_sbp = bp_sbp[eval_mask]
    rec_hr_at_bp = np.interp(t_eval, hr_t, hr_v, left=np.nan, right=np.nan) if len(hr_t) >= 2 else np.full_like(t_eval, np.nan)
    trigger = np.flatnonzero(
        (rec_map < STOP[0])
        | (np.isfinite(rec_sbp) & (rec_sbp < STOP[1]))
        | (np.isfinite(rec_hr_at_bp) & (rec_hr_at_bp < STOP[2]))
    )
    stop_end = int(trigger[0]) + 1 if len(trigger) else len(t_eval)
    hr_mask = (hr_t >= 60.0) & (hr_t <= t_eval_end)
    if first_pressor_s is not None:
        hr_mask &= hr_t < float(first_pressor_s)

    out_models: dict[str, Any] = {}
    for key, tr in traces.items():
        if is_aline:
            pred_map = np.interp(t_eval[:, None] + np.linspace(-10.0, 0.0, 5), grid, tr["map"]).mean(axis=1)
        else:
            pred_map = np.interp(t_eval[:, None] + np.linspace(-CUFF_WINDOW_S, 0.0, 9), grid, tr["map"]).mean(axis=1)
        err_all = pred_map - rec_map
        err_stop = err_all[:stop_end]
        p_s, m_s = pred_map[:stop_end], rec_map[:stop_end]
        pe = 100.0 * (m_s - p_s) / np.maximum(p_s, 1e-3)
        err_hr = np.interp(hr_t[hr_mask], grid, tr["hr"]) - hr_v[hr_mask] if hr_mask.sum() >= 2 else np.array([])

        win_err: dict[str, float] = {}
        for label, lo, hi in (("1-2 min", 60.0, 120.0), ("2-5 min", 120.0, 300.0), ("5-10 min", 300.0, 600.0)):
            m = (t_eval >= lo) & (t_eval <= hi)
            if m.any():
                win_err[label] = float(err_all[m].mean())
        rec_pct = 100.0 * (rec_map / baseline_map - 1.0)
        mod_pct = 100.0 * (pred_map / baseline_map - 1.0)

        out_models[key] = {
            "map_err_all": float(err_all.mean()),
            "map_err_stop": float(err_stop.mean()),
            "mae_stop": float(np.mean(np.abs(err_stop))),
            "rmse_stop": float(np.sqrt(np.mean(err_stop ** 2))),
            "mdpe_stop": float(np.median(pe)),
            "mdape_stop": float(np.median(np.abs(pe))),
            "hr_err": float(err_hr.mean()) if len(err_hr) else float("nan"),
            "win_err": win_err,
            "nadir_rec_pct": float(rec_pct.min()),
            "nadir_mod_pct": float(mod_pct.min()),
        }

    return {
        "log_id": row["log_id"],
        "has_midaz": any(d == "Midazolam" for _, d, _ in med_boluses),
        "models": out_models,
    }


# ---------------------------------------------------------------------------
# Part 2: MOVER Isolated Norepinephrine Infusion Starts (n=22, 1-min A-line)
# ---------------------------------------------------------------------------

def _collect_mover_nore_tasks(mover_dir: Path, cache_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    cohort = load_cohort(
        mover_dir,
        cache_dir,
        where="has_cpb = 0 AND has_olv = 0 AND t_induction IS NOT NULL",
    )
    meds_by_log = load_meds_for_logs([r["log_id"] for r in cohort], mover_dir, cache_dir)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cohort))
    row_by_id = {r["log_id"]: r for r in cohort}

    cands = []
    for idx in order:
        row = cohort[int(idx)]
        if not row.get("has_aline"):
            continue
        meds = meds_by_log.get(row["log_id"], [])
        t_ind = row["t_induction"]
        t_emerg = row["t_emergence"] or row["t_an_stop"]
        if t_emerg is None:
            continue
        nore_inf = [m for m in meds if m["drug"] == "norepinephrine" and m["kind"] == "infusion" and float(m["val"]) > 0]
        if not nore_inf:
            continue
        m0 = nore_inf[0]
        t0 = m0["ts"]
        rate = float(m0["val"]) * (float(row["weight_kg"]) if m0["unit"] == "mcg/kg/min" else 1.0)
        no_near_bolus = all(
            abs(_sec_from(cm["ts"], t0)) > 180.0
            for cm in meds
            if cm["kind"] == "bolus" and cm["drug"] in _COMPETING_DRUGS
        )
        if 2.0 <= rate <= 12.0 and _sec_from(t0, t_ind) >= 900.0 and _sec_from(t_emerg, t0) >= 480.0 and no_near_bolus:
            cands.append({"row": row, "t0": t0, "rate_ug_min": rate})

    cand_ids = sorted({c["row"]["log_id"] for c in cands})
    bp_rows = load_flowsheet_subset("BP", cand_ids, ("MAP-ART A-line", "Arterial Line MAP (ART)"), mover_dir=mover_dir)
    hr_rows = load_flowsheet_subset("HR", cand_ids, ("Heart Rate", "Pulse"), mover_dir=mover_dir)
    gas_rows = load_flowsheet_subset("Gas", cand_ids, ("SEV ET",), mover_dir=mover_dir)

    tasks: list[dict[str, Any]] = []
    for c in cands:
        lid = c["row"]["log_id"]
        t0 = c["t0"]
        hr_min = _extract_minute_series(hr_rows.get(lid, []), t0, lo=35.0, hi=170.0, prefer_name="Heart Rate")
        pre_hr = [hr_min[m] for m in (-3, -2, -1) if m in hr_min]
        if len(pre_hr) < 2 or max(pre_hr) - min(pre_hr) > 10.0:
            continue
        post_hr = [hr_min.get(m, float("nan")) for m in range(1, 9)]
        if sum(np.isfinite(post_hr[:6])) < 5:
            continue
        bp_min = _extract_minute_series(
            [r for r in bp_rows.get(lid, []) if "ART" in r[1] or "A-line" in r[1]],
            t0, lo=35.0, hi=170.0, prefer_name="MAP-ART A-line",
        )
        pre_map = [bp_min[m] for m in (-3, -2, -1) if m in bp_min]
        if len(pre_map) < 2 or max(pre_map) - min(pre_map) > 10.0:
            continue
        post_map = [bp_min.get(m, float("nan")) for m in range(1, 9)]
        if sum(np.isfinite(post_map[:6])) < 5:
            continue
        base_map = float(np.median(pre_map))
        base_hr = float(np.median(pre_hr))
        sev_min = _extract_minute_series(gas_rows.get(lid, []), t0, lo=0.0, hi=8.0)
        sev_vals = [sev_min[m] for m in (-3, -2, -1, 0) if m in sev_min]
        et_sevo = float(np.median(sev_vals)) if sev_vals else 1.5
        if et_sevo < 0.2:
            et_sevo = 1.2
        tasks.append({
            "row": row_by_id[lid],
            "rate_ug_min": float(c["rate_ug_min"]),
            "base_map": base_map,
            "base_hr": base_hr,
            "et_sevo": et_sevo,
            "rec_dmap": [v - base_map if np.isfinite(v) else float("nan") for v in post_map],
            "rec_dhr": [v - base_hr if np.isfinite(v) else float("nan") for v in post_hr],
        })
    return tasks


def _eval_mover_nore_case(payload: dict[str, Any]) -> dict[str, Any]:
    row = payload["row"]
    rate_ug_min = float(payload["rate_ug_min"])
    base_map = float(payload["base_map"])
    base_hr = float(payload["base_hr"])
    et_sevo = float(payload["et_sevo"])
    rec_dmap = np.asarray(payload["rec_dmap"], dtype=float)
    rec_dhr = np.asarray(payload["rec_dhr"], dtype=float)

    spec = _spec_from_mover_row(row, base_map, base_hr)
    u_zero = np.zeros(481, dtype=float)
    u_nore = np.full(481, rate_ug_min / 60.0, dtype=float)
    min_idx = np.array([60, 120, 180, 240, 300, 360, 420, 480])

    # 1. AnaSim settled at patient's maintenance et_sevo, base_map, base_hr
    eng = _settle_anesthetized_engine(row, target_map=base_map, target_hr=base_hr, et_sevo_pct=et_sevo)
    m0, h0 = float(eng.state.map), float(eng.state.hr)
    eng.infusion_rates["nore"] = rate_ug_min / 60.0
    ana_dmap = np.empty(8, dtype=float)
    ana_dhr = np.empty(8, dtype=float)
    for minute in range(1, 9):
        for _ in range(60):
            step_headless(eng, 1.0)
        ana_dmap[minute - 1] = float(eng.state.map) - m0
        ana_dhr[minute - 1] = float(eng.state.hr) - h0

    # 2. PAS (Beloeil & Li) and AReS (Joachim as shipped & anchored-baseline corrected)
    pas_b = replay_hemo_pas(spec, u_zero, u_zero, u_nore_ug_s=u_nore, dt=1.0, hemo_model="Su", nore_pk_model="Beloeil", nore_pd_model="Beloeil")
    pas_l = replay_hemo_pas(spec, u_zero, u_zero, u_nore_ug_s=u_nore, dt=1.0, hemo_model="Su", nore_pk_model="Li", nore_pd_model="Beloeil")
    ares_s = replay_hemo_ares(spec, u_zero, u_zero, u_nore_ug_s=u_nore, dt=1.0, opiates=False, mode="as_shipped", t_s=5)
    ares_c = replay_hemo_ares(spec, u_zero, u_zero, u_nore_ug_s=u_nore, dt=1.0, opiates=False, mode="corrected")

    traces = {
        "anasim": (ana_dmap, ana_dhr),
        "pas_beloeil": (pas_b["map"][min_idx] - pas_b["map"][0], pas_b["hr"][min_idx] - pas_b["hr"][0]),
        "pas_li": (pas_l["map"][min_idx] - pas_l["map"][0], pas_l["hr"][min_idx] - pas_l["hr"][0]),
        "ares_shipped": (ares_s["map"][min_idx] - ares_s["map"][0], ares_s["hr"][min_idx] - ares_s["hr"][0]),
        "ares_corrected": (ares_c["map"][min_idx] - ares_c["map"][0], ares_c["hr"][min_idx] - ares_c["hr"][0]),
    }

    def _agg(arr: np.ndarray, sl: slice, mode: str) -> float:
        p = arr[sl]
        p = p[np.isfinite(p)]
        if not len(p):
            return float("nan")
        return float(p.max() if mode == "max" else (p.min() if mode == "min" else p.mean()))

    rec_peak = _agg(rec_dmap, slice(0, 4), "max")
    rec_late = _agg(rec_dmap, slice(5, 8), "mean")
    rec_hr = _agg(rec_dhr, slice(0, 5), "min")

    models_out: dict[str, Any] = {}
    for key, (dm, dh) in traces.items():
        mod_peak = _agg(dm, slice(0, 4), "max")
        mod_late = _agg(dm, slice(5, 8), "mean")
        mod_hr = _agg(dh, slice(0, 5), "min")
        models_out[key] = {
            "peak_dmap": mod_peak,
            "peak_dmap_err": mod_peak - rec_peak,
            "late_dmap": mod_late,
            "late_dmap_err": mod_late - rec_late,
            "peak_dhr": mod_hr,
            "peak_dhr_err": mod_hr - rec_hr,
        }

    return {
        "log_id": row["log_id"],
        "rate_ug_min": rate_ug_min,
        "rec_peak_dmap": rec_peak,
        "rec_late_dmap": rec_late,
        "rec_peak_dhr": rec_hr,
        "models": models_out,
    }


def _render_report(tiva_rows: list[dict[str, Any]], nore_rows: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    summary: dict[str, Any] = {
        "generated": date,
        "mover_tiva_n": len(tiva_rows),
        "mover_nore_n": len(nore_rows),
        "tiva": {},
        "tiva_no_midaz": {},
        "nore": {},
    }
    lines = [
        "# External out-of-sample head-to-head comparison on MOVER (UCI Health)",
        "",
        f"Generated {date}.",
        "",
        "## Methods",
        "",
        "Strict out-of-sample comparison on UCI Health EPIC recordings (**neither AnaSim, PAS 2.0, nor AReS",
        "was trained or calibrated on MOVER**). All simulators receive identical patient demographics,",
        "recorded pre-induction MAP and HR, and exact MAR propofol/remifentanil/norepinephrine delivery.",
        "Errors are model minus recorded with 1,000-resample patient bootstrap 95% CIs.",
        "",
        f"## 1. MOVER TIVA Induction (propofol + remifentanil, n={len(tiva_rows)})",
        "",
        "| Model | Stop-rule MAP err (mmHg) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | 1-2 min | 2-5 min | 5-10 min | HR err (bpm) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in TIVA_MODELS:
        m = [r["models"][key] for r in tiva_rows]
        stop_ci = bootstrap_ci([x["map_err_stop"] for x in m], stat="mean")
        mae_ci = bootstrap_ci([x["mae_stop"] for x in m], stat="mean")
        rmse_ci = bootstrap_ci([x["rmse_stop"] for x in m], stat="mean")
        mdpe_ci = bootstrap_ci([x["mdpe_stop"] for x in m], stat="median")
        mdape_ci = bootstrap_ci([x["mdape_stop"] for x in m], stat="median")
        hr_ci = bootstrap_ci([x["hr_err"] for x in m], stat="mean")
        w12 = bootstrap_ci([x["win_err"]["1-2 min"] for x in m if "1-2 min" in x["win_err"]], stat="mean")
        w25 = bootstrap_ci([x["win_err"]["2-5 min"] for x in m if "2-5 min" in x["win_err"]], stat="mean")
        w510 = bootstrap_ci([x["win_err"]["5-10 min"] for x in m if "5-10 min" in x["win_err"]], stat="mean")
        summary["tiva"][key] = {
            "stop_map_err": stop_ci,
            "mae_stop": mae_ci,
            "rmse_stop": rmse_ci,
            "mdpe_stop": mdpe_ci,
            "mdape_stop": mdape_ci,
            "hr_err": hr_ci,
            "w12": w12,
            "w25": w25,
            "w510": w510,
            "med_nadir_rec_pct": float(np.median([x["nadir_rec_pct"] for x in m])),
            "med_nadir_mod_pct": float(np.median([x["nadir_mod_pct"] for x in m])),
        }
        lines.append(
            f"| {label} | {fmt_ci(*stop_ci, 1)} | {fmt_ci(*mae_ci, 1)} | {fmt_ci(*rmse_ci, 1)} "
            f"| {fmt_ci(*mdpe_ci, 1)} | {fmt_ci(*mdape_ci, 1)} "
            f"| {w12[0]:+.1f} | {w25[0]:+.1f} | {w510[0]:+.1f} | {fmt_ci(*hr_ci, 1)} |"
        )

    no_midaz = [r for r in tiva_rows if not r["has_midaz"]]
    lines += [
        "",
        f"### Subgroup without pre-op midazolam (pure propofol + remifentanil, n={len(no_midaz)})",
        "",
        "| Model | Stop-rule MAP err (mmHg) | MAE (mmHg) | 2-5 min (mmHg) | 5-10 min (mmHg) | HR err (bpm) |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in TIVA_MODELS:
        m = [r["models"][key] for r in no_midaz]
        stop_ci = bootstrap_ci([x["map_err_stop"] for x in m], stat="mean")
        mae_ci = bootstrap_ci([x["mae_stop"] for x in m], stat="mean")
        w25 = bootstrap_ci([x["win_err"]["2-5 min"] for x in m if "2-5 min" in x["win_err"]], stat="mean")
        w510 = bootstrap_ci([x["win_err"]["5-10 min"] for x in m if "5-10 min" in x["win_err"]], stat="mean")
        hr_ci = bootstrap_ci([x["hr_err"] for x in m], stat="mean")
        summary["tiva_no_midaz"][key] = {"n": len(no_midaz), "stop_map_err": stop_ci, "mae_stop": mae_ci, "w25": w25, "w510": w510, "hr_err": hr_ci}
        lines.append(
            f"| {label} | {fmt_ci(*stop_ci, 1)} | {fmt_ci(*mae_ci, 1)} | {w25[0]:+.1f} | {w510[0]:+.1f} | {fmt_ci(*hr_ci, 1)} |"
        )

    med_rate = float(np.median([r["rate_ug_min"] for r in nore_rows])) if nore_rows else float("nan")
    rec_peak_med = float(np.median([r["rec_peak_dmap"] for r in nore_rows])) if nore_rows else float("nan")
    rec_late_med = float(np.median([r["rec_late_dmap"] for r in nore_rows])) if nore_rows else float("nan")
    rec_hr_med = float(np.median([r["rec_peak_dhr"] for r in nore_rows])) if nore_rows else float("nan")

    lines += [
        "",
        f"## 2. MOVER Isolated Norepinephrine Infusion Starts (1-min invasive A-line, n={len(nore_rows)}, median {med_rate:.1f} mcg/min)",
        "",
        f"Recorded median response: Peak dMAP (+1 to +4 min) **{rec_peak_med:+.1f} mmHg**, "
        f"Late dMAP (+6 to +8 min) **{rec_late_med:+.1f} mmHg**, Peak dHR **{rec_hr_med:+.1f} bpm**.",
        "",
        "| Model | Peak dMAP mod (mmHg) | Peak dMAP err (95% CI) | Peak MAE (mmHg) | Late dMAP mod (mmHg) | Late dMAP err (95% CI) | Peak dHR mod (bpm) |",
        "|---|---:|---|---|---:|---|---:|",
    ]
    for key, label in NORE_MODELS:
        m = [r["models"][key] for r in nore_rows]
        pk_mod = float(np.median([x["peak_dmap"] for x in m]))
        pk_err = bootstrap_ci([x["peak_dmap_err"] for x in m], stat="mean")
        pk_mae = bootstrap_ci([abs(x["peak_dmap_err"]) for x in m], stat="mean")
        lt_mod = float(np.median([x["late_dmap"] for x in m]))
        lt_err = bootstrap_ci([x["late_dmap_err"] for x in m], stat="mean")
        hr_mod = float(np.median([x["peak_dhr"] for x in m]))
        summary["nore"][key] = {
            "peak_dmap_med": pk_mod,
            "peak_dmap_err": pk_err,
            "peak_mae": pk_mae,
            "late_dmap_med": lt_mod,
            "late_dmap_err": lt_err,
            "peak_dhr_med": hr_mod,
        }
        lines.append(
            f"| {label} | {pk_mod:+.1f} | {fmt_ci(*pk_err, 1)} | {fmt_ci(*pk_mae, 1)} "
            f"| {lt_mod:+.1f} | {fmt_ci(*lt_err, 1)} | {hr_mod:+.1f} |"
        )

    lines += ["", f"{SOURCE}", ""]
    return "\n".join(lines), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    tiva_tasks = _collect_mover_tiva_tasks(args.mover_dir, args.cache_dir)
    nore_tasks = _collect_mover_nore_tasks(args.mover_dir, args.cache_dir)

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        tiva_rows = [r for r in pool.map(_eval_mover_tiva_case, tiva_tasks) if r is not None]
        nore_rows = list(pool.map(_eval_mover_nore_case, nore_tasks))

    args.output.mkdir(parents=True, exist_ok=True)
    md, summary = _render_report(tiva_rows, nore_rows)
    (args.output / "compare_mover.md").write_text(md, encoding="utf-8")
    (args.output / "compare_mover.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
