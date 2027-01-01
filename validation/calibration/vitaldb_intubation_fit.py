"""Fit and screen post-intubation hemodynamic mechanisms on VitalDB only (MOVER stays external).

Wraps the unchanged VitalDB TIVA and propofol-sevoflurane evaluators in induction-only mode,
captures per-reading cuff MAP and 5-s ECG HR errors aligned to intubation, and applies candidate
mechanisms inside worker processes without changing the package:

  pulse: {"peak": p, "stretch": s, "plateau": f, "intensity": I}
      scales the intubation pulse (p), slows its decay after the 45-s SVR peak (s), holds a sustained
      plateau at fraction f of the pulse peak until incision replaces it, and sets drug blunting (I).
  hemo: HemodynamicConfig overrides (e.g., reflex HR depression).

Propofol-sevoflurane cases without a usable BIS fall are timed from Primus ventilator onset
minus the median propofol-to-ventilator interval of BIS-timed cases ("anchored" cases).

Usage:
  run --name NAME --mech JSON     replay all cohorts with one mechanism
  cv --names A B ...              5-fold subject-grouped CV selection across saved runs
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import validation.vitaldb.vitaldb_replay as vr  # noqa: E402
import validation.vitaldb.vitaldb_sevo as vs  # noqa: E402
import validation.vitaldb.vitaldb_tiva as vt  # noqa: E402
from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.physiology import disturbances  # noqa: E402
from validation.stats import sanitize_json  # noqa: E402
from validation.vitaldb import vitaldb_data  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    DEFAULT_WORKERS,
    Excluded,
    domain_cases,
    held,
    kfold_splits,
    numeric_track,
    patient_from_case,
)

RESULTS_DIR = SCRIPT_DIR / "results"
OUT_DIR = RESULTS_DIR / "vitaldb_fit"
SEVO_REQUIRED_NO_BIS = [t for t in vs.REQUIRED if t != "BIS/BIS"]
ANCHOR_INTERVAL_S = 202.0  # median propofol-to-ventilator interval, BIS-timed cases (overridable via --anchor-interval)
POST_BINS = tuple(range(1, 8))
ALL_BINS = tuple(range(-2, 9))

_CAP: dict[str, Any] = {}
_ORIG_REPLAY = vr.run_hemodynamic_replay
_ORIG_SCORE = vr.score_cuff_summary
_ORIG_START = SimulationEngine.start_disturbance
_MEASURED_ETT_SOURCES: frozenset[str] = frozenset({"primus_set", "primus_tv"})


def build_pulse(
    peak: float = 1.0, stretch: float = 1.0, plateau: float = 0.0, intensity: float | None = None, delay: float = 0.0,
) -> disturbances.DisturbanceProfileSpec:
    """Intubation pulse with scaled peak, slower decay after SVR peak, optional plateau, and optional onset delay."""
    base = disturbances.PROFILE_SPECS["stim_intubation_pulse"]
    pts = base.points.copy()
    peak_t = float(pts[int(np.argmax(pts[:, 3])), 0])
    next_idx = int(np.argmax(pts[:, 3])) + 1
    first_decay_dt = float(pts[next_idx, 0] - peak_t) if next_idx < len(pts) else 45.0
    pts[:, 1:] *= peak
    pts[:, 0] = np.where(pts[:, 0] > peak_t, peak_t + (pts[:, 0] - peak_t) * stretch, pts[:, 0])
    level = plateau * np.array([0.0, 36.0, 0.46, 14.7])
    after = pts[:, 0] >= peak_t + first_decay_dt * stretch
    pts[after, 2:] = np.maximum(pts[after, 2:], level[1:])
    if delay > 0.0:
        pts = np.vstack([pts[:1], pts + np.r_[delay, 0.0, 0.0, 0.0, 0.0]])
    return replace(base, points=pts, finite=plateau <= 0.0, sympathetic_intensity=base.sympathetic_intensity if intensity is None else intensity)


def _cap_replay(*args: Any, **kwargs: Any) -> np.ndarray:
    out = _ORIG_REPLAY(*args, **kwargs)
    _CAP.update(grid=np.asarray(args[2]), pred=out, onset=float(kwargs["onset"]), vent=kwargs.get("vent_schedule"))
    return out


def _cap_score(row: dict[str, Any], patient: Any, case: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    _CAP.update({k: kwargs[k] for k in ("times", "cuff_map", "cuff_sbp", "cuff_hr", "incision", "baseline_map")})
    return _ORIG_SCORE(row, patient, case, **kwargs)


def _start_disturbance(self: SimulationEngine, profile: str) -> None:
    # Candidates are built from the literature pulse and replace whichever intubation profile the replays start.
    is_intubation = profile in ("stim_intubation_pulse", "stim_intubation_clinical")
    return _ORIG_START(self, "stim_intubation_mod" if is_intubation and "stim_intubation_mod" in disturbances.PROFILE_SPECS else profile)


def worker_init(mech: dict[str, Any], cache: Path, anchor_interval: float) -> None:
    global ANCHOR_INTERVAL_S
    ANCHOR_INTERVAL_S = anchor_interval
    vr.hemo_worker_init(mech.get("hemo", {}), cache, True)
    # An empty mechanism ({}) builds the unstretched literature pulse (stim_intubation_pulse)
    # as the screening baseline.
    disturbances.PROFILE_SPECS["stim_intubation_mod"] = build_pulse(**mech.get("pulse", {}))
    SimulationEngine.start_disturbance = _start_disturbance  # type: ignore[method-assign]
    vt.run_hemodynamic_replay = vs.run_hemodynamic_replay = _cap_replay
    vt.score_cuff_summary = vs.score_cuff_summary = _cap_score


def _vent_anchor(tracks: dict[str, str], load: Any) -> float | None:
    """Confirmed Primus ventilator switch-on near the first inspired sevoflurane (seconds from case start)."""
    if "Primus/INSP_SEVO" not in tracks:
        return None
    try:
        sevo_t, sevo_v = load(tracks["Primus/INSP_SEVO"])
    except Excluded:
        return None
    pos = sevo_t[sevo_v > 0.5]
    if not len(pos):
        return None
    first_sevo = float(pos[0])
    lo = first_sevo - 400.0
    hi = first_sevo + 600.0
    cands = []
    for name, thr in (("Primus/SET_TV_L", 0.2), ("Primus/SET_INTER_PEEP", 0.0)):
        if name not in tracks:
            continue
        try:
            series = load(tracks[name])
        except Excluded:
            continue
        c = vr._first_vent_set_onset(series, lo, hi, thr)
        if c is not None:
            cands.append(c)
    if not cands:
        return None
    t_set = min(cands)
    tv = None
    pplat = None
    if "Primus/TV" in tracks:
        try:
            tv = load(tracks["Primus/TV"])
        except Excluded:
            tv = None
    if "Primus/PPLAT_MBAR" in tracks:
        try:
            pplat = load(tracks["Primus/PPLAT_MBAR"])
        except Excluded:
            pplat = None
    return vr.confirm_vent_set_onset(t_set, lo, hi, tv, pplat)


def _art_mbp_valid_times(tracks: dict[str, str], load: Any, onset: float, incision: float) -> tuple[bool, float | None, float | None]:
    """Return (has_art_mbp_track, first_valid_rel_s, first_sustained_valid_rel_s) for ART_MBP in [35, 160] mmHg."""
    if "Solar8000/ART_MBP" not in tracks:
        return False, None, None
    try:
        t_arr, v_arr = load(tracks["Solar8000/ART_MBP"])
    except Excluded:
        return True, None, None
    in_win = (t_arr >= onset - 60.0) & (t_arr <= incision)
    t_sub = t_arr[in_win]
    v_sub = v_arr[in_win]
    valid = np.isfinite(v_sub) & (v_sub >= 35.0) & (v_sub <= 160.0)
    if not np.any(valid):
        return True, None, None
    valid_t = t_sub[valid]
    first_any = round(float(valid_t[0] - onset), 1)
    # Sustained valid arterial line: >= 3 valid readings spanning >= 10 s without a > 15 s gap.
    first_sust: float | None = None
    run_start = 0
    for idx in range(len(valid_t)):
        if idx > 0 and valid_t[idx] - valid_t[idx - 1] > 15.0:
            run_start = idx
        if idx - run_start >= 2 and valid_t[idx] - valid_t[run_start] >= 10.0:
            first_sust = round(float(valid_t[run_start] - onset), 1)
            break
    return True, first_any, first_sust


def _record(
    cohort: str,
    case: dict[str, str],
    res: dict[str, Any],
    tracks: dict[str, str],
    load: Any,
    anchored: bool,
) -> dict[str, Any]:
    onset, grid, pred = _CAP["onset"], _CAP["grid"], _CAP["pred"]
    times = np.asarray(_CAP["times"])
    vent = _CAP["vent"]
    incision = float(_CAP["incision"])
    sample = np.arange(onset - 60.0, min(incision, onset + 900.0), 5.0)
    if "Solar8000/HR" in tracks:
        try:
            hr_rec = held(load(tracks["Solar8000/HR"]), sample, 30.0)
        except Excluded:
            hr_rec = np.full(len(sample), np.nan)
    else:
        hr_rec = np.full(len(sample), np.nan)
    ok = np.isfinite(hr_rec) & (hr_rec > 30) & (hr_rec < 160)
    has_art_mbp, art_first_rel, art_sust_rel = _art_mbp_valid_times(tracks, load, onset, incision)
    rec = {
        "cohort": cohort,
        "anchored": anchored,
        "caseid": res["caseid"],
        "subjectid": res["subjectid"],
        "sex": str(case.get("sex") or ""),
        "treated": res["treated"],
        "age": res["age"],
        "has_art_mbp": has_art_mbp,
        "art_mbp_first_valid_rel": art_first_rel,
        "art_mbp_first_sustained_rel": art_sust_rel,
        "baseline_map": float(_CAP["baseline_map"]),
        "intub_rel": float(vent["intub_s"] - onset),
        "ett_rel": float(vent["ett_s"] - onset),
        "ett_source": vent["ett_source"],
        "incision_rel": incision - onset,
        "t": np.round(times - onset, 1).tolist(),
        "cuff_map": np.round(np.asarray(_CAP["cuff_map"], dtype=float), 1).tolist(),
        "cuff_sbp": np.round(np.asarray(_CAP["cuff_sbp"], dtype=float), 1).tolist(),
        "cuff_hr": np.round(np.asarray(_CAP["cuff_hr"], dtype=float), 1).tolist(),
        "pred": np.round(vr.cuff_model(times, grid, pred[:, 0]), 2).tolist(),
        "hr_t": np.round(sample[ok] - onset, 1).tolist(),
        "hr_rec": np.round(hr_rec[ok], 1).tolist(),
        "hr_pred": np.round(np.interp(sample[ok], grid, pred[:, 1]), 2).tolist(),
    }
    if cohort == "sevo":
        anchor = _vent_anchor(tracks, load)
        rec["vent_anchor_rel"] = None if anchor is None else float(anchor - onset)
        if "Primus/INSP_SEVO" in tracks:
            try:
                sevo_t, sevo_v = load(tracks["Primus/INSP_SEVO"])
                pos_sv = sevo_t[sevo_v > 0.5]
                if len(pos_sv):
                    rec["first_sevo_rel"] = float(pos_sv[0] - onset)
            except Excluded:
                pass
        if "Primus/EXP_SEVO" in tracks:
            try:
                et = held(load(tracks["Primus/EXP_SEVO"]), sample, 30.0)
                ok_et = np.isfinite(et) & (et >= 0) & (et < 8)
                rec["et_t"] = np.round(sample[ok_et] - onset, 1).tolist()
                rec["et_rec"] = np.round(et[ok_et], 3).tolist()
                rec["et_pred"] = np.round(np.interp(sample[ok_et], grid, pred[:, 2]), 3).tolist()
            except Excluded:
                pass
    return rec


def evaluate(
    item: tuple[str, tuple[dict[str, str], dict[str, str]]],
    dt: float,
    *,
    allow_anchored: bool = True,
    return_exclusion: bool = False,
) -> dict[str, Any] | None:
    cohort, (case, tracks) = item
    mod = vt if cohort == "tiva" else vs
    load = functools.cache(numeric_track)
    _CAP.clear()
    if cohort == "tiva":
        res = mod.evaluate((case, tracks), dt, track_loader=load)
    elif "BIS/BIS" in tracks:
        res = vs.evaluate((case, tracks), dt, track_loader=load)
    else:
        res = {"exclusion": "no BIS track"}
    anchored = False
    if cohort == "sevo" and res.get("exclusion") in ("no BIS track", "no BIS fall from awake values", "no valid BIS"):
        if not allow_anchored:
            return {"_needs_anchor": True, "caseid": int(case["caseid"]), "bis_reason": str(res["exclusion"])}
        anchor = _vent_anchor(tracks, load)
        if anchor is None:
            return {"_excluded": True, "cohort": cohort, "caseid": int(case["caseid"]), "reason": "no ventilator anchor"} if return_exclusion else None
        _CAP.clear()
        res = vs.evaluate((case, tracks), dt, track_loader=load, induction_onset=anchor - ANCHOR_INTERVAL_S)
        anchored = True
    if "exclusion" in res or "times" not in _CAP:
        if return_exclusion:
            reason = str(res.get("exclusion") or "missing cuff capture")
            if anchored:
                reason = f"anchored: {reason}"
            return {"_excluded": True, "cohort": cohort, "caseid": int(case["caseid"]), "reason": reason}
        return None
    return _record(cohort, case, res, tracks, load, anchored)


def _evaluate_with_excl(item: tuple[str, tuple[dict[str, str], dict[str, str]]], dt: float) -> dict[str, Any] | None:
    return evaluate(item, dt, allow_anchored=True, return_exclusion=True)


def _evaluate_pass1(item: tuple[str, tuple[dict[str, str], dict[str, str]]], dt: float) -> dict[str, Any] | None:
    return evaluate(item, dt, allow_anchored=False, return_exclusion=True)


def _evaluate_anchored_only(item: tuple[str, tuple[dict[str, str], dict[str, str]]], dt: float) -> dict[str, Any] | None:
    cohort, (case, tracks) = item
    if cohort != "sevo":
        return None
    load = functools.cache(numeric_track)
    anchor = _vent_anchor(tracks, load)
    if anchor is None:
        return {"_excluded": True, "cohort": cohort, "caseid": int(case["caseid"]), "reason": "no ventilator anchor"}
    _CAP.clear()
    res = vs.evaluate((case, tracks), dt, track_loader=load, induction_onset=anchor - ANCHOR_INTERVAL_S)
    if "exclusion" in res or "times" not in _CAP:
        reason = str(res.get("exclusion") or "missing cuff capture")
        return {"_excluded": True, "cohort": cohort, "caseid": int(case["caseid"]), "reason": f"anchored: {reason}"}
    return _record(cohort, case, res, tracks, load, True)


def _pool(cohorts: tuple[str, ...] = ("tiva", "sevo")) -> list[tuple[str, tuple[dict[str, str], dict[str, str]]]]:
    tiva = [("tiva", ct) for ct in domain_cases(vt.REQUIRED, open_supine_only=False, eligible_fn=vt.eligible)] if "tiva" in cohorts else []
    sevo: list[tuple[str, tuple[dict[str, str], dict[str, str]]]] = []
    if "sevo" in cohorts:
        bis_pool = domain_cases(vs.REQUIRED, open_supine_only=False, eligible_fn=vs.eligible)
        bis_subjects = {case.get("subjectid", "") for case, _ in bis_pool if case.get("subjectid")}
        no_bis_pool = domain_cases(
            SEVO_REQUIRED_NO_BIS,
            open_supine_only=False,
            exclude_tracks=("BIS/BIS",),
            eligible_fn=lambda c, t: vs.eligible(c, t) and c.get("subjectid", "") not in bis_subjects,
        )
        sevo = [("sevo", ct) for ct in (bis_pool + no_bis_pool)]
    return tiva + sevo


def _load_retained_pairs(retained_path: Path) -> set[tuple[str, int]]:
    raw = json.loads(retained_path.read_text(encoding="utf-8"))
    rows = raw["rows"] if isinstance(raw, dict) and "rows" in raw else raw
    return {(str(r["cohort"]), int(r["caseid"])) for r in rows}


def _estimate_anchor_interval(sevo_pool: list[tuple[str, tuple[dict[str, str], dict[str, str]]]]) -> float:
    """Compute cohort median propofol-onset-to-ventilator interval from BIS-timed sevoflurane cases."""
    diffs: list[float] = []
    for _, (case, tracks) in sevo_pool:
        if "BIS/BIS" not in tracks:
            continue
        load = functools.cache(numeric_track)
        try:
            drop = vs.bis_drop_time(tracks, track_loader=load)
            sizing = patient_from_case(case)
            onset = drop - vs.bis_latency(case, sizing) + vs.BIS_LAG_S
            anchor = _vent_anchor(tracks, load)
            if anchor is not None and 30.0 <= anchor - onset <= 600.0:
                diffs.append(float(anchor - onset))
        except Excluded:
            continue
    return round(float(np.median(diffs)), 1) if len(diffs) >= 10 else ANCHOR_INTERVAL_S


def run(
    name: str,
    mech: dict[str, Any],
    workers: int,
    anchor_interval: float | None,
    cohorts: tuple[str, ...] = ("tiva", "sevo"),
    retained_ids: Path | None = None,
) -> list[dict[str, Any]]:
    pool = _pool(cohorts)
    if retained_ids is not None:
        keep = _load_retained_pairs(retained_ids)
        pool = [item for item in pool if (item[0], int(item[1][0]["caseid"])) in keep]

    exclusions: dict[str, dict[str, int]] = {"tiva": {}, "sevo": {}}

    def _tally_excl(rec: dict[str, Any]) -> None:
        c = str(rec.get("cohort", "unknown"))
        rsn = str(rec.get("reason", "unknown"))
        exclusions.setdefault(c, {})
        exclusions[c][rsn] = exclusions[c].get(rsn, 0) + 1

    if anchor_interval is not None:
        resolved_anchor = float(anchor_interval)
        order = sorted(range(len(pool)), key=lambda i: vr._case_duration_key(pool[i][1]), reverse=True)
        with ProcessPoolExecutor(workers, initializer=worker_init, initargs=(mech, vitaldb_data.CACHE, resolved_anchor)) as ex:
            out = list(ex.map(_evaluate_with_excl, [pool[i] for i in order], [1.0] * len(order), chunksize=1))
        rows = []
        for r in out:
            if r is None:
                continue
            if r.get("_excluded"):
                _tally_excl(r)
            else:
                rows.append(r)
    else:
        # Two-pass evaluation: run TIVA + BIS-timed Sevo first so resolved_anchor comes from the
        # exact retained BIS-timed Sevo cohort (filtering out desflurane/excluded cases and avoiding
        # double bis_latency work), then evaluate non-BIS Sevo cases with the resolved anchor.
        pass1_items = [item for item in pool if item[0] == "tiva" or "BIS/BIS" in item[1][1]]
        no_bis_items = [item for item in pool if item[0] == "sevo" and "BIS/BIS" not in item[1][1]]
        order1 = sorted(range(len(pass1_items)), key=lambda i: vr._case_duration_key(pass1_items[i][1]), reverse=True)
        with ProcessPoolExecutor(workers, initializer=worker_init, initargs=(mech, vitaldb_data.CACHE, ANCHOR_INTERVAL_S)) as ex:
            out1 = list(ex.map(_evaluate_pass1, [pass1_items[i] for i in order1], [1.0] * len(order1), chunksize=1))
        rows = []
        needs_anchor_ids: set[int] = set()
        for r in out1:
            if r is None:
                continue
            if r.get("_needs_anchor"):
                needs_anchor_ids.add(int(r["caseid"]))
            elif r.get("_excluded"):
                _tally_excl(r)
            else:
                rows.append(r)
        retained_anchors = [
            float(r["vent_anchor_rel"])
            for r in rows
            if r["cohort"] == "sevo"
            and not r["anchored"]
            and r.get("vent_anchor_rel") is not None
            and 30.0 <= float(r["vent_anchor_rel"]) <= 600.0
        ]
        resolved_anchor = round(float(np.median(retained_anchors)), 1) if len(retained_anchors) >= 10 else ANCHOR_INTERVAL_S
        pass2_items = no_bis_items + [
            item for item in pass1_items
            if item[0] == "sevo" and int(item[1][0]["caseid"]) in needs_anchor_ids
        ]
        if pass2_items:
            order2 = sorted(range(len(pass2_items)), key=lambda i: vr._case_duration_key(pass2_items[i][1]), reverse=True)
            with ProcessPoolExecutor(workers, initializer=worker_init, initargs=(mech, vitaldb_data.CACHE, resolved_anchor)) as ex:
                out2 = list(ex.map(_evaluate_anchored_only, [pass2_items[i] for i in order2], [1.0] * len(order2), chunksize=1))
            for r in out2:
                if r is None:
                    continue
                if r.get("_excluded"):
                    _tally_excl(r)
                else:
                    rows.append(r)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pair_hash = hashlib.sha256(
        json.dumps(sorted([str(r["cohort"]), int(r["caseid"])] for r in rows), separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    out_path = OUT_DIR / f"{name}.json"
    out_payload = sanitize_json({
        "mech": mech,
        "anchor_interval": resolved_anchor,
        "n_cases": len(rows),
        "caseids_sha256": pair_hash,
        "exclusions": {c: dict(sorted(m.items(), key=lambda kv: (-kv[1], kv[0]))) for c, m in exclusions.items()},
        "rows": rows,
    })
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(out_payload, allow_nan=False), encoding="utf-8")
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return rows


def _stop_end(r: dict[str, Any]) -> int:
    m, s, h = (np.asarray(r[k], dtype=float) for k in ("cuff_map", "cuff_sbp", "cuff_hr"))
    trig = np.flatnonzero((m < vr.STOP[0]) | (s < vr.STOP[1]) | (h < vr.STOP[2]))
    return int(trig[0]) + 1 if len(trig) else len(m)


def patient_bins(r: dict[str, Any], *, hr: bool = False) -> dict[int, float]:
    """Per-patient mean error by minute from intubation (MAP up to the stop rule, or 5-s ECG HR)."""
    if hr:
        t, e = np.asarray(r["hr_t"]), np.asarray(r["hr_pred"]) - np.asarray(r["hr_rec"])
    else:
        end = _stop_end(r)
        t, e = np.asarray(r["t"])[:end], (np.asarray(r["pred"]) - np.asarray(r["cuff_map"]))[:end]
    tau = t - r["intub_rel"]
    out = {}
    for k in ALL_BINS:
        m = (tau >= 60.0 * k - 30.0) & (tau < 60.0 * k + 30.0)
        if m.any():
            out[k] = float(e[m].mean())
    return out


def patient_windows(r: dict[str, Any]) -> dict[str, float]:
    end = _stop_end(r)
    t, e = np.asarray(r["t"])[:end], (np.asarray(r["pred"]) - np.asarray(r["cuff_map"]))[:end]
    return {name: float(e[(t >= lo) & (t < hi)].mean()) for name, lo, hi in vr.COURSE[:3] if ((t >= lo) & (t < hi)).any()}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(vals: list[float]) -> list[float]:
        a = np.asarray(vals)
        if len(a) < 2:
            return [float("nan"), 0]
        return [round(float(a.mean()), 2), round(float(1.96 * a.std(ddof=1) / np.sqrt(len(a))), 2), len(a)]

    out: dict[str, Any] = {}
    for label, sub in (("tiva", [r for r in rows if r["cohort"] == "tiva"]), ("sevo", [r for r in rows if r["cohort"] == "sevo"]),
                       ("sevo_bis", [r for r in rows if r["cohort"] == "sevo" and not r["anchored"]])):
        mb = [patient_bins(r) for r in sub]
        hb = [patient_bins(r, hr=True) for r in sub if not r["treated"]]
        wb = [patient_windows(r) for r in sub]
        out[label] = {
            "n": len(sub),
            "map_by_min_from_intubation": {k: agg([b[k] for b in mb if k in b]) for k in ALL_BINS},
            "hr_by_min_from_intubation_untreated": {k: agg([b[k] for b in hb if k in b]) for k in ALL_BINS},
            "windows": {w: agg([b[w] for b in wb if w in b]) for w, _, _ in vr.COURSE[:3]},
        }
    return out


def objective(rows: list[dict[str, Any]]) -> float:
    """Mean |MAP bias| plus half mean |HR bias| over minutes +1..+7 after intubation, summed over cohorts.

    Fails closed (raises ValueError) if either required cohort lacks adequate post-intubation
    observations or contains non-finite values.
    """
    total = 0.0
    for cohort in ("tiva", "sevo"):
        sub = [r for r in rows if r["cohort"] == cohort]
        mb = [patient_bins(r) for r in sub]
        hb = [patient_bins(r, hr=True) for r in sub if not r["treated"]]
        mp = [float(np.mean([b[k] for b in mb if k in b])) for k in POST_BINS if sum(k in b for b in mb) >= 10]
        hp = [float(np.mean([b[k] for b in hb if k in b])) for k in POST_BINS if sum(k in b for b in hb) >= 10]
        if not mp or not hp:
            raise ValueError(f"Insufficient post-intubation observations in cohort {cohort!r} (mp={len(mp)}, hp={len(hp)})")
        term = float(np.mean(np.abs(mp))) + 0.5 * float(np.mean(np.abs(hp)))
        if not math.isfinite(term):
            raise ValueError(f"Non-finite post-intubation objective component in cohort {cohort!r}")
        total += term
    return total


def patient_mae_objective(rows: list[dict[str, Any]]) -> float:
    """Secondary equal-patient-weighted MAE diagnostic over minutes +1..+7 after intubation.

    Computes each patient's MAE across their available +1..+7 minute bins first, then averages
    across patients (MAP MAE + 0.5 * untreated HR MAE, summed over TIVA and Sevo cohorts).
    """
    total = 0.0
    for cohort in ("tiva", "sevo"):
        sub = [r for r in rows if r["cohort"] == cohort]
        mb = [patient_bins(r) for r in sub]
        hb = [patient_bins(r, hr=True) for r in sub if not r["treated"]]
        pat_map_maes = [
            float(np.mean([abs(b[k]) for k in POST_BINS if k in b]))
            for b in mb
            if any(k in b for k in POST_BINS)
        ]
        pat_hr_maes = [
            float(np.mean([abs(b[k]) for k in POST_BINS if k in b]))
            for b in hb
            if any(k in b for k in POST_BINS)
        ]
        if len(pat_map_maes) < 10 or len(pat_hr_maes) < 10:
            raise ValueError(
                f"Insufficient patients for MAE objective in cohort {cohort!r} "
                f"(map_n={len(pat_map_maes)}, hr_n={len(pat_hr_maes)})"
            )
        term = float(np.mean(pat_map_maes)) + 0.5 * float(np.mean(pat_hr_maes))
        if not math.isfinite(term):
            raise ValueError(f"Non-finite patient MAE objective component in cohort {cohort!r}")
        total += term
    return total


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    """Centered/sliding window rolling median matching the calibration 30-s peak-HR operator."""
    if len(values) < window:
        return np.array([], dtype=float)
    from numpy.lib.stride_tricks import sliding_window_view
    return np.median(sliding_window_view(values, window), axis=1)


def stratified_hr_diagnostics(
    rows: list[dict[str, Any]],
    *,
    cohort: str = "tiva",
    common_ids: set[int] | None = None,
    counter_glitch_ids: set[int] | None = None,
) -> dict[str, Any]:
    """ETT-aligned post-intubation HR diagnostics stratified by sex, ART timing, and recovery group.

    Uses ``intub_rel`` (prestimulus onset) for the pre-intubation paired median error (matching
    calibration), retains ``ett_rel`` alignment for time-to-peak and recovery (+2..+7 min), uses
    a 30-s rolling median for peak HR (matching calibration), whitelists ``primus_set`` /
    ``primus_tv`` as confirmed timing sources, and reports the sex x ART timing cross-tabulation.
    """
    untreated = [r for r in rows if r.get("cohort") == cohort and not r.get("treated")]
    per_patient: list[dict[str, Any]] = []
    for r in untreated:
        hr_t = np.asarray(r.get("hr_t", []), dtype=float)
        hr_rec = np.asarray(r.get("hr_rec", []), dtype=float)
        hr_pred = np.asarray(r.get("hr_pred", []), dtype=float)
        if len(hr_t) < 6:
            continue
        intub_rel = float(r["intub_rel"])
        ett_rel = float(r.get("ett_rel", intub_rel))
        tau_ett = hr_t - ett_rel
        # Prestimulus baseline ends strictly before intub_rel (not ett_rel, which is 30 s later).
        pre_mask = (hr_t >= 60.0) & (hr_t < intub_rel)
        # Peak window around intubation: [-60 s, +300 s] relative to ETT onset (30-s rolling median = 6 samples at 5 s).
        peak_mask = (tau_ett >= -60.0) & (tau_ett <= 300.0)
        rec_mask = (tau_ett >= 120.0) & (tau_ett <= 420.0)
        if int(peak_mask.sum()) < 6:
            continue
        t_pk = tau_ett[peak_mask]
        obs_pk_s = hr_rec[peak_mask]
        mod_pk_s = hr_pred[peak_mask]
        k_win = 6
        obs_roll = _rolling_median(obs_pk_s, k_win)
        mod_roll = _rolling_median(mod_pk_s, k_win)
        t_roll = t_pk[k_win - 1 :] - 15.0
        idx_obs = int(np.argmax(obs_roll))
        idx_mod = int(np.argmax(mod_roll))
        obs_peak = float(obs_roll[idx_obs])
        mod_peak = float(mod_roll[idx_mod])
        obs_ttp = float(t_roll[idx_obs])
        mod_ttp = float(t_roll[idx_mod])
        if int(pre_mask.sum()) >= 6:
            pre_obs = float(np.median(hr_rec[pre_mask]))
            pre_mod = float(np.median(hr_pred[pre_mask]))
            # Paired median error (matching vitaldb_tiva / vitaldb_sevo calibration pre_intub_hr_error).
            pre_err = float(np.median(hr_pred[pre_mask] - hr_rec[pre_mask]))
            obs_inc = obs_peak - pre_obs
            mod_inc = mod_peak - pre_mod
            inc_err = mod_inc - obs_inc
        else:
            pre_err = obs_inc = mod_inc = inc_err = float("nan")
        rec_err = float(np.median(hr_pred[rec_mask] - hr_rec[rec_mask])) if int(rec_mask.sum()) >= 6 else float("nan")
        has_art = bool(r.get("has_art_mbp", False))
        sust_rel = r.get("art_mbp_first_sustained_rel")
        if not has_art:
            art_group = "no_art_track"
        elif sust_rel is None:
            art_group = "art_never_sustained_valid"
        elif float(sust_rel) < 600.0:
            art_group = "art_valid_before_10m"
        else:
            art_group = "art_valid_after_10m"
        cid = int(r["caseid"])
        if common_ids is not None:
            if cid in common_ids:
                rec_group = "common"
            elif counter_glitch_ids is not None and cid in counter_glitch_ids:
                rec_group = "counter_glitch"
            else:
                rec_group = "other_added"
        else:
            rec_group = "all"
        per_patient.append({
            "caseid": cid,
            "sex": str(r.get("sex") or "unknown"),
            "confirmed_ett": r.get("ett_source") in _MEASURED_ETT_SOURCES,
            "art_group": art_group,
            "recovery_group": rec_group,
            "pre_hr_err": pre_err,
            "obs_peak": obs_peak,
            "mod_peak": mod_peak,
            "peak_err": mod_peak - obs_peak,
            "obs_ttp_s": obs_ttp,
            "mod_ttp_s": mod_ttp,
            "obs_inc": obs_inc,
            "mod_inc": mod_inc,
            "inc_err": inc_err,
            "recovery_2_7m_err": rec_err,
        })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        def _mn(key: str) -> tuple[float | None, int]:
            vals = [x[key] for x in sub if np.isfinite(x[key])]
            return (round(float(np.mean(vals)), 2), len(vals)) if vals else (None, 0)
        pre_m, n_pre = _mn("pre_hr_err")
        obs_pk, n_pk = _mn("obs_peak")
        mod_pk, _ = _mn("mod_peak")
        pk_err, _ = _mn("peak_err")
        obs_ttp, _ = _mn("obs_ttp_s")
        mod_ttp, _ = _mn("mod_ttp_s")
        obs_inc, n_inc = _mn("obs_inc")
        mod_inc, _ = _mn("mod_inc")
        inc_err, _ = _mn("inc_err")
        rec_err, n_rec = _mn("recovery_2_7m_err")
        return {
            "n": len(sub),
            "n_pre_hr": n_pre,
            "n_peak": n_pk,
            "n_increment": n_inc,
            "n_recovery_2_7m": n_rec,
            "pre_hr_err_bpm": pre_m,
            "obs_peak_bpm": obs_pk,
            "mod_peak_bpm": mod_pk,
            "peak_err_bpm": pk_err,
            "obs_ttp_s": obs_ttp,
            "mod_ttp_s": mod_ttp,
            "obs_increment_bpm": obs_inc,
            "mod_increment_bpm": mod_inc,
            "increment_err_bpm": inc_err,
            "recovery_2_7m_err_bpm": rec_err,
        }

    confirmed = [x for x in per_patient if x["confirmed_ett"]]
    default_timed = [x for x in per_patient if not x["confirmed_ett"]]
    art_order = ("no_art_track", "art_valid_before_10m", "art_valid_after_10m", "art_never_sustained_valid")
    rec_order = ("common", "counter_glitch", "other_added")
    sexes = sorted({x["sex"] for x in per_patient})
    out: dict[str, Any] = {
        "cohort": cohort,
        "all_untreated": _agg(per_patient),
        "confirmed_ett_only": _agg(confirmed),
        "default_timed_only": _agg(default_timed),
        "by_sex": {sx: _agg([x for x in per_patient if x["sex"] == sx]) for sx in sexes},
        "by_art_timing": {
            ag: _agg([x for x in per_patient if x["art_group"] == ag])
            for ag in art_order
            if any(x["art_group"] == ag for x in per_patient)
        },
        "by_sex_x_art_timing": {
            f"{sx}_{ag}": _agg([x for x in per_patient if x["sex"] == sx and x["art_group"] == ag])
            for sx in sexes
            for ag in art_order
            if any(x["sex"] == sx and x["art_group"] == ag for x in per_patient)
        },
    }
    if common_ids is not None:
        out["by_recovery_group"] = {
            rg: _agg([x for x in per_patient if x["recovery_group"] == rg])
            for rg in rec_order
            if any(x["recovery_group"] == rg for x in per_patient)
        }
        out["by_sex_x_recovery"] = {
            f"{sx}_{rg}": _agg([x for x in per_patient if x["sex"] == sx and x["recovery_group"] == rg])
            for sx in sexes
            for rg in rec_order
            if any(x["sex"] == sx and x["recovery_group"] == rg for x in per_patient)
        }
        out["by_sex_x_art_timing_x_recovery"] = {
            f"{sx}_{ag}_{rg}": _agg([
                x for x in per_patient
                if x["sex"] == sx and x["art_group"] == ag and x["recovery_group"] == rg
            ])
            for sx in sexes
            for ag in art_order
            for rg in rec_order
            if any(x["sex"] == sx and x["art_group"] == ag and x["recovery_group"] == rg for x in per_patient)
        }
    return out


def cv(names: list[str], folds: int = 5) -> dict[str, Any]:
    if not names:
        raise ValueError("cv() requires at least one candidate name")
    runs = {n: json.loads((OUT_DIR / f"{n}.json").read_text()) for n in names}
    keyed: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for n, d in runs.items():
        kmap: dict[tuple[str, int], dict[str, Any]] = {}
        for r in d["rows"]:
            k = (str(r["cohort"]), int(r["caseid"]))
            if k in kmap:
                raise ValueError(f"Duplicate (cohort, caseid)={k} in candidate {n!r}")
            for pred_field in ("pred", "hr_pred"):
                arr = np.asarray(r[pred_field], dtype=float)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite prediction in {n!r} case {k} field {pred_field!r}")
            kmap[k] = r
        keyed[n] = kmap

    ref_name = names[0]
    ref_keys = set(keyed[ref_name].keys())
    ref_anchor = runs[ref_name].get("anchor_interval")
    for n in names[1:]:
        cand_keys = set(keyed[n].keys())
        if cand_keys != ref_keys:
            missing = sorted(ref_keys - cand_keys)[:5]
            extra = sorted(cand_keys - ref_keys)[:5]
            raise ValueError(
                f"CV cohort mismatch between {ref_name!r} (n={len(ref_keys)}) and {n!r} (n={len(cand_keys)}): "
                f"missing={missing}, extra={extra}"
            )
        if runs[n].get("anchor_interval") != ref_anchor:
            raise ValueError(
                f"CV anchor_interval mismatch between {ref_name!r} ({ref_anchor}) and {n!r} ({runs[n].get('anchor_interval')})"
            )
        for k in sorted(ref_keys):
            rr = keyed[ref_name][k]
            cr = keyed[n][k]
            for field in ("subjectid", "treated", "anchored", "intub_rel", "ett_rel", "t", "hr_t"):
                if rr.get(field) != cr.get(field):
                    raise ValueError(
                        f"CV observation/timing mismatch for {k} field {field!r} between {ref_name!r} and {n!r}"
                    )
            if _stop_end(rr) != _stop_end(cr):
                raise ValueError(f"CV stop-rule censoring mismatch for {k} between {ref_name!r} and {n!r}")
            for arr_field in ("cuff_map", "cuff_sbp", "cuff_hr", "hr_rec"):
                a_ref = np.asarray(rr[arr_field], dtype=float)
                a_cand = np.asarray(cr[arr_field], dtype=float)
                if not np.array_equal(a_ref, a_cand, equal_nan=True):
                    raise ValueError(
                        f"CV measured array mismatch for {k} field {arr_field!r} between {ref_name!r} and {n!r}"
                    )

    common = sorted(ref_keys)
    ref = [keyed[ref_name][k] for k in common]
    splits = kfold_splits(ref, n_folds=folds, seed=20261024, group_key=lambda r: r["subjectid"], strata=lambda r: (r["cohort"], r["treated"]))
    choices: list[str] = []
    oof_sel: list[dict[str, Any]] = []
    for fold_idx, (tr, va) in enumerate(splits):
        scores: dict[str, float] = {}
        for n in names:
            sc = objective([keyed[n][common[i]] for i in tr])
            if not math.isfinite(sc):
                raise ValueError(f"Non-finite training fold {fold_idx} objective for candidate {n!r}")
            scores[n] = sc
        best = min(scores, key=scores.__getitem__)
        choices.append(best)
        oof_sel += [keyed[best][common[i]] for i in va]
    pair_hash = hashlib.sha256(
        json.dumps([[c, cid] for c, cid in common], separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "n_cases": len(common),
        "caseids_sha256": pair_hash,
        "anchor_interval": ref_anchor,
        "fold_choices": choices,
        "full_objective": {n: round(objective([keyed[n][k] for k in common]), 3) for n in names},
        "full_patient_mae_objective": {n: round(patient_mae_objective([keyed[n][k] for k in common]), 3) for n in names},
        "oof_selected_objective": round(objective(oof_sel), 3),
        "oof_selected_patient_mae_objective": round(patient_mae_objective(oof_sel), 3),
        "oof_selected_summary": summarize(oof_sel),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--mech", default="{}")
    r.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    r.add_argument("--anchor-interval", type=float, default=None, help="Override median propofol-to-ventilator interval (default: auto from BIS-timed Sevo cases).")
    r.add_argument("--cohorts", nargs="+", choices=("tiva", "sevo"), default=["tiva", "sevo"])
    r.add_argument("--retained-ids", type=Path, default=None, help="Optional existing fit JSON to replay only its retained (cohort, caseid) pairs.")
    c = sub.add_parser("cv")
    c.add_argument("--names", nargs="+", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--name", required=True)
    s.add_argument("--hr-diag", action="store_true", help="Include ETT-aligned stratified HR diagnostics.")
    s.add_argument("--recovery-manifest", type=Path, default=None, help="Optional JSON with {'common_ids': [...], 'counter_glitch_ids': [...]} for recovery-group stratification.")
    s.add_argument("--orig-tiva-json", type=Path, default=None, help="Optional historical vitaldb_tiva.json to derive common_ids automatically.")
    args = ap.parse_args()
    if args.cmd == "run":
        rows = run(args.name, json.loads(args.mech), args.workers, args.anchor_interval, tuple(args.cohorts), args.retained_ids)
        if len(args.cohorts) < 2:
            print(json.dumps(sanitize_json({"n": len(rows)}), allow_nan=False))
            return
        print(
            json.dumps(
                sanitize_json({
                    "n": len(rows),
                    "objective": round(objective(rows), 3),
                    "patient_mae_objective": round(patient_mae_objective(rows), 3),
                    **summarize(rows),
                }),
                indent=1,
                allow_nan=False,
            )
        )
    elif args.cmd == "summary":
        raw_doc = json.loads((OUT_DIR / f"{args.name}.json").read_text())
        rows = raw_doc["rows"]
        out: dict[str, Any] = {
            "n": len(rows),
            "anchor_interval": raw_doc.get("anchor_interval"),
            "objective": round(objective(rows), 3),
            "patient_mae_objective": round(patient_mae_objective(rows), 3),
            **summarize(rows),
        }
        if raw_doc.get("exclusions"):
            out["exclusions"] = raw_doc["exclusions"]
        if args.hr_diag:
            common_ids: set[int] | None = None
            cg_ids: set[int] | None = None
            if args.recovery_manifest is not None:
                rm = json.loads(args.recovery_manifest.read_text(encoding="utf-8"))
                common_ids = {int(c) for c in rm.get("common_ids", [])}
                cg_ids = {int(c) for c in rm.get("counter_glitch_ids", [])} if "counter_glitch_ids" in rm else None
            elif args.orig_tiva_json is not None:
                orig_tiva = json.loads(args.orig_tiva_json.read_text(encoding="utf-8"))
                common_ids = {int(r["caseid"]) for r in orig_tiva.get("rows", [])}
            out["hr_diagnostics"] = {
                "tiva": stratified_hr_diagnostics(rows, cohort="tiva", common_ids=common_ids, counter_glitch_ids=cg_ids),
                "sevo": stratified_hr_diagnostics(rows, cohort="sevo"),
            }
        print(json.dumps(sanitize_json(out), indent=1, allow_nan=False))
    else:
        print(json.dumps(sanitize_json(cv(args.names)), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
