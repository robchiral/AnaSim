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
import json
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
from validation.vitaldb import vitaldb_data  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    DEFAULT_WORKERS,
    domain_cases,
    held,
    kfold_splits,
    numeric_track,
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
_ORIG_DROP, _ORIG_LAT = vs.bis_drop_time, vs.bis_latency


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


def _resampled_track(tid: str, *, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """`minute_hold::tid` or `minute_interp::tid`: the value at each whole minute, held or interpolated on a 5-s grid."""
    mode, real = tid.split("::", 1)
    t, v = numeric_track(real, cache=cache)
    minutes = np.arange(np.ceil(t[0] / 60.0) * 60.0, t[-1], 60.0)
    at_min = held((t, v), minutes, 30.0)
    ok = np.isfinite(at_min)
    minutes, at_min = minutes[ok], at_min[ok]
    grid = np.arange(minutes[0], minutes[-1], 5.0)
    vals = held((minutes, at_min), grid, 65.0) if mode == "minute_hold" else np.interp(grid, minutes, at_min)
    return grid, vals


def _track_loader(tid: str, *, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    return _resampled_track(tid, cache=cache) if "::" in tid else numeric_track(tid, cache=cache)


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


INSPIRED_MODE: str | None = None
RESP_FIELDS = ("mv", "va", "rr", "vt", "etco2", "etco2_signal_valid")
_ORIG_STEP = vr.step_headless


def _recording_step(engine: SimulationEngine, dt: float) -> bool:
    """Advance the engine and keep its ventilation and CO2 state (``record_resp`` mechanisms only)."""
    advanced = _ORIG_STEP(engine, dt)
    _CAP.setdefault("resp", []).append((engine.state.time, *(float(getattr(engine.state, f)) for f in RESP_FIELDS)))
    return advanced


VENT_MECH: dict[str, Any] = {}
_ORIG_VENT_PROFILE = vr.induction_ventilation_profile


def _vent_profile(tracks: dict[str, str], onset: float, incision: float, **kwargs: Any) -> dict[str, Any]:
    """Pre-intubation ventilation variants: earlier assisted mask breaths (``bag_early_s`` after propofol)
    and bagging through laryngoscopy until ventilator onset (``no_pause``)."""
    prof = _ORIG_VENT_PROFILE(tracks, onset, incision, **kwargs)
    early = VENT_MECH.get("bag_early_s")
    if early is not None and prof["ett_s"] > onset + early:
        prof["bag_s"] = min(prof["bag_s"] if prof["bag_s"] is not None else np.inf, onset + early)
    if VENT_MECH.get("no_pause"):
        prof["bag_stop_s"] = prof["ett_s"]
    return prof


def worker_init(mech: dict[str, Any], cache: Path, anchor_interval: float) -> None:
    global ANCHOR_INTERVAL_S, INSPIRED_MODE, VENT_MECH
    ANCHOR_INTERVAL_S = anchor_interval
    INSPIRED_MODE = mech.get("inspired")
    VENT_MECH = mech.get("vent", {})
    if VENT_MECH:
        vs.induction_ventilation_profile = vt.induction_ventilation_profile = _vent_profile
    vs.numeric_track = _track_loader
    vr.hemo_worker_init(mech.get("hemo", {}), cache, True)
    # An empty mechanism ({}) builds the unstretched literature pulse (stim_intubation_pulse)
    # as the screening baseline.
    disturbances.PROFILE_SPECS["stim_intubation_mod"] = build_pulse(**mech.get("pulse", {}))
    SimulationEngine.start_disturbance = _start_disturbance  # type: ignore[method-assign]
    if mech.get("record_resp"):
        vr.step_headless = _recording_step
    vt.run_hemodynamic_replay = vs.run_hemodynamic_replay = _cap_replay
    vt.score_cuff_summary = vs.score_cuff_summary = _cap_score


def _vent_anchor(tracks: dict[str, str], load: Any) -> float | None:
    """Primus ventilator switch-on near the first inspired sevoflurane (seconds from case start)."""
    sevo_t, sevo_v = load(tracks["Primus/INSP_SEVO"].split("::")[-1])
    pos = sevo_t[sevo_v > 0.5]
    if not len(pos):
        return None
    lo = float(pos[0]) - 400.0
    cands = [
        vr._first_vent_set_onset(load(tracks[name]) if name in tracks else None, lo, float(pos[0]) + 600.0, thr)
        for name, thr in (("Primus/SET_TV_L", 0.2), ("Primus/SET_INTER_PEEP", 0.0))
    ]
    valid_cands = [c for c in cands if c is not None]
    return min(valid_cands) if valid_cands else None


def _record(cohort: str, res: dict[str, Any], tracks: dict[str, str], load: Any, anchored: bool) -> dict[str, Any]:
    onset, grid, pred = _CAP["onset"], _CAP["grid"], _CAP["pred"]
    times = np.asarray(_CAP["times"])
    vent = _CAP["vent"]
    incision = float(_CAP["incision"])
    sample = np.arange(onset - 60.0, min(incision, onset + 900.0), 5.0)
    hr_rec = held(load(tracks["Solar8000/HR"]), sample, 30.0)
    ok = np.isfinite(hr_rec) & (hr_rec > 30) & (hr_rec < 160)
    rec = {
        "cohort": cohort,
        "anchored": anchored,
        "caseid": res["caseid"],
        "subjectid": res["subjectid"],
        "treated": res["treated"],
        "age": res["age"],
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
        sevo_t, sevo_v = load(tracks["Primus/INSP_SEVO"].split("::")[-1])
        rec["first_sevo_rel"] = float(sevo_t[sevo_v > 0.5][0] - onset)
        if "Primus/EXP_SEVO" in tracks:
            et = held(load(tracks["Primus/EXP_SEVO"]), sample, 30.0)
            ok_et = np.isfinite(et) & (et >= 0) & (et < 8)
            rec["et_t"] = np.round(sample[ok_et] - onset, 1).tolist()
            rec["et_rec"] = np.round(et[ok_et], 3).tolist()
            rec["et_pred"] = np.round(np.interp(sample[ok_et], grid, pred[:, 2]), 3).tolist()
        if "resp" in _CAP:
            resp = np.asarray(_CAP["resp"])
            rec["resp_t"] = np.round(sample - onset, 1).tolist()
            for j, field in enumerate(RESP_FIELDS, start=1):
                rec[f"model_{field}"] = np.round(np.interp(sample, resp[:, 0] + grid[0], resp[:, j]), 3).tolist()
            for name in ("ETCO2", "MV", "TV", "RR_CO2", "INSP_SEVO", "EXP_SEVO"):
                vals = held(load(tracks[f"Primus/{name}"].split("::")[-1]), sample, 30.0)
                rec[f"rec_{name}"] = [None if not np.isfinite(v) else round(float(v), 3) for v in vals]
    return rec


def evaluate(item: tuple[str, tuple[dict[str, str], dict[str, str]]], dt: float) -> dict[str, Any] | None:
    cohort, (case, tracks) = item
    mod = vt if cohort == "tiva" else vs
    if cohort == "sevo" and INSPIRED_MODE:
        tracks = {**tracks, "Primus/INSP_SEVO": f"{INSPIRED_MODE}::{tracks['Primus/INSP_SEVO']}"}
    load = functools.cache(numeric_track)
    _CAP.clear()
    res = mod.evaluate((case, tracks), dt) if (cohort == "tiva" or "BIS/BIS" in tracks) else {"exclusion": "no valid BIS"}
    anchored = False
    if cohort == "sevo" and res.get("exclusion") in ("no BIS fall from awake values", "no valid BIS"):
        anchor = _vent_anchor(tracks, load)
        if anchor is None:
            return None
        vs.bis_drop_time = lambda *_a, **_k: anchor - ANCHOR_INTERVAL_S
        vs.bis_latency = lambda *_a, **_k: vs.BIS_LAG_S
        try:
            _CAP.clear()
            res = vs.evaluate((case, tracks), dt)
        finally:
            vs.bis_drop_time, vs.bis_latency = _ORIG_DROP, _ORIG_LAT
        anchored = True
    if "exclusion" in res or "times" not in _CAP:
        return None
    return _record(cohort, res, tracks, load, anchored)


def _pool(cohorts: tuple[str, ...] = ("tiva", "sevo")) -> list[tuple[str, tuple[dict[str, str], dict[str, str]]]]:
    tiva = [("tiva", ct) for ct in domain_cases(vt.REQUIRED, open_supine_only=False) if vt.eligible(*ct)] if "tiva" in cohorts else []
    sevo = [("sevo", ct) for ct in domain_cases(SEVO_REQUIRED_NO_BIS, open_supine_only=False) if vs.eligible(*ct)] if "sevo" in cohorts else []
    return tiva + sevo


def _load_retained_pairs(retained_path: Path) -> set[tuple[str, int]]:
    raw = json.loads(retained_path.read_text(encoding="utf-8"))
    rows = raw["rows"] if isinstance(raw, dict) and "rows" in raw else raw
    return {(str(r["cohort"]), int(r["caseid"])) for r in rows}


def run(
    name: str,
    mech: dict[str, Any],
    workers: int,
    anchor_interval: float,
    cohorts: tuple[str, ...] = ("tiva", "sevo"),
    retained_ids: Path | None = None,
) -> list[dict[str, Any]]:
    pool = _pool(cohorts)
    if retained_ids is not None:
        keep = _load_retained_pairs(retained_ids)
        pool = [item for item in pool if (item[0], int(item[1][0]["caseid"])) in keep]
    order = sorted(range(len(pool)), key=lambda i: vr._case_duration_key(pool[i][1]), reverse=True)
    with ProcessPoolExecutor(workers, initializer=worker_init, initargs=(mech, vitaldb_data.CACHE, anchor_interval)) as ex:
        out = list(ex.map(evaluate, [pool[i] for i in order], [1.0] * len(order), chunksize=1))
    rows = [r for r in out if r is not None]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(json.dumps({"mech": mech, "anchor_interval": anchor_interval, "rows": rows}))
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
    """Mean |MAP bias| plus half mean |HR bias| over minutes +1..+7 after intubation, summed over cohorts."""
    total = 0.0
    for cohort in ("tiva", "sevo"):
        sub = [r for r in rows if r["cohort"] == cohort]
        mb = [patient_bins(r) for r in sub]
        hb = [patient_bins(r, hr=True) for r in sub if not r["treated"]]
        mp = [np.mean([b[k] for b in mb if k in b]) for k in POST_BINS if sum(k in b for b in mb) >= 10]
        hp = [np.mean([b[k] for b in hb if k in b]) for k in POST_BINS if sum(k in b for b in hb) >= 10]
        total += float(np.mean(np.abs(mp))) + 0.5 * float(np.mean(np.abs(hp)))
    return total


def cv(names: list[str], folds: int = 5) -> dict[str, Any]:
    runs = {n: json.loads((OUT_DIR / f"{n}.json").read_text()) for n in names}
    keyed = {n: {(r["cohort"], r["caseid"]): r for r in d["rows"]} for n, d in runs.items()}
    common = sorted(set.intersection(*(set(k) for k in keyed.values())))
    ref = [keyed[names[0]][k] for k in common]
    splits = kfold_splits(ref, n_folds=folds, seed=20261024, group_key=lambda r: r["subjectid"], strata=lambda r: (r["cohort"], r["treated"]))
    choices: list[str] = []
    oof_sel: list[dict[str, Any]] = []
    for tr, va in splits:
        scores = {n: objective([keyed[n][common[i]] for i in tr]) for n in names}
        best = min(scores, key=scores.__getitem__)
        choices.append(best)
        oof_sel += [keyed[best][common[i]] for i in va]
    return {
        "n_cases": len(common),
        "fold_choices": choices,
        "full_objective": {n: round(objective([keyed[n][k] for k in common]), 3) for n in names},
        "oof_selected_objective": round(objective(oof_sel), 3),
        "oof_selected_summary": summarize(oof_sel),
    }


def et_summary(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """End-tidal sevoflurane error (model minus Primus, % atm) by minute after propofol, propofol-sevoflurane cases."""
    sub = [r for r in rows if r["cohort"] == "sevo" and r.get("et_t")]
    out = {}
    for k in range(1, 11):
        err, rec = [], []
        for r in sub:
            t = np.asarray(r["et_t"])
            m = (t >= 60.0 * k - 30.0) & (t < 60.0 * k + 30.0)
            if m.any():
                err.append(float((np.asarray(r["et_pred"])[m] - np.asarray(r["et_rec"])[m]).mean()))
                rec.append(float(np.asarray(r["et_rec"])[m].mean()))
        a = np.asarray(err)
        out[k] = {"n": len(a), "bias": round(float(a.mean()), 3), "mae": round(float(np.abs(a).mean()), 3), "rec_mean": round(float(np.mean(rec)), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--mech", default="{}")
    r.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    r.add_argument("--anchor-interval", type=float, default=ANCHOR_INTERVAL_S)
    r.add_argument("--cohorts", nargs="+", choices=("tiva", "sevo"), default=["tiva", "sevo"])
    r.add_argument("--retained-ids", type=Path, default=None, help="Optional existing fit JSON to replay only its retained (cohort, caseid) pairs.")
    c = sub.add_parser("cv")
    c.add_argument("--names", nargs="+", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--name", required=True)
    e = sub.add_parser("et")
    e.add_argument("--names", nargs="+", required=True)
    args = ap.parse_args()
    if args.cmd == "et":
        for n in args.names:
            print(n, json.dumps(et_summary(json.loads((OUT_DIR / f"{n}.json").read_text())["rows"])))
        return
    if args.cmd == "run":
        rows = run(args.name, json.loads(args.mech), args.workers, args.anchor_interval, tuple(args.cohorts), args.retained_ids)
        if len(args.cohorts) < 2:
            print(json.dumps({"n": len(rows)}))
            return
        print(json.dumps({"n": len(rows), "objective": round(objective(rows), 3), **summarize(rows)}, indent=1))
    elif args.cmd == "summary":
        rows = json.loads((OUT_DIR / f"{args.name}.json").read_text())["rows"]
        print(json.dumps({"n": len(rows), "objective": round(objective(rows), 3), **summarize(rows)}, indent=1))
    else:
        print(json.dumps(cv(args.names), indent=1))


if __name__ == "__main__":
    main()
