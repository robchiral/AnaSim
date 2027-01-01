"""Validate cardiac output, stroke volume, and SVR against VitalDB EV1000 and Vigileo tracks.

Covers all eligible unique-subject oral single-lumen general anesthetics inside AnaSim's
adult domain (ASA 1-3, normotensive and hypertensive, without vasoactive infusions or
transfusion, EBL <= 500 mL) that record continuous pulse-contour CO and SV (EV1000 or
Vigileo) under TIVA or sevoflurane maintenance. Because EV1000/Vigileo is uncalibrated
pulse-contour monitoring placed after induction in almost all cases, the primary checks
compare paired pre-incision to surgery relative changes in CO, SV, MAP, HR, and SVR
across surgical approach/position strata, alongside absolute steady-state medians.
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

from validation.stats import write_json_atomic  # noqa: E402
from validation.vitaldb import vitaldb_data  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    DEFAULT_WORKERS,
    Excluded,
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
    treated,
)

INTUBATION_TIVA_S = 240.0
INTUBATION_SEVO_S = 210.0


def _co_sv_tracks(tracks: dict[str, str]) -> tuple[str, str, str | None] | None:
    if "EV1000/CO" in tracks and "EV1000/SV" in tracks:
        return "EV1000/CO", "EV1000/SV", ("EV1000/SVR" if "EV1000/SVR" in tracks else None)
    if "Vigileo/CO" in tracks and "Vigileo/SV" in tracks:
        return "Vigileo/CO", "Vigileo/SV", None
    return None


def eligible(case: dict[str, str], tracks: dict[str, str]) -> bool:
    if _co_sv_tracks(tracks) is None:
        return False
    if "Solar8000/HR" not in tracks or "Solar8000/NIBP_MBP" not in tracks:
        return False
    if not is_base_hemo_case(case, tracks):
        return False
    return is_tiva_anesthetic(case, tracks) or is_sevo_anesthetic(case, tracks)


def _window_co_medians(
    tracks: dict[str, str],
    co_name: str,
    sv_name: str,
    svr_name: str | None,
    grid: np.ndarray,
    predicted: np.ndarray,
    t0: float,
    t1: float,
    *,
    load: Any,
    min_seconds: float = 180.0,
) -> dict[str, dict[str, float]] | None:
    if t1 - t0 < min_seconds:
        return None
    sample = np.arange(t0, t1, SAMPLE_SECONDS)
    if len(sample) < int(min_seconds / SAMPLE_SECONDS):
        return None
    obs_hr = held(load(tracks["Solar8000/HR"]), sample, 30.0)
    obs_co = held(load(tracks[co_name]), sample, 30.0)
    obs_sv = held(load(tracks[sv_name]), sample, 30.0)
    base_valid = (
        np.isfinite(obs_hr) & (obs_hr > 30) & (obs_hr < 160)
        & np.isfinite(obs_co) & (obs_co > 1.2) & (obs_co < 15.0)
        & np.isfinite(obs_sv) & (obs_sv > 15.0) & (obs_sv < 180.0)
    )
    obs_map: np.ndarray | None = None
    valid: np.ndarray | None = None
    if "Solar8000/ART_MBP" in tracks:
        try:
            art_map = held(load(tracks["Solar8000/ART_MBP"]), sample, 30.0)
            art_valid = base_valid & np.isfinite(art_map) & (art_map > 30) & (art_map < 160)
            if "Solar8000/ART_SBP" in tracks and "Solar8000/ART_DBP" in tracks:
                try:
                    art_sbp = held(load(tracks["Solar8000/ART_SBP"]), sample, 30.0)
                    art_dbp = held(load(tracks["Solar8000/ART_DBP"]), sample, 30.0)
                    has_pp = np.isfinite(art_sbp) & np.isfinite(art_dbp)
                    art_valid &= (~has_pp) | ((art_sbp - art_dbp) >= 12.0)
                except Excluded:
                    pass
            if art_valid.sum() * SAMPLE_SECONDS >= min_seconds:
                obs_map = art_map
                valid = art_valid
        except Excluded:
            pass
    if obs_map is None or valid is None:
        try:
            nibp_map = held(load(tracks["Solar8000/NIBP_MBP"]), sample, 30.0)
        except Excluded:
            return None
        nibp_valid = base_valid & np.isfinite(nibp_map) & (nibp_map > 30) & (nibp_map < 160)
        if nibp_valid.sum() * SAMPLE_SECONDS < min_seconds:
            return None
        obs_map = nibp_map
        valid = nibp_valid
    ts = sample[valid]
    # Derived MAP/CO (Wood units) avoids missing CVP offsets on Vigileo tracks.
    obs_svr_w = obs_map[valid] / obs_co[valid]
    mod_map = np.interp(ts, grid, predicted[:, 0])
    mod_hr = np.interp(ts, grid, predicted[:, 1])
    mod_co = np.interp(ts, grid, predicted[:, 3])
    mod_sv = np.interp(ts, grid, predicted[:, 4])
    mod_svr_w = mod_map / np.maximum(mod_co, 0.2)
    out: dict[str, dict[str, float]] = {
        "map": {"observed": float(np.median(obs_map[valid])), "predicted": float(np.median(mod_map))},
        "hr": {"observed": float(np.median(obs_hr[valid])), "predicted": float(np.median(mod_hr))},
        "co": {"observed": float(np.median(obs_co[valid])), "predicted": float(np.median(mod_co))},
        "sv": {"observed": float(np.median(obs_sv[valid])), "predicted": float(np.median(mod_sv))},
        "svr_wood": {"observed": float(np.median(obs_svr_w)), "predicted": float(np.median(mod_svr_w))},
    }
    if svr_name is not None:
        try:
            obs_svr_dyn = held(load(tracks[svr_name]), ts, 30.0)
        except Excluded:
            obs_svr_dyn = None
        if obs_svr_dyn is not None:
            v_svr = np.isfinite(obs_svr_dyn) & (obs_svr_dyn > 250) & (obs_svr_dyn < 4000)
            if v_svr.sum() * SAMPLE_SECONDS >= min_seconds:
                ts_svr = ts[v_svr]
                m_map = np.interp(ts_svr, grid, predicted[:, 0])
                m_co = np.interp(ts_svr, grid, predicted[:, 3])
                m_rap = np.interp(ts_svr, grid, predicted[:, 7])
                mod_svr_dyn = (m_map - m_rap) / np.maximum(m_co, 0.2) * 80.0
                out["ev1000_svr_dyn"] = {
                    "observed": float(np.median(obs_svr_dyn[v_svr])),
                    "predicted": float(np.median(mod_svr_dyn)),
                }
    return out


def evaluate(candidate: tuple[dict[str, str], dict[str, str]], dt: float) -> dict[str, Any]:
    case, tracks = candidate
    co_tracks = _co_sv_tracks(tracks)
    assert co_tracks is not None
    co_name, sv_name, svr_name = co_tracks
    is_tiva = "Orchestra/PPF20_RATE" in tracks
    row: dict[str, Any] = dict(
        caseid=int(case["caseid"]),
        subjectid=int(case["subjectid"]),
        modality="TIVA" if is_tiva else "Sevoflurane",
        device="EV1000" if co_name.startswith("EV1000") else "Vigileo",
        treated=treated(case),
        procedure=procedure(case),
        asa=case["asa"],
        hypertensive=case["preop_htn"] == "1",
    )
    load = functools.cache(numeric_track)
    try:
        opstart, opend = float(case["opstart"]), float(case["opend"])
        if opend - (opstart + 900.0) < 600.0:
            raise Excluded("short surgery window")
        setup = prepare_anesthetic_replay(
            case, tracks, is_tiva=is_tiva, dt=dt, load=load,
            intubation_tiva_s=INTUBATION_TIVA_S,
            intubation_sevo_s=INTUBATION_SEVO_S,
            min_post_opstart_s=600.0,
            require_post_opstart_offset_s=900.0,
        )
        patient = setup["patient"]
        grid = setup["grid"]
        onset = setup["onset"]
        full_end = setup["full_end"]
        vent_prof = setup["vent_prof"]
        row["ett_source"] = vent_prof["ett_source"]
        row["vent_tracks_used"] = vent_prof["vent_tracks_used"]
        predicted = run_hemodynamic_replay(
            case, patient, grid, onset=onset, events=setup["events"],
            propofol_mg_s=setup["propofol_mg_s"], remi_ug_s=setup["remi_ug_s"],
            inspired_sevo=setup["inspired"], extra_outputs=True, include_rap=True,
            vent_schedule=vent_prof,
        )
        pre_inc = _window_co_medians(
            tracks, co_name, sv_name, svr_name, grid, predicted,
            max(onset + 300.0, opstart - 600.0), opstart, load=load, min_seconds=120.0,
        )
        surgery = _window_co_medians(
            tracks, co_name, sv_name, svr_name, grid, predicted,
            opstart + 900.0, full_end, load=load, min_seconds=300.0,
        )
        if surgery is None:
            raise Excluded("insufficient valid surgery CO/SV readings")
    except Excluded as error:
        return {**row, "exclusion": str(error)}

    return {
        **row,
        "age": float(patient.age),
        "bmi": round(float(patient.bmi), 2),
        "bsa": round(float(patient.bsa), 3),
        "before_incision": pre_inc,
        "surgery": surgery,
    }


def _pct(new: float, old: float) -> float:
    return 100.0 * (new / old - 1.0)


def report(data: dict[str, Any], settings: dict[str, Any]) -> str:
    rng = np.random.default_rng(settings["seed"])
    rows = data["rows"]
    untreated = [r for r in rows if not r["treated"]]
    paired = [r for r in untreated if r.get("before_incision") and r.get("surgery")]
    lines = report_header("VitalDB cardiac output, stroke volume, and SVR", settings) + [
        "EV1000 and Vigileo continuous CO and SV replays in ASA 1-3 cases without vasoactive infusions, transfusion, or EBL over 500 mL. Because pulse contour CO is uncalibrated, the primary endpoint is the mean paired pre-incision to surgery percentage change at least 15 min after incision; derived SVR uses MAP / CO in Wood units. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.",
        "",
        f"Eligible candidates: {data['eligible']}. Retained: {len(rows)} "
        f"(TIVA: {sum(r['modality'] == 'TIVA' for r in rows)}, "
        f"Sevoflurane: {sum(r['modality'] == 'Sevoflurane' for r in rows)}; "
        f"without vasoactive drugs: {len(untreated)}, paired pre-incision and surgery: {len(paired)}).", "",
    ]

    if paired:
        lines += [
            "## Pre-incision to surgery mean relative changes (without vasoactive drugs, paired)", "",
            "| Subgroup | n | dMAP meas / pred (%) | dHR meas / pred (%) | dCO meas / pred (%) | dSV meas / pred (%) | d(MAP/CO) meas / pred (%) |",
            "|---|---:|---|---|---|---|---|",
        ]
        groups = [
            ("All paired without vasoactive drugs", paired),
            ("TIVA, all", [r for r in paired if r["modality"] == "TIVA"]),
            ("TIVA, Open supine", [r for r in paired if r["modality"] == "TIVA" and r["procedure"] == "Open, supine"]),
            ("TIVA, Laparoscopic/robotic supine", [r for r in paired if r["modality"] == "TIVA" and r["procedure"] == "Laparoscopic or robotic, supine"]),
            ("TIVA, Other positions", [r for r in paired if r["modality"] == "TIVA" and r["procedure"] == "Other positions"]),
            ("Sevoflurane, all", [r for r in paired if r["modality"] == "Sevoflurane"]),
        ]
        for label, g in groups:
            if len(g) < 3:
                continue
            cells = []
            for key in ("map", "hr", "co", "sv", "svr_wood"):
                rec = [_pct(r["surgery"][key]["observed"], r["before_incision"][key]["observed"]) for r in g]
                mod = [_pct(r["surgery"][key]["predicted"], r["before_incision"][key]["predicted"]) for r in g]
                cells.append(f"{np.mean(rec):+.1f}% / {np.mean(mod):+.1f}%")
            lines.append(f"| {label} | {len(g)} | " + " | ".join(cells) + " |")

        open_tiva = [r for r in paired if r["modality"] == "TIVA" and r["procedure"] == "Open, supine"]
        if len(open_tiva) >= 5:
            lines += [""]
            for key, unit_label in (("map", "MAP"), ("co", "CO"), ("sv", "SV"), ("svr_wood", "MAP/CO")):
                err = [
                    _pct(r["surgery"][key]["predicted"], r["before_incision"][key]["predicted"])
                    - _pct(r["surgery"][key]["observed"], r["before_incision"][key]["observed"])
                    for r in open_tiva
                ]
                lines.append(
                    f"Open supine TIVA {unit_label} % change error (predicted minus measured): {mean_ci(err, rng)} percentage points."
                )

    if untreated:
        lines += [
            "",
            "## Steady-state surgery medians (without vasoactive drugs; uncalibrated pulse contour values)", "",
            "| Subgroup | n | CO meas / pred (L/min) | SV meas / pred (mL) | MAP/CO meas / pred (Wood) | MAP err (mmHg) |",
            "|---|---:|---|---|---|---|",
        ]
        for label, g in [
            ("All without vasoactive drugs", untreated),
            ("TIVA, Open supine", [r for r in untreated if r["modality"] == "TIVA" and r["procedure"] == "Open, supine"]),
            ("TIVA, Laparoscopic/robotic supine", [r for r in untreated if r["modality"] == "TIVA" and r["procedure"] == "Laparoscopic or robotic, supine"]),
            ("TIVA, Other positions", [r for r in untreated if r["modality"] == "TIVA" and r["procedure"] == "Other positions"]),
            ("Sevoflurane, all", [r for r in untreated if r["modality"] == "Sevoflurane"]),
        ]:
            if len(g) < 3:
                continue
            co_r = np.median([r["surgery"]["co"]["observed"] for r in g])
            co_m = np.median([r["surgery"]["co"]["predicted"] for r in g])
            sv_r = np.median([r["surgery"]["sv"]["observed"] for r in g])
            sv_m = np.median([r["surgery"]["sv"]["predicted"] for r in g])
            svr_r = np.median([r["surgery"]["svr_wood"]["observed"] for r in g])
            svr_m = np.median([r["surgery"]["svr_wood"]["predicted"] for r in g])
            map_err = [r["surgery"]["map"]["predicted"] - r["surgery"]["map"]["observed"] for r in g]
            lines.append(
                f"| {label} | {len(g)} | {co_r:.2f} / {co_m:.2f} | {sv_r:.0f} / {sv_m:.0f} | "
                f"{svr_r:.1f} / {svr_m:.1f} | {mean_ci(map_err, rng, include_n=False)} |"
            )

    ev_svr = [r for r in untreated if "ev1000_svr_dyn" in r["surgery"]]
    if ev_svr:
        rec_svr = [r["surgery"]["ev1000_svr_dyn"]["observed"] for r in ev_svr]
        mod_svr = [r["surgery"]["ev1000_svr_dyn"]["predicted"] for r in ev_svr]
        lines += [
            "",
            f"EV1000 direct SVR during surgery (without vasoactive drugs, n={len(ev_svr)}, predicted as (MAP - RAP)/CO * 80): median measured "
            f"{np.median(rec_svr):.0f} vs predicted {np.median(mod_svr):.0f} dyn*s/cm^5.",
        ]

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

    pool = domain_cases([], open_supine_only=False, eligible_fn=eligible, cache=args.cache)
    results = run_hemo_pool(evaluate, pool, args.dt, args.workers, override, args.cache)
    rows = [r for r in results if "exclusion" not in r]
    exclusions = [r for r in results if "exclusion" in r]
    data = dict(eligible=len(pool), rows=rows, exclusions=exclusions)
    settings = dict(generated=datetime.now(UTC).date().isoformat(), dt=args.dt, seed=args.seed, override=override)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / "vitaldb_co"
    write_json_atomic(stem.with_suffix(".json"), dict(settings=settings, **data))
    stem.with_suffix(".md").write_text(report(data, settings))
    print(f"Report: {stem.with_suffix('.md')} (retained {len(rows)}/{len(pool)}, excl {dict(Counter(r['exclusion'] for r in exclusions))})", flush=True)


if __name__ == "__main__":
    main()
