"""Replay propofol-remifentanil TIVA through the AnaSim engine; compare MAP and HR from induction through surgery.

Covers all eligible unique-subject oral single-lumen general anesthetics inside
AnaSim's supported domain (ASA 1-3, normotensive and hypertensive, all surgical
departments without vasoactive infusions or transfusion), passing recorded preop
hemoglobin and creatinine clearance into ``Patient``. Reports both full-cohort
and legacy-core breakdowns, plus optional k-fold cross-validated override sweeps.
Only deidentified case summaries are saved in Git.
"""

from __future__ import annotations

import functools
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.vitaldb.vitaldb_data import (  # noqa: E402
    REMI_RATES,
    REMI_UG_PER_ML,
    VASOACTIVE,
    Excluded,
    amount,
    delivered_volume,
    is_legacy_hemo_core,
    numeric_track,
    patient_from_case,
    time_grid,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    BOOTSTRAP,
    CUFF_WINDOW_S,
    INTUBATION_PROFILE,
    course_table,
    cv_grid_lines,
    cv_stability_lines,
    delivery,
    estimate,
    hemo_period_line,
    hemo_subgroup_rows,
    hemo_summary_table_lines,
    induction_only_mode,
    induction_ventilation_profile,
    maint_open_supine_only,
    mean_ci,
    pre_induction,
    procedure,
    readings,
    report_footer,
    report_header,
    run_hemo_cli,
    run_hemodynamic_replay,
    score_cuff_summary,
    surgery_subgroup_table_lines,
    treated,
    window_medians,
)

REQUIRED = [
    "Orchestra/PPF20_RATE", "Orchestra/PPF20_VOL", "Primus/MAC", "Primus/FIN2O",
    "Solar8000/NIBP_MBP", "Solar8000/NIBP_SBP", "Solar8000/HR",
]
INTUBATION_S = 240.0


def eligible(case: dict[str, str], tracks: dict[str, str]) -> bool:
    """Adults in AnaSim's domain under TIVA (ASA 1-3, +/- HTN) without vasoactive infusions or transfusion."""
    return (
        any(name in tracks for name in REMI_RATES)
        and not any(f"Orchestra/{drug}_RATE" in tracks for drug in (*VASOACTIVE, "DEX2", "DEX4"))
        and all(
            amount(case, key) == 0
            for key in ("intraop_ppf", "intraop_mdz", "intraop_ftn", "intraop_epi", "intraop_rbc", "intraop_ffp")
        )
        and amount(case, "intraop_ebl") <= 500
        and case["asa"] in ("1", "2", "3")
        and case["preop_htn"] in ("0", "1")
    )


def peak(series: np.ndarray, samples: int = 15) -> float:
    """Highest rolling median over ``samples`` consecutive values (30 s of 2-s HR)."""
    return float(np.median(np.lib.stride_tricks.sliding_window_view(series, samples), axis=1).max())


def prepare_tiva_case(
    case: dict[str, Any],
    tracks: dict[str, str],
    *,
    dt: float = 1.0,
    induction_only: bool = False,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
) -> dict[str, Any]:
    """Validate and prepare TIVA delivery, cuff readings, baseline, and drug rate arrays."""
    rate, volume, remi, remi_name, start, end, onset, stop = delivery(tracks, track_loader=track_loader)
    opstart, opend = float(case["opstart"]), float(case["opend"])
    incision = min(opstart, stop, end)
    if incision - onset < 300:
        raise Excluded("less than five minutes from induction to incision")
    times, cuff_map, cuff_sbp, cuff_hr = readings(tracks, onset, incision, track_loader=track_loader)
    if not len(times):
        raise Excluded("no cuff reading between induction and incision")
    baseline_map, baseline_hr = pre_induction(tracks, onset, track_loader=track_loader)
    patient = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)
    maintenance = (opstart + 900.0, min(opend, stop, end))
    has_maintenance = incision == opstart and maintenance[1] - maintenance[0] >= 600
    full_end = maintenance[1] if has_maintenance else incision
    check_grid = time_grid(max(start, onset - 60.0), full_end, dt)
    propofol_mg_full = delivered_volume(rate, check_grid) * 20.0
    measured = np.interp(check_grid[-1], *volume) - np.interp(check_grid[0], *volume)
    if abs(propofol_mg_full[-1] - propofol_mg_full[0] - 20.0 * measured) > 20.0 * max(0.5, 0.05 * measured):
        raise Excluded("infusion rate and volume disagree by more than five percent or 0.5 mL")
    if has_maintenance and maint_open_supine_only():
        if treated(case) or procedure(case) != "Open, supine":
            has_maintenance = False
    if (induction_only or not has_maintenance) and full_end > incision:
        has_maintenance = False
        grid = time_grid(max(start, onset - 60.0), incision, dt)
        propofol_mg = delivered_volume(rate, grid) * 20.0
    else:
        grid = check_grid
        propofol_mg = propofol_mg_full
    remi_ug = delivered_volume(remi, grid) * REMI_UG_PER_ML[remi_name]
    step_dt = np.diff(grid)
    return {
        "onset": onset,
        "opstart": opstart,
        "opend": opend,
        "incision": incision,
        "full_end": full_end,
        "times": times,
        "cuff_map": cuff_map,
        "cuff_sbp": cuff_sbp,
        "cuff_hr": cuff_hr,
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "patient": patient,
        "maintenance": maintenance,
        "has_maintenance": has_maintenance,
        "grid": grid,
        "propofol_mg_s": np.diff(propofol_mg) / step_dt,
        "remi_ug_s": np.diff(remi_ug) / step_dt,
    }


def evaluate(candidate, dt: float) -> dict[str, Any]:
    case, tracks = candidate
    row: dict[str, Any] = dict(
        caseid=int(case["caseid"]),
        subjectid=int(case["subjectid"]),
        treated=treated(case),
        procedure=procedure(case),
        department=case["department"],
        asa=case["asa"],
        hypertensive=case["preop_htn"] == "1",
        legacy_core=is_legacy_hemo_core(case),
    )
    load = functools.cache(numeric_track)
    try:
        prep = prepare_tiva_case(case, tracks, dt=dt, induction_only=induction_only_mode(), track_loader=load)
        onset = prep["onset"]
        opstart, opend = prep["opstart"], prep["opend"]
        incision = prep["incision"]
        times, cuff_map, cuff_sbp, cuff_hr = prep["times"], prep["cuff_map"], prep["cuff_sbp"], prep["cuff_hr"]
        baseline_map = prep["baseline_map"]
        patient = prep["patient"]
        maintenance = prep["maintenance"]
        has_maintenance = prep["has_maintenance"]
        grid = prep["grid"]
        propofol_mg_s, remi_ug_s = prep["propofol_mg_s"], prep["remi_ug_s"]
        vt_default = min(0.6, 0.008 * patient.predicted_body_weight())
        vent_prof = induction_ventilation_profile(
            tracks, onset, incision,
            default_vt_l=vt_default, default_intubation_s=INTUBATION_S, grid=grid, track_loader=load,
        )
        ebl = amount(case, "intraop_ebl")
        bleed_rate = ebl / max(1.0, (opend - opstart) / 60.0)
        events = [
            (vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE)),
            (opstart, lambda e: e.start_disturbance("stim_sustained_surgery")),
            (opend, lambda e: e.stop_disturbance()),
        ]
        if ebl:
            events += [(opstart, lambda e: e.start_hemorrhage(bleed_rate)), (opend, lambda e: e.stop_hemorrhage())]
        predicted = run_hemodynamic_replay(
            case, patient, grid, onset=onset, events=events, propofol_mg_s=propofol_mg_s, remi_ug_s=remi_ug_s,
            vent_schedule=vent_prof,
        )
    except Excluded as error:
        return {**row, "exclusion": str(error)}

    summary = score_cuff_summary(
        row, patient, case, times=times, cuff_map=cuff_map, cuff_sbp=cuff_sbp, cuff_hr=cuff_hr,
        grid=grid, predicted_map=predicted[:, 0], onset=onset, incision=incision, baseline_map=baseline_map,
        extra={
            "bag_s_rel": float(vent_prof["bag_s"] - onset) if vent_prof["bag_s"] is not None else None,
            "ett_s_rel": float(vent_prof["ett_s"] - onset),
            "ett_source": vent_prof["ett_source"],
            "vent_tracks_used": vent_prof["vent_tracks_used"],
            "initial_peep": float(vent_prof["initial_peep"]),
        },
    )
    hr_time, hr_value = load(tracks["Solar8000/HR"])
    window = (hr_time >= onset + 180.0) & (hr_time < min(onset + 600.0, incision)) & (hr_value >= 40) & (hr_value <= 160)
    if window.sum() >= 30:
        model_hr = np.interp(hr_time[window], grid, predicted[:, 1])
        summary["hr"] = dict(
            median_error=float(np.median(model_hr - hr_value[window])),
            peak_error=peak(model_hr) - peak(hr_value[window]),
        )
    pre_intub_end = min(float(vent_prof["intub_s"]), incision)
    pre_win = (hr_time >= onset + 60.0) & (hr_time < pre_intub_end) & (hr_value >= 40) & (hr_value <= 160)
    if pre_win.sum() >= 12:
        summary["pre_intub_hr_error"] = float(np.median(np.interp(hr_time[pre_win], grid, predicted[:, 1]) - hr_value[pre_win]))
    else:
        summary["pre_intub_hr_error"] = None
    if has_maintenance:
        summary["before_incision"] = window_medians(tracks, grid, predicted, onset + 600.0, incision, track_loader=load)
        summary["maintenance"] = window_medians(tracks, grid, predicted, *maintenance, track_loader=load)
    return summary


def report(data: dict[str, Any], settings: dict[str, Any]) -> str:
    rng = np.random.default_rng(settings["seed"])
    rows = data["rows"]
    untreated = [r for r in rows if not r["treated"]]
    groups = hemo_subgroup_rows(rows, legacy_label="Legacy core (GenSurg, ASA 1-2, normotensive, BMI ≤ 32)")
    override = [f"Model override: `{json.dumps(settings['override'])}`.", ""] if settings.get("override") else []
    n_hb = sum(1 for r in rows if r.get("has_preop_hb"))
    n_cr = sum(1 for r in rows if r.get("has_preop_cr"))
    bag_vals = [r["bag_s_rel"] for r in rows if r.get("bag_s_rel") is not None]
    ett_vals = [r["ett_s_rel"] for r in rows if r.get("ett_s_rel") is not None]
    peep_vals = [r["initial_peep"] for r in rows if r.get("initial_peep") is not None]
    n_primus_ett = sum(1 for r in rows if r.get("ett_source") in ("primus_set", "primus_tv"))
    vent_note = (
        f"Pre-intubation bag-mask ventilation starts from Primus airway pressure/TV (median {np.median(bag_vals):.0f} s, "
        f"n={len(bag_vals)}/{len(rows)}), pausing for laryngoscopy/intubation stimulation 30 s before ETT mechanical "
        f"ventilation with recorded VT, RR, and PEEP (median PEEP {np.median(peep_vals):.0f} cmH2O) starts at Primus "
        f"ventilator onset (median {np.median(ett_vals):.0f} s, Primus-detected in {n_primus_ett}/{len(rows)}; "
        f"fallback {INTUBATION_S:.0f} s)."
        if ett_vals and bag_vals and peep_vals
        else f"Intubation stimulation and ETT mechanical ventilation start {INTUBATION_S / 60:.1f} minutes after propofol."
    )
    lines = report_header("VitalDB TIVA hemodynamics", settings) + override + [
        "## Methods", "",
        "Recorded propofol and remifentanil pump delivery drives the full engine across all eligible unique-subject",
        "oral single-lumen general anesthetics inside AnaSim's patient domain (ASA 1-3, normotensive and hypertensive).",
        "Each patient starts from their last cuff MAP within 15 minutes before propofol, preceding 2-minute median HR,",
        f"and recorded preoperative hemoglobin ({n_hb}/{len(rows)}) and Cockcroft-Gault CrCl ({n_cr}/{len(rows)}).",
        f"{vent_note} Recorded crystalloid, colloid, and blood loss run over surgery",
        "with sustained stimulation; positioning and pneumoperitoneum are not modeled.", "",
        f"From propofol to incision, each cuff reading is compared with model MAP averaged over the {CUFF_WINDOW_S:.0f} s",
        "before the reading appears. A patient's readings stop at the first one with MAP below 65 mmHg, SBP below 90, or",
        "HR below 45 (sensitivity analysis: 70, 100, and 45), so later treatment cannot bias the fit. A likelihood fit",
        "with a patient offset and reading noise gives the mean error (model minus recorded), with 95% intervals from",
        f"{BOOTSTRAP} patient bootstrap resamples.", "",
        f"Eligible candidates: {data['eligible']}. Retained: {len(rows)}.", "",
        "## From propofol to incision", "",
        *hemo_summary_table_lines(groups, rng),
    ]
    if rows:
        [(mean, low, high)], _, _, _ = estimate(rows, "sensitivity", False, rng)
        lines += ["", f"Sensitivity stopping rule, all patients: {mean:.1f} ({low:.1f} to {high:.1f}) mmHg."]
        lines += hemo_period_line(rows, rng)
        [(mean, low, high)], _, _, _ = estimate(rows, "posting", False, rng)
        lines += ["", f"Compared with model MAP when each reading appears, all patients: {mean:.1f} ({low:.1f} to {high:.1f}) mmHg."]
        lines += cv_stability_lines(data.get("cv_stability"))
        lines += course_table(rows, rng=rng)
        lines += course_table([r for r in rows if r["age"] >= 70], ", patients aged 70 and over", rng=rng)
    hr = [r["hr"] for r in untreated if "hr" in r]
    if hr:
        lines += [
            "",
            f"ECG HR error 3-10 minutes after propofol, untreated: per-patient median "
            f"{mean_ci([h['median_error'] for h in hr], rng)}; highest 30-s median "
            f"{mean_ci([h['peak_error'] for h in hr], rng)} bpm.",
        ]
    paired = [r for r in untreated if r.get("maintenance") and r.get("before_incision")]
    if paired:
        lines += [
            "",
            "## Surgery",
            "",
            "Untreated patients, from 15 minutes after incision to the end of surgery (arterial MAP used when recorded; "
            "rise is from the last 10 minutes before incision to surgery):",
            "",
            *surgery_subgroup_table_lines(paired, rng, with_rise=True),
        ]
    lines += cv_grid_lines(data.get("cv_grid"))
    lines += report_footer(data["exclusions"])
    return "\n".join(lines)


def main() -> None:
    run_hemo_cli(
        description=__doc__.splitlines()[0],
        stem_name="vitaldb_tiva",
        required_tracks=REQUIRED,
        eligible_fn=eligible,
        evaluate_fn=evaluate,
        report_fn=report,
        default_output=ROOT / "results",
    )


if __name__ == "__main__":
    main()
