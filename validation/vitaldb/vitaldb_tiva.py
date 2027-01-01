"""Replay propofol-remifentanil TIVA through the AnaSim engine; compare MAP and HR from induction through surgery.

Covers all eligible unique-subject oral single-lumen general anesthetics inside
AnaSim's supported domain (ASA 1-3, normotensive and hypertensive, all surgical
departments without vasoactive infusions or transfusion), passing recorded preop
hemoglobin, creatinine clearance, and type 2 diabetes status into ``Patient``.
Reports both full-cohort and legacy-core breakdowns, plus optional k-fold
cross-validated override sweeps. Only deidentified case summaries are saved in Git.
"""

from __future__ import annotations

import functools
import json
import math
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
    REMI_UG_PER_ML,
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
    check_induction_volume_integrity,
    course_table,
    cv_grid_lines,
    cv_stability_lines,
    delivery,
    estimate,
    format_vent_note,
    gas_clean_end,
    hemo_period_line,
    hemo_subgroup_rows,
    hemo_summary_table_lines,
    induction_only_mode,
    induction_ventilation_profile,
    is_base_hemo_case,
    is_tiva_anesthetic,
    maint_open_supine_only,
    mean_ci,
    pre_anesthetic_baseline,
    procedure,
    readings,
    remifentanil_onset,
    report_footer,
    report_header,
    run_hemo_cli,
    run_hemodynamic_replay,
    score_cuff_summary,
    series_gap_free_end,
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
    return is_base_hemo_case(case, tracks) and is_tiva_anesthetic(case, tracks, require_tracks=False)


def peak_window_mask(times: np.ndarray, samples: int = 15, max_span_s: float = 30.0) -> np.ndarray:
    """Boolean mask for ``samples``-point windows spanning at most ``max_span_s`` seconds."""
    t_arr = np.asarray(times, dtype=float)
    if len(t_arr) < samples:
        return np.zeros(0, dtype=bool)
    return (t_arr[samples - 1 :] - t_arr[: len(t_arr) - samples + 1]) <= float(max_span_s)


def peak(
    series: np.ndarray,
    samples: int = 15,
    *,
    times: np.ndarray | None = None,
    max_span_s: float = 30.0,
) -> float:
    """Highest rolling median over ``samples`` consecutive values (30 s of 2-s HR).

    When ``times`` is provided, only windows whose first and last timestamps span at most
    ``max_span_s`` seconds are eligible so recording gaps cannot be bridged.
    """
    arr = np.asarray(series, dtype=float)
    if len(arr) < samples:
        return float("nan")
    medians = np.median(np.lib.stride_tricks.sliding_window_view(arr, samples), axis=1)
    if times is not None:
        valid = peak_window_mask(times, samples=samples, max_span_s=max_span_s)
        if len(valid) != len(medians) or not np.any(valid):
            return float("nan")
        return float(medians[valid].max())
    return float(medians.max())


def prepare_tiva_case(
    case: dict[str, Any],
    tracks: dict[str, str],
    *,
    dt: float = 1.0,
    induction_only: bool = False,
    maint_open_supine: bool | None = None,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
) -> dict[str, Any]:
    """Validate and prepare TIVA delivery, cuff readings, pre-anesthetic baseline, and drug rate arrays.

    Induction eligibility is validated strictly on ``[replay_start, incision]`` (including local
    first-5-min rate-volume reconciliation and ramp-down screening), while maintenance eligibility
    is assessed separately on ``[incision, maint_end]`` so late pump artifacts or gaps never
    discard an otherwise clean induction.
    """
    opstart, opend = float(case["opstart"]), float(case["opend"])
    raw_volume = track_loader(tracks["Orchestra/PPF20_VOL"])
    rate, volume, remi, remi_name, start, end, onset, stop = delivery(
        tracks, horizon_end=opstart, track_loader=track_loader,
    )
    incision = min(opstart, stop, end)
    if incision - onset < 300:
        raise Excluded("less than five minutes from induction to incision")
    check_induction_volume_integrity(rate, raw_volume, volume, start, onset, incision)

    remi_t0 = remifentanil_onset(remi, onset)
    replay_start = max(start, min(onset - 60.0, remi_t0 - 5.0))
    ind_grid = time_grid(replay_start, incision, dt)
    propofol_mg_ind = delivered_volume(rate, ind_grid) * 20.0
    measured_ind = float(np.interp(ind_grid[-1], *volume) - np.interp(ind_grid[0], *volume))
    if abs(propofol_mg_ind[-1] - propofol_mg_ind[0] - 20.0 * measured_ind) > 20.0 * max(0.5, 0.05 * measured_ind):
        raise Excluded("infusion rate and volume disagree by more than five percent or 0.5 mL")

    times, cuff_map, cuff_sbp, cuff_hr = readings(tracks, onset, incision, track_loader=track_loader)
    if not len(times):
        raise Excluded("no cuff reading between induction and incision")
    baseline_map, baseline_hr, baseline_timing, pre_baseline_remi_ug = pre_anesthetic_baseline(
        tracks, onset, remi, remi_name, track_loader=track_loader,
    )
    patient = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)

    # Assess maintenance separately so a late gap, gas spike, or volume drift only disables maintenance.
    has_maintenance = False
    maint_end = incision
    maintenance = (opstart + 900.0, incision)
    open_supine_only = maint_open_supine_only() if maint_open_supine is None else bool(maint_open_supine)
    want_maint = (
        not induction_only
        and incision == opstart
        and not treated(case)
        and (not open_supine_only or procedure(case) == "Open, supine")
    )
    if want_maint:
        gases = {name: track_loader(tracks[name]) for name in ("Primus/MAC", "Primus/FIN2O")}
        valid_maint_end = min(
            opend,
            stop,
            series_gap_free_end((rate, volume, remi), replay_start, end, 30.0),
            gas_clean_end(gases, replay_start, end),
        )
        if valid_maint_end - (opstart + 900.0) >= 600.0:
            full_grid = time_grid(replay_start, valid_maint_end, dt)
            propofol_mg_full = delivered_volume(rate, full_grid) * 20.0
            measured_full = float(np.interp(full_grid[-1], *volume) - np.interp(full_grid[0], *volume))
            if abs(propofol_mg_full[-1] - propofol_mg_full[0] - 20.0 * measured_full) <= 20.0 * max(0.5, 0.05 * measured_full):
                has_maintenance = True
                maint_end = valid_maint_end
                maintenance = (opstart + 900.0, valid_maint_end)

    full_end = maint_end if has_maintenance else incision
    if has_maintenance:
        grid = full_grid
        propofol_mg = propofol_mg_full
    else:
        grid = ind_grid
        propofol_mg = propofol_mg_ind
    remi_ug = delivered_volume(remi, grid) * REMI_UG_PER_ML[remi_name]
    step_dt = np.diff(grid)
    return {
        "onset": onset,
        "remi_onset": remi_t0,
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
        "baseline_timing": baseline_timing,
        "pre_baseline_remi_ug": pre_baseline_remi_ug,
        "patient": patient,
        "maintenance": maintenance,
        "has_maintenance": has_maintenance,
        "grid": grid,
        "propofol_mg_s": np.diff(propofol_mg) / step_dt,
        "remi_ug_s": np.diff(remi_ug) / step_dt,
    }


def evaluate(
    candidate,
    dt: float,
    *,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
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
    load = functools.cache(numeric_track) if track_loader is None else track_loader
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
            "baseline_timing": prep["baseline_timing"],
            "pre_baseline_remi_ug": round(float(prep["pre_baseline_remi_ug"]), 2),
        },
    )
    hr_time, hr_value = load(tracks["Solar8000/HR"])
    window = (hr_time >= onset + 180.0) & (hr_time < min(onset + 600.0, incision)) & (hr_value >= 40) & (hr_value <= 160)
    if window.sum() >= 30:
        t_win = hr_time[window]
        obs_hr = hr_value[window]
        model_hr = np.interp(t_win, grid, predicted[:, 1])
        hr_summary: dict[str, Any] = dict(median_error=float(np.median(model_hr - obs_hr)))
        mod_pk = peak(model_hr, times=t_win, max_span_s=30.0)
        obs_pk = peak(obs_hr, times=t_win, max_span_s=30.0)
        if math.isfinite(mod_pk) and math.isfinite(obs_pk):
            hr_summary["peak_error"] = mod_pk - obs_pk
        summary["hr"] = hr_summary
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
    groups = hemo_subgroup_rows(rows, legacy_label="Legacy core (general surgery, ASA 1-2, normotensive, weight ≤ 100 kg, BMI ≤ 32)")
    override = [f"Model override: `{json.dumps(settings['override'])}`.", ""] if settings.get("override") else []
    n_hb = sum(1 for r in rows if r.get("has_preop_hb"))
    n_cr = sum(1 for r in rows if r.get("has_preop_cr"))
    vent_note = format_vent_note(rows, fallback_intubation_s=INTUBATION_S)
    lines = report_header("VitalDB TIVA hemodynamics", settings) + override + [
        f"Propofol-remifentanil pump replays across ASA 1-3 cases, passing recorded preop Hb ({n_hb}/{len(rows)}), CrCl ({n_cr}/{len(rows)}), and type 2 diabetes status; positioning and pneumoperitoneum are not modeled. {vent_note} Pre-incision cuff MAP uses the preceding {CUFF_WINDOW_S:.0f}-s mean and stops at `MAP < 65`, `SAP < 90`, or `HR < 45` (sensitivity 70, 100, and 45). Errors are predicted minus measured with {BOOTSTRAP}-resample patient bootstrap 95% CIs.",
        "",
        f"Eligible candidates: {data['eligible']}. Retained: {len(rows)}.", "",
        "## From propofol to incision", "",
        *hemo_summary_table_lines(groups, rng),
    ]
    if rows:
        [(mean, low, high)], _, _, _ = estimate(rows, "sensitivity", False, rng)
        lines += ["", f"Sensitivity stopping rule, all patients: {mean:.1f} ({low:.1f} to {high:.1f}) mmHg."]
        lines += hemo_period_line(rows, rng)
        [(mean, low, high)], _, _, _ = estimate(rows, "posting", False, rng)
        lines += ["", f"Compared with predicted MAP when each reading appears, all patients: {mean:.1f} ({low:.1f} to {high:.1f}) mmHg."]
        lines += cv_stability_lines(data.get("cv_stability"))
        lines += course_table(rows, rng=rng)
        lines += course_table([r for r in rows if r["age"] >= 70], ", patients aged 70 and over", rng=rng)
    hr = [r["hr"] for r in untreated if "hr" in r]
    if hr:
        hr_peaks = [h["peak_error"] for h in hr if h.get("peak_error") is not None]
        peak_txt = f"; highest 30-s median {mean_ci(hr_peaks, rng)}" if hr_peaks else ""
        lines += [
            "",
            f"ECG HR error 3-10 minutes after propofol, without vasoactive drugs: per-patient median "
            f"{mean_ci([h['median_error'] for h in hr], rng)}{peak_txt} bpm.",
        ]
    paired = [r for r in untreated if r.get("maintenance") and r.get("before_incision")]
    if paired:
        lines += [
            "",
            "## Surgery",
            "",
            "Patients without vasoactive drugs, from 15 minutes after incision to the end of surgery. Arterial catheter MAP is used "
            "when recorded, and the rise compares surgery against the window from 10 minutes after propofol onset to incision:",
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
