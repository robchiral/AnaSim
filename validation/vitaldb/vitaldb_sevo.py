"""Replay bolus propofol induction with sevoflurane maintenance; compare MAP and HR with VitalDB.

Covers all eligible unique-subject oral single-lumen general anesthetics inside
AnaSim's supported domain (ASA 1-3, normotensive and hypertensive, all surgical
departments and positions without vasoactive infusions or transfusion), passing
recorded preop hemoglobin and creatinine clearance into ``Patient``. Reports
full-cohort and legacy-core breakdowns, plus optional k-fold cross-validated
override sweeps. Only deidentified case summaries are saved in Git.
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

from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.core.state import SimulationConfig  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    REMI_RATES,
    REMI_UG_PER_ML,
    VASOACTIVE,
    Excluded,
    amount,
    covered,
    delivered_volume,
    held,
    is_legacy_core,
    numeric_track,
    patient_from_case,
    time_grid,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    BOOTSTRAP,
    CUFF_WINDOW_S,
    INTUBATION_PROFILE,
    SAMPLE_SECONDS,
    course_table,
    cv_grid_lines,
    cv_stability_lines,
    hemo_period_line,
    hemo_subgroup_rows,
    hemo_summary_table_lines,
    induction_only_mode,
    induction_ventilation_profile,
    mean_ci,
    pre_induction,
    procedure,
    readings,
    report_footer,
    report_header,
    run_hemo_cli,
    run_hemodynamic_replay,
    score_cuff_summary,
    step_headless,
    surgery_subgroup_table_lines,
    treated,
    window_medians,
)

REQUIRED = [
    "Solar8000/NIBP_MBP", "Solar8000/NIBP_SBP", "Solar8000/HR",
    "BIS/BIS", "Primus/INSP_SEVO", "Primus/FIN2O",
]
HR_WINDOWS = ((0.0, 300.0), (300.0, 600.0), (600.0, np.inf))  # Seconds after propofol, to incision
# In TIVA cases with exact pump timing, model BIS falls below 60 a median 34 s after recorded BIS
# (22 s with the fastest loading), so propofol starts this much after the model latency implies.
BIS_LAG_S = 30.0
# Primus mechanical ventilation (SET_INTER_PEEP / SET_TV_L) begins a median ~202-206 s after propofol.
INTUBATION_S = 210.0


def eligible(case: dict[str, str], tracks: dict[str, str]) -> bool:
    weight = float(case["weight"])
    return (
        0.0 < amount(case, "intraop_ppf") <= 3.0 * weight
        and amount(case, "intraop_ftn") <= 3.0 * weight
        and "Orchestra/PPF20_RATE" not in tracks
        and not any(f"Orchestra/{drug}_RATE" in tracks for drug in (*VASOACTIVE, "DEX2", "DEX4"))
        and all(amount(case, key) == 0 for key in ("intraop_mdz", "intraop_epi", "intraop_rbc", "intraop_ffp"))
        and amount(case, "intraop_ebl") <= 500
        and case["asa"] in ("1", "2", "3")
        and case["preop_htn"] in ("0", "1")
    )


def bis_drop_time(
    tracks: dict[str, str],
    *,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
) -> float:
    """When BIS first stays below 60 for 30 s after >= 90 s (18/24 5-s samples) at 70 or more in the preceding 2 min; zero BIS is missing."""
    time, value = track_loader(tracks["BIS/BIS"])
    bis = time[value > 0], value[value > 0]
    if len(bis[0]) < 2:
        raise Excluded("no valid BIS")
    grid = np.arange(bis[0][0], bis[0][-1], SAMPLE_SECONDS)
    values = held(bis, grid, 30.0)
    awake = np.isfinite(values) & (values >= 70)
    low = np.isfinite(values) & (values < 60)
    run = round(30.0 / SAMPLE_SECONDS)
    for index in range(round(120.0 / SAMPLE_SECONDS), len(grid) - run):
        if low[index:index + run].all() and awake[index - round(120.0 / SAMPLE_SECONDS):index].sum() >= 18:
            return float(grid[index])
    raise Excluded("no BIS fall from awake values")


def bis_latency(case: dict[str, str], patient) -> float:
    """Seconds from the start of the propofol bolus until model BIS first falls below 60."""
    engine = SimulationEngine(patient, SimulationConfig(mode="awake", concomitant_opioids=True, rng_seed=1))
    engine.start()
    engine.set_airway_mode("Mask")
    engine.set_fgf(6.0, 0.0)
    if amount(case, "intraop_ftn"):
        engine.give_drug_bolus("fentanyl", amount(case, "intraop_ftn"))
    for _ in range(120):
        step_headless(engine, 1.0)
    for second in range(300):
        engine.infusion_rates["propofol"] = amount(case, "intraop_ppf") / 20.0 if second < 20 else 0.0
        step_headless(engine, 1.0)
        if engine.state.bis < 60.0:
            return second + 1.0
    raise Excluded("model BIS does not fall below 60")


def _evaluate_maintenance_no_bis(
    case: dict[str, str],
    tracks: dict[str, str],
    row: dict[str, Any],
    dt: float,
    load: Callable[[str], tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any] | None:
    """Replay untreated sevoflurane surgery without pre-induction BIS onset detection.

    By 15 minutes after incision (typically 30-50 minutes after induction), the
    initial propofol bolus has largely redistributed, so steady-state surgery MAP
    and HR depend on recorded inspired sevoflurane, remifentanil, fluids, and EBL
    rather than exact bolus timing.
    """
    if induction_only_mode() or row["treated"]:
        return None
    try:
        incision, opend = float(case["opstart"]), float(case["opend"])
        if opend - (incision + 900.0) < 600.0:
            return None
        gases = {name: load(tracks[name]) for name in ("Primus/INSP_SEVO", "Primus/FIN2O")}
        if np.max(gases["Primus/FIN2O"][1]) > 1:
            return None
        sevo_t, sevo_v = gases["Primus/INSP_SEVO"]
        pos_sevo = sevo_t[sevo_v > 0.5]
        if not len(pos_sevo) or np.any((sevo_v < 0) | (sevo_v > 8)):
            return None
        first_sevo = float(pos_sevo[0])
        onset = min(first_sevo - 60.0, incision - 300.0)
        end = min(opend, float(sevo_t[-1]))
        if end - (incision + 900.0) < 600.0 or incision - onset < 300.0:
            return None
        covered(gases["Primus/INSP_SEVO"], first_sevo, end, 30.0)
        baseline_map, baseline_hr = pre_induction(tracks, onset, track_loader=load)
        patient = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)
        start = onset - 180.0
        grid = time_grid(start, end, dt)
        step_dt = np.diff(grid)
        remi_name = next((name for name in REMI_RATES if name in tracks), None)
        if remi_name:
            remi = load(tracks[remi_name])
            if np.any((remi[1] < 0) | (remi[1] > 1500)):
                return None
            remi_ml_h = np.nan_to_num(held(remi, grid[:-1], 60.0), nan=0.0)
            remi_ug_s = remi_ml_h * REMI_UG_PER_ML[remi_name] / 3600.0
        else:
            remi_ug_s = np.zeros(len(step_dt), dtype=float)
        inspired = np.nan_to_num(held(gases["Primus/INSP_SEVO"], grid, 30.0))
        propofol_rate = amount(case, "intraop_ppf") / 20.0
        propofol_mg_s = np.where((grid[:-1] >= onset) & (grid[:-1] < onset + 20.0), propofol_rate, 0.0)
        ebl = amount(case, "intraop_ebl")
        bleed = ebl / max(1.0, (opend - incision) / 60.0)
        vt_default = min(0.6, 0.008 * patient.predicted_body_weight())
        vent_prof = induction_ventilation_profile(
            tracks, onset, incision,
            default_vt_l=vt_default, default_intubation_s=INTUBATION_S, grid=grid, track_loader=load,
        )
        events = [
            (vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE)),
            (incision, lambda e: e.start_disturbance("stim_sustained_surgery")),
            (opend, lambda e: e.stop_disturbance()),
        ]
        if amount(case, "intraop_ftn"):
            events.append((onset - 120.0, lambda e: e.give_drug_bolus("fentanyl", amount(case, "intraop_ftn"))))
        if ebl:
            events += [(incision, lambda e: e.start_hemorrhage(bleed)), (opend, lambda e: e.stop_hemorrhage())]
        predicted = run_hemodynamic_replay(
            case, patient, grid, onset=onset, events=events,
            propofol_mg_s=propofol_mg_s, remi_ug_s=remi_ug_s, inspired_sevo=inspired,
            vent_schedule=vent_prof,
        )
        maint = window_medians(tracks, grid, predicted, incision + 900.0, end, track_loader=load)
        if not maint:
            return None
        return {
            **row,
            "age": float(patient.age),
            "bmi": round(float(patient.bmi), 2),
            "maintenance": {k: maint[k]["predicted"] - maint[k]["observed"] for k in ("map", "hr")},
        }
    except Excluded:
        return None


def evaluate(candidate, dt: float) -> dict[str, Any]:
    case, tracks = candidate
    legacy_sevo_core = is_legacy_core(case) and case["asa"] in ("1", "2") and case["preop_htn"] == "0"
    row: dict[str, Any] = dict(
        caseid=int(case["caseid"]),
        subjectid=int(case["subjectid"]),
        treated=treated(case),
        procedure=procedure(case),
        department=case["department"],
        asa=case["asa"],
        hypertensive=case["preop_htn"] == "1",
        legacy_core=legacy_sevo_core,
    )
    load = functools.cache(numeric_track)
    try:
        drop = bis_drop_time(tracks, track_loader=load)
        sizing = patient_from_case(case)
        onset = drop - bis_latency(case, sizing) + BIS_LAG_S
        incision, opend = float(case["opstart"]), float(case["opend"])
        if incision - onset < 300:
            raise Excluded("less than five minutes from induction to incision")
        gases = {name: load(tracks[name]) for name in ("Primus/INSP_SEVO", "Primus/FIN2O")}
        if np.max(gases["Primus/FIN2O"][1]) > 1:
            raise Excluded("nitrous oxide exposure")
        sevo_t, sevo_v = gases["Primus/INSP_SEVO"]
        if np.any(sevo_v[sevo_t < onset] > 0.5):
            raise Excluded("sevoflurane before induction")
        if np.max(sevo_v) < 0.5 or np.any((sevo_v < 0) | (sevo_v > 8)):
            raise Excluded("insufficient or invalid sevoflurane")
        end = min(opend, float(sevo_t[-1]))
        start = onset - 180.0
        covered(gases["Primus/INSP_SEVO"], onset, end, 30.0)
        remi_name = next((name for name in REMI_RATES if name in tracks), None)
        grid_end = incision if induction_only_mode() else max(incision, end)
        grid = time_grid(start, grid_end, dt)
        step_dt = np.diff(grid)
        if remi_name:
            remi = load(tracks[remi_name])
            if np.any((remi[1] < 0) | (remi[1] > 1500)):
                raise Excluded("invalid remifentanil delivery")
            remi_ug = delivered_volume(remi, grid) * REMI_UG_PER_ML[remi_name]
            remi_ug_s = np.diff(remi_ug) / step_dt
        else:
            remi_ug_s = np.zeros(len(step_dt), dtype=float)
        inspired = np.nan_to_num(held(gases["Primus/INSP_SEVO"], grid, 30.0))
        propofol_rate = amount(case, "intraop_ppf") / 20.0
        propofol_mg_s = np.where((grid[:-1] >= onset) & (grid[:-1] < onset + 20.0), propofol_rate, 0.0)
        # Onset is uncertain by about this lag, so the baseline reading must post this much earlier.
        baseline_map, baseline_hr = pre_induction(tracks, onset - BIS_LAG_S, track_loader=load)
        patient = patient_from_case(case, baseline_map=baseline_map, baseline_hr=baseline_hr)
        times, cuff_map, cuff_sbp, cuff_hr = readings(tracks, onset, incision, track_loader=load)
        if not len(times):
            raise Excluded("no cuff reading between induction and incision")
        vt_default = min(0.6, 0.008 * patient.predicted_body_weight())
        vent_prof = induction_ventilation_profile(
            tracks, onset, incision,
            default_vt_l=vt_default, default_intubation_s=INTUBATION_S, grid=grid, track_loader=load,
        )
        ebl = amount(case, "intraop_ebl")
        bleed = ebl / max(1.0, (opend - incision) / 60.0)
        events = [
            (incision, lambda e: e.start_disturbance("stim_sustained_surgery")),
            (opend, lambda e: e.stop_disturbance()),
        ]
        if amount(case, "intraop_ftn"):
            events.append((onset - 120.0, lambda e: e.give_drug_bolus("fentanyl", amount(case, "intraop_ftn"))))
        events.append((vent_prof["intub_s"], lambda e: e.start_disturbance(INTUBATION_PROFILE)))
        if ebl:
            events += [(incision, lambda e: e.start_hemorrhage(bleed)), (opend, lambda e: e.stop_hemorrhage())]
        predicted = run_hemodynamic_replay(
            case, patient, grid, onset=onset, events=events,
            propofol_mg_s=propofol_mg_s, remi_ug_s=remi_ug_s, inspired_sevo=inspired,
            vent_schedule=vent_prof,
        )
    except Excluded as error:
        out: dict[str, Any] = {**row, "exclusion": str(error)}
        if str(error) in ("no BIS fall from awake values", "no valid BIS"):
            extra_maint = _evaluate_maintenance_no_bis(case, tracks, row, dt, load)
            if extra_maint is not None:
                out["maintenance_no_bis"] = extra_maint
        return out

    summary = score_cuff_summary(
        row, patient, case, times=times, cuff_map=cuff_map, cuff_sbp=cuff_sbp, cuff_hr=cuff_hr,
        grid=grid, predicted_map=predicted[:, 0], onset=onset, incision=incision, baseline_map=baseline_map,
        extra={
            "fentanyl": amount(case, "intraop_ftn") > 0,
            "remifentanil": remi_name is not None,
            "bag_s_rel": float(vent_prof["bag_s"] - onset) if vent_prof["bag_s"] is not None else None,
            "ett_s_rel": float(vent_prof["ett_s"] - onset),
            "ett_source": vent_prof["ett_source"],
            "vent_tracks_used": vent_prof["vent_tracks_used"],
            "initial_peep": float(vent_prof["initial_peep"]),
        },
    )
    expired = load(tracks["Primus/EXP_SEVO"]) if "Primus/EXP_SEVO" in tracks else None
    summary["end_tidal"] = {}
    et_windows = (
        (("before incision", incision - 600.0, incision),)
        if induction_only_mode()
        else (("before incision", incision - 600.0, incision), ("surgery", incision + 900.0, end))
    )
    for name, t0, t1 in et_windows:
        sample = np.arange(t0, t1, SAMPLE_SECONDS)
        if expired is None or len(sample) < 60:
            continue
        recorded = held(expired, sample, 30.0)
        valid = np.isfinite(recorded) & (recorded > 0.1)
        if valid.sum() >= 60:
            summary["end_tidal"][name] = (
                float(np.median(recorded[valid])),
                float(np.median(np.interp(sample[valid], grid, predicted[:, 2]))),
            )
    hr_track = load(tracks["Solar8000/HR"])
    summary["hr_errors"] = []
    for low, high in HR_WINDOWS:
        sample = np.arange(onset + low, min(onset + high, incision), SAMPLE_SECONDS)
        recorded = held(hr_track, sample, 30.0) if len(sample) else np.array([])
        valid = np.isfinite(recorded) & (recorded > 30) & (recorded < 160)
        summary["hr_errors"].append(
            float(np.median(np.interp(sample[valid], grid, predicted[:, 1]) - recorded[valid]))
            if valid.sum() >= 12 else None
        )
    pre_end = min(float(vent_prof["intub_s"]), incision)
    pre_sample = np.arange(onset + 60.0, pre_end, SAMPLE_SECONDS)
    pre_rec = held(hr_track, pre_sample, 30.0) if len(pre_sample) else np.array([])
    pre_valid = np.isfinite(pre_rec) & (pre_rec > 30) & (pre_rec < 160)
    summary["pre_intub_hr_error"] = (
        float(np.median(np.interp(pre_sample[pre_valid], grid, predicted[:, 1]) - pre_rec[pre_valid]))
        if pre_valid.sum() >= 12 else None
    )
    summary["maintenance"] = None
    if not induction_only_mode() and end - (incision + 900.0) >= 600.0:
        maint = window_medians(tracks, grid, predicted, incision + 900.0, end, track_loader=load)
        if maint:
            summary["maintenance"] = {
                k: maint[k]["predicted"] - maint[k]["observed"] for k in ("map", "hr")
            }
    return summary


def report(data: dict[str, Any], settings: dict[str, Any]) -> str:
    rng = np.random.default_rng(settings["seed"])
    rows = data["rows"]
    untreated = [r for r in rows if not r["treated"]]
    groups = hemo_subgroup_rows(
        rows, legacy_label="Legacy core (open supine, age ≤ 70, ASA 1-2, normotensive, BMI ≤ 32)",
    )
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
    lines = report_header("VitalDB bolus induction with sevoflurane", settings) + override + [
        "## Methods", "",
        f"Propofol runs over 20 s, starting {BIS_LAG_S:.0f} s after the time at which model BIS would first fall below",
        "60 when recorded BIS does. Fentanyl is given 2 minutes earlier. Recorded inspired sevoflurane and remifentanil",
        f"pumps are replayed, with sustained surgical stimulation from incision. {vent_note}",
        "Eligibility covers all unique-subject oral single-lumen general anesthetics inside AnaSim's",
        f"patient domain (ASA 1-3, normotensive and hypertensive), wiring recorded preop hemoglobin ({n_hb}/{len(rows)})",
        f"and Cockcroft-Gault CrCl ({n_cr}/{len(rows)}).", "",
        f"From propofol to incision, each cuff reading is compared with model MAP averaged over the {CUFF_WINDOW_S:.0f} s",
        "before the reading appears. A patient's readings stop at the first one with MAP below 65 mmHg, SBP below 90, or",
        "HR below 45. A likelihood fit with a patient offset and reading noise gives the mean error (model minus recorded),",
        f"with 95% intervals from {BOOTSTRAP} patient bootstrap resamples.", "",
        f"Eligible candidates: {data['eligible']}. Retained: {len(rows)} ({sum(r['fentanyl'] for r in rows)} with fentanyl, "
        f"{sum(r['remifentanil'] for r in rows)} with remifentanil).", "",
        *hemo_summary_table_lines(groups, rng),
    ]
    if rows:
        lines += hemo_period_line(rows, rng)
        lines += cv_stability_lines(data.get("cv_stability"))
        lines += course_table(rows, rng=rng)
        for name in ("before incision", "surgery"):
            pairs = np.array([r["end_tidal"][name] for r in rows if name in r["end_tidal"]])
            if len(pairs):
                lines += [
                    "",
                    f"End-tidal sevoflurane {name}, median: recorded {np.median(pairs[:, 0]):.2f}%, model "
                    f"{np.median(pairs[:, 1]):.2f}% (n={len(pairs)}).",
                ]
    hr_lines = []
    for index, name in enumerate(("0-5 min", "5-10 min", "10 min to incision")):
        values = [r["hr_errors"][index] for r in untreated if r["hr_errors"][index] is not None]
        if values:
            hr_lines.append(f"{name} {mean_ci(values, rng)}")
    if hr_lines:
        lines += ["", "ECG HR error (model minus recorded, per-patient medians, untreated): " + "; ".join(hr_lines) + " bpm."]
    maint_rows = [r for r in untreated if r.get("maintenance")]
    extra_maint_rows = [
        r["maintenance_no_bis"]
        for r in data.get("exclusions", [])
        if r.get("maintenance_no_bis")
    ]
    if maint_rows:
        lines += [
            "",
            "## Surgery",
            "",
            "Primary cohort (untreated patients with BIS-timed induction, from 15 min after incision to end of surgery; "
            "arterial MAP used when recorded):",
            "",
            *surgery_subgroup_table_lines(maint_rows, rng, with_rise=False),
        ]
    if extra_maint_rows:
        combined = maint_rows + extra_maint_rows
        lines += [
            "",
            "Extended untreated surgery cohort (including cases without pre-induction BIS fall, replayed from pre-sevoflurane "
            f"baseline; n={len(combined)}, +{len(extra_maint_rows)} added):",
            "",
            *surgery_subgroup_table_lines(combined, rng, with_rise=False),
        ]
    lines += cv_grid_lines(data.get("cv_grid"))
    lines += report_footer(data["exclusions"])
    return "\n".join(lines)


def main() -> None:
    run_hemo_cli(
        description=__doc__.splitlines()[0],
        stem_name="vitaldb_sevo",
        required_tracks=REQUIRED,
        eligible_fn=eligible,
        evaluate_fn=evaluate,
        report_fn=report,
        default_output=ROOT / "results",
    )


if __name__ == "__main__":
    main()
