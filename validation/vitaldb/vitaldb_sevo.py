"""Replay bolus propofol induction with sevoflurane maintenance; compare MAP and HR with VitalDB.

Covers all eligible unique-subject oral single-lumen general anesthetics inside
AnaSim's supported domain (ASA 1-3, normotensive and hypertensive, all surgical
departments and positions without vasoactive infusions or transfusion), passing
recorded preop hemoglobin, creatinine clearance, and type 2 diabetes status into
``Patient``. Reports full-cohort and legacy-core breakdowns, plus optional k-fold
cross-validated override sweeps. Only deidentified case summaries are saved in Git.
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
    CACHE,
    REMI_RATES,
    REMI_UG_PER_ML,
    Excluded,
    amount,
    covered,
    domain_cases,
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
    delivered_volume_zeropad,
    format_vent_note,
    hemo_period_line,
    hemo_subgroup_rows,
    hemo_summary_table_lines,
    induction_only_mode,
    induction_ventilation_profile,
    is_base_hemo_case,
    is_sevo_anesthetic,
    mean_ci,
    pre_anesthetic_baseline,
    prepare_anesthetic_replay,
    procedure,
    readings,
    remifentanil_onset,
    report_footer,
    report_header,
    run_hemo_cli,
    run_hemodynamic_replay,
    score_cuff_summary,
    series_gap_free_end,
    step_headless,
    surgery_subgroup_table_lines,
    treated,
    window_medians,
)

REQUIRED = [
    "Solar8000/NIBP_MBP", "Solar8000/NIBP_SBP", "Solar8000/HR",
    "BIS/BIS", "Primus/INSP_SEVO", "Primus/FIN2O",
]
NO_BIS_REQUIRED = [t for t in REQUIRED if t != "BIS/BIS"]
HR_WINDOWS = ((0.0, 300.0), (300.0, 600.0), (600.0, np.inf))  # Seconds after propofol, to incision
# In TIVA cases with exact pump timing, model BIS falls below 60 a median 34 s after recorded BIS
# (22 s with the fastest loading), so propofol starts this much after the model latency implies.
BIS_LAG_S = 30.0
# Assumed pre-induction fentanyl bolus timing relative to propofol onset (s).
FENTANYL_LEAD_S = 120.0
# Primus mechanical ventilation (SET_INTER_PEEP / SET_TV_L) begins a median ~202-206 s after propofol.
INTUBATION_S = 210.0


def eligible(case: dict[str, str], tracks: dict[str, str]) -> bool:
    return is_base_hemo_case(case, tracks) and is_sevo_anesthetic(case, tracks, require_tracks=False)


def no_bis_maintenance_pool(
    bis_pool: list[tuple[dict[str, str], dict[str, str]]],
    cache: Path | None = None,
) -> list[tuple[dict[str, str], dict[str, str]]]:
    """Secondary pool of untreated sevoflurane cases without a BIS track for extended surgery maintenance.

    Excludes any subject already in ``bis_pool`` so earlier no-BIS encounters cannot displace
    valid BIS-timed induction encounters during subject deduplication.
    """
    bis_subjects = {case.get("subjectid", "") for case, _ in bis_pool if case.get("subjectid")}
    return [
        (case, trk)
        for case, trk in domain_cases(
            NO_BIS_REQUIRED,
            open_supine_only=False,
            exclude_tracks=("BIS/BIS",),
            eligible_fn=lambda c, t: eligible(c, t) and c.get("subjectid", "") not in bis_subjects,
            cache=cache,
        )
        if not treated(case)
    ]


def load_sevo_candidate_pool(cache: Path | None = None) -> list[tuple[dict[str, str], dict[str, str]]]:
    """Load the primary BIS-timed sevoflurane pool plus the disjoint no-BIS maintenance pool."""
    use_cache = CACHE if cache is None else cache
    bis_pool = domain_cases(REQUIRED, open_supine_only=False, eligible_fn=eligible, cache=use_cache)
    return bis_pool + no_bis_maintenance_pool(bis_pool, cache=use_cache)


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
    ftn = amount(case, "intraop_ftn")
    if ftn:
        engine.give_drug_bolus("fentanyl", ftn)
        for _ in range(120):
            step_headless(engine, 1.0)
    ppf_rate = amount(case, "intraop_ppf") / 20.0
    for second in range(300):
        engine.infusion_rates["propofol"] = ppf_rate if second < 20 else 0.0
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
        setup = prepare_anesthetic_replay(
            case, tracks, is_tiva=False, dt=dt, load=load,
            intubation_sevo_s=INTUBATION_S,
            min_post_opstart_s=600.0,
            require_post_opstart_offset_s=900.0,
        )
        patient = setup["patient"]
        grid = setup["grid"]
        predicted = run_hemodynamic_replay(
            case, patient, grid, onset=setup["onset"], events=setup["events"],
            propofol_mg_s=setup["propofol_mg_s"], remi_ug_s=setup["remi_ug_s"],
            inspired_sevo=setup["inspired"], vent_schedule=setup["vent_prof"],
        )
        maint = window_medians(tracks, grid, predicted, incision + 900.0, setup["full_end"], track_loader=load)
        if not maint:
            return None
        return {
            **row,
            "age": float(patient.age),
            "bmi": round(float(patient.bmi), 2),
            "fentanyl": amount(case, "intraop_ftn") > 0,
            "fentanyl_baseline_source": setup.get("fentanyl_baseline_source", "no_fentanyl"),
            "maintenance": {k: maint[k]["predicted"] - maint[k]["observed"] for k in ("map", "hr")},
        }
    except Excluded:
        return None


def reconstruct_sevo_onset(
    case: dict[str, str],
    tracks: dict[str, str],
    *,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] = numeric_track,
    bis_latency_cache: dict[int, float] | None = None,
) -> float:
    """Reconstruct propofol bolus onset (s) for a BIS-timed sevoflurane case."""
    if "BIS/BIS" not in tracks:
        raise Excluded("no BIS track")
    drop = bis_drop_time(tracks, track_loader=track_loader)
    sizing = patient_from_case(case)
    cid = int(case["caseid"])
    if bis_latency_cache is not None and cid in bis_latency_cache:
        latency = bis_latency_cache[cid]
    else:
        latency = bis_latency(case, sizing)
        if bis_latency_cache is not None:
            bis_latency_cache[cid] = latency
    return float(drop - latency + BIS_LAG_S)


def evaluate(
    candidate,
    dt: float,
    *,
    track_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
    bis_latency_cache: dict[int, float] | None = None,
    induction_onset: float | None = None,
) -> dict[str, Any]:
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
    load = functools.cache(numeric_track) if track_loader is None else track_loader
    try:
        drop: float | None = None
        if induction_onset is None:
            if "BIS/BIS" not in tracks:
                raise Excluded("no BIS track")
            drop = bis_drop_time(tracks, track_loader=load)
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
        sevo_t, sevo_v = gases["Primus/INSP_SEVO"]
        pos_sevo = sevo_t[sevo_v > 0.5]
        if not len(pos_sevo) or np.any((sevo_v < 0) | (sevo_v > 8)):
            raise Excluded("insufficient or invalid sevoflurane")
        first_sevo = float(pos_sevo[0])
        remi_name = next((name for name in REMI_RATES if name in tracks), None)
        remi = load(tracks[remi_name]) if remi_name else None
        if remi is not None:
            if np.any((remi[1] < 0) | (remi[1] > 1500)):
                raise Excluded("invalid remifentanil delivery")
            if remi[1][0] > 0.05:
                raise Excluded("remifentanil delivery began before recording")
        if amount(case, "intraop_ftn") <= 0 and (remi is None or float(np.max(remi[1])) <= 0.1):
            raise Excluded("no recorded opioid administration")
        if induction_onset is not None:
            onset = float(induction_onset)
        else:
            assert drop is not None
            sizing = patient_from_case(case)
            cid = int(case["caseid"])
            if bis_latency_cache is not None and cid in bis_latency_cache:
                latency = bis_latency_cache[cid]
            else:
                latency = bis_latency(case, sizing)
                if bis_latency_cache is not None:
                    bis_latency_cache[cid] = latency
            onset = drop - latency + BIS_LAG_S
        incision, opend = float(case["opstart"]), float(case["opend"])
        if incision - onset < 300:
            raise Excluded("less than five minutes from induction to incision")
        if np.any(sevo_v[sevo_t < onset] > 0.5):
            raise Excluded("sevoflurane before induction")
        end = min(opend, float(sevo_t[-1]))
        if end < incision:
            raise Excluded("sevoflurane recording ended before incision")
        if first_sevo >= incision:
            raise Excluded("no sevoflurane before incision")
        n2o_t, n2o_v = gases["Primus/FIN2O"]
        n2o_ind = (n2o_t >= onset - 180.0) & (n2o_t <= incision)
        if n2o_ind.any() and np.max(n2o_v[n2o_ind]) > 1:
            raise Excluded("nitrous oxide exposure")
        # Require continuous inspired sevoflurane from first sevoflurane packet through incision;
        # check surgical maintenance coverage separately so late gaps do not discard a clean induction.
        covered(gases["Primus/INSP_SEVO"], first_sevo, incision, 30.0)
        maint_end = incision
        has_maintenance = False
        if not induction_only_mode():
            n2o_bad = n2o_t[(n2o_t >= incision) & (n2o_t <= end) & (n2o_v > 1.0)]
            n2o_limit = float(n2o_bad[0]) if len(n2o_bad) else end
            valid_sevo_end = min(
                n2o_limit,
                series_gap_free_end((gases["Primus/INSP_SEVO"],), first_sevo, end, 30.0),
            )
            if valid_sevo_end - (incision + 900.0) >= 600.0:
                maint_end = valid_sevo_end
                has_maintenance = True
        remi_t0 = remifentanil_onset(remi, onset) if remi is not None else onset
        start = min(onset - 180.0, remi_t0 - 5.0)
        grid_end = maint_end if has_maintenance else incision
        grid = time_grid(start, grid_end, dt)
        step_dt = np.diff(grid)
        if remi_name and remi is not None:
            remi_ug = delivered_volume_zeropad(remi, grid) * REMI_UG_PER_ML[remi_name]
            remi_ug_s = np.diff(remi_ug) / step_dt
        else:
            remi_ug_s = np.zeros(len(step_dt), dtype=float)
        inspired = np.nan_to_num(held(gases["Primus/INSP_SEVO"], grid, 30.0))
        propofol_rate = amount(case, "intraop_ppf") / 20.0
        propofol_mg_s = np.where((grid[:-1] >= onset) & (grid[:-1] < onset + 20.0), propofol_rate, 0.0)
        # Prefer a pre-fentanyl baseline (<= onset - FENTANYL_LEAD_S) when fentanyl is administered;
        # fall back to onset - BIS_LAG_S if no earlier cuff/HR exists and tag both explicitly for sensitivity analysis.
        has_ftn = amount(case, "intraop_ftn") > 0
        if has_ftn:
            try:
                baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                    tracks, onset - FENTANYL_LEAD_S, remi, remi_name, track_loader=load,
                )
                ftn_base_source = "pre_fentanyl"
            except Excluded:
                baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                    tracks, onset - BIS_LAG_S, remi, remi_name, track_loader=load,
                )
                ftn_base_source = "post_assumed_fentanyl_fallback"
        else:
            baseline_map, baseline_hr, _base_timing, _pre_remi_ug = pre_anesthetic_baseline(
                tracks, onset - BIS_LAG_S, remi, remi_name, track_loader=load,
            )
            ftn_base_source = "no_fentanyl"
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
        if has_ftn:
            events.append((onset - FENTANYL_LEAD_S, lambda e: e.give_drug_bolus("fentanyl", amount(case, "intraop_ftn"))))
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
        _ind_only_exclusions = (
            "no BIS track",
            "no BIS fall from awake values",
            "no valid BIS",
            "less than five minutes from induction to incision",
            "sevoflurane before induction",
            "no cuff reading between induction and incision",
            "baseline measured after remifentanil onset",
            "no cuff MAP within 15 minutes before induction",
            "insufficient HR before induction",
        )
        if str(error) in _ind_only_exclusions:
            extra_maint = _evaluate_maintenance_no_bis(case, tracks, row, dt, load)
            if extra_maint is not None:
                out["maintenance_no_bis"] = extra_maint
        return out

    summary = score_cuff_summary(
        row, patient, case, times=times, cuff_map=cuff_map, cuff_sbp=cuff_sbp, cuff_hr=cuff_hr,
        grid=grid, predicted_map=predicted[:, 0], onset=onset, incision=incision, baseline_map=baseline_map,
        extra={
            "onset_s": round(float(onset), 2),
            "fentanyl": has_ftn,
            "fentanyl_baseline_source": ftn_base_source,
            "remifentanil": remi_name is not None,
            "bag_s_rel": float(vent_prof["bag_s"] - onset) if vent_prof["bag_s"] is not None else None,
            "ett_s_rel": float(vent_prof["ett_s"] - onset),
            "ett_source": vent_prof["ett_source"],
            "vent_tracks_used": vent_prof["vent_tracks_used"],
            "initial_peep": float(vent_prof["initial_peep"]),
        },
    )
    expired = None
    if "Primus/EXP_SEVO" in tracks:
        try:
            expired = load(tracks["Primus/EXP_SEVO"])
        except Excluded:
            expired = None
    summary["end_tidal"] = {}
    et_windows = (
        (("before incision", incision - 600.0, incision),)
        if not has_maintenance
        else (("before incision", incision - 600.0, incision), ("surgery", incision + 900.0, maint_end))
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
    if has_maintenance and maint_end - (incision + 900.0) >= 600.0:
        maint = window_medians(tracks, grid, predicted, incision + 900.0, maint_end, track_loader=load)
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
        rows, legacy_label="Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, ASA 1-2, normotensive, BMI ≤ 32)",
    )
    override = [f"Model override: `{json.dumps(settings['override'])}`.", ""] if settings.get("override") else []
    n_hb = sum(1 for r in rows if r.get("has_preop_hb"))
    n_cr = sum(1 for r in rows if r.get("has_preop_cr"))
    vent_note = format_vent_note(rows, fallback_intubation_s=INTUBATION_S)
    n_ftn_pre = sum(1 for r in rows if r.get("fentanyl_baseline_source") == "pre_fentanyl")
    n_ftn_fb = sum(1 for r in rows if r.get("fentanyl_baseline_source") == "post_assumed_fentanyl_fallback")
    lines = report_header("VitalDB bolus induction with sevoflurane", settings) + override + [
        f"20-s propofol bolus inferred from measured BIS shifted +{BIS_LAG_S:.0f} s, with fentanyl {FENTANYL_LEAD_S:.0f} s earlier (pre-fentanyl baseline preferred: {n_ftn_pre} pre-fentanyl, {n_ftn_fb} fallback within -{BIS_LAG_S:.0f} s) and recorded inspired sevoflurane and remifentanil across ASA 1-3 cases, passing preop Hb ({n_hb}/{len(rows)}), CrCl ({n_cr}/{len(rows)}), and type 2 diabetes status. {vent_note} Pre-incision cuff MAP uses the preceding {CUFF_WINDOW_S:.0f}-s mean and stops at `MAP < 65`, `SAP < 90`, or `HR < 45`. Errors are predicted minus measured with {BOOTSTRAP}-resample patient bootstrap 95% CIs.",
        "",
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
                    f"End-tidal sevoflurane {name}, median: measured {np.median(pairs[:, 0]):.2f} vol%, predicted "
                    f"{np.median(pairs[:, 1]):.2f} vol% (n={len(pairs)}).",
                ]
    hr_lines = []
    for index, name in enumerate(("0-5 min", "5-10 min", "10 min to incision")):
        values = [r["hr_errors"][index] for r in untreated if r["hr_errors"][index] is not None]
        if values:
            hr_lines.append(f"{name} {mean_ci(values, rng)}")
    if hr_lines:
        lines += ["", "ECG HR error (predicted minus measured, per-patient medians, without vasoactive drugs): " + "; ".join(hr_lines) + " bpm."]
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
            "Primary cohort: patients without vasoactive drugs and with BIS-timed induction, from 15 min after incision to the end of surgery. "
            "Arterial catheter MAP is used when recorded:",
            "",
            *surgery_subgroup_table_lines(maint_rows, rng, with_rise=False),
        ]
    if extra_maint_rows:
        combined = maint_rows + extra_maint_rows
        lines += [
            "",
            "Extended surgery cohort without vasoactive drugs: adds cases excluded only during induction (primarily missing BIS track/fall or pre-induction cuff readings), replayed from pre-sevoflurane "
            f"baseline (n={len(combined)}, +{len(extra_maint_rows)} added):",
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
        extra_pool_fn=no_bis_maintenance_pool,
    )


if __name__ == "__main__":
    main()
