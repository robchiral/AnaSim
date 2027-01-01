"""Validate intraoperative ABGs, PaCO2-EtCO2 gradient, hemodilution Hct, and glucose against VitalDB labs.

Evaluates intraoperative arterial blood gas and chemistry panels from VitalDB labs.csv
across retained TIVA and sevoflurane domain cases (no transfusion, EBL <= 500 mL):
1. Arterial PaO2 at recorded FiO2, PEEP, TV, RR, age, BMI, and preop Hb.
2. Arterial-to-end-tidal CO2 gradient (PaCO2 - Primus/ETCO2) across age and surgical approach.
3. Hemodilution Hb/Hct drop from preoperative Hb under recorded crystalloid, colloid, and EBL.
4. Intraoperative acid-base (pH, HCO3-, lactate) and surgical stress glucose rise.
"""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.core.state import SimulationConfig  # noqa: E402
from anasim.physiology.pneumoperitoneum import DEFAULT_IAP_MMHG  # noqa: E402
from validation.stats import write_json_atomic  # noqa: E402
from validation.vitaldb import vitaldb_data  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    CM_PER_MBAR,
    DEFAULT_WORKERS,
    Excluded,
    amount,
    domain_cases,
    held,
    numeric_track,
    optional_float,
    patient_from_case,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    mean_ci,
    report_footer,
    report_header,
    run_hemo_pool,
    step_headless,
)


def load_labs(cache_dir: Path, keep_caseids: set[int]) -> dict[int, list[tuple[float, str, float]]]:
    """Load lab entries (dt, name, value) for selected caseids from VitalDB labs.csv."""
    path = cache_dir / "labs.csv"
    raw = path.read_bytes()
    text = (
        gzip.decompress(raw).decode("utf-8-sig", errors="ignore")
        if raw[:2] == b"\x1f\x8b"
        else raw.decode("utf-8-sig", errors="ignore")
    )
    out: dict[int, list[tuple[float, str, float]]] = defaultdict(list)
    for row in csv.DictReader(text.splitlines()):
        try:
            cid = int(row["caseid"])
            if cid not in keep_caseids:
                continue
            dt = float(row["dt"])
            val = float(row["result"])
        except (ValueError, TypeError):
            continue
        if np.isfinite(dt) and np.isfinite(val):
            out[cid].append((dt, row["name"], val))
    for entries in out.values():
        entries.sort(key=lambda item: item[0])
    return out


def compute_intraop_abg_cbc_bias(
    cache_dir: Path,
    exclude_caseids: set[int] | None = None,
    exclude_subjectids: set[int] | None = None,
) -> dict[str, Any]:
    """Compute strict 1-to-1 intraoperative ABG (Hct/3) minus CBC (Hb) pairs within 10 min across VitalDB."""
    excl_cids = exclude_caseids or set()
    excl_sids = exclude_subjectids or set()

    def _read_csv_text(filename: str) -> str:
        raw = (cache_dir / filename).read_bytes()
        return (
            gzip.decompress(raw).decode("utf-8-sig", errors="ignore")
            if raw[:2] == b"\x1f\x8b"
            else raw.decode("utf-8-sig", errors="ignore")
        )

    case_windows: dict[int, tuple[float, float, int]] = {}
    for row in csv.DictReader(_read_csv_text("cases.csv").splitlines()):
        try:
            cid = int(row["caseid"])
            sid = int(row["subjectid"])
            anestart = float(row["anestart"])
            aneend = float(row["aneend"])
        except (ValueError, TypeError):
            continue
        if cid in excl_cids or sid in excl_sids:
            continue
        if np.isfinite(anestart) and np.isfinite(aneend) and aneend > anestart:
            case_windows[cid] = (anestart, aneend, sid)

    by_case: dict[int, list[tuple[float, str, float]]] = defaultdict(list)
    for row in csv.DictReader(_read_csv_text("labs.csv").splitlines()):
        name = row.get("name", "")
        if name not in ("po2", "pco2", "ph", "hct", "hb"):
            continue
        try:
            cid = int(row["caseid"])
            dt = float(row["dt"])
            val = float(row["result"])
        except (ValueError, TypeError):
            continue
        if np.isfinite(dt) and np.isfinite(val) and cid in case_windows:
            anestart, aneend, _ = case_windows[cid]
            if anestart <= dt <= aneend:
                by_case[cid].append((dt, name, val))

    pair_diffs: list[float] = []
    case_means: list[float] = []
    diffs_by_subject: dict[int, list[float]] = defaultdict(list)
    for cid, ents in by_case.items():
        by_dt: dict[float, dict[str, float]] = defaultdict(dict)
        for dt, name, val in ents:
            by_dt[dt][name] = val
        abgs = [
            (dt, p["hct"] / 3.0)
            for dt, p in sorted(by_dt.items())
            if "po2" in p and "pco2" in p and "ph" in p and "hct" in p and 15.0 <= p["hct"] <= 60.0
        ]
        cbcs = [
            (dt, p["hb"])
            for dt, p in sorted(by_dt.items())
            if "hb" in p and "po2" not in p and 5.0 <= p["hb"] <= 20.0
        ]
        if not abgs or not cbcs:
            continue
        candidates = [
            (abs(ta - tc), i, j, ha - hc)
            for i, (ta, ha) in enumerate(abgs)
            for j, (tc, hc) in enumerate(cbcs)
            if abs(ta - tc) <= 600.0
        ]
        candidates.sort()
        used_a: set[int] = set()
        used_c: set[int] = set()
        case_diffs: list[float] = []
        for _, i, j, diff in candidates:
            if i not in used_a and j not in used_c:
                used_a.add(i)
                used_c.add(j)
                case_diffs.append(float(diff))
        if case_diffs:
            pair_diffs.extend(case_diffs)
            case_means.append(float(np.mean(case_diffs)))
            sid = case_windows[cid][2]
            diffs_by_subject[sid].extend(case_diffs)

    subject_means = [float(np.mean(v)) for v in diffs_by_subject.values()]
    return {
        "n_pairs": len(pair_diffs),
        "n_cases": len(case_means),
        "n_subjects": len(subject_means),
        "pair_mean_g_dl": float(np.mean(pair_diffs)) if pair_diffs else None,
        "case_means_g_dl": case_means,
        "subject_means_g_dl": subject_means,
    }


def _group_abg_panels(
    entries: list[tuple[float, str, float]],
    opstart: float,
    opend: float,
) -> list[tuple[float, dict[str, float]]]:
    """Group intraoperative blood-gas entries sharing the same timestamp."""
    by_dt: dict[float, dict[str, float]] = defaultdict(dict)
    for dt, name, val in entries:
        if opstart + 300.0 <= dt <= opend:
            by_dt[dt][name] = val
    return sorted(by_dt.items())


def _finite_median(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.median(valid)) if len(valid) else math.nan


def _is_suspected_vbg(
    panel: dict[str, float],
    fio2: float,
    sample: np.ndarray,
    spo2_track: tuple[np.ndarray, np.ndarray] | None,
) -> bool:
    """Screen out venous blood gas panels via low SaO2 at FiO2 >= 50% or >= 5% SpO2-SaO2 discrepancy."""
    sao2 = panel.get("sao2")
    if sao2 is None or not np.isfinite(sao2):
        return False
    if np.isfinite(fio2) and fio2 >= 50.0 and sao2 < 88.0:
        return True
    if spo2_track is not None:
        sp = held(spo2_track, sample, 30.0)
        sp_valid = sp[np.isfinite(sp) & (sp >= 50.0) & (sp <= 100.0)]
        if len(sp_valid) and (float(np.median(sp_valid)) - sao2) >= 5.0:
            return True
    return False


def evaluate(candidate: tuple[dict[str, str], dict[str, str], list[tuple[float, str, float]]], dt_step: float) -> dict[str, Any]:
    del dt_step
    case, tracks, lab_entries = candidate
    row: dict[str, Any] = dict(
        caseid=int(case["caseid"]),
        subjectid=int(case["subjectid"]),
        approach=case.get("approach", ""),
    )
    load = functools.cache(numeric_track)
    try:
        if case.get("department") == "Thoracic surgery":
            raise Excluded("thoracic surgery / OLV")
        opstart, opend = float(case["opstart"]), float(case["opend"])
        anestart, aneend = float(case["anestart"]), float(case["aneend"])
        panels = _group_abg_panels(lab_entries, opstart, opend)
        abgs = [(t, p) for t, p in panels if "po2" in p and "pco2" in p and "ph" in p]
        if not abgs:
            raise Excluded("no intraoperative ABG panel")
        plausible_abgs = [
            (t, p) for t, p in abgs
            if 40.0 <= p["po2"] <= 650.0 and 20.0 <= p["pco2"] <= 75.0 and 7.10 <= p["ph"] <= 7.60
        ]
        if not plausible_abgs:
            raise Excluded("implausible ABG values")

        needed = ("Primus/FIO2", "Primus/ETCO2", "Primus/TV", "Primus/RR_CO2", "Primus/PEEP_MBAR")
        if any(t not in tracks for t in needed):
            raise Excluded("missing ventilator gas tracks")

        spo2_track = None
        if "Solar8000/PLETH_SPO2" in tracks:
            try:
                spo2_track = load(tracks["Solar8000/PLETH_SPO2"])
            except Excluded:
                spo2_track = None

        # Pick the first well-settled intraoperative non-VBG ABG panel.
        chosen_idx: int | None = None
        t_abg = math.nan
        panel: dict[str, float] = {}
        fio2 = etco2 = tv = rr = peep = math.nan
        for idx, (t_cand, cand_panel) in enumerate(plausible_abgs):
            sample = np.arange(t_cand - 180.0, t_cand + 1.0, 5.0)
            cand_fio2 = _finite_median(held(load(tracks["Primus/FIO2"]), sample, 30.0))
            if _is_suspected_vbg(cand_panel, cand_fio2, sample, spo2_track):
                continue
            chosen_idx = idx
            t_abg = t_cand
            panel = cand_panel
            fio2 = cand_fio2
            etco2 = _finite_median(held(load(tracks["Primus/ETCO2"]), sample, 30.0))
            tv = _finite_median(held(load(tracks["Primus/TV"]), sample, 30.0))
            rr = _finite_median(held(load(tracks["Primus/RR_CO2"]), sample, 30.0))
            peep = _finite_median(held(load(tracks["Primus/PEEP_MBAR"]), sample, 30.0)) * CM_PER_MBAR
            break
        if chosen_idx is None:
            raise Excluded("suspected venous blood gas")

        obs_po2 = panel["po2"]
        obs_pco2 = panel["pco2"]
        obs_ph = panel["ph"]
        obs_hco3 = panel.get("hco3")
        obs_hct = panel.get("hct")
        obs_glu = panel.get("gluc")
        obs_lac = panel.get("lac")
        if not (
            np.isfinite(fio2) and 21.0 <= fio2 <= 100.0
            and np.isfinite(etco2) and 18.0 <= etco2 <= 65.0
            and np.isfinite(tv) and 200.0 <= tv <= 1000.0
            and np.isfinite(rr) and 6.0 <= rr <= 30.0
            and np.isfinite(peep) and 0.0 <= peep <= 16.0 * CM_PER_MBAR
        ):
            raise Excluded("incomplete ventilator readings around ABG")

        # Determine preoperative glucose from preop labs when available.
        preop_glus = [v for t, nm, v in lab_entries if nm == "gluc" and t < anestart and 55.0 <= v <= 300.0]
        preop_glu = float(preop_glus[-1]) if preop_glus else None
        preop_hb = optional_float(case, "preop_hb")

        patient = patient_from_case(case)
        if preop_glu is not None:
            patient.baseline_glucose = preop_glu

        duration_h = max(0.5, (aneend - anestart) / 3600.0)
        cryst_opt = optional_float(case, "intraop_crystalloid")
        cryst_rate = (1.0 * patient.weight) if cryst_opt is None else (cryst_opt / duration_h)
        colloid_rate_min = amount(case, "intraop_colloid") / duration_h / 60.0
        raw_ebl = optional_float(case, "intraop_ebl")
        ebl_recorded = raw_ebl is not None
        ebl = raw_ebl if raw_ebl is not None else 0.0
        bleed_rate = ebl / max(1.0, (opend - opstart) / 60.0) if ebl > 0 else 0.0

        maint_type = "tiva" if "Orchestra/PPF20_RATE" in tracks else "balanced"
        eng = SimulationEngine(
            patient,
            SimulationConfig(
                mode="steady_state",
                maint_type=maint_type,
                dt=2.0,
                rng_seed=1,
                maintenance_fluid_ml_hr=cryst_rate,
            ),
        )
        eng.start()
        eng.set_vent_settings(rr=rr, vt=tv / 1000.0, peep=peep, ie="1:2", mode="VCV")
        # Trim high-FGF (12 L/min) fresh-gas O2 so Y-piece inspired FiO2 matches
        # recorded Primus/FIO2 after vaporizer and circle O2-uptake dilution.
        f_o2 = float(np.clip(fio2 / 100.0, 0.21, 1.0))
        fgf_o2 = f_o2
        air_l = 12.0 * max(0.0, (1.0 - fgf_o2) / 0.79)
        eng.set_fgf(12.0 - air_l, air_l, 0.0)

        raw_elapsed_s = float(t_abg - anestart)
        elapsed_s = float(np.clip(raw_elapsed_s, 600.0, 21600.0))
        incision_s = float(max(0.0, opstart - anestart))
        is_lap = case.get("approach") in ("Videoscopic", "Robotic")
        surg_started = False
        steps = max(1, round(elapsed_s / 2.0))
        for step_idx in range(steps):
            if step_idx > 0 and step_idx % 900 == 0:
                eng.refill_vaporizer()
            if not surg_started and step_idx * 2.0 >= incision_s:
                eng.start_disturbance("stim_sustained_surgery")
                if is_lap:
                    eng.start_pneumoperitoneum(DEFAULT_IAP_MMHG)
                if bleed_rate > 0.0:
                    eng.start_hemorrhage(bleed_rate)
                surg_started = True
            if colloid_rate_min > 0.0:
                eng.hemo.add_volume(colloid_rate_min * (2.0 / 60.0), label="colloid")
            step_headless(eng, 2.0)
            fgf_o2 = float(np.clip(fgf_o2 + 0.10 * (f_o2 - eng.state.fio2), 0.21, 1.0))
            air_l = 12.0 * max(0.0, (1.0 - fgf_o2) / 0.79)
            eng.set_fgf(12.0 - air_l, air_l, 0.0)

        abg = eng.draw_blood_gas()
        mod_po2 = float(abg.pao2)
        mod_pco2 = float(abg.pa_co2)
        mod_etco2 = float(eng.state.etco2)
        mod_ph = float(abg.ph)
        mod_hco3 = float(abg.hco3)
        mod_hb = float(eng.state.hb_g_dl)
        mod_glu = float(eng.state.glucose)
        mod_lac = float(eng.state.lactate)
        sim_blood_out_ml = float(eng.hemo.total_blood_out_ml)
        expected_ebl_to_abg_ml = float(bleed_rate * max(0.0, (elapsed_s - incision_s) / 60.0))

        # Serial intraoperative ABG2 - ABG1 hemodilution check (free of posture/analyzer shift).
        obs_hb_est = (obs_hct / 3.0) if (obs_hct is not None and 15.0 <= obs_hct <= 60.0) else None
        obs_serial_dhb: float | None = None
        mod_serial_dhb: float | None = None
        serial_dt_min: float | None = None
        if obs_hb_est is not None and raw_elapsed_s <= 21600.0:
            next_abg: tuple[float, float] | None = None
            for t2, p2 in plausible_abgs[chosen_idx + 1 :]:
                if (
                    "hct" not in p2
                    or not (15.0 <= p2["hct"] <= 60.0)
                    or (t2 - t_abg) < 900.0
                    or (t2 - anestart) > 21600.0
                ):
                    continue
                sample2 = np.arange(t2 - 180.0, t2 + 1.0, 5.0)
                fio2_2 = _finite_median(held(load(tracks["Primus/FIO2"]), sample2, 30.0))
                if _is_suspected_vbg(p2, fio2_2, sample2, spo2_track):
                    continue
                next_abg = (t2, p2["hct"] / 3.0)
                break
            if next_abg is not None:
                t_abg2, obs_hb2_est = next_abg
                extra_s = max(0.0, float((t_abg2 - anestart) - elapsed_s))
                extra_steps = round(extra_s / 2.0)
                for extra_idx in range(extra_steps):
                    if extra_idx > 0 and extra_idx % 900 == 0:
                        eng.refill_vaporizer()
                    if colloid_rate_min > 0.0:
                        eng.hemo.add_volume(colloid_rate_min * (2.0 / 60.0), label="colloid")
                    step_headless(eng, 2.0)
                obs_serial_dhb = float(obs_hb2_est - obs_hb_est)
                mod_serial_dhb = float(eng.state.hb_g_dl - mod_hb)
                serial_dt_min = round(float(t_abg2 - t_abg) / 60.0, 1)
    except Excluded as error:
        return {**row, "exclusion": str(error)}

    return {
        **row,
        "age": float(patient.age),
        "bmi": round(float(patient.bmi), 2),
        "fio2": round(fio2, 1),
        "peep": round(peep, 1),
        "elapsed_min": round(elapsed_s / 60.0, 1),
        "raw_elapsed_min": round(raw_elapsed_s / 60.0, 1),
        "time_clipped": bool(raw_elapsed_s > 21600.0),
        "ebl_ml": raw_ebl,
        "ebl_recorded": ebl_recorded,
        "expected_ebl_to_abg_ml": round(expected_ebl_to_abg_ml, 1),
        "sim_blood_out_ml": round(sim_blood_out_ml, 1),
        "obs_po2": obs_po2,
        "mod_po2": mod_po2,
        "obs_grad_co2": obs_pco2 - etco2,
        "mod_grad_co2": mod_pco2 - mod_etco2,
        "obs_ph": obs_ph,
        "mod_ph": mod_ph,
        "obs_hco3": obs_hco3,
        "mod_hco3": mod_hco3,
        "preop_hb": preop_hb,
        "obs_hb_est": obs_hb_est,
        "mod_hb": mod_hb,
        "obs_serial_dhb": obs_serial_dhb,
        "mod_serial_dhb": mod_serial_dhb,
        "serial_dt_min": serial_dt_min,
        "preop_glu": preop_glu,
        "obs_glu": obs_glu if (obs_glu is not None and 40.0 <= obs_glu <= 400.0) else None,
        "mod_glu": mod_glu,
        "obs_lac": obs_lac if (obs_lac is not None and 0.1 <= obs_lac <= 15.0) else None,
        "mod_lac": mod_lac,
    }


def report(data: dict[str, Any], settings: dict[str, Any]) -> str:
    rng = np.random.default_rng(settings["seed"])
    rows = data["rows"]
    lines = report_header("VitalDB intraoperative ABGs, hemodilution, and glucose", settings) + [
        "First settled intraoperative ABG and chemistry panel at least 5 min after incision, excluding thoracic surgery and one-lung ventilation, RBC/FFP transfusion, and EBL over 500 mL. Driven by recorded FiO2, PEEP, TV, RR, preop Hb and glucose, fluids, and EBL. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.",
        "",
        f"Retained TIVA/Sevo candidates with lab rows: {data['eligible']}. Analyzed with valid ABG + vent: {len(rows)}.", "",
        "## Oxygenation (PaO2, mmHg; predicted minus measured)", "",
        "| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error, mmHg (95% CI) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for label, g in [
        ("All ABGs", rows),
        ("Age under 50", [r for r in rows if r["age"] < 50]),
        ("Age 50-69", [r for r in rows if 50 <= r["age"] < 70]),
        ("Age 70 and over", [r for r in rows if r["age"] >= 70]),
        ("BMI under 25", [r for r in rows if r["bmi"] < 25]),
        ("BMI 25 and over", [r for r in rows if r["bmi"] >= 25]),
        ("PEEP <= 2 cmH₂O", [r for r in rows if r["peep"] <= 2.0]),
        ("PEEP >= 4 cmH₂O", [r for r in rows if r["peep"] >= 4.0]),
        ("FiO2 <= 50% (routine)", [r for r in rows if r["fio2"] <= 50.0]),
        ("FiO2 > 50% (elevated)", [r for r in rows if r["fio2"] > 50.0]),
    ]:
        if len(g) < 3:
            continue
        lines.append(
            f"| {label} | {len(g)} | {float(np.median([r['fio2'] for r in g])):.0f} | "
            f"{float(np.median([r['obs_po2'] for r in g])):.0f} | "
            f"{float(np.median([r['mod_po2'] for r in g])):.0f} | "
            f"{mean_ci([r['mod_po2'] - r['obs_po2'] for r in g], rng, include_n=False)} |"
        )

    lines += [
        "", "## PaCO2 - EtCO2 gradient (mmHg)", "",
        "| Subgroup | n | Measured gradient | Predicted gradient | Error (95% CI) |",
        "|---|---:|---:|---:|---|",
    ]
    for label, g in [
        ("All ABGs", rows),
        ("Open", [r for r in rows if r["approach"] == "Open"]),
        ("Videoscopic/Robotic", [r for r in rows if r["approach"] in ("Videoscopic", "Robotic")]),
        ("Age under 60", [r for r in rows if r["age"] < 60]),
        ("Age 60 and over", [r for r in rows if r["age"] >= 60]),
    ]:
        if len(g) < 3:
            continue
        lines.append(
            f"| {label} | {len(g)} | {float(np.median([r['obs_grad_co2'] for r in g])):.1f} | "
            f"{float(np.median([r['mod_grad_co2'] for r in g])):.1f} | "
            f"{mean_ci([r['mod_grad_co2'] - r['obs_grad_co2'] for r in g], rng, include_n=False)} |"
        )

    lines += ["", "## Acid-base, hemodilution Hb, and glucose", ""]
    lines.append(
        f"- **pH** (n={len(rows)}): median measured {float(np.median([r['obs_ph'] for r in rows])):.3f} vs "
        f"predicted {float(np.median([r['mod_ph'] for r in rows])):.3f}, "
        f"mean error {mean_ci([r['mod_ph'] - r['obs_ph'] for r in rows], rng, digits=3, include_n=False)}."
    )
    hco3_r = [r for r in rows if r.get("obs_hco3") is not None]
    if hco3_r:
        lines.append(
            f"- **HCO3-** (n={len(hco3_r)}): median measured {float(np.median([r['obs_hco3'] for r in hco3_r])):.1f} vs "
            f"predicted {float(np.median([r['mod_hco3'] for r in hco3_r])):.1f} mmol/L, "
            f"mean error {mean_ci([r['mod_hco3'] - r['obs_hco3'] for r in hco3_r], rng, include_n=False)}."
        )
    hb_r = [r for r in rows if r.get("preop_hb") is not None and r.get("obs_hb_est") is not None]
    if hb_r:
        obs_dhb = [r["obs_hb_est"] - r["preop_hb"] for r in hb_r]
        mod_dhb = [r["mod_hb"] - r["preop_hb"] for r in hb_r]
        err_dhb = [m - o for m, o in zip(mod_dhb, obs_dhb, strict=True)]
        lines.append(
            f"- **Hemodilution dHb** (Hct/3 minus preop Hb, n={len(hb_r)}): "
            f"mean measured {mean_ci(obs_dhb, rng, digits=2, include_n=False)} vs "
            f"predicted {mean_ci(mod_dhb, rng, digits=2, include_n=False)} g/dL, "
            f"paired error {mean_ci(err_dhb, rng, digits=2, include_n=False)} g/dL."
        )
        for sub_label, sub_rows in (
            ("EBL recorded (> 0 mL)", [r for r in hb_r if r.get("ebl_recorded") and (r.get("ebl_ml") or 0.0) > 0.0]),
            ("EBL recorded (explicit 0 mL)", [r for r in hb_r if r.get("ebl_recorded") and r.get("ebl_ml") == 0.0]),
            ("EBL missing (unrecorded in VitalDB)", [r for r in hb_r if not r.get("ebl_recorded")]),
        ):
            if not sub_rows:
                continue
            s_obs = [r["obs_hb_est"] - r["preop_hb"] for r in sub_rows]
            s_mod = [r["mod_hb"] - r["preop_hb"] for r in sub_rows]
            s_err = [m - o for m, o in zip(s_mod, s_obs, strict=True)]
            lines.append(
                f"  - {sub_label} (n={len(sub_rows)}): measured {mean_ci(s_obs, rng, digits=2, include_n=False)}, "
                f"predicted {mean_ci(s_mod, rng, digits=2, include_n=False)}, "
                f"paired error {mean_ci(s_err, rng, digits=2, include_n=False)} g/dL."
            )
        bleed_rows = [r for r in hb_r if r.get("expected_ebl_to_abg_ml", 0.0) > 0.0]
        if bleed_rows:
            ratios = [r["sim_blood_out_ml"] / r["expected_ebl_to_abg_ml"] for r in bleed_rows]
            lines.append(
                f"  - Simulated hemorrhage fidelity (n={len(bleed_rows)} bleeding cases): "
                f"median actual/prescribed blood loss to ABG = {float(np.median(ratios)):.3f} "
                f"(mean {float(np.mean(ratios)):.3f}, min {float(np.min(ratios)):.3f})."
            )
    ser_r = [r for r in rows if r.get("obs_serial_dhb") is not None and r.get("mod_serial_dhb") is not None]
    if ser_r:
        ser_obs = [r["obs_serial_dhb"] for r in ser_r]
        ser_mod = [r["mod_serial_dhb"] for r in ser_r]
        ser_err = [m - o for m, o in zip(ser_mod, ser_obs, strict=True)]
        med_dt = float(np.median([r["serial_dt_min"] for r in ser_r]))
        lines.append(
            f"- **Serial intraoperative dHb (ABG2 - ABG1, >=15 min apart)** (n={len(ser_r)}, median dt {med_dt:.0f} min): "
            f"measured {mean_ci(ser_obs, rng, digits=2, include_n=False)} vs "
            f"predicted {mean_ci(ser_mod, rng, digits=2, include_n=False)} g/dL, "
            f"paired error {mean_ci(ser_err, rng, digits=2, include_n=False)} g/dL."
        )
    abg_cbc = data.get("abg_cbc_bias")
    if abg_cbc and abg_cbc.get("n_pairs", 0) > 0:
        subj_means = abg_cbc.get("subject_means_g_dl") or abg_cbc["case_means_g_dl"]
        n_subj = abg_cbc.get("n_subjects", abg_cbc["n_cases"])
        lines.append(
            f"- **Separate VitalDB analyzer offset check (strict 1-to-1 intraop ABG Hct/3 minus CBC Hb within 10 min; non-overlapping cohort)**: "
            f"{abg_cbc['n_pairs']} pairs across {abg_cbc['n_cases']} cases ({n_subj} unique subjects), "
            f"pair mean {abg_cbc['pair_mean_g_dl']:+.2f} g/dL, "
            f"subject mean {mean_ci(subj_means, rng, digits=2, include_n=False)} g/dL."
        )
    glu_r = [r for r in rows if r.get("preop_glu") is not None and r.get("obs_glu") is not None]
    if glu_r:
        obs_dg = [r["obs_glu"] - r["preop_glu"] for r in glu_r]
        mod_dg = [r["mod_glu"] - r["preop_glu"] for r in glu_r]
        lines.append(
            f"- **Intraoperative dGlucose** (intraop minus preop, n={len(glu_r)}): "
            f"mean measured {mean_ci(obs_dg, rng, include_n=False)} vs "
            f"predicted {mean_ci(mod_dg, rng, include_n=False)} mg/dL."
        )
    lac_r = [r for r in rows if r.get("obs_lac") is not None]
    if lac_r:
        lines.append(
            f"- **Lactate** (n={len(lac_r)}): median measured {float(np.median([r['obs_lac'] for r in lac_r])):.2f} vs "
            f"predicted {float(np.median([r['mod_lac'] for r in lac_r])):.2f} mmol/L."
        )

    return "\n".join(lines + report_footer(data["exclusions"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    vitaldb_data.CACHE = args.cache

    tiva_ids = {int(r["caseid"]) for r in json.loads((args.results_dir / "vitaldb_tiva.json").read_text())["rows"]}
    sevo_ids = {int(r["caseid"]) for r in json.loads((args.results_dir / "vitaldb_sevo.json").read_text())["rows"]}
    keep = tiva_ids | sevo_ids
    labs_by_case = load_labs(args.cache, keep)
    candidates = [
        (c, tr, labs_by_case[int(c["caseid"])])
        for c, tr in domain_cases(
            (),
            open_supine_only=False,
            eligible_fn=lambda c, _t: int(c["caseid"]) in labs_by_case,
            cache=args.cache,
        )
    ]
    results = run_hemo_pool(evaluate, candidates, 1.0, args.workers, {}, args.cache)
    rows = [r for r in results if "exclusion" not in r]
    exclusions = [r for r in results if "exclusion" in r]
    abg_cbc_bias = compute_intraop_abg_cbc_bias(
        args.cache,
        exclude_caseids={int(r["caseid"]) for r in rows},
        exclude_subjectids={int(r["subjectid"]) for r in rows},
    )
    data = dict(eligible=len(candidates), rows=rows, exclusions=exclusions, abg_cbc_bias=abg_cbc_bias)
    settings = dict(generated=datetime.now(UTC).date().isoformat(), seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    md_path = args.output / "vitaldb_labs.md"
    json_path = args.output / "vitaldb_labs.json"
    md_path.write_text(report(data, settings) + "\n")
    write_json_atomic(json_path, {"settings": settings, **data})
    print(f"Report: {md_path} (retained {len(rows)}/{len(candidates)}, excl {dict(Counter(r['exclusion'] for r in exclusions))})", flush=True)


if __name__ == "__main__":
    main()
