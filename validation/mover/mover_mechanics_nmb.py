"""External MOVER validation of respiratory mechanics (PIP) and neuromuscular block (TOF).

Uses UCI Health EPIC `Extra` flowsheet measurements under frozen AnaSim parameters:
  1. Intraoperative peak inspiratory pressure (`PIP Observed`) driven by recorded
     tidal volume, respiratory rate, and PEEP across BMI strata in open supine surgeries
     and laparoscopic/robotic surgeries (with AnaSim's 14 mmHg CO2 pneumoperitoneum model).
  2. Intraoperative qualitative train-of-four counts (`TOF (x / 4)`) across unique-MRN
     pure-rocuronium cases replayed with exact MAR rocuronium, sugammadex, and neostigmine
     boluses, preoperative CrCl, and time-varying recorded end-tidal sevoflurane (`SEV ET`).
"""

from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.monitors.neuromuscular import DETECTION_THRESHOLD
from anasim.patient.pd import TOFModel
from anasim.patient.pk_models import NeostigminePK, RocuroniumPK
from anasim.patient.volatile_pk import VolatilePK
from anasim.physiology.pneumoperitoneum import DEFAULT_IAP_MMHG
from validation.mover.mover_data import (
    CACHE_DIR,
    DEFAULT_MOVER_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE,
    _duckdb,
    _emr_csv,
    fmt_mean_ci,
    load_cohort,
    load_flowsheet_subset,
    load_meds_for_logs,
    mean_ci,
    patient_from_mover,
    sec_from,
    utc_date,
    write_results,
)
from validation.vitaldb.vitaldb_replay import step_headless

_TOF_FRAC_RE = re.compile(r"^\s*(\d)\s*/\s*4\s*$")


def _parse_tof_count(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip()
    m = _TOF_FRAC_RE.match(s)
    if m:
        c = int(m.group(1))
        return c if 0 <= c <= 4 else None
    try:
        v = float(s)
    except ValueError:
        return None
    if 0.0 <= v <= 4.0 and abs(v - round(v)) < 1e-6:
        return round(v)
    return None


def _model_tof_count(tof_pd: Any, mac_sevo: float, neo_ce: float) -> tuple[int, float]:
    tof_pct = float(tof_pd.compute_tof_from_ce(tof_pd.ce, mac_sevo, 0.0, neostigmine_ce=neo_ce))
    ratio = max(0.0, min(1.0, tof_pct / 100.0))
    t1 = 1.0 - float(tof_pd.twitch_block(tof_pd.ce_t1, mac_sevo, 0.0, neostigmine_ce=neo_ce))
    t1 = max(0.0, min(1.0, t1))
    responses = [t1 * (ratio ** (i / 3.0)) for i in range(4)]
    count = sum(1 for r in responses if r >= DETECTION_THRESHOLD)
    return count, tof_pct


def _other_nmba_log_ids(mover_dir: Path, log_ids: list[str]) -> set[str]:
    """Identify encounters receiving non-rocuronium NMBAs (vec/cis/atracurium/pancuronium)."""
    if not log_ids:
        return set()
    try:
        meds_csv = _emr_csv(mover_dir, "patient_medications.csv")
    except FileNotFoundError:
        return set()
    con = _duckdb().connect()
    con.execute("CREATE TEMP TABLE ids AS SELECT unnest(?::VARCHAR[]) AS LOG_ID", [list(log_ids)])
    sql_path = str(meds_csv).replace("'", "''")
    rows = con.execute(
        f"""
        SELECT DISTINCT trim(m.LOG_ID)
        FROM read_csv('{sql_path}', header=true, all_varchar=true, ignore_errors=true, strict_mode=false) m
        SEMI JOIN ids ON trim(m.LOG_ID) = ids.LOG_ID
        WHERE lower(coalesce(m.MEDICATION_NM, '')) SIMILAR TO '.*(vecuronium|cisatracurium|atracurium|pancuronium|mivacurium).*'
        """
    ).fetchall()
    return {str(r[0]) for r in rows}


def _eval_pip_case(payload: dict[str, Any]) -> dict[str, Any]:
    r = payload["row"]
    vent_mode = str(payload.get("vent_mode", "VCV"))
    rec_vent_mode = str(payload.get("rec_vent_mode", ""))

    def _run_mode(mode_name: str) -> tuple[float, float, float]:
        patient = patient_from_mover(r, baseline_map=90.0, baseline_hr=70.0, use_preop_labs=False)
        eng = SimulationEngine(
            patient,
            SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, rng_seed=1),
        )
        eng.start()
        eng.set_vent_settings(
            rr=payload["rr"],
            vt=payload["vt_ml"] / 1000.0,
            peep=payload["peep"],
            ie="1:2",
            mode=mode_name,
        )
        for _ in range(60):
            step_headless(eng, 2.0)
        p_open = float(eng.state.paw_peak)
        p_plat = float(eng.state.paw_plat)
        p_pneumo = p_open
        if payload["is_lap"]:
            eng.start_pneumoperitoneum(DEFAULT_IAP_MMHG)
            for _ in range(120):
                step_headless(eng, 2.0)
            p_pneumo = float(eng.state.paw_peak)
        return p_open, p_plat, p_pneumo

    pip_open, pplat_open, pip_pneumo = _run_mode(vent_mode)
    # When Vent Mode is unrecorded, also evaluate PCV-VG so sensitivity to the missing mode is reported explicitly.
    if not rec_vent_mode:
        pip_open_alt, _, pip_pneumo_alt = _run_mode("PCV-VG")
    else:
        pip_open_alt, pip_pneumo_alt = pip_open, pip_pneumo

    bmi = float(r["weight_kg"]) / ((float(r["height_cm"]) / 100.0) ** 2)
    return {
        "log_id": payload["log_id"],
        "bmi": bmi,
        "vt_ml": payload["vt_ml"],
        "rr": payload["rr"],
        "peep": payload["peep"],
        "vent_mode": vent_mode,
        "rec_vent_mode": rec_vent_mode,
        "position_group": str(payload.get("position_group", "Other")),
        "pip_obs": payload["pip_obs"],
        "pip_open": pip_open,
        "pplat_open": pplat_open,
        "pip_pneumo": pip_pneumo,
        "pip_open_pcvvg_sens": pip_open_alt,
        "pip_pneumo_pcvvg_sens": pip_pneumo_alt,
        "is_lap": payload["is_lap"],
        "is_supine": payload["is_supine"],
    }


def _run_pip_validation(
    cohort: list[dict[str, Any]],
    *,
    mover_dir: Path,
    max_open: int,
    max_lap: int,
    workers: int,
) -> dict[str, Any]:
    elig = [
        r for r in cohort
        if not r.get("has_cpb")
        and not r.get("has_olv")
        and not r.get("has_lma")
        and not r.get("copd")
        and (r.get("t_intubation") or r.get("t_induction")) is not None
        and (r.get("t_emergence") or r.get("t_an_stop")) is not None
    ]
    open_cands = [r for r in elig if r.get("approach") == "Open"][: max_open * 3]
    lap_cands = [r for r in elig if r.get("approach") == "Laparoscopic or robotic"][: max_lap * 3]
    by_id = {str(r["log_id"]): r for r in open_cands + lap_cands}
    cand_ids = list(by_id.keys())

    vent_names = [
        "Exhaled TV (ml)",
        "SET TV",
        "Set Resp Rate",
        "Set PEEP",
        "PIP Observed",
        "Patient Position",
        "Table Position",
        "Expired Min Volume (MV)",
    ]
    v_map = load_flowsheet_subset("Extra", cand_ids, vent_names, mover_dir=mover_dir)
    mode_map = load_flowsheet_subset("Vent", cand_ids, ["Vent Mode"], mover_dir=mover_dir)

    open_jobs: list[dict[str, Any]] = []
    lap_jobs: list[dict[str, Any]] = []
    for lid in cand_ids:
        r = by_id[lid]
        is_lap = r.get("approach") == "Laparoscopic or robotic"
        if is_lap and len(lap_jobs) >= max_lap:
            continue
        if (not is_lap) and len(open_jobs) >= max_open:
            continue
        pts = v_map.get(lid, [])
        if not pts:
            continue
        pos_vals = [val.strip() for _, nm, val in pts if nm == "Patient Position" and val]
        table_vals = [val.strip() for _, nm, val in pts if nm == "Table Position" and val]
        pos_raw = max(sorted(set(pos_vals)), key=pos_vals.count) if pos_vals else ""
        table_raw = max(sorted(set(table_vals)), key=table_vals.count) if table_vals else ""
        pos = pos_raw.lower()
        table = table_raw.lower()
        combined_pos = f"{pos} {table}".strip()
        is_rev_trend = "reverse" in combined_pos
        is_trend = ("trendelenb" in combined_pos) and not is_rev_trend
        is_supine = (
            ("supine" in pos)
            and ("trendelenb" not in combined_pos)
            and ("lithotomy" not in combined_pos)
            and ("reverse" not in combined_pos)
        )
        if is_rev_trend:
            position_group = "Reverse Trendelenburg"
        elif is_trend:
            position_group = "Trendelenburg"
        elif is_supine:
            position_group = "Supine"
        elif combined_pos:
            position_group = "Other position"
        else:
            position_group = "Uncharted"
        # Restrict open arm to verified supine position for clean baseline compliance validation.
        if (not is_lap) and (not is_supine):
            continue

        t_ind = r.get("t_intubation") or r.get("t_induction")
        t_stop = r.get("t_emergence") or r.get("t_an_stop")
        if t_ind is None or t_stop is None:
            continue
        dur_s = sec_from(t_stop, t_ind)
        if dur_s < 2400.0:
            continue
        lo_s, hi_s = 0.25 * dur_s, 0.75 * dur_s

        mode_events = sorted(
            (sec_from(ts, t_ind), val.strip())
            for ts, _, val in mode_map.get(lid, [])
            if val and val.strip()
        )
        # Causal step-function / time-weighted dominant mode over [lo_s, hi_s],
        # seeded from the last recorded Vent Mode at dt <= lo_s.
        cur_mode: str | None = None
        in_win_modes: list[tuple[float, str]] = []
        for dt_m, m_val in mode_events:
            if dt_m <= lo_s:
                cur_mode = m_val
            elif dt_m < hi_s:
                in_win_modes.append((dt_m, m_val))
        mode_dur: dict[str, float] = defaultdict(float)
        cur_t = lo_s
        for dt_m, m_val in in_win_modes:
            if cur_mode is not None and dt_m > cur_t:
                mode_dur[cur_mode] += dt_m - cur_t
            cur_mode = m_val
            cur_t = dt_m
        if cur_mode is not None and hi_s > cur_t:
            mode_dur[cur_mode] += hi_s - cur_t
        if not mode_dur:
            at_hi = [m_val for dt_m, m_val in mode_events if dt_m == hi_s]
            if at_hi:
                mode_dur[at_hi[-1]] = 0.0
        rec_vent_mode = max(sorted(mode_dur), key=lambda m: mode_dur[m]) if mode_dur else ""
        mode_norm = rec_vent_mode.upper().replace("_", "-").strip()
        if mode_norm in ("SPONT", "PSP"):
            continue
        is_decel_flow = (
            mode_norm.startswith(("PC", "PRVC", "VC+", "APV", "AUTOFLOW", "PRESSURE"))
            or "-PC" in mode_norm
            or "PCV" in mode_norm
            or "PRVC" in mode_norm
            or "VG" in mode_norm
        )
        vent_mode = "PCV-VG" if is_decel_flow else "VCV"

        buckets: dict[str, list[float]] = {
            k: [] for k in ("Exhaled TV (ml)", "SET TV", "Set Resp Rate", "Set PEEP", "PIP Observed", "Expired Min Volume (MV)")
        }
        for ts, nm, val in pts:
            if nm not in buckets:
                continue
            dt = sec_from(ts, t_ind)
            if not (lo_s <= dt <= hi_s):
                continue
            try:
                fv = float(val)
            except ValueError:
                continue
            if nm in ("Exhaled TV (ml)", "SET TV") and 200.0 <= fv <= 1200.0:
                buckets[nm].append(fv)
            elif nm == "Set Resp Rate" and 6.0 <= fv <= 30.0:
                buckets[nm].append(fv)
            elif nm == "Set PEEP" and 0.0 <= fv <= 18.0:
                buckets[nm].append(fv)
            elif nm == "PIP Observed" and 8.0 <= fv <= 55.0:
                buckets[nm].append(fv)
            elif nm == "Expired Min Volume (MV)" and 2.0 <= fv <= 16.0:
                buckets[nm].append(fv)

        tv_vals = buckets["Exhaled TV (ml)"] if len(buckets["Exhaled TV (ml)"]) >= 5 else buckets["SET TV"]
        if len(tv_vals) < 5 or len(buckets["Set PEEP"]) < 5 or len(buckets["PIP Observed"]) < 5:
            continue
        vt_ml = float(np.median(tv_vals))
        if len(buckets["Set Resp Rate"]) >= 5:
            rr = float(np.median(buckets["Set Resp Rate"]))
        elif len(buckets["Expired Min Volume (MV)"]) >= 5:
            rr = float(np.clip(np.median(buckets["Expired Min Volume (MV)"]) * 1000.0 / vt_ml, 6.0, 30.0))
        else:
            continue
        job = {
            "log_id": lid,
            "row": r,
            "vt_ml": vt_ml,
            "rr": rr,
            "peep": float(np.median(buckets["Set PEEP"])),
            "pip_obs": float(np.median(buckets["PIP Observed"])),
            "vent_mode": vent_mode,
            "rec_vent_mode": rec_vent_mode,
            "position_group": position_group,
            "is_lap": is_lap,
            "is_supine": is_supine,
        }
        if is_lap:
            lap_jobs.append(job)
        else:
            open_jobs.append(job)

    jobs = open_jobs + lap_jobs
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        res = list(ex.map(_eval_pip_case, jobs, chunksize=16))

    def _summarize_group(items: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
        if not items:
            nan_ci = [float("nan"), float("nan"), float("nan")]
            return {
                "n": 0,
                "obs_med": float("nan"),
                "obs_mean": float("nan"),
                "mod_med": float("nan"),
                "mod_mean": float("nan"),
                "bias_ci": nan_ci,
                "mae_ci": nan_ci,
                "r": float("nan"),
                "vt_med": float("nan"),
                "rr_med": float("nan"),
                "peep_med": float("nan"),
            }
        obs = np.array([x["pip_obs"] for x in items], dtype=float)
        mod = np.array([x[pred_key] for x in items], dtype=float)
        err = mod - obs
        r_val = float(np.corrcoef(obs, mod)[0, 1]) if len(items) >= 3 and np.std(obs) > 0 and np.std(mod) > 0 else float("nan")
        return {
            "n": len(items),
            "obs_med": float(np.median(obs)),
            "obs_mean": float(np.mean(obs)),
            "mod_med": float(np.median(mod)),
            "mod_mean": float(np.mean(mod)),
            "bias_ci": list(mean_ci(err)),
            "mae_ci": list(mean_ci(np.abs(err))),
            "r": r_val,
            "vt_med": float(np.median([x["vt_ml"] for x in items])),
            "rr_med": float(np.median([x["rr"] for x in items])),
            "peep_med": float(np.median([x["peep"] for x in items])),
        }

    bmi_strata = [
        ("BMI under 25", 0.0, 25.0),
        ("BMI 25-29.9", 25.0, 30.0),
        ("BMI 30-34.9", 30.0, 35.0),
        ("BMI 35-39.9", 35.0, 40.0),
        ("BMI 40 and over", 40.0, 999.0),
    ]

    open_res = [x for x in res if not x["is_lap"]]
    lap_res = [x for x in res if x["is_lap"]]

    open_groups: dict[str, Any] = {
        "All open supine": _summarize_group(open_res, "pip_open"),
        "All open supine (PCV-VG when mode missing)": _summarize_group(open_res, "pip_open_pcvvg_sens"),
    }
    open_known = [x for x in open_res if x["rec_vent_mode"]]
    if len(open_known) >= 5:
        open_groups["Recorded vent mode present"] = _summarize_group(open_known, "pip_open")
    open_missing = [x for x in open_res if not x["rec_vent_mode"]]
    if len(open_missing) >= 5:
        open_groups["Recorded vent mode missing (assumed VCV)"] = _summarize_group(open_missing, "pip_open")
        open_groups["Recorded vent mode missing (assumed PCV-VG)"] = _summarize_group(open_missing, "pip_open_pcvvg_sens")
    for lbl, lo, hi in bmi_strata:
        sub = [x for x in open_res if lo <= x["bmi"] < hi]
        if len(sub) >= 5:
            open_groups[lbl] = _summarize_group(sub, "pip_open")

    lap_groups: dict[str, Any] = {
        "All laparoscopic (with pneumo 14 mmHg)": _summarize_group(lap_res, "pip_pneumo"),
        "All laparoscopic (PCV-VG when mode missing)": _summarize_group(lap_res, "pip_pneumo_pcvvg_sens"),
        "All laparoscopic (open baseline, no pneumo)": _summarize_group(lap_res, "pip_open"),
    }
    lap_known = [x for x in lap_res if x["rec_vent_mode"]]
    if len(lap_known) >= 5:
        lap_groups["Recorded vent mode present"] = _summarize_group(lap_known, "pip_pneumo")
    for pos_lbl in ("Supine", "Trendelenburg", "Reverse Trendelenburg", "Other position", "Uncharted"):
        sub = [x for x in lap_res if x.get("position_group") == pos_lbl]
        if len(sub) >= 5:
            lap_groups[f"Position: {pos_lbl}"] = _summarize_group(sub, "pip_pneumo")
    for lbl, lo, hi in bmi_strata:
        sub = [x for x in lap_res if lo <= x["bmi"] < hi]
        if len(sub) >= 5:
            lap_groups[lbl] = _summarize_group(sub, "pip_pneumo")

    lap_shift_obs = (
        float(np.mean([x["pip_obs"] for x in lap_res]) - np.mean([x["pip_obs"] for x in open_res]))
        if open_res and lap_res
        else float("nan")
    )
    lap_shift_mod = (
        float(np.mean([x["pip_pneumo"] for x in lap_res]) - np.mean([x["pip_open"] for x in open_res]))
        if open_res and lap_res
        else float("nan")
    )

    return {
        "n_open_supine": len(open_res),
        "n_laparoscopic": len(lap_res),
        "iap_mmhg": float(DEFAULT_IAP_MMHG),
        "lap_minus_open_obs_cmh2o": lap_shift_obs,
        "lap_minus_open_mod_cmh2o": lap_shift_mod,
        "open_supine": open_groups,
        "laparoscopic": lap_groups,
    }


def _eval_tof_case(payload: dict[str, Any]) -> dict[str, Any]:
    r = payload["row"]
    nmb_events = payload["nmb_events"]  # [(sec, drug, mg)]
    tof_obs = payload["tof_obs"]        # [(sec, count)]
    g_sec = np.asarray(payload["g_sec"], dtype=float)
    g_val = np.asarray(payload["g_val"], dtype=float)
    roc_secs = payload["roc_secs"]
    first_sug_s = float(payload["first_sug_s"])
    first_neo_s = float(payload["first_neo_s"])
    first_rev_s = min(first_sug_s, first_neo_s)
    first_roc_mg_kg = float(payload["first_roc_mg_kg"])

    patient = patient_from_mover(r, baseline_map=90.0, baseline_hr=70.0, use_preop_labs=True)
    roc_pk = RocuroniumPK(patient)
    neo_pk = NeostigminePK(patient)
    tof_pd = TOFModel(patient)
    has_sevo = g_sec.size > 0
    mac_age = VolatilePK(
        patient,
        "Sevoflurane",
        lambda_b_g=0.686,
        lambda_t_b_vrg=1.70,
        mac_40=1.80,
    ).mac_age if has_sevo else 1.0

    def sevo_mac_at(t_s: float) -> float:
        if not has_sevo:
            return 0.0
        idx = int(np.searchsorted(g_sec, t_s, side="right")) - 1
        if idx < 0 or t_s - g_sec[idx] > 600.0:
            return 0.0
        return float(g_val[idx]) / mac_age

    timeline: list[tuple[float, int, str, float]] = []
    for sec, kind, mg in nmb_events:
        timeline.append((max(0.0, sec), 0, kind, mg))
    for sec, cnt in tof_obs:
        timeline.append((sec, 1, "obs", float(cnt)))
    timeline.sort(key=lambda x: (x[0], x[1]))

    records: list[dict[str, Any]] = []
    cur_t = 0.0
    last_sug_binding_t = -math.inf
    if has_sevo and g_sec[0] < 0.0:
        pre_t = max(-1800.0, float(g_sec[0]))
        while pre_t < -1e-6:
            step = min(-pre_t, 15.0)
            tof_pd.step_volatile_equilibration(step, sevo_mac_at(pre_t + 0.5 * step))
            pre_t += step
    for target_t, _, kind, val in timeline:
        dt_rem = target_t - cur_t
        while dt_rem > 1e-6:
            has_sug = tof_pd.sugammadex.state.c1 > 0.0 or tof_pd.complex.state.c1 > 0.0
            step = min(dt_rem, 1.0 if has_sug else 15.0)
            mac_s = sevo_mac_at(cur_t + 0.5 * step)
            tof_pd.step_volatile_equilibration(step, mac_s)
            nmj_s = tof_pd.nmj_mac_sevo
            neo_pk.step(step, 0.0)
            neo_ce = neo_pk.state.ce_nmj
            # Revert to 1.0 s steps once fast sugammadex-rocuronium binding settles (> 600 s).
            if has_sug and (cur_t - last_sug_binding_t <= 600.0) and step > 0.05:
                n_sub = max(1, math.ceil(step / 0.05))
                h = step / n_sub
                for _ in range(n_sub):
                    roc_pk.step(h, 0.0)
                    tof_pd.step_recovery(h, roc_pk, mac_sevo=nmj_s, neostigmine_ce=neo_ce)
            else:
                roc_pk.step(step, 0.0)
                tof_pd.step_recovery(step, roc_pk, mac_sevo=nmj_s, neostigmine_ce=neo_ce)
            cur_t += step
            dt_rem -= step

        if kind == "sugammadex":
            last_sug_binding_t = cur_t
            tof_pd.give_sugammadex(float(val))
        elif kind == "rocuronium":
            if tof_pd.sugammadex.state.c1 > 0.0 or tof_pd.complex.state.c1 > 0.0:
                last_sug_binding_t = cur_t
            dose = float(val)
            roc_pk.state.c1 += dose / roc_pk.v1
        elif kind == "neostigmine":
            dose = float(val) * 1000.0
            neo_pk.state.c1 += dose / neo_pk.v1
        elif kind == "obs":
            mac_now = tof_pd.nmj_mac_sevo
            pred_c, _ = _model_tof_count(tof_pd, mac_now, neo_pk.state.ce_nmj)
            n_roc_given = sum(1 for rs in roc_secs if rs <= cur_t + 1e-6)
            records.append(
                {
                    "log_id": payload["log_id"],
                    "t_min": cur_t / 60.0,
                    "obs": round(val),
                    "pred": pred_c,
                    "mac_sevo": mac_now,
                    "first_roc_mg_kg": first_roc_mg_kg,
                    "is_spont_single": (cur_t < first_rev_s) and (n_roc_given == 1),
                    "dt_sug_min": (
                        (cur_t - first_sug_s) / 60.0
                        if (math.isfinite(first_sug_s) and first_sug_s < first_neo_s and cur_t < first_neo_s)
                        else None
                    ),
                    "dt_neo_min": (
                        (cur_t - first_neo_s) / 60.0
                        if (math.isfinite(first_neo_s) and first_neo_s < first_sug_s and cur_t < first_sug_s)
                        else None
                    ),
                }
            )
    return {
        "log_id": payload["log_id"],
        "first_roc_mg_kg": first_roc_mg_kg,
        "has_sug": math.isfinite(first_sug_s) and first_sug_s < first_neo_s,
        "has_neo": math.isfinite(first_neo_s) and first_neo_s < first_sug_s,
        "records": records,
    }


def _summarize_tof_bucket(recs: list[dict[str, Any]], *, pred_key: str = "pred") -> dict[str, Any]:
    """Patient-level clustered summary (each patient weighted equally in bootstrap CIs)."""
    if not recs:
        nan_ci = [float("nan"), float("nan"), float("nan")]
        return {
            "n_cases": 0,
            "n_obs": 0,
            "obs_mean": float("nan"),
            "pred_mean": float("nan"),
            "bias_ci": nan_ci,
            "mae_ci": nan_ci,
            "obs_tof0_pct": float("nan"),
            "pred_tof0_pct": float("nan"),
            "obs_tof4_pct": float("nan"),
            "pred_tof4_pct": float("nan"),
            "exact_pct": float("nan"),
            "within1_pct": float("nan"),
        }
    by_pt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in recs:
        by_pt[rec["log_id"]].append(rec)

    pt_obs = np.array([np.mean([x["obs"] for x in v]) for v in by_pt.values()], dtype=float)
    pt_pred = np.array([np.mean([x[pred_key] for x in v]) for v in by_pt.values()], dtype=float)
    pt_err = pt_pred - pt_obs
    pt_mae = np.array([np.mean([abs(x[pred_key] - x["obs"]) for x in v]) for v in by_pt.values()], dtype=float)
    pt_obs4 = np.array([np.mean([1.0 if x["obs"] == 4 else 0.0 for x in v]) for v in by_pt.values()], dtype=float)
    pt_pred4 = np.array([np.mean([1.0 if x[pred_key] == 4 else 0.0 for x in v]) for v in by_pt.values()], dtype=float)
    pt_obs0 = np.array([np.mean([1.0 if x["obs"] == 0 else 0.0 for x in v]) for v in by_pt.values()], dtype=float)
    pt_pred0 = np.array([np.mean([1.0 if x[pred_key] == 0 else 0.0 for x in v]) for v in by_pt.values()], dtype=float)
    pt_exact = np.array([np.mean([1.0 if x[pred_key] == x["obs"] else 0.0 for x in v]) for v in by_pt.values()], dtype=float)
    pt_within1 = np.array([np.mean([1.0 if abs(x[pred_key] - x["obs"]) <= 1 else 0.0 for x in v]) for v in by_pt.values()], dtype=float)

    return {
        "n_cases": len(by_pt),
        "n_obs": len(recs),
        "obs_mean": float(np.mean(pt_obs)),
        "pred_mean": float(np.mean(pt_pred)),
        "bias_ci": list(mean_ci(pt_err)),
        "mae_ci": list(mean_ci(pt_mae)),
        "obs_tof0_pct": float(100.0 * np.mean(pt_obs0)),
        "pred_tof0_pct": float(100.0 * np.mean(pt_pred0)),
        "obs_tof4_pct": float(100.0 * np.mean(pt_obs4)),
        "pred_tof4_pct": float(100.0 * np.mean(pt_pred4)),
        "exact_pct": float(100.0 * np.mean(pt_exact)),
        "within1_pct": float(100.0 * np.mean(pt_within1)),
    }


def _run_tof_validation(
    cohort: list[dict[str, Any]],
    *,
    mover_dir: Path,
    cache_dir: Path = CACHE_DIR,
    max_cases: int,
    workers: int,
) -> dict[str, Any]:
    elig_rows = [r for r in cohort if not r.get("has_cpb")]
    by_id = {str(r["log_id"]): r for r in elig_rows}
    all_ids = list(by_id.keys())

    tof_map = load_flowsheet_subset("Extra", all_ids, ["TOF (x / 4)"], mover_dir=mover_dir)
    tof_cases: list[str] = []
    parsed_tof: dict[str, list[tuple[Any, int]]] = {}
    for lid in all_ids:
        pts = [(ts, c) for ts, _, v in tof_map.get(lid, []) if (c := _parse_tof_count(v)) is not None]
        if len(pts) >= 3:
            tof_cases.append(lid)
            parsed_tof[lid] = pts

    # Take a deterministic pool large enough to yield `max_cases` pure-rocuronium cases after exclusions.
    pool_ids = tof_cases[: int(max_cases * 2.0)]
    other_nmba = _other_nmba_log_ids(mover_dir, pool_ids)
    meds_map = load_meds_for_logs(pool_ids, mover_dir=mover_dir, cache_dir=cache_dir)
    gas_map = load_flowsheet_subset("Gas", pool_ids, ["SEV ET", "DES ET", "ISO ET"], mover_dir=mover_dir)

    jobs: list[dict[str, Any]] = []
    n_excluded_redose_trigger = 0
    n_excluded_other_volatile = 0
    for lid in pool_ids:
        if len(jobs) >= max_cases:
            break
        if lid in other_nmba:
            continue
        r = by_id[lid]
        meds = meds_map.get(lid, [])
        if any(m["drug"] == "succinylcholine" for m in meds):
            continue
        roc_ev = [m for m in meds if m["kind"] == "bolus" and m["drug"] == "rocuronium" and 5.0 <= m["val"] <= 300.0]
        if not roc_ev:
            continue
        t0 = min(m["ts"] for m in roc_ev)
        nmb_events: list[tuple[float, str, float]] = []
        sug_secs: list[float] = []
        neo_secs: list[float] = []
        for m in meds:
            if m["kind"] != "bolus":
                continue
            d = m["drug"]
            sec = sec_from(m["ts"], t0)
            if not (-60.0 <= sec <= 8.0 * 3600.0):
                continue
            if d == "rocuronium" and 5.0 <= m["val"] <= 300.0:
                nmb_events.append((sec, d, float(m["val"])))
            elif d == "sugammadex" and 20.0 <= m["val"] <= 2000.0:
                nmb_events.append((sec, d, float(m["val"])))
                sug_secs.append(sec)
            elif d == "neostigmine" and 0.2 <= m["val"] <= 10.0:
                nmb_events.append((sec, d, float(m["val"])))
                neo_secs.append(sec)

        roc_secs = sorted(sec_from(m["ts"], t0) for m in roc_ev)
        redose_secs = roc_secs[1:]
        obs_pts = []
        case_redose_excluded = 0
        for ts, cnt in parsed_tof[lid]:
            sec = sec_from(ts, t0)
            if 0.0 <= sec <= 8.0 * 3600.0:
                # Exclude TOF observations within [0, 60 s] after a subsequent rocuronium redose
                # (retrospective charting artifact where a pre-redose TOF check triggered the bolus).
                if any(0.0 <= sec - rs <= 60.0 for rs in redose_secs):
                    case_redose_excluded += 1
                    continue
                obs_pts.append((sec, cnt))
        if len(obs_pts) < 3:
            continue

        g_pts = []
        has_other_volatile = False
        for ts, nm, v in gas_map.get(lid, []):
            try:
                fv = float(v)
            except ValueError:
                continue
            if not math.isfinite(fv):
                continue
            if nm == "DES ET" and fv >= 0.5:
                has_other_volatile = True
                break
            if nm == "ISO ET" and fv >= 0.2:
                has_other_volatile = True
                break
            if nm == "SEV ET" and 0.0 <= fv <= 8.0:
                g_pts.append((sec_from(ts, t0), fv))
        if has_other_volatile:
            n_excluded_other_volatile += 1
            continue
        n_excluded_redose_trigger += case_redose_excluded
        first_roc_mg = min(roc_ev, key=lambda x: x["ts"])["val"]
        jobs.append(
            {
                "log_id": lid,
                "row": r,
                "nmb_events": nmb_events,
                "tof_obs": obs_pts,
                "g_sec": [p[0] for p in g_pts],
                "g_val": [p[1] for p in g_pts],
                "roc_secs": roc_secs,
                "first_sug_s": min(sug_secs) if sug_secs else math.inf,
                "first_neo_s": min(neo_secs) if neo_secs else math.inf,
                "first_roc_mg_kg": float(first_roc_mg) / float(r["weight_kg"]),
            }
        )

    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        case_results = list(ex.map(_eval_tof_case, jobs, chunksize=16))

    all_recs = [rec for cr in case_results for rec in cr["records"]]
    spont_recs = [rec for rec in all_recs if rec["is_spont_single"]]

    spont_windows = [(0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 120)]
    spont_summary: dict[str, Any] = {}
    for lo, hi in spont_windows:
        sub = [rec for rec in spont_recs if lo <= rec["t_min"] < hi]
        if sub:
            lbl = f"{lo}-{hi} min"
            spont_summary[lbl] = _summarize_tof_bucket(sub, pred_key="pred")

    rev_windows = [(-15.0, -0.01, "-15 to 0 min (pre-reversal)"), (0.01, 5.0, "0 to +5 min"), (5.0, 15.0, "+5 to +15 min"), (15.0, 30.0, "+15 to +30 min")]
    sug_summary: dict[str, Any] = {}
    neo_summary: dict[str, Any] = {}
    for r_lo, r_hi, lbl in rev_windows:
        sub_s = [rec for rec in all_recs if rec["dt_sug_min"] is not None and r_lo <= rec["dt_sug_min"] < r_hi]
        if sub_s:
            sug_summary[lbl] = _summarize_tof_bucket(sub_s, pred_key="pred")
        sub_n = [rec for rec in all_recs if rec["dt_neo_min"] is not None and r_lo <= rec["dt_neo_min"] < r_hi]
        if sub_n:
            neo_summary[lbl] = _summarize_tof_bucket(sub_n, pred_key="pred")

    return {
        "n_unique_tof_eligible": len(tof_cases),
        "n_cases": len(case_results),
        "n_obs": len(all_recs),
        "n_excluded_redose_trigger": n_excluded_redose_trigger,
        "n_excluded_other_volatile": n_excluded_other_volatile,
        "n_sugammadex_cases": sum(1 for c in case_results if c["has_sug"]),
        "n_neostigmine_cases": sum(1 for c in case_results if c["has_neo"]),
        "median_first_roc_mg_kg": float(np.median([c["first_roc_mg_kg"] for c in case_results])) if case_results else float("nan"),
        "overall": _summarize_tof_bucket(all_recs, pred_key="pred"),
        "spontaneous_single_bolus": spont_summary,
        "sugammadex_reversal": sug_summary,
        "neostigmine_reversal": neo_summary,
    }


_LAP_DISPLAY_LABELS = {
    "All laparoscopic (with pneumo 14 mmHg)": "All laparoscopic (14 mmHg pneumoperitoneum)",
    "All laparoscopic (open baseline, no pneumo)": "All laparoscopic (open baseline, no pneumoperitoneum)",
}


def _render_md(pip_res: dict[str, Any], tof_res: dict[str, Any]) -> str:
    lines = [
        "# MOVER external evaluation: respiratory mechanics (PIP) and neuromuscular block (TOF)",
        "",
        f"Generated {utc_date()}. External evaluation with fixed AnaSim parameters. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.",
        "",
        "## 1. Intraoperative peak inspiratory pressure (PIP Observed, cmH₂O)",
        "",
        (
            "Unique-MRN ASA 1-4 adult general anesthesia cases of at least 40 min, excluding CPB, OLV, LMA, COPD, and spontaneous or pressure-support ventilation (`Spont`/`PSP`). "
            "Each case is driven by mid-case median measured `Exhaled TV (ml)` (or `SET TV`), `Set Resp Rate` (or `Expired Min Volume / VT`), and `Set PEEP` under AnaSim VCV, "
            "or PCV-VG when the recorded mode is pressure-targeted, at I:E 1:2. "
            f"Cohorts: open supine (n={pip_res['n_open_supine']}) and laparoscopic or robotic (n={pip_res['n_laparoscopic']}), modeled with CO2 pneumoperitoneum at {pip_res['iap_mmhg']:.0f} mmHg IAP. "
            f"Measured laparoscopic minus open-supine PIP shift: **{pip_res['lap_minus_open_obs_cmh2o']:+.1f} cmH₂O** vs predicted **{pip_res['lap_minus_open_mod_cmh2o']:+.1f} cmH₂O**."
        ),
        "",
        "### Open supine across BMI strata",
        "",
        "| Subgroup | n | Measured PIP med (mean) | Predicted PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for lbl, g in pip_res["open_supine"].items():
        lines.append(
            f"| {lbl} | {g['n']} | {g['obs_med']:.1f} ({g['obs_mean']:.1f}) | "
            f"{g['mod_med']:.1f} ({g['mod_mean']:.1f}) | {fmt_mean_ci(tuple(g['bias_ci']), 1)} | "
            f"{fmt_mean_ci(tuple(g['mae_ci']), 1)} | {g['r']:.2f} |"
        )
    lines += [
        "",
        "### Laparoscopic or robotic (14 mmHg CO2 pneumoperitoneum)",
        "",
        "| Subgroup | n | Measured PIP med (mean) | Predicted PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for lbl, g in pip_res["laparoscopic"].items():
        disp_lbl = _LAP_DISPLAY_LABELS.get(lbl, lbl)
        lines.append(
            f"| {disp_lbl} | {g['n']} | {g['obs_med']:.1f} ({g['obs_mean']:.1f}) | "
            f"{g['mod_med']:.1f} ({g['mod_mean']:.1f}) | {fmt_mean_ci(tuple(g['bias_ci']), 1)} | "
            f"{fmt_mean_ci(tuple(g['mae_ci']), 1)} | {g['r']:.2f} |"
        )

    ov = tof_res["overall"]
    lines += [
        "",
        "## 2. Intraoperative neuromuscular block and reversal (`TOF (x / 4)`)",
        "",
        (
            f"Unique-MRN non-CPB adult general anesthesia cases given rocuronium as the sole neuromuscular blocker, with at least 3 valid `TOF (x / 4)` rows: "
            f"n={tof_res['n_cases']} cases, {tof_res['n_obs']} observations, median initial rocuronium {tof_res['median_first_roc_mg_kg']:.2f} mg/kg, "
            f"sugammadex n={tof_res['n_sugammadex_cases']}, neostigmine n={tof_res['n_neostigmine_cases']}. "
            f"Patient-clustered overall train-of-four (TOF) count: measured {ov['obs_mean']:.2f} vs predicted {ov['pred_mean']:.2f}, "
            f"bias {fmt_mean_ci(tuple(ov['bias_ci']), 2)}, MAE {fmt_mean_ci(tuple(ov['mae_ci']), 2)}, "
            f"exact match {ov['exact_pct']:.1f}%, within 1 twitch {ov['within1_pct']:.1f}%."
        ),
        "",
        "### Sugammadex reversal (patient-clustered)",
        "",
        "| Window relative to dose | Cases (obs) | Measured mean (TOF 4/4 %) | Predicted mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |",
        "|---|---:|---|---|---|---|",
    ]
    for lbl, g in tof_res["sugammadex_reversal"].items():
        lines.append(
            f"| {lbl} | {g['n_cases']} ({g['n_obs']}) | {g['obs_mean']:.2f} ({g['obs_tof4_pct']:.1f}%) | "
            f"{g['pred_mean']:.2f} ({g['pred_tof4_pct']:.1f}%) | {fmt_mean_ci(tuple(g['bias_ci']), 2)} | "
            f"{fmt_mean_ci(tuple(g['mae_ci']), 2)} |"
        )
    lines += [
        "",
        "### Neostigmine reversal (patient-clustered)",
        "",
        "| Window relative to dose | Cases (obs) | Measured mean (TOF 4/4 %) | Predicted mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |",
        "|---|---:|---|---|---|---|",
    ]
    for lbl, g in tof_res["neostigmine_reversal"].items():
        lines.append(
            f"| {lbl} | {g['n_cases']} ({g['n_obs']}) | {g['obs_mean']:.2f} ({g['obs_tof4_pct']:.1f}%) | "
            f"{g['pred_mean']:.2f} ({g['pred_tof4_pct']:.1f}%) | {fmt_mean_ci(tuple(g['bias_ci']), 2)} | "
            f"{fmt_mean_ci(tuple(g['mae_ci']), 2)} |"
        )
    lines += [
        "",
        "### Spontaneous recovery after a single rocuronium bolus (before any reversal)",
        "",
        "| Time post-bolus | Cases (obs) | Measured mean (TOF 0 / 4 %) | Predicted mean (TOF 0 / 4 %) | Bias (95% CI) |",
        "|---|---:|---|---|---|",
    ]
    for lbl, g in tof_res["spontaneous_single_bolus"].items():
        lines.append(
            f"| {lbl} | {g['n_cases']} ({g['n_obs']}) | "
            f"{g['obs_mean']:.2f} ({g['obs_tof0_pct']:.0f}% / {g['obs_tof4_pct']:.0f}%) | "
            f"{g['pred_mean']:.2f} ({g['pred_tof0_pct']:.0f}% / {g['pred_tof4_pct']:.0f}%) | "
            f"{fmt_mean_ci(tuple(g['bias_ci']), 2)} |"
        )
    lines += ["", SOURCE]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--max-open", type=int, default=600)
    ap.add_argument("--max-lap", type=int, default=400)
    ap.add_argument("--max-tof-cases", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = ap.parse_args()

    cohort = load_cohort(args.mover_dir, args.cache_dir)
    pip_res = _run_pip_validation(
        cohort,
        mover_dir=args.mover_dir,
        max_open=args.max_open,
        max_lap=args.max_lap,
        workers=args.workers,
    )
    tof_res = _run_tof_validation(
        cohort,
        mover_dir=args.mover_dir,
        cache_dir=args.cache_dir,
        max_cases=args.max_tof_cases,
        workers=args.workers,
    )
    payload = {
        "generated": utc_date(),
        "source": SOURCE,
        "pip_mechanics": pip_res,
        "nmb_tof": tof_res,
    }
    md = _render_md(pip_res, tof_res)
    write_results("mover_mechanics_nmb", md.splitlines(), payload, output_dir=args.out_dir)
    print(md)


if __name__ == "__main__":
    main()
