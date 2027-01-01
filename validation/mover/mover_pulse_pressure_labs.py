"""External MOVER validation of pulse pressure (awake NIBP and intraop A-line) and intraop ABGs/labs.

Mirrors `vitaldb_pulse_pressure.py` and `vitaldb_labs.py` on unique-MRN UCI Health EPIC
General Anesthesia cases with frozen AnaSim parameters:
1. Awake pre-induction NIBP SBP, DBP, and pulse pressure across age, BMI, and hypertension.
2. Intraoperative arterial-line pulse pressure matched to recorded MAP.
3. Settled intraoperative arterial blood gases (PaO2 across FiO2, age, and BMI; pH, HCO3-)
   plus hemodilution dHb and intraoperative dGlucose.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.monitors.arterial import ArterialWaveformRenderer
from anasim.physiology.hemodynamics import HemodynamicModel
from anasim.physiology.pneumoperitoneum import DEFAULT_IAP_MMHG
from validation.mover.mover_data import (
    CACHE_DIR,
    DEFAULT_MOVER_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE,
    VENT_DISPLAY_NAMES,
    WARMING_DISPLAY_NAMES,
    _duckdb,
    classify_warming_and_temp_site,
    extract_vent_series,
    fmt_mean_ci,
    load_cohort,
    load_flowsheet_subset,
    load_flowsheet_values_all_splits,
    load_meds_for_logs,
    mean_ci,
    nonpulsatile_arterial_times,
    parse_bp_pair,
    patient_from_mover,
    summarize_steady_vent,
    utc_date,
    write_results,
)
from validation.mover.mover_data import (
    sec_from as _sec_from,
)
from validation.vitaldb.vitaldb_replay import step_headless

_THORACIC_AIRWAY_RE = re.compile(
    r"THORACOTOMY|THORACOSCOP|VATS|LOBECTOMY|PNEUMONECTOMY|LUNG\s+WEDGE|WEDGE\s+RESECTION|"
    r"BRONCHOSCOP|TRACHEOSTOM|TRACHEAL|LARYNGOSCOP|ESOPHAGECTOMY|MEDIASTINOSCOP|"
    r"THYMECTOMY|DECORTICATION|PLEURODESIS",
    re.IGNORECASE,
)


def _summarize_pre_abg_fluid_rate(
    vol_entries: list[tuple[Any, Any, Any]],
    t_abg: Any,
    elapsed_s: float,
    default_rate_ml_hr: float = 400.0,
) -> tuple[float, bool]:
    """Compute pre-ABG crystalloid rate (mL/h) without look-ahead to post-ABG records.

    Distinguishes missing pre-ABG fluid documentation (returns default_rate_ml_hr, False)
    from explicitly recorded zero or positive volume at or before t_abg (returns rate, True).
    """
    vol_before = 0.0
    has_vol_before = False
    seen: set[tuple[Any, Any, Any]] = set()
    for ts, name, val in vol_entries:
        if ts > t_abg:
            continue
        key = (ts, name, val)
        if key in seen:
            continue
        seen.add(key)
        try:
            v = float(val)
        except (TypeError, ValueError):
            continue
        if 0.0 <= v <= 2000.0:
            has_vol_before = True
            vol_before += v
    if has_vol_before:
        return float(np.clip(vol_before / max(1.0 / 60.0, elapsed_s / 3600.0), 0.0, 2000.0)), True
    return float(default_rate_ml_hr), False


def _eval_abg_case(payload: dict[str, Any]) -> dict[str, Any] | None:
    row = payload["row"]
    obs = payload["obs"]
    fio2 = float(payload["fio2"])
    elapsed_s = float(payload["elapsed_s"])
    cryst_rate = float(payload["cryst_rate"])
    qbl_ml = float(payload["qbl_ml"])
    qbl_recorded = bool(payload.get("qbl_recorded", qbl_ml > 0.0))
    has_forced_air = bool(payload.get("has_forced_air", True))

    patient = patient_from_mover(row, baseline_map=90.0, baseline_hr=70.0, use_preop_labs=True)
    eng = SimulationEngine(
        patient,
        SimulationConfig(
            mode="steady_state",
            maint_type="balanced",
            dt=2.0,
            rng_seed=1,
            maintenance_fluid_ml_hr=cryst_rate,
        ),
    )
    eng.start()
    eng.set_bair_hugger(43.0 if has_forced_air else 0.0)
    default_vt = min(0.60, 0.008 * patient.predicted_body_weight())
    vt = float(payload.get("vt_l", default_vt))
    rr = float(payload.get("rr", 12.0))
    peep = float(payload.get("peep", 5.0))
    eng.set_vent_settings(rr=rr, vt=vt, peep=peep, ie="1:2", mode="VCV")
    # Trim high-FGF (12 L/min) fresh-gas O2 so Y-piece inspired FiO2 matches
    # recorded FiO2 (%) after vaporizer and circle O2-uptake dilution.
    f_o2 = float(np.clip(fio2 / 100.0, 0.21, 1.0))
    fgf_o2 = f_o2
    air_l = 12.0 * max(0.0, (1.0 - fgf_o2) / 0.79)
    eng.set_fgf(max(0.2, 12.0 - air_l), air_l, 0.0)

    sim_s = min(43200.0, max(600.0, elapsed_s))
    t_ready = row.get("t_ready")
    t_ind = row.get("t_induction")
    raw_surg_s = _sec_from(t_ready, t_ind) if (t_ready is not None and t_ind is not None) else 900.0
    surg_start_s = float(np.clip(raw_surg_s, 0.0, sim_s))
    bleed_start_s = min(surg_start_s, max(0.0, sim_s - 60.0)) if qbl_ml > 0.0 else surg_start_s
    bleed_dur_s = max(2.0, sim_s - bleed_start_s)
    bleed_rate = qbl_ml / (bleed_dur_s / 60.0) if qbl_ml > 0.0 else 0.0
    use_pneumo = bool(payload.get("use_pneumo", row.get("approach") == "Laparoscopic or robotic"))

    # Use coarse 10-s steps before the final 30 min for cases > 6 h, and 2-s steps for
    # <= 6 h cases and the final 30 min so total fluid and pre-ABG ventilation remain exact.
    coarse_until_s = (sim_s - 1800.0) if sim_s > 21600.0 else 0.0

    # Optional time-varying recorded ventilation trajectory over [0, sim_s] (causal hold).
    vent_sched: list[tuple[float, float, float, float]] = list(payload.get("vent_sched", ()))
    vent_idx = 0
    cur_vent_key = (round(vt, 3), round(rr, 1), round(peep, 1))
    surg_started = False
    bleed_started = False
    t_cur = 0.0
    next_refill_s = 1800.0
    while t_cur < sim_s - 1e-6:
        if t_cur >= next_refill_s - 1e-6:
            eng.refill_vaporizer()
            next_refill_s += 1800.0
        while vent_idx < len(vent_sched) and vent_sched[vent_idx][0] <= t_cur + 1e-6:
            _, v_vt, v_rr, v_peep = vent_sched[vent_idx]
            v_key = (round(v_vt, 3), round(v_rr, 1), round(v_peep, 1))
            if v_key != cur_vent_key:
                eng.set_vent_settings(rr=v_rr, vt=v_vt, peep=v_peep, ie="1:2", mode="VCV")
                cur_vent_key = v_key
            vent_idx += 1
        if not surg_started and t_cur >= surg_start_s - 1e-6:
            eng.start_disturbance("stim_sustained_surgery")
            if use_pneumo:
                eng.start_pneumoperitoneum(DEFAULT_IAP_MMHG)
            surg_started = True
        if bleed_rate > 0.0 and not bleed_started and t_cur >= bleed_start_s - 1e-6:
            eng.start_hemorrhage(bleed_rate)
            bleed_started = True

        dt_step = 10.0 if t_cur < coarse_until_s else 2.0
        if t_cur < coarse_until_s < t_cur + dt_step:
            dt_step = coarse_until_s - t_cur
        if not surg_started and t_cur < surg_start_s < t_cur + dt_step:
            dt_step = surg_start_s - t_cur
        if bleed_rate > 0.0 and not bleed_started and t_cur < bleed_start_s < t_cur + dt_step:
            dt_step = bleed_start_s - t_cur
        if t_cur + dt_step > sim_s:
            dt_step = sim_s - t_cur

        step_headless(eng, dt_step)
        t_cur += dt_step
        fgf_o2 = float(np.clip(fgf_o2 + 0.10 * (f_o2 - eng.state.fio2), 0.21, 1.0))
        air_l = 12.0 * max(0.0, (1.0 - fgf_o2) / 0.79)
        eng.set_fgf(max(0.2, 12.0 - air_l), air_l, 0.0)

    st = eng.state
    abg = eng.draw_blood_gas("arterial")
    pre_hb = row.get("preop_hb")
    pre_glu = row.get("preop_glucose")
    obs_hb = obs.get("hb")
    obs_glu = obs.get("glu")
    obs_etco2 = payload.get("obs_etco2")

    return {
        "log_id": row["log_id"],
        "age": float(row["age"]),
        "bmi": float(row["bmi"]),
        "approach": str(row["approach"]),
        "fio2": fio2,
        "elapsed_min": round(elapsed_s / 60.0, 1),
        "sim_min": round(sim_s / 60.0, 1),
        "time_clipped": bool(elapsed_s > 43200.0),
        "qbl_ml": round(qbl_ml, 1),
        "qbl_recorded": qbl_recorded,
        "sim_blood_out_ml": round(float(eng.hemo.total_blood_out_ml), 1),
        "has_rec_vent": bool(payload.get("has_rec_vent", False)),
        "vt_l": vt,
        "rr": rr,
        "peep": peep,
        "obs_po2": float(obs["po2"]),
        "mod_po2": float(abg.pao2),
        "po2_err": float(abg.pao2) - float(obs["po2"]),
        "obs_pco2": float(obs["pco2"]),
        "mod_pco2": float(abg.pa_co2),
        "obs_etco2": float(obs_etco2) if obs_etco2 is not None else float("nan"),
        "mod_etco2": float(st.etco2),
        "obs_ph": float(obs["ph"]),
        "mod_ph": float(abg.ph),
        "obs_hco3": float(obs["hco3"]) if "hco3" in obs else float("nan"),
        "mod_hco3": float(abg.hco3),
        "obs_dhb": (float(obs_hb) - float(pre_hb)) if (obs_hb is not None and pre_hb is not None) else float("nan"),
        "mod_dhb": (float(abg.hb) - float(pre_hb)) if (obs_hb is not None and pre_hb is not None) else float("nan"),
        "obs_dglu": (float(obs_glu) - float(pre_glu)) if (obs_glu is not None and pre_glu is not None) else float("nan"),
        "mod_dglu": (float(abg.glucose) - float(pre_glu)) if (obs_glu is not None and pre_glu is not None) else float("nan"),
    }


def _eval_aline_pp_job(job: tuple[dict[str, Any], float, float, float, float, float]) -> dict[str, Any]:
    row, base_map, _base_hr, obs_map, obs_hr, obs_pp = job
    # Mirror vitaldb_pulse_pressure.py: evaluate AnaSim's arterial compliance model at
    # recorded intraoperative MAP/HR and anesthetized steady-state SV matched to intraoperative HR.
    patient = patient_from_mover(row, baseline_map=base_map, baseline_hr=obs_hr, use_preop_labs=False)
    eng = SimulationEngine(patient, SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1))
    eng.start()
    mod_sbp, mod_dbp = eng.arterial_waveform.reference_pressures(
        obs_map,
        eng.hemo.state.sv,
        obs_hr,
        pulse_pressure_factor=eng.hemo.state.pulse_pressure_factor,
        static_pressure=eng.hemo.state.venous_pressure,
    )
    mod_pp = float(mod_sbp - mod_dbp)
    return {
        "age": float(row["age"]),
        "obs_map": obs_map,
        "obs_pp": obs_pp,
        "mod_pp": mod_pp,
        "pp_err": mod_pp - obs_pp,
    }


def _evaluate_pulse_pressure(
    cohort: list[dict[str, Any]],
    *,
    mover_dir: Path,
    cache_dir: Path = CACHE_DIR,
    max_nibp: int,
    max_aline: int,
    seed: int,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(cohort))
    nibp_cands = [cohort[int(i)] for i in perm[: max_nibp * 2]]
    aline_pool = [r for r in cohort if r["has_aline"] == 1]
    aline_perm = rng.permutation(len(aline_pool))
    aline_cands = [aline_pool[int(i)] for i in aline_perm[: max_aline * 2]]

    all_ids = sorted({r["log_id"] for r in nibp_cands} | {r["log_id"] for r in aline_cands})
    art_bp_names = ("BP-ART A-line", "Arterial Line BP (ART)")
    art_map_names = ("MAP-ART A-line", "Arterial Line MAP (ART)")
    bp_rows = load_flowsheet_subset(
        "BP",
        all_ids,
        ("NIBP", "BP", "NIBP - MAP", "MAP (mmHg)", *art_bp_names, *art_map_names),
        mover_dir=mover_dir,
    )
    hr_rows = load_flowsheet_subset("HR", all_ids, ("Heart Rate", "Pulse"), mover_dir=mover_dir)
    meds_rows = load_meds_for_logs(all_ids, mover_dir=mover_dir, cache_dir=cache_dir)

    def _awake_cutoff_s(lid: str, t_ind: datetime) -> float:
        bolus_dts = [
            _sec_from(m["ts"], t_ind)
            for m in meds_rows.get(lid, [])
            if m["kind"] == "bolus" and m["drug"] in ("propofol", "etomidate") and float(m["val"]) > 0.0
        ]
        return min(0.0, min(bolus_dts)) if bolus_dts else 0.0

    awake_res: list[dict[str, Any]] = []
    for row in nibp_cands:
        if len(awake_res) >= max_nibp:
            break
        lid = row["log_id"]
        t_ind = row["t_induction"]
        awake_cut_s = _awake_cutoff_s(lid, t_ind)
        pairs: list[tuple[float, float, float]] = []
        for ts, name, val in bp_rows.get(lid, []):
            if name not in ("NIBP", "BP"):
                continue
            dt_s = _sec_from(ts, t_ind)
            if not (-900.0 <= dt_s < awake_cut_s):
                continue
            p = parse_bp_pair(val)
            if p is not None:
                pairs.append((dt_s, p[0], p[1]))
        if not pairs:
            continue
        pairs.sort()
        _, obs_sbp, obs_dbp = pairs[-1]
        obs_map = (obs_sbp + 2.0 * obs_dbp) / 3.0
        if not (55.0 <= obs_map <= 150.0):
            continue
        hrs = []
        for ts, _name, val in hr_rows.get(lid, []):
            dt_s = _sec_from(ts, t_ind)
            if awake_cut_s - 300.0 <= dt_s < awake_cut_s:
                try:
                    v = float(val)
                    if 40.0 <= v <= 140.0:
                        hrs.append(v)
                except ValueError:
                    pass
        base_hr = float(np.median(hrs)) if hrs else 72.0
        patient = patient_from_mover(row, baseline_map=obs_map, baseline_hr=base_hr, use_preop_labs=False)
        hemo = HemodynamicModel(patient)
        aw = ArterialWaveformRenderer(
            patient.age, bsa=patient.bsa, bmi=patient.bmi, baseline_map=patient.baseline_map,
            sex=patient.sex,
        )
        mod_sbp, mod_dbp = aw.reference_pressures(
            hemo.state.map,
            hemo.state.sv,
            hemo.state.hr,
            pulse_pressure_factor=hemo.state.pulse_pressure_factor,
            static_pressure=hemo.state.venous_pressure,
        )
        mod_sbp = float(mod_sbp)
        mod_dbp = float(mod_dbp)
        mod_pp = mod_sbp - mod_dbp
        obs_pp = float(obs_sbp - obs_dbp)
        awake_res.append(
            {
                "age": float(row["age"]),
                "bmi": float(row["bmi"]),
                "htn": int(row["htn"]),
                "obs_sbp": obs_sbp,
                "obs_dbp": obs_dbp,
                "obs_pp": obs_pp,
                "mod_sbp": mod_sbp,
                "mod_dbp": mod_dbp,
                "mod_pp": mod_pp,
                "pp_err": mod_pp - obs_pp,
                "sbp_err": mod_sbp - obs_sbp,
                "dbp_err": mod_dbp - obs_dbp,
            }
        )

    aline_jobs: list[tuple[dict[str, Any], float, float, float, float, float]] = []
    for row in aline_cands:
        if len(aline_jobs) >= max_aline:
            break
        lid = row["log_id"]
        t_ind = row["t_induction"]
        awake_cut_s = _awake_cutoff_s(lid, t_ind)
        stop_bounds = [
            _sec_from(row[k], t_ind)
            for k in ("t_emergence", "t_extubation")
            if row.get(k) is not None
        ]
        stop_cut_s = min(stop_bounds) if stop_bounds else float("inf")
        lid_bp_rows = bp_rows.get(lid, [])
        flat_art = nonpulsatile_arterial_times(lid_bp_rows)
        sbps, dbps, maps = [], [], []
        pre_maps: list[tuple[float, float]] = []
        for ts, name, val in lid_bp_rows:
            is_art = name in art_bp_names or name in art_map_names
            if is_art and ts in flat_art:
                continue
            dt_s = _sec_from(ts, t_ind)
            if -900.0 <= dt_s < awake_cut_s:
                if name in ("NIBP", "BP", *art_bp_names):
                    p = parse_bp_pair(val)
                    if p is not None:
                        m0 = (p[0] + 2.0 * p[1]) / 3.0
                        if 55.0 <= m0 <= 150.0:
                            pre_maps.append((dt_s, m0))
                elif name in ("NIBP - MAP", "MAP (mmHg)", *art_map_names):
                    try:
                        v = float(val)
                        if 55.0 <= v <= 150.0:
                            pre_maps.append((dt_s, v))
                    except ValueError:
                        pass
                continue
            if not (1200.0 <= dt_s <= 3600.0 and dt_s < stop_cut_s):
                continue
            if name in art_bp_names:
                p = parse_bp_pair(val)
                if p is not None:
                    sbps.append(p[0])
                    dbps.append(p[1])
            elif name in art_map_names:
                try:
                    v = float(val)
                    if 45.0 <= v <= 140.0:
                        maps.append(v)
                except ValueError:
                    pass
        if len(sbps) < 10:
            continue
        obs_sbp = float(np.median(sbps))
        obs_dbp = float(np.median(dbps))
        obs_map = float(np.median(maps)) if maps else (obs_sbp + 2.0 * obs_dbp) / 3.0
        obs_pp = obs_sbp - obs_dbp
        if obs_pp < 15.0:
            continue
        pre_hrs, intra_hrs = [], []
        for ts, _name, val in hr_rows.get(lid, []):
            dt_s = _sec_from(ts, t_ind)
            try:
                v = float(val)
            except ValueError:
                continue
            if not (35.0 <= v <= 150.0):
                continue
            if awake_cut_s - 300.0 <= dt_s < awake_cut_s:
                pre_hrs.append(v)
            elif 1200.0 <= dt_s <= 3600.0 and dt_s < stop_cut_s:
                intra_hrs.append(v)
        pre_maps.sort()
        base_map = pre_maps[-1][1] if pre_maps else float(np.clip(obs_map / 0.80, 70.0, 150.0))
        base_hr = float(np.median(pre_hrs)) if pre_hrs else 72.0
        obs_hr = float(np.median(intra_hrs)) if intra_hrs else base_hr
        aline_jobs.append((row, base_map, base_hr, obs_map, obs_hr, obs_pp))

    if workers > 1 and len(aline_jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            aline_res = list(ex.map(_eval_aline_pp_job, aline_jobs, chunksize=8))
    else:
        aline_res = [_eval_aline_pp_job(job) for job in aline_jobs]
    return awake_res, aline_res


def run(
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    output_dir: Path = RESULTS_DIR,
    max_nibp: int = 1500,
    max_aline: int = 500,
    max_abgs: int = 400,
    workers: int = DEFAULT_WORKERS,
    seed: int = 42,
) -> dict[str, Any]:
    cohort = load_cohort(
        mover_dir,
        cache_dir,
        where="has_cpb = 0 AND has_olv = 0 AND asa <= 3 AND t_induction IS NOT NULL",
    )
    awake_pp, aline_pp = _evaluate_pulse_pressure(
        cohort,
        mover_dir=mover_dir,
        cache_dir=cache_dir,
        max_nibp=max_nibp,
        max_aline=max_aline,
        seed=seed,
        workers=max(1, workers),
    )

    # Part B: Intraoperative arterial blood gases (A-line non-CPB non-OLV non-LMA non-COPD cases)
    abg_cohort = [r for r in cohort if r["has_aline"] == 1]
    abg_by_id = {r["log_id"]: r for r in abg_cohort}

    con = _duckdb().connect()
    con.execute(
        "CREATE TEMP TABLE ids AS SELECT "
        "unnest(?::VARCHAR[]) AS LOG_ID, "
        "unnest(?::TIMESTAMP[]) AS t_ind, "
        "unnest(?::TIMESTAMP[]) AS t_stop",
        [
            [r["log_id"] for r in abg_cohort],
            [r["t_induction"] for r in abg_cohort],
            [r["t_an_stop"] for r in abg_cohort],
        ],
    )
    from validation.mover.mover_data import _emr_csv

    labs_sql = str(_emr_csv(mover_dir, "patient_labs.csv")).replace("'", "''")
    lab_rows = con.execute(
        f"""
        SELECT l.LOG_ID, TRY_CAST(l."Collection Datetime" AS TIMESTAMP) AS ts,
               l."Lab Code", TRY_CAST(l."Observation Value" AS DOUBLE) AS val
        FROM read_csv('{labs_sql}', header=true, all_varchar=true, ignore_errors=true, strict_mode=false) l
        JOIN ids i USING (LOG_ID)
        WHERE l."Lab Code" IN ('11556-8', '2703-7', '11557-6', '2019-8', '11558-4', '2744-1',
                               '1959-6', '1960-4',
                               '718-7', '30350-3', '2339-0', '2345-7')
          AND (
              TRY_CAST(l."Collection Datetime" AS TIMESTAMP) BETWEEN i.t_ind + INTERVAL 20 MINUTE AND i.t_stop
              OR (
                  l."Lab Code" IN ('718-7', '30350-3')
                  AND TRY_CAST(l."Collection Datetime" AS TIMESTAMP) BETWEEN i.t_ind + INTERVAL 15 MINUTE AND i.t_stop
              )
          )
          AND TRY_CAST(l."Observation Value" AS DOUBLE) IS NOT NULL
        ORDER BY l.LOG_ID, ts, l."Lab Code", val
        """
    ).fetchall()

    code_map = {
        "11556-8": "po2",
        "2703-7": "po2",
        "11557-6": "pco2",
        "2019-8": "pco2",
        "11558-4": "ph",
        "2744-1": "ph",
        "1959-6": "hco3",
        "1960-4": "hco3",
        "718-7": "hb",
        "30350-3": "hb",
        "2339-0": "glu",
        "2345-7": "glu",
    }
    # Prefer arterial-specific LOINCs over unspecified-specimen blood gas codes and CBC Hb over ABG Hb.
    code_priority = {
        "2703-7": 2, "11556-8": 1,
        "2019-8": 2, "11557-6": 1,
        "2744-1": 2, "11558-4": 1,
        "1960-4": 2, "1959-6": 1,
        "718-7": 2, "30350-3": 1,
        "2345-7": 2, "2339-0": 1,
    }
    panels_by_log: dict[str, dict[datetime, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    panel_prio: dict[str, dict[datetime, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    hb_by_log: dict[str, list[tuple[datetime, str, float]]] = defaultdict(list)
    for lid, ts, code, val in lab_rows:
        if ts is None or not np.isfinite(val):
            continue
        key = code_map.get(code)
        if key is None:
            continue
        if key == "po2" and not (60.0 <= val <= 650.0):
            continue
        if key == "pco2" and not (20.0 <= val <= 75.0):
            continue
        if key == "ph" and not (7.10 <= val <= 7.60):
            continue
        if key == "hco3" and not (10.0 <= val <= 45.0):
            continue
        if key == "hb":
            if not (5.0 <= val <= 20.0):
                continue
            hb_by_log[lid].append((ts, code, float(val)))
        if key == "glu" and not (45.0 <= val <= 450.0):
            continue
        prio = code_priority.get(code, 0)
        if prio >= panel_prio[lid][ts].get(key, -1):
            panels_by_log[lid][ts][key] = float(val)
            panel_prio[lid][ts][key] = prio

    # Pick first complete arterial panel per unique patient in deterministic log order,
    # and attach the nearest intraop Hb (718-7 / 30350-3) within ±5 min (preferring 718-7 at minimum |dt|).
    first_panels: list[tuple[str, datetime, dict[str, float]]] = []
    for lid in sorted(panels_by_log):
        by_ts = panels_by_log[lid]
        for ts in sorted(by_ts):
            p = by_ts[ts]
            if "po2" in p and "pco2" in p and "ph" in p:
                panel_out = dict(p)
                hb_cands = [
                    (abs(_sec_from(ts_hb, ts)), 0 if code_hb == "718-7" else 1, val_hb)
                    for ts_hb, code_hb, val_hb in hb_by_log.get(lid, [])
                    if abs(_sec_from(ts_hb, ts)) <= 300.0
                ]
                if hb_cands:
                    best_dt, best_rank = min((c[0], c[1]) for c in hb_cands)
                    best_vals = [c[2] for c in hb_cands if c[0] == best_dt and c[1] == best_rank]
                    panel_out["hb"] = float(np.median(best_vals))
                first_panels.append((lid, ts, panel_out))
                break

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(first_panels))
    sampled_panels = [first_panels[int(i)] for i in perm[: max_abgs * 2]]
    abg_ids = [x[0] for x in sampled_panels]
    abg_an_windows = {
        lid: (abg_by_id[lid]["t_an_start"], abg_by_id[lid]["t_an_stop"])
        for lid in abg_ids
        if abg_by_id[lid].get("t_an_start") is not None and abg_by_id[lid].get("t_an_stop") is not None
    }

    o2_rows = load_flowsheet_subset("O2", abg_ids, ("FiO2 (%)",), mover_dir=mover_dir)
    blood_rows = load_flowsheet_subset("Blood", abg_ids, ("QBL", "PRBC"), mover_dir=mover_dir)
    vol_rows = load_flowsheet_subset("Volume", abg_ids, ("Volume",), mover_dir=mover_dir)
    extra_rows = load_flowsheet_subset("Extra", abg_ids, VENT_DISPLAY_NAMES, mover_dir=mover_dir)
    warm_rows = load_flowsheet_values_all_splits(
        "Extra", abg_ids, WARMING_DISPLAY_NAMES, mover_dir=mover_dir, an_windows=abg_an_windows,
    )

    abg_tasks: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for lid, t_abg, panel in sampled_panels:
        if len(abg_tasks) >= max_abgs:
            break
        row = abg_by_id[lid]
        if row.get("has_lma"):
            exclusions["LMA airway"] += 1
            continue
        if row.get("copd"):
            exclusions["COPD diagnosis"] += 1
            continue
        if _THORACIC_AIRWAY_RE.search(str(row.get("procedure_name") or "")):
            exclusions["thoracic or airway surgery"] += 1
            continue
        t_emerg = row.get("t_emergence")
        t_extub = row.get("t_extubation")
        if (t_emerg is not None and t_abg >= t_emerg) or (t_extub is not None and t_abg >= t_extub):
            exclusions["ABG collected at or after emergence/extubation"] += 1
            continue
        # Exclude RBC-transfused or large-hemorrhage cases (EBL > 500 mL) for clean hemodilution/ABG check.
        qbl = 0.0
        qbl_recorded = False
        prbc = 0.0
        seen_blood: set[tuple[Any, str, str]] = set()
        for ts, name, val in blood_rows.get(lid, []):
            if ts > t_abg:
                continue
            blood_key = (ts, name, val)
            if blood_key in seen_blood:
                continue
            seen_blood.add(blood_key)
            try:
                v = float(val)
            except ValueError:
                continue
            if name == "PRBC" and v > 0:
                prbc += v
            elif name == "QBL" and 0.0 <= v <= 10000.0:
                qbl_recorded = True
                qbl += v
        if prbc > 0 or qbl > 500.0:
            exclusions["transfusion or QBL over 500 mL before ABG"] += 1
            continue

        fio2_vals = []
        for ts, _name, val in o2_rows.get(lid, []):
            dt_s = _sec_from(ts, t_abg)
            if -600.0 <= dt_s <= 60.0:
                try:
                    v = float(val)
                    if 21.0 <= v <= 100.0:
                        fio2_vals.append(v)
                except ValueError:
                    pass
        if len(fio2_vals) < 2 or max(fio2_vals) - min(fio2_vals) > 15.0:
            exclusions["missing or unstable FiO2 before ABG"] += 1
            continue
        fio2 = float(np.median(fio2_vals))

        # Check pre-ABG PIP for unventilated/spontaneous draws.
        pip_vals = []
        for ts, name, val in extra_rows.get(lid, []):
            if name != "PIP Observed":
                continue
            dt_s = _sec_from(ts, t_abg)
            if -600.0 <= dt_s <= 60.0:
                try:
                    v = float(val)
                    if 0.0 <= v <= 60.0:
                        pip_vals.append(v)
                except ValueError:
                    pass
        med_pip = float(np.median(pip_vals)) if pip_vals else None
        if med_pip is not None and med_pip < 10.0:
            exclusions["unventilated or low-PIP (<10 cmH2O) ABG"] += 1
            continue

        elapsed_s = _sec_from(t_abg, row["t_induction"])
        if elapsed_s > 43200.0:
            exclusions["ABG collected over 12 h after induction"] += 1
            continue
        cryst_rate, has_vol_before = _summarize_pre_abg_fluid_rate(
            vol_rows.get(lid, []), t_abg, elapsed_s, default_rate_ml_hr=400.0
        )
        default_vt = min(0.60, 0.008 * patient_from_mover(row, use_preop_labs=False).predicted_body_weight())
        vt_l, rr, peep, obs_etco2, has_rec_vent = summarize_steady_vent(
            extra_rows.get(lid, []),
            t_abg,
            t_min_s=-900.0,
            t_max_s=60.0,
            default_vt_l=default_vt,
        )
        # Build causal time-varying ventilation schedule over [0, elapsed_s] from Extra flowsheet.
        vent_series = extract_vent_series(
            extra_rows.get(lid, []), (), row["t_induction"], t_min_s=0.0, t_max_s=elapsed_s,
        )
        vent_sched: list[tuple[float, float, float, float]] = []
        if vent_series.get("t_s"):
            cur_vt, cur_rr, cur_peep = vt_l, rr, peep
            for idx_v, tv in enumerate(vent_series["t_s"]):
                exh = vent_series["exh_tv_l"][idx_v]
                stv = vent_series["set_tv_l"][idx_v]
                srr = vent_series["set_rr"][idx_v]
                mv = vent_series["mv_l_min"][idx_v]
                pp = vent_series["peep"][idx_v]
                changed = False
                if np.isfinite(exh) and 0.20 <= exh <= 1.0:
                    cur_vt = float(exh)
                    changed = True
                elif np.isfinite(stv) and 0.20 <= stv <= 1.0:
                    cur_vt = float(stv)
                    changed = True
                if np.isfinite(mv) and mv >= 1.5 and np.isfinite(exh) and 0.20 <= exh <= 1.0:
                    cur_rr = float(np.clip(mv / exh, 4.0, 30.0))
                    changed = True
                elif np.isfinite(srr) and 4.0 <= srr <= 30.0:
                    cur_rr = float(srr)
                    changed = True
                if np.isfinite(pp) and 0.0 <= pp <= 18.0:
                    cur_peep = float(pp)
                    changed = True
                if changed:
                    vent_sched.append((float(tv), cur_vt, cur_rr, cur_peep))

        warm_meta = classify_warming_and_temp_site(warm_rows.get(lid, []), ())
        use_pneumo = row.get("approach") == "Laparoscopic or robotic"

        abg_tasks.append(
            {
                "row": row,
                "obs": panel,
                "fio2": fio2,
                "elapsed_s": elapsed_s,
                "cryst_rate": cryst_rate,
                "has_vol_before": has_vol_before,
                "qbl_ml": qbl,
                "qbl_recorded": qbl_recorded,
                "vt_l": vt_l,
                "rr": rr,
                "peep": peep,
                "vent_sched": vent_sched,
                "has_forced_air": (not warm_meta["has_warming_charted"]) or warm_meta["has_forced_air"],
                "use_pneumo": use_pneumo,
                "obs_etco2": obs_etco2,
                "has_rec_vent": has_rec_vent,
            }
        )

    abg_res: list[dict[str, Any]] = []
    if workers > 1 and len(abg_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_eval_abg_case, abg_tasks, chunksize=8):
                if res is not None:
                    abg_res.append(res)
    else:
        for t in abg_tasks:
            res = _eval_abg_case(t)
            if res is not None:
                abg_res.append(res)

    lines = [
        "# MOVER external evaluation: pulse pressure and intraoperative ABGs and labs",
        "",
        f"Generated {utc_date()}. External evaluation with fixed AnaSim parameters across non-CPB, non-OLV ASA 1-3 cases. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.",
        "",
        "## Awake pre-induction cuff pulse pressure (predicted minus measured)",
        "",
        "| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) | SAP error | DAP error |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    awake_groups: dict[str, Any] = {}
    for label, sub in (
        ("All patients", awake_pp),
        ("Age under 45", [r for r in awake_pp if r["age"] < 45]),
        ("Age 45-59", [r for r in awake_pp if 45 <= r["age"] < 60]),
        ("Age 60-69", [r for r in awake_pp if 60 <= r["age"] < 70]),
        ("Age 70 and over", [r for r in awake_pp if r["age"] >= 70]),
        ("Normotensive", [r for r in awake_pp if not r["htn"]]),
        ("Hypertensive", [r for r in awake_pp if r["htn"]]),
        ("BMI under 30", [r for r in awake_pp if r["bmi"] < 30]),
        ("BMI 30 and over", [r for r in awake_pp if r["bmi"] >= 30]),
    ):
        if len(sub) < 5:
            continue
        rec_pp = float(np.median([r["obs_pp"] for r in sub]))
        mod_pp = float(np.median([r["mod_pp"] for r in sub]))
        pp_ci = mean_ci([r["pp_err"] for r in sub], seed=seed)
        sbp_ci = mean_ci([r["sbp_err"] for r in sub], seed=seed)
        dbp_ci = mean_ci([r["dbp_err"] for r in sub], seed=seed)
        lines.append(
            f"| {label} | {len(sub)} | {rec_pp:.1f} | {mod_pp:.1f} | "
            f"{fmt_mean_ci(pp_ci)} | {fmt_mean_ci(sbp_ci)} | {fmt_mean_ci(dbp_ci)} |"
        )
        awake_groups[label] = {"n": len(sub), "rec_pp": rec_pp, "mod_pp": mod_pp, "pp_err_ci": pp_ci}

    lines.extend(
        [
            "",
            "## Intraoperative arterial catheter pulse pressure (MAP-matched, median PP >= 15 mmHg)",
            "",
            "| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) |",
            "|---|---:|---:|---:|---|",
        ]
    )
    aline_groups: dict[str, Any] = {}
    for label, sub in (
        ("All arterial catheter", aline_pp),
        ("Age under 60", [r for r in aline_pp if r["age"] < 60]),
        ("Age 60 and over", [r for r in aline_pp if r["age"] >= 60]),
        ("MAP under 75 mmHg", [r for r in aline_pp if r["obs_map"] < 75]),
        ("MAP 75 mmHg and over", [r for r in aline_pp if r["obs_map"] >= 75]),
    ):
        if len(sub) < 5:
            continue
        rec_pp = float(np.median([r["obs_pp"] for r in sub]))
        mod_pp = float(np.median([r["mod_pp"] for r in sub]))
        pp_ci = mean_ci([r["pp_err"] for r in sub], seed=seed)
        lines.append(f"| {label} | {len(sub)} | {rec_pp:.1f} | {mod_pp:.1f} | {fmt_mean_ci(pp_ci)} |")
        aline_groups[label] = {"n": len(sub), "rec_pp": rec_pp, "mod_pp": mod_pp, "pp_err_ci": pp_ci}

    n_rec_vent = sum(1 for r in abg_res if r.get("has_rec_vent"))
    med_vt_ml = float(np.median([r["vt_l"] * 1000.0 for r in abg_res])) if abg_res else 0.0
    med_rr = float(np.median([r["rr"] for r in abg_res])) if abg_res else 0.0
    med_peep = float(np.median([r["peep"] for r in abg_res])) if abg_res else 0.0
    lines.extend(
        [
            "",
            "## Intraoperative arterial oxygenation (PaO2, mmHg; predicted minus measured)",
            "",
            f"Settled ABGs at least 20 min after induction without RBC transfusion or QBL > 500 mL, driven by recorded FiO2 (`[-10, +1] min`) and steady-state ventilator settings (`[-15, +1] min`) from `Extra` "
            f"({n_rec_vent}/{len(abg_res)} cases; median VT {med_vt_ml:.0f} mL, RR {med_rr:.1f}/min, PEEP {med_peep:.1f} cmH₂O; "
            f"PBW fallback when unrecorded; 14 mmHg CO₂ pneumoperitoneum for laparoscopic cases).",
            "",
            "| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error (95% CI) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    abg_groups: dict[str, Any] = {}
    for label, sub in (
        ("All ABGs", abg_res),
        ("Age under 50", [r for r in abg_res if r["age"] < 50]),
        ("Age 50-69", [r for r in abg_res if 50 <= r["age"] < 70]),
        ("Age 70 and over", [r for r in abg_res if r["age"] >= 70]),
        ("BMI under 25", [r for r in abg_res if r["bmi"] < 25]),
        ("BMI 25-29.9", [r for r in abg_res if 25 <= r["bmi"] < 30]),
        ("BMI 30-34.9", [r for r in abg_res if 30 <= r["bmi"] < 35]),
        ("BMI 35 and over", [r for r in abg_res if r["bmi"] >= 35]),
        ("Open", [r for r in abg_res if r["approach"] == "Open"]),
        ("Laparoscopic or robotic", [r for r in abg_res if r["approach"] == "Laparoscopic or robotic"]),
        ("FiO2 <= 50% (routine)", [r for r in abg_res if r["fio2"] <= 50.0]),
        ("FiO2 > 50% (elevated)", [r for r in abg_res if r["fio2"] > 50.0]),
    ):
        if len(sub) < 5:
            continue
        f_med = float(np.median([r["fio2"] for r in sub]))
        rec_p = float(np.median([r["obs_po2"] for r in sub]))
        mod_p = float(np.median([r["mod_po2"] for r in sub]))
        err_ci = mean_ci([r["po2_err"] for r in sub], seed=seed)
        lines.append(f"| {label} | {len(sub)} | {f_med:.0f} | {rec_p:.0f} | {mod_p:.0f} | {fmt_mean_ci(err_ci)} |")
        abg_groups[label] = {"n": len(sub), "rec_po2": rec_p, "mod_po2": mod_p, "po2_err_ci": err_ci}

    lines.extend(["", "## Intraoperative acid-base, hemodilution Hb, and glucose (median measured vs predicted)", ""])
    chem_summary: dict[str, Any] = {}
    if abg_res:
        for key, label, obs_k, mod_k, unit, digits in (
            ("pco2", "PaCO2", "obs_pco2", "mod_pco2", " mmHg", 1),
            ("etco2", "EtCO2", "obs_etco2", "mod_etco2", " mmHg", 1),
            ("ph", "pH", "obs_ph", "mod_ph", "", 3),
            ("hco3", "HCO3-", "obs_hco3", "mod_hco3", " mmol/L", 1),
            ("dhb", "Hemodilution dHb", "obs_dhb", "mod_dhb", " g/dL", 2),
            ("dglu", "Intraoperative dGlucose", "obs_dglu", "mod_dglu", " mg/dL", 1),
        ):
            sub = [r for r in abg_res if np.isfinite(r[obs_k]) and np.isfinite(r[mod_k])]
            if len(sub) < 5:
                continue
            r_med = float(np.median([r[obs_k] for r in sub]))
            m_med = float(np.median([r[mod_k] for r in sub]))
            r_mean_ci = mean_ci([r[obs_k] for r in sub], seed=seed)
            m_mean_ci = mean_ci([r[mod_k] for r in sub], seed=seed)
            e_ci = mean_ci([r[mod_k] - r[obs_k] for r in sub], seed=seed)
            lines.append(
                f"- **{label}** (n={len(sub)}): measured {r_med:.{digits}f}{unit} vs predicted "
                f"{m_med:.{digits}f}{unit} (err {fmt_mean_ci(e_ci, digits=digits)})"
            )
            chem_summary[key] = {
                "n": len(sub),
                "rec_med": r_med,
                "mod_med": m_med,
                "rec_mean_ci": r_mean_ci,
                "mod_mean_ci": m_mean_ci,
                "err_ci": e_ci,
            }
            if key == "dhb":
                lines.append(
                    f"  - Means: measured {fmt_mean_ci(r_mean_ci, digits=2)}{unit} vs "
                    f"predicted {fmt_mean_ci(m_mean_ci, digits=2)}{unit}."
                )
                dhb_strata: dict[str, Any] = {}
                for s_label, s_rows in (
                    ("QBL > 0 mL", [r for r in sub if r["qbl_ml"] > 0.0]),
                    ("QBL recorded 0 mL", [r for r in sub if r["qbl_recorded"] and r["qbl_ml"] == 0.0]),
                    ("QBL unrecorded", [r for r in sub if not r["qbl_recorded"]]),
                ):
                    if len(s_rows) < 5:
                        continue
                    so = mean_ci([r["obs_dhb"] for r in s_rows], seed=seed)
                    sm = mean_ci([r["mod_dhb"] for r in s_rows], seed=seed)
                    se = mean_ci([r["mod_dhb"] - r["obs_dhb"] for r in s_rows], seed=seed)
                    lines.append(
                        f"  - {s_label} (n={len(s_rows)}): measured {fmt_mean_ci(so, digits=2)}, "
                        f"predicted {fmt_mean_ci(sm, digits=2)}, paired err {fmt_mean_ci(se, digits=2)}{unit}."
                    )
                    dhb_strata[s_label] = {"n": len(s_rows), "obs_ci": so, "mod_ci": sm, "err_ci": se}
                bleed_sub = [r for r in sub if r["qbl_ml"] > 0.0]
                if bleed_sub:
                    ratios = [r["sim_blood_out_ml"] / r["qbl_ml"] for r in bleed_sub]
                    lines.append(
                        f"  - Simulated hemorrhage fidelity (n={len(bleed_sub)}): "
                        f"median actual/prescribed QBL = {float(np.median(ratios)):.3f} "
                        f"(mean {float(np.mean(ratios)):.3f})."
                    )
                    dhb_strata["bleed_fidelity"] = {
                        "n": len(bleed_sub),
                        "median_ratio": float(np.median(ratios)),
                        "mean_ratio": float(np.mean(ratios)),
                    }
                chem_summary["dhb_strata"] = dhb_strata

    exc_text = "; ".join(f"{reason}: {cnt}" for reason, cnt in sorted(exclusions.items()))
    lines.extend(["", f"ABG exclusions: {exc_text}.", "", SOURCE])

    payload = {
        "generated": utc_date(),
        "awake_pp": awake_groups,
        "aline_pp": aline_groups,
        "abg_po2": abg_groups,
        "chemistry": chem_summary,
        "exclusions": dict(exclusions),
    }
    write_results("mover_pulse_pressure_labs", lines, payload, output_dir=output_dir)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="MOVER external pulse pressure and ABG/lab validation.")
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--max-nibp", type=int, default=1500)
    parser.add_argument("--max-aline", type=int, default=500)
    parser.add_argument("--max-abgs", type=int, default=400)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = run(
        mover_dir=args.mover_dir,
        cache_dir=args.cache,
        output_dir=args.output,
        max_nibp=args.max_nibp,
        max_aline=args.max_aline,
        max_abgs=args.max_abgs,
        workers=args.workers,
        seed=args.seed,
    )
    print(f"Wrote mover_pulse_pressure_labs report: abgs={out['abg_po2'].get('All ABGs', {}).get('n', 0)}")


if __name__ == "__main__":
    main()
