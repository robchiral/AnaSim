"""External MOVER validation of induction hemodynamics (Sevoflurane, TIVA, and Etomidate).

Replays frozen AnaSim parameters (no refitting) across unique-patient UCI Health EPIC
encounters with exact MAR bolus/infusion timestamps, Induction/Intubation events, and
1-minute arterial or cuff blood pressure and heart rate tracks.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from validation.mover.mover_data import (
    CACHE_DIR,
    DEFAULT_MOVER_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE,
    VASOACTIVE_DRUGS,
    VENT_DISPLAY_NAMES,
    build_induction_vent_schedule,
    extract_vent_series,
    find_log_ids_with_display_names,
    fmt_mean_ci,
    fmt_med_iqr,
    infer_telemetry_intubation_s,
    load_cohort,
    load_flowsheet_subset,
    load_meds_for_logs,
    mean_ci,
    median_iqr,
    nonpulsatile_arterial_times,
    parse_bp_pair,
    patient_from_mover,
    utc_date,
    write_results,
)
from validation.mover.mover_data import (
    causal_hold as _causal_hold,
)
from validation.mover.mover_data import (
    sec_from as _sec_from,
)
from validation.vitaldb.vitaldb_replay import (
    CUFF_WINDOW_S,
    INTUBATION_PROFILE,
    STOP,
    RecordedSevo,
    step_headless,
)

_BOLUS_MAP = {
    "propofol": "Propofol",
    "fentanyl": "Fentanyl",
    "remifentanil": "Remifentanil",
    "midazolam": "Midazolam",
    "etomidate": "Etomidate",
    "ketamine": "Ketamine",
    "lidocaine": "Lidocaine",
    "hydromorphone": "Hydromorphone",
    "morphine": "Morphine",
    "rocuronium": "Rocuronium",
    "succinylcholine": "Succinylcholine",
}

_EXCLUDED_NON_VASO = frozenset({"ketamine", "dexmedetomidine"})
DEFAULT_ARMS: tuple[str, ...] = ("sevo", "sevo_aline", "tiva", "etomidate")
ALL_ARMS: tuple[str, ...] = ("sevo", "sevo_aline", "tiva", "tiva_fentanyl", "etomidate")
_TIVA_ARMS = frozenset({"tiva", "tiva_fentanyl"})
_OB_PROCEDURE_RE = re.compile(
    r"DILATION AND EVACUATION|DILATION AND CURETTAGE|PREGNAN|CESAREAN|OBSTET|CERCLAGE|"
    r"ECTOPIC|MISSED ABORT|INCOMPLETE ABORT",
    re.IGNORECASE,
)
_SEVO_NAMES = ("SEV In", "SEV ET", "ISO In", "DES In", "ETN2O", "FIN20 (%)")


def is_ob_procedure(proc_name: str | None) -> bool:
    """Return whether a MOVER primary procedure name represents an OB/uterine evacuation procedure."""
    return bool(_OB_PROCEDURE_RE.search(proc_name or ""))
_ALINE_BP_NAMES = (
    "MAP-ART A-line",
    "BP-ART A-line",
    "Arterial Line MAP (ART)",
    "Arterial Line BP (ART)",
)
_BP_NAMES = (
    *_ALINE_BP_NAMES,
    "NIBP - MAP",
    "NIBP",
    "MAP (mmHg)",
    "BP",
)
_HR_NAMES = ("Heart Rate", "Pulse")


def _extract_bp_series(
    rows: list[tuple[datetime, str, str]],
    t_ind: datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return `(t_s, map_mmhg, sbp_mmhg, is_aline)` sorted by time relative to `t_ind`."""
    aline_map: dict[float, float] = {}
    aline_sbp: dict[float, float] = {}
    nibp_map: dict[float, float] = {}
    nibp_sbp: dict[float, float] = {}
    flat_art = nonpulsatile_arterial_times(rows)

    for ts, name, val in rows:
        t_s = _sec_from(ts, t_ind)
        if not (-1200.0 <= t_s <= 1200.0):
            continue
        is_art = "ART" in name or "A-line" in name
        if is_art and ts in flat_art:
            continue
        target_map = aline_map if is_art else nibp_map
        target_sbp = aline_sbp if is_art else nibp_sbp
        if "MAP" in name:
            try:
                v = float(val)
            except ValueError:
                continue
            if 30.0 <= v <= 180.0:
                target_map[t_s] = v
        else:
            pair = parse_bp_pair(val)
            if pair is None:
                continue
            sbp, dbp = pair
            target_sbp[t_s] = sbp
            if t_s not in target_map:
                target_map[t_s] = (sbp + 2.0 * dbp) / 3.0

    # Prefer arterial line only if it has BOTH pre-induction baseline AND post-induction samples.
    art_pre = [t for t in aline_map if -900.0 <= t < 0.0]
    art_post = [t for t in aline_map if 60.0 <= t <= 600.0]
    use_art = len(art_pre) >= 1 and len(art_post) >= 3
    chosen_map = aline_map if use_art else nibp_map
    chosen_sbp = aline_sbp if use_art else nibp_sbp
    times = np.array(sorted(chosen_map), dtype=float)
    maps = np.array([chosen_map[t] for t in times], dtype=float)
    sbps = np.array([chosen_sbp.get(t, np.nan) for t in times], dtype=float)
    return times, maps, sbps, use_art


def _extract_hr_series(
    rows: list[tuple[datetime, str, str]],
    t_ind: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    hr_by_t: dict[float, float] = {}
    for ts, name, val in rows:
        t_s = _sec_from(ts, t_ind)
        if not (-900.0 <= t_s <= 1200.0):
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if 30.0 <= v <= 180.0 and (t_s not in hr_by_t or name == "Heart Rate"):
            hr_by_t[t_s] = v
    times = np.array(sorted(hr_by_t), dtype=float)
    vals = np.array([hr_by_t[t] for t in times], dtype=float)
    return times, vals


def _extract_gas_series(
    rows: list[tuple[datetime, str, str]],
    t_ind: datetime,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return `(t_s, sev_in_pct, max_other_vol_pct, max_n2o_pct)` over `[-300, +900] s`."""
    sev_in: dict[float, float] = {}
    max_other = 0.0
    max_n2o = 0.0
    for ts, name, val in rows:
        t_s = _sec_from(ts, t_ind)
        if not (-300.0 <= t_s <= 900.0):
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if not np.isfinite(v) or v < 0:
            continue
        if name == "SEV In" and v <= 10.0:
            sev_in[t_s] = v
        elif name in ("ISO In", "DES In") and v <= 20.0:
            max_other = max(max_other, v)
        elif name in ("ETN2O", "FIN20 (%)") and v <= 100.0:
            max_n2o = max(max_n2o, v)
    times = np.array(sorted(sev_in), dtype=float)
    vals = np.array([sev_in[t] for t in times], dtype=float)
    return times, vals, max_other, max_n2o


def _extract_et_sevo_series(
    rows: list[tuple[datetime, str, str]],
    t_ind: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(t_s, sev_et_pct)` sorted by time relative to `t_ind` over `[-300, +900] s`."""
    sev_et: dict[float, float] = {}
    for ts, name, val in rows:
        if name != "SEV ET":
            continue
        t_s = _sec_from(ts, t_ind)
        if not (-300.0 <= t_s <= 900.0):
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if np.isfinite(v) and 0.0 <= v <= 10.0:
            sev_et[t_s] = v
    times = np.array(sorted(sev_et), dtype=float)
    vals = np.array([sev_et[t] for t in times], dtype=float)
    return times, vals


def _piecewise_rate(
    events: list[tuple[float, float]],
    grid: np.ndarray,
) -> np.ndarray:
    """Build piecewise-constant rate array on `grid` from sorted `(t_s, rate)` transitions."""
    out = np.zeros(len(grid), dtype=float)
    if not events:
        return out
    events = sorted(events, key=lambda x: x[0])
    for idx, (t_ev, rate) in enumerate(events):
        t_next = events[idx + 1][0] if idx + 1 < len(events) else np.inf
        mask = (grid >= t_ev) & (grid < t_next)
        out[mask] = rate
    return out


_BOLUS_CAPS: dict[str, float] = {
    "propofol": 500.0,
    "fentanyl": 1000.0,
    "midazolam": 15.0,
    "etomidate": 60.0,
}


def parse_induction_meds(
    meds: list[dict[str, Any]],
    weight_kg: float,
    t_eval_end: float,
) -> tuple[list[tuple[float, str, float]], list[tuple[float, float]], list[tuple[float, float]], float] | None:
    """Parse MAR boluses and propofol/remifentanil infusions, rejecting charting outliers."""
    med_boluses: list[tuple[float, str, float]] = []
    prop_inf_ev: list[tuple[float, float]] = []
    remi_inf_ev: list[tuple[float, float]] = []
    earliest_s = -120.0

    for m in meds:
        t_s = float(m["t_s"])
        if t_s > t_eval_end + 30.0 or t_s < -3600.0:
            continue
        drug = m["drug"]
        kind = m["kind"]
        val = float(m["val"])
        if kind == "bolus" and drug in _BOLUS_MAP:
            cap = _BOLUS_CAPS.get(drug)
            if cap is not None and val > cap:
                return None
            med_boluses.append((t_s, _BOLUS_MAP[drug], val))
            if t_s < earliest_s:
                earliest_s = t_s - 60.0
        elif kind == "infusion":
            if drug == "propofol":
                if m["unit"] == "mcg/kg/min":
                    rate_mg_s = val * weight_kg / 60000.0
                elif m["unit"] == "mcg/min":
                    rate_mg_s = val / 60000.0
                else:
                    rate_mg_s = 0.0
                if rate_mg_s > 2.5:
                    return None
                prop_inf_ev.append((t_s, rate_mg_s))
                if t_s < earliest_s:
                    earliest_s = t_s - 60.0
            elif drug == "remifentanil":
                if m["unit"] == "mcg/kg/min":
                    rate_ug_s = val * weight_kg / 60.0
                elif m["unit"] == "mcg/min":
                    rate_ug_s = val / 60.0
                else:
                    rate_ug_s = 0.0
                if rate_ug_s > 5.0:
                    return None
                remi_inf_ev.append((t_s, rate_ug_s))
                if t_s < earliest_s:
                    earliest_s = t_s - 60.0

    return med_boluses, prop_inf_ev, remi_inf_ev, earliest_s


def build_tiva_pulse_rates(
    grid: np.ndarray,
    med_boluses: list[tuple[float, str, float]],
    prop_inf_ev: list[tuple[float, float]],
    remi_inf_ev: list[tuple[float, float]],
    *,
    t_start: float = -120.0,
    bolus_dur_s: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1-s propofol (mg/s) and remifentanil (ug/s) rates with boluses spread over `bolus_dur_s`."""
    u_prop = _piecewise_rate(prop_inf_ev, grid)
    u_remi = _piecewise_rate(remi_inf_ev, grid)
    for t_b, gname, dose in med_boluses:
        if t_b < t_start:
            continue
        if gname == "Propofol":
            mask = (grid >= t_b) & (grid < t_b + bolus_dur_s)
            if mask.any():
                u_prop[mask] += dose / float(mask.sum())
        elif gname == "Remifentanil":
            mask = (grid >= t_b) & (grid < t_b + bolus_dur_s)
            if mask.any():
                u_remi[mask] += dose / float(mask.sum())
    return u_prop, u_remi


def sample_mover_bp(
    times: np.ndarray,
    grid: np.ndarray,
    values: np.ndarray,
    *,
    is_aline: bool,
) -> np.ndarray:
    """Average model MAP over the measurement window preceding each arterial-line or cuff reading."""
    offsets = np.linspace(-10.0, 0.0, 5) if is_aline else np.linspace(-CUFF_WINDOW_S, 0.0, 9)
    return np.interp(times[:, None] + offsets, grid, values).mean(axis=1)


def apply_induction_vent_step(
    eng: SimulationEngine,
    sched: dict[str, np.ndarray],
    idx: int,
    now: float,
    t_intub_s: float,
    state: dict[str, Any],
) -> None:
    """Apply recorded pre-intubation bag-mask and post-intubation ventilator/FGF transitions."""
    if not state["intubated"]:
        if now >= t_intub_s:
            vt = float(sched["vent_vt"][idx])
            rr = float(sched["vent_rr"][idx])
            peep = float(sched["vent_peep"][idx])
            o2 = float(sched["fgf_o2"][idx])
            air = float(sched["fgf_air"][idx])
            eng.set_two_hand_mask(False)
            eng.set_airway_mode("ETT")
            eng.set_vent_settings(rr=rr, vt=vt, peep=peep, ie="1:2", mode="VCV")
            eng.set_vent_power(True)
            eng.set_fgf(o2, air)
            eng.start_disturbance(INTUBATION_PROFILE)
            state["intubated"] = True
            state["bag_key"] = (False, 0.0, 0.0)
            state["vent_key"] = (round(vt, 3), round(rr, 1), round(peep, 1))
            state["fgf_key"] = (round(o2, 2), round(air, 2))
        else:
            b_on = bool(sched["bag_active"][idx])
            b_vt = float(sched["bag_vt"][idx])
            b_rr = float(sched["bag_rr"][idx])
            key = (b_on, round(b_vt, 3), round(b_rr, 1)) if b_on else (False, 0.0, 0.0)
            if key != state["bag_key"]:
                if b_on:
                    eng.set_two_hand_mask(True)
                    eng.set_bag_mask_ventilation(True, rr=b_rr, vt=b_vt, p_max=20.0)
                else:
                    # Open the APL valve when bagging pauses so FGF does not build
                    # inadvertent 20 cmH2O CPAP/Valsalva pressure against the mask.
                    eng.set_bag_mask_ventilation(False, p_max=0.0)
                    eng.set_two_hand_mask(False)
                state["bag_key"] = key
    else:
        vt = float(sched["vent_vt"][idx])
        rr = float(sched["vent_rr"][idx])
        peep = float(sched["vent_peep"][idx])
        v_key = (round(vt, 3), round(rr, 1), round(peep, 1))
        if v_key != state["vent_key"]:
            eng.set_vent_settings(rr=rr, vt=vt, peep=peep, ie="1:2", mode="VCV")
            state["vent_key"] = v_key
        o2 = float(sched["fgf_o2"][idx])
        air = float(sched["fgf_air"][idx])
        f_key = (round(o2, 2), round(air, 2))
        if f_key != state["fgf_key"]:
            eng.set_fgf(o2, air)
            state["fgf_key"] = f_key


def inspired_sevo_grid(
    times: np.ndarray, values: np.ndarray, grid: np.ndarray, *, interpolate: bool,
) -> np.ndarray:
    """Hold inspired sevoflurane or interpolate between adjacent one-minute readings."""
    held = _causal_hold(times, values, grid)
    if not interpolate or len(times) < 2:
        return held
    inside = np.flatnonzero((grid >= times[0]) & (grid < times[-1]))
    left = np.searchsorted(times, grid[inside], side="right") - 1
    adjacent = inside[np.diff(times)[left] <= 60.0]
    held[adjacent] = np.interp(grid[adjacent], times, values)
    return held


def _simulate_case(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Worker: run headless frozen-parameter AnaSim induction replay for one MOVER case."""
    row = payload["row"]
    arm = payload["arm"]
    meds = payload["meds"]
    bp_t = np.asarray(payload["bp_t"], dtype=float)
    bp_map = np.asarray(payload["bp_map"], dtype=float)
    bp_sbp = np.asarray(payload["bp_sbp"], dtype=float)
    is_aline = bool(payload["is_aline"])
    hr_t = np.asarray(payload["hr_t"], dtype=float)
    hr_v = np.asarray(payload["hr_v"], dtype=float)
    sev_t = np.asarray(payload["sev_t"], dtype=float)
    sev_in = np.asarray(payload["sev_in"], dtype=float)
    et_t = np.asarray(payload.get("et_t", ()), dtype=float)
    et_obs = np.asarray(payload.get("et_obs", ()), dtype=float)
    t_intub_s = float(payload["t_intub_s"])
    t_eval_end = float(payload["t_eval_end"])
    first_pressor_s = payload["first_pressor_s"]
    baseline_map = float(payload["baseline_map"])
    baseline_hr = float(payload["baseline_hr"])
    weight_kg = float(row["weight_kg"])

    # Determine simulation start to include pre-op midazolam/fentanyl (up to 60 min prior).
    parsed = parse_induction_meds(meds, weight_kg, t_eval_end)
    if parsed is None:
        return None
    med_boluses, prop_inf_ev, remi_inf_ev, earliest_s = parsed

    earliest_s = max(-3600.0, np.floor(earliest_s / 5.0) * 5.0)
    t_stop = float(np.ceil(t_eval_end / 5.0) * 5.0 + 10.0)
    # Use 5-s steps during quiet pre-op equilibration (< -60 s) and 1-s steps during induction.
    pre_grid = np.arange(earliest_s, -60.0, 5.0) if earliest_s < -60.0 else np.array([], dtype=float)
    ind_grid = np.arange(-60.0, t_stop + 1.0, 1.0)
    grid = np.concatenate([pre_grid, ind_grid]) if len(pre_grid) else ind_grid

    prop_rate = _piecewise_rate(prop_inf_ev, grid)
    remi_rate = _piecewise_rate(remi_inf_ev, grid)

    if len(sev_t) >= 1 and arm not in _TIVA_ARMS:
        fi_sevo_pct = _causal_hold(sev_t, sev_in, grid)
    else:
        fi_sevo_pct = np.zeros_like(grid)

    has_opioid = any(d in ("Fentanyl", "Remifentanil", "Hydromorphone", "Morphine") for _, d, _ in med_boluses) or bool(remi_inf_ev)
    t_pre_bp_s = float(payload.get("t_pre_bp_s", -60.0))
    default_vt = min(0.6, 0.008 * patient_from_mover(row, baseline_map=baseline_map, baseline_hr=baseline_hr, use_preop_labs=False).predicted_body_weight())
    vent_data = payload.get("vent")
    vent_sched = build_induction_vent_schedule(vent_data, grid, t_intub_s, default_vt_l=default_vt)

    def _run_sim(
        b_map: float,
        b_hr: float,
        stop_at_s: float | None = None,
        *,
        sched_use: dict[str, np.ndarray] | None = None,
        intub_s_use: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        use_sched = vent_sched if sched_use is None else sched_use
        use_intub_s = t_intub_s if intub_s_use is None else intub_s_use
        pat = patient_from_mover(row, baseline_map=b_map, baseline_hr=b_hr, use_preop_labs=True)
        eng = SimulationEngine(
            pat,
            SimulationConfig(
                mode="awake",
                concomitant_opioids=has_opioid,
                rng_seed=1,
                maintenance_fluid_ml_hr=150.0,
            ),
        )
        eng.start()
        eng.set_airway_mode("Mask")
        eng.set_fgf(6.0, 0.0)

        sevo = RecordedSevo(eng) if arm not in _TIVA_ARMS else None
        pending = sorted(med_boluses, key=lambda x: x[0])
        v_state: dict[str, Any] = {
            "intubated": False,
            "bag_key": (False, 0.0, 0.0),
            "vent_key": None,
            "fgf_key": None,
        }
        m_arr = np.empty(len(grid), dtype=float)
        h_arr = np.empty(len(grid), dtype=float)
        c_arr = np.empty(len(grid), dtype=float)
        et_arr = np.empty(len(grid), dtype=float)
        m_arr[0] = eng.state.map
        h_arr[0] = eng.state.hr
        c_arr[0] = eng.state.etco2
        et_arr[0] = eng.pk_sevo.state.p_et * 100.0

        for i, dt in enumerate(np.diff(grid), start=1):
            now = float(grid[i - 1])
            while pending and pending[0][0] <= now:
                _, generic_name, dose = pending.pop(0)
                eng.give_drug_bolus(generic_name, dose)
            apply_induction_vent_step(eng, use_sched, i - 1, now, use_intub_s, v_state)
            if sevo is not None:
                sevo.fi_pct = float(fi_sevo_pct[i - 1])
            eng.infusion_rates["propofol"] = float(prop_rate[i - 1])
            eng.infusion_rates["remi"] = float(remi_rate[i - 1])
            step_headless(eng, float(dt))
            m_arr[i] = eng.state.map
            h_arr[i] = eng.state.hr
            c_arr[i] = eng.state.etco2
            et_arr[i] = eng.pk_sevo.state.p_et * 100.0
            if stop_at_s is not None and grid[i] >= stop_at_s:
                m_arr[i + 1 :] = m_arr[i]
                h_arr[i + 1 :] = h_arr[i]
                c_arr[i + 1 :] = c_arr[i]
                et_arr[i + 1 :] = et_arr[i]
                break
        return m_arr, h_arr, c_arr, et_arr

    # Anchor pre-induction baseline at the actual time the pre-induction cuff reading was taken
    # so holding-area midazolam/fentanyl given earlier is not double-counted against `baseline_map`.
    b_map_use, b_hr_use = baseline_map, baseline_hr
    if any(t_b < t_pre_bp_s for t_b, _, _ in med_boluses):
        pre_m, pre_h, _, _ = _run_sim(baseline_map, baseline_hr, stop_at_s=t_pre_bp_s)
        m_at_pre = float(np.interp(t_pre_bp_s, grid, pre_m))
        h_at_pre = float(np.interp(t_pre_bp_s, grid, pre_h))
        if abs(baseline_map - m_at_pre) > 1.0 or abs(baseline_hr - h_at_pre) > 1.0:
            b_map_use = float(np.clip(baseline_map + (baseline_map - m_at_pre) * 1.10, 55.0, 175.0))
            b_hr_use = float(np.clip(baseline_hr + (baseline_hr - h_at_pre) * 1.05, 40.0, 145.0))

    # Both analyses use the same baseline before changing the inspired gas input.
    if payload["interpolate_sevo"] and arm not in _TIVA_ARMS:
        fi_sevo_pct = inspired_sevo_grid(sev_t, sev_in, grid, interpolate=True)
    mod_map, mod_hr, mod_etco2, mod_etsevo = _run_sim(b_map_use, b_hr_use)

    # Evaluate readings in [60 s, t_eval_end], retaining same-minute pressor-triggering readings (<=).
    eval_mask = (bp_t >= 60.0) & (bp_t <= t_eval_end)
    if first_pressor_s is not None:
        eval_mask &= bp_t <= float(first_pressor_s)
    if eval_mask.sum() < 1:
        return None
    t_eval = bp_t[eval_mask]
    rec_map = bp_map[eval_mask]
    rec_sbp = bp_sbp[eval_mask]

    def _sample_pred_map(m_curve: np.ndarray) -> np.ndarray:
        return sample_mover_bp(t_eval, grid, m_curve, is_aline=is_aline)

    pred_map = _sample_pred_map(mod_map)
    err_map = pred_map - rec_map

    # VitalDB-equivalent stop rule censoring (first reading with MAP<65, SBP<90, or HR<45).
    rec_hr_at_bp = (
        np.interp(t_eval, hr_t, hr_v, left=np.nan, right=np.nan)
        if len(hr_t) >= 2
        else np.full_like(t_eval, np.nan)
    )
    trigger = np.flatnonzero(
        (rec_map < STOP[0])
        | (np.isfinite(rec_sbp) & (rec_sbp < STOP[1]))
        | (np.isfinite(rec_hr_at_bp) & (rec_hr_at_bp < STOP[2]))
    )
    stop_end = int(trigger[0]) + 1 if len(trigger) else len(err_map)
    err_map_stopped = err_map[:stop_end]
    t_eval_stopped = t_eval[:stop_end]

    # HR evaluation over 1-min HR samples in [60 s, t_eval_end] up to first pressor (<=).
    hr_mask = (hr_t >= 60.0) & (hr_t <= t_eval_end)
    if first_pressor_s is not None:
        hr_mask &= hr_t <= float(first_pressor_s)
    err_hr = np.interp(hr_t[hr_mask], grid, mod_hr) - hr_v[hr_mask] if hr_mask.sum() >= 1 else np.array([])

    # Post-intubation EtCO2 evaluation (1-min samples >= 15 mmHg after ETT connection).
    err_etco2 = np.array([], dtype=float)
    if vent_data and vent_data.get("t_s"):
        v_t = np.asarray(vent_data["t_s"], dtype=float)
        v_co2 = np.asarray(vent_data["etco2"], dtype=float)
        co2_mask = (v_t >= t_intub_s + 60.0) & (v_t <= t_eval_end) & np.isfinite(v_co2) & (v_co2 >= 15.0) & (v_co2 <= 75.0)
        if first_pressor_s is not None:
            co2_mask &= v_t <= float(first_pressor_s)
        if co2_mask.sum() >= 1:
            err_etco2 = np.interp(v_t[co2_mask], grid, mod_etco2) - v_co2[co2_mask]

    # Match the gas readings through the first pressor, including that timestamp.
    et_mask = (arm in ("sevo", "sevo_aline")) & (et_t >= 60.0) & (et_t <= t_eval_end)
    if first_pressor_s is not None:
        et_mask &= et_t <= float(first_pressor_s)
    et_times = et_t[et_mask]
    et_obs_eval = et_obs[et_mask]
    et_errors = np.interp(et_times, grid, mod_etsevo) - et_obs_eval
    et_vent_mask = et_obs_eval >= 0.1
    if et_times.size and vent_data and vent_data.get("t_s"):
        v_t = np.asarray(vent_data["t_s"], dtype=float)
        v_co2 = np.asarray(vent_data["etco2"], dtype=float)
        fin_co2 = np.isfinite(v_co2)
        if fin_co2.any():
            vt_co2 = v_t[fin_co2]
            vv_co2 = v_co2[fin_co2]
            idx_r = np.searchsorted(vt_co2, et_times, side="left")
            idx_l = np.clip(idx_r - 1, 0, len(vt_co2) - 1)
            idx_r = np.clip(idx_r, 0, len(vt_co2) - 1)
            dl = np.abs(et_times - vt_co2[idx_l])
            dr = np.abs(vt_co2[idx_r] - et_times)
            nearest = np.where(dl <= dr, idx_l, idx_r)
            near_dt = np.minimum(dl, dr)
            et_vent_mask &= (near_dt > 30.0) | (vv_co2[nearest] >= 15.0)
    et_metrics = {}
    for prefix, mask_sub in (("etsevo", np.ones(len(et_times), dtype=bool)), ("etsevo_vent", et_vent_mask)):
        t_sub = et_times[mask_sub]
        e_sub = et_errors[mask_sub]
        for suffix, errors in (
            ("all", e_sub),
            ("1_4", e_sub[t_sub < 270.0]),
            ("5_10", e_sub[t_sub >= 270.0]),
        ):
            et_metrics[f"{prefix}_err_{suffix}"] = float(errors.mean()) if errors.size else float("nan")
            et_metrics[f"{prefix}_mae_{suffix}"] = float(np.abs(errors).mean()) if errors.size else float("nan")

    # Non-overlapping window bins: [60, 120), [120, 300), [300, 600].
    window_specs = (
        ("1-2 min", 60.0, 120.0, False),
        ("2-5 min", 120.0, 300.0, False),
        ("5-10 min", 300.0, 600.0, True),
    )

    def _window_metrics(p_map: np.ndarray) -> tuple[dict[str, tuple[float, float]], dict[str, float], dict[str, float]]:
        e_map = p_map - rec_map
        e_map_s = e_map[:stop_end]
        rec_pct = 100.0 * (rec_map / baseline_map - 1.0)
        mod_pct = 100.0 * (p_map / baseline_map - 1.0)
        crs: dict[str, tuple[float, float]] = {}
        w_err: dict[str, float] = {}
        w_err_s: dict[str, float] = {}
        for label, lo, hi, inclusive_hi in window_specs:
            m = (t_eval >= lo) & ((t_eval <= hi) if inclusive_hi else (t_eval < hi))
            if m.any():
                crs[label] = (float(rec_pct[m].mean()), float(mod_pct[m].mean()))
                w_err[label] = float(e_map[m].mean())
            ms = (t_eval_stopped >= lo) & ((t_eval_stopped <= hi) if inclusive_hi else (t_eval_stopped < hi))
            if ms.any():
                w_err_s[label] = float(e_map_s[ms].mean())
        crs["lowest in 10 min"] = (float(rec_pct.min()), float(mod_pct.min()))
        post_intub = (t_eval >= t_intub_s) & (t_eval <= t_intub_s + 180.0)
        if post_intub.any():
            crs["post-intubation peak"] = (float(rec_pct[post_intub].max()), float(mod_pct[post_intub].max()))
            w_err["post-intubation peak"] = float(p_map[post_intub].max() - rec_map[post_intub].max())
        return crs, w_err, w_err_s

    course, window_err, window_err_stopped = _window_metrics(pred_map)

    # Optional telemetry-aligned ventilation/intubation sensitivity replay (strictly input-derived).
    telem_intub_s = infer_telemetry_intubation_s(vent_data, t_intub_s, t_max_s=max(600.0, t_eval_end))
    telem_map_err = float(err_map.mean())
    telem_map_err_stopped = float(err_map_stopped.mean())
    telem_etsevo_err = et_metrics["etsevo_err_all"]
    telem_etsevo_mae = et_metrics["etsevo_mae_all"]
    telem_window_err = dict(window_err)
    telem_window_err_stopped = dict(window_err_stopped)
    if telem_intub_s is not None and abs(telem_intub_s - t_intub_s) > 30.0:
        telem_sched = build_induction_vent_schedule(vent_data, grid, telem_intub_s, default_vt_l=default_vt)
        t_mod_map, _, _, t_mod_etsevo = _run_sim(b_map_use, b_hr_use, sched_use=telem_sched, intub_s_use=telem_intub_s)
        t_pred_map = _sample_pred_map(t_mod_map)
        t_err = t_pred_map - rec_map
        telem_map_err = float(t_err.mean())
        telem_map_err_stopped = float(t_err[:stop_end].mean())
        if et_times.size:
            t_et_err = np.interp(et_times, grid, t_mod_etsevo) - et_obs_eval
            telem_etsevo_err = float(t_et_err.mean())
            telem_etsevo_mae = float(np.abs(t_et_err).mean())
        _, telem_window_err, telem_window_err_stopped = _window_metrics(t_pred_map)

    has_midaz = any(d == "Midazolam" for _, d, _ in med_boluses)

    return {
        "log_id": row["log_id"],
        "arm": arm,
        "pressor_free": first_pressor_s is None,
        "has_midaz": has_midaz,
        "age": float(row["age"]),
        "bmi": float(row["bmi"]),
        "asa": int(row["asa"]),
        "htn": int(row["htn"]),
        "is_aline": is_aline,
        "is_ob": bool(payload.get("is_ob", False)),
        "has_gas_track": bool(payload.get("has_gas_track", len(sev_t) > 0)),
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "t_intub_s": t_intub_s,
        "telem_intub_s": telem_intub_s,
        "n_bp": len(err_map),
        "mean_map_err": float(err_map.mean()),
        "mean_map_err_stopped": float(err_map_stopped.mean()),
        "telem_map_err": telem_map_err,
        "telem_map_err_stopped": telem_map_err_stopped,
        "telem_etsevo_err": telem_etsevo_err,
        "telem_etsevo_mae": telem_etsevo_mae,
        "telem_window_err": telem_window_err,
        "telem_window_err_stopped": telem_window_err_stopped,
        "mean_hr_err": float(err_hr.mean()) if len(err_hr) else float("nan"),
        "mean_etco2_err": float(err_etco2.mean()) if len(err_etco2) else float("nan"),
        "etco2_mae": float(np.abs(err_etco2).mean()) if len(err_etco2) else float("nan"),
        **et_metrics,
        "has_pre_intub_bag": bool(vent_sched["bag_active"].any()),
        "has_rec_vent": bool(vent_data and vent_data.get("t_s")),
        "course": course,
        "window_err": window_err,
        "window_err_stopped": window_err_stopped,
    }


def _arm_summary_lines(title: str, results: list[dict[str, Any]]) -> list[str]:
    if not results:
        return [f"## {title}", "", "No eligible cases retained.", ""]
    lines = [
        f"## {title} (n={len(results)})",
        "",
        "| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |",
        "|---|---:|---|---|---|",
    ]

    def add_row(label: str, sub: list[dict[str, Any]]) -> None:
        if len(sub) < 3:
            return
        m_all = fmt_mean_ci(mean_ci([r["mean_map_err"] for r in sub]))
        m_stp = fmt_mean_ci(mean_ci([r["mean_map_err_stopped"] for r in sub]))
        h_err = fmt_mean_ci(mean_ci([r["mean_hr_err"] for r in sub if np.isfinite(r["mean_hr_err"])]))
        lines.append(f"| {label} | {len(sub)} | {m_all} | {m_stp} | {h_err} |")

    add_row("All", results)
    add_row("Pressor-free (<=11 min)", [r for r in results if r["pressor_free"]])
    add_row("Pressor-treated (censored <= first pressor)", [r for r in results if not r["pressor_free"]])
    add_row("Age under 45", [r for r in results if r["age"] < 45])
    add_row("Age 45-59", [r for r in results if 45 <= r["age"] < 60])
    add_row("Age 60-69", [r for r in results if 60 <= r["age"] < 70])
    add_row("Age 70 and over", [r for r in results if r["age"] >= 70])
    add_row("BMI under 25", [r for r in results if r["bmi"] < 25])
    add_row("BMI 25-29.9", [r for r in results if 25 <= r["bmi"] < 30])
    add_row("BMI 30-34.9", [r for r in results if 30 <= r["bmi"] < 35])
    add_row("BMI 35 and over", [r for r in results if r["bmi"] >= 35])
    add_row("Normotensive (no HTN dx)", [r for r in results if not r["htn"]])
    add_row("Hypertensive (HTN dx)", [r for r in results if r["htn"]])
    add_row("ASA 1-2", [r for r in results if r["asa"] <= 2])
    add_row("ASA 3+", [r for r in results if r["asa"] >= 3])
    add_row("No pre-op midazolam", [r for r in results if not r["has_midaz"]])
    add_row("With pre-op midazolam", [r for r in results if r["has_midaz"]])
    add_row("Invasive A-line", [r for r in results if r["is_aline"]])
    add_row("Non-invasive NIBP", [r for r in results if not r["is_aline"]])
    if results[0].get("arm") == "tiva_fentanyl":
        add_row("Non-OB / non-uterine procedures", [r for r in results if not r.get("is_ob")])
        add_row("OB / uterine (D&E, D&C)", [r for r in results if r.get("is_ob")])
        add_row("Gas track recorded (0% volatile)", [r for r in results if r.get("has_gas_track")])
        add_row("No gas track recorded", [r for r in results if not r.get("has_gas_track")])

    telem_shifted = [
        r for r in results
        if r.get("telem_intub_s") is not None and abs(float(r["telem_intub_s"]) - float(r["t_intub_s"])) > 30.0
    ]
    if len(telem_shifted) >= 3:
        t_all = fmt_mean_ci(mean_ci([r["telem_map_err"] for r in results]))
        t_stp = fmt_mean_ci(mean_ci([r["telem_map_err_stopped"] for r in results]))
        t_25 = [r["telem_window_err"]["2-5 min"] for r in results if "2-5 min" in r.get("telem_window_err", {})]
        t_510 = [r["telem_window_err"]["5-10 min"] for r in results if "5-10 min" in r.get("telem_window_err", {})]
        shifts = [float(r["telem_intub_s"]) - float(r["t_intub_s"]) for r in telem_shifted]
        extra_win = ""
        if t_25 and t_510:
            extra_win = f" (2-5 min {fmt_mean_ci(mean_ci(t_25))}; 5-10 min {fmt_mean_ci(mean_ci(t_510))})"
        t_et_errs = [r["telem_etsevo_err"] for r in results if np.isfinite(r.get("telem_etsevo_err", float("nan")))]
        t_et_maes = [r["telem_etsevo_mae"] for r in results if np.isfinite(r.get("telem_etsevo_mae", float("nan")))]
        extra_et = ""
        if len(t_et_errs) >= 3:
            extra_et = (
                f"; EtSevo bias {fmt_mean_ci(mean_ci(t_et_errs), digits=2)} % atm, "
                f"MAE {fmt_mean_ci(mean_ci(t_et_maes), digits=2)} % atm"
            )
        lines.extend(
            [
                "",
                f"Telemetry-aligned intubation sensitivity (shifted in {len(telem_shifted)}/{len(results)} cases, "
                f"median shift {np.median(shifts):+.0f} s): MAP err all {t_all}, stop-rule {t_stp} mmHg{extra_win}{extra_et}.",
            ]
        )

    co2_vals = [r["mean_etco2_err"] for r in results if np.isfinite(r.get("mean_etco2_err", float("nan")))]
    co2_maes = [r["etco2_mae"] for r in results if np.isfinite(r.get("etco2_mae", float("nan")))]
    if len(co2_vals) >= 3:
        n_bag = sum(1 for r in results if r.get("has_pre_intub_bag"))
        lines.extend(
            [
                "",
                f"Post-intubation EtCO2 (n={len(co2_vals)}): bias {fmt_mean_ci(mean_ci(co2_vals))} mmHg, "
                f"MAE {fmt_mean_ci(mean_ci(co2_maes))} mmHg. Pre-intubation bag-mask ventilation recorded: "
                f"{n_bag}/{len(results)} ({100.0 * n_bag / len(results):.1f}%).",
            ]
        )

    for suffix, label in (("all", "1-10"), ("1_4", "1-4"), ("5_10", "5-10")):
        errors = [r[f"etsevo_err_{suffix}"] for r in results if np.isfinite(r[f"etsevo_err_{suffix}"])]
        maes = [r[f"etsevo_mae_{suffix}"] for r in results if np.isfinite(r[f"etsevo_mae_{suffix}"])]
        if len(errors) >= 3:
            lines.append(
                f"Same-case induction EtSevo ({label} min, n={len(errors)}): "
                f"bias {fmt_mean_ci(mean_ci(errors), digits=2)} % atm, "
                f"MAE {fmt_mean_ci(mean_ci(maes), digits=2)} % atm."
            )
    v_errs = [r["etsevo_vent_err_all"] for r in results if np.isfinite(r.get("etsevo_vent_err_all", float("nan")))]
    v_maes = [r["etsevo_vent_mae_all"] for r in results if np.isfinite(r.get("etsevo_vent_mae_all", float("nan")))]
    if len(v_errs) >= 3:
        lines.append(
            f"Same-case induction EtSevo (ventilated samples >=0.1% and EtCO2>=15, 1-10 min, n={len(v_errs)}): "
            f"bias {fmt_mean_ci(mean_ci(v_errs), digits=2)} % atm, "
            f"MAE {fmt_mean_ci(mean_ci(v_maes), digits=2)} % atm."
        )

    lines.extend(
        [
            "",
            "Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):",
            "",
            "| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for key in ("1-2 min", "2-5 min", "5-10 min", "lowest in 10 min", "post-intubation peak"):
        pairs = [r["course"][key] for r in results if key in r["course"]]
        errs = [r["window_err"][key] for r in results if key in r["window_err"]]
        errs_s = [r["window_err_stopped"][key] for r in results if key in r.get("window_err_stopped", {})]
        if not pairs:
            continue
        arr = np.asarray(pairs, dtype=float)
        rec_s = fmt_med_iqr(median_iqr(arr[:, 0]), digits=0, suffix="%")
        mod_s = fmt_med_iqr(median_iqr(arr[:, 1]), digits=0, suffix="%")
        err_s = fmt_mean_ci(mean_ci(errs)) if errs else "-"
        err_stp_s = fmt_mean_ci(mean_ci(errs_s)) if errs_s else "-"
        lines.append(f"| {key} | {len(pairs)} | {rec_s} | {mod_s} | {err_s} | {err_stp_s} |")
    lines.append("")
    return lines


def collect_induction_tasks(
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    sevo_cases: int = 600,
    tiva_cases: int = 300,
    tiva_fentanyl_cases: int = 0,
    seed: int = 42,
    include_sevo_aline: bool = True,
    arms: Collection[str] | None = None,
    exclude_ob: bool = False,
    load_vent: bool = True,
    interpolate_sevo: bool = False,
) -> tuple[list[dict[str, Any]], int, int, Counter[str]]:
    """Screen and assemble standardized MOVER induction replay payloads across selected arms."""
    want_arms = set(arms) if arms is not None else set(DEFAULT_ARMS)
    unknown = want_arms - set(ALL_ARMS)
    if unknown:
        raise ValueError(f"Unsupported MOVER induction arm(s): {sorted(unknown)}; choose from {ALL_ARMS}")
    want_sevo_aline = include_sevo_aline and "sevo_aline" in want_arms
    cohort = load_cohort(
        mover_dir,
        cache_dir,
        where="has_cpb = 0 AND has_olv = 0 AND has_lma = 0 AND t_induction IS NOT NULL AND t_intubation IS NOT NULL",
    )
    eligible: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for row in cohort:
        dt_intub = _sec_from(row["t_intubation"], row["t_induction"])
        if not (0.0 <= dt_intub <= 600.0):
            exclusions["intubation outside 0-10 min of induction"] += 1
            continue
        eligible.append(row)

    meds_by_log = load_meds_for_logs([r["log_id"] for r in eligible], mover_dir, cache_dir)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(eligible))
    sevo_all_eligible: list[tuple[dict[str, Any], list[dict[str, Any]], float | None]] = []
    tiva_cands: list[tuple[dict[str, Any], list[dict[str, Any]], float | None]] = []
    tiva_fent_cands: list[tuple[dict[str, Any], list[dict[str, Any]], float | None]] = []
    etom_cands: list[tuple[dict[str, Any], list[dict[str, Any]], float | None]] = []

    for idx in order:
        row = eligible[int(idx)]
        t_ind = row["t_induction"]
        raw_meds = meds_by_log.get(row["log_id"], [])
        rel_meds = [{**m, "t_s": _sec_from(m["ts"], t_ind)} for m in raw_meds]
        win_meds = [m for m in rel_meds if -900.0 <= m["t_s"] <= 660.0]

        if any(m["drug"] in _EXCLUDED_NON_VASO for m in win_meds):
            exclusions["ketamine or dexmedetomidine during induction"] += 1
            continue

        # Check earliest vasoactive drug in [-15 min, +11 min].
        pressor_times = [
            m["t_s"]
            for m in win_meds
            if m["drug"] in VASOACTIVE_DRUGS and (m["kind"] == "bolus" or m["val"] > 0)
        ]
        if any(t < 60.0 for t in pressor_times):
            exclusions["vasoactive drug before +1 min"] += 1
            continue
        first_pressor = min(pressor_times) if pressor_times else None

        prop_bolus = sum(
            m["val"] for m in rel_meds if m["drug"] == "propofol" and m["kind"] == "bolus" and -120.0 <= m["t_s"] <= 120.0
        )
        etom_bolus = sum(
            m["val"] for m in rel_meds if m["drug"] == "etomidate" and m["kind"] == "bolus" and -120.0 <= m["t_s"] <= 120.0
        )
        has_prop_inf = any(
            m["drug"] == "propofol" and m["kind"] == "infusion" and m["val"] > 0 and -120.0 <= m["t_s"] <= 300.0
            for m in rel_meds
        )
        has_remi_inf = any(
            m["drug"] == "remifentanil" and m["kind"] == "infusion" and m["val"] > 0 and -120.0 <= m["t_s"] <= 300.0
            for m in rel_meds
        )
        has_remi_any = any(
            m["drug"] == "remifentanil" and -900.0 <= m["t_s"] <= 660.0
            for m in rel_meds
        )
        t_ready_cand = _sec_from(row["t_ready"], t_ind) if row["t_ready"] is not None else 600.0
        t_eval_cand = min(600.0, max(120.0, t_ready_cand))
        has_fent_bolus = any(
            m["drug"] == "fentanyl" and m["kind"] == "bolus" and m["val"] > 0 and -900.0 <= m["t_s"] <= t_eval_cand
            for m in rel_meds
        )
        wt = float(row["weight_kg"])

        if etom_bolus > 0 and prop_bolus == 0 and 0.1 * wt <= etom_bolus <= 0.6 * wt and not has_prop_inf:
            etom_cands.append((row, rel_meds, first_pressor))
        elif row["asa"] <= 3 and has_prop_inf and has_remi_inf:
            tiva_cands.append((row, rel_meds, first_pressor))
        elif row["asa"] <= 3 and has_prop_inf and not has_remi_any and has_fent_bolus:
            if exclude_ob and is_ob_procedure(row.get("procedure_name")):
                if "tiva_fentanyl" in want_arms:
                    exclusions["OB/uterine procedure excluded from propofol-fentanyl TIVA"] += 1
            else:
                tiva_fent_cands.append((row, rel_meds, first_pressor))
        elif row["asa"] <= 3 and 0.5 * wt <= prop_bolus <= 4.0 * wt and not has_prop_inf and not has_remi_inf:
            sevo_all_eligible.append((row, rel_meds, first_pressor))

    # Draw unbiased random Sevo candidates without conditioning on future pressor administration.
    sevo_cands = sevo_all_eligible[: sevo_cases * 2] if "sevo" in want_arms else []
    aline_ids: set[str] = set()
    sevo_aline_extra: list[tuple[dict[str, Any], list[dict[str, Any]], float | None]] = []
    if want_sevo_aline:
        aline_ids = find_log_ids_with_display_names(
            "BP",
            [r["log_id"] for r, _, _ in sevo_all_eligible],
            _ALINE_BP_NAMES,
            mover_dir=mover_dir,
        )
        sevo_sample_ids = {r["log_id"] for r, _, _ in sevo_cands}
        sevo_aline_extra = [
            item for item in sevo_all_eligible[len(sevo_cands) :]
            if item[0]["log_id"] not in sevo_sample_ids and item[0]["log_id"] in aline_ids
        ]

    tiva_sel = (tiva_cands[: tiva_cases * 2] if tiva_cases > 0 else tiva_cands) if "tiva" in want_arms else []
    tiva_fent_sel = (
        (tiva_fent_cands[: tiva_fentanyl_cases * 2] if tiva_fentanyl_cases > 0 else tiva_fent_cands)
        if "tiva_fentanyl" in want_arms
        else []
    )
    etom_sel = etom_cands if "etomidate" in want_arms else []
    all_cands: list[tuple[str, dict[str, Any], list[dict[str, Any]], float | None]] = (
        [("sevo", r, m, p) for r, m, p in sevo_cands]
        + [("sevo_aline", r, m, p) for r, m, p in sevo_aline_extra]
        + [("tiva", r, m, p) for r, m, p in tiva_sel]
        + [("tiva_fentanyl", r, m, p) for r, m, p in tiva_fent_sel]
        + [("etomidate", r, m, p) for r, m, p in etom_sel]
    )
    cand_ids = [r["log_id"] for _, r, _, _ in all_cands]

    bp_rows = load_flowsheet_subset("BP", cand_ids, _BP_NAMES, mover_dir=mover_dir)
    hr_rows = load_flowsheet_subset("HR", cand_ids, _HR_NAMES, mover_dir=mover_dir)
    gas_rows = load_flowsheet_subset("Gas", cand_ids, _SEVO_NAMES, mover_dir=mover_dir)
    o2_rows = (
        load_flowsheet_subset("O2", cand_ids, ("O2 Flow Rate (L/min)",), mover_dir=mover_dir)
        if load_vent
        else {}
    )
    extra_rows = (
        load_flowsheet_subset("Extra", cand_ids, VENT_DISPLAY_NAMES, mover_dir=mover_dir)
        if load_vent
        else {}
    )

    tasks: list[dict[str, Any]] = []
    arm_caps = {
        "sevo": sevo_cases,
        "sevo_aline": 1000,
        "tiva": tiva_cases if tiva_cases > 0 else len(tiva_sel),
        "tiva_fentanyl": tiva_fentanyl_cases if tiva_fentanyl_cases > 0 else len(tiva_fent_sel),
        "etomidate": 1000,
    }
    arm_counts: Counter[str] = Counter()

    for arm, row, rel_meds, first_pressor in all_cands:
        if arm == "sevo" and arm_counts["sevo"] >= arm_caps["sevo"]:
            if want_sevo_aline and row["log_id"] in aline_ids and arm_counts["sevo_aline"] < arm_caps["sevo_aline"]:
                arm = "sevo_aline"
            else:
                continue
        elif arm_counts[arm] >= arm_caps[arm]:
            continue
        lid = row["log_id"]
        t_ind = row["t_induction"]
        bp_t, bp_map, bp_sbp, is_aline = _extract_bp_series(bp_rows.get(lid, []), t_ind)
        if arm == "sevo_aline" and not is_aline:
            continue

        sev_t, sev_in, max_other, max_n2o = _extract_gas_series(gas_rows.get(lid, []), t_ind)
        if max_other >= 0.2 or max_n2o >= 5.0:
            exclusions["isoflurane, desflurane, or nitrous oxide exposure"] += 1
            continue
        if arm in _TIVA_ARMS and len(sev_in) and float(sev_in.max()) >= 0.2:
            exclusions["volatile exposure in TIVA candidate"] += 1
            continue
        if arm in ("sevo", "sevo_aline") and (len(sev_in) < 3 or float(sev_in.max()) < 0.4):
            exclusions["no inspired sevoflurane recorded"] += 1
            continue

        et_t, et_obs = _extract_et_sevo_series(gas_rows.get(lid, []), t_ind)
        hr_t, hr_v = _extract_hr_series(hr_rows.get(lid, []), t_ind)
        pre_bp = (bp_t >= -900.0) & (bp_t < 0.0) & (bp_map >= 50.0) & (bp_map <= 150.0)
        pre_hr = (hr_t >= -300.0) & (hr_t < 0.0) & (hr_v >= 40.0) & (hr_v <= 140.0)
        if not pre_bp.any():
            exclusions["no pre-induction MAP within 15 min"] += 1
            continue
        if pre_hr.sum() < 1:
            exclusions["no pre-induction HR within 5 min"] += 1
            continue
        baseline_map = float(bp_map[pre_bp][-1])
        t_pre_bp_s = float(bp_t[pre_bp][-1])
        baseline_hr = float(np.median(hr_v[pre_hr]))

        t_intub_s = _sec_from(row["t_intubation"], t_ind)
        t_ready_s = _sec_from(row["t_ready"], t_ind) if row["t_ready"] is not None else 600.0
        t_eval_end = min(600.0, max(120.0, t_ready_s))
        vent = (
            extract_vent_series(extra_rows.get(lid, []), o2_rows.get(lid, []), t_ind, t_min_s=-300.0, t_max_s=900.0)
            if load_vent
            else None
        )

        tasks.append(
            {
                "row": row,
                "arm": arm,
                "meds": rel_meds,
                "bp_t": bp_t.tolist(),
                "bp_map": bp_map.tolist(),
                "bp_sbp": bp_sbp.tolist(),
                "is_aline": is_aline,
                "is_ob": is_ob_procedure(row.get("procedure_name")),
                "has_gas_track": len(sev_t) > 0,
                "hr_t": hr_t.tolist(),
                "hr_v": hr_v.tolist(),
                "sev_t": sev_t.tolist(),
                "sev_in": sev_in.tolist(),
                "interpolate_sevo": interpolate_sevo,
                "et_t": et_t.tolist(),
                "et_obs": et_obs.tolist(),
                "vent": vent,
                "t_intub_s": t_intub_s,
                "t_ready_s": t_ready_s,
                "t_pre_bp_s": t_pre_bp_s,
                "t_eval_end": t_eval_end,
                "first_pressor_s": first_pressor,
                "baseline_map": baseline_map,
                "baseline_hr": baseline_hr,
            }
        )
        arm_counts[arm] += 1

    return tasks, len(eligible), len(sevo_all_eligible), exclusions


def _task_evaluable_without_sim(payload: dict[str, Any]) -> tuple[bool, str | None, int]:
    """Validate dosing caps and eval-window BP coverage without instantiating AnaSim."""
    row = payload["row"]
    t_eval_end = float(payload["t_eval_end"])
    if parse_induction_meds(payload["meds"], float(row["weight_kg"]), t_eval_end) is None:
        return False, "dosing outlier cap exceeded", 0
    bp_t = np.asarray(payload["bp_t"], dtype=float)
    eval_mask = (bp_t >= 60.0) & (bp_t <= t_eval_end)
    if payload["first_pressor_s"] is not None:
        eval_mask &= bp_t <= float(payload["first_pressor_s"])
    n_bp = int(eval_mask.sum())
    if n_bp < 1:
        return False, "no post-induction eval BP before Anesthesia Ready/first pressor", 0
    return True, None, n_bp


def format_dry_run_summary(
    tasks: list[dict[str, Any]],
    n_eligible: int,
    n_sevo_eligible: int,
    exclusions: Counter[str],
    arms: Collection[str],
) -> tuple[str, dict[str, int]]:
    """Format MOVER cohort screening, demographics, dosing, and monitoring summary (no simulation)."""
    lines = [
        "=== MOVER External Induction Validation — DRY RUN (NO SIMULATION EXECUTED) ===",
        f"Selected arms: {list(arms)} | Screened unique-MRN GA with Induction+Intubation: {n_eligible} "
        f"(Sevo pool: {n_sevo_eligible})",
        f"Pre-eval screening exclusions: {dict(sorted(exclusions.items()))}",
        "",
    ]
    eval_counts: dict[str, int] = {}
    post_excl: Counter[str] = Counter()

    for arm in arms:
        raw_sub = [t for t in tasks if t["arm"] == arm]
        evaluable: list[tuple[dict[str, Any], int]] = []
        for t in raw_sub:
            ok, reason, n_bp = _task_evaluable_without_sim(t)
            if ok:
                evaluable.append((t, n_bp))
            elif reason:
                post_excl[f"{arm}: {reason}"] += 1
        eval_counts[arm] = len(evaluable)
        lines.append(f"Arm `{arm}`: {len(evaluable)} evaluable (from {len(raw_sub)} pre-eval payloads)")
        if not evaluable:
            continue
        sub = [t for t, _ in evaluable]
        n_bps = [n_bp for _, n_bp in evaluable]
        ages = [float(t["row"]["age"]) for t in sub]
        bmis = [float(t["row"]["bmi"]) for t in sub]
        wts = [float(t["row"]["weight_kg"]) for t in sub]
        sexes = Counter(str(t["row"]["sex"]) for t in sub)
        asas = Counter(int(t["row"]["asa"]) for t in sub)
        n_htn = sum(1 for t in sub if t["row"]["htn"])
        n_aline = sum(1 for t in sub if t["is_aline"])
        n_free = sum(1 for t in sub if t["first_pressor_s"] is None)
        n_ob = sum(1 for t in sub if t.get("is_ob"))
        n_gas = sum(1 for t in sub if t.get("has_gas_track"))
        n_vent = sum(1 for t in sub if t.get("vent") and t["vent"].get("t_s"))
        fent_doses = [
            sum(m["val"] for m in t["meds"] if m["drug"] == "fentanyl" and m["kind"] == "bolus" and -900.0 <= m["t_s"] <= t["t_eval_end"])
            for t in sub
        ]
        fent_pos = [v for v in fent_doses if v > 0]
        prop_bol = [
            sum(m["val"] for m in t["meds"] if m["drug"] == "propofol" and m["kind"] == "bolus" and -120.0 <= m["t_s"] <= 120.0)
            for t in sub
        ]
        prop_bol_pos = [v for v in prop_bol if v > 0]
        prop_rates = [
            m["val"]
            for t in sub
            for m in t["meds"]
            if m["drug"] == "propofol" and m["kind"] == "infusion" and m["val"] > 0 and m["unit"] == "mcg/kg/min" and -120.0 <= m["t_s"] <= t["t_eval_end"]
        ]
        lines.extend(
            [
                f"  Age: {fmt_med_iqr(median_iqr(ages), 1, ' y')} | Weight: {fmt_med_iqr(median_iqr(wts), 1, ' kg')} | BMI: {fmt_med_iqr(median_iqr(bmis), 1, ' kg/m²')}",
                f"  Sex: {dict(sexes)} | ASA: {dict(sorted(asas.items()))} | HTN={n_htn} | A-line={n_aline} | Pressor-free={n_free}",
                f"  OB/uterine (D&E/D&C)={n_ob} (Non-OB={len(sub) - n_ob}) | Gas track recorded={n_gas}/{len(sub)} | Vent Extra={n_vent}/{len(sub)}",
                f"  Baseline MAP: {fmt_med_iqr(median_iqr([t['baseline_map'] for t in sub]), 1, ' mmHg')} | "
                f"HR: {fmt_med_iqr(median_iqr([t['baseline_hr'] for t in sub]), 1, ' bpm')} | "
                f"Eval BP readings/case: {fmt_med_iqr(median_iqr(n_bps), 0)}",
                f"  t_intub: {fmt_med_iqr(median_iqr([t['t_intub_s'] for t in sub]), 0, ' s')} | "
                f"t_eval_end: {fmt_med_iqr(median_iqr([t['t_eval_end'] for t in sub]), 0, ' s')}",
                f"  Dosing: propofol bolus n={len(prop_bol_pos)} ({fmt_med_iqr(median_iqr(prop_bol_pos), 0, ' mg')}), "
                f"fentanyl n={len(fent_pos)} ({fmt_med_iqr(median_iqr(fent_pos), 0, ' mcg')})"
                + (f", propofol inf rates ({fmt_med_iqr(median_iqr(prop_rates), 0, ' mcg/kg/min')})" if prop_rates else ""),
            ]
        )
    if post_excl:
        lines.append(f"\nEval-window / dosing-cap exclusions: {dict(sorted(post_excl.items()))}")
    lines.append("\nDry-run complete: zero AnaSim simulations were run.")
    return "\n".join(lines), eval_counts


def run(
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    output_dir: Path = RESULTS_DIR,
    sevo_cases: int = 600,
    tiva_cases: int = 300,
    tiva_fentanyl_cases: int = 0,
    arms: Collection[str] | None = None,
    exclude_ob: bool = False,
    workers: int = DEFAULT_WORKERS,
    seed: int = 42,
    stem: str | None = None,
    dry_run: bool = False,
    interpolate_sevo: bool = False,
) -> dict[str, Any]:
    selected_arms = tuple(arms) if arms is not None else DEFAULT_ARMS
    tasks, n_eligible, n_sevo_eligible, exclusions = collect_induction_tasks(
        mover_dir=mover_dir,
        cache_dir=cache_dir,
        sevo_cases=sevo_cases,
        tiva_cases=tiva_cases,
        tiva_fentanyl_cases=tiva_fentanyl_cases,
        seed=seed,
        include_sevo_aline="sevo_aline" in selected_arms,
        arms=selected_arms,
        exclude_ob=exclude_ob,
        interpolate_sevo=interpolate_sevo,
    )
    if dry_run:
        summary_text, eval_counts = format_dry_run_summary(
            tasks, n_eligible, n_sevo_eligible, exclusions, selected_arms
        )
        print(summary_text)
        return {
            "dry_run": True,
            "arms": list(selected_arms),
            "counts": eval_counts,
            "exclusions": dict(exclusions),
        }

    results: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_simulate_case, tasks, chunksize=4):
                if res is not None:
                    results.append(res)
    else:
        for t in tasks:
            res = _simulate_case(t)
            if res is not None:
                results.append(res)

    sevo_main = [r for r in results if r["arm"] == "sevo"]
    sevo_aline_map = {r["log_id"]: r for r in sevo_main if r["is_aline"]}
    for r in results:
        if r["arm"] == "sevo_aline" and r["is_aline"]:
            sevo_aline_map.setdefault(r["log_id"], r)
    sevo_aline_all = list(sevo_aline_map.values())
    tiva_res = [r for r in results if r["arm"] == "tiva"]
    tiva_fent_res = [r for r in results if r["arm"] == "tiva_fentanyl"]
    etom_res = [r for r in results if r["arm"] == "etomidate"]

    n_sevo_free = sum(1 for r in sevo_main if r["pressor_free"])
    n_sevo_treated = len(sevo_main) - n_sevo_free
    eval_bits: list[str] = []
    if "sevo" in selected_arms:
        eval_bits.append(f"Sevoflurane random cohort {len(sevo_main)} ({n_sevo_free} pressor-free, {n_sevo_treated} pressor-censored)")
    if "sevo_aline" in selected_arms:
        eval_bits.append(f"Sevoflurane all pre-induction A-line {len(sevo_aline_all)}")
    if "tiva" in selected_arms:
        eval_bits.append(f"TIVA {len(tiva_res)}")
    if "tiva_fentanyl" in selected_arms:
        eval_bits.append(f"Propofol-Fentanyl TIVA {len(tiva_fent_res)}")
    if "etomidate" in selected_arms:
        eval_bits.append(f"Etomidate {len(etom_res)}")

    lines = [
        "# MOVER external validation: induction hemodynamics",
        "",
        f"Generated {utc_date()}. Frozen AnaSim parameters (no refitting on MOVER).",
        "",
        "## Methods",
        "",
        "Replays unique-patient adult General Anesthesia encounters (age 18-85, weight 50-200 kg,",
        "height 150-200 cm, BMI 18-60 kg/m², no CPB, OLV, LMA, ketamine, dexmedetomidine, isoflurane,",
        "desflurane, or N₂O) using exact MAR bolus/infusion timestamps (including pre-op midazolam),",
        "recorded `Induction` and `Intubation` events,",
        (
            "retrospective linear interpolation between consecutive 1-minute `SEV In` samples,"
            if interpolate_sevo else "causal zero-order held 1-minute `SEV In`,"
        ),
        "PIP-gated pre-intubation manual mask ventilation (`PIP Observed >= 8 cmH2O`) and causal",
        "post-intubation ventilator settings (`VT`, `RR`, `Set PEEP`, `O2`/`Air` FGF from `Extra`),",
        "pre-op hemoglobin and Cockcroft-Gault CrCl, and 1-minute arterial line or NIBP MAP, ECG HR,",
        "and `ETCO2`. Primary Propofol + Sevoflurane sampling draws uniformly from all eligible cases",
        "without conditioning on future pressor use, evaluating readings from `+1` to `+10 min`",
        "post-induction up to `Anesthesia Ready` and through the first vasoactive drug timestamp (`<=`),",
        "alongside VitalDB's stop rule (`MAP < 65`, `SBP < 90`, or `HR < 45`). All remaining eligible",
        "Sevoflurane encounters with pre-induction invasive arterial lines are evaluated in a dedicated",
        "A-line section.",
        "",
        f"Screened unique-MRN GA encounters with Induction + Intubation: {n_eligible} "
        f"(eligible Sevoflurane pool: {n_sevo_eligible}). "
        f"Evaluated: {', '.join(eval_bits)}.",
        "",
    ]
    arm_specs: list[tuple[str, str, list[dict[str, Any]]]] = [
        ("sevo", "Propofol + Sevoflurane induction (unbiased cohort, censored at first pressor)", sevo_main),
        ("sevo_aline", "Propofol + Sevoflurane induction (all eligible pre-induction A-line cases)", sevo_aline_all),
        ("tiva", "TIVA (Propofol + Remifentanil infusion) induction", tiva_res),
        ("tiva_fentanyl", "TIVA (Propofol infusion + Fentanyl bolus, no Remifentanil) induction", tiva_fent_res),
        ("etomidate", "Etomidate bolus induction (ASA 1-4)", etom_res),
    ]
    active_groups = [(name, sub) for name, _, sub in arm_specs if name in selected_arms]
    for name, title, sub in arm_specs:
        if name in selected_arms:
            lines.extend(_arm_summary_lines(title, sub))

    lines.extend(["## Exclusions during candidate screening", ""])
    for reason, cnt in sorted(exclusions.items()):
        lines.append(f"- {reason}: {cnt}")
    lines.extend(["", SOURCE])

    summary_payload = {
        "generated": utc_date(),
        "sevo_input": "interpolated" if interpolate_sevo else "held",
        "counts": {name: len(sub) for name, sub in active_groups},
        "arms": {
            name: {
                "n": len(sub),
                "n_pressor_free": sum(1 for r in sub if r["pressor_free"]),
                "n_pressor_treated": sum(1 for r in sub if not r["pressor_free"]),
                "map_err_all": mean_ci([r["mean_map_err"] for r in sub]),
                "map_err_stopped": mean_ci([r["mean_map_err_stopped"] for r in sub]),
                "telem_map_err_all": mean_ci([r["telem_map_err"] for r in sub]),
                "telem_map_err_stopped": mean_ci([r["telem_map_err_stopped"] for r in sub]),
                "hr_err": mean_ci([r["mean_hr_err"] for r in sub if np.isfinite(r["mean_hr_err"])]),
                "etco2_err": mean_ci([r["mean_etco2_err"] for r in sub if np.isfinite(r.get("mean_etco2_err", float("nan")))]),
                "etco2_mae": mean_ci([r["etco2_mae"] for r in sub if np.isfinite(r.get("etco2_mae", float("nan")))]),
                **{
                    f"etsevo_{metric}_{window}": mean_ci([r[f"etsevo_{metric}_{window}"] for r in sub])
                    for window in ("all", "1_4", "5_10")
                    for metric in ("err", "mae")
                },
                "n_pre_intub_bag": sum(1 for r in sub if r.get("has_pre_intub_bag")),
                "window_err": {
                    k: mean_ci([r["window_err"][k] for r in sub if k in r["window_err"]])
                    for k in ("1-2 min", "2-5 min", "5-10 min", "post-intubation peak")
                    if any(k in r["window_err"] for r in sub)
                },
                "window_err_stopped": {
                    k: mean_ci([r["window_err_stopped"][k] for r in sub if k in r.get("window_err_stopped", {})])
                    for k in ("1-2 min", "2-5 min", "5-10 min")
                    if any(k in r.get("window_err_stopped", {}) for r in sub)
                },
            }
            for name, sub in active_groups
            if sub
        },
        "exclusions": dict(exclusions),
    }
    out_stem = stem or ("mover_tiva_fentanyl" if selected_arms == ("tiva_fentanyl",) else "mover_induction")
    if interpolate_sevo and not stem:
        out_stem += "_interpolated"
    write_results(out_stem, lines, summary_payload, output_dir=output_dir)
    return summary_payload


def _parse_arms_arg(raw: str | None, include_tiva_fentanyl: bool) -> tuple[str, ...]:
    if raw is None:
        return ALL_ARMS if include_tiva_fentanyl else DEFAULT_ARMS
    cleaned = raw.strip().lower()
    if cleaned == "all":
        return ALL_ARMS
    parsed = tuple(tok.strip() for tok in cleaned.split(",") if tok.strip())
    unknown = set(parsed) - set(ALL_ARMS)
    if unknown:
        raise ValueError(f"Unsupported --arms value(s): {sorted(unknown)}; choose from {ALL_ARMS} or 'all'")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="MOVER external induction hemodynamics validation.")
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--sevo-cases", type=int, default=600)
    parser.add_argument("--tiva-cases", type=int, default=300)
    parser.add_argument("--tiva-fentanyl-cases", type=int, default=0, help="Cap for propofol-fentanyl TIVA arm (0 = all eligible).")
    parser.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Comma-separated arms from sevo,sevo_aline,tiva,tiva_fentanyl,etomidate (or 'all'). Default runs sevo, sevo_aline, tiva, and etomidate.",
    )
    parser.add_argument(
        "--include-tiva-fentanyl",
        action="store_true",
        help="Include the non-remifentanil propofol-fentanyl TIVA arm alongside the default 4 arms.",
    )
    parser.add_argument(
        "--exclude-ob",
        action="store_true",
        help="Exclude OB/uterine evacuation procedures (D&E, D&C) from the propofol-fentanyl TIVA arm.",
    )
    parser.add_argument(
        "--interpolate-sevo", action="store_true",
        help="Retrospective sensitivity analysis using linear interpolation of adjacent inspired sevoflurane samples.",
    )
    parser.add_argument("--stem", type=str, default=None, help="Output report filename stem (without extension).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run cohort selection and input parsing only; print summary without executing any AnaSim simulations.",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    arms = _parse_arms_arg(args.arms, args.include_tiva_fentanyl)
    out = run(
        mover_dir=args.mover_dir,
        cache_dir=args.cache,
        output_dir=args.output,
        sevo_cases=args.sevo_cases,
        tiva_cases=args.tiva_cases,
        tiva_fentanyl_cases=args.tiva_fentanyl_cases,
        arms=arms,
        exclude_ob=args.exclude_ob,
        workers=args.workers,
        seed=args.seed,
        stem=args.stem,
        dry_run=args.dry_run,
        interpolate_sevo=args.interpolate_sevo,
    )
    if not args.dry_run:
        print(f"Wrote induction report for {out['sevo_input']} sevoflurane inputs: counts={out['counts']}")


if __name__ == "__main__":
    main()
