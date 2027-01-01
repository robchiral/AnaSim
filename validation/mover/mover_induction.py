"""External MOVER validation of induction hemodynamics (Sevoflurane, TIVA, and Etomidate).

Replays frozen AnaSim parameters (no refitting) across unique-patient UCI Health EPIC
encounters with exact MAR bolus/infusion timestamps, Induction/Intubation events, and
1-minute arterial or cuff blood pressure and heart rate tracks.
"""

from __future__ import annotations

import argparse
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
ALL_ARMS: tuple[str, ...] = DEFAULT_ARMS
_TIVA_ARMS = frozenset({"tiva"})
_SEVO_NAMES = ("SEV In", "SEV ET", "ISO In", "DES In", "ETN2O", "FIN20 (%)")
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
    *,
    pre_cutoff_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return `(t_s, map_mmhg, sbp_mmhg, is_aline)` sorted by time relative to `t_ind`.

    Conflicting same-timestamp measurements are resolved deterministically by taking
    the median within source priority (direct MAP preferred over SBP/DBP-derived MAP;
    arterial preferred over NIBP when both baseline and post-induction samples exist).
    """
    aline_map_direct: dict[float, list[float]] = {}
    aline_map_derived: dict[float, list[float]] = {}
    aline_sbp_vals: dict[float, list[float]] = {}
    nibp_map_direct: dict[float, list[float]] = {}
    nibp_map_derived: dict[float, list[float]] = {}
    nibp_sbp_vals: dict[float, list[float]] = {}
    flat_art = nonpulsatile_arterial_times(rows)

    for ts, name, val in rows:
        t_s = _sec_from(ts, t_ind)
        if not (-1200.0 <= t_s <= 1200.0):
            continue
        is_art = "ART" in name or "A-line" in name
        if is_art and ts in flat_art:
            continue
        target_direct = aline_map_direct if is_art else nibp_map_direct
        target_derived = aline_map_derived if is_art else nibp_map_derived
        target_sbp = aline_sbp_vals if is_art else nibp_sbp_vals
        if "MAP" in name:
            try:
                v = float(val)
            except ValueError:
                continue
            if 30.0 <= v <= 180.0:
                target_direct.setdefault(t_s, []).append(v)
        else:
            pair = parse_bp_pair(val)
            if pair is None:
                continue
            sbp, dbp = pair
            target_sbp.setdefault(t_s, []).append(sbp)
            target_derived.setdefault(t_s, []).append((sbp + 2.0 * dbp) / 3.0)

    def _collapse_map(
        direct: dict[float, list[float]],
        derived: dict[float, list[float]],
    ) -> dict[float, float]:
        out: dict[float, float] = {}
        for t_s in set(direct) | set(derived):
            vals = direct.get(t_s) or derived[t_s]
            out[t_s] = float(np.median(vals))
        return out

    aline_map = _collapse_map(aline_map_direct, aline_map_derived)
    nibp_map = _collapse_map(nibp_map_direct, nibp_map_derived)

    # Prefer arterial line only if it has BOTH pre-induction baseline AND post-induction samples.
    art_pre = [t for t in aline_map if -900.0 <= t < pre_cutoff_s]
    art_post = [t for t in aline_map if 60.0 <= t <= 600.0]
    use_art = len(art_pre) >= 1 and len(art_post) >= 3
    chosen_map = aline_map if use_art else nibp_map
    chosen_sbp_lists = aline_sbp_vals if use_art else nibp_sbp_vals
    times = np.array(sorted(chosen_map), dtype=float)
    maps = np.array([chosen_map[t] for t in times], dtype=float)
    sbps = np.array(
        [float(np.median(chosen_sbp_lists[t])) if t in chosen_sbp_lists else np.nan for t in times],
        dtype=float,
    )
    return times, maps, sbps, use_art


def _extract_hr_series(
    rows: list[tuple[datetime, str, str]],
    t_ind: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(t_s, hr_bpm)` resolving conflicts via median (`Heart Rate` preferred over `Pulse`)."""
    hr_primary: dict[float, list[float]] = {}
    hr_pulse: dict[float, list[float]] = {}
    for ts, name, val in rows:
        t_s = _sec_from(ts, t_ind)
        if not (-900.0 <= t_s <= 1200.0):
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if 30.0 <= v <= 180.0:
            if name == "Heart Rate":
                hr_primary.setdefault(t_s, []).append(v)
            else:
                hr_pulse.setdefault(t_s, []).append(v)
    all_times = sorted(set(hr_primary) | set(hr_pulse))
    times = np.array(all_times, dtype=float)
    vals = np.array(
        [float(np.median(hr_primary[t] if t in hr_primary else hr_pulse[t])) for t in all_times],
        dtype=float,
    )
    return times, vals


def _extract_gas_series(
    rows: list[tuple[datetime, str, str]],
    t_ind: datetime,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return `(t_s, sev_in_pct, max_other_vol_pct, max_n2o_pct)` over `[-300, +900] s`.

    Conflicting same-timestamp `SEV In` values are resolved deterministically by median.
    """
    sev_in_vals: dict[float, list[float]] = {}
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
            sev_in_vals.setdefault(t_s, []).append(v)
        elif name in ("ISO In", "DES In") and v <= 20.0:
            max_other = max(max_other, v)
        elif name in ("ETN2O", "FIN20 (%)") and v <= 100.0:
            max_n2o = max(max_n2o, v)
    times = np.array(sorted(sev_in_vals), dtype=float)
    vals = np.array([float(np.median(sev_in_vals[t])) for t in times], dtype=float)
    return times, vals, max_other, max_n2o


def _extract_et_sevo_series(
    rows: list[tuple[datetime, str, str]],
    t_ind: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(t_s, sev_et_pct)` sorted by time relative to `t_ind` over `[-300, +900] s`.

    Conflicting same-timestamp `SEV ET` values are resolved deterministically by median.
    """
    sev_et_vals: dict[float, list[float]] = {}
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
            sev_et_vals.setdefault(t_s, []).append(v)
    times = np.array(sorted(sev_et_vals), dtype=float)
    vals = np.array([float(np.median(sev_et_vals[t])) for t in times], dtype=float)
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
    "remifentanil": 500.0,
    "midazolam": 15.0,
    "etomidate": 60.0,
    "rocuronium": 250.0,
    "succinylcholine": 300.0,
    "lidocaine": 300.0,
    "hydromorphone": 5.0,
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
    et_metrics = {}
    for suffix, errors in (
        ("all", et_errors),
        ("1_4", et_errors[et_times < 270.0]),
        ("5_10", et_errors[et_times >= 270.0]),
    ):
        et_metrics[f"etsevo_err_{suffix}"] = float(errors.mean()) if errors.size else float("nan")
        et_metrics[f"etsevo_mae_{suffix}"] = float(np.abs(errors).mean()) if errors.size else float("nan")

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
        "has_gas_track": bool(payload.get("has_gas_track", len(sev_t) > 0)),
        "baseline_map": baseline_map,
        "baseline_hr": baseline_hr,
        "t_intub_s": t_intub_s,
        "n_bp": len(err_map),
        "mean_map_err": float(err_map.mean()),
        "mean_map_err_stopped": float(err_map_stopped.mean()),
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


def _arm_summary_lines(title: str, results: list[dict[str, Any]], *, seed: int = 0) -> list[str]:
    if not results:
        return [f"## {title}", "", "No eligible cases retained.", ""]
    lines = [
        f"## {title} (n={len(results)})",
        "",
        "| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |",
        "|---|---:|---|---|---|",
    ]

    def add_row(label: str, sub: list[dict[str, Any]]) -> None:
        if len(sub) < 3:
            return
        m_all = fmt_mean_ci(mean_ci([r["mean_map_err"] for r in sub], seed=seed))
        m_stp = fmt_mean_ci(mean_ci([r["mean_map_err_stopped"] for r in sub], seed=seed))
        h_err = fmt_mean_ci(mean_ci([r["mean_hr_err"] for r in sub if np.isfinite(r["mean_hr_err"])], seed=seed))
        lines.append(f"| {label} | {len(sub)} | {m_all} | {m_stp} | {h_err} |")

    add_row("All", results)
    add_row("No vasoactive drug (<=11 min)", [r for r in results if r["pressor_free"]])
    add_row("Vasoactive-treated (censored <= first vasoactive drug)", [r for r in results if not r["pressor_free"]])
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
    add_row("Arterial catheter", [r for r in results if r["is_aline"]])
    add_row("Oscillometric cuff", [r for r in results if not r["is_aline"]])

    co2_vals = [r["mean_etco2_err"] for r in results if np.isfinite(r.get("mean_etco2_err", float("nan")))]
    co2_maes = [r["etco2_mae"] for r in results if np.isfinite(r.get("etco2_mae", float("nan")))]
    if len(co2_vals) >= 3:
        n_bag = sum(1 for r in results if r.get("has_pre_intub_bag"))
        lines.extend(
            [
                "",
                f"Post-intubation EtCO2 (n={len(co2_vals)}): bias {fmt_mean_ci(mean_ci(co2_vals, seed=seed))} mmHg, "
                f"MAE {fmt_mean_ci(mean_ci(co2_maes, seed=seed))} mmHg. Pre-intubation bag-mask ventilation recorded: "
                f"{n_bag}/{len(results)} ({100.0 * n_bag / len(results):.1f}%).",
            ]
        )

    for suffix, label in (("all", "1-10"), ("1_4", "1-4"), ("5_10", "5-10")):
        errors = [r[f"etsevo_err_{suffix}"] for r in results if np.isfinite(r[f"etsevo_err_{suffix}"])]
        maes = [r[f"etsevo_mae_{suffix}"] for r in results if np.isfinite(r[f"etsevo_mae_{suffix}"])]
        if len(errors) >= 3:
            lines.append(
                f"Same-case induction EtSevo ({label} min, n={len(errors)}): "
                f"bias {fmt_mean_ci(mean_ci(errors, seed=seed), digits=2)} vol%, "
                f"MAE {fmt_mean_ci(mean_ci(maes, seed=seed), digits=2)} vol%."
            )

    lines.extend(
        [
            "",
            "Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):",
            "",
            "| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |",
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
        err_s = fmt_mean_ci(mean_ci(errs, seed=seed)) if errs else "-"
        err_stp_s = fmt_mean_ci(mean_ci(errs_s, seed=seed)) if errs_s else "-"
        lines.append(f"| {key} | {len(pairs)} | {rec_s} | {mod_s} | {err_s} | {err_stp_s} |")
    lines.append("")
    return lines


def _active_infusion_drugs_before(rel_meds: list[dict[str, Any]], cutoff_s: float) -> set[str]:
    """Return drugs with a positive charted infusion rate before `cutoff_s` that was not stopped/paused."""
    last_rate: dict[str, tuple[float, float]] = {}
    for m in rel_meds:
        if m["kind"] != "infusion":
            continue
        t_s = float(m["t_s"])
        if t_s >= cutoff_s:
            continue
        drug = str(m["drug"])
        prev = last_rate.get(drug)
        if prev is None or t_s >= prev[0]:
            last_rate[drug] = (t_s, float(m["val"]))
    return {drug for drug, (_, val) in last_rate.items() if val > 0.0}


def collect_induction_tasks(
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    sevo_cases: int = 600,
    tiva_cases: int = 300,
    seed: int = 42,
    include_sevo_aline: bool = True,
    arms: Collection[str] | None = None,
    load_vent: bool = True,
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
    etom_cands: list[tuple[dict[str, Any], list[dict[str, Any]], float | None]] = []

    for idx in order:
        row = eligible[int(idx)]
        t_ind = row["t_induction"]
        raw_meds = meds_by_log.get(row["log_id"], [])
        rel_meds = [{**m, "t_s": _sec_from(m["ts"], t_ind)} for m in raw_meds]
        win_meds = [m for m in rel_meds if -900.0 <= m["t_s"] <= 660.0]
        pre_active_inf = _active_infusion_drugs_before(rel_meds, -900.0)

        if any(m["drug"] in _EXCLUDED_NON_VASO for m in win_meds) or bool(pre_active_inf & _EXCLUDED_NON_VASO):
            exclusions["ketamine or dexmedetomidine during induction"] += 1
            continue

        # Check earliest vasoactive drug in [-15 min, +11 min] plus any infusion still active from < -15 min.
        pressor_times = [
            m["t_s"]
            for m in win_meds
            if m["drug"] in VASOACTIVE_DRUGS and (m["kind"] == "bolus" or m["val"] > 0)
        ]
        if bool(pre_active_inf & VASOACTIVE_DRUGS) or any(t < 60.0 for t in pressor_times):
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
        wt = float(row["weight_kg"])

        if etom_bolus > 0 and prop_bolus == 0 and 0.1 * wt <= etom_bolus <= 0.6 * wt and not has_prop_inf:
            etom_cands.append((row, rel_meds, first_pressor))
        elif row["asa"] <= 3 and has_prop_inf and has_remi_inf:
            tiva_cands.append((row, rel_meds, first_pressor))
        elif (
            row["asa"] <= 3
            and 0.5 * wt <= prop_bolus <= 4.0 * wt
            and not has_prop_inf
            and not has_remi_inf
            and not ((pre_active_inf | _active_infusion_drugs_before(rel_meds, -120.0)) & {"propofol", "remifentanil"})
        ):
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
    etom_sel = etom_cands if "etomidate" in want_arms else []
    all_cands: list[tuple[str, dict[str, Any], list[dict[str, Any]], float | None]] = (
        [("sevo", r, m, p) for r, m, p in sevo_cands]
        + [("sevo_aline", r, m, p) for r, m, p in sevo_aline_extra]
        + [("tiva", r, m, p) for r, m, p in tiva_sel]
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
        ind_drug_times = [
            float(m["t_s"])
            for m in rel_meds
            if m["t_s"] >= -900.0
            and (
                (m["kind"] == "bolus" and m["drug"] in ("propofol", "etomidate") and float(m["val"]) > 0.0)
                or (m["kind"] == "infusion" and m["drug"] in ("propofol", "remifentanil") and float(m["val"]) > 0.0)
            )
        ]
        t_pre_cutoff = min(0.0, min(ind_drug_times)) if ind_drug_times else 0.0
        bp_t, bp_map, bp_sbp, is_aline = _extract_bp_series(
            bp_rows.get(lid, []), t_ind, pre_cutoff_s=t_pre_cutoff,
        )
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
        pre_bp = (bp_t >= -900.0) & (bp_t < t_pre_cutoff) & (bp_map >= 50.0) & (bp_map <= 150.0)
        pre_hr = (hr_t >= t_pre_cutoff - 300.0) & (hr_t < t_pre_cutoff) & (hr_v >= 40.0) & (hr_v <= 140.0)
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
                "has_gas_track": len(sev_t) > 0,
                "hr_t": hr_t.tolist(),
                "hr_v": hr_v.tolist(),
                "sev_t": sev_t.tolist(),
                "sev_in": sev_in.tolist(),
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
                f"  Gas track recorded={n_gas}/{len(sub)} | Vent Extra={n_vent}/{len(sub)}",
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
    arms: Collection[str] | None = None,
    workers: int = DEFAULT_WORKERS,
    seed: int = 42,
    stem: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    selected_arms = tuple(arms) if arms is not None else DEFAULT_ARMS
    tasks, n_eligible, n_sevo_eligible, exclusions = collect_induction_tasks(
        mover_dir=mover_dir,
        cache_dir=cache_dir,
        sevo_cases=sevo_cases,
        tiva_cases=tiva_cases,
        seed=seed,
        include_sevo_aline="sevo_aline" in selected_arms,
        arms=selected_arms,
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
    etom_res = [r for r in results if r["arm"] == "etomidate"]

    n_sevo_free = sum(1 for r in sevo_main if r["pressor_free"])
    n_sevo_treated = len(sevo_main) - n_sevo_free
    eval_bits: list[str] = []
    if "sevo" in selected_arms:
        eval_bits.append(f"Sevoflurane random cohort {len(sevo_main)} ({n_sevo_free} without vasoactive drugs, {n_sevo_treated} vasoactive-censored)")
    if "sevo_aline" in selected_arms:
        eval_bits.append(f"Sevoflurane all pre-induction arterial catheter {len(sevo_aline_all)}")
    if "tiva" in selected_arms:
        eval_bits.append(f"TIVA {len(tiva_res)}")
    if "etomidate" in selected_arms:
        eval_bits.append(f"Etomidate {len(etom_res)}")

    lines = [
        "# MOVER external evaluation: induction hemodynamics",
        "",
        f"Generated {utc_date()}. External evaluation with fixed AnaSim parameters, excluding CPB, OLV, LMA, ketamine, dexmedetomidine, isoflurane, desflurane, and N₂O. Uses exact MAR timestamps, recorded induction and intubation events, causal zero-order held 1-min `SEV In`, bag-mask ventilation when airway pressure (`>= 8 cmH₂O`) and exhaled flow indicate positive-pressure breaths (or flow alone after 60 s when PIP is absent), and causal ventilator and FGF settings. Scores `+1` to `+10 min` through `Anesthesia Ready` (bounded to 2-10 min; 10 min when missing) and first vasoactive drug, alongside the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.",
        "",
        f"Screened unique-MRN GA encounters with Induction + Intubation: {n_eligible} "
        f"(eligible Sevoflurane pool: {n_sevo_eligible}). "
        f"Evaluated: {', '.join(eval_bits)}.",
        "",
    ]
    arm_specs: list[tuple[str, str, list[dict[str, Any]]]] = [
        ("sevo", "Propofol + Sevoflurane induction (random cohort, censored at first vasoactive drug)", sevo_main),
        ("sevo_aline", "Propofol + Sevoflurane induction (all eligible pre-induction arterial catheter cases)", sevo_aline_all),
        ("tiva", "TIVA (Propofol + Remifentanil infusion) induction", tiva_res),
        ("etomidate", "Etomidate bolus induction (ASA 1-4)", etom_res),
    ]
    active_groups = [(name, sub) for name, _, sub in arm_specs if name in selected_arms]
    for name, title, sub in arm_specs:
        if name in selected_arms:
            lines.extend(_arm_summary_lines(title, sub, seed=seed))

    exc_text = "; ".join(f"{reason}: {cnt}" for reason, cnt in sorted(exclusions.items()))
    lines.extend([f"Exclusions: {exc_text}.", "", SOURCE])

    summary_payload = {
        "generated": utc_date(),
        "sevo_input": "held",
        "counts": {name: len(sub) for name, sub in active_groups},
        "arms": {
            name: {
                "n": len(sub),
                "n_pressor_free": sum(1 for r in sub if r["pressor_free"]),
                "n_pressor_treated": sum(1 for r in sub if not r["pressor_free"]),
                "map_err_all": mean_ci([r["mean_map_err"] for r in sub], seed=seed),
                "map_err_stopped": mean_ci([r["mean_map_err_stopped"] for r in sub], seed=seed),
                "hr_err": mean_ci([r["mean_hr_err"] for r in sub if np.isfinite(r["mean_hr_err"])], seed=seed),
                "etco2_err": mean_ci([r["mean_etco2_err"] for r in sub if np.isfinite(r.get("mean_etco2_err", float("nan")))], seed=seed),
                "etco2_mae": mean_ci([r["etco2_mae"] for r in sub if np.isfinite(r.get("etco2_mae", float("nan")))], seed=seed),
                **{
                    f"etsevo_{metric}_{window}": mean_ci([r[f"etsevo_{metric}_{window}"] for r in sub], seed=seed)
                    for window in ("all", "1_4", "5_10")
                    for metric in ("err", "mae")
                },
                "n_pre_intub_bag": sum(1 for r in sub if r.get("has_pre_intub_bag")),
                "window_err": {
                    k: mean_ci([r["window_err"][k] for r in sub if k in r["window_err"]], seed=seed)
                    for k in ("1-2 min", "2-5 min", "5-10 min", "post-intubation peak")
                    if any(k in r["window_err"] for r in sub)
                },
                "window_err_stopped": {
                    k: mean_ci([r["window_err_stopped"][k] for r in sub if k in r.get("window_err_stopped", {})], seed=seed)
                    for k in ("1-2 min", "2-5 min", "5-10 min")
                    if any(k in r.get("window_err_stopped", {}) for r in sub)
                },
            }
            for name, sub in active_groups
            if sub
        },
        "exclusions": dict(exclusions),
    }
    out_stem = stem or "mover_induction"
    write_results(out_stem, lines, summary_payload, output_dir=output_dir)
    return summary_payload


def _parse_arms_arg(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_ARMS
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
    parser.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Comma-separated arms from sevo,sevo_aline,tiva,etomidate (or 'all'). Default runs all four.",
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
    arms = _parse_arms_arg(args.arms)
    out = run(
        mover_dir=args.mover_dir,
        cache_dir=args.cache,
        output_dir=args.output,
        sevo_cases=args.sevo_cases,
        tiva_cases=args.tiva_cases,
        arms=arms,
        workers=args.workers,
        seed=args.seed,
        stem=args.stem,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"Wrote induction report for {out['sevo_input']} sevoflurane inputs: counts={out['counts']}")


if __name__ == "__main__":
    main()
