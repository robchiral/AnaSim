"""External MOVER validation of acute isolated vasopressor, beta-blocker, and reversal responses.

Uses 1-minute invasive arterial MAP (`MAP-ART A-line`) and 1-minute ECG HR during settled
maintenance anesthesia to evaluate isolated boluses of phenylephrine, ephedrine,
esmolol, labetalol, glycopyrrolate alone, and neostigmine + glycopyrrolate,
plus isolated norepinephrine infusion starts.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.pk_models import EphedrinePK
from validation.mover.mover_data import (
    CACHE_DIR,
    DEFAULT_MOVER_DIR,
    DEFAULT_WORKERS,
    RESULTS_DIR,
    SOURCE,
    VASOACTIVE_DRUGS,
    VENT_DISPLAY_NAMES,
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
    summarize_steady_vent,
    utc_date,
    write_results,
)
from validation.mover.mover_data import (
    sec_from as _sec_from,
)
from validation.vitaldb.vitaldb_replay import step_headless

_COMPETING_DRUGS = VASOACTIVE_DRUGS | frozenset(
    {"propofol", "etomidate", "ketamine", "neostigmine", "remifentanil", "fentanyl", "hydromorphone", "midazolam"}
)
# Screen ongoing infusions across all vasoactive drugs (including dopamine, dobutamine,
# milrinone, nicardipine, nitroglycerin, esmolol, etc., not only the 4 catecholamine/vasopressin pressors).
_INFUSION_VASOACTIVES = VASOACTIVE_DRUGS


def _normalize_norepi_rate_ug_min(val: float, unit: str | None, weight_kg: float | None) -> float | None:
    """Convert a norepinephrine infusion entry to mcg/min; return None if unit is unsupported."""
    u = (unit or "").strip().lower()
    if u in ("mcg/min", "ug/min"):
        return float(val)
    if u in ("mcg/kg/min", "ug/kg/min"):
        if weight_kg is None or not (weight_kg > 0.0):
            return None
        return float(val) * float(weight_kg)
    return None


class _PatientMedIndex:
    """Single-pass sorted medication index supporting O(log n) isolation and infusion queries."""

    def __init__(self, meds: list[dict[str, Any]], *, weight_kg: float | None = None) -> None:
        if len(meds) > 1 and any(meds[i]["ts"] > meds[i + 1]["ts"] for i in range(len(meds) - 1)):
            meds = sorted(meds, key=lambda m: (m["ts"], m["drug"]))
        self.meds = meds
        self.weight_kg = float(weight_kg) if weight_kg is not None else None
        self._t_ref: datetime | None = meds[0]["ts"] if meds else None
        self.comp_t: list[float] = []
        self.comp_items: list[tuple[datetime, str, str, float]] = []
        self.comp_bolus_t: list[float] = []
        self.comp_bolus_ts: list[datetime] = []
        self.pressor_inf_t: dict[str, list[float]] = {}
        self.pressor_inf_ts: dict[str, list[datetime]] = {}
        self.pressor_inf_vals: dict[str, list[float]] = {}
        self.pressor_inf_units: dict[str, list[str]] = {}
        self.propofol_inf_t: list[float] = []
        self.propofol_inf_ts: list[datetime] = []
        self.propofol_inf_vals: list[float] = []
        self.ephedrine_t: list[float] = []
        self.ephedrine_ts: list[datetime] = []
        self.ephedrine_vals: list[float] = []
        self.norepi_inf_first: dict[str, Any] | None = None
        self.neos: list[dict[str, Any]] = []
        self.glycos: list[dict[str, Any]] = []

        if self._t_ref is None:
            return
        t_ref = self._t_ref
        for m in meds:
            ts = m["ts"]
            t_s = _sec_from(ts, t_ref)
            drug = m["drug"]
            kind = m["kind"]
            val = float(m["val"])
            if drug in _COMPETING_DRUGS:
                if kind == "bolus":
                    self.comp_t.append(t_s)
                    self.comp_items.append((ts, drug, kind, val))
                    self.comp_bolus_t.append(t_s)
                    self.comp_bolus_ts.append(ts)
                elif val > 0.0:
                    self.comp_t.append(t_s)
                    self.comp_items.append((ts, drug, kind, val))
            if kind == "infusion":
                if drug in _INFUSION_VASOACTIVES:
                    self.pressor_inf_t.setdefault(drug, []).append(t_s)
                    self.pressor_inf_ts.setdefault(drug, []).append(ts)
                    self.pressor_inf_vals.setdefault(drug, []).append(val)
                    self.pressor_inf_units.setdefault(drug, []).append(str(m.get("unit") or ""))
                    if drug == "norepinephrine" and val > 0.0 and self.norepi_inf_first is None:
                        self.norepi_inf_first = m
                elif drug == "propofol":
                    self.propofol_inf_t.append(t_s)
                    self.propofol_inf_ts.append(ts)
                    self.propofol_inf_vals.append(val)
            elif kind == "bolus":
                if drug == "ephedrine":
                    self.ephedrine_t.append(t_s)
                    self.ephedrine_ts.append(ts)
                    self.ephedrine_vals.append(val)
                elif drug == "neostigmine":
                    self.neos.append(m)
                elif drug == "glycopyrrolate":
                    self.glycos.append(m)

    def _rel_s(self, ts: datetime) -> float:
        assert self._t_ref is not None
        return _sec_from(ts, self._t_ref)

    def has_active_pressor_infusion(self, t0: datetime, *, exclude_drug: str | None = None) -> bool:
        """Return True if any vasoactive infusion (other than exclude_drug) is ongoing at t0 or started within +8 min."""
        if self._t_ref is None or not self.pressor_inf_t:
            return False
        t0_s = self._rel_s(t0)
        for drug, t_list in self.pressor_inf_t.items():
            if exclude_drug is not None and drug == exclude_drug:
                continue
            ts_list = self.pressor_inf_ts[drug]
            vals = self.pressor_inf_vals[drug]
            # Exact boundary matching: dt_s <= -900.0 sets baseline rate; (-900.0, 480.0] checks active flow.
            i_lo = bisect.bisect_right(t_list, t0_s - 900.0 + 1e-9)
            while i_lo > 0 and _sec_from(ts_list[i_lo - 1], t0) > -900.0:
                i_lo -= 1
            if i_lo > 0 and vals[i_lo - 1] > 0.0:
                return True
            j = i_lo
            n = len(t_list)
            while j < n and _sec_from(ts_list[j], t0) <= 480.0:
                if vals[j] > 0.0:
                    return True
                j += 1
        return False

    def norepi_inf_is_constant_during_eval(
        self,
        t0: datetime,
        initial_rate_ug_min: float,
        *,
        weight_kg: float | None = None,
    ) -> bool:
        """Verify norepinephrine infusion keeps a constant normalized rate (mcg/min) over [t0, t0 + 480 s]."""
        if self._t_ref is None or "norepinephrine" not in self.pressor_inf_t:
            return False
        w_kg = self.weight_kg if weight_kg is None else float(weight_kg)
        t0_s = self._rel_s(t0)
        t_list = self.pressor_inf_t["norepinephrine"]
        ts_list = self.pressor_inf_ts["norepinephrine"]
        vals = self.pressor_inf_vals["norepinephrine"]
        units = self.pressor_inf_units["norepinephrine"]
        tol = 1e-4 * max(1.0, abs(initial_rate_ug_min))
        i = bisect.bisect_left(t_list, t0_s - 1e-9)
        while i < len(t_list) and _sec_from(ts_list[i], t0) <= 480.0:
            norm = _normalize_norepi_rate_ug_min(vals[i], units[i], w_kg)
            if norm is None or abs(norm - initial_rate_ug_min) > tol:
                return False
            i += 1
        return True

    def has_active_propofol_infusion(self, t0: datetime) -> bool:
        """Return whether a propofol infusion has a positive charted rate at or before t0."""
        if self._t_ref is None or not self.propofol_inf_t:
            return False
        t0_s = self._rel_s(t0)
        idx = bisect.bisect_right(self.propofol_inf_t, t0_s + 1e-9)
        while idx > 0 and self.propofol_inf_ts[idx - 1] > t0:
            idx -= 1
        return idx > 0 and self.propofol_inf_vals[idx - 1] > 0.0

    def is_isolated(
        self,
        t0: datetime,
        allowed: list[tuple[datetime, str, float]],
        window_s: float = 300.0,
        *,
        exclude_infusion_drug: str | None = None,
    ) -> bool:
        if self._t_ref is None or not self.comp_t:
            return True
        t0_s = self._rel_s(t0)
        lo = bisect.bisect_left(self.comp_t, t0_s - window_s - 1e-9)
        hi = bisect.bisect_right(self.comp_t, t0_s + window_s + 1e-9)
        remaining = list(allowed)
        for i in range(lo, hi):
            ts, d, k, v = self.comp_items[i]
            if abs(_sec_from(ts, t0)) > window_s:
                continue
            if k == "infusion" and exclude_infusion_drug is not None and d == exclude_infusion_drug:
                continue
            if k == "bolus":
                matched_idx = next(
                    (
                        j for j, (a_ts, a_d, a_v) in enumerate(remaining)
                        if a_ts == ts and a_d == d and abs(a_v - v) <= 1e-9
                    ),
                    None,
                )
                if matched_idx is not None:
                    remaining.pop(matched_idx)
                    continue
            return False
        return True

    def has_competing_bolus_within(self, t0: datetime, window_s: float) -> bool:
        if self._t_ref is None or not self.comp_bolus_t:
            return False
        t0_s = self._rel_s(t0)
        lo = bisect.bisect_left(self.comp_bolus_t, t0_s - window_s - 1e-9)
        hi = bisect.bisect_right(self.comp_bolus_t, t0_s + window_s + 1e-9)
        return any(abs(_sec_from(self.comp_bolus_ts[i], t0)) <= window_s for i in range(lo, hi))

    def prior_ephedrine_info(self, t0: datetime) -> tuple[bool, list[tuple[float, float]]]:
        """Return (had_any_prior_bolus, [(seconds_before_t0, dose_mg) in (60 s, 3 h]])."""
        if self._t_ref is None or not self.ephedrine_t:
            return False, []
        t0_s = self._rel_s(t0)
        lt_idx = bisect.bisect_left(self.ephedrine_t, t0_s + 1e-9)
        while lt_idx > 0 and self.ephedrine_ts[lt_idx - 1] >= t0:
            lt_idx -= 1
        had_prior = lt_idx > 0
        lo = bisect.bisect_left(self.ephedrine_t, t0_s - 10800.0 - 1e-9)
        hi = bisect.bisect_right(self.ephedrine_t, t0_s - 60.0 + 1e-9)
        boluses: list[tuple[float, float]] = []
        for i in range(lo, min(hi, lt_idx)):
            dt_s = _sec_from(t0, self.ephedrine_ts[i])
            val = self.ephedrine_vals[i]
            if 60.0 < dt_s <= 10800.0 and val > 0.0:
                boluses.append((dt_s, val))
        return had_prior, boluses


def _replay_prior_ephedrine(
    patient: Any,
    prior_boluses: list[tuple[float, float]],
    half_min: float,
    *,
    stop_before_s: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Replay prior ephedrine MAR boluses `(seconds_before_t0, dose_mg)` to `stop_before_s` before t=0."""
    pk = EphedrinePK(patient)
    tol_ce = 0.0
    if not prior_boluses:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    events = sorted(prior_boluses, key=lambda x: -x[0])  # oldest first
    t_now = events[0][0]
    idx = 0
    dt = 2.0
    while t_now > stop_before_s + 1e-9:
        while idx < len(events) and events[idx][0] >= t_now - 1e-6:
            pk.state.c1 += (events[idx][1] * 1000.0) / pk.v1
            idx += 1
        step = min(dt, t_now - stop_before_s)
        ce = pk.step(step, 0.0).ce
        tol_ce += (ce - tol_ce) * (-math.expm1(-math.log(2.0) * (step / 60.0) / half_min))
        t_now -= step
    while idx < len(events) and events[idx][0] >= stop_before_s - 1e-6:
        pk.state.c1 += (events[idx][1] * 1000.0) / pk.v1
        idx += 1
    return pk.state.c1, pk.state.c2, pk.state.c3, pk.state.ce, tol_ce


def _settle_anesthetized_engine(
    row: dict[str, Any],
    *,
    target_map: float,
    target_hr: float,
    et_sevo_pct: float | None,
    background_regimen: str = "balanced_sevo",
    vt_l: float | None = None,
    rr: float = 12.0,
    peep: float = 5.0,
    prior_ephedrine: list[tuple[float, float]] | None = None,
) -> SimulationEngine:
    """Create a maintenance-anesthetized engine settled at `(target_map, target_hr)`.

    `background_regimen` selects the explicit maintenance anesthetic:
    - `"balanced_sevo"`: balanced sevoflurane (at recorded `et_sevo_pct`) + baseline fentanyl.
    - `"tiva"`: steady-state propofol + remifentanil TIVA (vaporizer off) for charted TIVA cases.
    """
    if background_regimen not in ("balanced_sevo", "tiva"):
        raise ValueError(f"Unsupported background_regimen: {background_regimen!r}")
    is_tiva = background_regimen == "tiva"
    if is_tiva:
        awake_map = float(np.clip(target_map / 0.76, 55.0, 175.0))
        awake_hr = float(np.clip(target_hr + 4.0, 42.0, 155.0))
    else:
        eff_sevo = 1.2 if et_sevo_pct is None else float(et_sevo_pct)
        mac_est = max(0.2, min(1.5, eff_sevo / 2.0))
        awake_map = float(np.clip(target_map / max(0.68, 1.0 - 0.18 * mac_est), 55.0, 175.0))
        awake_hr = float(np.clip(target_hr + 2.0 * mac_est, 42.0, 155.0))

    def build_and_settle(b_map: float, b_hr: float) -> SimulationEngine:
        patient = patient_from_mover(row, baseline_map=b_map, baseline_hr=b_hr, use_preop_labs=True)
        engine = SimulationEngine(
            patient,
            SimulationConfig(
                mode="steady_state",
                maint_type="tiva" if is_tiva else "balanced",
                concomitant_opioids=True,
                rng_seed=1,
                maintenance_fluid_ml_hr=150.0,
            ),
        )
        engine.start()
        engine.set_airway_mode("ETT")
        vt = vt_l if vt_l is not None else min(0.6, 0.008 * patient.predicted_body_weight())
        engine.set_vent_settings(rr=rr, vt=vt, peep=peep, ie="1:2", mode="VCV")
        engine.set_vent_power(True)
        engine.set_fgf(2.0, 2.0)
        if is_tiva:
            engine.set_vaporizer(0.0)
        else:
            eff_sevo = 1.2 if et_sevo_pct is None else float(et_sevo_pct)
            engine.set_vaporizer(max(0.3, min(3.5, eff_sevo * 1.15)))
        for _ in range(180):
            step_headless(engine, 2.0)
        if prior_ephedrine:
            lead_s = min(30.0, min(b[0] for b in prior_ephedrine))
            c1, c2, c3, ce, tol_ce = _replay_prior_ephedrine(
                patient,
                prior_ephedrine,
                engine.hemo.config.ephedrine_tolerance_half_min,
                stop_before_s=lead_s,
            )
            eph_pk = engine.pk["ephedrine"]
            eph_pk.state.c1, eph_pk.state.c2, eph_pk.state.c3, eph_pk.state.ce = c1, c2, c3, ce
            engine.hemo._ephedrine_tolerance_ce = tol_ce
            if lead_s > 0.0:
                n_steps = max(1, round(lead_s))
                dt_lead = lead_s / n_steps
                for _ in range(n_steps):
                    step_headless(engine, dt_lead)
            else:
                for _ in range(5):
                    step_headless(engine, 1.0)
        return engine

    eng = build_and_settle(awake_map, awake_hr)
    map_err = target_map - eng.state.map
    hr_err = target_hr - eng.state.hr
    if abs(map_err) > 2.5 or abs(hr_err) > 2.5:
        awake_map2 = float(np.clip(awake_map + map_err * 1.25, 50.0, 185.0))
        awake_hr2 = float(np.clip(awake_hr + hr_err * 1.05, 40.0, 165.0))
        eng = build_and_settle(awake_map2, awake_hr2)
    return eng


def _paired_window_summary(
    rec_arr: np.ndarray,
    mod_arr: np.ndarray,
    sl: slice,
    mode: str,
) -> tuple[float, float]:
    """Summarize measured and predicted changes on the shared finite observation mask."""
    rec_part = rec_arr[sl]
    mod_part = mod_arr[sl]
    mask = np.isfinite(rec_part) & np.isfinite(mod_part)
    if not np.any(mask):
        return float("nan"), float("nan")
    rp = rec_part[mask]
    mp = mod_part[mask]
    if mode == "max":
        return float(rp.max()), float(mp.max())
    if mode == "min":
        return float(rp.min()), float(mp.min())
    return float(rp.mean()), float(mp.mean())


def _simulate_bolus_event(payload: dict[str, Any]) -> dict[str, Any] | None:
    row = payload["row"]
    arm = payload["arm"]
    base_map = float(payload["base_map"])
    base_hr = float(payload["base_hr"])
    et_sevo = payload.get("et_sevo")
    background_regimen = str(payload.get("background_regimen", "balanced_sevo"))
    boluses: list[tuple[str, float] | tuple[str, float, float]] = payload["boluses"]
    inf_step_nore_ug_min = float(payload.get("inf_step_nore_ug_min", 0.0))

    engine = _settle_anesthetized_engine(
        row,
        target_map=base_map,
        target_hr=base_hr,
        et_sevo_pct=(None if et_sevo is None else float(et_sevo)),
        background_regimen=background_regimen,
        vt_l=payload.get("vt_l"),
        rr=float(payload.get("rr", 12.0)),
        peep=float(payload.get("peep", 5.0)),
        prior_ephedrine=payload.get("prior_ephedrine"),
    )
    sham = copy.deepcopy(engine)

    # Administer scheduled bolus(es) at their recorded offsets relative to t = 0
    # (clamped to [-60, +60] s as screened) and infusion step at t = 0, stepping 1 s for 8 min (480 s).
    scheduled_boluses: list[tuple[int, str, float]] = []
    for item in boluses:
        if len(item) == 3:
            generic_name, amount, offset_s = item
            off_i = round(float(np.clip(offset_s, -60.0, 60.0)))
        else:
            generic_name, amount = item
            off_i = 0
        scheduled_boluses.append((off_i, generic_name, float(amount)))
    scheduled_boluses.sort(key=lambda x: x[0])

    t_start = min((b[0] for b in scheduled_boluses), default=0)
    t_start = min(0, t_start)
    b_idx = 0

    def _give_due(cur_sec: int) -> None:
        nonlocal b_idx
        while b_idx < len(scheduled_boluses) and scheduled_boluses[b_idx][0] <= cur_sec:
            _, gname, amt = scheduled_boluses[b_idx]
            engine.give_drug_bolus(gname, amt)
            b_idx += 1

    for cur_sec in range(t_start, 0):
        _give_due(cur_sec)
        step_headless(engine, 1.0)
        step_headless(sham, 1.0)

    _give_due(0)
    if inf_step_nore_ug_min > 0.0:
        engine.infusion_rates["nore"] = inf_step_nore_ug_min / 60.0

    # Sample at 1-minute marks (+1..+8 min) to match 1-minute MOVER resolution,
    # subtracting paired zero-drug sham drift so residual settling never biases the acute delta.
    mod_dmap = np.empty(8, dtype=float)
    mod_dhr = np.empty(8, dtype=float)
    for minute in range(1, 9):
        for sec_in_min in range(60):
            cur_sec = (minute - 1) * 60 + sec_in_min
            if cur_sec > 0:
                _give_due(cur_sec)
            step_headless(engine, 1.0)
            step_headless(sham, 1.0)
        mod_dmap[minute - 1] = float(engine.state.map) - float(sham.state.map)
        mod_dhr[minute - 1] = float(engine.state.hr) - float(sham.state.hr)

    rec_dmap = np.asarray(payload["rec_dmap"], dtype=float)
    rec_dhr = np.asarray(payload["rec_dhr"], dtype=float)

    if arm in ("esmolol", "labetalol"):
        rec_p_map, mod_p_map = _paired_window_summary(rec_dmap, mod_dmap, slice(0, 6), "min")
        rec_p_hr, mod_p_hr = _paired_window_summary(rec_dhr, mod_dhr, slice(0, 6), "min")
    elif arm in ("neo_glyco", "glyco_alone"):
        rec_p_map, mod_p_map = _paired_window_summary(rec_dmap, mod_dmap, slice(0, 5), "mean")
        rec_p_hr, mod_p_hr = _paired_window_summary(rec_dhr, mod_dhr, slice(0, 3), "mean")  # early +1..3 min
    else:
        rec_p_map, mod_p_map = _paired_window_summary(rec_dmap, mod_dmap, slice(0, 4), "max")
        rec_p_hr, mod_p_hr = _paired_window_summary(
            rec_dhr, mod_dhr, slice(0, 5), "max" if arm == "ephedrine" else "min",
        )

    rec_late_map, mod_late_map = _paired_window_summary(rec_dmap, mod_dmap, slice(5, 8), "mean")
    rec_late_hr, mod_late_hr = _paired_window_summary(rec_dhr, mod_dhr, slice(3, 8), "mean")

    return {
        "log_id": row["log_id"],
        "arm": arm,
        "background_regimen": background_regimen,
        "dose_label": payload["dose_label"],
        "dose_val": float(payload["dose_val"]),
        "is_first_dose": bool(payload.get("is_first_dose", True)),
        "base_map": base_map,
        "measured_base_map": float(payload.get("measured_base_map", base_map)),
        "base_hr": base_hr,
        "rec_peak_dmap": rec_p_map,
        "mod_peak_dmap": mod_p_map,
        "rec_peak_dhr": rec_p_hr,
        "mod_peak_dhr": mod_p_hr,
        "rec_late_dmap": rec_late_map,
        "mod_late_dmap": mod_late_map,
        "rec_late_dhr": rec_late_hr,
        "mod_late_dhr": mod_late_hr,
    }


def _extract_minute_series(
    rows: list[tuple[datetime, str, str]],
    t0: datetime,
    *,
    lo: float,
    hi: float,
    prefer_name: str | None = None,
) -> dict[int, float]:
    """Bin readings by minute relative to `t0`, resolving conflicts deterministically via median."""
    pref_vals: dict[int, list[float]] = {}
    other_vals: dict[int, list[float]] = {}
    for ts, name, val in rows:
        dt_s = _sec_from(ts, t0)
        if not (-240.0 <= dt_s <= 540.0):
            continue
        # Keep minute 0 strictly pre-administration (ts <= t0) so observations in
        # (0, +30 s] (including dt_s == 30.0 under banker's rounding) never leak into baselines.
        minute = round(dt_s / 60.0)
        if dt_s > 0.0 and minute == 0:
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if lo <= v <= hi:
            if prefer_name is not None and name == prefer_name:
                pref_vals.setdefault(minute, []).append(v)
            else:
                other_vals.setdefault(minute, []).append(v)
    return {
        m: float(np.median(pref_vals[m] if m in pref_vals else other_vals[m]))
        for m in sorted(set(pref_vals) | set(other_vals))
    }


def _clean_aline_flush_spikes(bp_min: dict[int, float], *, jump_mmhg: float = 45.0) -> dict[int, float]:
    """Remove isolated 1-minute arterial-line flush spikes (> jump_mmhg above both neighbors)."""
    cleaned = dict(bp_min)
    for m in sorted(bp_min):
        if (m - 1) in bp_min and (m + 1) in bp_min:
            v = bp_min[m]
            if v - bp_min[m - 1] > jump_mmhg and v - bp_min[m + 1] > jump_mmhg:
                del cleaned[m]
    return cleaned


def _extract_cuff_map_minute_series(
    rows: list[tuple[datetime, str, str]],
    t0: datetime,
    *,
    lo: float = 35.0,
    hi: float = 170.0,
) -> dict[int, float]:
    """Bin cuff MAP readings by minute relative to `t0`, with `MAP (mmHg)` and `NIBP`/`BP` pair fallbacks."""
    direct_pref: dict[int, list[float]] = {}
    direct_other: dict[int, list[float]] = {}
    derived: dict[int, list[float]] = {}
    for ts, name, val in rows:
        dt_s = _sec_from(ts, t0)
        if not (-240.0 <= dt_s <= 540.0):
            continue
        minute = round(dt_s / 60.0)
        if dt_s > 0.0 and minute == 0:
            continue
        if name in ("NIBP - MAP", "MAP (mmHg)"):
            try:
                v = float(val)
            except ValueError:
                continue
            if lo <= v <= hi:
                target = direct_pref if name == "NIBP - MAP" else direct_other
                target.setdefault(minute, []).append(v)
        elif name in ("NIBP", "BP"):
            pair = parse_bp_pair(val)
            if pair is not None:
                m_val = (pair[0] + 2.0 * pair[1]) / 3.0
                if lo <= m_val <= hi:
                    derived.setdefault(minute, []).append(m_val)
    all_mins = sorted(set(direct_pref) | set(direct_other) | set(derived))
    return {
        m: float(np.median(direct_pref.get(m) or direct_other.get(m) or derived[m]))
        for m in all_mins
    }


def _extract_reversal_map_baseline_and_changes(
    rows: list[tuple[datetime, str, str]],
    t0: datetime,
    *,
    default_sim_map: float = 80.0,
) -> tuple[float, float, list[float]]:
    """Return (sim_base_map, measured_base_map, rec_dmap[+1..+8]) using single-modality BP without fabricating changes."""
    art_rows = [r for r in rows if "ART" in r[1] or "A-line" in r[1]]
    nibp_rows = [r for r in rows if "ART" not in r[1] and "A-line" not in r[1]]
    bp_min: dict[int, float] = {}
    if art_rows:
        flat_art = nonpulsatile_arterial_times(art_rows)
        art_min = _clean_aline_flush_spikes(
            _extract_minute_series(
                [r for r in art_rows if r[0] not in flat_art],
                t0,
                lo=35.0,
                hi=170.0,
                prefer_name="MAP-ART A-line",
            )
        )
        if any(m in art_min for m in (-3, -2, -1, 0)):
            bp_min = art_min
    if not bp_min:
        bp_min = _extract_cuff_map_minute_series(nibp_rows, t0, lo=35.0, hi=170.0)
    pre_map_vals = [bp_min[m] for m in (-3, -2, -1, 0) if m in bp_min]
    measured_base_map = float(np.median(pre_map_vals)) if pre_map_vals else float("nan")
    sim_base_map = measured_base_map if np.isfinite(measured_base_map) else default_sim_map
    post_map = [bp_min.get(m, float("nan")) for m in range(1, 9)]
    rec_dmap = [
        v - measured_base_map if (np.isfinite(v) and np.isfinite(measured_base_map)) else float("nan")
        for v in post_map
    ]
    return sim_base_map, measured_base_map, rec_dmap


def _screen_patient_candidates(
    row: dict[str, Any],
    meds: list[dict[str, Any]],
    cands_by_arm: dict[str, list[dict[str, Any]]],
    arm_overfetch: int,
) -> None:
    """Screen one patient's chronologically ordered MAR for isolated vasoactive and reversal events."""
    if not meds:
        return
    t_ind = row["t_induction"]
    t_emerg = row["t_emergence"] or row["t_an_stop"]
    t_extub = row["t_extubation"] or row["t_an_stop"]
    has_aline = bool(row["has_aline"])
    med_idx = _PatientMedIndex(meds, weight_kg=float(row["weight_kg"]))

    # 1. Arterial-line vasopressor / beta-blocker boluses (at most one isolated event per patient per arm,
    #    evaluated independently of whether unrelated arms have already reached arm_overfetch).
    if has_aline:
        selected_bolus_arms: set[str] = set()
        for m in med_idx.meds:
            if len(selected_bolus_arms) == 4:
                break
            if m["kind"] != "bolus":
                continue
            t0 = m["ts"]
            if _sec_from(t0, t_ind) < 900.0 or _sec_from(t_emerg, t0) < 600.0:
                continue
            d, v = m["drug"], float(m["val"])
            if (
                d == "phenylephrine"
                and "phenylephrine" not in selected_bolus_arms
                and len(cands_by_arm["phenylephrine"]) < arm_overfetch
            ):
                if (
                    v in (50.0, 100.0, 200.0)
                    and not med_idx.has_active_pressor_infusion(t0)
                    and med_idx.is_isolated(t0, [(t0, "phenylephrine", v)])
                ):
                    cands_by_arm["phenylephrine"].append(
                        {
                            "row": row,
                            "arm": "phenylephrine",
                            "t0": t0,
                            "boluses": [("Phenylephrine", v)],
                            "dose_val": v,
                            "dose_label": f"{int(v)} mcg",
                            "require_aline": True,
                            "active_propofol_infusion": med_idx.has_active_propofol_infusion(t0),
                        }
                    )
                    selected_bolus_arms.add("phenylephrine")
            elif (
                d == "ephedrine"
                and "ephedrine" not in selected_bolus_arms
                and len(cands_by_arm["ephedrine"]) < arm_overfetch
            ):
                if (
                    v in (5.0, 10.0)
                    and not med_idx.has_active_pressor_infusion(t0)
                    and med_idx.is_isolated(t0, [(t0, "ephedrine", v)])
                ):
                    prior_eph, prior_eph_boluses = med_idx.prior_ephedrine_info(t0)
                    cands_by_arm["ephedrine"].append(
                        {
                            "row": row,
                            "arm": "ephedrine",
                            "t0": t0,
                            "boluses": [("Ephedrine", v)],
                            "dose_val": v,
                            "dose_label": f"{int(v)} mg",
                            "is_first_dose": not prior_eph,
                            "prior_ephedrine": prior_eph_boluses,
                            "require_aline": True,
                            "active_propofol_infusion": med_idx.has_active_propofol_infusion(t0),
                        }
                    )
                    selected_bolus_arms.add("ephedrine")
            elif (
                d == "esmolol"
                and "esmolol" not in selected_bolus_arms
                and len(cands_by_arm["esmolol"]) < arm_overfetch
            ):
                if (
                    10.0 <= v <= 50.0
                    and not med_idx.has_active_pressor_infusion(t0)
                    and med_idx.is_isolated(t0, [(t0, "esmolol", v)])
                ):
                    cands_by_arm["esmolol"].append(
                        {
                            "row": row,
                            "arm": "esmolol",
                            "t0": t0,
                            "boluses": [("Esmolol", v)],
                            "dose_val": v,
                            "dose_label": f"{v:.0f} mg",
                            "require_aline": True,
                            "active_propofol_infusion": med_idx.has_active_propofol_infusion(t0),
                        }
                    )
                    selected_bolus_arms.add("esmolol")
            elif (
                d == "labetalol"
                and "labetalol" not in selected_bolus_arms
                and len(cands_by_arm["labetalol"]) < arm_overfetch
            ):
                if (
                    5.0 <= v <= 20.0
                    and not med_idx.has_active_pressor_infusion(t0)
                    and med_idx.is_isolated(t0, [(t0, "labetalol", v)])
                ):
                    cands_by_arm["labetalol"].append(
                        {
                            "row": row,
                            "arm": "labetalol",
                            "t0": t0,
                            "boluses": [("Labetalol", v)],
                            "dose_val": v,
                            "dose_label": f"{v:.0f} mg",
                            "require_aline": True,
                            "active_propofol_infusion": med_idx.has_active_propofol_infusion(t0),
                        }
                    )
                    selected_bolus_arms.add("labetalol")

        # Isolated norepinephrine infusion starts (`New Bag` or first positive rate from 0 to 2-12 mcg/min)
        if len(cands_by_arm["norepi_inf"]) < arm_overfetch and med_idx.norepi_inf_first is not None:
            m0 = med_idx.norepi_inf_first
            t0 = m0["ts"]
            rate = _normalize_norepi_rate_ug_min(float(m0["val"]), m0.get("unit"), float(row["weight_kg"]))
            if (
                rate is not None
                and 2.0 <= rate <= 12.0
                and _sec_from(t0, t_ind) >= 900.0
                and _sec_from(t_emerg, t0) >= 480.0
                and not med_idx.has_active_pressor_infusion(t0, exclude_drug="norepinephrine")
                and med_idx.norepi_inf_is_constant_during_eval(t0, rate)
                and med_idx.is_isolated(t0, [], window_s=300.0, exclude_infusion_drug="norepinephrine")
            ):
                cands_by_arm["norepi_inf"].append(
                    {
                        "row": row,
                        "arm": "norepi_inf",
                        "t0": t0,
                        "boluses": [],
                        "inf_step_nore_ug_min": rate,
                        "dose_val": rate,
                        "dose_label": f"{rate:.1f} mcg/min",
                        "require_aline": True,
                        "active_propofol_infusion": med_idx.has_active_propofol_infusion(t0),
                    }
                )

    # 2. Neostigmine + Glycopyrrolate co-administration (sliding window over sorted glycopyrrolate boluses)
    if len(cands_by_arm["neo_glyco"]) < arm_overfetch and med_idx.neos and med_idx.glycos:
        glycos = med_idx.glycos
        n_g = len(glycos)
        g_lo = 0
        g_hi = 0
        for nm in med_idx.neos:
            t0 = nm["ts"]
            nv = float(nm["val"])
            while g_lo < n_g and _sec_from(t0, glycos[g_lo]["ts"]) > 60.0:
                g_lo += 1
            while g_hi < n_g and _sec_from(glycos[g_hi]["ts"], t0) <= 60.0:
                g_hi += 1
            if (
                not (2.0 <= nv <= 5.0)
                or _sec_from(t0, t_ind) < 1200.0
                or _sec_from(t_emerg, t0) < 900.0
                or _sec_from(t_extub, t0) < 300.0
            ):
                continue
            paired = [glycos[j] for j in range(g_lo, g_hi) if 0.3 <= float(glycos[j]["val"]) <= 1.0]
            if len(paired) == 1:
                gv = float(paired[0]["val"])
                if (
                    not med_idx.has_active_pressor_infusion(t0)
                    and med_idx.is_isolated(t0, [(t0, "neostigmine", nv), (paired[0]["ts"], "glycopyrrolate", gv)])
                ):
                    dt_g = float(np.clip(_sec_from(paired[0]["ts"], t0), -60.0, 60.0))
                    cands_by_arm["neo_glyco"].append(
                        {
                            "row": row,
                            "arm": "neo_glyco",
                            "t0": t0,
                            "boluses": [("Neostigmine", nv, 0.0), ("Glycopyrrolate", gv, dt_g)],
                            "dose_val": nv,
                            "dose_label": f"neo {nv:.1f} + glyco {gv:.1f} mg",
                            "require_aline": False,
                            "active_propofol_infusion": med_idx.has_active_propofol_infusion(t0),
                        }
                    )
                    break

    if len(cands_by_arm["glyco_alone"]) < arm_overfetch and med_idx.glycos:
        for gm in med_idx.glycos:
            t0 = gm["ts"]
            gv = float(gm["val"])
            if (
                0.15 <= gv <= 0.45
                and _sec_from(t0, t_ind) >= 900.0
                and _sec_from(t_emerg, t0) >= 600.0
                and not med_idx.has_active_pressor_infusion(t0)
                and med_idx.is_isolated(t0, [(t0, "glycopyrrolate", gv)])
            ):
                cands_by_arm["glyco_alone"].append(
                    {
                        "row": row,
                        "arm": "glyco_alone",
                        "t0": t0,
                        "boluses": [("Glycopyrrolate", gv)],
                        "dose_val": gv,
                        "dose_label": f"{gv:.1f} mg",
                        "require_aline": False,
                        "active_propofol_infusion": med_idx.has_active_propofol_infusion(t0),
                    }
                )
                break


def run(
    *,
    mover_dir: Path = DEFAULT_MOVER_DIR,
    cache_dir: Path = CACHE_DIR,
    output_dir: Path = RESULTS_DIR,
    max_per_arm: int = 180,
    workers: int = DEFAULT_WORKERS,
    seed: int = 42,
    write_output: bool = True,
) -> dict[str, Any]:
    cohort = load_cohort(
        mover_dir,
        cache_dir,
        where="has_cpb = 0 AND has_olv = 0 AND t_induction IS NOT NULL AND t_an_stop IS NOT NULL",
    )
    row_by_id = {r["log_id"]: r for r in cohort}
    meds_by_log = load_meds_for_logs([r["log_id"] for r in cohort], mover_dir, cache_dir)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cohort))

    # Candidate selection: at most ONE isolated event per unique patient per drug arm.
    cands_by_arm: dict[str, list[dict[str, Any]]] = {
        "phenylephrine": [],
        "ephedrine": [],
        "norepi_inf": [],
        "esmolol": [],
        "labetalol": [],
        "neo_glyco": [],
        "glyco_alone": [],
    }
    arm_overfetch = max_per_arm * 3

    for idx in order:
        row = cohort[int(idx)]
        meds = meds_by_log.get(row["log_id"], [])
        if not meds:
            continue
        _screen_patient_candidates(row, meds, cands_by_arm, arm_overfetch)

    all_cands = [c for lst in cands_by_arm.values() for c in lst]
    cand_ids = sorted({c["row"]["log_id"] for c in all_cands})
    bp_rows = load_flowsheet_subset(
        "BP",
        cand_ids,
        (
            "MAP-ART A-line",
            "Arterial Line MAP (ART)",
            "BP-ART A-line",
            "Arterial Line BP (ART)",
            "NIBP - MAP",
            "MAP (mmHg)",
            "NIBP",
            "BP",
        ),
        mover_dir=mover_dir,
    )
    hr_rows = load_flowsheet_subset("HR", cand_ids, ("Heart Rate", "Pulse"), mover_dir=mover_dir)
    gas_rows = load_flowsheet_subset(
        "Gas", cand_ids, ("SEV ET", "DES ET", "ISO ET", "ETN2O", "FIN20 (%)"), mover_dir=mover_dir,
    )
    extra_rows = load_flowsheet_subset("Extra", cand_ids, VENT_DISPLAY_NAMES, mover_dir=mover_dir)

    tasks: list[dict[str, Any]] = []
    arm_counts: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()

    for c in all_cands:
        arm = c["arm"]
        if arm_counts[arm] >= max_per_arm:
            continue
        lid = c["row"]["log_id"]
        t0 = c["t0"]
        hr_min = _extract_minute_series(hr_rows.get(lid, []), t0, lo=35.0, hi=170.0, prefer_name="Heart Rate")
        pre_hr_vals = [hr_min[m] for m in (-3, -2, -1) if m in hr_min]
        if len(pre_hr_vals) < 2 or max(pre_hr_vals) - min(pre_hr_vals) > 10.0:
            exclusions["unstable or missing pre-event HR"] += 1
            continue
        post_hr = [hr_min.get(m, float("nan")) for m in range(1, 9)]
        if sum(np.isfinite(post_hr[:6])) < 5:
            exclusions["incomplete post-event HR"] += 1
            continue
        base_hr = float(np.median(pre_hr_vals))

        if c["require_aline"]:
            art_rows = [r for r in bp_rows.get(lid, []) if "ART" in r[1] or "A-line" in r[1]]
            flat_art = nonpulsatile_arterial_times(art_rows)
            bp_min = _clean_aline_flush_spikes(
                _extract_minute_series(
                    [r for r in art_rows if r[0] not in flat_art],
                    t0,
                    lo=35.0,
                    hi=170.0,
                    prefer_name="MAP-ART A-line",
                )
            )
            pre_map_vals = [bp_min[m] for m in (-3, -2, -1) if m in bp_min]
            if len(pre_map_vals) < 2 or max(pre_map_vals) - min(pre_map_vals) > 10.0:
                exclusions["unstable or missing pre-event arterial MAP"] += 1
                continue
            post_map = [bp_min.get(m, float("nan")) for m in range(1, 9)]
            if sum(np.isfinite(post_map[:6])) < 5:
                exclusions["incomplete post-event arterial MAP"] += 1
                continue
            base_map = float(np.median(pre_map_vals))
            measured_base_map = base_map
            rec_dmap = [v - base_map if np.isfinite(v) else float("nan") for v in post_map]
        else:
            base_map, measured_base_map, rec_dmap = _extract_reversal_map_baseline_and_changes(bp_rows.get(lid, []), t0)

        lid_gas_rows = gas_rows.get(lid, [])
        has_coexp_gas = False
        for ts, g_name, g_val in lid_gas_rows:
            if g_name == "SEV ET":
                continue
            dt_s = _sec_from(ts, t0)
            if not (-600.0 <= dt_s <= 540.0):
                continue
            try:
                fv = float(g_val)
            except ValueError:
                continue
            if not math.isfinite(fv):
                continue
            if (
                (g_name == "DES ET" and fv >= 0.5)
                or (g_name == "ISO ET" and fv >= 0.2)
                or (g_name in ("ETN2O", "FIN20 (%)") and fv >= 10.0)
            ):
                has_coexp_gas = True
                break
        if has_coexp_gas:
            exclusions["desflurane, isoflurane, or nitrous oxide co-exposure"] += 1
            continue

        sev_rows = [r for r in lid_gas_rows if r[1] == "SEV ET"]
        sev_min = _extract_minute_series(sev_rows, t0, lo=0.0, hi=8.0)
        sev_vals = [sev_min[m] for m in (-3, -2, -1, 0) if m in sev_min]
        et_sevo_obs: float | None = float(np.median(sev_vals)) if sev_vals else None
        # For neostigmine + glycopyrrolate, exclude active emergence washout (>0.4% EtSevo drop)
        # so lightening-induced tachycardia does not confound the cardiac muscarinic comparison.
        if arm == "neo_glyco" and et_sevo_obs is not None:
            post_sev = [sev_min[m] for m in (4, 5, 6) if m in sev_min]
            if post_sev and (et_sevo_obs - float(np.median(post_sev))) > 0.4:
                exclusions["active volatile washout during neostigmine reversal"] += 1
                continue
        active_prop = bool(c.get("active_propofol_infusion", False))
        if et_sevo_obs is not None and et_sevo_obs >= 0.2:
            et_sevo: float | None = et_sevo_obs
            bg_regimen = "balanced_sevo"
        elif active_prop:
            et_sevo = None
            bg_regimen = "tiva"
        elif et_sevo_obs is not None:
            exclusions["low recorded EtSevo (<0.2%) without active propofol TIVA"] += 1
            continue
        else:
            exclusions["missing pre-event EtSevo without active propofol TIVA"] += 1
            continue
        default_vt = min(0.6, 0.008 * patient_from_mover(row_by_id[lid], use_preop_labs=False).predicted_body_weight())
        vt_l, rr, peep, _etco2, _has_v = summarize_steady_vent(
            extra_rows.get(lid, []),
            t0,
            t_min_s=-600.0,
            t_max_s=60.0,
            default_vt_l=default_vt,
        )

        tasks.append(
            {
                "row": row_by_id[lid],
                "arm": arm,
                "boluses": c["boluses"],
                "inf_step_nore_ug_min": c.get("inf_step_nore_ug_min", 0.0),
                "dose_val": c["dose_val"],
                "dose_label": c["dose_label"],
                "is_first_dose": c.get("is_first_dose", True),
                "prior_ephedrine": c.get("prior_ephedrine", []),
                "base_map": base_map,
                "measured_base_map": measured_base_map,
                "base_hr": base_hr,
                "et_sevo": et_sevo,
                "background_regimen": bg_regimen,
                "vt_l": vt_l,
                "rr": rr,
                "peep": peep,
                "rec_dmap": rec_dmap,
                "rec_dhr": [v - base_hr if np.isfinite(v) else float("nan") for v in post_hr],
            }
        )
        arm_counts[arm] += 1

    results: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_simulate_bolus_event, tasks, chunksize=4):
                if res is not None:
                    results.append(res)
    else:
        for t in tasks:
            res = _simulate_bolus_event(t)
            if res is not None:
                results.append(res)

    bg_counts = Counter(r["background_regimen"] for r in results)
    bg_desc = (
        "matched balanced sevoflurane + fentanyl (EtSevo >= 0.2%) or propofol-remifentanil TIVA "
        "(charted active propofol infusion when EtSevo < 0.2% or absent), with paired zero-drug sham-drift subtraction"
    )
    lines = [
        "# MOVER external evaluation: acute vasoactive, beta-blocker, and reversal responses",
        "",
        f"Generated {utc_date()}. External evaluation with fixed AnaSim parameters using {bg_desc}. Screens isolated maintenance events at least 15 min after induction (>= 20 min, >= 15 min before emergence, and >= 5 min before extubation for neostigmine reversal) with no competing drug within ±5 min, no concurrent vasoactive infusion, constant norepinephrine rate during infusion evaluation, a stable -3 to -1 min baseline, and at most one event per patient per arm. Scored against 1-min arterial catheter MAP (pulse pressure >= 12 mmHg, flush spikes removed) for vasopressors and beta-blockers and 1-min HR (ECG with pulse fallback) for reversal; predicted summaries are masked to each patient's exact finite measured minutes (+1 to +4 min peak dMAP for vasopressors, +1 to +6 min nadir for beta-blockers, and +1 to +5 min mean for glycopyrrolate and reversal). Endpoint-specific sample sizes are reported when missing MAP/HR windows reduce n. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.",
        "",
        "## Acute response summary (measured vs predicted)",
        "",
        "| Arm | n | Median dose | Pre-event MAP / HR | dMAP meas / pred (mmHg) | dMAP err (95% CI) | Peak/early dHR meas / pred (bpm) | Late dHR +4-8m meas / pred (bpm) |",
        "|---|---:|---|---|---|---|---|---|",
    ]

    arm_meta = [
        ("phenylephrine", "Phenylephrine bolus (all)"),
        ("ephedrine", "Ephedrine bolus (all)"),
        ("norepi_inf", "Norepinephrine infusion start"),
        ("esmolol", "Esmolol bolus"),
        ("labetalol", "Labetalol bolus"),
        ("neo_glyco", "Neostigmine + Glycopyrrolate"),
        ("glyco_alone", "Glycopyrrolate alone"),
    ]
    summary_arms: dict[str, Any] = {}

    def emit_row(label: str, sub: list[dict[str, Any]], key: str) -> None:
        if len(sub) < 3:
            return
        d_med = float(np.median([r["dose_val"] for r in sub]))
        meas_b_maps = [r["measured_base_map"] for r in sub if np.isfinite(r["measured_base_map"])]
        b_map = float(np.median(meas_b_maps)) if meas_b_maps else float("nan")
        b_hr = float(np.median([r["base_hr"] for r in sub]))
        map_pairs = [
            (r["rec_peak_dmap"], r["mod_peak_dmap"])
            for r in sub
            if np.isfinite(r["rec_peak_dmap"]) and np.isfinite(r["mod_peak_dmap"])
        ]
        hr_pairs = [
            (r["rec_peak_dhr"], r["mod_peak_dhr"])
            for r in sub
            if np.isfinite(r["rec_peak_dhr"]) and np.isfinite(r["mod_peak_dhr"])
        ]
        late_hr_pairs = [
            (r["rec_late_dhr"], r["mod_late_dhr"])
            for r in sub
            if np.isfinite(r["rec_late_dhr"]) and np.isfinite(r["mod_late_dhr"])
        ]
        rec_m = [p[0] for p in map_pairs]
        mod_m = [p[1] for p in map_pairs]
        err_m = [p[1] - p[0] for p in map_pairs]
        rec_h = [p[0] for p in hr_pairs]
        mod_h = [p[1] for p in hr_pairs]
        rec_lh = [p[0] for p in late_hr_pairs]
        mod_lh = [p[1] for p in late_hr_pairs]
        n_tot = len(sub)
        n_map = len(map_pairs)
        n_hr = len(hr_pairs)
        n_late_hr = len(late_hr_pairs)
        n_notes: list[str] = []
        if n_map != n_tot:
            n_notes.append(f"MAP {n_map}")
        if n_hr != n_tot:
            n_notes.append(f"HR {n_hr}")
        n_cell = f"{n_tot} ({', '.join(n_notes)})" if n_notes else str(n_tot)
        b_map_cell = f"{b_map:.0f}" if np.isfinite(b_map) else "-"
        m_cell = f"{np.median(rec_m):+.1f} / {np.median(mod_m):+.1f}" if rec_m else "-"
        dmap_err_ci = mean_ci(err_m, seed=seed) if err_m else None
        e_cell = fmt_mean_ci(dmap_err_ci) if dmap_err_ci is not None else "-"
        h_cell = f"{np.median(rec_h):+.1f} / {np.median(mod_h):+.1f}" if rec_h else "-"
        lh_cell = f"{np.median(rec_lh):+.1f} / {np.median(mod_lh):+.1f}" if rec_lh else "-"
        lines.append(
            f"| {label} | {n_cell} | {d_med:.1f} | {b_map_cell} / {b_hr:.0f} | "
            f"{m_cell} | {e_cell} | {h_cell} | {lh_cell} |"
        )
        summary_arms[key] = {
            "n": n_tot,
            "n_map": n_map,
            "n_hr": n_hr,
            "n_late_hr": n_late_hr,
            "median_dose": d_med,
            "rec_peak_dmap_med": float(np.median(rec_m)) if rec_m else None,
            "mod_peak_dmap_med": float(np.median(mod_m)) if mod_m else None,
            "dmap_err_ci": dmap_err_ci,
            "rec_peak_dhr_med": float(np.median(rec_h)) if rec_h else None,
            "mod_peak_dhr_med": float(np.median(mod_h)) if mod_h else None,
            "rec_late_dhr_med": float(np.median(rec_lh)) if rec_lh else None,
            "mod_late_dhr_med": float(np.median(mod_lh)) if mod_lh else None,
        }

    for arm_key, title in arm_meta:
        sub = [r for r in results if r["arm"] == arm_key]
        emit_row(title, sub, arm_key)
        if arm_key == "phenylephrine":
            for dose in (50.0, 100.0, 200.0):
                emit_row(
                    f"  Phenylephrine {int(dose)} µg",
                    [r for r in sub if r["dose_val"] == dose],
                    f"phenylephrine_{int(dose)}",
                )
        elif arm_key == "ephedrine":
            for dose in (5.0, 10.0):
                emit_row(
                    f"  Ephedrine {int(dose)} mg (first dose)",
                    [r for r in sub if r["dose_val"] == dose and r["is_first_dose"]],
                    f"ephedrine_{int(dose)}_first",
                )
                emit_row(
                    f"  Ephedrine {int(dose)} mg (repeat dose)",
                    [r for r in sub if r["dose_val"] == dose and not r["is_first_dose"]],
                    f"ephedrine_{int(dose)}_repeat",
                )

    lines.extend(["", "## Sustained +6 to +8 min dMAP (phenylephrine vs ephedrine)", ""])
    for arm_key, label in (("phenylephrine", "Phenylephrine"), ("ephedrine", "Ephedrine")):
        sub = [
            r for r in results
            if r["arm"] == arm_key and np.isfinite(r["rec_late_dmap"]) and np.isfinite(r["mod_late_dmap"])
        ]
        if sub:
            rec_s = fmt_med_iqr(median_iqr([r["rec_late_dmap"] for r in sub]), suffix=" mmHg")
            mod_s = fmt_med_iqr(median_iqr([r["mod_late_dmap"] for r in sub]), suffix=" mmHg")
            lines.append(f"- **{label}** (n={len(sub)}): measured {rec_s} vs predicted {mod_s}")

    bg_text = ", ".join(f"{k}: {v}" for k, v in sorted(bg_counts.items()))
    exc_text = "; ".join(f"{reason}: {cnt}" for reason, cnt in sorted(exclusions.items()))
    lines.extend(["", f"Background regimens simulated: {bg_text}.", "", f"Exclusions: {exc_text}.", "", SOURCE])

    payload = {
        "generated": utc_date(),
        "background_mode": "balanced",
        "background_regimens": dict(bg_counts),
        "arms": summary_arms,
        "exclusions": dict(exclusions),
    }
    if write_output:
        write_results("mover_vasopressors", lines, payload, output_dir=output_dir)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="MOVER external acute vasopressor/reversal validation.")
    parser.add_argument("--mover-dir", type=Path, default=DEFAULT_MOVER_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--max-per-arm", type=int, default=180)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = run(
        mover_dir=args.mover_dir,
        cache_dir=args.cache,
        output_dir=args.output,
        max_per_arm=args.max_per_arm,
        workers=args.workers,
        seed=args.seed,
    )
    print(f"Wrote mover_vasopressors report: arms={list(out['arms'])}")


if __name__ == "__main__":
    main()
