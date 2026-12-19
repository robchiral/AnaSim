"""Etomidate intubation hemodynamic literature benchmarks (Item B).

Evaluates AnaSim against six primary-PDF etomidate intubation trials plus the
40/65 yr post-intubation return-to-baseline admissibility check:
- Ebert 1992 (n=5 radial A-line, opioid-free etomidate 0.3 mg/kg + 15 mcg/kg/min)
- Stockham 1988 (n=60 ASA I-II, 4 arms of n=15: 0/100/250/500 mcg fentanyl + etomidate 0.3 mg/kg)
- Ko 2013 (n=90 elderly ASA I-II, 3 arms of n=30: saline / fentanyl 1.0 mcg/kg / remi 1.0+0.1 + etom 0.2 mg/kg, 1-5 min)
- Moller Petrun 2013 (n=23 ASA III radial A-line, fentanyl 3 mcg/kg + etomidate 0.15 mg/kg + sevo 1%)
- Jiang 2023 (n=25 age 30 1-min NIBP, Minto remi Ce 7.66 ng/mL + etomidate 0.3 mg/kg + sevo 2%)
- Hao 2025 (n=25 age 70 radial A-line, 0% rescue, Minto remi Ce 6.58 ng/mL + split etomidate 0.15+0.15 + sevo 1.5%)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.core.state import SimulationConfig  # noqa: E402
from anasim.physiology import disturbances  # noqa: E402
from validation.calibration.literature_runner import minto_ce_tci_rates  # noqa: E402
from validation.calibration.vitaldb_intubation_fit import build_pulse  # noqa: E402
from validation.comparison.adapters import PatientSpec  # noqa: E402
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    INTUBATION_PROFILE,
    apply_hemo_override,
    step_headless,
)


def _make_engine(
    spec: PatientSpec,
    *,
    hemo_overrides: dict[str, Any] | None = None,
    concomitant_opioids: bool = True,
    dt: float = 1.0,
) -> SimulationEngine:
    del hemo_overrides  # Applied across the full evaluation in evaluate_etomidate_intubation.
    pat = spec.to_anasim_patient()
    eng = SimulationEngine(
        pat,
        SimulationConfig(mode="awake", dt=dt, concomitant_opioids=concomitant_opioids, rng_seed=1),
    )
    eng.start()
    eng.set_airway_mode("Mask")
    eng.set_fgf(6.0, 0.0)
    return eng


def _start_intub(eng: SimulationEngine, pulse_override: dict[str, Any] | None) -> None:
    if pulse_override is not None:
        disturbances.PROFILE_SPECS["stim_intubation_mod"] = build_pulse(**pulse_override)
        eng.start_disturbance("stim_intubation_mod")
    else:
        eng.start_disturbance(INTUBATION_PROFILE)


def _run_ebert_1992(
    hemo_overrides: dict[str, Any] | None,
    pulse_override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Ebert 1992 etomidate arm (n=5 intubated, healthy men age 41, 79 kg, 176 cm, opioid-free)."""
    spec = PatientSpec(age=41.0, height_cm=176.0, weight_kg=79.0, sex="male", baseline_map=93.1, baseline_hr=62.1)
    eng = _make_engine(spec, hemo_overrides=hemo_overrides, concomitant_opioids=False)
    eng.give_fluid(790.0)
    for _ in range(600):
        step_headless(eng, 1.0)
    awake_map = float(eng.state.map)

    # Etomidate 0.3 mg/kg bolus over 15 s + 15 mcg/kg/min maintenance infusion; intubate at 8 min.
    for sec in range(480):
        if sec < 15:
            eng.give_drug_bolus("etomidate", 0.3 * 79.0 / 15.0)
        else:
            eng.give_drug_bolus("etomidate", 0.015 * 79.0 / 60.0)
        if sec == 30:
            eng.give_drug_bolus("roc", 0.6 * 79.0)
            eng.set_vent_settings(rr=12, vt=0.55, peep=0.0, ie="1:2", mode="VCV")
            eng.set_vent_power(True)
        step_headless(eng, 1.0)
    pre_map = float(eng.state.map)
    pre_hr = float(eng.state.hr)

    eng.set_airway_mode("ETT")
    _start_intub(eng, pulse_override)
    maps, hrs = [], []
    for _ in range(300):
        eng.give_drug_bolus("etomidate", 0.015 * 79.0 / 60.0)
        step_headless(eng, 1.0)
        maps.append(float(eng.state.map))
        hrs.append(float(eng.state.hr))
    peak_map = max(maps[:180])
    peak_hr = max(hrs[:180])
    return {
        "study": "Ebert 1992 (etomidate opioid-free, n=5)",
        "awake_map": round(awake_map, 1),
        "pre_map": round(pre_map, 1),
        "peak_map": round(peak_map, 1),
        "dmap_vs_pre": round(peak_map - pre_map, 1),
        "obs_dmap_vs_pre": 36.8,
        "dhr_vs_pre": round(peak_hr - pre_hr, 1),
        "obs_dhr_vs_pre": 32.8,
        "map_3m_vs_awake": round(maps[179] - awake_map, 1),
        "map_5m_vs_awake": round(maps[299] - awake_map, 1),
    }


def _run_moller_petrun_2013(
    hemo_overrides: dict[str, Any] | None,
    pulse_override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Moller Petrun 2013 etomidate arm (n=23 ASA III, med 68 yr, fent 3 mcg/kg + etom 0.15 mg/kg + sevo 1%)."""
    spec = PatientSpec(age=68.0, height_cm=170.4, weight_kg=75.6, sex="male", baseline_map=98.0, baseline_hr=68.0)
    eng = _make_engine(spec, hemo_overrides=hemo_overrides, concomitant_opioids=True)
    eng.give_fluid(756.0)
    for _ in range(600):
        step_headless(eng, 1.0)
    awake_map = float(eng.state.map)

    # Oral midazolam premed (~2 mg IV-equivalent pre-induction) + fentanyl 3 mcg/kg at t=60 s +
    # etomidate 0.05 mg/kg/min for 180 s starting t=180 s + roc at t=322 s + intub at t=409 s.
    eng.give_drug_bolus("midazolam", 1.5)
    for sec in range(410):
        if sec == 60:
            eng.give_drug_bolus("fentanyl", 3.0 * 75.6)
        if 180 <= sec < 360:
            eng.give_drug_bolus("etomidate", 0.05 * 75.6 / 60.0)
        if sec == 322:
            eng.give_drug_bolus("roc", 0.6 * 75.6)
            eng.set_vent_settings(rr=12, vt=0.007 * 75.6, peep=0.0, ie="1:2", mode="VCV")
            eng.set_vent_power(True)
        step_headless(eng, 1.0)
    pre_map = float(eng.state.map)
    pre_hr = float(eng.state.hr)

    eng.set_airway_mode("ETT")
    eng.set_fgf(1.0, 1.0)
    eng.set_vaporizer(1.0)
    _start_intub(eng, pulse_override)
    maps, hrs = [], []
    for _ in range(600):
        step_headless(eng, 1.0)
        maps.append(float(eng.state.map))
        hrs.append(float(eng.state.hr))
    peak_map = max(maps[:180])
    peak_hr = max(hrs[:180])
    return {
        "study": "Moller Petrun 2013 (fent 3 + etom 0.15 + sevo 1%, n=23)",
        "pre_pct": round(100.0 * (pre_map / awake_map - 1.0), 1),
        "obs_pre_pct": -13.3,
        "peak_vs_pre": round(peak_map - pre_map, 1),
        "obs_peak_vs_pre": 13.0,
        "dhr_vs_pre": round(peak_hr - pre_hr, 1),
        "obs_dhr_vs_pre": 6.0,
        "map_4m_pct": round(100.0 * (maps[239] / awake_map - 1.0), 1),
        "obs_map_4m_pct": -14.3,
        "map_5m_pct": round(100.0 * (maps[299] / awake_map - 1.0), 1),
        "obs_map_5m_pct": -18.2,
        "map_10m_pct": round(100.0 * (maps[599] / awake_map - 1.0), 1),
        "obs_map_10m_pct": -21.4,
    }


def _run_jiang_2023(
    hemo_overrides: dict[str, Any] | None,
    pulse_override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Jiang 2023 (n=25, age 30.1, Minto remi Ce 7.66 ng/mL + etomidate 0.3 mg/kg + sevo 2%)."""
    spec = PatientSpec(age=30.1, height_cm=164.6, weight_kg=60.8, sex="female", baseline_map=84.3, baseline_hr=75.8)
    eng = _make_engine(spec, hemo_overrides=hemo_overrides, concomitant_opioids=True)
    awake_map = float(eng.state.map)
    u_r = minto_ce_tci_rates(spec, [(0, 7.66)], 500)

    # t=0 remi Ce 7.66; t=120 etomidate 0.3 mg/kg over 30 s; t=180 roc 0.6 mg/kg; t=300 intubation + sevo 2%
    map_hist = []
    hr_hist = []
    for sec in range(300):
        eng.infusion_rates["remi"] = float(u_r[sec])
        if 120 <= sec < 150:
            eng.give_drug_bolus("etomidate", 0.3 * 60.8 / 30.0)
        if sec == 180:
            eng.give_drug_bolus("roc", 0.6 * 60.8)
            eng.set_vent_settings(rr=12, vt=0.45, peep=0.0, ie="1:2", mode="VCV")
            eng.set_vent_power(True)
        step_headless(eng, 1.0)
        map_hist.append(float(eng.state.map))
        hr_hist.append(float(eng.state.hr))

    t2_map = map_hist[239]  # 1 min before intubation
    t2_hr = hr_hist[239]
    eng.set_airway_mode("ETT")
    eng.set_fgf(2.0, 2.0)
    eng.set_vaporizer(2.0)
    _start_intub(eng, pulse_override)
    maps, hrs = [], []
    for sec in range(180):
        eng.infusion_rates["remi"] = float(u_r[300 + sec])
        step_headless(eng, 1.0)
        maps.append(float(eng.state.map))
        hrs.append(float(eng.state.hr))
    # 1-min NIBP sampling at +60, +120, +180 s (plus continuous peak for transparency)
    nibp_peak_map = max(maps[59], maps[119], maps[179])
    cont_peak_map = max(maps)
    peak_hr = max(hrs)
    return {
        "study": "Jiang 2023 (remi Ce 7.66 + etom 0.3, age 30, n=25)",
        "t2_pct": round(100.0 * (t2_map / awake_map - 1.0), 1),
        "obs_t2_pct": -16.5,
        "dmap_1min_nibp": round(nibp_peak_map - t2_map, 1),
        "dmap_cont_peak": round(cont_peak_map - t2_map, 1),
        "obs_dmap": 11.1,
        "dhr_peak": round(peak_hr - t2_hr, 1),
        "obs_dhr": 17.0,
    }


def _run_hao_2025(
    hemo_overrides: dict[str, Any] | None,
    pulse_override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Hao 2025 (n=25, age 70.2, continuous A-line, 0% rescue, remi Ce 6.58 + split etom 0.15+0.15 + sevo 1.5%)."""
    spec = PatientSpec(age=70.2, height_cm=163.8, weight_kg=64.9, sex="male", baseline_map=105.6, baseline_hr=73.6)
    eng = _make_engine(spec, hemo_overrides=hemo_overrides, concomitant_opioids=True)
    eng.give_fluid(325.0)
    for _ in range(300):
        step_headless(eng, 1.0)
    awake_map = float(eng.state.map)
    u_r = minto_ce_tci_rates(spec, [(0, 6.58), (300, 3.0)], 480)

    map_hist, hr_hist = [], []
    for sec in range(300):
        eng.infusion_rates["remi"] = float(u_r[sec])
        if (0 <= sec < 15) or (180 <= sec < 195):
            eng.give_drug_bolus("etomidate", 0.15 * 64.9 / 15.0)
        if sec == 60:
            eng.give_drug_bolus("roc", 0.6 * 64.9)
            eng.set_vent_settings(rr=12, vt=0.48, peep=0.0, ie="1:2", mode="VCV")
            eng.set_vent_power(True)
        step_headless(eng, 1.0)
        map_hist.append(float(eng.state.map))
        hr_hist.append(float(eng.state.hr))

    t2_map = 0.5 * (map_hist[179] + map_hist[239])
    t3_map = map_hist[299]
    t3_hr = hr_hist[299]
    eng.set_airway_mode("ETT")
    eng.set_fgf(2.0, 2.0)
    eng.set_vaporizer(1.5)
    _start_intub(eng, pulse_override)
    maps, hrs = [], []
    for sec in range(180):
        eng.infusion_rates["remi"] = float(u_r[300 + sec])
        step_headless(eng, 1.0)
        maps.append(float(eng.state.map))
        hrs.append(float(eng.state.hr))
    peak_map = max(maps)
    peak_hr = max(hrs)
    surge_map = max(1e-6, peak_map - t3_map)
    decay_3m_frac = 1.0 - (maps[179] - t3_map) / surge_map
    return {
        "study": "Hao 2025 (remi Ce 6.58 + split etom 0.3 + sevo 1.5%, age 70, n=25)",
        "t3_pct_vs_awake": round(100.0 * (t3_map / awake_map - 1.0), 1),
        "obs_t3_pct_vs_awake": -22.9,
        "dmap_vs_t3": round(peak_map - t3_map, 1),
        "obs_dmap_vs_t3": 15.2,
        "dmap_vs_t2": round(peak_map - t2_map, 1),
        "obs_dmap_vs_t2": 5.2,
        "dhr_vs_t3": round(peak_hr - t3_hr, 1),
        "obs_dhr_vs_t3": 14.9,
        "map_3m_pct_vs_awake": round(100.0 * (maps[179] / awake_map - 1.0), 1),
        "obs_map_3m_pct_vs_awake": -18.8,
        "map_surge_decayed_3m_pct": round(100.0 * decay_3m_frac, 1),
        "obs_surge_decayed_3m_pct": 72.0,
    }


def _run_admissibility_check(
    hemo_overrides: dict[str, Any] | None,
    pulse_override: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Standard clinical etomidate intubation check (ages 40 & 65: fent 2 mcg/kg + midaz 2 mg + etom 0.3 mg/kg)."""
    rows = []
    for age, bmap, bhr in ((40.0, 90.0, 72.0), (65.0, 96.0, 70.0)):
        spec = PatientSpec(age=age, height_cm=172.0, weight_kg=72.0, sex="male", baseline_map=bmap, baseline_hr=bhr)
        eng = _make_engine(spec, hemo_overrides=hemo_overrides, concomitant_opioids=True)
        awake_map = float(eng.state.map)
        eng.give_drug_bolus("midazolam", 2.0)
        eng.give_drug_bolus("fentanyl", 2.0 * 72.0)
        for sec in range(180):
            if sec == 90:
                eng.give_drug_bolus("etomidate", 0.3 * 72.0)
            if sec == 120:
                eng.give_drug_bolus("roc", 0.6 * 72.0)
                eng.set_vent_settings(rr=12, vt=0.52, peep=5.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
            step_headless(eng, 1.0)
        pre_map = float(eng.state.map)
        eng.set_airway_mode("ETT")
        eng.set_fgf(1.5, 1.5)
        eng.set_vaporizer(1.5)
        _start_intub(eng, pulse_override)
        maps = []
        for _ in range(360):
            step_headless(eng, 1.0)
            maps.append(float(eng.state.map))
        rows.append({
            "age": age,
            "awake_map": round(awake_map, 1),
            "pre_map": round(pre_map, 1),
            "peak_map": round(max(maps[:180]), 1),
            "dmap_vs_pre": round(max(maps[:180]) - pre_map, 1),
            "map_3m_vs_awake": round(maps[179] - awake_map, 1),
            "map_5m_vs_awake": round(maps[299] - awake_map, 1),
            "returns_by_5m": bool(maps[299] <= awake_map + 3.0),
        })
    return rows


def _run_stockham_1988(
    hemo_overrides: dict[str, Any] | None,
    pulse_override: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Stockham 1988 (n=60 ASA I-II, 4 arms of n=15: 0/100/250/500 mcg fentanyl + etomidate 0.3 mg/kg)."""
    arms = (
        # (label, fent_mcg, base_sbp, base_hr, obs_1m_dsbp_vs_etom, obs_max_dsbp_vs_etom, obs_1m_dhr_vs_etom)
        ("saline", 0.0, 131.0, 68.0, 46.0, 47.0, 21.0),
        ("fent_100", 100.0, 131.0, 74.0, 36.0, 36.0, 17.0),
        ("fent_250", 250.0, 135.0, 82.0, 17.0, 25.0, 25.0),
        ("fent_500", 500.0, 132.0, 84.0, 8.0, 20.0, 10.0),
    )
    rows = []
    for label, fent_mcg, base_sbp, base_hr, obs_1m_dsbp, obs_max_dsbp, obs_1m_dhr in arms:
        # Target baseline MAP from awake SBP (age 51 -> typical MAP/SBP ~0.71)
        spec = PatientSpec(
            age=51.0, height_cm=168.0, weight_kg=68.0, sex="male",
            baseline_map=round(base_sbp * 0.71, 1), baseline_hr=base_hr,
        )
        eng = _make_engine(spec, hemo_overrides=hemo_overrides, concomitant_opioids=fent_mcg > 0.0)
        if fent_mcg > 0.0:
            eng.give_drug_bolus("fentanyl", fent_mcg)
        for sec in range(360):
            if 180 <= sec < 200:
                eng.give_drug_bolus("etomidate", 0.3 * 68.0 / 20.0)
            if sec == 300:
                eng.give_drug_bolus("succinylcholine", 1.5 * 68.0)
                eng.set_vent_settings(rr=12, vt=0.50, peep=0.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
            step_headless(eng, 1.0)
            if sec == 299:
                pre_sbp = float(eng.state.sbp)
                pre_hr = float(eng.state.hr)
        eng.set_airway_mode("ETT")
        _start_intub(eng, pulse_override)
        sbps, hrs = [], []
        for _ in range(120):
            step_headless(eng, 1.0)
            sbps.append(float(eng.state.sbp))
            hrs.append(float(eng.state.hr))
        rows.append({
            "arm": label,
            "fent_mcg": fent_mcg,
            "dsbp_1m_vs_etom": round(sbps[59] - pre_sbp, 1),
            "obs_dsbp_1m_vs_etom": obs_1m_dsbp,
            "dsbp_max_vs_etom": round(max(sbps) - pre_sbp, 1),
            "obs_dsbp_max_vs_etom": obs_max_dsbp,
            "dhr_1m_vs_etom": round(hrs[59] - pre_hr, 1),
            "obs_dhr_1m_vs_etom": obs_1m_dhr,
        })
    return rows


def _run_ko_2013(
    hemo_overrides: dict[str, Any] | None,
    pulse_override: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Ko 2013 (Korean J Anesthesiol, n=90 elderly ASA I-II, 0% premed/HTN/beta-blockers, 3 arms of n=30)."""
    arms = (
        ("saline", "none", 69.6, 159.1, 59.1, 98.2, 76.3,
         {"bit": -6.0, "m1": 44.0, "m3": 22.0, "m5": 7.0}, {"m1": 45.0, "m3": 22.0}),
        ("fent_1", "fent", 69.4, 160.0, 59.4, 96.3, 75.8,
         {"bit": -8.0, "m1": 38.0, "m3": 7.0, "m5": -8.0}, {"m1": 42.0, "m3": 22.0}),
        ("remi_1_01", "remi", 68.9, 158.5, 59.0, 100.0, 77.0,
         {"bit": -16.0, "m1": 6.0, "m3": -12.0, "m5": -20.0}, {"m1": 17.0, "m3": 3.0}),
    )
    rows = []
    for label, opioid, age, height, weight, bmap, bhr, obs_map, obs_hr in arms:
        spec = PatientSpec(age=age, height_cm=height, weight_kg=weight, sex="male", baseline_map=bmap, baseline_hr=bhr)
        eng = _make_engine(spec, hemo_overrides=hemo_overrides, concomitant_opioids=opioid != "none")
        awake_map = float(eng.state.map)
        awake_hr = float(eng.state.hr)
        # t=0: opioid over 30 s (fent 1.0 mcg/kg or remi 1.0 mcg/kg + 0.1 mcg/kg/min);
        # t=60: etomidate 0.2 mg/kg over 20 s; t=90: roc 0.8 mg/kg; t=210: intubation + sevo 1.5% + 50% N2O.
        for sec in range(210):
            if opioid == "fent" and sec < 30:
                eng.give_drug_bolus("fentanyl", 1.0 * weight / 30.0)
            elif opioid == "remi":
                bol_rate = (1.0 * weight / 30.0) if sec < 30 else 0.0
                eng.infusion_rates["remi"] = bol_rate + 0.1 * weight / 60.0
            if 60 <= sec < 80:
                eng.give_drug_bolus("etomidate", 0.2 * weight / 20.0)
            if sec == 90:
                eng.give_drug_bolus("roc", 0.8 * weight)
                eng.set_vent_settings(rr=12, vt=0.45, peep=0.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
            step_headless(eng, 1.0)
        bit_map = float(eng.state.map)
        eng.set_airway_mode("ETT")
        eng.set_fgf(2.0, 0.0, n2o_l_min=2.0)
        eng.set_vaporizer(1.5)
        _start_intub(eng, pulse_override)
        maps, hrs = [], []
        for _ in range(300):
            if opioid == "remi":
                eng.infusion_rates["remi"] = 0.1 * weight / 60.0
            step_headless(eng, 1.0)
            maps.append(float(eng.state.map))
            hrs.append(float(eng.state.hr))
        # NIBP readings at IT+1, IT+3, IT+5 (average over 20-30 s cuff window ending at minute mark)
        def _pct(val: float, base: float) -> float:
            return round(100.0 * (val / base - 1.0), 1)
        m1 = float(np.mean(maps[35:60]))
        m3 = float(np.mean(maps[155:180]))
        m5 = float(np.mean(maps[275:300]))
        h1 = float(np.mean(hrs[35:60]))
        h3 = float(np.mean(hrs[155:180]))
        rows.append({
            "arm": label,
            "bit_map_pct": _pct(bit_map, awake_map),
            "obs_bit_pct": obs_map["bit"],
            "m1_map_pct": _pct(m1, awake_map),
            "obs_m1_pct": obs_map["m1"],
            "m3_map_pct": _pct(m3, awake_map),
            "obs_m3_pct": obs_map["m3"],
            "m5_map_pct": _pct(m5, awake_map),
            "obs_m5_pct": obs_map["m5"],
            "m1_hr_pct": _pct(h1, awake_hr),
            "obs_m1_hr_pct": obs_hr["m1"],
            "m3_hr_pct": _pct(h3, awake_hr),
            "obs_m3_hr_pct": obs_hr["m3"],
        })
    return rows


def evaluate_etomidate_intubation(
    *,
    hemo_overrides: dict[str, Any] | None = None,
    pulse_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if hemo_overrides is not None:
        apply_hemo_override(hemo_overrides)
    try:
        return {
            "ebert_1992": _run_ebert_1992(hemo_overrides, pulse_override),
            "stockham_1988": _run_stockham_1988(hemo_overrides, pulse_override),
            "ko_2013": _run_ko_2013(hemo_overrides, pulse_override),
            "moller_petrun_2013": _run_moller_petrun_2013(hemo_overrides, pulse_override),
            "jiang_2023": _run_jiang_2023(hemo_overrides, pulse_override),
            "hao_2025": _run_hao_2025(hemo_overrides, pulse_override),
            "admissibility": _run_admissibility_check(hemo_overrides, pulse_override),
        }
    finally:
        if hemo_overrides is not None:
            apply_hemo_override(None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hemo", type=str, default=None)
    ap.add_argument("--pulse", type=str, default=None)
    args = ap.parse_args()
    hemo = json.loads(args.hemo) if args.hemo else None
    pulse = json.loads(args.pulse) if args.pulse else None
    print(json.dumps(evaluate_etomidate_intubation(hemo_overrides=hemo, pulse_override=pulse), indent=2))


if __name__ == "__main__":
    main()
