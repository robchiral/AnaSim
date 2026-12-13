"""Head-to-head prospective clinical trials, rocuronium NMB, and computational performance benchmark.

Compares AnaSim (calibrated default & uncalibrated Su 2023 ablation), PAS 2.0 (Su & VitalDB),
and AReS (as shipped & baseline/dt-corrected) on:
1. Published controlled propofol-only, remifentanil-only, and TIVA induction trials with
   invasive/serial BP: Claeys 1988, Morley 2010, Fairfield 1991, Robinson 1997 (125 and
   200 mcg/kg/min), Sitsen 2021, Bolliger 2011, Sjøen 2023, Sjøen 2024, Poterman 2017,
   and Oh 2025.
2. Rocuronium 0.6 mg/kg onset and clinical duration (T1 >= 25%) against primary TIVA trials.
3. Standardized 60-minute TIVA wall-clock execution speed and real-time factor.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.core.state import SimulationConfig  # noqa: E402
from anasim.core.tci import TCIController  # noqa: E402
from anasim.patient.pk_models import MammillaryPK  # noqa: E402
from tests.intubation_replays import (  # noqa: E402
    POTERMAN_ARMS,
    SJOEN_2023_ARMS,
    SJOEN_ARMS,
    sjoen_delivery,
)
from validation.comparison.adapters import (  # noqa: E402
    RESULTS_DIR,
    SU_2023_HEMO_OVERRIDES,
    PatientSpec,
    import_ares,
    import_pas,
    replay_hemo_anasim,
    replay_hemo_ares,
    replay_hemo_pas,
)
from validation.vitaldb.vitaldb_replay import step_headless  # noqa: E402


def _run_tiva_trial_arm(
    spec: PatientSpec,
    u_prop: np.ndarray,
    u_remi: np.ndarray,
    *,
    eval_slice: slice,
    baseline_slice: slice | None = None,
    vent_start_s: float | None = 60.0,
    intub_s: float | None = None,
    concomitant_opioids: bool = True,
) -> dict[str, dict[str, float]]:
    """Run one controlled clinical trial arm across all six simulator configurations."""
    configs: dict[str, dict[str, np.ndarray]] = {
        "AnaSim (default)": replay_hemo_anasim(
            spec, u_prop, u_remi, vent_start_s=vent_start_s, intub_s=intub_s,
            concomitant_opioids=concomitant_opioids, maintenance_fluid_ml_hr=0.0,
        ),
        "AnaSim (Su 2023)": replay_hemo_anasim(
            spec, u_prop, u_remi, hemo_overrides=SU_2023_HEMO_OVERRIDES,
            vent_start_s=vent_start_s, intub_s=intub_s,
            concomitant_opioids=concomitant_opioids, maintenance_fluid_ml_hr=0.0,
        ),
        "PAS (Su)": replay_hemo_pas(
            spec, u_prop, u_remi, hemo_model="Su", opiate=concomitant_opioids,
        ),
        "PAS (VitalDB)": replay_hemo_pas(
            spec, u_prop, u_remi, hemo_model="VitalDB", opiate=concomitant_opioids,
            dist_profile="VitalDB" if intub_s is not None else None,
            intub_s=intub_s,
        ),
        "AReS (shipped)": replay_hemo_ares(
            spec, u_prop, u_remi, opiates=concomitant_opioids,
            intub_s=intub_s, mode="as_shipped",
        ),
        "AReS (corrected)": replay_hemo_ares(
            spec, u_prop, u_remi, opiates=concomitant_opioids,
            intub_s=intub_s, mode="corrected",
        ),
    }
    out: dict[str, dict[str, float]] = {}
    for name, res in configs.items():
        m_ref = float(np.mean(res["map"][baseline_slice])) if baseline_slice is not None else spec.baseline_map
        h_ref = float(np.mean(res["hr"][baseline_slice])) if baseline_slice is not None else spec.baseline_hr
        m_seg = res["map"][eval_slice]
        h_seg = res["hr"][eval_slice]
        # 10-s smoothed minimum for Sjøen-style nadir metrics
        if len(m_seg) >= 10:
            kernel = np.ones(10) / 10.0
            m_smooth = np.convolve(m_seg, kernel, mode="valid")
            min_map = float(np.min(m_smooth))
        else:
            min_map = float(np.min(m_seg))
        row_out = {
            "min_map": min_map,
            "end_map": float(m_seg[-1]),
            "delta_map_end": float(m_seg[-1] - m_ref),
            "pct_fall_min": float(100.0 * (min_map - m_ref) / m_ref),
            "pct_fall_end": float(100.0 * (m_seg[-1] - m_ref) / m_ref),
            "delta_hr_end": float(h_seg[-1] - h_ref),
            "pct_hr_min": float(100.0 * (float(np.min(h_seg)) - h_ref) / h_ref),
        }
        if "sbp" in res:
            s_arr = res["sbp"]
            s_ref = float(np.mean(s_arr[baseline_slice])) if baseline_slice is not None else float(s_arr[0])
            s_seg = s_arr[eval_slice]
            if len(s_seg) >= 10:
                min_sbp = float(np.min(np.convolve(s_seg, np.ones(10) / 10.0, mode="valid")))
            else:
                min_sbp = float(np.min(s_seg))
            row_out["sap_pct_fall_min"] = float(100.0 * (min_sbp - s_ref) / s_ref)
        out[name] = row_out
    return out


def _james_lbm(weight_kg: float, height_cm: float, sex: str) -> float:
    """James lean body mass (kg) used by the Schnider and Minto TCI models."""
    if sex == "male":
        return 1.1 * weight_kg - 128.0 * (weight_kg / height_cm) ** 2
    return 1.07 * weight_kg - 148.0 * (weight_kg / height_cm) ** 2


def _run_tci_schedule(
    pk: MammillaryPK,
    *,
    target_compartment: str,
    max_rate: float,
    targets: list[tuple[int, float]],
    total_s: int,
) -> np.ndarray:
    """Generate 1-s infusion rates from a Shafer-Gregg TCI controller for an arbitrary PK model."""
    ctrl = TCIController(
        pk,
        target_compartment=target_compartment,
        max_rate=max_rate,
        sampling_time=1.0,
        control_time=10.0,
    )
    u = np.zeros(total_s, dtype=float)
    t_idx = 0
    for sec in range(total_s):
        while t_idx < len(targets) and sec >= targets[t_idx][0]:
            ctrl.set_target(targets[t_idx][1])
            t_idx += 1
        rate = ctrl.step(sim_time=float(sec))
        pk.step(1.0, rate)
        u[sec] = rate
    return u


def _marsh_plasma_tci_rates(weight_kg: float, targets: list[tuple[int, float]], total_s: int) -> np.ndarray:
    """Marsh 1991 plasma-targeted propofol TCI infusion profile (mg/s) at 1-s steps."""
    v1 = 0.228 * weight_kg
    cl1 = 0.119 * v1
    cl2 = 0.112 * v1
    cl3 = 0.0419 * v1
    pk = MammillaryPK(v1=v1, v2=cl2 / 0.055, v3=cl3 / 0.0033, cl1=cl1, cl2=cl2, cl3=cl3, ke0=0.26)
    return _run_tci_schedule(
        pk,
        target_compartment="plasma",
        max_rate=1200.0 * 10.0 / 3600.0,  # 1200 mL/h of 10 mg/mL = 3.333 mg/s
        targets=targets,
        total_s=total_s,
    )


def _schnider_ce_tci_rates(spec: PatientSpec, targets: list[tuple[int, float]], total_s: int) -> np.ndarray:
    """Schnider 1998/1999 effect-site propofol TCI infusion profile (mg/s) at 1-s steps."""
    lbm = _james_lbm(spec.weight_kg, spec.height_cm, spec.sex)
    pk = MammillaryPK(
        v1=4.27,
        v2=18.9 - 0.391 * (spec.age - 53.0),
        v3=238.0,
        cl1=1.89 + 0.0456 * (spec.weight_kg - 77.0) - 0.0681 * (lbm - 59.0) + 0.0264 * (spec.height_cm - 177.0),
        cl2=1.29 - 0.024 * (spec.age - 53.0),
        cl3=0.836,
        ke0=0.456,
    )
    return _run_tci_schedule(
        pk,
        target_compartment="effect_site",
        max_rate=1200.0 * 10.0 / 3600.0,  # B. Braun Perfusor Space 1200 mL/h limit
        targets=targets,
        total_s=total_s,
    )


def _minto_ce_tci_rates(spec: PatientSpec, targets: list[tuple[int, float]], total_s: int) -> np.ndarray:
    """Minto 1997 effect-site remifentanil TCI infusion profile (ug/s) at 1-s steps."""
    lbm = _james_lbm(spec.weight_kg, spec.height_cm, spec.sex)
    pk = MammillaryPK(
        v1=5.1 - 0.0201 * (spec.age - 40.0) + 0.072 * (lbm - 55.0),
        v2=9.82 - 0.0811 * (spec.age - 40.0) + 0.108 * (lbm - 55.0),
        v3=5.42,
        cl1=2.6 - 0.0162 * (spec.age - 40.0) + 0.0191 * (lbm - 55.0),
        cl2=2.05 - 0.0301 * (spec.age - 40.0),
        cl3=0.076 - 0.00113 * (spec.age - 40.0),
        ke0=0.595 - 0.007 * (spec.age - 40.0),
    )
    return _run_tci_schedule(
        pk,
        target_compartment="effect_site",
        max_rate=6.67,  # 1200 mL/h of 20 ug/mL
        targets=targets,
        total_s=total_s,
    )


def _poterman_tci_rates(arm) -> tuple[np.ndarray, np.ndarray]:
    """Generate exact 1-s propofol/remifentanil infusion rates for Poterman 2017 (saline arm)."""
    spec = PatientSpec(age=arm.age, height_cm=arm.height, weight_kg=arm.weight, sex="male",
                       baseline_map=arm.map_t0, baseline_hr=arm.hr_t0)
    eng = SimulationEngine(
        spec.to_anasim_patient(),
        SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
    )
    eng.start()
    eng.enable_tci("propofol", 2.5)
    eng.enable_tci("remi", 8.0)
    u_p = np.zeros(600, dtype=float)
    u_r = np.zeros(600, dtype=float)
    for sec in range(600):
        if sec == 90:
            eng.set_airway_mode("ETT")
            eng.set_vent_settings(rr=12, vt=0.008 * arm.weight, peep=5.0, ie="1:2", mode="VCV")
            eng.set_vent_power(True)
        step_headless(eng, 1.0)
        u_p[sec] = float(eng.infusion_rates.get("propofol", 0.0))
        u_r[sec] = float(eng.infusion_rates.get("remi", 0.0))
    return u_p, u_r


def run_prospective_trials() -> list[dict[str, Any]]:
    """Replay verified primary-literature propofol and TIVA trials across all simulators."""
    trials: list[dict[str, Any]] = []

    # 1. Claeys 1988 (propofol-only 2 mg/kg over 30 s + 6 mg/kg/h for 30 min, age 62.4)
    # Table II: awake SAP 136 / DAP 66 (MAP 89.3) -> 30 min SAP 93 / DAP 48 (MAP 63.0, -29.5%).
    spec_claeys = PatientSpec(
        age=62.4, height_cm=168.5, weight_kg=72.1, sex="male",
        baseline_map=(136.0 + 2.0 * 66.0) / 3.0, baseline_hr=74.0,
    )
    u_p = np.zeros(1800)
    u_p[:30] = 2.0 * 72.1 / 30.0
    u_p[30:] = 6.0 * 72.1 / 3600.0
    u_r = np.zeros(1800)
    trials.append({
        "name": "Claeys 1988 (propofol-only 2 mg/kg + 6 mg/kg/h, age 62)",
        "endpoint": "MAP at 30 min (mmHg)",
        "observed": "63.0 mmHg (-29.5%)",
        "observed_val": 63.0,
        "metric_key": "end_map",
        "unit": "mmHg",
        "results": _run_tiva_trial_arm(spec_claeys, u_p, u_r, eval_slice=slice(120, 1800), concomitant_opioids=False),
    })

    # 2. Morley 2010 (propofol-only 40 mg/kg/h x 3 min -> 8 mg/kg/h, age 38, baseline MAP 97)
    # Observed max 1-min MAP fall over 15 min: -25.6% (SD 7.3).
    spec_morley = PatientSpec(age=38.0, height_cm=165.0, weight_kg=72.0, sex="female", baseline_map=97.0, baseline_hr=75.0)
    u_p = np.zeros(900)
    u_p[:180] = 40.0 * 72.0 / 3600.0
    u_p[180:] = 8.0 * 72.0 / 3600.0
    u_r = np.zeros(900)
    trials.append({
        "name": "Morley 2010 (propofol-only 40->8 mg/kg/h, age 38)",
        "endpoint": "Nadir MAP fall (%), 0-15 min",
        "observed": "-25.6% (SD 7.3)",
        "observed_val": -25.6,
        "metric_key": "pct_fall_min",
        "unit": "%",
        "results": _run_tiva_trial_arm(spec_morley, u_p, u_r, eval_slice=slice(60, 900), concomitant_opioids=False),
    })

    # 3. Fairfield 1991 (propofol-only single bolus 2.5 mg/kg over 20 s, age 23, normocapnia)
    # Table I: awake MAP 88 mmHg (95% CI 83-92) -> 5 min 67 mmHg (63-71; -23.9%).
    spec_ff = PatientSpec(age=23.0, height_cm=173.0, weight_kg=67.0, sex="male", baseline_map=88.0, baseline_hr=71.0)
    u_p_ff = np.zeros(300)
    u_p_ff[:20] = 2.5 * 67.0 / 20.0
    trials.append({
        "name": "Fairfield 1991 (propofol-only bolus 2.5 mg/kg, age 23)",
        "endpoint": "MAP at 5 min (mmHg)",
        "observed": "67.0 mmHg (-23.9%, 95% CI 63-71)",
        "observed_val": 67.0,
        "metric_key": "end_map",
        "unit": "mmHg",
        "results": _run_tiva_trial_arm(spec_ff, u_p_ff, np.zeros(300), eval_slice=slice(60, 300), concomitant_opioids=False),
    })

    # 4. Robinson 1997 (Study 2, n=6 healthy men, age 22, 74 kg, radial A-line, normocapnic PPV)
    # Propofol 2.5 mg/kg bolus + 125 and 200 mcg/kg/min for 20 min (mean ± SEM): MAP 85 ± 3 -> 69 ± 5 (-18.8%) and 66 ± 4 (-22.4%).
    spec_rob = PatientSpec(age=22.0, height_cm=176.0, weight_kg=74.0, sex="male", baseline_map=85.0, baseline_hr=64.0)
    for rate_ug_kg_min, obs_map, obs_str in (
        (125.0, 69.0, "69.0 mmHg (-18.8%, SEM 5)"),
        (200.0, 66.0, "66.0 mmHg (-22.4%, SEM 4)"),
    ):
        u_p_rob = np.zeros(1230)
        u_p_rob[:30] = 2.5 * 74.0 / 30.0
        u_p_rob[30:] = (rate_ug_kg_min / 1000.0) * 74.0 / 60.0
        trials.append({
            "name": f"Robinson 1997 (propofol-only {rate_ug_kg_min:.0f} mcg/kg/min, age 22)",
            "endpoint": "MAP at 20 min (mmHg)",
            "observed": obs_str,
            "observed_val": obs_map,
            "metric_key": "end_map",
            "unit": "mmHg",
            "results": _run_tiva_trial_arm(spec_rob, u_p_rob, np.zeros(1230), eval_slice=slice(60, 1230), concomitant_opioids=False),
        })

    # 5. Sitsen 2021 (placebo arm, n=7, age 44.9, 77.9 kg, 177.6 cm, radial A-line, no premedication/opioid)
    # Stepped Marsh plasma TCI 1.0 -> 2.5 -> 4.0 -> 6.0 mcg/mL q6 min, stop at 24 min; MAP 100 ± 20.8 -> 59 ± 10.1 mmHg mean ± SD (-41.0%).
    spec_sit = PatientSpec(age=44.9, height_cm=177.6, weight_kg=77.9, sex="male", baseline_map=100.0, baseline_hr=70.0)
    u_p_sit = _marsh_plasma_tci_rates(77.9, [(0, 1.0), (360, 2.5), (720, 4.0), (1080, 6.0), (1440, 0.0)], 1800)
    trials.append({
        "name": "Sitsen 2021 (propofol-only Marsh TCI 1->6 mcg/mL, age 45)",
        "endpoint": "Nadir MAP fall (%), 0-30 min",
        "observed": "-41.0% (59 +/- 10.1 mmHg)",
        "observed_val": -41.0,
        "metric_key": "pct_fall_min",
        "unit": "%",
        "results": _run_tiva_trial_arm(
            spec_sit, u_p_sit, np.zeros(1800),
            eval_slice=slice(60, 1800), vent_start_s=720.0, concomitant_opioids=False,
        ),
    })

    # 6. Bolliger 2011 (n=12 ASA I, median age 26, 64 kg, 169 cm, 7F/5M, spontaneously breathing, no propofol)
    # Stepwise Minto remifentanil Ce 0.5 -> 1.0 -> 1.5 -> 2.0 ng/mL (0.08-0.09 mcg/kg/min); Table 2 MAP 79 -> 82 (+3.0 mmHg, P=0.27).
    spec_bol = PatientSpec(age=26.0, height_cm=169.0, weight_kg=64.0, sex="female", baseline_map=79.0, baseline_hr=60.0)
    u_r_bol = _minto_ce_tci_rates(spec_bol, [(0, 0.5), (180, 1.0), (360, 1.5), (540, 2.0)], 1200)
    trials.append({
        "name": "Bolliger 2011 (remifentanil-only Minto Ce 2.0 ng/mL, age 26)",
        "endpoint": "dMAP at steady state (mmHg)",
        "observed": "+3.0 mmHg (79->82, NS)",
        "observed_val": 3.0,
        "metric_key": "delta_map_end",
        "unit": "mmHg",
        "results": _run_tiva_trial_arm(
            spec_bol, np.zeros(1200), u_r_bol,
            eval_slice=slice(60, 1200), vent_start_s=None, concomitant_opioids=True,
        ),
    })

    # 7. Sjøen 2023 (high-dose arm: propofol 2.74 mg/kg + remifentanil ~2.0 mcg/kg)
    # Observed SAP nadir change -36% (baseline 95-145 s pre-bolus to 150-450 s min).
    arm23 = SJOEN_2023_ARMS[1]
    switch23 = next(float(s) for s in range(5, 300) if sjoen_delivery(arm23, s, 1.0)[:, 0].sum() / arm23.weight >= arm23.propofol_mg_kg)
    rates23 = sjoen_delivery(arm23, switch23, 1.0)
    spec_s23 = PatientSpec(age=arm23.age, height_cm=arm23.height, weight_kg=arm23.weight, sex="female",
                           baseline_map=(130.0 + 2.0 * 75.0) / 3.0, baseline_hr=68.0)
    trials.append({
        "name": "Sjøen 2023 high-dose (propofol 2.7 mg/kg + remifentanil)",
        "endpoint": "Nadir MAP fall (%), pre-intub",
        "observed": "-36% (SAP)",
        "observed_val": -36.0,
        "metric_key": "pct_fall_min",
        "unit": "%",
        "results": _run_tiva_trial_arm(
            spec_s23, rates23[:, 0], rates23[:, 1],
            eval_slice=slice(150, 450), baseline_slice=slice(95, 145),
            vent_start_s=210.0, concomitant_opioids=True,
        ),
    })

    # 8. Sjøen 2024 (middle arm: propofol 1.8 mg/kg + remifentanil Ce 4 ng/mL)
    # Observed SAP nadir change -32%.
    arm24 = SJOEN_ARMS[1]
    switch24 = next(float(s) for s in range(5, 300) if sjoen_delivery(arm24, s, 1.0)[:, 0].sum() / arm24.weight >= arm24.propofol_mg_kg)
    rates24 = sjoen_delivery(arm24, switch24, 1.0)
    spec_s24 = PatientSpec(age=arm24.age, height_cm=arm24.height, weight_kg=arm24.weight, sex="female",
                           baseline_map=(130.0 + 2.0 * 75.0) / 3.0, baseline_hr=68.0)
    trials.append({
        "name": "Sjøen 2024 (propofol 1.8 mg/kg + remifentanil Ce 4 ng/mL)",
        "endpoint": "Nadir MAP fall (%), pre-intub",
        "observed": "-32% (SAP)",
        "observed_val": -32.0,
        "metric_key": "pct_fall_min",
        "unit": "%",
        "results": _run_tiva_trial_arm(
            spec_s24, rates24[:, 0], rates24[:, 1],
            eval_slice=slice(150, 450), baseline_slice=slice(95, 145),
            vent_start_s=210.0, concomitant_opioids=True,
        ),
    })

    # 9. Poterman 2017 (saline arm: propofol Ce 2.5 + remifentanil Ce 8, intubation at 4 min)
    # Table 2: MAP change at 10 min = -37 mmHg (IQR -41 to -31) from baseline 112 mmHg.
    arm_pot = POTERMAN_ARMS["saline"]
    u_p_pot, u_r_pot = _poterman_tci_rates(arm_pot)
    spec_pot = PatientSpec(age=arm_pot.age, height_cm=arm_pot.height, weight_kg=arm_pot.weight, sex="male",
                           baseline_map=arm_pot.map_t0, baseline_hr=arm_pot.hr_t0)
    trials.append({
        "name": "Poterman 2017 (propofol Ce 2.5 + remifentanil Ce 8, 10 min)",
        "endpoint": "dMAP at 10 min (mmHg)",
        "observed": "-37 mmHg (IQR -41 to -31)",
        "observed_val": -37.0,
        "metric_key": "delta_map_end",
        "unit": "mmHg",
        "results": _run_tiva_trial_arm(
            spec_pot, u_p_pot, u_r_pot,
            eval_slice=slice(60, 600), vent_start_s=90.0, intub_s=240.0, concomitant_opioids=True,
        ),
    })

    # 10. Oh 2025 (propofol TCI arm, n=209 elderly >=65 yr, median age 73, 64.2 kg, 162.6 cm, 68.4% male)
    # Schnider propofol Ce 3.5 mcg/mL + Minto remifentanil Ce 2->3 ng/mL after LOC; median 6.2 min (372 s) and
    # 96.1 mg cumulative propofol to intubation (Schnider controller delivers 95.1 mg). Pre-intubation MAP -25.8 ± 10.1% (mean ± SD).
    spec_oh = PatientSpec(age=73.0, height_cm=162.6, weight_kg=64.2, sex="male", baseline_map=92.0, baseline_hr=72.0)
    u_p_oh = _schnider_ce_tci_rates(spec_oh, [(0, 3.5)], 372)
    u_r_oh = _minto_ce_tci_rates(spec_oh, [(120, 2.0), (210, 3.0)], 372)
    trials.append({
        "name": "Oh 2025 (Schnider propofol Ce 3.5 + Minto remi Ce 2->3, age 73)",
        "endpoint": "Pre-intub MAP change (%), 6.2 min",
        "observed": "-25.8% (SD 10.1, n=209)",
        "observed_val": -25.8,
        "metric_key": "pct_fall_end",
        "unit": "%",
        "results": _run_tiva_trial_arm(
            spec_oh, u_p_oh, u_r_oh,
            eval_slice=slice(60, 372), vent_start_s=150.0, concomitant_opioids=True,
        ),
    })

    return trials


# ---------------------------------------------------------------------------
# 2. Rocuronium 0.6 mg/kg NMB onset & clinical duration (AnaSim vs PAS vs AReS)
# ---------------------------------------------------------------------------

def run_rocuronium_benchmark() -> list[dict[str, Any]]:
    """Compare rocuronium 0.6 mg/kg IV bolus onset & recovery under TIVA across simulators."""
    spec = PatientSpec(age=45.0, height_cm=175.0, weight_kg=75.0, sex="male")
    dose_mg = 0.6 * spec.weight_kg
    dur_s = 5400
    rows: list[dict[str, Any]] = []

    eng = SimulationEngine(
        spec.to_anasim_patient(),
        SimulationConfig(mode="steady_state", maint_type="tiva", dt=1.0, rng_seed=1),
    )
    eng.start()
    eng.give_drug_bolus("roc", dose_mg)
    t_on, t_25, t_tof70, t_tof90 = None, None, None, None
    max_ce = 0.0
    for sec in range(1, dur_s + 1):
        step_headless(eng, 1.0)
        max_ce = max(max_ce, float(eng.state.roc_ce))
        if t_on is None and eng.state.twitch <= 10.0:
            t_on = sec
        if sec > 300 and t_25 is None and eng.state.twitch >= 25.0:
            t_25 = sec
        if sec > 300 and t_tof70 is None and eng.state.tof >= 70.0:
            t_tof70 = sec
        if sec > 300 and t_tof90 is None and eng.state.tof >= 90.0:
            t_tof90 = sec
    rows.append({
        "model": "AnaSim (Kleijn, TIVA)",
        "output_type": "Continuous T1 & TOF (%)",
        "max_ce_ug_ml": round(max_ce, 2),
        "onset_s": t_on,
        "dur_t25_min": round(t_25 / 60.0, 1) if t_25 else None,
        "tof70_min": round(t_tof70 / 60.0, 1) if t_tof70 else None,
        "tof90_min": round(t_tof90 / 60.0, 1) if t_tof90 else None,
    })

    pas = import_pas()
    u_roc = np.zeros(dur_s, dtype=float)
    u_roc[:5] = dose_mg / 5.0
    for rmod in ("Wierda", "Szenohradszky"):
        pk = pas["CompartmentModel"](spec.pas_char, spec.pas_lbm, drug="Rocuronium", model=rmod, ts=1.0)
        tof_m = pas["TOF_model"](spec.pas_char, drug="Rocuronium", hill_model=rmod)
        xr = pk.full_sim(u_roc)
        t1 = tof_m.compute_tof(xr[3, :])
        idx_on = np.flatnonzero(t1 <= 10.0)
        idx_25 = np.flatnonzero((np.arange(dur_s) > 300) & (t1 >= 25.0))
        idx_70 = np.flatnonzero((np.arange(dur_s) > 300) & (t1 >= 70.0))
        idx_90 = np.flatnonzero((np.arange(dur_s) > 300) & (t1 >= 90.0))
        rows.append({
            "model": f"PAS 2.0 ({rmod})",
            "output_type": "Continuous T1/T0 (%)",
            "max_ce_ug_ml": round(float(xr[3].max()), 2),
            "onset_s": int(idx_on[0]) if len(idx_on) else None,
            "dur_t25_min": round(float(idx_25[0]) / 60.0, 1) if len(idx_25) else None,
            "tof70_min": round(float(idx_70[0]) / 60.0, 1) if len(idx_70) else None,
            "tof90_min": round(float(idx_90[0]) / 60.0, 1) if len(idx_90) else None,
        })

    ares = import_ares()
    sim = ares["Simulator"]()
    sim.init_simulation_from_data(
        spec.ares_data,
        t_sim=dur_s,
        t_s=5,
        opiates=False,
        blood_sampling=ares["BloodSampling"].ARTERIAL,
        pk_models={"prop": ares["Model"].ELEVELD, "remi": ares["Model"].MINTO, "rocu": ares["Model"].DAHE},
        pd_models={"prop": ares["Model"].ELEVELD, "remi": ares["Model"].MINTO},
        interaction=ares["Interaction"].NO_INTERACTION,
        doh_measure=ares["DoHMeasure"].BIS,
    )
    for k in range(dur_s // 5):
        sim.one_step_simulation(0.0, 0.0, 0.0, dose_mg / 5.0 if k == 0 else 0.0)
    h = sim.get_patient_state_history()
    p_deep = np.asarray(h["NMB_m1"]) + np.asarray(h["NMB_m2"]) + np.asarray(h["NMB_m3"])
    deep_idx = np.flatnonzero(p_deep >= 0.5)
    rows.append({
        "model": "AReS (De Haes / Couto)",
        "output_type": "Categorical P(m0..m3)",
        "max_ce_ug_ml": round(float(np.max(h["ce_rocu"])), 2),
        "onset_s": int(deep_idx[0]) if len(deep_idx) else None,
        "dur_t25_min": round(float(deep_idx[-1]) / 60.0, 1) if len(deep_idx) else None,
        "tof70_min": None,
        "tof90_min": None,
        "note": "P(deep+profound >= 0.5)",
    })
    return rows


# ---------------------------------------------------------------------------
# 3. Computational performance benchmark (60-min TIVA simulation)
# ---------------------------------------------------------------------------

def run_performance_benchmark(repeats: int = 3) -> list[dict[str, Any]]:
    sim_s = 3600
    spec = PatientSpec(age=45.0, height_cm=175.0, weight_kg=75.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    u_p = np.zeros(sim_s, dtype=float)
    u_p[:20] = 2.0 * 75.0 / 20.0
    u_p[20:] = 6.0 * 75.0 / 3600.0
    u_r = np.full(sim_s, 0.15 * 75.0 / 60.0)
    u_n = np.zeros(sim_s, dtype=float)
    u_n[1200:2400] = 3.0 / 60.0

    def _bench(fn) -> tuple[float, float]:
        times = []
        for _ in range(repeats):
            t0 = perf_counter()
            fn()
            times.append(perf_counter() - t0)
        med = float(np.median(times))
        return med, sim_s / med

    results: list[dict[str, Any]] = []

    sec, rtf = _bench(lambda: replay_hemo_anasim(spec, u_p, u_r, u_nore_ug_s=u_n, dt=1.0, vent_start_s=60.0))
    results.append({"simulator": "AnaSim (full multi-system engine, headless, dt=1 s)", "wall_s": sec, "rtf": rtf})

    def _ana_monitors():
        eng = SimulationEngine(spec.to_anasim_patient(), SimulationConfig(mode="awake", dt=1.0, rng_seed=1))
        eng.start()
        for t in range(sim_s):
            if t == 60:
                eng.set_airway_mode("ETT")
                eng.set_vent_settings(rr=12, vt=0.55, peep=5.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
            eng.infusion_rates["propofol"] = float(u_p[t])
            eng.infusion_rates["remi"] = float(u_r[t])
            eng.infusion_rates["nore"] = float(u_n[t])
            eng.step(1.0)

    sec, rtf = _bench(_ana_monitors)
    results.append({"simulator": "AnaSim (full engine + 100 Hz monitor waveforms, dt=1 s)", "wall_s": sec, "rtf": rtf})

    sec, rtf = _bench(lambda: replay_hemo_pas(spec, u_p, u_r, u_nore_ug_s=u_n, dt=1.0, hemo_model="Su"))
    results.append({"simulator": "PAS 2.0 (PK + Su hemo full_sim, dt=1 s)", "wall_s": sec, "rtf": rtf})

    sec, rtf = _bench(lambda: replay_hemo_ares(spec, u_p, u_r, u_nore_ug_s=u_n, dt=1.0, mode="as_shipped", t_s=5))
    results.append({"simulator": "AReS (as shipped Simulator, t_s=5 s)", "wall_s": sec, "rtf": rtf})

    return results


def _render_report(
    trials: list[dict[str, Any]],
    nmb_rows: list[dict[str, Any]],
    perf_rows: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        "# Head-to-head prospective clinical trials, NMB, and performance benchmark",
        "",
        f"Generated {date}.",
        "",
        "## 1. Controlled prospective propofol, remifentanil, and TIVA induction trials",
        "",
        "Compares calibrated AnaSim, uncalibrated AnaSim (Su 2023), PAS 2.0 (Su), PAS 2.0 (VitalDB),",
        "and AReS (as shipped and baseline/dt-corrected) on primary-literature propofol-only trials",
        "(directly testing whether VitalDB tuning preserves unstimulated propofol hypotension),",
        "remifentanil-only hemodynamic stability, and propofol-remifentanil TIVA induction trials.",
        "",
        "| Trial | Endpoint | Observed | AnaSim (default) | AnaSim (Su 2023) | PAS (Su) | PAS (VitalDB) | AReS (shipped) | AReS (corrected) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    model_order = [
        "AnaSim (default)",
        "AnaSim (Su 2023)",
        "PAS (Su)",
        "PAS (VitalDB)",
        "AReS (shipped)",
        "AReS (corrected)",
    ]
    for tr in trials:
        mk = tr["metric_key"]
        unit = tr["unit"]
        cells = []
        for m in model_order:
            v = tr["results"][m][mk]
            sap = tr["results"][m].get("sap_pct_fall_min")
            if unit == "%" and "(SAP)" in tr["observed"] and sap is not None:
                cells.append(f"{sap:+.1f}% SAP ({v:+.1f}% MAP)")
            elif unit == "%":
                cells.append(f"{v:+.1f}%")
            elif mk.startswith("delta_"):
                cells.append(f"{v:+.1f} mmHg")
            else:
                cells.append(f"{v:.1f} mmHg")
        lines.append(f"| {tr['name']} | {tr['endpoint']} | {tr['observed']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 2. Rocuronium 0.6 mg/kg (2x ED95) onset and clinical duration under TIVA",
        "",
        "Reference adult TIVA ranges: onset to T1 <= 10% ~60-90 s; clinical duration to T1 >= 25% ~30-42 min",
        "(Wierda 1991; van Miert 1997; Lowry 1998).",
        "",
        "| Simulator / Model | Output | Peak Ce (ug/mL) | Onset <=10% (s) | Duration T1>=25% (min) | TOF>=70% (min) | TOF>=90% (min) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in nmb_rows:
        on_s = str(r["onset_s"]) if r["onset_s"] is not None else "-"
        d25 = f"{r['dur_t25_min']:.1f}" if r["dur_t25_min"] is not None else "-"
        t70 = f"{r['tof70_min']:.1f}" if r["tof70_min"] is not None else "-"
        t90 = f"{r['tof90_min']:.1f}" if r["tof90_min"] is not None else "-"
        note = f" ({r['note']})" if r.get("note") else ""
        lines.append(f"| {r['model']}{note} | {r['output_type']} | {r['max_ce_ug_ml']:.2f} | {on_s} | {d25} | {t70} | {t90} |")

    lines += [
        "",
        "## 3. Computational performance (60-minute TIVA patient simulation)",
        "",
        "| Simulator configuration | Wall-clock time (s) | Real-time factor (x) |",
        "|---|---:|---:|",
    ]
    for r in perf_rows:
        lines.append(f"| {r['simulator']} | {r['wall_s']:.3f} | {r['rtf']:.0f}x |")
    lines.append("")

    payload = {
        "generated": date,
        "prospective_trials": trials,
        "rocuronium_nmb": nmb_rows,
        "performance": perf_rows,
    }
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    trials = run_prospective_trials()
    nmb_rows = run_rocuronium_benchmark()
    perf_rows = run_performance_benchmark(repeats=args.repeats)

    args.output.mkdir(parents=True, exist_ok=True)
    md, payload = _render_report(trials, nmb_rows, perf_rows)
    (args.output / "compare_trials_and_perf.md").write_text(md, encoding="utf-8")
    (args.output / "compare_trials_and_perf.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
