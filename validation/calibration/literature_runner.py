"""Unified primary-literature benchmark runner (25 TIVA studies / 36 arms + 9 sevoflurane studies / 14 endpoints).

Provides protocol-matched replays, frozen VitalDB measurement-noise operators, and discrepancy-aware scoring:
- Exact protocol replays (airway mode, PEEP, preloads, TCI models, timing).
- Fixed VitalDB empirical measurement-noise operators (from validation/calibration/results/vitaldb_bp_noise.json
  and vitaldb_art_sbp_residuals.npz) for Morley 2010 (1-min NIBP + cuff SD, single baseline),
  Sjøen 2023/2024/2026 (10-s window / 5-s slide + empirical detrended ART_SBP residuals),
  Sitsen 2021 (1-min arterial MAP averages), and Poterman 2017 (30-s running median at T10).
- Standardized discrepancy-aware z statistics at tau = 3 (with tau = 0, 5 sensitivity),
  weighted residual tau_hat, trial-weighted J_TIVA_lit and J_sevo_lit, and lab-cluster sensitivity.
- Fast parallel AnaSim-only execution with arbitrary HemodynamicConfig overrides.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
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
    SJOEN_2023_ARMS,
    SJOEN_ARMS,
    PlasmaTCI,
    SjoenArm,
    sjoen_delivery,
)
from validation.comparison.adapters import (  # noqa: E402
    SU_2023_HEMO_OVERRIDES,
    PatientSpec,
    replay_hemo_anasim,
)
from validation.stats import sanitize_json, utc_date  # noqa: E402
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    INTUBATION_PROFILE,
    hemo_override_context,
    step_headless,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
NOISE_JSON = RESULTS_DIR / "vitaldb_bp_noise.json"
ART_NPZ = RESULTS_DIR / "vitaldb_art_sbp_residuals.npz"

TAU_PRIMARY = 3.0
NOISE_DRAWS = 2000
NOISE_SEED = 20261217


# ---------------------------------------------------------------------------
# 1. Empirical VitalDB noise loader & endpoint operators (shared across simulators)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def load_vitaldb_noise() -> dict[str, Any]:
    """Load frozen empirical VitalDB cuff and arterial SBP/MAP noise artifacts."""
    meta = json.loads(NOISE_JSON.read_text(encoding="utf-8"))
    npz = np.load(ART_NPZ)
    return {
        "cuff_within_sd": float(meta["cuff_vs_art_40s"]["combined"]["within_patient_sd_mmhg"]),
        "cuff_within_slope": float(meta["cuff_vs_art_40s"]["level_slope_60_110"]["within_patient_slope_per_mmhg"]),
        "art_sbp_pre_bw60": np.asarray(npz["pre_sbp_res_bw60"], dtype=float),
        "art_sbp_pre_bw90": np.asarray(npz["pre_sbp_res_bw90"], dtype=float),
        "art_sbp_pre_bw120": np.asarray(npz["pre_sbp_res_bw120"], dtype=float),
        "art_sbp_maint_bw90": np.asarray(npz["maint_sbp_res_bw90"], dtype=float),
        "art_map_pre_bw90": np.asarray(npz["pre_map_res_bw90"], dtype=float),
        "art_map_1min_sd": float(meta["arterial_sbp_noise_pre_incision"]["bw_90s"]["map_1min_avg_sd_mmhg"]),
    }


def morley_nadir_operator(
    map_trace: np.ndarray,
    base_map: float,
    *,
    cuff_sd: float,
    level_slope: float = 0.0,
    n_draws: int = NOISE_DRAWS,
    seed: int = NOISE_SEED,
) -> dict[str, float]:
    """1-min oscillometric NIBP sampling over 0-15 min with single baseline and reading-to-reading noise."""
    sample_idx = np.arange(60, min(len(map_trace), 901), 60)
    cuff_true = np.asarray(map_trace[sample_idx], dtype=float)
    # Apply optional within-patient level-dependent cuff bias relative to pre-induction baseline.
    cuff_shifted = cuff_true + level_slope * (cuff_true - base_map)
    smooth_pct = float(100.0 * (np.min(cuff_true) / base_map - 1.0))
    if cuff_sd <= 0.0:
        return {"pct": float(100.0 * (np.min(cuff_shifted) / base_map - 1.0)), "smooth_pct": smooth_pct}
    rng = np.random.default_rng(seed)
    noisy_readings = cuff_shifted[None, :] + rng.normal(0.0, cuff_sd, size=(n_draws, len(sample_idx)))
    noisy_base = np.maximum(30.0, base_map + rng.normal(0.0, cuff_sd, size=n_draws))
    nadir_pct = 100.0 * (noisy_readings.min(axis=1) / noisy_base - 1.0)
    return {
        "pct": float(np.mean(nadir_pct)),
        "smooth_pct": smooth_pct,
        "noise_sd_pct": float(np.std(nadir_pct, ddof=1)),
    }


def sjoen_nadir_operator(
    bp_trace: np.ndarray,
    base_slice: slice,
    eval_slice: slice,
    *,
    art_residuals: np.ndarray | None,
    n_draws: int = NOISE_DRAWS,
    seed: int = NOISE_SEED,
) -> dict[str, float]:
    """10-s sliding mean with 5-s stride over eval_slice relative to 55-5 s pre-bolus mean.

    Adds empirical detrended VitalDB 360-s ART_SBP residual segments preserving short-lag autocorrelation.
    """
    base_seg = np.asarray(bp_trace[base_slice], dtype=float)
    eval_seg = np.asarray(bp_trace[eval_slice], dtype=float)
    base_mean = float(np.mean(base_seg))
    smooth_win = np.convolve(eval_seg, np.ones(10) / 10.0, mode="valid")[::5]
    smooth_pct = float(100.0 * (float(np.min(smooth_win)) / base_mean - 1.0))
    if art_residuals is None or len(art_residuals) == 0:
        return {"pct": smooth_pct, "smooth_pct": smooth_pct}

    rng = np.random.default_rng(seed)
    n_seg = len(art_residuals)
    idx = rng.integers(0, n_seg, size=n_draws)
    # Center each empirical residual segment over the full 360 s so zero-mean holds exactly.
    segs = art_residuals[idx]
    segs = segs - segs.mean(axis=1, keepdims=True)
    # Randomly flip sign (symmetric stationary noise) to double effective sample diversity.
    signs = rng.choice((-1.0, 1.0), size=(n_draws, 1))
    segs = segs * signs

    nb = len(base_seg)
    ne = len(eval_seg)
    seg_len = segs.shape[1]
    if 5 + nb > seg_len or 60 + ne > seg_len:
        raise ValueError(
            f"sjoen_nadir_operator slice exceeds residual segment length {seg_len}: "
            f"base={nb} (need <= {seg_len - 5}), eval={ne} (need <= {seg_len - 60})"
        )
    noisy_base = (base_seg[None, :] + segs[:, 5 : 5 + nb]).mean(axis=1)
    noisy_eval = eval_seg[None, :] + segs[:, 60 : 60 + ne]
    win10 = np.lib.stride_tricks.sliding_window_view(noisy_eval, 10, axis=1).mean(axis=2)[:, ::5]
    nadir_pct = 100.0 * (win10.min(axis=1) / noisy_base - 1.0)
    return {
        "pct": float(np.mean(nadir_pct)),
        "smooth_pct": smooth_pct,
        "noise_sd_pct": float(np.std(nadir_pct, ddof=1)),
    }


def sitsen_1min_nadir_operator(
    map_trace: np.ndarray,
    base_map: float,
    *,
    art_1min_sd: float = 0.0,
    n_draws: int = NOISE_DRAWS,
    seed: int = NOISE_SEED,
) -> dict[str, float]:
    """Nadir of 1-min Vigileo arterial MAP averages over 0-35 min."""
    n_min = len(map_trace) // 60
    mins = np.asarray(map_trace[: n_min * 60], dtype=float).reshape(n_min, 60).mean(axis=1)
    smooth_pct = float(100.0 * (float(np.min(mins)) / base_map - 1.0))
    if art_1min_sd <= 0.0:
        return {"pct": smooth_pct, "smooth_pct": smooth_pct}
    rng = np.random.default_rng(seed)
    noisy = mins[None, :] + rng.normal(0.0, art_1min_sd, size=(n_draws, n_min))
    noisy_base = np.maximum(30.0, base_map + rng.normal(0.0, art_1min_sd, size=n_draws))
    nadir_pct = 100.0 * (noisy.min(axis=1) / noisy_base - 1.0)
    return {"pct": float(np.mean(nadir_pct)), "smooth_pct": smooth_pct}


# ---------------------------------------------------------------------------
# 2. TCI and patient calibration helpers
# ---------------------------------------------------------------------------

def _james_lbm(weight_kg: float, height_cm: float, sex: str) -> float:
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


def marsh_plasma_tci_rates(
    weight_kg: float,
    targets: list[tuple[int, float]],
    total_s: int,
    *,
    max_rate_mg_s: float = 1200.0 * 10.0 / 3600.0,
) -> np.ndarray:
    v1 = 0.228 * weight_kg
    cl1 = 0.119 * v1
    cl2 = 0.112 * v1
    cl3 = 0.0419 * v1
    pk = MammillaryPK(v1=v1, v2=cl2 / 0.055, v3=cl3 / 0.0033, cl1=cl1, cl2=cl2, cl3=cl3, ke0=0.26)
    return _run_tci_schedule(
        pk, target_compartment="plasma", max_rate=max_rate_mg_s, targets=targets, total_s=total_s,
    )


def marsh_ce_tci_rates(
    weight_kg: float,
    targets: list[tuple[int, float]],
    total_s: int,
    *,
    ke0: float = 0.638,
) -> np.ndarray:
    """Marsh 1991 effect-site TCI (Guignard 2000 uses ke0 = 0.638/min in Rugloop)."""
    v1 = 0.228 * weight_kg
    cl1 = 0.119 * v1
    cl2 = 0.112 * v1
    cl3 = 0.0419 * v1
    pk = MammillaryPK(v1=v1, v2=cl2 / 0.055, v3=cl3 / 0.0033, cl1=cl1, cl2=cl2, cl3=cl3, ke0=ke0)
    return _run_tci_schedule(
        pk, target_compartment="effect_site", max_rate=1200.0 * 10.0 / 3600.0, targets=targets, total_s=total_s,
    )


def schnider_ce_tci_rates(spec: PatientSpec, targets: list[tuple[int, float]], total_s: int) -> np.ndarray:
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
        pk, target_compartment="effect_site", max_rate=1200.0 * 10.0 / 3600.0, targets=targets, total_s=total_s,
    )


def minto_ce_tci_rates(
    spec: PatientSpec,
    targets: list[tuple[int, float]],
    total_s: int,
    *,
    ke0: float | None = None,
) -> np.ndarray:
    lbm = _james_lbm(spec.weight_kg, spec.height_cm, spec.sex)
    pk = MammillaryPK(
        v1=5.1 - 0.0201 * (spec.age - 40.0) + 0.072 * (lbm - 55.0),
        v2=9.82 - 0.0811 * (spec.age - 40.0) + 0.108 * (lbm - 55.0),
        v3=5.42,
        cl1=2.6 - 0.0162 * (spec.age - 40.0) + 0.0191 * (lbm - 55.0),
        cl2=2.05 - 0.0301 * (spec.age - 40.0),
        cl3=0.076 - 0.00113 * (spec.age - 40.0),
        ke0=(0.595 - 0.007 * (spec.age - 40.0)) if ke0 is None else ke0,
    )
    return _run_tci_schedule(
        pk, target_compartment="effect_site", max_rate=6.67, targets=targets, total_s=total_s,
    )


def _find_first_switch(lo: int, hi: int, predicate) -> int:
    """Binary search the smallest integer s in [lo, hi) satisfying a monotone predicate."""
    left, right = lo, hi
    while left < right:
        mid = (left + right) // 2
        if predicate(mid):
            right = mid
        else:
            left = mid + 1
    if left >= hi:
        raise StopIteration
    return left


def sjoen_2023_stepdown_delivery(arm: SjoenArm, switch_s: float, dt: float = 1.0) -> np.ndarray:
    """Inferred Sjøen 2023 Marsh/Minto TCI schedule: 150 s at 1/1, then propofol target->2 and remi 8->5 at LOC.

    Sjøen 2023 explicitly states reducing propofol to 2 mcg/mL at apnea/LOC and reports
    5 ng/mL as the maximal remifentanil effect-site concentration without explicitly stating
    the 8->5 plasma-target stepdown (explicitly documented in Sjøen 2026). Unscaled 1->8->5
    simultaneously matches both Table 1 sedation (0.21/0.22 vs 0.20/0.22 mcg/kg) and total
    remifentanil doses (1.85/1.94 vs 1.90/2.00 mcg/kg).
    """
    lbm = 1.07 * arm.weight - 148.0 * (arm.weight / arm.height) ** 2
    v1 = 5.1 - 0.0201 * (arm.age - 40.0) + 0.072 * (lbm - 55.0)
    v2 = 9.82 - 0.0811 * (arm.age - 40.0) + 0.108 * (lbm - 55.0)
    cl1 = 2.6 - 0.0162 * (arm.age - 40.0) + 0.0191 * (lbm - 55.0)
    cl2 = 2.05 - 0.0301 * (arm.age - 40.0)
    cl3 = 0.076 - 0.00113 * (arm.age - 40.0)
    prop = PlasmaTCI(0.228 * arm.weight, 0.119, 0.112, 0.0419, 0.055, 0.0033, 1200.0 / 3600.0 * 10.0, dt)
    remi = PlasmaTCI(v1, cl1 / v1, cl2 / v1, cl3 / v1, cl2 / v2, cl3 / 5.42, 1200.0 / 3600.0 * 50.0, dt)
    n_steps = round(450.0 / dt)
    out = np.zeros((n_steps, 2), dtype=float)
    for index in range(n_steps):
        t_s = index * dt
        pt = 1.0 if t_s < 150.0 else (arm.propofol_target if t_s < 150.0 + switch_s else 2.0)
        rt = 1.0 if t_s < 150.0 else (arm.remifentanil_target if t_s < 150.0 + switch_s else 5.0)
        out[index, 0] = arm.propofol_factor * prop.step(pt)
        out[index, 1] = remi.step(rt)
    return out


def sjoen_2026_delivery(age: float, weight: float, height: float, propofol_mg_kg: float = 1.79) -> np.ndarray:
    """Sjøen 2026 placebo arm: 150 s at 1/1, then propofol 6->2 mcg/mL and remi 8->5 ng/mL at LOC (435 s)."""
    lbm = 1.07 * weight - 148.0 * (weight / height) ** 2
    v1 = 5.1 - 0.0201 * (age - 40.0) + 0.072 * (lbm - 55.0)
    v2 = 9.82 - 0.0811 * (age - 40.0) + 0.108 * (lbm - 55.0)
    cl1 = 2.6 - 0.0162 * (age - 40.0) + 0.0191 * (lbm - 55.0)
    cl2 = 2.05 - 0.0301 * (age - 40.0)
    cl3 = 0.076 - 0.00113 * (age - 40.0)

    def _run(switch_s: int) -> np.ndarray:
        prop = PlasmaTCI(0.228 * weight, 0.119, 0.112, 0.0419, 0.055, 0.0033, 1200.0 / 3600.0 * 10.0, 1.0)
        remi = PlasmaTCI(v1, cl1 / v1, cl2 / v1, cl3 / v1, cl2 / v2, cl3 / 5.42, 1200.0 / 3600.0 * 50.0, 1.0)
        out = np.zeros((435, 2), dtype=float)
        for sec in range(435):
            pt = 1.0 if sec < 150 else (6.0 if sec < 150 + switch_s else 2.0)
            rt = 1.0 if sec < 150 else (8.0 if sec < 150 + switch_s else 5.0)
            out[sec, 0] = prop.step(pt)
            out[sec, 1] = remi.step(rt)
        return out

    sw = _find_first_switch(5, 280, lambda s: _run(s)[:, 0].sum() / weight >= propofol_mg_kg)
    return _run(sw)


def _baseline_map_for_sbp(age: float, height_cm: float, weight_kg: float, sex: str, target_sbp: float, baseline_hr: float) -> float:
    """Solve initial baseline_map so AnaSim's awake state.sbp matches an SBP-only study's baseline."""
    guess = target_sbp * 0.72
    with hemo_override_context(None):
        for _ in range(3):
            spec = PatientSpec(age=age, height_cm=height_cm, weight_kg=weight_kg, sex=sex, baseline_map=guess, baseline_hr=baseline_hr)
            eng = SimulationEngine(spec.to_anasim_patient(), SimulationConfig(mode="awake", dt=1.0, rng_seed=1))
            eng.start()
            sbp0 = float(eng.state.sbp)
            if abs(sbp0 - target_sbp) < 0.15:
                break
            guess += 0.75 * (target_sbp - sbp0)
    return float(guess)


# ---------------------------------------------------------------------------
# 3. Unified TIVA arm specifications (25 primary studies / 36 arms)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TivaArmSpec:
    arm_id: str
    name: str
    study: str
    group: str  # "remi_only", "prop_only", "prop_remi"
    cluster: str
    n: int
    weight: float
    endpoint_label: str
    observed_str: str
    observed_pct: float
    se_pct: float
    metric_channel: str  # "map" or "sbp"
    operator: str  # "fixed_end", "window_mean", "poterman_median", "morley_nibp", "sjoen_art", "sitsen_1min"
    spec: PatientSpec
    u_prop: np.ndarray
    u_remi: np.ndarray
    concomitant_opioids: bool
    vent_start_s: float | None
    airway_mode: str = "Mask"
    peep: float = 0.0
    vent_rr: int = 12
    vent_vt_l: float | None = None
    vent_ie: str = "1:2"
    fgf_o2: float = 1.0
    fgf_air: float = 1.0
    initial_fgf_o2: float = 6.0
    initial_fgf_air: float = 0.0
    preload_crystalloid_ml: float = 0.0
    preload_colloid_ml: float = 0.0
    preload_settle_s: float = 600.0
    maintenance_fluid_ml_hr: float = 0.0
    intub_s: float | None = None
    extra_boluses: tuple[tuple[float, str, float], ...] = ()
    baseline_slice: slice | None = None
    eval_slice: slice = slice(0, 1)
    # Optional flag to settle normocapnic mask ventilation before t=0 (Noseir Study 2 timed breathing)
    settle_vent_before_t0: bool = False


@functools.lru_cache(maxsize=2)
def _build_tiva_arms_cached(
    sjoen_2023_schedule: str = "stepdown",
) -> tuple[TivaArmSpec, ...]:
    """Construct all 36 eligible primary TIVA arms (25 studies, total trial weight = 25.0)."""
    if sjoen_2023_schedule not in ("stepdown", "scaled"):
        raise ValueError(f"Unknown sjoen_2023_schedule {sjoen_2023_schedule!r}; expected 'stepdown' or 'scaled'")
    arms: list[TivaArmSpec] = []

    # 1. Bolliger 2011 (remifentanil-only Minto Ce 2.0, n=12, w=1.0)
    spec_bol = PatientSpec(age=26.0, height_cm=169.0, weight_kg=64.0, sex="female", baseline_map=79.0, baseline_hr=60.0)
    u_r_bol = minto_ce_tci_rates(spec_bol, [(0, 0.5), (180, 1.0), (360, 1.5), (540, 2.0)], 1200)
    arms.append(TivaArmSpec(
        arm_id="bolliger_2011",
        name="Bolliger 2011 (remifentanil-only Minto Ce 2.0 ng/mL, age 26)",
        study="Bolliger 2011",
        group="remi_only",
        cluster="bolliger_2011",
        n=12,
        weight=1.0,
        endpoint_label="MAP at steady state (6-min avg)",
        observed_str="+3.8% (79->82 mmHg, SE 4.2%)",
        observed_pct=3.8,
        se_pct=4.2,
        metric_channel="map",
        operator="window_mean",
        spec=spec_bol,
        u_prop=np.zeros(1200),
        u_remi=u_r_bol,
        concomitant_opioids=True,
        vent_start_s=None,
        preload_crystalloid_ml=400.0,  # ~50% fasting LR deficit
        eval_slice=slice(840, 1200),
    ))

    # 2-3. Noseir 2003 Study 2 (remifentanil-only normocapnic 2 & 4 ng/mL, n=7, w=0.5 x 2)
    spec_nos = PatientSpec(age=24.0, height_cm=174.0, weight_kg=71.0, sex="male", baseline_map=88.2, baseline_hr=63.0)
    u_r_nos = minto_ce_tci_rates(spec_nos, [(0, 2.0), (900, 4.0)], 1800)
    for lvl, t0, t1, obs_pct, se_pct, obs_txt in (
        (2, 600, 900, -2.5, 4.4, "-2.5% (88.2->86.0 mmHg, SE 4.4%)"),
        (4, 1500, 1800, -3.2, 5.0, "-3.2% (88.2->85.4 mmHg, SE 5.0%)"),
    ):
        arms.append(TivaArmSpec(
            arm_id=f"noseir_2003_{lvl}",
            name=f"Noseir 2003 (remifentanil-only Study 2 normocapnic {lvl} ng/mL, age 24)",
            study="Noseir 2003",
            group="remi_only",
            cluster="milwaukee",
            n=7,
            weight=0.5,
            endpoint_label=f"MAP at {lvl} ng/mL steady state",
            observed_str=obs_txt,
            observed_pct=obs_pct,
            se_pct=se_pct,
            metric_channel="map",
            operator="window_mean",
            spec=spec_nos,
            u_prop=np.zeros(t1),
            u_remi=u_r_nos[:t1].copy(),
            concomitant_opioids=True,
            vent_start_s=0.0,
            airway_mode="Mask",
            peep=0.0,
            fgf_o2=2.0,
            fgf_air=4.0,
            eval_slice=slice(t0, t1),
            settle_vent_before_t0=True,
        ))

    # 4-7. Billard 1994 (fentanyl 0 arms: propofol 2.0, 2.5, 3.0, 3.5 mg/kg at 5 mg/s, n=10 each, w=0.25 x 4)
    # Table 2 Col. 2 pre-propofol baseline -> 10-s radial SBP average 4 min after END of propofol bolus.
    billard_specs = (
        (2.0, 44.0, 65.0, 126.0, 82.0, -12.7, 4.77, "126->110"),
        (2.5, 41.0, 71.0, 131.0, 81.0, -13.0, 4.35, "131->114"),
        (3.0, 46.0, 64.0, 142.0, 79.0, -19.7, 2.00, "142->114"),
        (3.5, 40.0, 66.0, 140.0, 86.0, -19.3, 2.71, "140->113"),
    )
    for dose, age, wt, sbp0, hr0, obs_pct, se_pct, sbp_txt in billard_specs:
        bmap = _baseline_map_for_sbp(age, 165.0, wt, "female", sbp0, hr0)
        spec_b = PatientSpec(age=age, height_cm=165.0, weight_kg=wt, sex="female", baseline_map=bmap, baseline_hr=hr0)
        bolus_s = round(dose * wt / 5.0)
        total_s = bolus_s + 240
        u_p = np.zeros(total_s, dtype=float)
        u_p[:bolus_s] = (dose * wt) / float(bolus_s)
        arms.append(TivaArmSpec(
            arm_id=f"billard_1994_{dose:.1f}",
            name=f"Billard 1994 (propofol-only {dose:.1f} mg/kg, age {age:.0f})",
            study="Billard 1994",
            group="prop_only",
            cluster="billard_1994",
            n=10,
            weight=0.25,
            endpoint_label="SBP 4 min after bolus end (10-s avg)",
            observed_str=f"{obs_pct:+.1f}% ({sbp_txt} mmHg, SE {se_pct:.2f}%)",
            observed_pct=obs_pct,
            se_pct=se_pct,
            metric_channel="sbp",
            operator="window_mean",
            spec=spec_b,
            u_prop=u_p,
            u_remi=np.zeros(total_s),
            concomitant_opioids=False,
            vent_start_s=float(bolus_s + 20),
            airway_mode="Mask",
            peep=0.0,
            fgf_o2=6.0,
            fgf_air=0.0,
            preload_crystalloid_ml=5.0 * wt,
            preload_settle_s=900.0,
            extra_boluses=((float(bolus_s), "roc", 0.6 * wt),),
            eval_slice=slice(total_s - 10, total_s),
        ))

    # 8. Ebert 1992 (propofol 2.5 mg/kg + 200 mcg/kg/min, n=16, w=1.0)
    spec_eb = PatientSpec(age=37.0, height_cm=176.0, weight_kg=81.0, sex="male", baseline_map=88.4, baseline_hr=61.5)
    u_p_eb = np.zeros(241, dtype=float)
    u_p_eb[:30] = 2.5 * 81.0 / 30.0
    u_p_eb[30:] = 0.200 * 81.0 / 60.0
    arms.append(TivaArmSpec(
        arm_id="ebert_1992",
        name="Ebert 1992 (propofol-only 2.5 mg/kg + 200 mcg/kg/min, age 37)",
        study="Ebert 1992",
        group="prop_only",
        cluster="milwaukee",
        n=16,
        weight=1.0,
        endpoint_label="SAP at 4 min (pre-intub)",
        observed_str="-20.4% (131.9->105 mmHg, SE 3.03%)",
        observed_pct=-20.4,
        se_pct=3.03,
        metric_channel="sbp",
        operator="fixed_end",
        spec=spec_eb,
        u_prop=u_p_eb,
        u_remi=np.zeros(241),
        concomitant_opioids=False,
        vent_start_s=45.0,
        airway_mode="Mask",
        peep=0.0,
        fgf_o2=6.0,
        fgf_air=0.0,
        preload_crystalloid_ml=10.0 * 81.0,
        preload_settle_s=600.0,
        extra_boluses=((30.0, "roc", 0.6 * 81.0),),
        eval_slice=slice(235, 241),
    ))

    # 9. Carlier 1989 Group A (propofol 2.5 mg/kg over 45 s, 100% O2, 500 mL HES preload, n=10, w=1.0)
    spec_car = PatientSpec(age=46.2, height_cm=170.9, weight_kg=69.3, sex="male", baseline_map=99.0, baseline_hr=86.4)
    u_p_car = np.zeros(181, dtype=float)
    u_p_car[:45] = 2.5 * 69.3 / 45.0
    arms.append(TivaArmSpec(
        arm_id="carlier_1989",
        name="Carlier 1989 (propofol-only Group A 2.5 mg/kg 100% O2, age 46)",
        study="Carlier 1989",
        group="prop_only",
        cluster="carlier_1989",
        n=10,
        weight=1.0,
        endpoint_label="MAP at 3 min (pre-intub)",
        observed_str="-23.3% (99.0->75.9 mmHg, SE 2.83%)",
        observed_pct=-23.3,
        se_pct=2.83,
        metric_channel="map",
        operator="fixed_end",
        spec=spec_car,
        u_prop=u_p_car,
        u_remi=np.zeros(181),
        concomitant_opioids=False,
        vent_start_s=60.0,
        airway_mode="Mask",
        peep=0.0,
        fgf_o2=6.0,
        fgf_air=0.0,
        preload_colloid_ml=500.0,
        preload_settle_s=900.0,
        extra_boluses=((45.0, "roc", 0.6 * 69.3),),
        eval_slice=slice(175, 181),
    ))

    # 10. Fairfield 1991 (propofol-only bolus 2.5 mg/kg over 20 s, n=9, w=1.0)
    spec_fair = PatientSpec(age=23.0, height_cm=170.0, weight_kg=67.0, sex="male", baseline_map=88.0, baseline_hr=71.0)
    u_p_fair = np.zeros(301, dtype=float)
    u_p_fair[:20] = 2.5 * 67.0 / 20.0
    arms.append(TivaArmSpec(
        arm_id="fairfield_1991",
        name="Fairfield 1991 (propofol-only bolus 2.5 mg/kg, age 23)",
        study="Fairfield 1991",
        group="prop_only",
        cluster="fairfield_1991",
        n=9,
        weight=1.0,
        endpoint_label="MAP at 5 min",
        observed_str="-23.9% (88->67 mmHg, SE 1.97%)",
        observed_pct=-23.9,
        se_pct=1.97,
        metric_channel="map",
        operator="fixed_end",
        spec=spec_fair,
        u_prop=u_p_fair,
        u_remi=np.zeros(301),
        concomitant_opioids=False,
        vent_start_s=45.0,
        airway_mode="Mask",
        peep=0.0,
        fgf_o2=6.0,
        fgf_air=0.0,
        eval_slice=slice(295, 301),
    ))

    # 11. Sawano 2013 normotensive control (plasma TCI 4.0 mcg/mL, n=15, w=1.0)
    spec_saw = PatientSpec(age=65.0, height_cm=161.0, weight_kg=57.0, sex="male", baseline_map=100.0, baseline_hr=72.0)
    u_p_saw = marsh_plasma_tci_rates(57.0, [(0, 4.0)], 241)
    arms.append(TivaArmSpec(
        arm_id="sawano_2013",
        name="Sawano 2013 (propofol-only normotensive TCI 4 mcg/mL, age 65)",
        study="Sawano 2013",
        group="prop_only",
        cluster="sawano_2013",
        n=15,
        weight=1.0,
        endpoint_label="MAP at 4 min (pre-intub)",
        observed_str="-23.0% (100->77 mmHg, SE 3.61%)",
        observed_pct=-23.0,
        se_pct=3.61,
        metric_channel="map",
        operator="fixed_end",
        spec=spec_saw,
        u_prop=u_p_saw,
        u_remi=np.zeros(241),
        concomitant_opioids=False,
        vent_start_s=60.0,
        airway_mode="Mask",
        peep=0.0,
        fgf_o2=6.0,
        fgf_air=0.0,
        extra_boluses=((60.0, "roc", 0.9 * 57.0),),
        eval_slice=slice(235, 241),
    ))

    # 12. Morley 2010 (propofol-only 40->8 mg/kg/h, n=130, w=1.0, spontaneous, 1-min NIBP + cuff SD)
    spec_mor = PatientSpec(age=38.0, height_cm=165.0, weight_kg=72.0, sex="female", baseline_map=97.0, baseline_hr=75.0)
    u_p_mor = np.zeros(901, dtype=float)
    u_p_mor[:180] = 40.0 * 72.0 / 3600.0
    u_p_mor[180:] = 8.0 * 72.0 / 3600.0
    arms.append(TivaArmSpec(
        arm_id="morley_2010",
        name="Morley 2010 (propofol-only 40->8 mg/kg/h, age 38)",
        study="Morley 2010",
        group="prop_only",
        cluster="morley_2010",
        n=130,
        weight=1.0,
        endpoint_label="Nadir 1-min NIBP MAP fall (0-15 min)",
        observed_str="-25.6% (SD 7.3%, SE 0.64%)",
        observed_pct=-25.6,
        se_pct=0.640,
        metric_channel="map",
        operator="morley_nibp",
        spec=spec_mor,
        u_prop=u_p_mor,
        u_remi=np.zeros(901),
        concomitant_opioids=False,
        vent_start_s=None,
        initial_fgf_o2=4.0,
        initial_fgf_air=0.0,
        eval_slice=slice(60, 901),
    ))

    # 13. Keyl 2000 (propofol 2.5 mg/kg + 100 mcg/kg/min, 500 mL crystalloid, ETT I:E 1:1, FiO2 0.40,
    # 3-min steady recording after 20 min [1200-1380 s], n=20, w=1.0; clorazepate 20-30 mg PO pre-op night)
    spec_keyl = PatientSpec(age=37.0, height_cm=170.0, weight_kg=70.0, sex="male", baseline_map=87.7, baseline_hr=70.4)
    u_p_keyl = np.zeros(1381, dtype=float)
    u_p_keyl[:30] = 2.5 * 70.0 / 30.0
    u_p_keyl[30:] = 0.100 * 70.0 / 60.0
    arms.append(TivaArmSpec(
        arm_id="keyl_2000",
        name="Keyl 2000 (propofol-only 2.5 mg/kg + 100 mcg/kg/min, age 37)",
        study="Keyl 2000",
        group="prop_only",
        cluster="regensburg",
        n=20,
        weight=1.0,
        endpoint_label="SBP at 20-23 min (3-min steady avg)",
        observed_str="-14.4% (125->107 mmHg, SE 3.04%)",
        observed_pct=-14.4,
        se_pct=3.04,
        metric_channel="sbp",
        operator="window_mean",
        spec=spec_keyl,
        u_prop=u_p_keyl,
        u_remi=np.zeros(1381),
        concomitant_opioids=False,
        vent_start_s=60.0,
        airway_mode="ETT",
        peep=0.0,
        vent_rr=15,
        vent_ie="1:1",
        fgf_o2=0.48,
        fgf_air=1.52,
        preload_crystalloid_ml=500.0,
        preload_settle_s=600.0,
        extra_boluses=((30.0, "roc", 0.6 * 70.0),),
        eval_slice=slice(1200, 1380),
    ))

    # 14. Sitsen 2021 (Marsh TCI 1->6 mcg/mL, 500 mL HES preload, spontaneous O2 mask per Sitsen 2016, n=7, w=1.0)
    spec_sit = PatientSpec(age=44.9, height_cm=177.6, weight_kg=77.9, sex="male", baseline_map=100.0, baseline_hr=70.0)
    u_p_sit = marsh_plasma_tci_rates(77.9, [(0, 1.0), (360, 2.5), (720, 4.0), (1080, 6.0), (1440, 0.0)], 2100)
    arms.append(TivaArmSpec(
        arm_id="sitsen_2021",
        name="Sitsen 2021 (propofol-only Marsh TCI 1->6 mcg/mL, age 45)",
        study="Sitsen 2021",
        group="prop_only",
        cluster="sitsen_2021",
        n=7,
        weight=1.0,
        endpoint_label="Nadir 1-min MAP fall (0-35 min)",
        observed_str="-41.0% (100->59 mmHg, SE 3.8%)",
        observed_pct=-41.0,
        se_pct=3.8,
        metric_channel="map",
        operator="sitsen_1min",
        spec=spec_sit,
        u_prop=u_p_sit,
        u_remi=np.zeros(2100),
        concomitant_opioids=False,
        vent_start_s=None,
        preload_colloid_ml=500.0,
        # Sitsen 2016 p. 1342: 500 mL Voluven given 15 min before epidural + 30 min wait before propofol t=0.
        preload_settle_s=2700.0,
        eval_slice=slice(0, 2100),
    ))

    # 15. Sato 2005 (60-min steady state Marsh TCI 10 -> 5.0 mcg/mL, LMA air/O2, n=13, w=1.0)
    bmap_sato = _baseline_map_for_sbp(26.0, 170.0, 62.0, "male", 115.0, 69.0)
    spec_sato = PatientSpec(age=26.0, height_cm=170.0, weight_kg=62.0, sex="male", baseline_map=bmap_sato, baseline_hr=69.0)
    u_p_sato = marsh_plasma_tci_rates(62.0, [(0, 10.0), (120, 5.0)], 3600)
    arms.append(TivaArmSpec(
        arm_id="sato_2005",
        name="Sato 2005 (propofol-only TCI 5 mcg/mL 60 min, age 26)",
        study="Sato 2005",
        group="prop_only",
        cluster="akita",
        n=13,
        weight=1.0,
        endpoint_label="SAP at 60 min (5-min steady avg)",
        observed_str="-17.4% (115->95 mmHg, SE 2.65%)",
        observed_pct=-17.4,
        se_pct=2.65,
        metric_channel="sbp",
        operator="window_mean",
        spec=spec_sato,
        u_prop=u_p_sato,
        u_remi=np.zeros(3600),
        concomitant_opioids=False,
        vent_start_s=120.0,
        airway_mode="SGA",
        peep=0.0,
        vent_rr=9,
        # FiO2 0.34 in air (0.33 O2 + 1.67 air = 34.0% O2)
        fgf_o2=0.33,
        fgf_air=1.67,
        maintenance_fluid_ml_hr=2.0 * 62.0,
        eval_slice=slice(3300, 3600),
    ))

    # 16-18. Guignard 2000 (Remi 0, 2, 4 ng/mL with Marsh propofol Ce 4.0 ke0=0.638, n=10 each, w=1/3 x 3)
    guig_specs = (
        (0, 39.0, 69.0, 173.0, "male", 99.3, 81.4, -13.8, 5.35, "99.3->85.6"),
        (2, 42.0, 67.0, 165.0, "female", 98.2, 78.5, -18.1, 4.44, "98.2->80.4"),
        (4, 54.0, 65.0, 169.0, "male", 91.7, 72.0, -18.5, 4.41, "91.7->74.7"),
    )
    for r_ce, age, wt, ht, sex, map0, hr0, obs_pct, se_pct, map_txt in guig_specs:
        spec_g = PatientSpec(age=age, height_cm=ht, weight_kg=wt, sex=sex, baseline_map=map0, baseline_hr=hr0)
        u_p_g = marsh_ce_tci_rates(wt, [(0, 4.0)], 301, ke0=0.638)
        u_r_g = (
            minto_ce_tci_rates(spec_g, [(0, 0.0), (180, float(r_ce))], 301, ke0=0.516)
            if r_ce > 0
            else np.zeros(301)
        )
        arms.append(TivaArmSpec(
            arm_id=f"guignard_2000_remi{r_ce}",
            name=f"Guignard 2000 (propofol Ce 4 + remi {r_ce} ng/mL, age {age:.0f})",
            study="Guignard 2000",
            group="prop_only" if r_ce == 0 else "prop_remi",
            cluster="guignard_2000",
            n=10,
            weight=1.0 / 3.0,
            endpoint_label="MAP at 5 min (pre-laryngoscopy)",
            observed_str=f"{obs_pct:+.1f}% ({map_txt} mmHg, SE {se_pct:.2f}%)",
            observed_pct=obs_pct,
            se_pct=se_pct,
            metric_channel="map",
            operator="fixed_end",
            spec=spec_g,
            u_prop=u_p_g,
            u_remi=u_r_g,
            concomitant_opioids=(r_ce > 0),
            vent_start_s=60.0,
            airway_mode="Mask",
            peep=0.0,
            # FiO2 0.40 in air (0.48 O2 + 1.52 air = 40.0% O2)
            fgf_o2=0.48,
            fgf_air=1.52,
            extra_boluses=((120.0, "roc", 0.6 * wt),),
            eval_slice=slice(295, 301),
        ))

    # 19-20. Sjøen 2023 (Low & High propofol, n=34, 31, w=0.5 x 2)
    # Calibrate awake t=0 to Table 2 start SAP (146 / 139) so 95-145 s pre-bolus baseline matches base SAP (136 / 128).
    # Default schedule uses inferred 1->8->5 ng/mL remifentanil stepdown at LOC (matches both sedation and total Table 1
    # doses); pass sjoen_2023_schedule="scaled" for the legacy flat 0.69x alternative-schedule sensitivity check.
    sjoen23_meta = (
        (SJOEN_2023_ARMS[0], "sjoen_2023_low", "Sjøen 2023 low-dose (propofol 1.4 mg/kg + remi, age 35)", 34, 146.0, 71.0, -31.0, 1.13),
        (SJOEN_2023_ARMS[1], "sjoen_2023_high", "Sjøen 2023 high-dose (propofol 2.7 mg/kg + remi, age 36)", 31, 139.0, 64.0, -36.0, 1.31),
    )
    delivery_fn = sjoen_2023_stepdown_delivery if sjoen_2023_schedule == "stepdown" else sjoen_delivery
    for arm, aid, aname, n_arm, sbp0, hr0, obs_pct, se_pct in sjoen23_meta:
        sw = float(
            _find_first_switch(
                5, 300,
                lambda s, _arm=arm, _fn=delivery_fn: _fn(_arm, s, 1.0)[:, 0].sum() / _arm.weight >= _arm.propofol_mg_kg,
            )
        )
        rates = delivery_fn(arm, sw, 1.0)
        bmap = _baseline_map_for_sbp(arm.age, arm.height, arm.weight, "female", sbp0, hr0)
        spec_s = PatientSpec(age=arm.age, height_cm=arm.height, weight_kg=arm.weight, sex="female", baseline_map=bmap, baseline_hr=hr0)
        arms.append(TivaArmSpec(
            arm_id=aid,
            name=aname,
            study="Sjøen 2023",
            group="prop_remi",
            cluster="haugesund",
            n=n_arm,
            weight=0.5,
            endpoint_label="Nadir SAP fall (10-s/5-s, 0-300 s)",
            observed_str=f"{obs_pct:+.1f}% (SAP, SE {se_pct:.2f}%)",
            observed_pct=obs_pct,
            se_pct=se_pct,
            metric_channel="sbp",
            operator="sjoen_art",
            spec=spec_s,
            u_prop=rates[:, 0].copy(),
            u_remi=rates[:, 1].copy(),
            concomitant_opioids=True,
            vent_start_s=210.0,
            airway_mode="Mask",
            peep=0.0,
            baseline_slice=slice(95, 145),
            eval_slice=slice(150, 450),
        ))

    # 21-23. Sjøen 2024 (Low, Med, High remifentanil, n=31, 33, 30, w=1/3 x 3; Table 2 start SAP 138 / 144 / 138)
    sjoen24_meta = (
        (SJOEN_ARMS[0], "sjoen_2024_low", "Sjøen 2024 low-remi (propofol 1.8 mg/kg + remi Ce 2, age 36)", 31, 138.0, 68.0, -30.0, 1.19),
        (SJOEN_ARMS[1], "sjoen_2024_med", "Sjøen 2024 med-remi (propofol 1.8 mg/kg + remi Ce 4, age 36)", 33, 144.0, 66.0, -32.0, 1.17),
        (SJOEN_ARMS[2], "sjoen_2024_high", "Sjøen 2024 high-remi (propofol 1.8 mg/kg + remi Ce 8, age 35)", 30, 138.0, 64.0, -32.0, 1.17),
    )
    for arm, aid, aname, n_arm, sbp0, hr0, obs_pct, se_pct in sjoen24_meta:
        sw = float(
            _find_first_switch(
                5, 300,
                lambda s, _arm=arm: sjoen_delivery(_arm, s, 1.0)[:, 0].sum() / _arm.weight >= _arm.propofol_mg_kg,
            )
        )
        rates = sjoen_delivery(arm, sw, 1.0)
        bmap = _baseline_map_for_sbp(arm.age, arm.height, arm.weight, "female", sbp0, hr0)
        spec_s = PatientSpec(age=arm.age, height_cm=arm.height, weight_kg=arm.weight, sex="female", baseline_map=bmap, baseline_hr=hr0)
        arms.append(TivaArmSpec(
            arm_id=aid,
            name=aname,
            study="Sjøen 2024",
            group="prop_remi",
            cluster="haugesund",
            n=n_arm,
            weight=1.0 / 3.0,
            endpoint_label="Nadir SAP fall (10-s/5-s, 0-300 s)",
            observed_str=f"{obs_pct:+.1f}% (SAP, SE {se_pct:.2f}%)",
            observed_pct=obs_pct,
            se_pct=se_pct,
            metric_channel="sbp",
            operator="sjoen_art",
            spec=spec_s,
            u_prop=rates[:, 0].copy(),
            u_remi=rates[:, 1].copy(),
            concomitant_opioids=True,
            vent_start_s=210.0,
            airway_mode="Mask",
            peep=0.0,
            baseline_slice=slice(95, 145),
            eval_slice=slice(150, 450),
        ))

    # 24. Sjøen 2026 placebo (n=32, w=1.0, Table 2 start SAP 141, prop 6->2 and remi 8->5 at LOC, 0-285 s window)
    rates26 = sjoen_2026_delivery(41.0, 71.0, 167.0, propofol_mg_kg=1.79)
    bmap26 = _baseline_map_for_sbp(41.0, 167.0, 71.0, "female", 141.0, 67.0)
    spec_s26 = PatientSpec(age=41.0, height_cm=167.0, weight_kg=71.0, sex="female", baseline_map=bmap26, baseline_hr=67.0)
    arms.append(TivaArmSpec(
        arm_id="sjoen_2026_placebo",
        name="Sjøen 2026 placebo (propofol 1.8 mg/kg + remi 8->5, age 41)",
        study="Sjøen 2026",
        group="prop_remi",
        cluster="haugesund",
        n=32,
        weight=1.0,
        endpoint_label="Nadir SAP fall (10-s/5-s, 0-285 s)",
        observed_str="-32.0% (SAP, SE 1.06%)",
        observed_pct=-32.0,
        se_pct=1.06,
        metric_channel="sbp",
        operator="sjoen_art",
        spec=spec_s26,
        u_prop=rates26[:, 0].copy(),
        u_remi=rates26[:, 1].copy(),
        concomitant_opioids=True,
        vent_start_s=210.0,
        airway_mode="Mask",
        peep=0.0,
        baseline_slice=slice(95, 145),
        eval_slice=slice(150, 435),
    ))

    # 25. Poterman 2017 saline (n=26, w=1.0, 500 mL HES preload, Schnider Ce 2.5 + Minto Ce 8.0, ETT PEEP 5, 30-s median at T10)
    spec_pot = PatientSpec(age=50.0, height_cm=177.0, weight_kg=81.0, sex="male", baseline_map=112.0, baseline_hr=78.0)
    u_p_pot = schnider_ce_tci_rates(spec_pot, [(0, 2.5)], 601)
    u_r_pot = minto_ce_tci_rates(spec_pot, [(0, 8.0)], 601)
    arms.append(TivaArmSpec(
        arm_id="poterman_2017",
        name="Poterman 2017 (Schnider Ce 2.5 + Minto Ce 8, 10 min, age 50)",
        study="Poterman 2017",
        group="prop_remi",
        cluster="poterman_2017",
        n=26,
        weight=1.0,
        endpoint_label="MAP change at T10 (30-s median)",
        observed_str="-33.0% (-37 mmHg of 112, SE 1.6%)",
        observed_pct=-33.0,
        se_pct=1.6,
        metric_channel="map",
        operator="poterman_median",
        spec=spec_pot,
        u_prop=u_p_pot,
        u_remi=u_r_pot,
        concomitant_opioids=True,
        vent_start_s=90.0,
        airway_mode="ETT",
        peep=5.0,
        vent_vt_l=0.008 * 81.0,
        # FiO2 0.40 in air (0.48 O2 + 1.52 air = 40.0% O2)
        fgf_o2=0.48,
        fgf_air=1.52,
        preload_colloid_ml=500.0,
        preload_settle_s=600.0,
        intub_s=105.0,
        extra_boluses=((60.0, "roc", 0.6 * 81.0),),
        eval_slice=slice(570, 600),
    ))

    # 26. Oh 2025 propofol arm (n=209, w=1.0, Schnider Ce 3.5 + Minto Ce 2->3, mask PEEP 0, single reading at 6.2 min)
    spec_oh = PatientSpec(age=73.0, height_cm=162.6, weight_kg=64.2, sex="male", baseline_map=92.0, baseline_hr=72.0)
    u_p_oh = schnider_ce_tci_rates(spec_oh, [(0, 3.5)], 373)
    u_r_oh = minto_ce_tci_rates(spec_oh, [(120, 2.0), (210, 3.0)], 373)
    arms.append(TivaArmSpec(
        arm_id="oh_2025",
        name="Oh 2025 (Schnider propofol Ce 3.5 + Minto remi Ce 2->3, age 73)",
        study="Oh 2025",
        group="prop_remi",
        cluster="oh_2025",
        n=209,
        weight=1.0,
        endpoint_label="Pre-intub MAP change at 6.2 min",
        observed_str="-25.8% (SD 10.1%, SE 0.70%)",
        observed_pct=-25.8,
        se_pct=0.70,
        metric_channel="map",
        operator="fixed_end",
        spec=spec_oh,
        u_prop=u_p_oh,
        u_remi=u_r_oh,
        concomitant_opioids=True,
        vent_start_s=150.0,
        airway_mode="Mask",
        peep=0.0,
        extra_boluses=((120.0, "roc", 0.6 * 64.2),),
        eval_slice=slice(371, 373),
    ))

    # 27. Nakasuji and Nakasuji 2021 Group Y (n=28, w=1.0, age 30, 13M/15F, 64.3 kg; propofol 2 mg/kg bolus +
    # simultaneous remifentanil 0.3 mcg/kg/min, Ringer's acetate 200 mL/h, two-hand mask vent PEEP 0
    # RR 10 I:E 1:2 FiO2 1.0, 0/28 rescue, fixed 5-min pre-intubation MAP/CO/HR).
    spec_nak = PatientSpec(age=30.0, height_cm=165.0, weight_kg=64.3, sex="female", baseline_map=83.0, baseline_hr=71.0)
    u_p_nak = np.zeros(301, dtype=float)
    u_p_nak[:20] = 2.0 * 64.3 / 20.0
    u_r_nak = np.full(301, 0.3 * 64.3 / 60.0, dtype=float)
    arms.append(TivaArmSpec(
        arm_id="nakasuji_2021_young",
        name="Nakasuji 2021 Group Y (propofol 2 mg/kg + remi 0.3, age 30)",
        study="Nakasuji 2021",
        group="prop_remi",
        cluster="nakasuji_2021",
        n=28,
        weight=1.0,
        endpoint_label="Pre-intub MAP at 5 min",
        observed_str="-25.0% (83->62 mmHg, SD 11%, SE 2.08%)",
        observed_pct=-25.0,
        se_pct=11.0 / math.sqrt(28.0),
        metric_channel="map",
        operator="fixed_end",
        spec=spec_nak,
        u_prop=u_p_nak,
        u_remi=u_r_nak,
        concomitant_opioids=True,
        vent_start_s=60.0,
        airway_mode="Mask",
        peep=0.0,
        vent_rr=10,
        vent_vt_l=0.50,
        vent_ie="1:2",
        fgf_o2=6.0,
        fgf_air=0.0,
        maintenance_fluid_ml_hr=200.0,
        extra_boluses=((60.0, "roc", 0.7 * 64.3),),
        eval_slice=slice(295, 301),
    ))

    # 28. Yokoe 2014 Group P (propofol-only Marsh plasma TCI 1.5 ug/mL x 30 min, n=13, w=1.0)
    spec_yok = PatientSpec(age=32.5, height_cm=162.7, weight_kg=53.2, sex="female", baseline_map=76.0, baseline_hr=63.2)
    u_p_yok = marsh_plasma_tci_rates(53.2, [(0, 1.5)], 1801)
    arms.append(TivaArmSpec(
        arm_id="yokoe_2014",
        name="Yokoe 2014 Group P (propofol TCI Cp 1.5 ug/mL 30m, age 33)",
        study="Yokoe 2014",
        group="prop_only",
        cluster="osaka_sedation",
        n=13,
        weight=1.0,
        endpoint_label="MAP at 30 min steady sedation",
        observed_str="-14.9% (76.0->64.7 mmHg, SE 1.93%)",
        observed_pct=100.0 * (64.7 / 76.0 - 1.0),
        se_pct=100.0 * (5.3 / math.sqrt(13.0)) / 76.0,
        metric_channel="map",
        operator="fixed_end",
        spec=spec_yok,
        u_prop=u_p_yok,
        u_remi=np.zeros(1801),
        concomitant_opioids=False,
        vent_start_s=None,
        airway_mode="Mask",
        initial_fgf_o2=8.0,
        initial_fgf_air=0.0,
        maintenance_fluid_ml_hr=0.0,
        eval_slice=slice(1795, 1801),
    ))

    # 29. Niwa 2006 P+E Postsedation (propofol-only 4 mg/kg/h x 35 min before epi, n=9, w=1.0)
    spec_niw = PatientSpec(age=30.3, height_cm=165.0, weight_kg=59.7, sex="female", baseline_map=86.0, baseline_hr=66.0)
    u_p_niw = np.full(2101, 4.0 * 59.7 / 3600.0, dtype=float)
    arms.append(TivaArmSpec(
        arm_id="niwa_2006",
        name="Niwa 2006 (propofol 4 mg/kg/h 35 min, age 30)",
        study="Niwa 2006",
        group="prop_only",
        cluster="osaka_sedation",
        n=9,
        weight=1.0,
        endpoint_label="MAP at 35 min steady sedation",
        observed_str="-12.4% (SD 7.0%, SE 2.33%)",
        observed_pct=-12.4,
        se_pct=7.0 / math.sqrt(9.0),
        metric_channel="map",
        operator="fixed_end",
        spec=spec_niw,
        u_prop=u_p_niw,
        u_remi=np.zeros(2101),
        concomitant_opioids=False,
        vent_start_s=None,
        airway_mode="Mask",
        initial_fgf_o2=0.0,
        initial_fgf_air=6.0,
        maintenance_fluid_ml_hr=0.0,
        eval_slice=slice(2095, 2101),
    ))

    # 30-31. Larsen 1994 Group J (<65 yr, 48 yr) & Group A (>=65 yr, 72 yr): 500 mL crystalloid preload,
    # propofol 2 mg/kg bolus + 12 mg/kg/h x 10 min, controlled mask normoventilation 100% O2, radial A-line (w=0.5 x 2)
    larsen_meta = (
        ("young", "Group J (age 48)", 48.0, 172.0, 76.0, "male", 102.0, 66.0, 82.0, 12.0),
        ("elderly", "Group A (age 72)", 72.0, 163.0, 66.0, "female", 117.0, 77.0, 91.0, 14.0),
    )
    for tag, lbl, age, ht, wt, sex, map0, hr0, map1, sd1 in larsen_meta:
        spec_lar = PatientSpec(age=age, height_cm=ht, weight_kg=wt, sex=sex, baseline_map=map0, baseline_hr=hr0)
        u_p_lar = np.full(601, 12.0 * wt / 3600.0, dtype=float)
        u_p_lar[:30] = 2.0 * wt / 30.0
        obs_pct = 100.0 * (map1 / map0 - 1.0)
        se_pct = 100.0 * (sd1 / math.sqrt(10.0)) / map0
        arms.append(TivaArmSpec(
            arm_id=f"larsen_1994_{tag}",
            name=f"Larsen 1994 {lbl} (propofol 2+12 mg/kg/h 10m)",
            study="Larsen 1994",
            group="prop_only",
            cluster="larsen_1994",
            n=10,
            weight=0.5,
            endpoint_label="Stage II MAP at 10 min (pre-fentanyl)",
            observed_str=f"{obs_pct:+.1f}% ({map0:.0f}->{map1:.0f} mmHg, SE {se_pct:.2f}%)",
            observed_pct=obs_pct,
            se_pct=se_pct,
            metric_channel="map",
            operator="fixed_end",
            spec=spec_lar,
            u_prop=u_p_lar,
            u_remi=np.zeros(601),
            concomitant_opioids=False,
            vent_start_s=60.0,
            airway_mode="Mask",
            peep=0.0,
            fgf_o2=6.0,
            fgf_air=0.0,
            preload_crystalloid_ml=500.0,
            preload_settle_s=1800.0,
            maintenance_fluid_ml_hr=0.0,
            eval_slice=slice(585, 601),
        ))

    # 32. Robinson 1994 (NZ surgical cohort, propofol 2 mg/kg over 30 s + 10 mg/kg/h x 10 min, spontaneous O2, n=10, w=1.0)
    bmap_r94 = _baseline_map_for_sbp(27.8, 176.0, 75.0, "male", 143.4, 66.9)
    spec_r94 = PatientSpec(age=27.8, height_cm=176.0, weight_kg=75.0, sex="male", baseline_map=bmap_r94, baseline_hr=66.9)
    u_p_r94 = np.full(601, 10.0 * 75.0 / 3600.0, dtype=float)
    u_p_r94[:30] = 2.0 * 75.0 / 30.0
    arms.append(TivaArmSpec(
        arm_id="robinson_1994",
        name="Robinson 1994 (propofol 2+10 mg/kg/h 5-10m, age 28)",
        study="Robinson 1994",
        group="prop_only",
        cluster="robinson_1994_nz",
        n=10,
        weight=1.0,
        endpoint_label="SAP 256-s steady epoch (5-10 min)",
        observed_str="-28.4% (SAP 143.4->102.7 mmHg, SE 3.28%)",
        observed_pct=100.0 * (102.7 / 143.4 - 1.0),
        se_pct=100.0 * 4.7 / 143.4,
        metric_channel="sbp",
        operator="window_mean",
        spec=spec_r94,
        u_prop=u_p_r94,
        u_remi=np.zeros(601),
        concomitant_opioids=False,
        vent_start_s=None,
        airway_mode="Mask",
        initial_fgf_o2=6.0,
        initial_fgf_air=0.0,
        maintenance_fluid_ml_hr=0.0,
        eval_slice=slice(300, 556),
    ))

    # 33. Inada 1999 Group C (40% O2/air, propofol 3 mg/kg + Roberts 10/8/6 mg/kg/h x 30 min, ETT, radial A-line, n=17, w=1.0)
    bmap_ina = _baseline_map_for_sbp(50.0, 161.0, 57.0, "female", 129.0, 69.0)
    spec_ina = PatientSpec(age=50.0, height_cm=161.0, weight_kg=57.0, sex="female", baseline_map=bmap_ina, baseline_hr=69.0)
    u_p_ina = np.zeros(1801, dtype=float)
    u_p_ina[:30] = 3.0 * 57.0 / 30.0
    u_p_ina[30:600] = 10.0 * 57.0 / 3600.0
    u_p_ina[600:1200] = 8.0 * 57.0 / 3600.0
    u_p_ina[1200:] = 6.0 * 57.0 / 3600.0
    arms.append(TivaArmSpec(
        arm_id="inada_1999",
        name="Inada 1999 Group C (propofol 3+10/8/6 mg/kg/h 30m, age 50)",
        study="Inada 1999",
        group="prop_only",
        cluster="inada_1999",
        n=17,
        weight=1.0,
        endpoint_label="SAP at 30 min steady state (pre-stim)",
        observed_str="-22.5% (SAP 129->100 mmHg, SE 3.38%)",
        observed_pct=100.0 * (100.0 / 129.0 - 1.0),
        se_pct=100.0 * (18.0 / math.sqrt(17.0)) / 129.0,
        metric_channel="sbp",
        operator="window_mean",
        spec=spec_ina,
        u_prop=u_p_ina,
        u_remi=np.zeros(1801),
        concomitant_opioids=False,
        vent_start_s=90.0,
        airway_mode="ETT",
        peep=0.0,
        vent_rr=12,
        vent_vt_l=0.010 * 57.0,
        fgf_o2=1.0,
        fgf_air=3.0,
        intub_s=120.0,
        extra_boluses=((60.0, "roc", 0.6 * 57.0),),
        maintenance_fluid_ml_hr=5.0 * 57.0,
        eval_slice=slice(1740, 1801),
    ))

    # 34-35. Kawaguchi 2008 Group S (saline, n=17) & Group R (remifentanil, n=14): Diprifusor Marsh Cp 6->3 at 90 s,
    # vecuronium at 120 s, Group R remi 0.8 ug/kg/min (120-180 s) then 0.2 ug/kg/min (180-420 s), pre-intub at 7 min (w=0.5 x 2)
    kaw_meta = (
        ("saline", "Group S (propofol-only)", "prop_only", 17, 55.0, 57.0, 160.0, 102.0, 73.0, 82.0, 15.0, False),
        ("remi", "Group R (propofol + remi)", "prop_remi", 14, 54.0, 55.0, 160.0, 100.0, 67.0, 65.0, 8.0, True),
    )
    for tag, lbl, grp, n_sub, age, wt, ht, map0, hr0, map1, sd1, has_remi in kaw_meta:
        spec_kaw = PatientSpec(age=age, height_cm=ht, weight_kg=wt, sex="female", baseline_map=map0, baseline_hr=hr0)
        u_p_kaw = marsh_plasma_tci_rates(wt, [(0, 6.0), (90, 3.0)], 421)
        u_r_kaw = np.zeros(421, dtype=float)
        if has_remi:
            u_r_kaw[120:180] = 0.8 * wt / 60.0
            u_r_kaw[180:] = 0.2 * wt / 60.0
        obs_pct = 100.0 * (map1 / map0 - 1.0)
        se_pct = 100.0 * (sd1 / math.sqrt(n_sub)) / map0
        arms.append(TivaArmSpec(
            arm_id=f"kawaguchi_2008_{tag}",
            name=f"Kawaguchi 2008 {lbl} (Cp 6->3, 7m, age {age:.0f})",
            study="Kawaguchi 2008",
            group=grp,
            cluster="kawaguchi_2008",
            n=n_sub,
            weight=0.5,
            endpoint_label="Pre-intub MAP at 7 min",
            observed_str=f"{obs_pct:+.1f}% ({map0:.0f}->{map1:.0f} mmHg, SE {se_pct:.2f}%)",
            observed_pct=obs_pct,
            se_pct=se_pct,
            metric_channel="map",
            operator="fixed_end",
            spec=spec_kaw,
            u_prop=u_p_kaw,
            u_remi=u_r_kaw,
            concomitant_opioids=has_remi,
            vent_start_s=120.0,
            airway_mode="Mask",
            peep=0.0,
            fgf_o2=6.0,
            fgf_air=0.0,
            maintenance_fluid_ml_hr=0.0,
            extra_boluses=((120.0, "roc", 0.6 * wt),),
            eval_slice=slice(415, 421),
        ))

    # 36. Sneyd 1992 Group 1 saline control (elderly 76.3 yr, 1.65 mg/kg at 100 mg/min then 10 mg/kg/h, zero IV fluids, +5 min, n=10, w=1.0)
    spec_sny = PatientSpec(age=76.3, height_cm=170.0, weight_kg=66.6, sex="male", baseline_map=118.1, baseline_hr=75.1)
    u_p_sny = np.full(301, 10.0 * 66.6 / 3600.0, dtype=float)
    ind_s_sny = round((1.65 * 66.6) / (100.0 / 60.0))  # 66 s at 100 mg/min
    u_p_sny[:ind_s_sny] = 100.0 / 60.0
    arms.append(TivaArmSpec(
        arm_id="sneyd_1992",
        name="Sneyd 1992 Group 1 (elderly propofol 1.65+10 mg/kg/h, age 76)",
        study="Sneyd 1992",
        group="prop_only",
        cluster="sneyd_1992",
        n=10,
        weight=1.0,
        endpoint_label="MAP at +5 min post-induction (zero fluids)",
        observed_str="-23.3% (118.1->90.6 mmHg, SE 5.57%)",
        observed_pct=100.0 * (90.6 / 118.1 - 1.0),
        se_pct=100.0 * 6.58 / 118.1,
        metric_channel="map",
        operator="fixed_end",
        spec=spec_sny,
        u_prop=u_p_sny,
        u_remi=np.zeros(301),
        concomitant_opioids=False,
        vent_start_s=None,
        airway_mode="Mask",
        initial_fgf_o2=6.0,
        initial_fgf_air=0.0,
        maintenance_fluid_ml_hr=0.0,
        eval_slice=slice(295, 301),
    ))

    for tiva_arm in arms:
        tiva_arm.u_prop.setflags(write=False)
        tiva_arm.u_remi.setflags(write=False)
    return tuple(arms)


def build_tiva_arms(
    *,
    sjoen_2023_schedule: str = "stepdown",
) -> list[TivaArmSpec]:
    """Return cached list of all 36 eligible primary TIVA arms (25 studies)."""
    return list(_build_tiva_arms_cached(sjoen_2023_schedule=sjoen_2023_schedule))


def score_tiva_trace(
    arm: TivaArmSpec,
    res: dict[str, np.ndarray],
    noise: dict[str, Any],
    *,
    res_alt: dict[str, np.ndarray] | None = None,
    morley_level_slope: float = 0.0,
    sjoen_bw: str = "art_sbp_pre_bw90",
    sitsen_use_noise: bool = False,
) -> dict[str, float]:
    """Apply an arm's exact endpoint operator to a simulator's trace dict (works for AnaSim, PAS, AReS)."""
    chan = arm.metric_channel if arm.metric_channel in res else "map"
    trace = np.asarray(res[chan], dtype=float)
    map_trace = np.asarray(res["map"], dtype=float)
    ref_chan = float(np.mean(trace[arm.baseline_slice])) if arm.baseline_slice is not None else float(trace[0])
    ref_map = float(np.mean(map_trace[arm.baseline_slice])) if arm.baseline_slice is not None else float(map_trace[0])

    out: dict[str, float] = {"channel_used_sbp": 1.0 if chan == "sbp" else 0.0}

    if arm.operator == "morley_nibp":
        op = morley_nadir_operator(
            trace, ref_chan, cuff_sd=noise["cuff_within_sd"], level_slope=morley_level_slope,
        )
        out["model_pct"] = op["pct"]
        out["smooth_pct"] = op["smooth_pct"]
    elif arm.operator == "sjoen_art":
        res_chan = noise[sjoen_bw] if chan == "sbp" else noise["art_map_pre_bw90"]
        op_chan = sjoen_nadir_operator(
            trace, arm.baseline_slice or slice(95, 145), arm.eval_slice, art_residuals=res_chan,
        )
        out["model_pct"] = op_chan["pct"]
        out["smooth_pct"] = op_chan["smooth_pct"]
        # Also record MAP nadir (with MAP residuals) for cross-simulator transparency
        op_map = sjoen_nadir_operator(
            map_trace, arm.baseline_slice or slice(95, 145), arm.eval_slice, art_residuals=noise["art_map_pre_bw90"],
        )
        out["map_pct"] = op_map["pct"]
    elif arm.operator == "sitsen_1min":
        op = sitsen_1min_nadir_operator(
            trace, ref_chan, art_1min_sd=(noise["art_map_1min_sd"] if sitsen_use_noise else 0.0),
        )
        out["model_pct"] = op["pct"]
        out["smooth_pct"] = op["smooth_pct"]
    elif arm.operator == "poterman_median":
        med = float(np.median(trace[arm.eval_slice]))
        out["model_pct"] = float(100.0 * (med / ref_chan - 1.0))
        out["delta_mmhg"] = float(med - ref_chan)
    elif arm.operator == "window_mean":
        val = float(np.mean(trace[arm.eval_slice]))
        out["model_pct"] = float(100.0 * (val / ref_chan - 1.0))
        out["delta_mmhg"] = float(val - ref_chan)
    elif arm.operator == "fixed_end":
        val = float(trace[arm.eval_slice][-1])
        out["model_pct"] = float(100.0 * (val / ref_chan - 1.0))
        out["delta_mmhg"] = float(val - ref_chan)
    else:
        raise ValueError(f"Unknown operator {arm.operator}")

    out["model_val_mmhg"] = float(ref_chan * (1.0 + out["model_pct"] / 100.0))
    out["ref_mmhg"] = float(ref_chan)
    out["map_ref_mmhg"] = float(ref_map)

    # Secondary hemodynamic channels (HR, CO, SV, SVR) using the arm's matching smooth endpoint operator.
    if "hr" in res and "co" in res and "sv" in res:
        hr_tr = np.asarray(res["hr"], dtype=float)
        co_tr = np.asarray(res["co"], dtype=float)
        sv_tr = np.asarray(res["sv"], dtype=float)
        svr_tr = map_trace / np.maximum(co_tr, 1e-6)
        b_sl = arm.baseline_slice
        hr0 = float(np.mean(hr_tr[b_sl])) if b_sl is not None else float(hr_tr[0])
        co0 = float(np.mean(co_tr[b_sl])) if b_sl is not None else float(co_tr[0])
        sv0 = float(np.mean(sv_tr[b_sl])) if b_sl is not None else float(sv_tr[0])
        svr0 = float(np.mean(svr_tr[b_sl])) if b_sl is not None else float(svr_tr[0])
        if arm.operator == "sjoen_art":
            es = arm.eval_slice
            for key, tr_c, ref_c in (("hr", hr_tr, hr0), ("co", co_tr, co0), ("sv", sv_tr, sv0), ("svr", svr_tr, svr0)):
                seg = tr_c[es]
                win = np.convolve(seg, np.ones(10) / 10.0, mode="valid")[::5]
                out[f"{key}_pct"] = float(100.0 * (float(np.min(win)) / max(ref_c, 1e-6) - 1.0))
                if key == "svr":
                    out["svr_last_pct"] = float(100.0 * (float(win[-1]) / max(ref_c, 1e-6) - 1.0))
            out["hr_delta_bpm"] = float(hr0 * out["hr_pct"] / 100.0)
        elif arm.operator == "poterman_median":
            hr_v = float(np.median(hr_tr[arm.eval_slice]))
            co_v = float(np.median(co_tr[arm.eval_slice]))
            sv_v = float(np.median(sv_tr[arm.eval_slice]))
            svr_v = float(np.median(svr_tr[arm.eval_slice]))
            out["hr_pct"] = float(100.0 * (hr_v / max(hr0, 1e-6) - 1.0))
            out["hr_delta_bpm"] = float(hr_v - hr0)
            out["co_pct"] = float(100.0 * (co_v / max(co0, 1e-6) - 1.0))
            out["sv_pct"] = float(100.0 * (sv_v / max(sv0, 1e-6) - 1.0))
            out["svr_pct"] = float(100.0 * (svr_v / max(svr0, 1e-6) - 1.0))
        elif arm.operator == "sitsen_1min":
            n_min = len(co_tr) // 60
            for key, tr_c, ref_c in (("hr", hr_tr, hr0), ("co", co_tr, co0), ("sv", sv_tr, sv0), ("svr", svr_tr, svr0)):
                mins = tr_c[: n_min * 60].reshape(n_min, 60).mean(axis=1)
                out[f"{key}_pct"] = float(100.0 * (float(np.min(mins)) / max(ref_c, 1e-6) - 1.0))
            out["hr_delta_bpm"] = float(hr0 * out["hr_pct"] / 100.0)
        elif arm.operator == "morley_nibp":
            s_idx = np.arange(60, min(len(hr_tr), 901), 60)
            out["hr_pct"] = float(100.0 * (float(np.min(hr_tr[s_idx])) / max(hr0, 1e-6) - 1.0))
            out["hr_delta_bpm"] = float(float(np.min(hr_tr[s_idx])) - hr0)
            out["co_pct"] = float(100.0 * (float(np.min(co_tr[s_idx])) / max(co0, 1e-6) - 1.0))
            out["sv_pct"] = float(100.0 * (float(np.min(sv_tr[s_idx])) / max(sv0, 1e-6) - 1.0))
            out["svr_pct"] = float(100.0 * (float(np.min(svr_tr[s_idx])) / max(svr0, 1e-6) - 1.0))
        elif arm.operator == "window_mean":
            hr_v = float(np.mean(hr_tr[arm.eval_slice]))
            co_v = float(np.mean(co_tr[arm.eval_slice]))
            sv_v = float(np.mean(sv_tr[arm.eval_slice]))
            svr_v = float(np.mean(svr_tr[arm.eval_slice]))
            out["hr_pct"] = float(100.0 * (hr_v / max(hr0, 1e-6) - 1.0))
            out["hr_delta_bpm"] = float(hr_v - hr0)
            out["co_pct"] = float(100.0 * (co_v / max(co0, 1e-6) - 1.0))
            out["sv_pct"] = float(100.0 * (sv_v / max(sv0, 1e-6) - 1.0))
            out["svr_pct"] = float(100.0 * (svr_v / max(svr0, 1e-6) - 1.0))
        else:
            hr_v = float(hr_tr[arm.eval_slice][-1])
            co_v = float(co_tr[arm.eval_slice][-1])
            sv_v = float(sv_tr[arm.eval_slice][-1])
            svr_v = float(svr_tr[arm.eval_slice][-1])
            out["hr_pct"] = float(100.0 * (hr_v / max(hr0, 1e-6) - 1.0))
            out["hr_delta_bpm"] = float(hr_v - hr0)
            out["co_pct"] = float(100.0 * (co_v / max(co0, 1e-6) - 1.0))
            out["sv_pct"] = float(100.0 * (sv_v / max(sv0, 1e-6) - 1.0))
            out["svr_pct"] = float(100.0 * (svr_v / max(svr0, 1e-6) - 1.0))
    return out


# Verified primary-PDF secondary CO/SV/HR/SVR benchmarks (% change from baseline).
CO_SV_HR_BENCHMARKS: dict[str, dict[str, float]] = {
    # Propofol + remifentanil
    "sjoen_2023_low": {"hr_pct": -24.0, "sv_pct": -16.0, "co_pct": -35.0, "svr_pct": -20.0, "svr_last_pct": -3.7},
    "sjoen_2023_high": {"hr_pct": -20.0, "sv_pct": -20.0, "co_pct": -32.0, "svr_pct": -31.0, "svr_last_pct": -13.0},
    "sjoen_2024_low": {"hr_pct": -20.0, "sv_pct": -19.0, "co_pct": -32.0, "svr_pct": -24.0, "svr_last_pct": -0.9},
    "sjoen_2024_med": {"hr_pct": -21.0, "sv_pct": -16.0, "co_pct": -32.0, "svr_pct": -27.0, "svr_last_pct": -7.1},
    "sjoen_2024_high": {"hr_pct": -21.0, "sv_pct": -16.0, "co_pct": -32.0, "svr_pct": -28.0, "svr_last_pct": -7.4},
    "sjoen_2026_placebo": {"hr_pct": -22.0, "sv_pct": -16.0, "co_pct": -34.0, "svr_pct": -28.0, "svr_last_pct": -6.2},
    "poterman_2017": {"hr_pct": -23.1, "co_pct": -25.0, "sv_pct": -2.2},  # Table 2 direct SV 91->88 mL, paired Δ=-2 mL
    "nakasuji_2021_young": {"hr_pct": -7.0, "co_pct": -15.0, "sv_pct": -8.6, "svr_pct": -12.0},
    # Propofol-only
    "carlier_1989": {"hr_pct": -4.4, "co_pct": -25.6, "sv_pct": -22.2, "svr_pct": -3.2},
    "fairfield_1991": {"hr_pct": -8.5, "co_pct": -14.2, "sv_pct": -5.1, "svr_pct": -12.1},  # Table I direct SV 68.2->64.7, SVR 1505->1323
    "sawano_2013": {"hr_pct": -11.1, "co_pct": -28.1, "sv_pct": -18.2},
    "sitsen_2021": {"co_pct": -42.3},
    "yokoe_2014": {"hr_pct": -2.5, "co_pct": -21.4, "svr_pct": 10.2},
    "niwa_2006": {"hr_pct": -3.4, "co_pct": -18.6, "sv_pct": -15.9, "svr_pct": 10.5},
    "larsen_1994_young": {"hr_pct": -1.5},
    "larsen_1994_elderly": {"hr_pct": -11.7},
    "robinson_1994": {"hr_pct": 1.3},
    "inada_1999": {"hr_pct": -10.1},
    "kawaguchi_2008_saline": {"hr_pct": -9.6},
    "kawaguchi_2008_remi": {"hr_pct": -19.4},
    "sneyd_1992": {"hr_pct": -5.1},
}

# Primary strictly unpremedicated opioid-free propofol HR benchmarks (bpm delta from baseline).
# Excludes autonomic/sedative confounders (Claeys 1988, Robinson 1997, Chaudhri 1992, Carlier 1989,
# Keyl 2000, Inada 1999, Sneyd 1992), unreported absolute baseline HR (Niwa 2006), per-patient nadir
# (Morley 2010), and no HR table (Sitsen 2021). Equal weight per independent study (10 studies / 14 arms).
PROP_ONLY_HR_BENCHMARKS: dict[str, tuple[float, float]] = {
    # arm_id: (obs_dhr_bpm, study_hr_weight)
    "billard_1994_2.0": (-6.0, 0.25),
    "billard_1994_2.5": (-1.0, 0.25),
    "billard_1994_3.0": (+3.0, 0.25),
    "billard_1994_3.5": (-2.0, 0.25),
    "ebert_1992": (+12.0, 1.0),
    "fairfield_1991": (-6.0, 1.0),
    "sawano_2013": (-8.0, 1.0),
    "sato_2005": (0.0, 1.0),
    "guignard_2000_remi0": (-7.6, 1.0),
    "yokoe_2014": (-1.6, 1.0),
    "larsen_1994_young": (-1.0, 0.5),
    "larsen_1994_elderly": (-9.0, 0.5),
    "robinson_1994": (+0.9, 1.0),
    "kawaguchi_2008_saline": (-7.0, 1.0),
}


def summarize_prop_only_hr(
    tiva_rows: list[dict[str, Any]],
    *,
    benchmarks: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Compute study-weighted HR bias and MAE across opioid-free propofol studies.

    Fails closed (complete=False, NaN bias/MAE) if any expected arm is missing or non-finite.
    """
    ref = PROP_ONLY_HR_BENCHMARKS if benchmarks is None else benchmarks
    expected_weight = float(sum(w for _, w in ref.values()))
    by_id = {r["arm_id"]: r for r in tiva_rows}
    rows: list[dict[str, Any]] = []
    missing_arms: list[str] = []
    w_sum = 0.0
    bias_sum = 0.0
    mae_sum = 0.0
    studies: set[str] = set()
    for aid, (obs_dhr, w) in ref.items():
        if aid not in by_id or "hr_delta_bpm" not in by_id[aid]:
            missing_arms.append(aid)
            continue
        r = by_id[aid]
        raw_dhr = r["hr_delta_bpm"]
        if raw_dhr is None:
            missing_arms.append(aid)
            continue
        try:
            mod_dhr = float(raw_dhr)
        except (TypeError, ValueError):
            missing_arms.append(aid)
            continue
        if not math.isfinite(mod_dhr):
            missing_arms.append(aid)
            continue
        err = mod_dhr - obs_dhr
        w_sum += w
        bias_sum += w * err
        mae_sum += w * abs(err)
        studies.add(str(r["study"]))
        rows.append({
            "arm_id": aid,
            "study": r["study"],
            "weight": round(w, 4),
            "obs_dhr_bpm": round(obs_dhr, 2),
            "mod_dhr_bpm": round(mod_dhr, 2),
            "err_bpm": round(err, 2),
        })
    complete = (
        len(missing_arms) == 0
        and len(rows) == len(ref)
        and expected_weight > 0.0
        and abs(w_sum - expected_weight) <= 1e-6
    )
    return {
        "complete": complete,
        "missing_arms": missing_arms,
        "expected_n_arms": len(ref),
        "expected_total_weight": round(expected_weight, 4),
        "n_studies": len(studies),
        "n_arms": len(rows),
        "total_weight": round(w_sum, 4),
        "weighted_mean_hr_err_bpm": round(bias_sum / w_sum, 3) if complete else float("nan"),
        "weighted_hr_mae_bpm": round(mae_sum / w_sum, 3) if complete else float("nan"),
        "arms": rows,
    }


def summarize_co_sv_hr(tiva_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare simulated vs primary-PDF CO, SV, HR, and SVR percentage changes across key trials."""
    by_id = {r["arm_id"]: r for r in tiva_rows}
    rows: list[dict[str, Any]] = []
    for aid, obs in CO_SV_HR_BENCHMARKS.items():
        if aid not in by_id:
            continue
        r = by_id[aid]
        entry: dict[str, Any] = {"arm_id": aid, "study": r["study"], "group": r["group"]}
        for k, obs_v in obs.items():
            if k in r:
                mod_v = float(r[k])
                entry[k] = {"obs": obs_v, "mod": round(mod_v, 1), "err": round(mod_v - obs_v, 1)}
        rows.append(entry)
    return {"arms": rows}


def _replay_tiva_anasim_arm(
    arm: TivaArmSpec,
    *,
    hemo_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Run AnaSim for one TivaArmSpec (handling Noseir pre-t0 timed normocapnia)."""
    kwargs: dict[str, Any] = dict(
        hemo_overrides=hemo_overrides,
        vent_start_s=arm.vent_start_s,
        airway_mode=arm.airway_mode,
        peep=arm.peep,
        vent_rr=arm.vent_rr,
        vent_vt_l=arm.vent_vt_l,
        vent_ie=arm.vent_ie,
        fgf_o2=arm.fgf_o2,
        fgf_air=arm.fgf_air,
        initial_fgf_o2=arm.initial_fgf_o2,
        initial_fgf_air=arm.initial_fgf_air,
        preload_crystalloid_ml=arm.preload_crystalloid_ml,
        preload_colloid_ml=arm.preload_colloid_ml,
        preload_settle_s=arm.preload_settle_s,
        maintenance_fluid_ml_hr=arm.maintenance_fluid_ml_hr,
        intub_s=arm.intub_s,
        extra_boluses=list(arm.extra_boluses) if arm.extra_boluses else None,
        concomitant_opioids=arm.concomitant_opioids,
    )
    if arm.settle_vent_before_t0:
        # Prepend 60 s of zero-drug normocapnic ventilation so baseline reflects settled normocapnia.
        pad = 60
        u_p_pad = np.concatenate([np.zeros(pad), arm.u_prop])
        u_r_pad = np.concatenate([np.zeros(pad), arm.u_remi])
        res_pad = replay_hemo_anasim(arm.spec, u_p_pad, u_r_pad, **kwargs)
        res = {k: v[pad:] for k, v in res_pad.items()}
        return res, None

    res = replay_hemo_anasim(arm.spec, arm.u_prop, arm.u_remi, **kwargs)
    return res, None


# ---------------------------------------------------------------------------
# 4. Sevoflurane benchmark replays (9 independent studies, 14 steady-state endpoints)
# ---------------------------------------------------------------------------

def _run_sevo_engine_protocol(
    spec: PatientSpec,
    *,
    hemo_overrides: dict[str, Any] | None = None,
    airway_mode: str = "ETT",
    peep: float = 0.0,
    vent_rr: int = 12,
    vent_vt_l: float | None = None,
    vent_ie: str = "1:2",
    fgf_o2: float = 4.0,
    fgf_air: float = 0.0,
    preload_crystalloid_ml: float = 0.0,
    preload_after_baseline: bool = False,
    maintenance_fluid_ml_hr: float = 0.0,
    propofol_bolus_mg: float = 0.0,
    et_schedule: list[tuple[int, float]],
    total_s: int,
    eval_windows: dict[str, tuple[int, int]],
    intub_s: int | None = None,
    channel: str = "map",
    dt: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Run full-engine sevoflurane replay with PI vaporizer tracking exact published ET sevoflurane targets."""
    pat = spec.to_anasim_patient()
    with hemo_override_context(hemo_overrides):
        eng = SimulationEngine(
            pat,
            SimulationConfig(
                mode="awake",
                dt=dt,
                concomitant_opioids=False,
                rng_seed=1,
                maintenance_fluid_ml_hr=maintenance_fluid_ml_hr,
            ),
        )
        eng.start()
        eng.set_airway_mode("Mask")
        eng.set_fgf(fgf_o2, fgf_air)

        if preload_crystalloid_ml > 0.0 and not preload_after_baseline:
            eng.give_fluid(preload_crystalloid_ml)
            for _ in range(round(600.0 / dt)):
                step_headless(eng, dt)

        base_map = float(eng.state.map)
        base_sbp = float(eng.state.sbp)
        base_hr = float(eng.state.hr)

        if preload_crystalloid_ml > 0.0 and preload_after_baseline:
            eng.give_fluid(preload_crystalloid_ml)
            for _ in range(round(600.0 / dt)):
                step_headless(eng, dt)

        vt = vent_vt_l if vent_vt_l is not None else min(0.6, 0.008 * pat.predicted_body_weight())
        eng.set_airway_mode(airway_mode)
        eng.set_vent_settings(rr=vent_rr, vt=vt, peep=peep, ie=vent_ie, mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(fgf_o2, fgf_air)
        eng.give_drug_bolus("roc", 0.6 * pat.weight)

        n_steps = round(total_s / dt)
        trace_map = np.empty(n_steps, dtype=float)
        trace_sbp = np.empty(n_steps, dtype=float)
        trace_et = np.empty(n_steps, dtype=float)
        trace_hr = np.empty(n_steps, dtype=float)

        sched_idx = 0
        target_et = 0.0
        i_err = 0.0
        intub_fired = False

        for step in range(n_steps):
            now = step * dt
            while sched_idx < len(et_schedule) and now >= et_schedule[sched_idx][0]:
                new_t = et_schedule[sched_idx][1]
                if new_t != target_et:
                    i_err = 0.0
                target_et = new_t
                sched_idx += 1

            if propofol_bolus_mg > 0.0 and now < 20.0:
                eng.infusion_rates["propofol"] = propofol_bolus_mg / 20.0
            else:
                eng.infusion_rates["propofol"] = 0.0

            if intub_s is not None and not intub_fired and now >= intub_s:
                eng.start_disturbance(INTUBATION_PROFILE)
                intub_fired = True

            # PI vaporizer controller driving state.et_sevo cleanly to target_et (0-8% dial range)
            if target_et <= 0.0:
                eng.set_vaporizer(0.0)
            else:
                err = target_et - float(eng.state.et_sevo)
                i_err = max(-3.0, min(3.0, i_err + 0.012 * err * dt))
                dial = max(0.0, min(8.0, target_et * 1.12 + 3.5 * err + i_err))
                eng.set_vaporizer(dial)

            step_headless(eng, dt)
            trace_map[step] = eng.state.map
            trace_sbp[step] = eng.state.sbp
            trace_et[step] = eng.state.et_sevo
            trace_hr[step] = eng.state.hr

    ref = base_sbp if channel == "sbp" else base_map
    tr = trace_sbp if channel == "sbp" else trace_map
    out: dict[str, dict[str, float]] = {}
    for key, (w0, w1) in eval_windows.items():
        i0 = max(0, round(w0 / dt))
        i1 = min(n_steps, round(w1 / dt))
        val = float(np.mean(tr[i0:i1]))
        out[key] = {
            "model_pct": float(100.0 * (val / ref - 1.0)),
            "model_val_mmhg": val,
            "ref_mmhg": ref,
            "et_sevo_pct": float(np.mean(trace_et[i0:i1])),
            "hr_bpm": float(np.mean(trace_hr[i0:i1])),
            "base_hr_bpm": base_hr,
        }
    return out


def _run_sevo_study_task(task: tuple[str, dict[str, Any] | None, float]) -> list[dict[str, Any]]:
    study_key, hemo_overrides, malan_preload_ml = task
    rows: list[dict[str, Any]] = []
    if study_key == "malan":
        # Table 1 p. 921: sevoflurane volunteers (n=7) preanesthetic HR 72 +/- 4 bpm (62 +/- 4 was isoflurane).
        spec_mal = PatientSpec(age=26.0, height_cm=178.0, weight_kg=72.0, sex="male", baseline_map=92.0, baseline_hr=72.0)
        res_mal = _run_sevo_engine_protocol(
            spec_mal,
            hemo_overrides=hemo_overrides,
            airway_mode="ETT",
            peep=0.0,
            fgf_o2=6.0,
            fgf_air=0.0,
            preload_crystalloid_ml=malan_preload_ml,
            et_schedule=[(0, 2.05), (1500, 3.075)],
            total_s=3000,
            eval_windows={"1.0_mac": (1380, 1500), "1.5_mac": (2880, 3000)},
            channel="map",
        )
        for key, label, obs_pct, se_pct, obs_str in (
            ("1.0_mac", "Malan 1995 (sevoflurane 1.0 MAC / 2.05% ET, age 26)", -30.4, 2.2, "-30.4% (92->64 mmHg, SE 2.2%)"),
            ("1.5_mac", "Malan 1995 (sevoflurane 1.5 MAC / 3.075% ET, age 26)", -37.6, 2.2, "-37.6% (92->57.4 mmHg, SE 2.2%)"),
        ):
            rows.append({
                "arm_id": f"malan_1995_{key}",
                "name": label,
                "study": "Malan 1995",
                "cluster": "malan_1995",
                "n": 7,
                "weight": 0.5,
                "metric_channel": "map",
                "observed_str": obs_str,
                "observed_pct": obs_pct,
                "se_pct": se_pct,
                **res_mal[key],
            })
        return rows

    if study_key == "ebert":
        # Fig. 4 awake sevoflurane HR ~59.6 bpm; Methods p. 90: 100% O2 at 6 L/min.
        spec_eb = PatientSpec(age=25.0, height_cm=176.0, weight_kg=75.0, sex="male", baseline_map=92.5, baseline_hr=60.0)
        res_eb = _run_sevo_engine_protocol(
            spec_eb,
            hemo_overrides=hemo_overrides,
            airway_mode="ETT",
            peep=0.0,
            fgf_o2=6.0,
            fgf_air=0.0,
            preload_crystalloid_ml=5.0 * 75.0,
            maintenance_fluid_ml_hr=75.0,
            propofol_bolus_mg=2.0 * 75.0,
            intub_s=720,
            et_schedule=[(120, 1.5), (360, 2.1), (720, 1.0), (2100, 2.0), (3180, 3.0)],
            total_s=4260,
            eval_windows={"0.41_mac": (1980, 2100), "0.83_mac": (3060, 3180), "1.24_mac": (4140, 4260)},
            channel="map",
        )
        for key, label, obs_pct, se_pct, obs_str in (
            ("0.41_mac", "Ebert 1995 (sevoflurane 0.41 MAC / 1.0% ET, age 25)", -21.2, 3.6, "-21.2% (92.5->72.9 mmHg, SE 3.6%)"),
            ("0.83_mac", "Ebert 1995 (sevoflurane 0.83 MAC / 2.0% ET, age 25)", -27.2, 3.6, "-27.2% (92.5->67.3 mmHg, SE 3.6%)"),
            ("1.24_mac", "Ebert 1995 (sevoflurane 1.24 MAC / 3.0% ET, age 25)", -38.6, 3.6, "-38.6% (92.5->56.8 mmHg, SE 3.6%)"),
        ):
            rows.append({
                "arm_id": f"ebert_1995_{key}",
                "name": label,
                "study": "Ebert 1995",
                "cluster": "milwaukee",
                "n": 12,
                "weight": 1.0 / 3.0,
                "metric_channel": "map",
                "observed_str": obs_str,
                "observed_pct": obs_pct,
                "se_pct": se_pct,
                **res_eb[key],
            })
        return rows

    if study_key == "keyl_2002":
        # Keyl 2002 p. 1630: awake baseline recorded pre-op afternoon (before morning 500 mL crystalloid);
        # RR 15, I:E 1:1, FiO2 0.40 (0.48 O2 + 1.52 air), VT adjusted to hold EtCO2 35 mmHg (~0.51 L).
        spec_k02 = PatientSpec(age=32.1, height_cm=177.0, weight_kg=77.7, sex="male", baseline_map=91.0, baseline_hr=69.0)
        res_k02 = _run_sevo_engine_protocol(
            spec_k02,
            hemo_overrides=hemo_overrides,
            airway_mode="ETT",
            peep=0.0,
            vent_rr=15,
            vent_vt_l=0.51,
            vent_ie="1:1",
            fgf_o2=0.48,
            fgf_air=1.52,
            preload_crystalloid_ml=500.0,
            preload_after_baseline=True,
            propofol_bolus_mg=2.5 * 77.7,
            intub_s=120,
            et_schedule=[(0, 1.8)],
            total_s=1500,
            eval_windows={"1.0_mac": (1320, 1500)},
            channel="map",
        )
        obs_pct = 100.0 * (67.0 / 91.0 - 1.0)
        se_pct = 100.0 * (8.0 / math.sqrt(20.0)) / 91.0
        rows.append({
            "arm_id": "keyl_2002",
            "name": "Keyl 2002 (sevoflurane 1.0 MAC / 1.8% ET, age 32)",
            "study": "Keyl 2002",
            "cluster": "regensburg",
            "n": 20,
            "weight": 1.0,
            "metric_channel": "map",
            "observed_str": f"{obs_pct:+.1f}% (91->67 mmHg, SE {se_pct:.2f}%)",
            "observed_pct": obs_pct,
            "se_pct": se_pct,
            **res_k02["1.0_mac"],
        })
        return rows

    if study_key == "kaisti_2002":
        # Kaisti 2002 p. 1359: RR 15, FiO2 0.30 (0.28 O2 + 2.22 air), VT adjusted to hold EtCO2 4.5% (33.75 mmHg, ~0.53 L).
        spec_kai = PatientSpec(age=23.0, height_cm=178.0, weight_kg=76.0, sex="male", baseline_map=102.8, baseline_hr=62.5)
        res_kai = _run_sevo_engine_protocol(
            spec_kai,
            hemo_overrides=hemo_overrides,
            airway_mode="SGA",
            peep=0.0,
            vent_rr=15,
            vent_vt_l=0.53,
            fgf_o2=0.28,
            fgf_air=2.22,
            maintenance_fluid_ml_hr=100.0,
            et_schedule=[(0, 2.0), (1800, 3.0), (3600, 4.0)],
            total_s=5040,
            eval_windows={"1.0_mac": (1140, 1260), "1.5_mac": (2940, 3060), "2.0_mac": (4740, 4860)},
            channel="map",
        )
        for key, label, map1, sd1 in (
            ("1.0_mac", "Kaisti 2002 (sevoflurane 1.0 MAC / 2.0% ET, age 23)", 79.9, 10.0),
            ("1.5_mac", "Kaisti 2002 (sevoflurane 1.5 MAC / 3.0% ET, age 23)", 71.2, 9.8),
            ("2.0_mac", "Kaisti 2002 (sevoflurane 2.0 MAC / 4.0% ET, age 23)", 62.7, 8.0),
        ):
            obs_pct = 100.0 * (map1 / 102.8 - 1.0)
            se_pct = 100.0 * (sd1 / math.sqrt(8.0)) / 102.8
            rows.append({
                "arm_id": f"kaisti_2002_{key}",
                "name": label,
                "study": "Kaisti 2002",
                "cluster": "turku_sevo",
                "n": 8,
                "weight": 1.0 / 3.0,
                "metric_channel": "map",
                "observed_str": f"{obs_pct:+.1f}% (102.8->{map1:.1f} mmHg, SE {se_pct:.2f}%)",
                "observed_pct": obs_pct,
                "se_pct": se_pct,
                **res_kai[key],
            })
        return rows

    if study_key == "oda_2005":
        spec_oda = PatientSpec(age=44.0, height_cm=159.0, weight_kg=56.0, sex="female", baseline_map=94.0, baseline_hr=83.0)
        res_oda = _run_sevo_engine_protocol(
            spec_oda,
            hemo_overrides=hemo_overrides,
            airway_mode="Mask",
            peep=0.0,
            fgf_o2=6.0,
            fgf_air=0.0,
            et_schedule=[(0, 0.8), (120, 1.3), (240, 1.7)],
            total_s=720,
            eval_windows={"1.0_mac": (690, 720)},
            channel="map",
        )
        obs_pct = 100.0 * (73.0 / 94.0 - 1.0)
        se_pct = 100.0 * (12.0 / math.sqrt(15.0)) / 94.0
        rows.append({
            "arm_id": "oda_2005",
            "name": "Oda 2005 Control (sevoflurane 1.0 MAC / 1.7% ET 12m, age 44)",
            "study": "Oda 2005",
            "cluster": "osaka_sevo",
            "n": 15,
            "weight": 1.0,
            "metric_channel": "map",
            "observed_str": f"{obs_pct:+.1f}% (94->73 mmHg, SE {se_pct:.2f}%)",
            "observed_pct": obs_pct,
            "se_pct": se_pct,
            **res_oda["1.0_mac"],
        })
        return rows

    if study_key == "arain_2016":
        spec_ara = PatientSpec(age=22.7, height_cm=176.6, weight_kg=75.5, sex="male", baseline_map=101.7, baseline_hr=63.1)
        res_ara = _run_sevo_engine_protocol(
            spec_ara,
            hemo_overrides=hemo_overrides,
            airway_mode="ETT",
            peep=0.0,
            fgf_o2=1.0,
            fgf_air=3.0,
            propofol_bolus_mg=2.0 * 75.5,
            intub_s=120,
            et_schedule=[(120, 2.3)],
            total_s=1440,
            eval_windows={"1.0_mac": (1380, 1440)},
            channel="map",
        )
        obs_pct = 100.0 * (77.55 / 101.72 - 1.0)
        # Paired dMAP SEM from Fig. 2B (-24.22 +/- 1.80 mmHg -> 1.77% of baseline MAP).
        se_pct = 100.0 * 1.80 / 101.72
        rows.append({
            "arm_id": "arain_2016",
            "name": "Arain 2016 Placebo (sevoflurane 1.0 MAC / 2.3% ET, age 23)",
            "study": "Arain 2016",
            "cluster": "milwaukee",
            "n": 8,
            "weight": 1.0,
            "metric_channel": "map",
            "observed_str": f"{obs_pct:+.1f}% (101.7->77.6 mmHg, SE {se_pct:.2f}%)",
            "observed_pct": obs_pct,
            "se_pct": se_pct,
            **res_ara["1.0_mac"],
        })
        return rows

    akita_map = {
        "tanaka": ("tanaka_2001", "M. Tanaka 2001 (sevoflurane 2.02% ET 20 min, age 23)", "M. Tanaka 2001", 10, 23.0, 65.0, 171.0, 123.0, 59.0, 2.02, 1200, -26.0, 1.54, "123->91"),
        "nagasaki": ("nagasaki_2001", "Nagasaki 2001 (sevoflurane 2.00% ET 20 min, age 23)", "Nagasaki 2001", 10, 23.0, 65.0, 172.0, 126.0, 59.0, 2.00, 1200, -26.2, 1.51, "126->93"),
        "umehara": ("umehara_2006", "Umehara 2006 (sevoflurane 2.00% ET 30 min, age 24)", "Umehara 2006", 11, 24.0, 62.0, 170.0, 118.0, 61.0, 2.00, 1800, -17.8, 1.02, "118->97"),
    }
    aid, label, study, n_sub, age, wt, ht, sbp0, hr0, et_pct, hold_s, obs_pct, se_pct, sbp_txt = akita_map[study_key]
    bmap = _baseline_map_for_sbp(age, ht, wt, "male", sbp0, hr0)
    spec_a = PatientSpec(age=age, height_cm=ht, weight_kg=wt, sex="male", baseline_map=bmap, baseline_hr=hr0)
    total_s = 180 + hold_s
    res_a = _run_sevo_engine_protocol(
        spec_a,
        hemo_overrides=hemo_overrides,
        airway_mode="SGA",
        peep=0.0,
        vent_rr=10 if aid != "umehara_2006" else 12,
        vent_vt_l=0.010 * wt if aid != "umehara_2006" else 0.0085 * wt,
        # Akita protocol: 1 L/min O2 + 5 L/min air (FiO2 0.342)
        fgf_o2=1.0,
        fgf_air=5.0,
        maintenance_fluid_ml_hr=2.0 * wt,
        et_schedule=[(0, et_pct)],
        total_s=total_s,
        eval_windows={"steady": (total_s - 120, total_s)},
        channel="sbp",
    )
    rows.append({
        "arm_id": aid,
        "name": label,
        "study": study,
        "cluster": "akita",
        "n": n_sub,
        "weight": 1.0,
        "metric_channel": "sbp",
        "observed_str": f"{obs_pct:+.1f}% ({sbp_txt} mmHg, SE {se_pct:.2f}%)",
        "observed_pct": obs_pct,
        "se_pct": se_pct,
        **res_a["steady"],
    })
    return rows


_SEVO_CANONICAL_KEYS: tuple[str, ...] = (
    "malan", "ebert", "tanaka", "nagasaki", "umehara", "keyl_2002", "kaisti_2002", "oda_2005", "arain_2016",
)
_SEVO_EST_SIM_S: dict[str, int] = {
    "kaisti_2002": 5040,
    "ebert": 4260,
    "malan": 3000,
    "umehara": 1980,
    "keyl_2002": 1500,
    "arain_2016": 1440,
    "tanaka": 1380,
    "nagasaki": 1380,
    "oda_2005": 720,
}


def run_sevo_studies_anasim(
    *,
    hemo_overrides: dict[str, Any] | None = None,
    malan_preload_ml: float = 0.0,
    workers: int = 9,
    executor: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Run all 9 eligible N2O-free sevoflurane studies (14 non-redundant steady-state endpoints)."""
    ordered_keys = sorted(_SEVO_CANONICAL_KEYS, key=lambda k: _SEVO_EST_SIM_S[k], reverse=True)
    tasks = [(k, hemo_overrides, malan_preload_ml) for k in ordered_keys]
    if executor is not None:
        chunks = list(executor.map(_run_sevo_study_task, tasks))
    elif workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            chunks = list(pool.map(_run_sevo_study_task, tasks))
    else:
        chunks = [_run_sevo_study_task(t) for t in tasks]
    by_key = dict(zip(ordered_keys, chunks, strict=True))
    return [row for k in _SEVO_CANONICAL_KEYS for row in by_key[k]]


# ---------------------------------------------------------------------------
# 5. Scoring statistics: continuous z (tau = 3, 0, 5), tau_hat, J_lit, cluster sensitivity
# ---------------------------------------------------------------------------

def compute_z(model_pct: float, obs_pct: float, se_pct: float, tau: float) -> float:
    return float((model_pct - obs_pct) / math.hypot(se_pct, tau))


def summarize_scored_rows(rows: list[dict[str, Any]], *, tau: float = TAU_PRIMARY) -> dict[str, Any]:
    """Compute trial-weighted and cluster-weighted J_lit, residual tau_hat, and |z| counts."""
    w = np.array([float(r["weight"]) for r in rows], dtype=float)
    r_err = np.array([float(r["model_pct"]) - float(r["observed_pct"]) for r in rows], dtype=float)
    se = np.array([float(r["se_pct"]) for r in rows], dtype=float)

    z3 = r_err / np.hypot(se, tau)
    z0 = r_err / se
    z5 = r_err / np.hypot(se, 5.0)

    j_trial = float(np.sum(w * (z3**2)))
    # Weighted method-of-moments residual tau_hat: E[sum w_i r_i^2] = sum w_i (SE_i^2 + tau^2)
    tau2_mom = max(0.0, float(np.sum(w * (r_err**2 - se**2)) / np.sum(w)))
    tau_hat = math.sqrt(tau2_mom)

    # Lab-cluster weighting: each unique cluster gets total weight 1.0 split proportionally across its studies.
    cluster_totals: dict[str, float] = {}
    for row in rows:
        cluster_totals[row["cluster"]] = cluster_totals.get(row["cluster"], 0.0) + float(row["weight"])
    w_cluster = np.array([float(row["weight"]) / cluster_totals[row["cluster"]] for row in rows], dtype=float)
    j_cluster = float(np.sum(w_cluster * (z3**2)))
    tau2_cluster = max(0.0, float(np.sum(w_cluster * (r_err**2 - se**2)) / np.sum(w_cluster)))

    return {
        "n_arms": len(rows),
        "total_trial_weight": float(np.sum(w)),
        "n_clusters": len(cluster_totals),
        "tau": float(tau),
        "J_lit": j_trial,
        "J_lit_per_study": float(j_trial / np.sum(w)),
        "J_lit_cluster_weighted": j_cluster,
        "J_lit_cluster_per_cluster": float(j_cluster / len(cluster_totals)),
        "tau_hat_mom": float(tau_hat),
        "tau_hat_cluster_mom": float(math.sqrt(tau2_cluster)),
        "weighted_mean_bias_pct": float(np.sum(w * r_err) / np.sum(w)),
        "weighted_rmse_pct": float(math.sqrt(float(np.sum(w * (r_err**2)) / np.sum(w)))),
        "n_abs_z_le_2": int(np.sum(np.abs(z3) <= 2.0)),
        "n_abs_z_le_3": int(np.sum(np.abs(z3) <= 3.0)),
        "max_abs_z": float(np.max(np.abs(z3))),
        "median_abs_z": float(np.median(np.abs(z3))),
        "z0_rms": float(math.sqrt(float(np.sum(w * (z0**2)) / np.sum(w)))),
        "z5_rms": float(math.sqrt(float(np.sum(w * (z5**2)) / np.sum(w)))),
    }


def _score_tiva_row(
    arm: TivaArmSpec,
    res: dict[str, np.ndarray],
    res_alt: dict[str, np.ndarray] | None,
    noise: dict[str, Any],
) -> dict[str, Any]:
    scored = score_tiva_trace(arm, res, noise, res_alt=res_alt)
    row: dict[str, Any] = {
        "arm_id": arm.arm_id,
        "name": arm.name,
        "study": arm.study,
        "group": arm.group,
        "cluster": arm.cluster,
        "n": arm.n,
        "weight": arm.weight,
        "endpoint_label": arm.endpoint_label,
        "metric_channel": arm.metric_channel,
        "observed_str": arm.observed_str,
        "observed_pct": arm.observed_pct,
        "se_pct": arm.se_pct,
        **scored,
    }
    model_pct = scored["model_pct"]
    row["z_tau3"] = compute_z(model_pct, arm.observed_pct, arm.se_pct, 3.0)
    row["z_tau0"] = compute_z(model_pct, arm.observed_pct, arm.se_pct, 0.0)
    row["z_tau5"] = compute_z(model_pct, arm.observed_pct, arm.se_pct, 5.0)
    if arm.operator == "morley_nibp":
        op_slope = morley_nadir_operator(
            res["map"], scored["ref_mmhg"],
            cuff_sd=noise["cuff_within_sd"], level_slope=noise["cuff_within_slope"],
        )
        row["morley_slope_pct"] = op_slope["pct"]
    if arm.operator == "sjoen_art":
        chan = "sbp" if "sbp" in res else "map"
        for bw_key in ("art_sbp_pre_bw60", "art_sbp_pre_bw120", "art_sbp_maint_bw90"):
            op_bw = sjoen_nadir_operator(
                res[chan], arm.baseline_slice or slice(95, 145), arm.eval_slice, art_residuals=noise[bw_key],
            )
            row[f"pct_{bw_key}"] = op_bw["pct"]
    if arm.operator == "sitsen_1min":
        op_n = sitsen_1min_nadir_operator(res["map"], scored["ref_mmhg"], art_1min_sd=noise["art_map_1min_sd"])
        row["sitsen_noisy_pct"] = op_n["pct"]
    return row


def _eval_lit_dispatch_task(task: tuple[str, Any, dict[str, Any] | None, float]) -> tuple[str, list[dict[str, Any]]]:
    """Unified worker dispatcher for TIVA single arms and Sevo studies."""
    kind, payload, overrides, malan_preload_ml = task
    if kind == "sevo":
        return f"sevo:{payload}", _run_sevo_study_task((payload, overrides, malan_preload_ml))
    noise = load_vitaldb_noise()
    arm = payload
    res, res_alt = _replay_tiva_anasim_arm(arm, hemo_overrides=overrides)
    return f"tiva:{arm.arm_id}", [_score_tiva_row(arm, res, res_alt, noise)]


def evaluate_anasim_literature(
    *,
    hemo_overrides: dict[str, Any] | None = None,
    workers: int = 8,
    include_tiva: bool = True,
    include_sevo: bool = True,
    sjoen_2023_schedule: str = "stepdown",
    malan_preload_ml: float = 0.0,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Run all 36 primary TIVA arms (and optionally all 14 sevoflurane endpoints) for one AnaSim configuration."""
    out: dict[str, Any] = {
        "generated": utc_date(),
        "overrides": hemo_overrides or {},
    }
    work_items: list[tuple[float, tuple[str, Any, dict[str, Any] | None, float]]] = []
    tiva_order: list[str] = []
    if include_tiva:
        arms = build_tiva_arms(sjoen_2023_schedule=sjoen_2023_schedule)
        tiva_order = [a.arm_id for a in arms]
        for arm in arms:
            work_items.append((float(len(arm.u_prop)), ("tiva", arm, hemo_overrides, malan_preload_ml)))
    if include_sevo:
        for k in _SEVO_CANONICAL_KEYS:
            work_items.append((float(_SEVO_EST_SIM_S[k]), ("sevo", k, hemo_overrides, malan_preload_ml)))

    work_items.sort(key=lambda item: item[0], reverse=True)
    tasks = [item[1] for item in work_items]
    if not tasks:
        raw_results: list[tuple[str, list[dict[str, Any]]]] = []
    elif executor is not None:
        raw_results = list(executor.map(_eval_lit_dispatch_task, tasks))
    elif workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            raw_results = list(pool.map(_eval_lit_dispatch_task, tasks))
    else:
        raw_results = [_eval_lit_dispatch_task(t) for t in tasks]

    tiva_by_id: dict[str, dict[str, Any]] = {}
    sevo_by_key: dict[str, list[dict[str, Any]]] = {}
    for tag, rows in raw_results:
        if tag.startswith("sevo:"):
            sevo_by_key[tag.split(":", 1)[1]] = rows
        else:
            for r in rows:
                tiva_by_id[r["arm_id"]] = r

    if include_tiva:
        tiva_rows = [tiva_by_id[aid] for aid in tiva_order]
        tiva_summary = summarize_scored_rows(tiva_rows, tau=TAU_PRIMARY)
        out["tiva_rows"] = tiva_rows
        out["tiva_summary"] = tiva_summary
        out["co_sv_hr_summary"] = summarize_co_sv_hr(tiva_rows)
        out["prop_only_hr_summary"] = summarize_prop_only_hr(tiva_rows)

    if include_sevo:
        sevo_rows = [row for k in _SEVO_CANONICAL_KEYS for row in sevo_by_key[k]]
        for r in sevo_rows:
            r["z_tau3"] = compute_z(r["model_pct"], r["observed_pct"], r["se_pct"], 3.0)
            r["z_tau0"] = compute_z(r["model_pct"], r["observed_pct"], r["se_pct"], 0.0)
            r["z_tau5"] = compute_z(r["model_pct"], r["observed_pct"], r["se_pct"], 5.0)
        out["sevo_rows"] = sevo_rows
        out["sevo_summary"] = summarize_scored_rows(sevo_rows, tau=TAU_PRIMARY)
    return out


def format_literature_table(result: dict[str, Any], title: str = "AnaSim literature evaluation") -> str:
    lines = [f"=== {title} ==="]
    ts = result["tiva_summary"]
    n_studies = round(ts["total_trial_weight"])
    lines.append(
        f"TIVA ({n_studies} studies / {ts['n_arms']} arms): J_TIVA_lit={ts['J_lit']:.2f} "
        f"(per study {ts['J_lit_per_study']:.2f}, cluster-wt {ts['J_lit_cluster_per_cluster']:.2f}), "
        f"tau_hat={ts['tau_hat_mom']:.2f}%, bias={ts['weighted_mean_bias_pct']:+.2f}%, "
        f"|z|<=2: {ts['n_abs_z_le_2']}/{ts['n_arms']}, |z|<=3: {ts['n_abs_z_le_3']}/{ts['n_arms']}, "
        f"max|z|={ts['max_abs_z']:.2f}"
    )
    lines.append(f"{'Arm':<56s} {'n':>4s} {'w':>5s} {'Obs%':>7s} {'Mod%':>7s} {'Err':>6s} {'SE%':>5s} {'z(3)':>6s} {'z(0)':>6s}")
    for r in result["tiva_rows"]:
        err = r["model_pct"] - r["observed_pct"]
        flag = " **" if abs(r["z_tau3"]) > 3.0 else (" *" if abs(r["z_tau3"]) > 2.0 else "")
        lines.append(
            f"{r['name'][:56]:<56s} {r['n']:4d} {r['weight']:5.2f} {r['observed_pct']:+7.1f} "
            f"{r['model_pct']:+7.1f} {err:+6.1f} {r['se_pct']:5.2f} {r['z_tau3']:+6.2f} {r['z_tau0']:+6.2f}{flag}"
        )
    if "prop_only_hr_summary" in result:
        ph = result["prop_only_hr_summary"]
        lines.append(
            f"Opioid-free propofol HR (unpremedicated; {ph['n_studies']} studies / {ph['n_arms']} arms): "
            f"weighted bias={ph['weighted_mean_hr_err_bpm']:+.2f} bpm, "
            f"weighted MAE={ph['weighted_hr_mae_bpm']:.2f} bpm"
        )
    if "sevo_rows" in result:
        ss = result["sevo_summary"]
        n_sevo_studies = round(ss["total_trial_weight"])
        lines.append("")
        lines.append(
            f"SEVO ({n_sevo_studies} studies / {ss['n_arms']} endpoints): J_sevo_lit={ss['J_lit']:.2f} "
            f"(per study {ss['J_lit_per_study']:.2f}, cluster-wt {ss['J_lit_cluster_per_cluster']:.2f}), "
            f"tau_hat={ss['tau_hat_mom']:.2f}%, bias={ss['weighted_mean_bias_pct']:+.2f}%, "
            f"|z|<=2: {ss['n_abs_z_le_2']}/{ss['n_arms']}, |z|<=3: {ss['n_abs_z_le_3']}/{ss['n_arms']}, "
            f"max|z|={ss['max_abs_z']:.2f}"
        )
        for r in result["sevo_rows"]:
            err = r["model_pct"] - r["observed_pct"]
            flag = " **" if abs(r["z_tau3"]) > 3.0 else (" *" if abs(r["z_tau3"]) > 2.0 else "")
            lines.append(
                f"{r['name'][:56]:<56s} {r['n']:4d} {r['weight']:5.2f} {r['observed_pct']:+7.1f} "
                f"{r['model_pct']:+7.1f} {err:+6.1f} {r['se_pct']:5.2f} {r['z_tau3']:+6.2f} {r['z_tau0']:+6.2f} "
                f"(ET {r['et_sevo_pct']:.2f}%){flag}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--override", type=str, default=None, help="JSON dict of HemodynamicConfig overrides.")
    parser.add_argument("--reference", action="store_true", help="Also run uncalibrated Su 2023 reference config.")
    parser.add_argument(
        "--sjoen-2023-schedule",
        choices=("stepdown", "scaled"),
        default="stepdown",
        help="Sjøen 2023 remifentanil schedule ('stepdown' inferred 1->8->5 at LOC, or legacy 'scaled' 0.69x).",
    )
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8))
    parser.add_argument("--malan-preload", type=float, default=0.0, help="Optional LR preload (mL) for Malan 1995.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    overrides = json.loads(args.override) if args.override else None
    cal = evaluate_anasim_literature(
        hemo_overrides=overrides,
        workers=args.workers,
        include_sevo=True,
        sjoen_2023_schedule=args.sjoen_2023_schedule,
        malan_preload_ml=args.malan_preload,
    )
    print(format_literature_table(cal, "AnaSim (calibrated default)"))

    payload: dict[str, Any] = {"calibrated": cal}
    if args.reference:
        ref = evaluate_anasim_literature(
            hemo_overrides=SU_2023_HEMO_OVERRIDES,
            workers=args.workers,
            include_sevo=True,
            sjoen_2023_schedule=args.sjoen_2023_schedule,
            malan_preload_ml=args.malan_preload,
        )
        print("\n" + format_literature_table(ref, "AnaSim (Su 2023 reference)"))
        payload["reference"] = ref

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
