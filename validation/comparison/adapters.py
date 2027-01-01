"""Verified adapters and metrics for comparing AnaSim, PAS 2.0, and AReS.

External repositories are loaded unmodified from ``validation/comparison/.external/``:
- PAS 2.0: ``AnesthesiaSimulation/Python_Anesthesia_Simulator``
- AReS:    ``ManuMerlo/AReS-Anesthesia-Response-Simulator``

Key API / convention differences handled explicitly here:
- Sex encoding: AnaSim uses ``"male"`` / ``"female"``; PAS uses ``1`` male / ``0`` female;
  AReS uses ``0`` male / ``1`` female.
- Patient argument order: PAS uses ``[age, height, weight, sex]``; AReS uses
  ``[height, weight, age, gender]``.
- Infusion rate units (all three PK engines use the same underlying math):
  propofol ``mg/s``, remifentanil ``ug/s``, norepinephrine ``ug/s``, rocuronium ``mg/s``.
- Time-stepping: AnaSim runs exact substeps at arbitrary ``dt``; PAS uses discrete
  ``ts = 1 s`` (ZOH / RK45); AReS's public ``Simulator`` requires ``t_s >= 2 s``
  (default ``5 s``). Because AReS's ``Patient.step`` builds ``t = np.arange(0, t_s, 1)``
  (span ``t_s - 1`` s per ``t_s`` step) and ``output_init`` sets initial hemodynamic states
  without updating ``_pd_hemo.base_{hr,sv,tpr}``, we provide both:
  1. ``as_shipped``: exact upstream ``AReS.simulator.Simulator`` API (``t_s = 5 s``).
  2. ``corrected``: diagnostic run using AReS's exact same PK/PD/ODE classes with
     anchored baseline equilibrium (``base_hr/sv/tpr`` updated to patient baseline) and
     exact 1-s integration span, so implementation bugs can be separated from model design.
"""

from __future__ import annotations

import importlib
import logging
import math
import sys
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from anasim.core.engine import SimulationEngine
from anasim.core.monitors import BIS_DISPLAY_TAU_S
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient as AnaPatient
from anasim.patient.pd import BISModel
from anasim.patient.pk_models import PropofolPKEleveld
from validation.stats import mean_ci as _stats_mean_ci
from validation.vitaldb.vitaldb_replay import (
    INTUBATION_PROFILE,
    hemo_override_context,
    step_headless,
)

COMP_DIR = Path(__file__).resolve().parent
EXTERNAL_DIR = COMP_DIR / ".external"
PAS_SRC = EXTERNAL_DIR / "PAS" / "src"
ARES_SRC = EXTERNAL_DIR / "AReS" / "python"
RESULTS_DIR = COMP_DIR / "results"

# Default Su 2023 baseline apparent SV used when CO/SV is unmeasured: 82.2 * (1 + 0.0899) = 89.59 mL.
SU_DEFAULT_APPARENT_SV_ML = 82.2 * (1.0 + 0.0899)

# Su 2023 turnover equilibration half-time: ln(2) / kout = ln(2) / 0.072 = 9.627 min.
SU_2023_TURNOVER_HALF_TIME_MIN = math.log(2.0) / 0.072

# AnaSim hemodynamic overrides restoring uncalibrated Su 2023 propofol-remifentanil parameters
# (removing all VitalDB-calibrated hemodynamic adjustments while preserving Su's kout=0.072/min
# equilibration timescale inside AnaSim's engine).
# Note: anasim/physiology/hemo_drugs.py clamps net remifentanil SV and HR effects to <= 0.0,
# so the positive Su 2023 slopes (sl_remi_hr=0.0327, sl_remi_sv=0.0581) only offset the negative
# propofol-remifentanil interaction terms (int_hr, int_sv) rather than raising HR/SV above baseline
# during remifentanil-only infusions.
SU_2023_HEMO_OVERRIDES: dict[str, Any] = {
    "fb": -0.661,
    "emax_prop_tpr": -0.778,
    "ec50_prop_sv": 0.44,
    "emax_prop_sv_typ": -0.154,
    "age_emax_sv": 0.0333,
    "emax_remi_tpr": -1.0,
    "sl_remi_hr": 0.0327,
    "sl_remi_sv": 0.0581,
    "int_tpr": 1.0,
    "int_hr": -0.119,
    "ec50_int_hr": 0.196,
    "int_sv": -0.212,
    "ec50_int_sv": 0.44,
    "prop_cv_half_time_by_age": ((30.0, SU_2023_TURNOVER_HALF_TIME_MIN), (80.0, SU_2023_TURNOVER_HALF_TIME_MIN)),
    "prop_cv_potency_by_age": ((65.0, 1.0), (77.5, 1.0)),
    "opioid_cv_half_time": SU_2023_TURNOVER_HALF_TIME_MIN,
    "opioid_cv_saturation": 1e6,
    "remi_vagal_hr": 0.0,
    "propofol_sympathetic_pooling": 0.0,
    "propofol_baseline_sensitivity": 0.0,
    "hr_feedback_anesthetic_depression": 0.0,
    "vasodil_refill_pv_per_mmhg": 0.0,
    "prop_symp_hr_emax": 0.0,
}


@dataclass(frozen=True)
class PatientSpec:
    """Common adult patient demographics and baselines across all three simulators."""

    age: float
    height_cm: float
    weight_kg: float
    sex: str  # "male" or "female"
    baseline_map: float = 90.0
    baseline_hr: float = 70.0
    baseline_hb: float | None = None
    renal_function: float = 1.0

    @property
    def pas_sex(self) -> int:
        return 1 if self.sex == "male" else 0

    @property
    def ares_gender(self) -> int:
        # AReS uses 0 = male, 1 = female (opposite of PAS).
        return 0 if self.sex == "male" else 1

    @property
    def pas_char(self) -> list[float]:
        return [float(self.age), float(self.height_cm), float(self.weight_kg), self.pas_sex]

    @property
    def pas_lbm(self) -> float:
        # James LBM formula used by PAS Patient.__init__
        if self.pas_sex == 1:
            return 1.1 * self.weight_kg - 128.0 * (self.weight_kg / self.height_cm) ** 2
        return 1.07 * self.weight_kg - 148.0 * (self.weight_kg / self.height_cm) ** 2

    @property
    def ares_data(self) -> list[float]:
        return [float(self.height_cm), float(self.weight_kg), float(self.age), self.ares_gender]

    def to_anasim_patient(self) -> AnaPatient:
        kwargs: dict[str, Any] = dict(
            age=float(self.age),
            weight=float(self.weight_kg),
            height=float(self.height_cm),
            sex=self.sex,
            baseline_map=float(self.baseline_map),
            baseline_hr=float(self.baseline_hr),
            renal_function=float(self.renal_function),
        )
        if self.baseline_hb is not None:
            kwargs["baseline_hb"] = float(self.baseline_hb)
        return AnaPatient(**kwargs)


def import_pas() -> dict[str, Any]:
    """Import PAS 2.0 core model classes directly, bypassing PAS's broken top-level __init__."""
    if not (PAS_SRC / "python_anesthesia_simulator").is_dir():
        raise FileNotFoundError(f"PAS source not found at {PAS_SRC}")
    if "python_anesthesia_simulator" not in sys.modules:
        pkg = types.ModuleType("python_anesthesia_simulator")
        pkg.__path__ = [str(PAS_SRC / "python_anesthesia_simulator")]
        sys.modules["python_anesthesia_simulator"] = pkg
    dist_mod = importlib.import_module("python_anesthesia_simulator.disturbances")
    pd_mod = importlib.import_module("python_anesthesia_simulator.pd_models")
    pk_mod = importlib.import_module("python_anesthesia_simulator.pk_models")
    return {
        "CompartmentModel": pk_mod.CompartmentModel,
        "BIS_model": pd_mod.BIS_model,
        "Hemo_meca_PD_model": pd_mod.Hemo_meca_PD_model,
        "TOF_model": pd_mod.TOF_model,
        "Disturbances": dist_mod.Disturbances,
    }


def import_ares() -> dict[str, Any]:
    """Import unmodified upstream AReS Python modules."""
    if not (ARES_SRC / "AReS").is_dir():
        raise FileNotFoundError(f"AReS source not found at {ARES_SRC}")
    if str(ARES_SRC) not in sys.path:
        sys.path.insert(0, str(ARES_SRC))
    logging.getLogger().setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dist_mod = importlib.import_module("AReS.disturbance")
        pd_mod = importlib.import_module("AReS.pharmacodynamics")
        pk_mod = importlib.import_module("AReS.pharmacokinetics")
        sim_mod = importlib.import_module("AReS.simulator")
        enum_mod = importlib.import_module("AReS.utils.enums")
    return {
        "Simulator": sim_mod.Simulator,
        "Pharmacokinetic": pk_mod.Pharmacokinetic,
        "PharmacodynamicDoH": pd_mod.PharmacodynamicDoH,
        "PharmacodynamicHemo": pd_mod.PharmacodynamicHemo,
        "PharmacodynamicNMB": pd_mod.PharmacodynamicNMB,
        "Disturbance": dist_mod.Disturbance,
        "Model": enum_mod.Model,
        "DoHMeasure": enum_mod.DoHMeasure,
        "Interaction": enum_mod.Interaction,
        "BloodSampling": enum_mod.BloodSampling,
        "DisturbanceType": enum_mod.DisturbanceType,
        "Drug": enum_mod.Drug,
    }


# ---------------------------------------------------------------------------
# Varvel & standard PK/PD error metrics + patient-level bootstrap CIs
# ---------------------------------------------------------------------------

def varvel_case_metrics(
    times_s: np.ndarray,
    predicted: np.ndarray,
    measured: np.ndarray,
) -> dict[str, float]:
    """Compute Varvel 1992 metrics plus Bias, MAE, RMSE for a single patient trace.

    PE_i = 100 * (measured_i - predicted_i) / predicted_i  (standard Varvel sign convention)
    Error_i = predicted_i - measured_i                     (AnaSim validation convention)
    """
    mask = np.isfinite(predicted) & np.isfinite(measured) & (predicted > 1e-6) & (measured > 1e-6)
    if mask.sum() < 2:
        return {
            "bias": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "mdpe": float("nan"),
            "mdape": float("nan"),
            "wobble": float("nan"),
            "divergence": float("nan"),
        }
    t_hr = (times_s[mask] - times_s[mask][0]) / 3600.0
    p = predicted[mask]
    m = measured[mask]
    err = p - m
    pe = 100.0 * (m - p) / p
    ape = np.abs(pe)
    mdpe = float(np.median(pe))
    mdape = float(np.median(ape))
    wobble = float(np.median(np.abs(pe - mdpe)))
    span_hr = float(t_hr[-1] - t_hr[0])
    if span_hr > 1e-4 and len(t_hr) >= 3:
        t_c = t_hr - np.mean(t_hr)
        denom = float(np.dot(t_c, t_c))
        divergence = float(np.dot(t_c, ape - np.mean(ape)) / denom) if denom > 1e-12 else float("nan")
    else:
        divergence = float("nan")
    return {
        "bias": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(float(np.mean(err ** 2)))),
        "mdpe": mdpe,
        "mdape": mdape,
        "wobble": wobble,
        "divergence": divergence,
    }


def bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    stat: str = "mean",
    n_boot: int = 1000,
    seed: int = 20261128,
) -> tuple[float, float, float]:
    """Patient-level percentile bootstrap point estimate and 95% CI."""
    return _stats_mean_ci(values, n_boot=n_boot, seed=seed, stat=stat)


def fmt_ci(pt: float, lo: float, hi: float, digits: int = 2) -> str:
    if not np.isfinite(pt):
        return "-"
    return f"{pt:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


# ---------------------------------------------------------------------------
# 1. BIS replay adapters (1-second uniform grid -> BIS array)
# ---------------------------------------------------------------------------

def replay_bis_anasim(
    spec: PatientSpec,
    dt: float,
    u_prop_mg_s: np.ndarray,
    *,
    concomitant_opioids: bool = True,
) -> np.ndarray:
    """AnaSim Eleveld propofol PK + BIS with 2 s display filter (matching vitaldb_replay.py)."""
    n = len(u_prop_mg_s)
    patient = spec.to_anasim_patient()
    pk = PropofolPKEleveld(patient, concomitant_opioids=concomitant_opioids)
    bis = BISModel(patient)
    out = np.empty(n, dtype=float)
    smooth = out[0] = float(bis.baseline)
    alpha = -math.expm1(-dt / BIS_DISPLAY_TAU_S)
    for i in range(1, n):
        pk.step(dt, float(u_prop_mg_s[i - 1]))
        target = bis.step(dt, pk.state.ce)
        smooth += alpha * (target - smooth)
        out[i] = smooth
    return out


def replay_bis_pas(
    spec: PatientSpec,
    dt: float,
    u_prop_mg_s: np.ndarray,
    u_remi_ug_s: np.ndarray | None = None,
    *,
    model_propo: str = "Eleveld",
    model_remi: str = "Eleveld",
    model_bis: str = "Eleveld",
    opiate: bool = True,
) -> np.ndarray:
    """PAS 2.0 propofol (+ optional remifentanil) PK -> BIS on a uniform ``dt`` grid."""
    pas = import_pas()
    pk_p = pas["CompartmentModel"](
        spec.pas_char, spec.pas_lbm, drug="Propofol", model=model_propo, ts=dt, opiate=opiate
    )
    xp = pk_p.full_sim(np.asarray(u_prop_mg_s, dtype=float))
    if u_remi_ug_s is not None and model_bis != "Eleveld":
        pk_r = pas["CompartmentModel"](
            spec.pas_char, spec.pas_lbm, drug="Remifentanil", model=model_remi, ts=dt
        )
        xr = pk_r.full_sim(np.asarray(u_remi_ug_s, dtype=float))
        ce_r = xr[3, :]
    else:
        ce_r = None
    bis_m = pas["BIS_model"](hill_model=model_bis, ts=dt, age=spec.age)
    return np.asarray(bis_m.full_sim(xp[3, :], ce_r), dtype=float)


def _bin_average(arr: np.ndarray, step: int) -> np.ndarray:
    n_bins = len(arr) // step
    if n_bins == 0:
        return np.zeros(0, dtype=float)
    return arr[: n_bins * step].reshape(n_bins, step).mean(axis=1)


def _ares_bis_exact_1s(
    spec: PatientSpec,
    u_prop_mg_s: np.ndarray,
    u_remi_ug_s: np.ndarray | None,
    *,
    interaction_name: str = "SURFACE",
    remi_model_name: str = "ELEVELD",
    opiates: bool = True,
) -> np.ndarray:
    """Diagnostic AReS BIS using AReS's exact state-space classes in continuous 1-s ``lsim``.

    Eliminates AReS's ``t = np.arange(0, t_s, 1)`` 1-second-per-step truncation bug so
    AReS's PK/PD/BIS-sensor-filter equations can be evaluated cleanly without time drift.
    """
    ares = import_ares()
    Model = ares["Model"]
    BloodSampling = ares["BloodSampling"]
    Drug = ares["Drug"]

    n = len(u_prop_mg_s)
    t = np.arange(n, dtype=float)
    bmi = spec.weight_kg / (0.01 * spec.height_cm) ** 2
    num = 9.27 * 1000.0 * spec.weight_kg
    den = (6.68 * 1000.0 + 216.0 * bmi) if spec.ares_gender == 0 else (8.78 * 1000.0 + 244.0 * bmi)
    lbm = num / den
    kwargs = {
        "age": spec.age,
        "weight": spec.weight_kg,
        "height": spec.height_cm,
        "gender": spec.ares_gender,
        "bmi": bmi,
        "lbm": lbm,
        "opiates": opiates,
        "blood_sampling": BloodSampling.ARTERIAL,
    }
    pk_p = ares["Pharmacokinetic"].create(Drug.PROPOFOL, Model.ELEVELD, **kwargs)
    rmod = Model.ELEVELD if remi_model_name == "ELEVELD" else Model.MINTO
    pk_r = ares["Pharmacokinetic"].create(Drug.REMIFENTANIL, rmod, **kwargs)
    pd_doh = ares["PharmacodynamicDoH"](model_prop=Model.ELEVELD, model_remi=rmod, **kwargs)

    from scipy import signal

    _, cp_p, _ = signal.lsim(pk_p.ss, np.asarray(u_prop_mg_s, dtype=float), t)
    cp_p = np.maximum(cp_p, 0.0)
    _, ce_p, _ = signal.lsim(pd_doh.pd_prop_ce, cp_p, t)
    ce_p = np.maximum(ce_p, 0.0)

    if u_remi_ug_s is not None and interaction_name == "SURFACE":
        _, cp_r, _ = signal.lsim(pk_r.ss, np.asarray(u_remi_ug_s, dtype=float), t)
        cp_r = np.maximum(cp_r, 0.0)
        _, ce_r, _ = signal.lsim(pd_doh.pd_remi_ce, cp_r, t)
        ce_r = np.maximum(ce_r, 0.0)
    else:
        ce_r = np.zeros(n, dtype=float)

    dbis, bis_lti = ares["PharmacodynamicDoH"].bis_sensor_dynamics()
    _, ce_f, _ = signal.lsim(bis_lti, ce_p, t)
    _, ce_f, _ = signal.lsim(dbis, ce_f, t)
    ce_f = np.maximum(ce_f, 0.0)

    if interaction_name == "SURFACE":
        return np.asarray(pd_doh.responseSurfaceModel(ce_f, ce_r), dtype=float)
    return np.asarray(pd_doh.hillfun(ce_f), dtype=float)


def replay_bis_ares(
    spec: PatientSpec,
    dt: float,
    u_prop_mg_s: np.ndarray,
    u_remi_ug_s: np.ndarray | None = None,
    *,
    interaction_name: str = "SURFACE",
    remi_model_name: str = "ELEVELD",
    opiates: bool = True,
    mode: str = "as_shipped",
    t_s: int = 5,
) -> np.ndarray:
    """Replay AReS BIS on a 1-s grid.

    ``mode='as_shipped'`` reproduces AReS's default ``t_s=5`` stepping using its ``Patient``
    PK and DoH methods without the uncoupled hemodynamic ODE. ``mode='exact_1s'`` evaluates AReS's exact state-space models
    on the full 1-s vector without the ``t_s-1`` step truncation bug.
    """
    if abs(dt - 1.0) > 1e-6:
        raise ValueError("replay_bis_ares expects dt = 1.0 s input grids")
    if mode not in ("as_shipped", "exact_1s"):
        raise ValueError(f"replay_bis_ares mode must be 'as_shipped' or 'exact_1s', got {mode!r}")
    n = len(u_prop_mg_s)
    if mode == "exact_1s":
        return _ares_bis_exact_1s(
            spec,
            u_prop_mg_s,
            u_remi_ug_s,
            interaction_name=interaction_name,
            remi_model_name=remi_model_name,
            opiates=opiates,
        )

    ares = import_ares()
    Model = ares["Model"]
    Interaction = ares["Interaction"]
    DoHMeasure = ares["DoHMeasure"]
    BloodSampling = ares["BloodSampling"]

    rmod = Model.ELEVELD if remi_model_name == "ELEVELD" else Model.MINTO
    inter = Interaction.SURFACE if interaction_name == "SURFACE" else Interaction.NO_INTERACTION
    n_steps = math.ceil(n / t_s)
    t_sim = n_steps * t_s

    u_p_pad = np.zeros(t_sim, dtype=float)
    u_p_pad[:n] = u_prop_mg_s
    u_r_pad = np.zeros(t_sim, dtype=float)
    if u_remi_ug_s is not None:
        u_r_pad[:n] = u_remi_ug_s

    u_p_bins = _bin_average(u_p_pad, t_s)
    u_r_bins = _bin_average(u_r_pad, t_s)

    sim = ares["Simulator"]()
    sim.init_simulation_from_data(
        spec.ares_data,
        t_sim=t_sim,
        t_s=t_s,
        opiates=opiates,
        blood_sampling=BloodSampling.ARTERIAL,
        pk_models={"prop": Model.ELEVELD, "remi": rmod},
        pd_models={"prop": Model.ELEVELD, "remi": rmod},
        interaction=inter,
        doh_measure=DoHMeasure.BIS,
    )
    # AReS BIS has no feedback from hemodynamics; call Patient's exact PK and DoH
    # methods on t_step = np.arange(0, t_s, 1) to match one_step_simulation without solve_ivp.
    from scipy import signal

    pat = sim._current_patient
    t_step = np.arange(0, t_s, 1)
    bis_chunks = []
    for k in range(n_steps):
        u_p_arr = np.full(t_step.shape, float(u_p_bins[k]))
        u_r_arr = np.full(t_step.shape, float(u_r_bins[k]))
        zeros = np.zeros_like(u_p_arr)
        cp_p, cp_r, _, _ = pat._compute_plasma_concentration(u_p_arr, u_r_arr, zeros, zeros, t_step)
        _, ce_p, x_ce_p = signal.lsim(pat._pd_doh.pd_prop_ce, cp_p, t_step, X0=pat._x_ce_prop)
        _, ce_r, x_ce_r = signal.lsim(pat._pd_doh.pd_remi_ce, cp_r, t_step, X0=pat._x_ce_remi)
        ce_p = np.maximum(ce_p, 0.0)
        ce_r = np.maximum(ce_r, 0.0)
        pat._x_ce_prop = x_ce_p[-1]
        pat._x_ce_remi = x_ce_r[-1]
        bis_interval = np.asarray(pat._compute_BIS(ce_p, ce_r, t_step), dtype=float)
        bis_chunks.append(bis_interval)
        pat._time += t_s
    return np.concatenate(bis_chunks)[:n]


# ---------------------------------------------------------------------------
# 2. Hemodynamic replay adapters (1-second uniform grid -> dict of MAP, HR, CO, SV)
# ---------------------------------------------------------------------------

def replay_hemo_anasim(
    spec: PatientSpec,
    u_prop_mg_s: np.ndarray,
    u_remi_ug_s: np.ndarray,
    *,
    u_nore_ug_s: np.ndarray | None = None,
    dt: float = 1.0,
    hemo_overrides: dict[str, Any] | None = None,
    vent_start_s: float | None = 90.0,
    airway_mode: str = "ETT",
    peep: float = 5.0,
    vent_rr: int = 12,
    vent_vt_l: float | None = None,
    vent_ie: str = "1:2",
    fgf_o2: float = 1.0,
    fgf_air: float = 1.0,
    initial_fgf_o2: float = 6.0,
    initial_fgf_air: float = 0.0,
    preload_crystalloid_ml: float = 0.0,
    preload_colloid_ml: float = 0.0,
    preload_settle_s: float = 600.0,
    preload_after_baseline: bool = False,
    intub_s: float | None = None,
    intubation_profile: str = INTUBATION_PROFILE,
    surgery_start_s: float | None = None,
    surgery_end_s: float | None = None,
    extra_boluses: list[tuple[float, str, float]] | None = None,
    bleed_rate_ml_min: float = 0.0,
    concomitant_opioids: bool = True,
    maintenance_fluid_ml_hr: float = 150.0,
) -> dict[str, np.ndarray]:
    """Run headless AnaSim TIVA hemodynamic replay on a uniform ``dt`` grid."""
    n = len(u_prop_mg_s)
    pat = spec.to_anasim_patient()
    with hemo_override_context(hemo_overrides):
        eng = SimulationEngine(
            pat,
            SimulationConfig(
                mode="awake",
                dt=dt,
                concomitant_opioids=concomitant_opioids,
                rng_seed=1,
                maintenance_fluid_ml_hr=maintenance_fluid_ml_hr,
            ),
        )
        eng.start()
        eng.set_airway_mode("Mask")
        eng.set_fgf(initial_fgf_o2, initial_fgf_air)

        def _apply_preload() -> None:
            if preload_crystalloid_ml > 0.0 or preload_colloid_ml > 0.0:
                if preload_crystalloid_ml > 0.0:
                    eng.give_fluid(preload_crystalloid_ml)
                if preload_colloid_ml > 0.0:
                    # Colloid preloads (including 6% HES / Voluven) are approximated via albumin.
                    eng.give_albumin(preload_colloid_ml)
                settle_steps = max(1, round(preload_settle_s / dt))
                for _ in range(settle_steps):
                    step_headless(eng, dt)

        # When preload precedes baseline measurement, settle before recording t=0; when baseline
        # was recorded before preload (e.g., preoperative afternoon in Keyl 2000), capture awake
        # reference values first and then administer the preload before induction starts.
        if not preload_after_baseline:
            _apply_preload()

        vt = vent_vt_l if vent_vt_l is not None else min(0.6, 0.008 * pat.predicted_body_weight())
        pending = sorted(extra_boluses or [], key=lambda x: x[0])
        vent_on = False
        intub_done = False
        surg_started = False
        surg_stopped = False

        out_map = np.empty(n, dtype=float)
        out_sbp = np.empty(n, dtype=float)
        out_hr = np.empty(n, dtype=float)
        out_co = np.empty(n, dtype=float)
        out_sv = np.empty(n, dtype=float)
        out_bis = np.empty(n, dtype=float)
        out_map[0] = eng.state.map
        out_sbp[0] = eng.state.sbp
        out_hr[0] = eng.state.hr
        out_co[0] = eng.state.co
        out_sv[0] = eng.state.sv
        out_bis[0] = eng.state.bis

        if preload_after_baseline:
            _apply_preload()

        for i in range(1, n):
            now = (i - 1) * dt
            while pending and pending[0][0] <= now:
                _, name, dose = pending.pop(0)
                eng.give_drug_bolus(name, dose)
            if not vent_on and vent_start_s is not None and now >= vent_start_s:
                eng.set_airway_mode(airway_mode)
                eng.set_vent_settings(rr=vent_rr, vt=vt, peep=peep, ie=vent_ie, mode="VCV")
                eng.set_vent_power(True)
                eng.set_fgf(fgf_o2, fgf_air)
                vent_on = True
            if not intub_done and intub_s is not None and now >= intub_s:
                if not vent_on or eng.state.airway_mode.value != "ETT":
                    eng.set_airway_mode("ETT")
                    eng.set_vent_settings(rr=vent_rr, vt=vt, peep=peep, ie=vent_ie, mode="VCV")
                    eng.set_vent_power(True)
                    eng.set_fgf(fgf_o2, fgf_air)
                    vent_on = True
                eng.start_disturbance(intubation_profile)
                intub_done = True
            if not surg_started and surgery_start_s is not None and now >= surgery_start_s:
                eng.start_disturbance("stim_sustained_surgery")
                if bleed_rate_ml_min > 0.0:
                    eng.start_hemorrhage(bleed_rate_ml_min)
                surg_started = True
            if not surg_stopped and surgery_end_s is not None and now >= surgery_end_s:
                eng.stop_disturbance()
                if bleed_rate_ml_min > 0.0:
                    eng.stop_hemorrhage()
                surg_stopped = True

            eng.infusion_rates["propofol"] = float(u_prop_mg_s[i - 1])
            eng.infusion_rates["remi"] = float(u_remi_ug_s[i - 1])
            if u_nore_ug_s is not None:
                eng.infusion_rates["nore"] = float(u_nore_ug_s[i - 1])
            step_headless(eng, dt)
            out_map[i] = eng.state.map
            out_sbp[i] = eng.state.sbp
            out_hr[i] = eng.state.hr
            out_co[i] = eng.state.co
            out_sv[i] = eng.state.sv
            out_bis[i] = eng.state.bis

    return {"map": out_map, "sbp": out_sbp, "hr": out_hr, "co": out_co, "sv": out_sv, "bis": out_bis}


def replay_hemo_pas(
    spec: PatientSpec,
    u_prop_mg_s: np.ndarray,
    u_remi_ug_s: np.ndarray,
    *,
    u_nore_ug_s: np.ndarray | None = None,
    dt: float = 1.0,
    hemo_model: str = "Su",
    nore_pk_model: str = "Beloeil",
    nore_pd_model: str = "Beloeil",
    model_propo: str = "Eleveld",
    model_remi: str = "Eleveld",
    opiate: bool = True,
    dist_profile: str | None = None,
    intub_s: float | None = None,
    surgery_start_s: float | None = None,
    sv_base_ml: float | None = None,
) -> dict[str, np.ndarray]:
    """Run PAS 2.0 hemodynamic replay on a uniform ``dt`` grid."""
    pas = import_pas()
    n = len(u_prop_mg_s)
    pk_p = pas["CompartmentModel"](
        spec.pas_char, spec.pas_lbm, drug="Propofol", model=model_propo, ts=dt, opiate=opiate
    )
    pk_r = pas["CompartmentModel"](
        spec.pas_char, spec.pas_lbm, drug="Remifentanil", model=model_remi, ts=dt
    )
    xp = pk_p.full_sim(np.asarray(u_prop_mg_s, dtype=float))
    xr = pk_r.full_sim(np.asarray(u_remi_ug_s, dtype=float))

    if u_nore_ug_s is not None and np.any(u_nore_ug_s > 0.0):
        pk_n = pas["CompartmentModel"](
            spec.pas_char, spec.pas_lbm, drug="Norepinephrine", model=nore_pk_model, ts=dt
        )
        xn = pk_n.full_sim(np.asarray(u_nore_ug_s, dtype=float))
        cn = xn[:] if xn.ndim == 1 else xn[0, :]
        # For Li/Oualha endogenous baseline, subtract baseline endogenous concentration so
        # zero-infusion steady state does not double-count against baseline_map.
        if nore_pk_model in ("Li", "Oualha"):
            cn = np.maximum(0.0, cn - float(cn[0]))
    else:
        cn = np.zeros(n, dtype=float)

    sv0 = float(sv_base_ml) if sv_base_ml is not None else SU_DEFAULT_APPARENT_SV_ML
    hemo_m = pas["Hemo_meca_PD_model"](
        age=spec.age,
        ts=dt,
        model=hemo_model,
        nore_model=nore_pd_model,
        hr_base=spec.baseline_hr,
        sv_base=sv0,
        map_base=spec.baseline_map,
    )

    dist_hemo = np.zeros((n, 3), dtype=float)
    if dist_profile == "VitalDB":
        if intub_s is not None and intub_s < 0.0:
            raise ValueError(
                f"replay_hemo_pas received negative intub_s={intub_s}; "
                "upstream PAS Disturbances silently drops negative intubation indices"
            )
        if surgery_start_s is not None and surgery_start_s < 0.0:
            raise ValueError(
                f"replay_hemo_pas received negative surgery_start_s={surgery_start_s}; "
                "upstream PAS Disturbances indexes negative start times from the end of its buffer"
            )
        # Upstream PAS Disturbances precomputes a fixed 10,000-s disturbance horizon; omitted
        # events are parked at 10,000 s (and any event >= 10,000 s is clamped to that horizon).
        t_int = round(intub_s) if intub_s is not None else 10000
        t_surg = round(surgery_start_s) if surgery_start_s is not None else 10000
        dist_obj = pas["Disturbances"](
            dist_profil="VitalDB",
            start_intub_time=min(t_int, 10000),
            start_surgery_time=min(t_surg, 10000),
        )
        t_vec = np.arange(n, dtype=float) * dt
        vals = dist_obj.compute_dist(t_vec)
        if intub_s is None and surgery_start_s is None:
            dist_hemo[:] = 0.0
        else:
            dist_hemo[:, 0] = vals[3]
            dist_hemo[:, 1] = vals[4]
            dist_hemo[:, 2] = vals[5]

    y = hemo_m.full_sim(xp[0, :], xr[0, :], cn, disturbances=dist_hemo)
    return {
        "tpr": y[:, 0],
        "sv": y[:, 1],
        "hr": y[:, 2],
        "map": y[:, 3],
        "co": y[:, 4],
    }


def _build_ares_stimuli(
    t_sim: int,
    t_s: int,
    intub_s: float | None,
    surgery_start_s: float | None,
    DisturbanceType: Any,
) -> dict[int, tuple[Any, int, list[float]]] | None:
    """Build a valid AReS disturbance schedule respecting AReS's sequence invariants.

    AReS requires: (1) intubation is the first event in induction mode; (2) no overlapping
    durations; (3) every event ends within ``t_sim``; (4) every INCISION is paired with a
    SUTURE event. A zero-amplitude terminal SUTURE satisfies (4) without distorting maintenance.
    """
    stimuli: dict[int, tuple[Any, int, list[float]]] = {}
    intub_end = -1
    if intub_s is not None:
        k_int = round(intub_s / t_s) * t_s
        if 0 <= k_int < t_sim:
            dur_int = min(120, t_sim - k_int)
            if dur_int >= max(t_s, 10):
                stimuli[k_int] = (DisturbanceType.INTUBATION, dur_int, [10, 10, 20])
                intub_end = k_int + dur_int
    if surgery_start_s is not None and intub_end >= 0:
        k_surg = round(surgery_start_s / t_s) * t_s
        suture_dur = max(t_s, 10)
        k_suture = ((t_sim - suture_dur) // t_s) * t_s
        if k_surg >= intub_end and k_suture > k_surg + max(t_s, 10):
            dur_inc = min(120, k_suture - k_surg)
            if dur_inc >= max(t_s, 10):
                stimuli[k_surg] = (DisturbanceType.INCISION, dur_inc, [10, 10, 20])
                stimuli[k_suture] = (DisturbanceType.SUTURE, suture_dur, [0, 0, 0])
    return stimuli if stimuli else None


def _ares_hemo_corrected_1s(
    spec: PatientSpec,
    u_prop_mg_s: np.ndarray,
    u_remi_ug_s: np.ndarray,
    u_nore_ug_s: np.ndarray | None,
    *,
    remi_model_name: str = "ELEVELD",
    opiates: bool = True,
    sv_base_ml: float | None = None,
    intub_s: float | None = None,
    surgery_start_s: float | None = None,
    seed_disturbance: int = 42,
) -> dict[str, np.ndarray]:
    """Diagnostic AReS hemodynamic replay fixing the two upstream Python bugs:

    1. Updates ``_pd_hemo.base_{hr,sv,tpr}`` so the ODE equilibrium matches ``baseline_map/hr``.
    2. Integrates on exact 1-s steps without ``t = np.arange(0, t_s, 1)`` losing 1 s per step.
    Uses AReS's unmodified ``Pharmacokinetic``, ``PharmacodynamicHemo``, and ``Disturbance`` math.
    """
    ares = import_ares()
    Model = ares["Model"]
    BloodSampling = ares["BloodSampling"]
    Drug = ares["Drug"]
    DisturbanceType = ares["DisturbanceType"]

    n = len(u_prop_mg_s)
    t = np.arange(n, dtype=float)
    bmi = spec.weight_kg / (0.01 * spec.height_cm) ** 2
    num = 9.27 * 1000.0 * spec.weight_kg
    den = (6.68 * 1000.0 + 216.0 * bmi) if spec.ares_gender == 0 else (8.78 * 1000.0 + 244.0 * bmi)
    lbm = num / den
    kwargs = {
        "age": spec.age,
        "weight": spec.weight_kg,
        "height": spec.height_cm,
        "gender": spec.ares_gender,
        "bmi": bmi,
        "lbm": lbm,
        "opiates": opiates,
        "blood_sampling": BloodSampling.ARTERIAL,
    }
    rmod = Model.ELEVELD if remi_model_name == "ELEVELD" else Model.MINTO
    pk_p = ares["Pharmacokinetic"].create(Drug.PROPOFOL, Model.ELEVELD, **kwargs)
    pk_r = ares["Pharmacokinetic"].create(Drug.REMIFENTANIL, rmod, **kwargs)
    pk_n = ares["Pharmacokinetic"].create(Drug.NOREPINEPHRINE, Model.JOACHIM, **kwargs)

    from scipy import signal
    from scipy.integrate import solve_ivp

    _, cp_p, _ = signal.lsim(pk_p.ss, np.asarray(u_prop_mg_s, dtype=float), t)
    _, cp_r, _ = signal.lsim(pk_r.ss, np.asarray(u_remi_ug_s, dtype=float), t)
    cp_p = np.maximum(cp_p, 0.0)
    cp_r = np.maximum(cp_r, 0.0)

    pd_hemo = ares["PharmacodynamicHemo"](spec.age)
    sv_app = float(sv_base_ml) if sv_base_ml is not None else SU_DEFAULT_APPARENT_SV_ML
    pd_hemo.base_hr = spec.baseline_hr / (1.0 + pd_hemo.ltde_hr)
    pd_hemo.base_sv = sv_app / (1.0 + pd_hemo.ltde_sv)
    pd_hemo.base_tpr = spec.baseline_map / (spec.baseline_hr * sv_app)

    if u_nore_ug_s is not None and np.any(u_nore_ug_s > 0.0):
        u_n_nmol_s = np.asarray(u_nore_ug_s, dtype=float) * 1000.0 / 169.18
        _, c_n, _ = signal.lsim(pk_n.ss, u_n_nmol_s, t)
        c_n = np.maximum(c_n, 0.0)
        _, c_n_del, _ = signal.lsim(pd_hemo.get_nore_delay_ss(), c_n, t)
        c_n_del = np.maximum(c_n_del, 0.0)
        map_nore = pd_hemo.hillfun(c_n_del, "map")
        co_nore = pd_hemo.hillfun(c_n_del, "co")
    else:
        map_nore = np.zeros(n, dtype=float)
        co_nore = np.zeros(n, dtype=float)

    stimuli = _build_ares_stimuli(n, 1, intub_s, surgery_start_s, DisturbanceType)
    dist_model = (
        ares["Disturbance"](n, stimuli, False, seed_disturbance, False)
        if stimuli is not None
        else None
    )

    y = np.array([pd_hemo.base_tpr, pd_hemo.base_sv, pd_hemo.base_hr, 0.0, 0.0], dtype=float)
    tpr_arr = np.empty(n, dtype=float)
    sv_arr = np.empty(n, dtype=float)
    hr_arr = np.empty(n, dtype=float)
    tpr_arr[0] = y[0]
    hr_arr[0] = y[2] + pd_hemo.base_hr * pd_hemo.ltde_hr
    sv_arr[0] = y[1] + pd_hemo.base_sv * pd_hemo.ltde_sv

    # Apply each scheduled disturbance once beforehand (cp_p and cp_r are already precomputed);
    # firing inside the overlapping [start, end] 5-s ODE blocks would double-apply multiples of 5 s.
    if dist_model is not None and stimuli is not None:
        for k in sorted(stimuli):
            if 0 <= k < n:
                dist_model.get_disturbances(k, float(cp_p[k]), float(cp_r[k]))

    # Integrate in 5-s blocks with 1-s evaluation using block-mean concentrations.
    block = 5
    for start in range(0, n - 1, block):
        end = min(start + block, n - 1)
        cp_m = float(np.mean(cp_p[start : end + 1]))
        cr_m = float(np.mean(cp_r[start : end + 1]))
        t_eval = np.arange(start, end + 1, dtype=float)
        sol = solve_ivp(
            pd_hemo.ode_prop_hemodynamic,
            [float(start), float(end)],
            y,
            args=(cp_m, cr_m),
            t_eval=t_eval,
            rtol=1e-3,
            atol=1e-5,
        )
        y_block = sol.y
        for idx, k in enumerate(range(start + 1, end + 1), start=1):
            yk = y_block[:, idx]
            tpr_arr[k] = yk[0]
            hr_k = yk[2] + yk[3] + pd_hemo.base_hr * pd_hemo.ltde_hr
            sv_k = (yk[1] + yk[4] + pd_hemo.base_sv * pd_hemo.ltde_sv) * (
                1.0 - pd_hemo.hr_sv * math.log(max(1e-6, hr_k) / (pd_hemo.base_hr * (1.0 + pd_hemo.ltde_hr)))
            )
            hr_arr[k] = hr_k
            sv_arr[k] = sv_k
        y = y_block[:, -1]

    if dist_model is not None:
        hr_d = dist_model.hr_values[:n]
        map_d = dist_model.map_values[:n]
        tpr_arr = (tpr_arr * hr_arr + map_d / np.maximum(sv_arr, 1e-3)) / np.maximum(hr_arr + hr_d, 1e-3)
        hr_arr = hr_arr + hr_d

    co_arr = hr_arr * sv_arr / 1000.0 + co_nore
    map_arr = tpr_arr * (hr_arr * sv_arr) + map_nore
    return {"tpr": tpr_arr, "sv": sv_arr, "hr": hr_arr, "map": map_arr, "co": co_arr}


def replay_hemo_ares(
    spec: PatientSpec,
    u_prop_mg_s: np.ndarray,
    u_remi_ug_s: np.ndarray,
    *,
    u_nore_ug_s: np.ndarray | None = None,
    dt: float = 1.0,
    remi_model_name: str = "ELEVELD",
    opiates: bool = True,
    sv_base_ml: float | None = None,
    intub_s: float | None = None,
    surgery_start_s: float | None = None,
    mode: str = "as_shipped",
    t_s: int = 5,
    seed_disturbance: int = 42,
) -> dict[str, np.ndarray]:
    """Run AReS hemodynamic replay on a 1-s grid.

    ``mode='as_shipped'`` uses AReS's public ``Simulator`` API (``t_s = 5 s``).
    ``mode='corrected'`` uses AReS's exact PK/PD/ODE classes with anchored baseline and exact 1-s dt.
    """
    if abs(dt - 1.0) > 1e-6:
        raise ValueError("replay_hemo_ares expects dt = 1.0 s input grids")
    if mode not in ("as_shipped", "corrected"):
        raise ValueError(f"replay_hemo_ares mode must be 'as_shipped' or 'corrected', got {mode!r}")
    if mode == "corrected":
        return _ares_hemo_corrected_1s(
            spec,
            u_prop_mg_s,
            u_remi_ug_s,
            u_nore_ug_s,
            remi_model_name=remi_model_name,
            opiates=opiates,
            sv_base_ml=sv_base_ml,
            intub_s=intub_s,
            surgery_start_s=surgery_start_s,
            seed_disturbance=seed_disturbance,
        )

    ares = import_ares()
    Model = ares["Model"]
    Interaction = ares["Interaction"]
    DoHMeasure = ares["DoHMeasure"]
    BloodSampling = ares["BloodSampling"]
    DisturbanceType = ares["DisturbanceType"]

    n = len(u_prop_mg_s)
    n_steps = math.ceil(n / t_s)
    t_sim = n_steps * t_s

    u_p_pad = np.zeros(t_sim, dtype=float)
    u_p_pad[:n] = u_prop_mg_s
    u_r_pad = np.zeros(t_sim, dtype=float)
    u_r_pad[:n] = u_remi_ug_s
    u_n_pad = np.zeros(t_sim, dtype=float)
    if u_nore_ug_s is not None:
        u_n_pad[:n] = u_nore_ug_s

    u_p_bins = _bin_average(u_p_pad, t_s)
    u_r_bins = _bin_average(u_r_pad, t_s)
    u_n_bins = _bin_average(u_n_pad, t_s)

    stimuli = _build_ares_stimuli(t_sim, t_s, intub_s, surgery_start_s, DisturbanceType)

    sv0 = float(sv_base_ml) if sv_base_ml is not None else SU_DEFAULT_APPARENT_SV_ML
    rmod = Model.ELEVELD if remi_model_name == "ELEVELD" else Model.MINTO

    sim = ares["Simulator"]()
    # Use DoHMeasure.WAV for hemodynamic-only replays: AReS's hemodynamic ODE is completely
    # independent of DoHMeasure (bit-identical MAP/HR/SV/CO/TPR), whereas DoHMeasure.BIS with
    # stimuli triggers an O(N^2) upstream bug in AReS/patient.py:646 that re-runs signal.lsim
    # over the entire t_sim disturbance vector at every 5-s step.
    sim.init_simulation_from_data(
        spec.ares_data,
        t_sim=t_sim,
        t_s=t_s,
        opiates=opiates,
        blood_sampling=BloodSampling.ARTERIAL,
        output_init={"map": spec.baseline_map, "hr": spec.baseline_hr, "sv": sv0, "co": spec.baseline_hr * sv0 / 1000.0},
        pk_models={"prop": Model.ELEVELD, "remi": rmod, "nore": Model.JOACHIM},
        pd_models={"prop": Model.ELEVELD, "remi": rmod},
        interaction=Interaction.SURFACE,
        doh_measure=DoHMeasure.WAV,
        stimuli=stimuli,
        seed_disturbance=seed_disturbance,
    )
    for k in range(n_steps):
        sim.one_step_simulation(float(u_p_bins[k]), float(u_r_bins[k]), float(u_n_bins[k]), 0.0)
    h = sim.get_patient_state_history()
    return {
        "tpr": np.asarray(h["TPR"], dtype=float)[:n],
        "sv": np.asarray(h["SV"], dtype=float)[:n],
        "hr": np.asarray(h["HR"], dtype=float)[:n],
        "map": np.asarray(h["MAP"], dtype=float)[:n],
        "co": np.asarray(h["CO"], dtype=float)[:n],
    }
