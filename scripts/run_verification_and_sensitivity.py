"""Numerical verification, conservation checks, Pyodide parity, and OAT sensitivity analysis."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.core import runtime as runtime_core  # noqa: E402
from anasim.core.engine import SimulationEngine  # noqa: E402
from anasim.core.state import SimulationConfig  # noqa: E402
from anasim.patient.patient import Patient  # noqa: E402
from anasim.patient.pk_models import PropofolPKEleveld, RocuroniumPK  # noqa: E402
from tests.test_invariants import CORE_FINITE_FIELDS, DOMAIN_CORNERS  # noqa: E402
from validation.vitaldb.vitaldb_replay import apply_hemo_override  # noqa: E402


def _step_headless(eng: SimulationEngine, dt: float) -> None:
    runtime_core.step_simulation(eng, dt, update_monitors=False)
    eng.state.time = round(eng.state.time + dt, 9)


def _run_tiva_induction_trace(
    dt: float,
    *,
    hemo_override: dict[str, Any] | None = None,
    duration_s: float = 600.0,
) -> dict[str, np.ndarray]:
    """Standardized 10-min ventilated TIVA induction sampled every 1.0 s."""
    p = Patient(age=50.0, weight=75.0, height=175.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    apply_hemo_override(hemo_override)
    try:
        eng = SimulationEngine(
            p,
            SimulationConfig(
                mode="awake",
                concomitant_opioids=True,
                dt=dt,
                rng_seed=1,
                maintenance_fluid_ml_hr=150.0,
            ),
        )
    finally:
        apply_hemo_override(None)
    eng.start()
    eng.set_airway_mode("Mask")
    eng.set_fgf(6.0, 0.0)

    n_samples = int(duration_s) + 1
    out = {k: np.empty(n_samples, dtype=float) for k in ("map", "hr", "bis", "tof", "pao2", "pa_co2", "temp_c")}

    def _rec(idx: int) -> None:
        s = eng.state
        out["map"][idx] = s.map
        out["hr"][idx] = s.hr
        out["bis"][idx] = s.bis
        out["tof"][idx] = s.tof
        out["pao2"][idx] = s.pao2
        out["pa_co2"][idx] = s.pa_co2
        out["temp_c"][idx] = s.temp_c

    _rec(0)
    substeps = round(1.0 / dt) if dt <= 1.0 else 1
    vent_on = False
    intub_done = False

    if dt <= 1.0:
        for sec in range(1, n_samples):
            t_prev = float(sec - 1)
            if sec == 1:
                eng.give_drug_bolus("Propofol", 150.0)
                eng.give_drug_bolus("Rocuronium", 45.0)
                eng.infusion_rates["propofol"] = 6.0 * 75.0 / 3600.0
                eng.infusion_rates["remi"] = 0.15 * 75.0 / 60.0
            if not vent_on and t_prev >= 90.0:
                eng.set_airway_mode("ETT")
                eng.set_vent_settings(rr=12, vt=0.55, peep=5.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
                eng.set_fgf(1.0, 1.0)
                vent_on = True
            if not intub_done and t_prev >= 240.0:
                eng.start_disturbance("stim_intubation_pulse")
                intub_done = True
            for _ in range(substeps):
                _step_headless(eng, dt)
            _rec(sec)
    else:
        step_i = round(dt)
        for sec in range(0, int(duration_s), step_i):
            if sec == 0:
                eng.give_drug_bolus("Propofol", 150.0)
                eng.give_drug_bolus("Rocuronium", 45.0)
                eng.infusion_rates["propofol"] = 6.0 * 75.0 / 3600.0
                eng.infusion_rates["remi"] = 0.15 * 75.0 / 60.0
            if not vent_on and sec >= 90:
                eng.set_airway_mode("ETT")
                eng.set_vent_settings(rr=12, vt=0.55, peep=5.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
                eng.set_fgf(1.0, 1.0)
                vent_on = True
            if not intub_done and sec >= 240:
                eng.start_disturbance("stim_intubation_pulse")
                intub_done = True
            _step_headless(eng, dt)
            end_idx = min(sec + step_i, int(duration_s))
            _rec(end_idx)
            # Linear fill intermediate odd indices for comparison on common grid
            if end_idx - sec == 2:
                for k in out:
                    out[k][sec + 1] = 0.5 * (out[k][sec] + out[k][end_idx])
    return out


def verify_step_size_convergence() -> dict[str, Any]:
    ref = _run_tiva_induction_trace(0.05)
    grid_even = np.arange(0, 601, 2)
    rows: dict[str, Any] = {}
    for dt in (0.25, 0.5, 1.0, 2.0):
        tr = _run_tiva_induction_trace(dt)
        idx = grid_even if dt == 2.0 else slice(None)
        rows[f"{dt:g}s"] = {
            k: float(np.max(np.abs(tr[k][idx] - ref[k][idx])))
            for k in ("map", "hr", "bis", "tof", "pao2", "pa_co2", "temp_c")
        }
    return {"reference_dt_s": 0.05, "max_abs_diff": rows}


def verify_conservation() -> dict[str, Any]:
    p = Patient(age=45.0, weight=75.0, height=175.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    # 1. PK mass balance over 60 min: administered = in compartments + eliminated (exact trapezoidal CL1*c1)
    pk_results: dict[str, Any] = {}
    for name, model, bolus_amt, rate_s in (
        ("propofol_mg", PropofolPKEleveld(p, concomitant_opioids=True), 150.0, 0.125),
        ("rocuronium_mg", RocuroniumPK(p), 45.0, 0.0),
    ):
        dt = 0.5
        elim = 0.0
        total_in = bolus_amt
        model.state.c1 += bolus_amt / model.v1
        for _ in range(round(3600.0 / dt)):
            c1_pre = model.state.c1
            model.step(dt, rate_s)
            total_in += rate_s * dt
            c1_mid = 0.5 * (c1_pre + model.state.c1)
            elim += model.cl1 * c1_mid * (dt / 60.0)
        stored = model.v1 * model.state.c1 + model.v2 * model.state.c2 + model.v3 * model.state.c3
        rel_err = abs((stored + elim) - total_in) / total_in
        pk_results[name] = {
            "administered": float(total_in),
            "stored": float(stored),
            "eliminated": float(elim),
            "rel_error": float(rel_err),
        }

    # 2. Intravascular hemoglobin mass balance across crystalloid, hemorrhage, and PRBC transfusion
    eng = SimulationEngine(p, SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0))
    eng.start()
    hb_mass_0 = float(eng.hemo.hb_mass)
    eng.give_fluid(1000.0)
    for _ in range(120):
        _step_headless(eng, 1.0)
    hb_mass_post_cryst = float(eng.hemo.hb_mass)
    # Remove 500 mL blood via add_volume and transfuse 300 mL PRBC (Hct 0.55 at 75 mL/min = 240 s)
    hct_before = float(eng.hemo.get_hematocrit())
    hb_before = float(eng.hemo.hb_conc)
    eng.hemo.add_volume(-500.0, hematocrit=hct_before, label="blood_loss")
    hb_removed = hb_before * 5.0  # g/dL * 5 dL
    eng.give_blood(300.0, hematocrit=0.55)
    for _ in range(300):
        _step_headless(eng, 1.0)
    expected_hb_mass = hb_mass_post_cryst - hb_removed + 3.0 * (0.55 * eng.hemo.config.donor_mchc_g_dl)
    actual_hb_mass = float(eng.hemo.hb_mass)
    hb_rel_err = abs(actual_hb_mass - expected_hb_mass) / expected_hb_mass

    return {
        "pk_mass_balance_60min": pk_results,
        "crystalloid_hb_mass_rel_drift": float(abs(hb_mass_post_cryst - hb_mass_0) / hb_mass_0),
        "hemorrhage_prbc_hb_mass_rel_error": float(hb_rel_err),
    }


def verify_domain_corners() -> dict[str, Any]:
    checked = 0
    passed = 0
    max_map_drift = 0.0
    max_lac_drift = 0.0
    for mode in ("awake", "steady_state"):
        for _label, overrides in DOMAIN_CORNERS:
            checked += 1
            eng = SimulationEngine(
                Patient(**overrides),
                SimulationConfig(mode=mode, dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
            )
            eng.start()
            m0, lac0 = float(eng.state.map), float(eng.state.lactate)
            for _ in range(300):
                _step_headless(eng, 1.0)
            s = eng.state
            finite_ok = all(math.isfinite(getattr(s, f)) for f in CORE_FINITE_FIELDS)
            ok = (
                finite_ok
                and not s.cardiac_arrest
                and s.co > 1.0
                and 7.20 <= s.ph <= 7.56
                and 22.0 <= s.pa_co2 <= 60.0
                and abs(s.lactate - lac0) < 0.35
            )
            if ok:
                passed += 1
            max_map_drift = max(max_map_drift, abs(float(s.map) - m0))
            max_lac_drift = max(max_lac_drift, abs(float(s.lactate) - lac0))
    return {
        "checked": checked,
        "passed": passed,
        "max_5min_map_drift_mmhg": float(max_map_drift),
        "max_5min_lactate_drift_mmol_l": float(max_lac_drift),
    }


def verify_native_vs_pyodide() -> dict[str, Any]:
    def _run_native(monitors: bool) -> dict[str, float]:
        p = Patient(age=50.0, weight=75.0, height=175.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
        eng = SimulationEngine(
            p,
            SimulationConfig(mode="awake", concomitant_opioids=True, rng_seed=1, maintenance_fluid_ml_hr=150.0),
        )
        eng.start()
        eng.set_airway_mode("Mask")
        eng.set_fgf(6.0, 0.0)
        t0 = perf_counter()
        for sec in range(3600):
            if sec == 0:
                eng.give_drug_bolus("Propofol", 150.0)
                eng.give_drug_bolus("Rocuronium", 45.0)
                eng.infusion_rates["propofol"] = 6.0 * 75.0 / 3600.0
                eng.infusion_rates["remi"] = 0.15 * 75.0 / 60.0
            elif sec == 90:
                eng.set_airway_mode("ETT")
                eng.set_vent_settings(rr=12, vt=0.55, peep=5.0, ie="1:2", mode="VCV")
                eng.set_vent_power(True)
                eng.set_fgf(1.0, 1.0)
            elif sec == 240:
                eng.start_disturbance("stim_intubation_pulse")
            elif sec == 600:
                eng.start_disturbance("stim_sustained_surgery")
            if monitors:
                eng.step(1.0)
            else:
                _step_headless(eng, 1.0)
        elapsed = perf_counter() - t0
        s = eng.state
        return {
            "wall_s": float(elapsed),
            "rtf": float(3600.0 / elapsed),
            "map": float(s.map),
            "hr": float(s.hr),
            "co": float(s.co),
            "bis": float(s.bis),
            "tof": float(s.tof),
            "pao2": float(s.pao2),
            "pa_co2": float(s.pa_co2),
            "temp_c": float(s.temp_c),
        }

    native = {"headless": _run_native(False), "monitors": _run_native(True)}
    pyodide_script = Path(__file__).resolve().parent / "pyodide_bench.mjs"
    proc = subprocess.run(
        ["node", str(pyodide_script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    pyodide_data: dict[str, Any] | None = None
    parity: dict[str, Any] | None = None
    if proc.returncode == 0 and proc.stdout.strip():
        pyodide_data = json.loads(proc.stdout.strip().splitlines()[-1])
        parity = {}
        for mode in ("headless", "monitors"):
            parity[mode] = {
                k: float(abs(native[mode][k] - pyodide_data[mode][k]))
                for k in ("map", "hr", "co", "bis", "tof", "pao2", "pa_co2", "temp_c")
            }
    return {"native": native, "pyodide": pyodide_data, "max_abs_parity_diff": parity}


def run_oat_sensitivity() -> dict[str, Any]:
    """One-at-a-time +/-25% parameter sensitivity for TIVA induction MAP fall and settled PaO2."""
    # 1. Hemodynamic induction parameters (10-min TIVA nadir MAP fall % and 10-min MAP mmHg)
    base_tr = _run_tiva_induction_trace(1.0)
    base_nadir_pct = float(100.0 * (np.min(base_tr["map"]) / 90.0 - 1.0))
    base_map_10m = float(base_tr["map"][-1])

    from anasim.physiology.hemo_config import HemodynamicConfig

    cfg0 = HemodynamicConfig()
    hemo_params: list[tuple[str, str, Any]] = [
        ("emax_prop_tpr", "Propofol arterial Emax (TPR)", cfg0.emax_prop_tpr),
        ("ec50_prop_tpr", "Propofol arterial EC50", cfg0.ec50_prop_tpr),
        ("prop_cv_half_time_by_age", "Propofol CV equilibration t1/2", cfg0.prop_cv_half_time_by_age),
        ("propofol_sympathetic_pooling", "Propofol venous pooling", cfg0.propofol_sympathetic_pooling),
        ("emax_prop_sv_typ", "Propofol direct SV Emax", cfg0.emax_prop_sv_typ),
        ("int_tpr", "Propofol-opioid TPR interaction", cfg0.int_tpr),
        ("int_sv", "Propofol-opioid SV interaction", cfg0.int_sv),
        ("fb", "Baroreflex turnover exponent (fb)", cfg0.fb),
        ("emax_remi_tpr", "Direct remifentanil TPR Emax", cfg0.emax_remi_tpr),
        ("baro_anesthetic_depression", "Anesthetic baroreflex depression", cfg0.baro_anesthetic_depression),
    ]

    hemo_rows: list[dict[str, Any]] = []
    for field, label, nominal in hemo_params:
        vals = {}
        for tag, scale in (("low", 0.75), ("high", 1.25)):
            if isinstance(nominal, tuple):
                override_val: Any = tuple((age, ht * scale) for age, ht in nominal)
            elif field == "baro_anesthetic_depression":
                override_val = min(1.0, nominal * scale)
            else:
                override_val = nominal * scale
            tr = _run_tiva_induction_trace(1.0, hemo_override={field: override_val})
            vals[tag] = {
                "nadir_pct": float(100.0 * (np.min(tr["map"]) / 90.0 - 1.0)),
                "map_10m": float(tr["map"][-1]),
            }
        span_nadir = abs(vals["high"]["nadir_pct"] - vals["low"]["nadir_pct"])
        span_10m = abs(vals["high"]["map_10m"] - vals["low"]["map_10m"])
        hemo_rows.append(
            {
                "field": field,
                "label": label,
                "low_nadir_pct": vals["low"]["nadir_pct"],
                "high_nadir_pct": vals["high"]["nadir_pct"],
                "delta_nadir_pct": float(vals["high"]["nadir_pct"] - vals["low"]["nadir_pct"]),
                "abs_span_nadir_pct": float(span_nadir),
                "low_map_10m": vals["low"]["map_10m"],
                "high_map_10m": vals["high"]["map_10m"],
                "abs_span_map_10m": float(span_10m),
            }
        )
    hemo_rows.sort(key=lambda r: r["abs_span_nadir_pct"], reverse=True)

    # 2. Settled intraoperative oxygenation sensitivity (PaO2 at FiO2 0.45, PEEP 5, 10 min VCV)
    def _settled_pao2(
        *,
        age: float = 50.0,
        weight: float = 75.0,
        peep: float = 5.0,
        fio2: float = 0.45,
        hb: float = 13.5,
        cardiac_index: float = 3.0,
    ) -> float:
        p = Patient(age=age, weight=weight, height=175.0, sex="male", baseline_hb=hb)
        apply_hemo_override({"cardiac_index": cardiac_index})
        try:
            eng = SimulationEngine(
                p, SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0)
            )
        finally:
            apply_hemo_override(None)
        eng.start()
        eng.set_vent_settings(rr=12, vt=0.55, peep=peep, ie="1:2", mode="VCV")
        o2_l = 4.0 * (fio2 - 0.21) / 0.79
        eng.set_fgf(o2_l, max(0.0, 4.0 - o2_l))
        for _ in range(300):
            _step_headless(eng, 1.0)
        return float(eng.state.pao2)

    base_pao2 = _settled_pao2()
    oxy_specs = [
        ("fio2", "Inspired FiO2 (0.34 vs 0.56)", {"fio2": 0.3375}, {"fio2": 0.5625}),
        ("weight", "Body weight / BMI (56 vs 94 kg)", {"weight": 56.25}, {"weight": 93.75}),
        ("age", "Age (37.5 vs 62.5 yr)", {"age": 37.5}, {"age": 62.5}),
        ("peep", "PEEP (3.75 vs 6.25 cmH2O)", {"peep": 3.75}, {"peep": 6.25}),
        ("cardiac_index", "Cardiac index (2.25 vs 3.75 L/min/m2)", {"cardiac_index": 2.25}, {"cardiac_index": 3.75}),
        ("hb", "Hemoglobin (10.1 vs 16.9 g/dL)", {"hb": 10.125}, {"hb": 16.875}),
    ]
    oxy_rows: list[dict[str, Any]] = []
    for field, label, lo_kw, hi_kw in oxy_specs:
        lo_v = _settled_pao2(**lo_kw)
        hi_v = _settled_pao2(**hi_kw)
        oxy_rows.append(
            {
                "field": field,
                "label": label,
                "low_pao2": lo_v,
                "high_pao2": hi_v,
                "delta_pao2": float(hi_v - lo_v),
                "abs_span_pao2": float(abs(hi_v - lo_v)),
            }
        )
    oxy_rows.sort(key=lambda r: r["abs_span_pao2"], reverse=True)

    return {
        "hemo_induction": {
            "nominal_nadir_pct": base_nadir_pct,
            "nominal_map_10m_mmhg": base_map_10m,
            "perturbation_pct": 25.0,
            "parameters": hemo_rows,
        },
        "oxygenation": {
            "nominal_pao2_mmhg": base_pao2,
            "perturbation_pct": 25.0,
            "parameters": oxy_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path (e.g., manuscript/data/verification_and_sensitivity.json).",
    )
    args = parser.parse_args()
    result = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "step_size_convergence": verify_step_size_convergence(),
        "conservation": verify_conservation(),
        "domain_corners": verify_domain_corners(),
        "native_vs_pyodide": verify_native_vs_pyodide(),
        "sensitivity": run_oat_sensitivity(),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")
    print("\n--- Step-size max abs diff vs dt=0.05 s ---")
    for dt_k, vals in result["step_size_convergence"]["max_abs_diff"].items():
        print(f"  dt={dt_k:5s}: MAP={vals['map']:.3f} HR={vals['hr']:.3f} BIS={vals['bis']:.3f} TOF={vals['tof']:.3f} PaO2={vals['pao2']:.3f} PaCO2={vals['pa_co2']:.3f} T={vals['temp_c']:.4f}")
    print("\n--- Conservation ---")
    print(" ", json.dumps(result["conservation"], indent=2))
    print("\n--- Domain corners ---")
    print(" ", result["domain_corners"])
    print("\n--- Native vs Pyodide ---")
    nvp = result["native_vs_pyodide"]
    print(f"  Native headless:  {nvp['native']['headless']['wall_s']:.3f} s ({nvp['native']['headless']['rtf']:.0f}x)")
    print(f"  Native monitors:  {nvp['native']['monitors']['wall_s']:.3f} s ({nvp['native']['monitors']['rtf']:.0f}x)")
    if nvp["pyodide"]:
        print(f"  Pyodide headless: {nvp['pyodide']['headless']['wall_s']:.3f} s ({nvp['pyodide']['headless']['rtf']:.0f}x)")
        print(f"  Pyodide monitors: {nvp['pyodide']['monitors']['wall_s']:.3f} s ({nvp['pyodide']['monitors']['rtf']:.0f}x)")
        print("  Max parity diff (headless):", nvp["max_abs_parity_diff"]["headless"])
    print("\n--- Top Hemo Sensitivity (nadir MAP fall %) ---")
    for r in result["sensitivity"]["hemo_induction"]["parameters"][:6]:
        print(f"  {r['label']:34s}: low={r['low_nadir_pct']:+.1f}% high={r['high_nadir_pct']:+.1f}% (span={r['abs_span_nadir_pct']:.2f}%)")
    print("\n--- Top Oxygenation Sensitivity (PaO2 mmHg) ---")
    for r in result["sensitivity"]["oxygenation"]["parameters"]:
        print(f"  {r['label']:36s}: low={r['low_pao2']:.1f} high={r['high_pao2']:.1f} (span={r['abs_span_pao2']:.1f} mmHg)")


if __name__ == "__main__":
    main()
