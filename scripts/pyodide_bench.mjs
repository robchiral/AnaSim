// Measure Pyodide WebAssembly 60-minute TIVA runtime and numerical parity vs native Python.
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadPyodide } from "pyodide";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const pyodide = await loadPyodide();
await pyodide.loadPackage(["numpy"], { messageCallback: () => {} });
pyodide.FS.mkdirTree("/repo");
pyodide.FS.mount(pyodide.FS.filesystems.NODEFS, { root }, "/repo");

const jsonOut = pyodide.runPython(`
import json, os, sys
from time import perf_counter
sys.dont_write_bytecode = True
os.chdir("/repo")
sys.path.insert(0, "/repo")

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.core import runtime as runtime_core

def run_tiva(monitors: bool):
    p = Patient(age=50.0, weight=75.0, height=175.0, sex="male", baseline_map=90.0, baseline_hr=70.0)
    eng = SimulationEngine(p, SimulationConfig(mode="awake", concomitant_opioids=True, rng_seed=1, maintenance_fluid_ml_hr=150.0))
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
            runtime_core.step_simulation(eng, 1.0, update_monitors=False)
            eng.state.time = round(eng.state.time + 1.0, 9)
    elapsed = perf_counter() - t0
    s = eng.state
    return {
        "wall_s": elapsed,
        "rtf": 3600.0 / elapsed,
        "map": float(s.map),
        "hr": float(s.hr),
        "co": float(s.co),
        "bis": float(s.bis),
        "tof": float(s.tof),
        "pao2": float(s.pao2),
        "pa_co2": float(s.pa_co2),
        "temp_c": float(s.temp_c),
    }

out = {"headless": run_tiva(False), "monitors": run_tiva(True)}
json.dumps(out)
`);
process.stdout.write(jsonOut + "\n");
