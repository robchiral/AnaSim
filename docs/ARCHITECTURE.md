# AnaSim architecture

AnaSim brings models of the patient, drugs, physiology, anesthesia machine, and
monitors together inside one simulation engine. Each model keeps its own
internal state. On every step, the runtime updates the models in a fixed order
and copies their outputs into `SimulationState`.

This guide covers the code structure, step order, browser app, and validation
workflow. The [model guide](MODELS.md) explains what each model represents and
which studies it is based on, and [CLI and Python usage](CLI_USAGE.md) covers
configuration, units, and scripted runs.

## Main modules

| Module | Responsibility |
|--------|----------------|
| [`engine.py`](../anasim/core/engine.py), [`recorder.py`](../anasim/core/recorder.py), and [`action_log.py`](../anasim/core/action_log.py) | Build the models, apply user controls, advance the clock, and record simulation CSV and action-log outputs |
| [`runtime.py`](../anasim/core/runtime.py) and [`numerics.py`](../anasim/core/numerics.py) | Run the per-step model sequence and shared numerical helpers |
| [`projection.py`](../anasim/core/projection.py) and [`state.py`](../anasim/core/state.py) | Copy model outputs into `SimulationState` and define its fields |
| [`initialization.py`](../anasim/core/initialization.py) | Initializes awake and steady-state maintenance sessions |
| [`patient/`](../anasim/patient/), [`drug_registry.py`](../anasim/core/drug_registry.py), [`drug_api.py`](../anasim/core/drug_api.py), [`tci.py`](../anasim/core/tci.py), and [`units.py`](../anasim/core/units.py) | Define patient parameters, drug models, TCI control, units, pump and UI display rate limits, and metadata |
| [`physiology/`](../anasim/physiology/) | Models circulation, resuscitation, pacing, fluids, glucose and insulin, anticoagulation and dilutional hemostasis, neuraxial anesthesia, respiration, gas exchange, clinical crises, and temperature |
| [`extracorporeal/`](../anasim/extracorporeal/) | Models VV ECMO, VA ECMO, cardiopulmonary bypass circuits, and cardioplegia delivery |
| [`machine/`](../anasim/machine/) | Models medical gas supply (pipelines and backup cylinders), breathing circuit, vaporizer, and ventilator |
| [`monitors/`](../anasim/monitors/) and [`core/monitors.py`](../anasim/core/monitors.py) | Produce measurements, waveforms, arterial and circuit blood gases (`blood_gas.py`), and alarms |
| [`scenarios/`](../anasim/scenarios/) | Defines cases, events, pre-case setup, guided steps, and debrief outcomes |
| [`web.py`](../anasim/web.py), [`web_catalog.py`](../anasim/web_catalog.py), and [`web_assets/`](../anasim/web_assets/) | Connect the engine, setup catalog, and cases to the browser interface |
| [`cli.py`](../anasim/cli.py) and [`local.py`](../anasim/local.py) | Run headless simulations and the local web server |

## Runtime

### Step order

Each call to `SimulationEngine.step()` runs these stages in order:

1. Synchronize extracorporeal drainage limits, CPB reservoir volume, and
   pending prime mixing. Update shivering, neuraxial block progression,
   epidural and magnesium infusions, thermal depth, and stimulation tolerance.
2. Advance stimulation, hemorrhage, fluid infusions, anaphylaxis, and sepsis.
3. Update pharmacokinetic (PK) covariates for blood volume, cardiac output,
   renal perfusion, core temperature, and drug interactions, then step
   target-controlled infusion (TCI) controllers.
4. Update airway complications, pleural airway leaks, medical gas supply, the
   vaporizer, and the breathing circuit.
5. Advance lipid emulsion, inhaled and intravenous PK, neuromuscular block,
   anticoagulation, and circuit drug sequestration. Step active crisis models
   and apply their metabolic, mechanical, and shunt effects.
6. Advance respiratory mechanics, lung and oxygenator gas exchange,
   metabolism, and extracorporeal cardiac states. Apply temporary pacing, then
   step cardiac tamponade, hemodynamics with coronary perfusion, and fluid
   balance. Update regional arterial gas mixing and refresh pacing and cardiac
   rhythm.
7. Update core temperature, refresh post-temperature respiratory gases and
   coagulation state, copy physiology outputs into `SimulationState`, and
   update cerebral oxygenation and function.
8. Update monitor measurements and alarms, check for cardiac arrest, evaluate
   1 Hz runtime clinical advisories, and clear any completed finite stimuli.

PK and circuit updates use the cardiac output and ventilation from the start of
the step, and the physiology models compute updated values for the next step.
After the model sequence finishes, the engine advances the clock, trims the
20-second waveform buffer, and logs a CSV row when recording is active. `step()`
stops at the 12-hour limit (`43200` s), sets `running` to `False`, and flushes
a final CSV row.

When a TCI rate update falls inside a step, PK advances up to that boundary
before the controller chooses the next rate.

### Simulation state

`SimulationState` stores both underlying physiological values and processed
monitor measurements.

| Group | Selected fields | Meaning |
|-------|-----------------|---------|
| Physiology | `map`, `hr`, `co`, `intrinsic_co`, `pulmonary_flow`, `pump_flow`, `rhythm_type`, `pacing_mode`, `sao2`, `pa_co2`, `pao2` | Values used by the models and arrest checks; `intrinsic_co` excludes compressions and pump flow, `pulmonary_flow` crosses the native lung, and `pump_flow` is arterial extracorporeal flow |
| Extracorporeal and anticoagulation | `ecmo_mode`, `ecmo_flow`, `cpb_reservoir_ml`, `upper_sao2`, `lower_sao2`, `heparin_u_ml`, `protamine_ug_ml`, `act_s`, `fibrinogen_g_l`, `platelets_10e9_l`, `inr` | Active circuit mode and flow, CPB reservoir level, regional arterial saturations, free heparin and protamine, ACT, and dilutional coagulation panel |
| Blood chemistry | `ph`, `hco3`, `base_excess`, `lactate`, `glucose`, `insulin_mu_l`, `sodium`, `potassium`, `chloride`, `ionized_calcium`, `magnesium`, `methb_pct`, `albumin_g_l` | Arterial pH at patient temperature, 37 °C plasma bicarbonate and standard base excess, blood glucose and plasma insulin, methemoglobin percentage, and plasma lactate, electrolytes, and albumin |
| Measurements | `art_map`, `nibp_map`, `display_spo2`, `display_bis` | Values after sensor dynamics, sampling, and smoothing |
| Ventilation and gas supply | `paw_peak`, `paw_plat`, `peep`, `et_o2`, `o2_pipeline_psig`, `o2_cylinder_psig` | Airway pressures, exhaled gas readings, and pipeline/cylinder source pressures |
| Fluids | `blood_volume`, `urine_out_ml`, `net_fluid_ml`, `lap`, `lung_water` | Circulating volume, fluid balance, left atrial pressure, and excess lung water |

Monitors derive displayed readings from physiological values by applying sensor
dynamics, sampling intervals, and averaging. Pressure displays and case
objectives follow whichever blood pressure monitor is in use, arterial line
or noninvasive cuff (NIBP). CSV recordings capture both underlying physiology
and monitor measurements. Every `SimulationState` field and its units are
defined in [`state.py`](../anasim/core/state.py), and additional recorded
device and crisis columns live in [`recorder.py`](../anasim/core/recorder.py).

### Initialization

`awake` starts directly from the patient's resting baseline. `steady_state`
builds a maintenance anesthetic from a 30-minute drug history, starts
controlled ventilation, and settles the coupled models with fluid infusion and
clearance paused before resetting the clock, vaporizer level, breath count,
glucose baseline, and gas-transport totals. Sustained surgical stimulation settles
with the maintenance state, whereas finite pulses such as intubation start at
time zero. Startup TCI targets and manual infusion rates use population
kinetics and potency, so sampled variability and organ impairment change the
patient's actual concentrations rather than the initial pump settings, and
vasopressors start at zero.

Slow-onset cases and emergence add a hidden pre-case simulation phase on top of
this baseline (`preroll_scenario` in `scenarios/base.py`). During that phase,
the engine advances physiology without generating full waveforms, then runs a
brief normal-rate settle so waveforms and alarms initialize cleanly. It saves
negative-time history for the Trends display and resets the visible clock,
waveform buffers, and action log to 0:00.

## Browser app

### Cases and action checks

Each scenario defines a briefing, timed or monitor-gated events, case actions
such as requesting hemostasis, guided steps, and debrief outcomes. `CaseRun` in
[`scenarios/runtime.py`](../anasim/scenarios/runtime.py) fires events, evaluates
case outcomes, tracks safety events and hints, and compiles the debrief, while
`WebSession` manages guided step progression and disables instructor event
controls during a case. Ending a case, completing the final guided step,
reaching irreversible cardiac arrest, or hitting the 12-hour runtime limit
pauses the simulation, stops recording, and locks treatment controls and the
debrief. Open simulations also stop recording and disable treatment controls at
irreversible arrest or the 12-hour limit.

[`clinical_actions.py`](../anasim/core/clinical_actions.py) checks intubation
conditions, blocking safety guardrails, and non-blocking clinical safety
warnings when learner actions are applied. [`exam.py`](../anasim/core/exam.py)
derives timestamped bedside physical exam and focused ultrasound findings from
live engine physiology for the Exam & labs tab and case debrief timeline. The
[model guide](MODELS.md#cases-and-clinical-actions) describes case behavior,
objective checks, and action rules.

### Session transport

Both the local and hosted apps share [`anasim/web_assets/`](../anasim/web_assets/) and
[`WebSession`](../anasim/web.py), which handles JSON commands and returns
snapshots of measurements, waveforms, controls, and case state. Snapshots omit
unchanged `controls` payloads in both transports and include learner actions
for the trends timeline without hidden case events. Commands run in order, and
the simulation speed multiplies elapsed wall time into simulated time.
`WebSession` steps the engine in 0.05-second increments up to 4x speed and
coarser steps (up to 0.5 seconds) at higher speeds. It stops at scheduled
events, trend boundaries, and recording intervals while monitors continue to
sample waveforms every 10 ms.

The local Python server owns the simulation clock and writes CSV recordings to
disk. It binds to `127.0.0.1` under a random session-specific URL path and
accepts only same-origin requests. Each successful command returns an updated
snapshot, and the browser polls every 50 ms while running and every 5 seconds
while paused.

The hosted app runs Python and NumPy inside a Pyodide web worker, and stopping
a recording triggers a CSV download. On load, `worker.js` imports
[`web_catalog.py`](../anasim/web_catalog.py) and posts the setup catalog
immediately while NumPy, `anasim.web`, and the lazy-loaded session UI modules in
`app.js` finish loading in the background before session creation.

During playback, the worker transfers the seven waveform channels as a packed
`float32` `ArrayBuffer` via `advance_packed()`, `command_packed()`, and
`take_wave_buffer()` instead of JSON strings. Completed CSV recordings stream
out of the Pyodide filesystem in 4 MiB `Uint8Array` chunks via
`take_download_path()`, while the small companion JSONL action log stays plain
text. `monitor.js` draws waveform sweeps incrementally on the main UI thread.
[`build_web.py`](../scripts/build_web.py) assembles the hosted bundle, and
[pages.yml](../.github/workflows/pages.yml) publishes it.

## Validation

Automated tests check published equations, gas and drug conservation, monitor
behavior, validation helpers (`tests/test_*_validation.py`), and teaching cases
in native Python and Pyodide. Targeted runs cover cross-module invariants
(`pytest -m invariant`) and clinical trial benchmarks (`pytest -m clinical`),
while `node --test tests/test_*.mjs` tests the browser JavaScript modules. The
intubation hemodynamic benchmark can also be run directly with
`python -m tests.intubation_replays`, or with `--sensitivity` for
loading-history checks.

Clinical evaluation and calibration scripts live under `validation/`:

- **Development and calibration:** [VitalDB](../validation/vitaldb/README.md)
  and the [hemodynamic calibration suite](../validation/calibration/README.md)
  cover development calibration and uncalibrated VitalDB outcomes across
  anesthetic, respiratory, hemodynamic, laboratory, and thermal endpoints.
- **External fixed-parameter evaluations:**
  [MOVER](../validation/mover/README.md),
  [DOSE-I](../validation/dose_i/README.md), and
  [Barcelona SICU](../validation/barcelona/README.md) evaluate AnaSim on
  external clinical datasets with fixed parameters.
- **Simulator comparisons:** [comparison](../validation/comparison/README.md)
  benchmarks AnaSim against PAS 2.0 and AReS.
