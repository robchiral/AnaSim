# CLI and Python usage

For installation and the browser interface, see the [README](../README.md).

## Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--help`, `-h` | Show command-line help and exit | N/A |
| `--mode` | Run mode, `ui` or `headless` | `ui` |
| `--port` | Local UI port, 0 to 65535; `0` chooses a free port | `0` |
| `--no-browser` | Print the local URL without opening it | `false` |
| `--duration` | Headless duration in simulated seconds; `0` or at least `1e-6`, at most `43200` (12 hours) | `10.0` |
| `--config` | Headless JSON configuration path; rejected in `ui` mode | No file |
| `--record` | Write CSV in headless mode; rejected in `ui` mode | `false` |
| `--record-dir` | CSV directory for headless runs and the local UI | `recordings` |
| `--record-interval` | Headless CSV interval in simulated seconds; `0` records every step, otherwise at least `1e-6` | `1.0` |

## Headless runs

Headless runs accept a flat JSON object and print a final monitored-vitals
summary when the run ends. Omitted fields use their defaults, and unknown fields
are rejected. On the command line, `--mode` selects the interface; in JSON,
`mode` selects the patient's starting state.

Save this configuration as `patient_config.json` for balanced maintenance.

```json
{
    "age": 40,
    "weight": 70,
    "rng_seed": 123,
    "mode": "steady_state",
    "maint_type": "balanced"
}
```

Then run it and record the output.

```bash
anasim --mode headless --duration 60 --config patient_config.json \
    --record --record-dir results --record-interval 0.1
```

## Fields

### Patient inputs

| Field | Default | Units or accepted values |
|-------|---------|--------------------------|
| `age` | 40 | 18 to 85 years |
| `weight` | 70 | 50 to 200 kg; use pre-pregnancy weight during pregnancy |
| `height` | 170 | 150 to 200 cm; BMI must be 18 to 60 kg/m² |
| `sex` | `"male"` | `"male"` or `"female"` |
| `baseline_temp` | 37 | Core temperature, 25 to 42 °C |
| `baseline_hb` | 13.5 | Hemoglobin, 6 to 20 g/dL |
| `baseline_hct` | `null` | Hematocrit as a fraction, 0.18 to 0.60; `null` derives it from hemoglobin |
| `baseline_glucose` | `null` | Blood glucose, 40 to 400 mg/dL; `null` uses 90 mg/dL, or 150 mg/dL when `type2_diabetes` is `true` |
| `baseline_hr` | 70 | Heart rate before any rise from pregnancy, 10 to 220 bpm |
| `baseline_map` | 90 | Mean arterial pressure, 20 to 200 mmHg |
| `baseline_rr` | 12 | Respiratory rate, 0 to 60 breaths/min |
| `baseline_vt` | `null` | Tidal volume, 50 to 2000 mL; `null` uses the volume that keeps resting PaCO₂ at 40 mmHg (lower in pregnancy) |
| `renal_function` | 1.0 | Renal function factor, 0.05 to 1.0; `1.0` is normal |
| `creatinine_clearance_ml_min` | `null` | 4.3 to 221 mL/min for rocuronium, sugammadex, and furosemide; `null` estimates it from age, lean body size, renal function, and pregnancy. When `renal_function` stays at `1.0`, supplying this field also infers `renal_function` for other renally cleared drugs |
| `hepatic_function` | 1.0 | Hepatic function factor, 0.5 to 1.0; `1.0` is normal |
| `coronary_flow_reserve` | 5.0 | Ratio of maximal to resting coronary flow, 1 to 5; `5` is normal |
| `heart_failure` | `"none"` | `"none"`, `"hfref"` (reduced EF), or `"hfpef"` (preserved EF) |
| `aortic_stenosis` | `false` | Enable severe aortic stenosis physiology with a fixed LV-to-aortic outflow gradient and blunted arterial upstroke |
| `pulmonary_hypertension` | `false` | Enable chronic precapillary pulmonary hypertension physiology |
| `chronic_acei_arb` | `false` | Enable unheld preoperative ACE inhibitor or ARB therapy |
| `chronic_beta_blocker` | `false` | Enable chronic preoperative beta-blocker therapy |
| `copd_severity` | 0.0 | Severity of a mixed obstructive and emphysematous profile, 0 to 1; this is not a GOLD stage |
| `type2_diabetes` | `false` | Enable type 2 diabetes physiology; defaults `baseline_glucose` to 150 mg/dL when `null` |
| `surgical_site` | `"other"` | `"other"`, `"lower_abdominal"`, or `"upper_abdominal"` |
| `gestational_age_weeks` | 0.0 | `0` for no pregnancy, or 4 to 40 weeks for a female patient aged 55 or under |
| `position` | `"supine"` | `"supine"`, `"left_lateral"`, `"right_lateral"`, `"trendelenburg"`, `"reverse_trendelenburg"`, `"prone"`, or `"sitting"` |

Patient ranges are inclusive, and numeric patient and runtime inputs must be
finite. If you set `baseline_hct`, it must be within 0.12 of
`0.03 * baseline_hb`, and setting both `renal_function` and
`creatinine_clearance_ml_min` rejects grossly inconsistent combinations. During
pregnancy, hemoglobin and hematocrit are the measured starting values.
`engine.set_position(...)` and the browser interface both allow switching among
all seven surgical positions; the browser interface also applies clinical safety
checks, such as blocking sitting transitions during active chest compressions.
The [model guide](MODELS.md#supported-patient-domain) describes how the models
represent these patient conditions.

### Initialization and runtime

| Field | Default | Meaning |
|-------|---------|---------|
| `mode` | `"awake"` | `"awake"` or `"steady_state"`; see [initialization](ARCHITECTURE.md#initialization) |
| `maint_type` | `"tiva"` | `"tiva"` (propofol-remifentanil) or `"balanced"` (sevoflurane with fentanyl analgesia) maintenance for steady-state initialization |
| `concomitant_opioids` | `true` | Whether the patient receives opioids, a covariate in the Eleveld propofol and remimazolam PK models; steady-state initialization requires `true` |
| `tci_enabled` | `false` | Enable target-controlled infusion (TCI) and use it at maintenance startup |
| `dt` | 0.01 | Engine step in seconds, 1e-6 to 2.0 |
| `rng_seed` | `null` | Non-negative integer for repeatable runs; `null` for a new random sequence |
| `patient_variability` | `false` | Sample individual drug kinetics and responses; `rng_seed` fixes the sampled patient |
| `arterial_line_enabled` | `true` | Display continuous arterial pressure |
| `arterial_transducer_level` | `"heart"` | Arterial transducer zeroing level: `"heart"` (phlebostatic axis) or `"brain"` (external auditory meatus / tragus) |
| `central_line_enabled` | `false` | Display the central venous pressure (CVP) waveform and enable central-line adenosine transit and browser CVC air aspiration; mean `cvp` is always recorded |
| `fluid_warmer_enabled` | `false` | Warm infused intravenous fluids, packed red cells, and FFP to 37 °C; excludes platelets and cryoprecipitate |
| `maintenance_fluid_ml_hr` | `null` | Maintenance fluid rate in mL/hr, 0 to 5000; `null` uses 1 mL/kg/hr |
| `sevoflurane_enabled` | `true` | Enable the sevoflurane vaporizer; `"balanced"` requires `true` |
| `disturbance_profile` | `null` | `"stim_intubation_pulse"`, `"stim_intubation_clinical"`, `"stim_sustained_surgery"`, or `null`; internal airway pulses `"stim_fona_pulse"`, `"stim_sga_pulse"`, `"stim_opa_pulse"`, and `"stim_extubation_pulse"` are also accepted |

## Recordings

`anasim_log_<timestamp>.csv` contains sampled
[`SimulationState`](../anasim/core/state.py) values plus subsystem telemetry
columns defined in [`recorder.py`](../anasim/core/recorder.py). When actions
are recorded, a companion `anasim_log_<timestamp>_actions.jsonl` file is
written alongside it. `time` is the elapsed simulation time in seconds. The
default interval is 1 second (`0` or at least `1e-6` s), and each engine step
writes at most one row even if the interval is shorter than `dt`. Headless
runs flush a final row before stopping on irreversible arrest or at the
12-hour limit, and restarting a recording starts a new CSV file.

`pa_co2` is arterial CO₂. `display_etco2` is the end-tidal CO₂ measurement with
sensor effects, and `etco2_signal_valid` reports whether it is valid. When
`spo2_signal_valid` or `etco2_signal_valid` is false, the corresponding
displayed reading is `0`, as are `pulse_rate` and `perfusion_index` without a
detected pulse. `apnea_s` is the time since the last detected breath. `NaN` in
`paw_plat` means plateau pressure is unavailable. The
[field groups](ARCHITECTURE.md#simulation-state),
[state units](../anasim/core/state.py), and
[extra recorded columns](../anasim/core/recorder.py) describe the other
columns.

To reproduce a run, save the configuration, AnaSim version, random seed, `dt`,
and intervention times.

## Python use

This example records three 20-second phases of anesthetized maintenance. It
introduces bronchospasm in the second phase and relieves it in the third.

```python
from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient

config = SimulationConfig(mode="steady_state", dt=0.01, rng_seed=123)
engine = SimulationEngine(Patient(), config)
engine.start_recording(output_dir="results", sample_interval_sec=0.1)
engine.start()
try:
    for severity in (0.0, 0.7, 0.0):
        engine.set_bronchospasm(severity)
        for _ in range(2000):
            engine.step(config.dt)
finally:
    engine.stop()
    engine.stop_recording()

state = engine.get_latest_state()
print(state.time, state.pa_co2, state.display_etco2)
```

Read results through `engine.state` or `get_latest_state()`, and apply controls
through engine methods; see [`engine.py`](../anasim/core/engine.py) for full
signatures and optional keyword arguments. `engine.step(dt)` stops at `43200` s
(12 simulated hours), sets `engine.running = False`, and forces a final CSV row
if recording is active. `engine.output_buffer` holds 20 seconds of monitor
waveform samples, spaced 10 ms apart or less at any `dt`. Repeated fluid,
blood-product, lipid, bolus dextrose, or bicarbonate orders drain sequentially
on their own intravenous channel rather than multiplying delivery rate.

| Method | Notes |
|--------|-------|
| `set_fgf(o2_l_min, air_l_min, n2o_l_min=0.0)`, `set_vaporizer(percent)`, `refill_vaporizer(level_ml=250.0)` | Sets fresh gas flows (L/min), sevoflurane dial (%), and vaporizer liquid level (0 to 250 mL) |
| `set_airway_mode(mode_str)`, `set_mask_seal(seal)` | Switches airway mode (`"None"`, `"Mask"`, `"SGA"`, `"ETT"`, `"FONA"`) and sets mask seal fraction from 0 (open) to 1 (tight seal; browser shows percent) |
| `set_vent_settings(rr, vt, peep, ie, mode, ...)`, `set_vent_power(on)` | Configures ventilator mode and settings, with `vt` in liters rather than `Patient.baseline_vt` mL, and powers the ventilator on or off |
| `set_bag_mask_ventilation(active, ...)`, `set_bag_mask_settings(rr, vt, p_max=None)`, `deliver_manual_breath()`, `set_apl_valve(cmh2o)`, `trigger_o2_flush(duration_s=1.5)` | Controls continuous or single-squeeze manual bag ventilation, bag settings, APL valve from 0 to 70 cmH₂O (default 0, open), and 45 L/min O₂ flush; see [`engine.py`](../anasim/core/engine.py) for optional limits |
| `set_pipeline_connected(gas, connected, ...)`, `set_pipeline_pressure(gas, pressure_psig)`, `set_cylinder_valve(gas, open_)`, `replace_cylinder(gas, fraction=1.0)`, `set_ventilator_drive_gas(mode)` | Controls O₂, air, and N₂O wall pipelines, backup E-cylinders, and ventilator drive gas (`"o2"`, `"o2_only"`, `"air"`, or `"electric"`) |
| `give_drug_bolus(drug_name, amount)`, `give_albuterol(puffs=4.0)` | Gives an IV bolus using registry keys and units in [`drug_registry.py`](../anasim/core/drug_registry.py), or `"sugammadex"` in mg, or inhaled MDI albuterol (90 mcg/puff); `"dobu"` and `"clevidipine"` are infusion-only, and `"adenosine"` uses central transit when a central line is placed |
| `set_drug_rate(key, rate_user_unit)` | Sets continuous infusion using exact registry keys and units in [`drug_registry.py`](../anasim/core/drug_registry.py); weight-based keys (`"propofol"`, `"remi"`, `"remimazolam"`, `"dexmedetomidine"`, `"roc"`, `"dobu"`, `"milri"`, `"esmolol"`, `"ketamine"`, `"lidocaine"`) use total body weight |
| `enable_tci(drug, target, mode="effect_site")`, `set_drug_target(key, target)`, `disable_tci(drug)` | Starts, adjusts while preserving plasma or effect-site mode, or stops TCI; requires `tci_enabled=True`, and target `0` or `None` in `set_drug_target` stops TCI |
| `set_continuous_fluid_rate(ml_hr)`, `set_fluid_warmer(enabled)`, `give_fluid(volume_ml)`, `give_plasmalyte(volume_ml=500.0)`, `give_saline(volume_ml)`, `give_albumin(volume_ml)` | Sets maintenance crystalloid rate (mL/hr) and 37 °C fluid warmer, or queues lactated Ringer's, Plasma-Lyte A / 148, 0.9% saline, or 5% albumin on the fluid channel |
| `give_blood(volume_ml=300.0, hematocrit=0.55)`, `give_ffp(volume_ml=250.0)`, `give_platelets(volume_ml=250.0)`, `give_cryoprecipitate(volume_ml=100.0)` | Queues packed red cells with donor hematocrit 0.01 to 0.70 or citrated plasma blood products on the blood channel |
| `give_d5w(volume_ml=250.0)`, `give_d10w(volume_ml=100.0)`, `give_d50w(volume_ml=50.0)`, `give_lipid_emulsion(volume_ml)`, `set_lipid_infusion(ml_min)` | Delivers IV dextrose, with D5W on the fluid channel and D10W/D50W on the bolus dextrose channel, plus 20% lipid emulsion boluses or infusions |
| `give_calcium_chloride(mg)`, `give_magnesium_sulfate(grams)`, `set_magnesium_infusion(g_hr)`, `give_sodium_bicarbonate(meq=50.0)` | Delivers IV calcium chloride, magnesium sulfate bolus or infusion, and 8.4% sodium bicarbonate; see [`engine.py`](../anasim/core/engine.py) for dose ceilings |
| `set_bair_hugger(target_c)`, `set_surface_cooling(on)`, `set_position(position)` | Controls forced-air warming, surface cooling, and surgical positioning |
| `measure_nibp()`, `set_nibp_interval(seconds)`, `set_arterial_line(placed)`, `set_arterial_transducer_level(level)`, `set_central_line(placed)`, `set_ecg_lead(lead)`, `alarms.set_limits(limits)`, `nmb.set_mode(mode, time)` | Triggers NIBP cycles, places or removes arterial/central lines, switches arterial transducer zeroing (`"heart"` or `"brain"`) or ECG lead (`"II"` or `"V5"`), updates alarm limits in [`alarms.py`](../anasim/monitors/alarms.py), and controls neuromuscular monitoring in [`neuromuscular.py`](../anasim/monitors/neuromuscular.py) |
| `draw_blood_gas(site="arterial")`, `measure_act()`, `measure_coag_panel()`, `measure_rotem()`, `measure_glucose()`, `perform_exam(domain)` | Draws blood gases (`"arterial"`, `"right_radial"`, `"femoral"`, `"pre_oxy"`, `"post_oxy"`), runs ACT/coag/ROTEM/glucose diagnostics, or returns a bedside `ExamFinding` (`"neuro"`, `"chest"`, `"circulation"`, `"cardiac"`, `"neuraxial"`) |
| `set_defibrillator_energy(energy_j)`, `charge_defibrillator(energy_j=None)`, `disarm_defibrillator()`, `defibrillate(synchronized=False)` | Controls defibrillation and synchronized cardioversion from 20 to 360 J; `defibrillate()` returns `ShockResult`, with outcomes fixed by `rng_seed` |
| `set_chest_compressions(active, ...)`, `set_cpr_quality(...)`, `set_pacing(...)` | Controls chest compressions (rate, depth, recoil) and transcutaneous or epicardial temporary pacing (`"off"`, `"vvi"`, `"voo"`, `"aai"`, `"ddd"`, `"doo"`); see [`engine.py`](../anasim/core/engine.py) for bounds |
| `start_vv_ecmo(...)`, `start_va_ecmo(...)`, `start_cpb(...)`, `stop_extracorporeal(*, reinfuse=False, reinfuse_reservoir=False)` | Starts or stops VV ECMO, VA ECMO, or CPB; `reinfuse_reservoir=True` returns CPB reservoir blood while discarding tubing prime |
| `set_ecmo_flow(l_min)`, `set_ecmo_sweep(l_min)`, `set_ecmo_fio2(fio2)`, `set_ecmo_fco2(fco2)`, `set_ecmo_sevo(percent)`, `add_cpb_reservoir_fluid(...)`, `give_cardioplegia(...)`, `stop_cardioplegia()` | Adjusts active ECMO/CPB flow, sweep, gas fractions, volatile delivery, reservoir fluid, and cardioplegia; additional heater-cooler, LV-vent, clamp, blood-gas strategy, and bypass-alarm controls live in [`engine.py`](../anasim/core/engine.py) |
| `give_spinal(...)`, `place_epidural(placed=True)`, `give_epidural_bolus(...)`, `set_epidural_infusion(...)`, `check_neuraxial_level()`, `trigger_high_spinal()`, `stop_neuraxial()` | Controls spinal and epidural neuraxial anesthesia (bupivacaine, ropivacaine, lidocaine), bedside level checks, and high-spinal events |
| `attempt_intubation(technique="dl")`, `attempt_sga()`, `perform_fona()`, `set_oral_airway(placed)`, `set_two_hand_mask(active)` | Airway escalation (`"dl"`, `"vl"`, `"vl_bougie"`, `"fiberoptic"`), SGA rescue, eFONA, and mask adjuncts; difficult-airway and esophageal-intubation instructor triggers live in [`engine.py`](../anasim/core/engine.py) |
| `set_ett_depth(depth_cm)`, `reposition_ett()`, `set_lung_isolation(mode, ...)`, `set_nondependent_cpap(cmh2o, ...)`, `reinflate_nondependent_lung()`, `start_right_mainstem_intubation(...)` | ETT depth and repositioning, DLT/bronchial-blocker one-lung ventilation, non-dependent CPAP and reinflation, and right-mainstem migration triggers with a matching `stop_*` helper in [`engine.py`](../anasim/core/engine.py) |
| `set_bronchospasm(severity)`, `set_airway_obstruction(severity)`, `set_auto_laryngospasm(enabled)`, `set_ards_shunt(fraction)`, `set_rhythm(rhythm_name)` | Sets airway tone, additional right-to-left pulmonary shunt (0 to 0.90), and cardiac rhythm |
| `start_hemorrhage(rate_ml_min=500.0)`, `start_anaphylaxis()`, `start_sepsis()`, `start_malignant_hyperthermia()`, `start_disturbance(profile)`, `set_disturbance_profile(profile)`, `event_active(name)`, `stop_events()` | Core circulatory, metabolic, and surgical-stimulation event triggers, queries, reset, and matching `stop_*` helpers in [`engine.py`](../anasim/core/engine.py) |
| `start_pneumothorax(...)`, `decompress_pneumothorax()`, `start_pulmonary_embolism(...)`, `give_thrombolysis()`, `start_venous_air_embolism(...)`, `aspirate_vae_air()`, `start_pneumoperitoneum(...)`, `start_tamponade(...)`, `pericardiocentesis(...)`, `surgical_pericardial_window()` | Thoracic, embolic, laparoscopic, and tamponade triggers, rescue procedures, and matching `stop_*` helpers in [`engine.py`](../anasim/core/engine.py) |
| `trigger_last_crisis(...)`, `trigger_methemoglobinemia(...)`, `start_protamine_reaction()`, `arm_protamine_reaction(armed=True)` | Drug-toxicity, methemoglobinemia, and Type III protamine-reaction triggers with matching `stop_*` helpers in [`engine.py`](../anasim/core/engine.py) |
