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
| `--config` | Headless JSON configuration path | No file |
| `--record` | Write CSV in headless mode | `false` |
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
| `baseline_glucose` | `null` | Blood glucose, 40 to 400 mg/dL; `null` uses 90 mg/dL (150 mg/dL when `type2_diabetes` is `true`) |
| `baseline_hr` | 70 | Heart rate before any rise from pregnancy, 10 to 220 bpm |
| `baseline_map` | 90 | Mean arterial pressure, 20 to 200 mmHg |
| `baseline_rr` | 12 | Respiratory rate, 0 to 60 breaths/min |
| `baseline_vt` | `null` | Tidal volume, 50 to 2000 mL; `null` uses the volume that keeps resting PaCO₂ at 40 mmHg (lower in pregnancy) |
| `renal_function` | 1.0 | Renal function factor, 0.05 to 1.0; `1.0` is normal |
| `creatinine_clearance_ml_min` | `null` | Absolute creatinine clearance for rocuronium and sugammadex, 4.3 to 221 mL/min; `null` estimates it from age and renal function. When `renal_function` is left at `1.0`, supplying this field also derives `renal_function` for other renally cleared drugs |
| `hepatic_function` | 1.0 | Hepatic function factor, 0.5 to 1.0; `1.0` is normal |
| `coronary_flow_reserve` | 5.0 | Ratio of maximal to resting coronary flow, 1 to 5; `5` is normal |
| `heart_failure` | `"none"` | `"none"`, `"hfref"` (reduced EF), or `"hfpef"` (preserved EF) |
| `aortic_stenosis` | `false` | Enable severe aortic stenosis physiology (fixed LV-to-aortic outflow gradient and blunted arterial upstroke) |
| `pulmonary_hypertension` | `false` | Enable chronic precapillary pulmonary hypertension physiology |
| `chronic_acei_arb` | `false` | Enable unheld preoperative ACE inhibitor or ARB therapy |
| `chronic_beta_blocker` | `false` | Enable chronic preoperative beta-blocker therapy |
| `copd_severity` | 0.0 | Severity of a mixed obstructive and emphysematous profile, 0 to 1; this is not a GOLD stage |
| `type2_diabetes` | `false` | Enable type 2 diabetes physiology (150 mg/dL default baseline glucose when `baseline_glucose` is `null`) |
| `surgical_site` | `"other"` | `"other"`, `"lower_abdominal"`, or `"upper_abdominal"` |
| `gestational_age_weeks` | 0.0 | `0` for no pregnancy, or 4 to 40 weeks for a female patient aged 55 or under |
| `position` | `"supine"` | `"supine"`, `"left_lateral"`, `"right_lateral"`, `"trendelenburg"`, `"reverse_trendelenburg"`, `"prone"`, or `"sitting"` |

Patient ranges are inclusive, and numeric patient and runtime inputs must be
finite. If you set `baseline_hct`, it must be within 0.12 of
`0.03 * baseline_hb`, and setting both `renal_function` and
`creatinine_clearance_ml_min` rejects grossly inconsistent combinations. During
pregnancy, hemoglobin and hematocrit are the measured starting values.
`engine.set_position(...)` changes position directly in Python, while the
browser interface limits intraoperative position changes to maneuvers compatible
with the starting table setup. The
[model guide](MODELS.md#supported-patient-domain) describes how the models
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
| `central_line_enabled` | `false` | Display the central venous pressure (CVP) waveform; mean `cvp` is always recorded |
| `fluid_warmer_enabled` | `false` | Warm infused intravenous fluids, packed red cells, and FFP to 37 °C (excludes platelets and cryoprecipitate) |
| `maintenance_fluid_ml_hr` | `null` | Maintenance fluid rate in mL/hr, 0 to 5000; `null` uses 1 mL/kg/hr |
| `sevoflurane_enabled` | `true` | Enable the sevoflurane vaporizer; `"balanced"` requires `true` |
| `disturbance_profile` | `null` | `"stim_intubation_pulse"`, `"stim_intubation_clinical"`, `"stim_sustained_surgery"`, or `null` (internal airway pulses `"stim_fona_pulse"`, `"stim_sga_pulse"`, `"stim_opa_pulse"`, and `"stim_extubation_pulse"` are also accepted) |

## Recordings

`anasim_log_<timestamp>.csv` contains sampled
[`SimulationState`](../anasim/core/state.py) values. `time` is the elapsed
simulation time in seconds. The default interval is 1 second (must be `0` or a
finite value of at least `1e-6` seconds), and each engine step records at most
one row. An interval shorter than `dt` still produces one row per step,
headless runs flush a final row before stopping on irreversible arrest or at the
12-hour runtime limit, and restarting a recording creates a new CSV file.

`pa_co2` is arterial CO₂. `display_etco2` is the end-tidal CO₂ measurement with
sensor effects, and `etco2_signal_valid` reports whether it is valid. When
`spo2_signal_valid` or `etco2_signal_valid` is false, the corresponding
displayed reading is `0`, as are `pulse_rate` and `perfusion_index` without a
detected pulse. `apnea_s` is the time since the last detected breath. `NaN` in
`paw_plat` means that plateau pressure is
unavailable. The [field groups](ARCHITECTURE.md#simulation-state) and
[units](../anasim/core/state.py) describe the other columns.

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
through engine methods (see [`engine.py`](../anasim/core/engine.py) for full
signatures and optional keyword arguments). `engine.step(dt)` stops at `43200` s
(12 simulated hours), sets `engine.running = False`, and forces a final CSV row
if recording is active. `engine.output_buffer` holds 20 seconds of monitor
waveform samples, spaced 10 ms apart or less at any `dt`. Repeated fluid,
blood-product, lipid, bolus dextrose, or bicarbonate orders drain sequentially
on their own intravenous channel rather than multiplying delivery rate.

| Method | Notes |
|--------|-------|
| `set_vent_settings(rr, vt, peep, ie, mode, ...)` | Takes tidal volume `vt` in liters, whereas `Patient.baseline_vt` takes mL |
| `set_vent_power(True)` | Starts the ventilator after you apply its settings |
| `set_bag_mask_ventilation(True, rr=None, vt=None, p_max=None)` | Starts bag ventilation; optional rate (1 to 40 breaths/min), tidal volume (0.05 to 1.2 L), and APL limit (0 to 70 cmH₂O) keep current values when omitted |
| `deliver_manual_breath()` | Queues one manual squeeze at the current bag tidal volume and APL setting; requires a connected airway (non-zero mask seal on facemask), APL at least 0.5 cmH₂O, and ventilator and continuous bagging off |
| `set_apl_valve(cmh2o)` | Sets the APL valve for bag ventilation and spontaneous breathing (0 to 70 cmH₂O; default 0, fully open) |
| `trigger_o2_flush(duration_s=1.5)` | Delivers 45 L/min pure O₂ bypassing the vaporizer for 0.1 to 10 s while O₂ supply is active |
| `set_pipeline_connected(gas, connected, ...)`, `set_pipeline_pressure(gas, pressure_psig)`, `set_cylinder_valve(gas, open_)`, `replace_cylinder(gas, fraction=1.0)`, `set_ventilator_drive_gas(mode)` | Controls O₂, air, and N₂O wall pipelines, backup E-cylinders, and ventilator drive gas (`"o2"`, `"o2_only"`, `"air"`, or `"electric"`) |
| `set_mask_seal(seal)` | Takes a fraction from 0 (open) to 1 (tight seal), whereas the browser shows percent |
| `set_vaporizer(percent)` | Sets the sevoflurane dial as a percentage |
| `give_drug_bolus(drug_name, amount)` | Gives a bolus in the [registry's units](../anasim/core/drug_registry.py) (dobutamine and clevidipine are infusion-only; adenosine uses central venous transit when a central line is enabled), or `"sugammadex"` in mg |
| `give_albuterol(puffs=4.0)` | Delivers inhaled MDI albuterol (90 mcg/puff, `0 < puffs <= 32`), scaled by airway patency, mask seal, and inspiratory flow |
| `set_drug_rate(key, rate_user_unit)` | Uses the [registry's units](../anasim/core/drug_registry.py); weight-based rates (propofol, remimazolam, remifentanil, dexmedetomidine, rocuronium, dobutamine, milrinone, esmolol, ketamine, lidocaine) use total body weight |
| `enable_tci(drug, target, mode="effect_site")` | Requires `tci_enabled=True`; a target of 0 stops TCI |
| `set_drug_target(key, target)` | Preserves the active plasma or effect-site mode; `None` or `0` stops TCI |
| `give_fluid(volume_ml)`, `give_plasmalyte(volume_ml=500.0)`, `give_saline(volume_ml)`, `give_albumin(volume_ml)` | Queues lactated Ringer's, Plasma-Lyte A / 148, 0.9% saline, or 5% albumin on the fluid channel |
| `give_blood(volume_ml=300.0, hematocrit=0.55)`, `give_ffp(volume_ml=250.0)`, `give_platelets(volume_ml=250.0)`, `give_cryoprecipitate(volume_ml=100.0)` | Queues packed red cells (donor hematocrit 0.01 to 0.70, 75 mL/min) or citrated plasma blood products on the blood channel |
| `give_d5w(volume_ml=250.0)`, `give_d10w(volume_ml=100.0)`, `give_d50w(volume_ml=50.0)` | Queues 5%, 10%, or 50% intravenous dextrose (D5W on the fluid channel; D10W at 50 mL/min and D50W at 25 mL/min on the bolus dextrose channel) |
| `give_lipid_emulsion(volume_ml)`, `set_lipid_infusion(ml_min)` | Gives up to 3,000 mL of 20% lipid emulsion over 2.5 simulated minutes or sets a continuous infusion (0 to 200 mL/min) |
| `give_calcium_chloride(mg)`, `give_magnesium_sulfate(grams)`, `set_magnesium_infusion(g_hr)`, `give_sodium_bicarbonate(meq=50.0)` | Gives IV calcium chloride (up to 10,000 mg; 6.8 mmol/g), magnesium sulfate bolus (up to 30 g; 4.057 mmol/g) or infusion (0 to 10 g/hr), or 8.4% sodium bicarbonate (up to 500 mEq at 100 mL/min) |
| `set_fluid_warmer(enabled)` | Turns the 37 °C intravenous fluid and blood warmer on or off |
| `set_defibrillator_energy(energy_j)`, `charge_defibrillator(energy_j=None)`, `disarm_defibrillator()` | Selects 20 to 360 J (default 200 J), charges (5 simulated seconds at 200 J, held 60 seconds), or disarms a pending charge or sync shock |
| `defibrillate(synchronized=False)` | Returns a `ShockResult` (`NOT_READY`, `NOT_DELIVERED`, `PENDING`, or `DELIVERED`); `rng_seed` fixes outcomes |
| `set_chest_compressions(active, *, rate=None, depth_cm=None, recoil=None)`, `set_cpr_quality(*, rate=None, depth_cm=None, recoil=None)` | Starts or stops chest compressions and adjusts rate (60 to 160 /min), depth (2 to 7 cm), and recoil (0 to 1) |
| `set_pacing(*, mode=None, route=None, rate_bpm=None, output_ma=None)` | Configures temporary pacing (`"off"`, `"vvi"`, `"voo"` on transcutaneous 0 to 200 mA; also `"aai"`, `"ddd"`, `"doo"` on epicardial 0 to 25 mA; 30 to 180 bpm) |
| `refill_vaporizer(level_ml=250.0)` | Refills the sevoflurane vaporizer liquid reservoir (0 to 250 mL) |
| `set_arterial_line(placed)`, `set_arterial_transducer_level(level)`, `set_central_line(placed)`, `set_ecg_lead(lead)`, `alarms.set_limits(limits)` | Places or removes arterial and central lines mid-session, switches arterial transducer zeroing (`"heart"` or `"brain"`), selects ECG lead (`"II"` or `"V5"`), or updates alarm limits within the bounds in [`alarms.py`](../anasim/monitors/alarms.py) |
| `start_vv_ecmo(...)`, `start_va_ecmo(...)`, `start_cpb(...)`, `stop_extracorporeal(*, reinfuse=False, reinfuse_reservoir=False)` | Starts or stops VV ECMO, VA ECMO, or CPB (`reinfuse_reservoir=True` returns CPB reservoir blood while discarding tubing prime) |
| `set_ecmo_flow(l_min)`, `set_ecmo_sweep(l_min)`, `set_ecmo_fio2(fio2)`, `set_ecmo_fco2(fco2)`, `set_ecmo_sevo(percent)` | Adjusts active circuit blood flow 0 to 8 L/min, sweep 0 to 15 L/min, FiO₂ 0.21 to 1.0, CPB FCO₂ 0 to 0.10, and oxygenator sevoflurane 0 to 8% |
| `add_cpb_reservoir_fluid(volume_ml, kind="crystalloid", hematocrit=0.55)`, `give_cardioplegia(...)`, `stop_cardioplegia()` | Adds CPB reservoir fluid (`"crystalloid"`, `"plasmalyte"`, `"saline"`, `"albumin"`, or `"blood"`) or controls antegrade and retrograde Buckberg and del Nido cardioplegia |
| `draw_blood_gas(site="arterial")` | Draws a blood gas sample (ready after 120 s); sites are `"arterial"`, `"right_radial"`, `"femoral"`, plus `"pre_oxy"` and `"post_oxy"` during active ECMO or CPB |
| `measure_act()`, `measure_coag_panel()`, `measure_rotem()`, `measure_glucose()` | Runs whole-blood ACT (60 s), laboratory coagulation panel (120 s), streaming 5-channel ROTEM (60 s prep, 45 min live run), or point-of-care glucose (10 s, mg/dL) |
| `perform_exam(domain)` | Returns a timestamped bedside physical exam or focused ultrasound `ExamFinding` (`"neuro"`, `"chest"`, `"circulation"`, `"cardiac"`, or `"neuraxial"`) |
| `set_ards_shunt(fraction)`, `start_protamine_reaction()`, `stop_protamine_reaction()`, `arm_protamine_reaction(armed=True)` | Sets additional right-to-left pulmonary shunt (0 to 0.90) or controls a Type III protamine pulmonary vasoconstriction reaction |
| `attempt_intubation(technique="dl")`, `attempt_sga()`, `perform_fona()`, `set_oral_airway(placed)`, `set_two_hand_mask(active)` | Airway escalation (`"dl"`, `"vl"`, `"vl_bougie"`, `"fiberoptic"`), SGA rescue, eFONA, and mask adjuncts; instructor triggers `set_difficult_airway`, `arm_esophageal_intubation`, and `set_esophageal_intubation` |
| `start_pneumothorax(...)`, `decompress_pneumothorax()`, `start_pulmonary_embolism(...)`, `give_thrombolysis()`, `start_venous_air_embolism(...)`, `aspirate_vae_air()`, `start_pneumoperitoneum(...)` | Thoracic, embolic, and laparoscopic crisis controls, rescue procedures, and matching `stop_*` helpers |
| `set_ett_depth(depth_cm)`, `reposition_ett()`, `set_lung_isolation(mode, ...)`, `set_nondependent_cpap(cmh2o, ...)`, `reinflate_nondependent_lung()`, `start_right_mainstem_intubation(...)` | ETT depth and repositioning, DLT/bronchial-blocker one-lung ventilation, non-dependent CPAP and reinflation, and right-mainstem migration triggers (`stop_right_mainstem_intubation`) |
| `start_tamponade(...)`, `stop_tamponade()`, `pericardiocentesis(...)`, `surgical_pericardial_window()` | Acute or chronic cardiac tamponade triggers and pericardial drainage procedures |
| `give_spinal(...)`, `place_epidural(placed=True)`, `give_epidural_bolus(...)`, `set_epidural_infusion(...)`, `check_neuraxial_level()`, `trigger_high_spinal()`, `stop_neuraxial()` | Spinal and epidural neuraxial anesthesia (bupivacaine, ropivacaine, or lidocaine, including accidental intrathecal or intravascular boluses), bedside level checks, and high-spinal controls |
| `trigger_last_crisis(drug="bupivacaine", dose_mg=None)`, `stop_last_crisis()`, `trigger_methemoglobinemia(agent="benzocaine", ...)`, `stop_methemoglobinemia()` | Triggers or clears local anesthetic systemic toxicity (`"bupivacaine"`, `"ropivacaine"`, or `"lidocaine"`) and methemoglobinemia (`"benzocaine"`, `"prilocaine"`, or `"lidocaine"`) |
