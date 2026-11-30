# VitalDB comparisons

These scripts compare AnaSim's ventilation, gas exchange, anesthetic PK/PD
(propofol and sevoflurane BIS and uptake), hemodynamics, laparoscopy, blood
gases, and core temperature against VitalDB recordings used for model
development and calibration. Run them from the repository root after completing
the [contributor setup](../../CONTRIBUTING.md#setup) (figure flags `--figure`
and `--figures` require Matplotlib from the `validation` dependency group).
Uncached tracks download into `validation/vitaldb/.vitaldb_cache/`.

```bash
python -m validation.vitaldb.vitaldb_ventilation
python -m validation.vitaldb.vitaldb_peep
python -m validation.vitaldb.vitaldb_anesthetics
python -m validation.vitaldb.vitaldb_sevo_bis
python -m validation.vitaldb.vitaldb_tiva
python -m validation.vitaldb.vitaldb_sevo
python -m validation.vitaldb.vitaldb_pulse_pressure
python -m validation.vitaldb.vitaldb_co
python -m validation.vitaldb.vitaldb_vasopressors
python -m validation.vitaldb.vitaldb_laparoscopy
python -m validation.vitaldb.vitaldb_labs
python -m validation.vitaldb.vitaldb_temperature
```

Each script writes its report to `results/` and screens unique subjects inside
AnaSim's adult patient domain (general anesthesia, oral single-lumen tube, age
18 to 85 years, weight 50 to 200 kg, height 150 to 200 cm, BMI 18 to 60 kg/m²).
All scripts pass preoperative hemoglobin and Cockcroft-Gault creatinine
clearance into `Patient` when recorded, and the compliance, anesthetic, TIVA,
and sevoflurane reports retain a legacy-core subgroup row. Shared data loading,
replay, and cross-validation helpers live in `vitaldb_data.py` and
`vitaldb_replay.py`. CPU-bound scripts accept `--workers N` (defaulting to the
available CPU count).

The source data come from VitalDB (Lee et al., *Scientific Data*, 2022) and are
used under CC BY-NC-SA 4.0 and the VitalDB data use agreement.

## Reports

Generated reports in `results/` hold the current cohort counts, summary tables,
and confidence intervals for each script:

| Script | Report | Scope |
|---|---|---|
| `vitaldb_ventilation.py` | [results/vitaldb_ventilation.md](results/vitaldb_ventilation.md) | Circuit resistance, sensor lag, capnography, VCV/PCV mechanics, supine compliance CV, PEEP aeration |
| `vitaldb_peep.py` | [results/vitaldb_peep.json](results/vitaldb_peep.json) | Pre-incision PEEP step audit and `LungAeration` replay |
| `vitaldb_anesthetics.py` | [results/vitaldb_anesthetics.md](results/vitaldb_anesthetics.md) | Propofol-to-BIS and inspired-to-end-tidal sevoflurane uptake |
| `vitaldb_sevo_bis.py` | [results/vitaldb_sevo_bis.md](results/vitaldb_sevo_bis.md) | Sevoflurane end-tidal to BIS during maintenance and emergence |
| `vitaldb_tiva.py` | [results/vitaldb_tiva.md](results/vitaldb_tiva.md) | Propofol-remifentanil TIVA induction and surgical hemodynamics |
| `vitaldb_sevo.py` | [results/vitaldb_sevo.md](results/vitaldb_sevo.md) | Propofol bolus induction and sevoflurane surgical hemodynamics |
| `vitaldb_pulse_pressure.py` | [results/vitaldb_pulse_pressure.md](results/vitaldb_pulse_pressure.md) | Awake NIBP and intraoperative invasive arterial pulse pressure and CVP |
| `vitaldb_co.py` | [results/vitaldb_co.md](results/vitaldb_co.md) | Paired pre-incision to surgery CO, SV, and SVR against EV1000 and Vigileo |
| `vitaldb_vasopressors.py` | [results/vitaldb_vasopressors.md](results/vitaldb_vasopressors.md) | Continuous norepinephrine and phenylephrine infusions and acute step-ups |
| `vitaldb_laparoscopy.py` | [results/vitaldb_laparoscopy.md](results/vitaldb_laparoscopy.md) | Open vs laparoscopic/robotic compliance, EtCO₂, VCO₂ proxy, and untreated MAP |
| `vitaldb_labs.py` | [results/vitaldb_labs.md](results/vitaldb_labs.md) | Intraoperative ABGs, `PaCO2 - EtCO2`, acid-base, hemodilution Hb, glucose, iCa²⁺, lactate |
| `vitaldb_temperature.py` | [results/vitaldb_temperature.md](results/vitaldb_temperature.md) | 30- and 60-minute core temperature trajectories without and with warming |

## Ventilation and PEEP

`vitaldb_ventilation.py` evaluates circuit resistance, airway sensor lag,
capnography, VCV waveform airway resistance by BMI and PFT subgroup,
pre-incision supine compliance with 5-fold patient-grouped cross-validation and
full-cohort fits, and settled `LungAeration` compliance and driving pressure
across PEEP 0-2 and PEEP 4-6. Compliance includes all eligible supine cases by
default; pass `--cases 0` or `--pcv-cases 0` to remove waveform caps, `--folds`
to change fold count, or `--figure validation/vitaldb/results/overlay.png`
(requires Matplotlib) for breath overlays.

`vitaldb_peep.py` audits pre-incision PEEP steps and replays each retained step
through `LungAeration` and `RespiratoryMechanics`. By default it reads only
cached tracks; pass `--fetch` to screen `Primus/SET_INTER_PEEP` first and
download remaining tracks only for cases with a candidate step. Use
`--cache PATH` to read another cache directory.

## Anesthetic drugs

`vitaldb_anesthetics.py` replays recorded propofol delivery (with syringe-change
volume resets unwrapped) through the PK and BIS models, and recorded inspired
sevoflurane through the uptake model, without fitting parameters. By default it
screens all eligible cases (`--tiva-cases 0 --sevo-cases 0`) and writes the
Markdown report, per-patient CSV errors, and JSON metadata.

The report gives each patient's mean absolute BIS error. Published studies
usually report median absolute prediction error (MDAPE) with different BIS
filtering, so those numbers are not directly comparable.

| Option | Effect |
|---|---|
| `--tiva-cases`, `--sevo-cases` | Limit retained sample sizes (`0` uses all eligible cases) |
| `--cohorts` | Run `both`, `tiva`, or `sevo` |
| `--seed` | Changes candidate ordering and bootstrap seed |
| `--cache`, `--output` | Change data and report directories |
| `--dt 0.5` | Runs with a smaller time step |
| `--figures` | Writes representative overlays (requires Matplotlib) |

`vitaldb_sevo_bis.py` replays recorded end-tidal sevoflurane (and optional
remifentanil) through cerebral equilibration into `BISModel` across surgical
maintenance and post-surgery emergence without fitting parameters.

## Hemodynamics

The two primary hemodynamic scripts drive the full engine across eligible ASA 1
to 3 patients (normotensive and hypertensive) with recorded drug delivery,
fluids, blood loss, pre-induction cuff MAP and HR, and intubation and surgical
stimulation. Positioning and pneumoperitoneum are not modeled. Errors are model
minus recorded.

`vitaldb_tiva.py` replays propofol-remifentanil cases, including treated
patients. From propofol to incision, each cuff reading is compared with model
MAP averaged over the preceding 40 seconds and stops at the first reading that
could prompt treatment (MAP below 65 mmHg, SBP below 90, or HR below 45).

`vitaldb_sevo.py` replays bolus propofol induction with fentanyl (when given),
remifentanil infusions (when present), and inspired sevoflurane maintenance.
Propofol onset is inferred from recorded BIS and shifted 30 seconds later than
model BIS latency implies, matching the TIVA BIS lag. Both scripts use Dräger
Primus tracks (`Primus/PPLAT_MBAR`, `Primus/TV`, `Primus/RR_CO2`,
`Primus/SET_INTER_PEEP`, `Primus/SET_TV_L`, `Primus/PEEP_MBAR`, fetching any
missing tracks on demand for screened cases so replay results do not depend on
prior cache contents) to run two-stage pre-intubation bag-mask ventilation, a
30 s laryngoscopy pause with intubation stimulation before Primus ventilator
onset, and ETT mechanical ventilation with causal recorded VT, RR, and PEEP
(fallback ventilator onset 240 s in TIVA and 210 s in sevoflurane). Both
scripts stratify untreated surgical maintenance by procedure and position
(`Open, supine`, `Laparoscopic or robotic, supine`, and `Other positions`), and
`vitaldb_sevo.py` also reports an extended untreated surgery cohort that retains
cases without a pre-induction BIS fall.

Both scripts fit a patient-offset likelihood model with patient bootstrap 95%
intervals, report 5-fold cross-validation stability, and accept
`--override '{...}'` or `--cv-grid '{"field": [v1, v2]}'` (`--folds 5`,
evaluating pre-incision induction windows) for cross-validated sweeps.

`vitaldb_co.py` compares paired pre-incision to surgery relative changes in
cardiac output, stroke volume, and derived/direct SVR (plus steady-state
medians) against uncalibrated EV1000 and Vigileo pulse-contour recordings.
`vitaldb_pulse_pressure.py` compares awake pre-induction cuff SBP, DBP, and
pulse pressure, intraoperative invasive arterial pulse pressure (at matched
MAP), and CVP against `HemodynamicModel`.
`vitaldb_vasopressors.py` replays continuous Orchestra norepinephrine
(20 mcg/mL) and phenylephrine (100 mcg/mL) infusions with invasive arterial MAP
against zero-pressor counterfactuals and acute rate step-ups (noting
confounding by indication during steady-state pressor administration).

## Additional endpoints

`vitaldb_laparoscopy.py` compares paired pre-incision to mid-surgery changes
in compliance, EtCO₂, minute ventilation, CO₂ elimination proxy, and untreated
MAP between supine open and supine laparoscopic or robotic surgeries.
`vitaldb_labs.py` evaluates settled intraoperative arterial blood gases and
chemistry panels (`PaO2`, `PaCO2 - EtCO2`, `pH`, `HCO3-`, hemodilution `dHb`,
`dGlucose`, `iCa2+`, and lactate) using recorded ventilator settings, fluids,
and blood loss.
`vitaldb_temperature.py` compares 30- and 60-minute post-equilibration
`Solar8000/BT` core temperature trajectories across BMI, age, and surgical
approach against `ThermalModel` both without and with forced-air warming.
