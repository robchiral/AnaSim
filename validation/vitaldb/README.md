# VitalDB comparisons

These scripts compare AnaSim against
[VitalDB](https://doi.org/10.1038/s41597-022-01411-5) recordings (Lee et al.,
*Scientific Data*, 2022), used under CC BY-NC-SA 4.0 and the VitalDB data use
agreement for model development and calibration.

Each script screens unique adult subjects with an oral single-lumen tracheal
tube under general anesthesia inside AnaSim's
[input limits](../../docs/CLI_USAGE.md#fields), passes recorded preoperative
hemoglobin and Cockcroft-Gault creatinine clearance into `Patient`, and reports
model-minus-recorded errors. The compliance, anesthetic, TIVA, and sevoflurane
reports retain a legacy-core subgroup row.

## Run

Run from the repository root after completing the
[contributor setup](../../CONTRIBUTING.md#setup) with the `validation`
dependency group (`duckdb`, `matplotlib`, and `scipy`). Uncached tracks download
into `validation/vitaldb/.vitaldb_cache/`. Shared loaders and replay helpers
live in [`vitaldb_data.py`](vitaldb_data.py) and
[`vitaldb_replay.py`](vitaldb_replay.py). CPU-bound scripts accept
`--workers N`.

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

`vitaldb_peep.py` reads cached tracks by default; pass `--fetch` to screen PEEP
settings and download tracks for candidate step cases. Pass `--help` to any
script for cache/output paths, cohort caps (`--cases 0`, `--pcv-cases 0`,
`--tiva-cases`, `--sevo-cases`), `--cohorts`, `--dt`, and figure flags
(`--figure` or `--figures`, requiring Matplotlib).

## Reports

Generated reports in `results/` hold the current cohort counts, summary tables,
and 95% confidence intervals.

| Script | Report | Scope |
|--------|--------|-------|
| `vitaldb_ventilation.py` | [results/vitaldb_ventilation.md](results/vitaldb_ventilation.md) | Circuit resistance, sensor lag, PCV pressure rise, capnography, VCV airway resistance by BMI and PFT, 5-fold patient-grouped supine compliance CV, PEEP aeration, and EtO₂ |
| `vitaldb_peep.py` | [results/vitaldb_peep.json](results/vitaldb_peep.json) | Pre-incision PEEP step audit and `LungAeration` / `RespiratoryMechanics` replay |
| `vitaldb_anesthetics.py` | [results/vitaldb_anesthetics.md](results/vitaldb_anesthetics.md) | Propofol-to-BIS and inspired-to-end-tidal sevoflurane uptake (unfitted) |
| `vitaldb_sevo_bis.py` | [results/vitaldb_sevo_bis.md](results/vitaldb_sevo_bis.md) | End-tidal sevoflurane (with optional remifentanil) to BIS during maintenance and emergence (unfitted) |
| `vitaldb_tiva.py` | [results/vitaldb_tiva.md](results/vitaldb_tiva.md) | Propofol-remifentanil TIVA induction and surgical hemodynamics |
| `vitaldb_sevo.py` | [results/vitaldb_sevo.md](results/vitaldb_sevo.md) | Propofol bolus induction and sevoflurane surgical hemodynamics |
| `vitaldb_pulse_pressure.py` | [results/vitaldb_pulse_pressure.md](results/vitaldb_pulse_pressure.md) | Awake cuff SBP/DBP/pulse pressure, MAP-matched intraoperative arterial pulse pressure, and CVP |
| `vitaldb_co.py` | [results/vitaldb_co.md](results/vitaldb_co.md) | Paired pre-incision to surgery CO, SV, and SVR against EV1000 and Vigileo |
| `vitaldb_vasopressors.py` | [results/vitaldb_vasopressors.md](results/vitaldb_vasopressors.md) | Continuous norepinephrine and phenylephrine infusions and acute step-ups |
| `vitaldb_laparoscopy.py` | [results/vitaldb_laparoscopy.md](results/vitaldb_laparoscopy.md) | Paired pre-incision to surgery compliance, EtCO₂, VCO₂ proxy, and untreated MAP in open vs laparoscopic or robotic surgery |
| `vitaldb_labs.py` | [results/vitaldb_labs.md](results/vitaldb_labs.md) | Settled intraoperative ABGs, `PaCO2 - EtCO2`, acid-base, hemodilution Hb, glucose, iCa²⁺, and lactate |
| `vitaldb_temperature.py` | [results/vitaldb_temperature.md](results/vitaldb_temperature.md) | 30- and 60-minute post-equilibration core temperature trajectories across BMI, age, approach, and warming |

## Hemodynamics

`vitaldb_tiva.py` and `vitaldb_sevo.py` drive the full engine across ASA 1 to 3
patients (normotensive and hypertensive) using recorded drug delivery, fluids,
blood loss, pre-induction cuff MAP and HR, and intubation and surgical
stimulation. Positioning and pneumoperitoneum are not modeled in these two
replays.

`vitaldb_tiva.py` replays propofol-remifentanil cases, including treated
patients during induction. From propofol to incision, each cuff reading is
compared with model MAP averaged over the preceding 40 seconds and stops at the
first reading that could prompt treatment (MAP below 65 mmHg, SBP below 90 mmHg,
or HR below 45 bpm). `vitaldb_sevo.py` replays bolus propofol with fentanyl
(when given), remifentanil (when present), and inspired sevoflurane; bolus
propofol onset is inferred from recorded BIS and shifted 30 seconds later to
match the TIVA BIS lag.

Both scripts fetch missing Dräger Primus ventilator tracks on demand so results
do not depend on prior cache contents. They run causal pre-intubation bag-mask
ventilation, a 30-second laryngoscopy pause with intubation stimulation, and
causal post-intubation mechanical ventilation (fallback ventilator onset 240 s in
TIVA and 210 s in sevoflurane). Both stratify untreated surgical maintenance by
procedure and position (`Open, supine`, `Laparoscopic or robotic, supine`, and
`Other positions`), fit a patient-offset likelihood model with 5-fold
cross-validation and patient bootstrap 95% intervals, and accept `--override`
and `--cv-grid` for sweeps. `vitaldb_sevo.py` also reports an extended untreated
surgery cohort retaining cases without a pre-induction BIS fall.

## Interpretation notes

| Script | Note |
|--------|------|
| `vitaldb_anesthetics.py` | Unwraps syringe-change volume resets and writes Markdown, per-patient CSV errors, and JSON metadata. Reports per-patient mean absolute BIS error rather than published MDAPE, so values are not directly comparable across filtering schemes |
| `vitaldb_co.py` | EV1000 and Vigileo are uncalibrated pulse-contour monitors, so paired pre-incision to surgery relative changes are the main comparison alongside steady-state medians |
| `vitaldb_vasopressors.py` | Replays continuous norepinephrine (`20 mcg/mL`) and phenylephrine (`100 mcg/mL`) infusions with invasive arterial MAP against zero-pressor counterfactuals and acute rate step-ups, because steady-state pressor intervals are confounded by indication |
