# MOVER external validation

These scripts evaluate frozen AnaSim parameters out of sample against the EPIC
portion of [MOVER](https://doi.org/10.1093/jamiaopen/ooad084) (Samad et al.,
*JAMIA Open*, 2023; UCI Health, 2017 to 2022). No AnaSim parameters, offsets, or
time shifts are fitted to MOVER.

All scripts screen unique adult patients (first eligible general anesthesia
encounter) inside AnaSim's [input limits](../../docs/CLI_USAGE.md#fields), pass
available preoperative hemoglobin, Cockcroft-Gault creatinine clearance, glucose,
and type 2 diabetes history into `Patient`, and report model-minus-recorded
errors with patient-level percentile bootstrap 95% confidence intervals.

## Setup

Set `MOVER_DATA_DIR` (or pass `--mover-dir PATH`) to your local MOVER directory.
Raw UCI EPIC downloads contain `EMR/` CSV tables and `flowsheet_part*.csv`
files. The validation scripts prefer sorted ZSTD Parquet subsets under
`<mover-dir>/Flowsheets/Subset/<Category>/<split>.parquet` (built alongside
`patient_timings.csv` by [`prepare_flowsheets.py`](prepare_flowsheets.py)) and
fall back to scanning raw `flowsheet_part*.csv` directly when `Subset/` is
absent.

To generate the subsets once from a raw download:

```bash
python -m validation.mover.prepare_flowsheets --mover-dir /path/to/MOVER --all-splits
```

`--all-splits` writes `preop.parquet`, `intraop.parquet`, `postop.parquet`, and
`unknown.parquet` so `mover_temperature.py` can detect pre-induction warming and
probe sites across the full record. Omit it for `intraop.parquet` only, or pass
`--categories all` to extract all 16 flowsheet categories instead of the nine
used here (`BP`, `HR`, `Gas`, `O2`, `Temp`, `Blood`, `Volume`, `Vent`, `Extra`).

## Run

Run from the repository root after completing the
[contributor setup](../../CONTRIBUTING.md#setup) with the `validation`
dependency group (`duckdb`). Running any script builds a compact local Parquet
index (cohort encounters and deduplicated IV medication events) under
`validation/mover/.mover_cache/` via [`mover_data.py`](mover_data.py) and writes
deidentified aggregate reports to `results/`. Analysis scripts accept
`--workers N`. `mover_induction.py` also accepts `--arms tiva_fentanyl`,
`--exclude-ob`, `--dry-run`, and `--interpolate-sevo`.

```bash
python -m validation.mover.mover_data
python -m validation.mover.mover_induction
python -m validation.mover.mover_vasopressors
python -m validation.mover.mover_sevo_uptake
python -m validation.mover.mover_temperature
python -m validation.mover.mover_pulse_pressure_labs
python -m validation.mover.mover_mechanics_nmb
```

## Reports

Generated reports in `results/` hold the current cohort counts, summary tables,
and 95% confidence intervals.

| Script | Report | Scope |
|--------|--------|-------|
| `mover_induction.py` | [results/mover_induction.md](results/mover_induction.md) | Propofol-sevoflurane (random and all arterial-line), TIVA, and etomidate induction MAP, HR, EtSevo, and EtCO₂ |
| `mover_vasopressors.py` | [results/mover_vasopressors.md](results/mover_vasopressors.md) | Isolated phenylephrine, ephedrine, norepinephrine, esmolol, labetalol, and neostigmine/glycopyrrolate responses |
| `mover_sevo_uptake.py` | [results/mover_sevo_uptake.md](results/mover_sevo_uptake.md) | Inspired-to-end-tidal sevoflurane uptake and washout across BMI strata |
| `mover_temperature.py` | [results/mover_temperature.md](results/mover_temperature.md) | 30-, 60-, and 120-minute temperature trajectories across BMI, warming, and probe site |
| `mover_pulse_pressure_labs.py` | [results/mover_pulse_pressure_labs.md](results/mover_pulse_pressure_labs.md) | Awake cuff and intraoperative arterial pulse pressure, settled ABGs, and chemistry |
| `mover_mechanics_nmb.py` | [results/mover_mechanics_nmb.md](results/mover_mechanics_nmb.md) | Intraoperative peak inspiratory pressure across BMI and laparoscopy, plus rocuronium TOF recovery and reversal |

## Evaluation notes

| Script | Key modeling and scoring details |
|--------|----------------------------------|
| `mover_induction.py` | Replays exact MAR bolus and infusion histories (including holding-area midazolam and fentanyl), anchors baseline MAP and HR at the pre-induction cuff timestamp, replays induction and intubation events, PIP-gated pre-intubation bag-mask ventilation, causal post-intubation ventilation and fresh gas flow, and causal zero-order held 1-minute inspired sevoflurane. Scores MAP through anesthesia ready and through first vasopressor, including VitalDB's stop rule and a telemetry-aligned intubation sensitivity check |
| `mover_vasopressors.py` | Evaluates isolated maintenance boluses under 1-minute invasive arterial MAP (phenylephrine 50/100/200 mcg, first vs repeat ephedrine 5/10 mg, norepinephrine infusion starts, esmolol, and labetalol) and 1-minute ECG HR across all general anesthesia cases for neostigmine plus glycopyrrolate (excluding active volatile washout) vs glycopyrrolate alone, driven by recorded pre-event ventilation |
| `mover_sevo_uptake.py` | Replays 1-minute inspired against end-tidal sevoflurane through `VolatilePK` across BMI strata from under 25 to 35+ kg/m² using recorded time-varying ventilation and a fixed anesthetized cardiac index of 2.6 L/min/m² |
| `mover_temperature.py` | Converts °F probes to °C across 30-, 60-, and 120-minute post-equilibration windows and BMI strata up to 40+ kg/m², separating core vs peripheral probe sites and documented active warming and fluid warmers across all flowsheet splits |
| `mover_pulse_pressure_labs.py` | Evaluates awake cuff and MAP-matched arterial pulse pressure plus settled intraoperative ABGs across FiO₂, age, and BMI using recorded pre-ABG ventilation, alongside acid-base, hemodilution Hb, and glucose |
| `mover_mechanics_nmb.py` | Evaluates intraoperative peak inspiratory pressure across BMI in open supine and laparoscopic or robotic surgeries (using AnaSim's 14 mmHg CO₂ pneumoperitoneum model) and qualitative train-of-four (`TOF x/4`) spontaneous rocuronium recovery plus sugammadex and neostigmine reversal |
