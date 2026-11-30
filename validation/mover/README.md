# MOVER external validation

These scripts evaluate frozen AnaSim parameters out of sample against the EPIC
portion of the Medical Informatics Operating Room Vitals and Events Repository
(MOVER; Samad et al., *JAMIA Open*, 2023, PMID 37860605, DOI
10.1093/jamiaopen/ooad084; UCI Health, 2017 to 2022). No AnaSim parameters,
offsets, or time shifts are fitted to MOVER.

## Data layout and flowsheet subsetting

Raw UCI MOVER EPIC downloads contain the `EMR/` CSV tables and 19 large
`flowsheet_part*.csv` measurement files rather than per-category intraoperative
subsets. To keep repeated queries fast and compact on disk, the validation
scripts prefer sorted ZSTD Parquet subsets under
`<mover-dir>/Flowsheets/Subset/<Category>/<split>.parquet` (created from raw
`patient_information.csv` and `flowsheet_part*.csv`), and fall back to scanning
raw `flowsheet_part*.csv` directly when `Subset/` is absent.

Set `MOVER_DATA_DIR` (or pass `--mover-dir PATH`) to your local MOVER directory.
Starting from a raw UCI download, regenerate the required flowsheet subsets
once with `prepare_flowsheets.py`:

```bash
python -m validation.mover.prepare_flowsheets --mover-dir /path/to/MOVER --all-splits
```

`--all-splits` writes `preop.parquet`, `postop.parquet`, and `unknown.parquet`
alongside `intraop.parquet` so `mover_temperature.py` can detect pre-induction
warming documentation and temperature probe sites across all splits. Omit
`--all-splits` to write `intraop.parquet` only, or pass `--categories all` to
extract all 16 flowsheet categories instead of the eight used by these scripts
(`BP`, `HR`, `Gas`, `O2`, `Temp`, `Blood`, `Volume`, `Extra`).

## Running the validation scripts

Run from the repository root after completing the
[contributor setup](../../CONTRIBUTING.md#setup) with the `validation`
dependency group (which provides `duckdb`). Running any script builds a compact
local Parquet index under `validation/mover/.mover_cache/` (gitignored) and
writes deidentified aggregate reports to `results/`.

```bash
python -m validation.mover.mover_data
python -m validation.mover.mover_induction
python -m validation.mover.mover_vasopressors
python -m validation.mover.mover_sevo_uptake
python -m validation.mover.mover_temperature
python -m validation.mover.mover_pulse_pressure_labs
python -m validation.mover.mover_mechanics_nmb
```

All scripts screen unique patients (`MRN`, first eligible general anesthesia
encounter) inside AnaSim's supported adult domain (age 18 to 85 years, weight
50 to 200 kg, height 150 to 200 cm, BMI 18 to 60 kg/m²). Drug and ABG replays
pass available preoperative hemoglobin, Cockcroft-Gault creatinine clearance,
glucose, and type 2 diabetes history into `Patient`, and the analysis scripts
accept `--workers N`. Errors are model minus recorded with patient-level
percentile bootstrap 95% CIs.

## Reports

Generated reports in `results/` hold the current cohort counts, summary tables,
and confidence intervals for each script:

| Script | Report | Scope |
|---|---|---|
| `mover_induction.py` | [results/mover_induction.md](results/mover_induction.md) | Propofol-sevoflurane (random and all A-line), TIVA, and etomidate induction MAP, HR, EtSevo, and EtCO₂ |
| `mover_vasopressors.py` | [results/mover_vasopressors.md](results/mover_vasopressors.md) | Isolated phenylephrine, ephedrine, norepinephrine, esmolol, labetalol, and neostigmine/glycopyrrolate responses |
| `mover_sevo_uptake.py` | [results/mover_sevo_uptake.md](results/mover_sevo_uptake.md) | Inspired-to-end-tidal sevoflurane uptake and washout across BMI strata |
| `mover_temperature.py` | [results/mover_temperature.md](results/mover_temperature.md) | 30-, 60-, and 120-minute temperature trajectories across BMI, warming, and probe site |
| `mover_pulse_pressure_labs.py` | [results/mover_pulse_pressure_labs.md](results/mover_pulse_pressure_labs.md) | Awake NIBP and intraop A-line pulse pressure plus settled intraop ABGs and chemistry |
| `mover_mechanics_nmb.py` | [results/mover_mechanics_nmb.md](results/mover_mechanics_nmb.md) | Intraoperative PIP across BMI and laparoscopy, plus rocuronium TOF recovery and reversal |

## Script details

- `prepare_flowsheets.py`: builds `patient_timings.csv` (`START_TIME =
  min(IN_OR_DTTM, AN_START_DATETIME)`, `END_TIME = max(OUT_OR_DTTM,
  AN_STOP_DATETIME)`) and splits raw `flowsheet_part*.csv` files into sorted
  ZSTD Parquet subsets under `Flowsheets/Subset/<Category>/<split>.parquet` via
  DuckDB.
- `mover_data.py`: builds `.mover_cache/cohort.parquet` (unique-patient general
  anesthesia encounters) and `.mover_cache/meds.parquet` (normalized,
  deduplicated IV medication events filtered by `MED_ACTION_TIME` within
  `[-90 min, +15 min]` of anesthesia start/stop), plus `Extra` helpers for
  time-varying ventilation, PIP-gated pre-intubation manual bag-mask
  ventilation, fresh gas flow, active warming, fluid warmers, and temperature
  probe sites.
- `mover_induction.py`: replays exact MAR bolus and infusion histories
  (including holding-area midazolam and fentanyl at recorded MAR timestamps),
  anchors pre-induction baseline MAP and HR at the pre-induction cuff timestamp,
  and replays `Induction` and `Intubation` events, PIP-gated pre-intubation
  bag-mask ventilation (`PIP Observed >= 8 cmH2O`), causal patient-specific
  post-intubation `VT`/`RR`/`PEEP`/`FGF`, and causal zero-order held 1-minute
  `SEV In` across an unbiased propofol plus sevoflurane sample, a dedicated
  all-cohort pre-induction A-line sevoflurane group, propofol-remifentanil TIVA,
  and etomidate inductions, scoring MAP (up to `Anesthesia Ready` and through
  first pressor `<=`, with VitalDB's stop rule and a telemetry-aligned
  intubation sensitivity check), HR, same-case induction `EtSevo` (`SEV ET`),
  and post-intubation `ETCO2`.
- `mover_vasopressors.py`: evaluates isolated maintenance boluses under 1-minute
  invasive arterial MAP (`MAP-ART A-line`) for phenylephrine (`50/100/200 mcg`),
  ephedrine (`5/10 mg`, first vs repeat dose), norepinephrine infusion starts,
  esmolol, and labetalol, plus 1-minute ECG HR across all general anesthesia
  cases for neostigmine plus glycopyrrolate (excluding active volatile washout)
  versus glycopyrrolate alone, using recorded pre-event ventilation from `Extra`.
- `mover_sevo_uptake.py`: replays 1-minute `SEV In` against `SEV ET` through
  `VolatilePK` across BMI strata from under 25 to 35+ kg/m² driven by recorded
  time-varying ventilation (`Exhaled TV`, `MV`, `SET TV`, `Set Resp Rate`) from
  `Extra` and anesthetized cardiac index `2.6 L/min/m²`.
- `mover_temperature.py`: mirrors `vitaldb_temperature.py` on intraoperative
  temperature probes (°F converted to °C) across 30-, 60-, and 120-minute
  post-equilibration windows and BMI strata up to 40+ kg/m², using documented
  `Active warming device`, `Fluid Warmer`, and `Temp Source` (core vs
  peripheral) from `Extra` across all splits.
- `mover_pulse_pressure_labs.py`: mirrors `vitaldb_pulse_pressure.py` (awake
  NIBP and anesthetized MAP-matched arterial-line pulse pressure) and
  `vitaldb_labs.py` (settled intraoperative ABGs across FiO₂, age, and BMI,
  driven by recorded pre-ABG `VT`, `RR`, and `PEEP` from `Extra`, plus
  acid-base, ionized calcium, hemodilution Hb, and glucose).
- `mover_mechanics_nmb.py`: evaluates intraoperative respiratory mechanics
  (`PIP Observed` across BMI in open supine and laparoscopic/robotic surgeries
  with AnaSim's 14 mmHg CO₂ pneumoperitoneum model) and qualitative
  neuromuscular block (`TOF (x / 4)` spontaneous single-bolus rocuronium
  recovery, sugammadex reversal, and neostigmine reversal).
