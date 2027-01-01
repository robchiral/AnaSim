# MOVER external evaluation

External evaluation of AnaSim against the EPIC portion of
[MOVER](https://doi.org/10.1093/jamiaopen/ooad084) (University of California,
Irvine Health, USA; Samad et al., *JAMIA Open*, 2023; 2017 to 2022). No
parameters were calibrated to MOVER, and all parameters were held fixed for the
reported evaluations.

Scripts take each patient's first general anesthesia encounter, screen for
adult [input limits](../../docs/CLI_USAGE.md#fields), and report predicted
minus measured errors with patient-level percentile bootstrap 95% confidence
intervals. Induction, vasoactive, sevoflurane uptake, ABG, and train-of-four
replays pass preoperative hemoglobin, Cockcroft-Gault creatinine clearance,
glucose, and charted diabetes history into `Patient` when available within 30
days. Temperature, pulse pressure, and peak inspiratory pressure replays pass
demographics and diabetes history only.

## Setup and run

Set `MOVER_DATA_DIR` or pass `--mover-dir PATH`. Scripts read deduplicated,
sorted ZSTD Parquet subsets built once via
[`prepare_flowsheets.py`](prepare_flowsheets.py) and fall back to raw
`flowsheet_part*.csv` files when `Subset/` is absent:

```bash
python -m validation.mover.prepare_flowsheets --mover-dir /path/to/MOVER --all-splits
```

`--all-splits` writes `preop`, `intraop`, `postop`, and `unknown` Parquet files
so active-warming checklist rows and intraoperative probe sites are available
to all scripts (pass `--help` for isolated extraction, deduplication, and
cache-verification options). In offline cache-only directories without raw
`EMR/` CSVs, keep `patient_information.csv` out of `MOVER_DATA_DIR` so the
cache-only loader stays active.

Run from the repository root with the `validation` dependency group defined in
[`pyproject.toml`](../../pyproject.toml) (`duckdb`, `matplotlib`, `scipy`).
[`mover_data.py`](mover_data.py) caches an encounter and MAR index under
`validation/mover/.mover_cache/` (refresh with `--rebuild`). All six evaluation
scripts accept `--workers N`; pass `--help` to any script for path, cohort-cap,
and arm options.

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

| Script | Report | Scope |
|--------|--------|-------|
| `mover_induction.py` | [results/mover_induction.md](results/mover_induction.md) | Propofol-sevoflurane random and arterial-catheter cohorts, TIVA, and etomidate induction MAP, HR, EtSevo, and EtCO₂ |
| `mover_vasopressors.py` | [results/mover_vasopressors.md](results/mover_vasopressors.md) | Isolated phenylephrine, ephedrine, esmolol, labetalol, and glycopyrrolate boluses, norepinephrine infusion starts, and neostigmine with glycopyrrolate |
| `mover_sevo_uptake.py` | [results/mover_sevo_uptake.md](results/mover_sevo_uptake.md) | Inspired-to-end-tidal sevoflurane uptake, maintenance, and washout across BMI, age, and sex |
| `mover_temperature.py` | [results/mover_temperature.md](results/mover_temperature.md) | 60-minute core temperature change with 30- and 120-minute measured trajectories across BMI, age, approach, warming, and probe site |
| `mover_pulse_pressure_labs.py` | [results/mover_pulse_pressure_labs.md](results/mover_pulse_pressure_labs.md) | Awake cuff and intraoperative arterial catheter pulse pressure, settled ABGs, and chemistry |
| `mover_mechanics_nmb.py` | [results/mover_mechanics_nmb.md](results/mover_mechanics_nmb.md) | Intraoperative peak inspiratory pressure across BMI and 14 mmHg pneumoperitoneum, plus rocuronium TOF recovery and reversal |

## Notes

- **Drug timing and vasopressors**: Induction, vasoactive, and TOF replays
  apply recorded MAR timestamps. `mover_vasopressors.py` replays isolated
  vasoactive and autonomic challenges on matched balanced (sevoflurane plus
  fentanyl) or charted TIVA backgrounds and subtracts a matched untreated
  control run to remove background drift.
- **Sevoflurane and ventilation**: `mover_induction.py` holds 1-minute inspired
  sevoflurane and ventilator tracks causally. `mover_sevo_uptake.py` linearly
  interpolates inspired sevoflurane at a fixed cardiac index of 2.6 L/min/m².
  `mover_pulse_pressure_labs.py` replays time-varying ventilator schedules up
  to ABG collection with 43 °C forced-air warming when charted, while the
  vasoactive and peak-inspiratory-pressure scripts use steady-state median
  ventilator settings.
- **Temperature warming**: `mover_temperature.py` evaluates cases with charted
  warming using a 43 °C forced-air target (with 38 °C as a sensitivity check)
  and compares uncharted cases against unwarmed and forced-air bounds.
