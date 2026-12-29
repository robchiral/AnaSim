# Hemodynamic calibration suite

Scripts used to calibrate AnaSim's hemodynamic and tracheal intubation models
against [VitalDB](https://doi.org/10.1038/s41597-022-01411-5) and 34 published
clinical studies, extract empirical VitalDB blood pressure measurement noise,
screen parameter identifiability, and evaluate calibration stability.

## Run

Run from the repository root with the `validation` dependency group defined in
[`pyproject.toml`](../../pyproject.toml) (`duckdb`, `matplotlib`, `scipy`).
Scripts that replay VitalDB cases read cached tracks from
`validation/vitaldb/.vitaldb_cache/`, retained VitalDB outputs from
`validation/vitaldb/results/`, and
`validation/comparison/results/compare_vitaldb_tiva.json` (for
`target_suite.py`).

```bash
python -m validation.calibration.vitaldb_noise
python -m validation.calibration.literature_runner
python -m validation.calibration.vitaldb_intubation_fit cv --names lit_pulse stretch_30
python -m validation.calibration.etomidate_intubation
python -m validation.calibration.target_suite
python -m validation.calibration.sensitivity --mode quick --out /tmp/sens_quick.json
python -m validation.calibration.calibrate_gn svd --sens /tmp/sens_quick.json
python -m validation.calibration.calibrate_gn fit --eval-mode final --reg-lambda 0.5 --iters 2 --jac-mode forward --final-jacobian --out /tmp/calibrate_gn_fit.json
python -m validation.calibration.calibrate_gn cv --refresh-at-defaults --out /tmp/calibrate_gn_cv.json
```

`vitaldb_noise.py` takes no CLI flags and overwrites its result files directly.
`etomidate_intubation.py` accepts `--hemo` and `--pulse` JSON overrides and
prints a single profile's JSON to stdout. For the other scripts, pass `--help`
for `--workers`, `--override`, `--mode`, subcommand, and output path options.
`vitaldb_intubation_fit.py cv` reads precomputed runs from
`results/vitaldb_fit/` (created by the `run` subcommand) and prints the CV
summary JSON to stdout.

## Scripts and outputs

| Script | Output | Scope |
|--------|--------|-------|
| `vitaldb_noise.py` | [results/vitaldb_bp_noise.json](results/vitaldb_bp_noise.json), `results/vitaldb_art_sbp_residuals.npz` | Empirical VitalDB cuff-vs-arterial within-patient SD (6.02 mmHg) and detrended 90-s pre-incision arterial SAP residual bank |
| `literature_runner.py` | stdout (JSON via `--out`) | Protocol-matched replays of 25 TIVA studies (36 arms) and 9 N₂O-free sevoflurane studies (14 steady-state endpoints) with VitalDB nadir noise and discrepancy-adjusted `z` at `tau = 3` percentage points |
| `vitaldb_intubation_fit.py` | JSON to stdout (`run` writes `results/vitaldb_fit/<name>.json`) | Fivefold patient-grouped cross-validation of post-intubation decay profiles across 795 VitalDB inductions (511 TIVA and 284 BIS-timed and ventilator-onset-anchored sevoflurane) |
| `etomidate_intubation.py` | JSON to stdout | Six published etomidate intubation studies checking the intubation response without propofol vasodilation |
| `target_suite.py` | stdout (`--out` for JSON; `--save-baseline` writes [results/target_suite_baseline.json](results/target_suite_baseline.json)) | Composite TIVA and sevoflurane calibration objectives (`J_TIVA`, `J_sevo`) and VitalDB/study error limits |
| `sensitivity.py` | `results/sensitivity_<mode>.json` (or `--out`) | Centered full-parameter Jacobian screening (31 TIVA and 10 sevoflurane parameters) and shared VitalDB/literature objective evaluator imported by `calibrate_gn.py` |
| `calibrate_gn.py` | `svd` prints a summary table to stdout; `fit` writes JSON to `--out`; `cv` prints JSON to stdout (or `--out`) | Regularized constrained Gauss-Newton recalibration (`fit`), SVD identifiability analysis (`svd`), and local 5-fold patient-grouped VitalDB stability plus LOLO/LOSO refitting (`cv`) |
