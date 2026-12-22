# Hemodynamic calibration and sensitivity suite

Scripts used to calibrate AnaSim's hemodynamic and tracheal intubation models
against [VitalDB](https://doi.org/10.1038/s41597-022-01411-5) and 25 published
clinical studies, extract empirical VitalDB blood pressure measurement noise,
and verify local parameter sensitivity.

## Run

Run from the repository root with the `validation` dependency group defined in
[`pyproject.toml`](../../pyproject.toml) (`duckdb`, `matplotlib`, `scipy`).
Scripts that replay VitalDB cases read cached tracks from
`validation/vitaldb/.vitaldb_cache/` and retained VitalDB outputs from
`validation/vitaldb/results/`.

```bash
python -m validation.calibration.vitaldb_noise
python -m validation.calibration.literature_runner
python -m validation.calibration.vitaldb_intubation_fit cv
python -m validation.calibration.etomidate_intubation
python -m validation.calibration.target_suite
python -m validation.calibration.sensitivity --mode final
```

Pass `--help` to any script for `--workers`, `--override`, `--mode`, and output
path options.

## Scripts and outputs

| Script | Output | Scope |
|--------|--------|-------|
| `vitaldb_noise.py` | [results/vitaldb_bp_noise.json](results/vitaldb_bp_noise.json), `results/vitaldb_art_sbp_residuals.npz` | Empirical VitalDB cuff-vs-arterial within-patient SD (6.02 mmHg) and detrended 90-s pre-incision arterial SAP residual bank |
| `literature_runner.py` | JSON via `--out` | Protocol-matched replays of 20 TIVA studies (30 arms) and 5 N₂O-free sevoflurane studies (8 steady-state endpoints) with VitalDB nadir noise and discrepancy-adjusted `z` at `tau = 3` percentage points |
| `vitaldb_intubation_fit.py` | [results/vitaldb_intubation_cv.json](results/vitaldb_intubation_cv.json) | Fivefold patient-grouped cross-validation of post-intubation decay profiles across 795 VitalDB inductions (511 TIVA and 284 sevoflurane) |
| `etomidate_intubation.py` | [results/etomidate_intubation_cv.json](results/etomidate_intubation_cv.json) | Six published etomidate intubation studies checking the intubation response without propofol vasodilation |
| `target_suite.py` | [results/target_suite_baseline.json](results/target_suite_baseline.json) | Composite TIVA and sevoflurane calibration objectives (`J_TIVA`, `J_sevo`) and VitalDB/study error limits |
| `sensitivity.py` | [results/sensitivity_final.json](results/sensitivity_final.json) | One-at-a-time `±25%` sensitivity analysis across 26 TIVA and surgical-stimulus parameters and 10 sevoflurane and overlap parameters |
