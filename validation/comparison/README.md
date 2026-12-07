# Simulator comparisons

These scripts compare AnaSim against two unmodified open-source Python
anesthesia simulators with overlapping propofol, remifentanil, norepinephrine,
and rocuronium models:

- [PAS 2.0](https://github.com/AnesthesiaSimulation/Python_Anesthesia_Simulator)
  ([Aubouin-Pairault et al., 2023](https://doi.org/10.21105/joss.05480), commit `caab01b`)
- [AReS](https://github.com/ManuMerlo/AReS-Anesthesia-Response-Simulator)
  ([Hosseinirad et al., 2025](https://doi.org/10.1016/j.cmpb.2025.108901), commit `0f0d1f9`)

External clones and their virtual environment live under gitignored
`validation/comparison/.external/` and `validation/comparison/.venv/` so the
main AnaSim package environment stays separate.

## Setup and run

Clone both repositories unmodified and install dependencies from the repository
root:

```bash
mkdir -p validation/comparison/.external
git clone https://github.com/AnesthesiaSimulation/Python_Anesthesia_Simulator.git validation/comparison/.external/PAS
git clone https://github.com/ManuMerlo/AReS-Anesthesia-Response-Simulator.git validation/comparison/.external/AReS

uv venv validation/comparison/.venv
uv pip install --python validation/comparison/.venv/bin/python \
  casadi control duckdb matplotlib numpy pandas pytest scipy
```

Verify adapter parity, then run the comparison scripts:

```bash
validation/comparison/.venv/bin/pytest tests/test_comparison_adapters.py -v
validation/comparison/.venv/bin/python -m validation.comparison.compare_bis
validation/comparison/.venv/bin/python -m validation.comparison.compare_mover
validation/comparison/.venv/bin/python -m validation.comparison.compare_dose_i
validation/comparison/.venv/bin/python -m validation.comparison.compare_vitaldb_tiva
validation/comparison/.venv/bin/python -m validation.comparison.compare_trials_and_perf --repeats 3
validation/comparison/.venv/bin/python -m validation.comparison.iiv_vpc
```

## Calibration provenance and reports

AnaSim calibrated several surgical hemodynamic parameters on
[VitalDB](https://doi.org/10.1038/s41597-022-01411-5), and PAS 2.0 also ships a
VitalDB-fitted hemodynamic and disturbance model (`model="VitalDB"`, fitted to
54 VitalDB TIVA patients via Optuna). To keep out-of-sample performance separate
from development-set fits, VitalDB TIVA hemodynamics are reported in two tiers:
VitalDB-calibrated (`AnaSim default` and `PAS 2.0 VitalDB`) and literature-only
(`AnaSim Su 2023 ablation`, `PAS 2.0 Su`, `AReS as shipped`, and
`AReS corrected`).

VitalDB BIS, [MOVER](https://doi.org/10.1093/jamiaopen/ooad084) (TIVA induction
and norepinephrine starts), [DOSE-I](https://doi.org/10.5281/zenodo.18483292)
(standalone opioid-free propofol sedation across all six configurations), and
the prospective clinical trials are out of sample for all simulators.

| Script | Report | Provenance | Scope |
|--------|--------|------------|-------|
| `compare_bis.py` | [results/compare_bis.md](results/compare_bis.md) | Out of sample | VitalDB TIVA BIS across phases and age strata with paired MAE vs AnaSim |
| `compare_mover.py` | [results/compare_mover.md](results/compare_mover.md) | Out of sample | MOVER TIVA induction (including a no-midazolam subgroup) and isolated norepinephrine starts |
| `compare_dose_i.py` | [results/compare_dose_i.md](results/compare_dose_i.md) | Out of sample | DOSE-I opioid-free propofol sedation MAP (strict `n = 65`, cuff `n = 96`, age strata, paired differences) and ECG HR (`n = 159`) |
| `compare_vitaldb_tiva.py` | [results/compare_vitaldb_tiva.md](results/compare_vitaldb_tiva.md) | Two-tier | VitalDB TIVA induction and untreated open supine surgical hemodynamics across all six variants |
| `compare_trials_and_perf.py` | [results/compare_trials_and_perf.md](results/compare_trials_and_perf.md) | Literature trials | Propofol-only trials (Claeys 1988, Morley 2010, Fairfield 1991, Robinson 1997, Sitsen 2021), remifentanil-only (Bolliger 2011), TIVA induction trials (Sjøen 2023, Sjøen 2024, Poterman 2017, Oh 2025; with Windkessel SAP nadirs), rocuronium `0.6 mg/kg` onset/duration, and 60-minute runtime |
| `iiv_vpc.py` | [results/iiv_vpc.json](results/iiv_vpc.json) | VitalDB and MOVER | Monte Carlo inter-patient variability (IIV) visual predictive checks on VitalDB and MOVER TIVA |

## Adapter notes

Shared wrappers, Varvel metrics (`MDPE`, `MDAPE`, `Wobble`, `Divergence`), and
patient-level percentile bootstrap 95% confidence intervals live in
[`adapters.py`](adapters.py).

| Topic | Details |
|-------|---------|
| Demographics and sex encoding | AnaSim uses `"male"` and `"female"`; PAS uses `[age, height, weight, sex]` with `1` for male and `0` for female; AReS uses `[height, weight, age, gender]` with `0` for male and `1` for female. [`tests/test_comparison_adapters.py`](../../tests/test_comparison_adapters.py) verifies that female Eleveld propofol clearance exceeds male clearance in all three simulators |
| PAS 2.0 (`caab01b`) | Imports unmodified PK, BIS, hemodynamic, neuromuscular, and disturbance classes directly to bypass broken top-level imports and missing `model_hemo` forwarding in upstream PR #52. Rocuronium inputs in `pk_models.py` are in `mg/s` (matching AnaSim and AReS), despite an older upstream docstring stating `ug/s` |
| AReS (`0f0d1f9`) | Evaluated both as shipped (`t_s = 5 s`) and in a corrected diagnostic mode isolating four upstream defects: (1) each `5 s` step integrates only `4 s` (`t_s = 1` raises `IndexError`), (2) `output_init` leaves internal hemodynamic baselines uninitialized so zero-drug runs drift toward Su's defaults (`91.8 mmHg`, `62.9 bpm`), (3) missing parentheses in Eleveld remifentanil `V3` collapse `V3` toward zero (`Minto` is unaffected), and (4) BIS disturbance integration re-runs across the full array on every step, causing quadratic runtime. Hemodynamic-only replays pass `DoHMeasure.WAV` (verified bit-identical on `MAP`, `HR`, `SV`, `CO`, and `TPR`) |
| AnaSim Su 2023 ablation | Restores Su et al. (2023) propofol-remifentanil hemodynamic parameters and sets propofol and opioid cardiovascular equilibration half-times to `ln(2) / 0.072 = 9.63 min` (matching Su's `kout = 0.072/min` turnover rate) inside AnaSim |
