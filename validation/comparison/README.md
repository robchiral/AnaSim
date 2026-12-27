# Simulator comparisons

Head-to-head comparisons of AnaSim against two unmodified open-source Python
anesthesia simulators with overlapping propofol, remifentanil, and
norepinephrine models:

- [PAS 2.0](https://github.com/AnesthesiaSimulation/Python_Anesthesia_Simulator)
  ([Aubouin-Pairault et al., 2023](https://doi.org/10.21105/joss.05480), commit `caab01b`)
- [AReS](https://github.com/ManuMerlo/AReS-Anesthesia-Response-Simulator)
  ([Hosseinirad et al., 2025](https://doi.org/10.1016/j.cmpb.2025.108901), commit `0f0d1f9`)

External clones and their virtual environment live under gitignored
`validation/comparison/.external/` and `validation/comparison/.venv/`.

## Setup and run

```bash
mkdir -p validation/comparison/.external
git clone https://github.com/AnesthesiaSimulation/Python_Anesthesia_Simulator.git validation/comparison/.external/PAS
git -C validation/comparison/.external/PAS checkout caab01b
git clone https://github.com/ManuMerlo/AReS-Anesthesia-Response-Simulator.git validation/comparison/.external/AReS
git -C validation/comparison/.external/AReS checkout 0f0d1f9

uv venv validation/comparison/.venv
uv pip install --python validation/comparison/.venv/bin/python \
  casadi control duckdb matplotlib numpy pandas pytest scipy

validation/comparison/.venv/bin/pytest tests/test_external_validation.py -v
validation/comparison/.venv/bin/python -m validation.comparison.compare_bis
validation/comparison/.venv/bin/python -m validation.comparison.compare_mover
validation/comparison/.venv/bin/python -m validation.comparison.compare_dose_i
validation/comparison/.venv/bin/python -m validation.comparison.compare_vitaldb_tiva
validation/comparison/.venv/bin/python -m validation.comparison.compare_trials_and_perf --repeats 3
validation/comparison/.venv/bin/python -m validation.comparison.iiv_vpc \
  --cohort both --vitaldb-reps 100 --mover-reps 200 --residual-sd 12.19
```

## Calibration provenance and reports

Both `AnaSim (calibrated)` and `PAS 2.0 (VitalDB)` calibrated surgical
hemodynamics on [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), and
`AnaSim (calibrated)` used the 34 published clinical studies (25 TIVA studies
with 36 arms and 9 N₂O-free sevoflurane studies with 14 endpoints) as
calibration constraints. VitalDB TIVA hemodynamics are therefore grouped into
VitalDB-calibrated and volunteer-parameter tiers, while VitalDB BIS, MOVER, and
DOSE-I are external or uncalibrated evaluations for all simulators.

| Script | Report | Provenance | Scope |
|--------|--------|------------|-------|
| `compare_bis.py` | [results/compare_bis.md](results/compare_bis.md) | Uncalibrated | VitalDB TIVA BIS by phase and age with paired MAE vs AnaSim |
| `compare_mover.py` | [results/compare_mover.md](results/compare_mover.md) | External | MOVER TIVA induction, no-midazolam subgroup, and isolated norepinephrine infusion starts |
| `compare_dose_i.py` | [results/compare_dose_i.md](results/compare_dose_i.md) | External | DOSE-I opioid-free propofol MAP across strict and cuff baselines, age strata, and ECG HR |
| `compare_vitaldb_tiva.py` | [results/compare_vitaldb_tiva.md](results/compare_vitaldb_tiva.md) | Two-tier | VitalDB TIVA induction and open supine surgery without vasoactive drugs across six configurations |
| `compare_trials_and_perf.py` | [results/compare_trials_and_perf.md](results/compare_trials_and_perf.md) | Calibration studies | 25 TIVA studies (36 arms), 9 N₂O-free sevoflurane studies (14 endpoints), and 60-minute TIVA runtime |
| `iiv_vpc.py` | [results/iiv_vpc.json](results/iiv_vpc.json) | VitalDB and MOVER | Monte Carlo IIV visual predictive checks on VitalDB and MOVER TIVA |

## Adapter notes

Shared wrappers, Varvel metrics, and patient-level bootstrap 95% CIs live in
[`adapters.py`](adapters.py).

- **Sex encoding**: AnaSim uses `"male"` and `"female"`, PAS 2.0 uses `1` and
  `0`, and AReS uses `0` and `1`.
  [`tests/test_external_validation.py`](../../tests/test_external_validation.py)
  verifies that female Eleveld propofol clearance exceeds male clearance in all
  three simulators.
- **PAS 2.0 (`caab01b`)**: Imports unmodified PK, PD, and hemodynamic classes
  directly to bypass broken top-level imports and missing `model_hemo`
  forwarding.
- **AReS (`0f0d1f9`)**: Run as released at its default `t_s = 5 s` step and in
  a corrected diagnostic mode that isolates four upstream defects (each `5 s`
  step integrates only `4 s` and `t_s = 1` raises `IndexError`; `output_init`
  leaves hemodynamic baselines uninitialized; missing parentheses collapse
  Eleveld remifentanil `V3` near zero while `Minto` is unaffected; and BIS
  disturbance re-integrates the full array each step). Hemodynamic-only runs
  pass `DoHMeasure.WAV`, which is bit-identical on MAP, HR, SV, CO, and TPR.
- **AnaSim (Su)**: Restores the volunteer hemodynamic parameters of Su et al.
  (2023) with cardiovascular equilibration half-times set to
  `ln(2) / 0.072 = 9.63 min`, while retaining the clinical intubation response.
