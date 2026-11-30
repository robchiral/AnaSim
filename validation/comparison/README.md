# Simulator comparison: AnaSim, PAS 2.0, and AReS

These scripts compare AnaSim against the two open-source Python anesthesia
simulators that share overlapping propofol, remifentanil, norepinephrine, and
rocuronium models:

- **PAS 2.0** (*Python Anesthesia Simulator*; Aubouin-Pairault et al., *JOSS*, 2023,
  DOI `10.21105/joss.05480`), cloned unmodified from
  `https://github.com/AnesthesiaSimulation/Python_Anesthesia_Simulator` at commit `caab01b`.
- **AReS** (*Anesthesia Response Simulator*; Hosseinirad et al., *CMPB*, 2025,
  PMID `40580701`, DOI `10.1016/j.cmpb.2025.108901`), cloned unmodified from
  `https://github.com/ManuMerlo/AReS-Anesthesia-Response-Simulator` at commit `0f0d1f9`.

The external clones and their isolated virtual environment live under gitignored
`validation/comparison/.external/` and `validation/comparison/.venv/` so the main
AnaSim package and root environment stay separate.

## Calibration provenance

AnaSim calibrated several surgical hemodynamic parameters on VitalDB (Lee et al.,
*Scientific Data*, 2022, DOI `10.1038/s41597-022-01411-5`), and PAS 2.0 also ships
a VitalDB-fitted hemodynamic and disturbance model (`Hemo_meca_PD_model(model="VitalDB")`
and `Disturbances("VitalDB")`, fitted to 54 VitalDB TIVA patients via Optuna). To keep
out-of-sample performance separate from development-set fits, the scripts evaluate four
tiers:

1. **VitalDB TIVA BIS (`compare_bis.py`)**: Out-of-sample for all three simulators;
   none calibrated its BIS PK/PD parameters on VitalDB.
2. **MOVER external datasets (`compare_mover.py`)**: Out-of-sample for all three
   simulators and all variants (Samad et al., *JAMIA Open*, 2023, PMID `37860605`,
   DOI `10.1093/jamiaopen/ooad084`; UCI Health EPIC, 2017 to 2022). Neither AnaSim's
   TIVA induction nor its norepinephrine model was adjusted using MOVER.
3. **VitalDB TIVA hemodynamics (`compare_vitaldb_tiva.py`)**: Reported in two tiers:
   a VitalDB-calibrated tier (`AnaSim default` and `PAS 2.0 VitalDB`) and a
   literature-only tier (`AnaSim Su 2023 ablation`, `PAS 2.0 Su`, `AReS as shipped`,
   and `AReS corrected`).
4. **Prospective clinical trials, NMB, and runtime (`compare_trials_and_perf.py`)**:
   Compares all six hemodynamic variants on independent propofol-only trials
   (Claeys 1988, Morley 2010) and TIVA induction trials (Sjøen 2023, Sjøen 2024,
   Poterman 2017), rocuronium `0.6 mg/kg` onset and duration, and 60-minute runtime.

## Setup and running the scripts

Clone both upstream repositories unmodified and create the isolated virtual
environment from the repository root:

```bash
mkdir -p validation/comparison/.external
git clone https://github.com/AnesthesiaSimulation/Python_Anesthesia_Simulator.git validation/comparison/.external/PAS
git clone https://github.com/ManuMerlo/AReS-Anesthesia-Response-Simulator.git validation/comparison/.external/AReS

uv venv validation/comparison/.venv
uv pip install --python validation/comparison/.venv/bin/python \
  casadi control duckdb matplotlib numpy pandas pytest scipy
```

Verify adapter parity, then run the benchmark scripts from the repository root:

```bash
validation/comparison/.venv/bin/pytest tests/test_comparison_adapters.py -v
validation/comparison/.venv/bin/python -m validation.comparison.compare_bis
validation/comparison/.venv/bin/python -m validation.comparison.compare_mover
validation/comparison/.venv/bin/python -m validation.comparison.compare_vitaldb_tiva
validation/comparison/.venv/bin/python -m validation.comparison.compare_trials_and_perf --repeats 3
validation/comparison/.venv/bin/python -m validation.comparison.iiv_vpc
```

## Reports

Generated reports in `results/` hold the current cohort counts, summary tables,
and confidence intervals:

| Script | Report | Scope |
|---|---|---|
| `compare_bis.py` | [results/compare_bis.md](results/compare_bis.md) | VitalDB TIVA BIS comparison with phase/age strata and paired MAE vs AnaSim |
| `compare_mover.py` | [results/compare_mover.md](results/compare_mover.md) | External MOVER TIVA induction (with no-midazolam subgroup) and isolated norepinephrine starts |
| `compare_vitaldb_tiva.py` | [results/compare_vitaldb_tiva.md](results/compare_vitaldb_tiva.md) | Two-tier VitalDB TIVA induction and untreated open supine surgical hemodynamics |
| `compare_trials_and_perf.py` | [results/compare_trials_and_perf.md](results/compare_trials_and_perf.md) | Prospective hemodynamic trials (with AnaSim Windkessel SAP nadirs), rocuronium NMB, and 60-min runtime |
| `iiv_vpc.py` | [results/iiv_vpc.json](results/iiv_vpc.json) | Monte Carlo inter-patient variability (IIV) visual predictive checks on VitalDB and MOVER TIVA |

## Adapter notes

Shared wrappers, Varvel metrics (`MDPE`, `MDAPE`, `Wobble`, `Divergence`), and
patient-level percentile bootstrap 95% CIs live in `adapters.py`. Key upstream
conventions and implementation caveats handled there:

- **Demographics and sex encoding**: AnaSim uses `"male"` and `"female"`; PAS uses
  `[age, height, weight, sex]` with `1` for male and `0` for female; AReS uses
  `[height, weight, age, gender]` with `0` for male and `1` for female.
  `tests/test_comparison_adapters.py` checks that female Eleveld propofol clearance
  exceeds male clearance in all three simulators.
- **PAS 2.0 (`caab01b`)**: Upstream PR #52 replaced `simulator.py` with an older
  `Patient` class, breaking `from .simulator import Simulator` in `__init__.py`, and
  `Patient.__init__` does not pass `model_hemo` to `Hemo_meca_PD_model`. `adapters.py`
  imports unmodified `CompartmentModel`, `BIS_model`, `Hemo_meca_PD_model`,
  `TOF_model`, and `Disturbances` directly. Rocuronium inputs in `pk_models.py` are
  in `mg/s` (matching AnaSim and AReS), although an older docstring states `ug/s`.
- **AReS (`0f0d1f9`)**: Evaluated both as shipped (`Simulator`, `t_s = 5 s`) and in a
  corrected diagnostic mode using AReS's exact PK/PD/ODE classes to isolate four
  upstream defects:
  1. `AReS/patient.py` uses `t = np.arange(0, t_s, 1)` (span `t_s - 1 = 4 s` per
     `5 s` step), dropping 20% of elapsed integration time per step (`t_s = 1` raises
     an `IndexError` in `lsim`).
  2. `output_init` initializes `_hemodynamic_variables` without updating
     `_pd_hemo.base_{hr,sv,tpr}`, so zero-drug trajectories drift toward Su's default
     baseline (`91.8 mmHg`, `62.9 bpm`).
  3. `AReS/pharmacokinetics.py` omits parentheses in Eleveld remifentanil `v3`
     (`np.exp(theta6 * weight - 70)`), collapsing `V3` toward zero (`Model.MINTO` is
     unaffected).
  4. `AReS/patient.py` re-runs `signal.lsim` over the full `t_sim` disturbance array
     on every 5-s step when `doh_measure=DoHMeasure.BIS` and `stimuli` is set, giving
     quadratic runtime on multi-hour cases. Because AReS's hemodynamic ODE does not
     depend on `DoHMeasure` (verified bit-identical on `MAP`, `HR`, `SV`, `CO`, and
     `TPR`), `replay_hemo_ares` passes `DoHMeasure.WAV` for hemodynamic-only runs.
- **AnaSim Su 2023 ablation (`SU_2023_HEMO_OVERRIDES`)**: Restores Su et al. (2023)
  propofol-remifentanil parameters and sets `prop_cv_half_time_by_age` and
  `opioid_cv_half_time` to `ln(2) / 0.072 = 9.63 min` (matching Su's `kout = 0.072/min`
  turnover equilibration rate) within AnaSim's engine.
