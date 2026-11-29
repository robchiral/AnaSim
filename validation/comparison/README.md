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

1. **VitalDB TIVA BIS (`n=218`, `compare_bis.py`)**: Out-of-sample for all three
   simulators; none calibrated its BIS PK/PD parameters on VitalDB.
2. **MOVER external datasets (`n=37` TIVA induction, `n=22` isolated norepinephrine
   infusion starts, `compare_mover.py`)**: Out-of-sample for all three simulators and
   all variants (Samad et al., *JAMIA Open*, 2023, PMID `37860605`,
   DOI `10.1093/jamiaopen/ooad084`; UCI Health EPIC, 2017 to 2022). Neither AnaSim's
   TIVA induction nor its norepinephrine model was adjusted using MOVER.
3. **VitalDB TIVA hemodynamics (`n=511` induction, `n=91` untreated open supine
   surgery, `compare_vitaldb_tiva.py`)**: Reported in two tiers: a VitalDB-calibrated
   tier (`AnaSim default` and `PAS 2.0 VitalDB`) and a literature-only tier (`AnaSim
   Su 2023 ablation`, `PAS 2.0 Su`, `AReS as shipped`, and `AReS corrected`).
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

Verify adapter parity, then run the four benchmark scripts from the repository root:

```bash
validation/comparison/.venv/bin/pytest tests/test_comparison_adapters.py -v
validation/comparison/.venv/bin/python -m validation.comparison.compare_bis
validation/comparison/.venv/bin/python -m validation.comparison.compare_mover
validation/comparison/.venv/bin/python -m validation.comparison.compare_vitaldb_tiva
validation/comparison/.venv/bin/python -m validation.comparison.compare_trials_and_perf --repeats 3
```

Reports and JSON summaries are written to `validation/comparison/results/`.

## Scripts and adapter notes

- `adapters.py`: shared patient specification, Varvel metrics (`MDPE`, `MDAPE`,
  `Wobble`, `Divergence`), patient-level percentile bootstrap 95% CIs, and unmodified
  wrappers for AnaSim, PAS 2.0, and AReS.
- `compare_bis.py`: VitalDB TIVA BIS comparison (`n=218`) with phase and age
  stratification and paired MAE differences versus AnaSim.
- `compare_mover.py`: external MOVER TIVA induction (`n=37`, plus `n=16` without
  pre-op midazolam) and isolated norepinephrine infusion starts (`n=22`, 1-min A-line).
- `compare_vitaldb_tiva.py`: two-tier VitalDB TIVA hemodynamic induction (`n=511`)
  and untreated open supine surgical maintenance (`n=91`).
- `compare_trials_and_perf.py`: published prospective hemodynamic trials, rocuronium
  `0.6 mg/kg` block profile, and 60-minute simulation speed.

Key upstream conventions and implementation caveats handled in `adapters.py`:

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

## Current results

### VitalDB TIVA BIS (`n=218`, out-of-sample for all simulators)

Full report in [results/compare_bis.md](results/compare_bis.md).

| Model | Bias (BIS) | MAE (BIS) | RMSE (BIS) | MDPE (%) | MDAPE (%) | Wobble (%) |
|---|---|---|---|---|---|---|
| AnaSim (Eleveld + 15 s filter) | -6.55 (-7.67 to -5.37) | 11.09 (10.43 to 11.74) | 13.11 | 16.7 | 21.8 | 12.7 |
| PAS 2.0 (Eleveld PK/PD) | -6.52 (-7.64 to -5.35) | 11.06 (10.40 to 11.72) | 13.08 | 16.6 | 21.9 | 12.7 |
| PAS 2.0 (Eleveld PK + Bouillon BIS) | +5.42 (4.43 to 6.44) | 10.41 (9.90 to 10.91) | 12.08 | -12.6 | 17.8 | 9.5 |
| AReS (as shipped, `t_s=5 s`, Surface) | -19.24 (-20.26 to -18.19) | 19.57 (18.60 to 20.55) | 21.13 | 76.0 | 76.0 | 21.2 |
| AReS (exact 1 s diag, Surface) | -23.38 (-24.50 to -22.27) | 23.63 (22.58 to 24.69) | 25.25 | 109.4 | 109.4 | 31.7 |
| AReS (exact 1 s diag, No interaction) | -6.60 (-7.73 to -5.41) | 11.05 (10.39 to 11.69) | 13.04 | 16.6 | 21.7 | 12.7 |

AnaSim, PAS 2.0 (Eleveld), and AReS (exact 1 s, No interaction) agree within 0.05 BIS
points. AReS's default `Interaction.SURFACE` applies a synergistic response surface
(`beta=1`) on top of Eleveld's opioid-adjusted `EC50`, lowering predicted BIS by nearly
20 points (AnaSim reduces MAE by `8.48` BIS points vs AReS as shipped and has lower MAE
in `203/218` patients, `93.1%`).

### External validation on MOVER (out-of-sample for all simulators)

Full report in [results/compare_mover.md](results/compare_mover.md).

MOVER TIVA induction (`n=37` all; `n=16` pure propofol and remifentanil without pre-op
midazolam):

| Model | All (`n=37`) Stop-rule MAP err (mmHg) | All MAE (mmHg) | All HR err (bpm) | No midazolam (`n=16`) MAP err (mmHg) | No midazolam MAE (mmHg) |
|---|---|---|---|---|---|
| AnaSim (default, VitalDB-cal) | -9.3 (-15.5 to -3.6) | 19.4 (15.7 to 23.6) | -1.8 (-5.6 to 2.0) | -4.8 (-13.9 to 5.0) | 20.3 (14.3 to 26.5) |
| PAS 2.0 (VitalDB + VitalDB dist) | +6.8 (0.8 to 12.7) | 18.3 (14.1 to 23.0) | -3.5 (-7.3 to 0.3) | +8.6 (-2.4 to 20.4) | 22.8 (14.7 to 33.1) |
| AnaSim (Su 2023 uncalibrated) | -21.2 (-28.1 to -14.6) | 26.1 (21.0 to 31.2) | +8.2 (4.3 to 12.2) | -18.7 (-29.7 to -7.3) | 27.0 (19.8 to 33.9) |
| PAS 2.0 (Su 2023) | -15.3 (-21.2 to -9.4) | 22.3 (18.1 to 27.2) | -3.8 (-7.6 to 0.1) | -12.5 (-22.8 to -1.1) | 25.1 (18.2 to 32.7) |
| AReS (as shipped, `t_s=5 s`) | -12.9 (-19.3 to -7.0) | 21.2 (17.2 to 26.0) | -5.5 (-9.3 to -1.9) | -11.3 (-21.1 to -1.3) | 23.0 (16.6 to 30.8) |
| AReS (anchored-base, exact 1 s) | -9.7 (-15.9 to -3.6) | 20.5 (16.4 to 24.8) | -0.1 (-3.8 to 3.6) | -7.2 (-18.2 to 4.3) | 24.3 (17.4 to 31.8) |

MOVER isolated norepinephrine infusion starts (`n=22`, 1-min A-line, median `3.0 mcg/min`;
recorded median peak dMAP `+5.5 mmHg`, late dMAP `+4.2 mmHg`):

| Model | Peak dMAP mod (mmHg) | Peak dMAP err (mmHg) | Peak MAE (mmHg) | Late dMAP mod (mmHg) | Peak dHR mod (bpm) |
|---|---:|---|---|---:|---:|
| AnaSim (Li PK + mechanistic alpha/beta) | +10.9 | +5.2 (1.1 to 9.4) | 8.9 (6.3 to 11.8) | +12.6 | -1.2 |
| PAS 2.0 (Beloeil PK/PD) | +2.3 | -3.0 (-6.6 to 0.7) | 7.4 (5.3 to 9.7) | +3.9 | -0.3 |
| PAS 2.0 (Li PK + Beloeil PD) | +3.6 | -2.3 (-5.8 to 1.5) | 7.1 (5.0 to 9.5) | +4.2 | -0.5 |
| AReS (Joachim, as shipped `t_s=5 s`) | +42.5 | +40.3 (34.1 to 46.8) | 40.3 (34.1 to 46.8) | +51.8 | -3.9 |
| AReS (Joachim, anchored-base exact 1 s) | +26.8 | +21.1 (15.7 to 26.3) | 21.9 (17.2 to 26.6) | +28.5 | +0.0 |

### VitalDB TIVA hemodynamics (`n=511` induction, `n=91` open supine surgery)

Full report in [results/compare_vitaldb_tiva.md](results/compare_vitaldb_tiva.md).

| Tier | Model | Induction MAP err (mmHg) | Induction MAE (mmHg) | Untreated HR err (bpm) | Open-supine surgery MAP err (mmHg) | Recorded / Model surgical rise (mmHg) |
|---|---|---|---|---|---|---|
| VitalDB-calibrated | AnaSim (default) | -2.7 (-3.5 to -1.9) | 10.8 (10.3 to 11.3) | +0.1 (-1.1 to 1.3) | -1.2 (-3.4 to 1.1) | +10.1 / +9.7 |
| VitalDB-calibrated | PAS 2.0 (`VitalDB`) | +4.9 (3.9 to 5.9) | 12.8 (12.2 to 13.4) | +2.9 (1.7 to 4.1) | +5.2 (2.6 to 8.0) | +10.1 / +7.4 |
| Literature-only | AnaSim (Su 2023) | -15.8 (-16.9 to -14.8) | 17.1 (16.2 to 18.0) | +13.5 (12.2 to 14.8) | -16.7 (-19.2 to -13.8) | +10.1 / +6.7 |
| Literature-only | PAS 2.0 (Su 2023) | -8.0 (-9.1 to -6.7) | 13.2 (12.5 to 13.8) | +2.2 (0.9 to 3.4) | -26.8 (-29.1 to -24.2) | +10.1 / -2.0 |
| Literature-only | AReS (as shipped) | -5.9 (-6.9 to -4.9) | 12.9 (12.3 to 13.5) | -1.1 (-2.4 to 0.1) | -23.6 (-25.9 to -21.0) | +10.1 / +2.7 |
| Literature-only | AReS (corrected) | -5.0 (-6.0 to -3.9) | 11.9 (11.3 to 12.5) | +6.3 (5.1 to 7.6) | -11.7 (-14.3 to -9.1) | +10.1 / +8.3 |

### Prospective trials, rocuronium NMB, and runtime

Full report in [results/compare_trials_and_perf.md](results/compare_trials_and_perf.md).

- **Propofol-only hypotension (Morley 2010, observed `-25.6%`, SD `7.3%`)**: `AnaSim
  (default)` predicts `-20.7%` (within 0.7 SD), whereas `PAS 2.0 (VitalDB)` drops only
  `-12.1%` (over 1.8 SD too shallow) because its VitalDB fit lowered `emax_propo_tpr`
  to `-0.03`.
- **High-dose propofol-remifentanil induction (Poterman 2017, observed `-37 mmHg`,
  IQR `-41 to -31`)**: `AnaSim (default)` (`-32.9 mmHg`) and `PAS 2.0 (VitalDB)`
  (`-33.6 mmHg`) fall within the observed IQR, whereas uncalibrated Su models drop
  `-48.1` to `-56.1 mmHg`.
- **Rocuronium `0.6 mg/kg` under TIVA** (clinical target: onset `60` to `90 s`,
  clinical duration `30` to `42 min`): AnaSim (`97 s`, `38.6 min`, continuous T1 and
  TOF%), PAS 2.0 Wierda and Szenohradszky (`101` and `75 s`, `34.0` and `35.1 min`,
  continuous T1/T0), AReS Da Haes and Couto (`64 s`, `53.3 min`, categorical `m0..m3`
  probabilities only).
- **60-minute TIVA runtime**: AnaSim headless runs at `763x` real-time (`4.72 s`) and
  `361x` real-time with 100 Hz monitor waveforms (`9.98 s`), compared to `2742x`
  (`1.31 s`) for PAS 2.0's PK and hemodynamic loop and `4096x` (`0.88 s`, without
  stimuli) for AReS at `t_s = 5 s`.
