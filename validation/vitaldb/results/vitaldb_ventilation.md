# VitalDB ventilation comparisons

Generated 2027-01-01. 60 steady intraoperative Dräger Primus VCV windows from 1578 eligible supine open-surgery cases, with 46 in the legacy-core subset and 6 skipped for non-VCV shape or implausible mechanics. Parameters are fitted on all 60 windows and scored out-of-fold via fivefold patient-grouped CV; values are median (IQR).

## Settings

| Setting | Measured | AnaSim default |
|---|---|---|
| Inspiratory pause (% of Ti) | 10 (10–10) | 10 |
| Pmax (cmH₂O) | 40.8 (40.8–40.8) | 40 |

## Mechanics from recorded airway pressure

R and C are matched to each case's end-of-flow drop and plateau; unfitted tissue viscoelasticity uses Jonson 1993 (`C_ve = 4 C_st`, `tau = 0.82 s`).

| Quantity | Measured | Single compartment | With tissue viscoelasticity |
|---|---|---|---|
| Resistance from end-of-flow drop (cmH₂O/(L/s)) | 9.27 (8.23–10.7) | matched | matched |
| Plateau compliance (mL/cmH₂O) | 41.4 (35.2–48.4) | matched | matched |
| Expiratory tail decay / RC | 1 (0.355–1.46) | 1.01 (0.911–1.06) | 0.978 (0.901–1.03) |
| Expiratory limb resistance (cmH₂O/(L/s)) | 3.34 (2.35–4.99) | 1.54 (1.37–2.62) | 1.35 (1.27–2.3) |
| Inspiratory knee time constant (ms) | 67.6 (57.2–83.5) | 31.5 (30.2–34.7) | 43.8 (37.4–51.1) |

Tail values use windows whose expiratory tail reached 0.5 cmH₂O (29 recorded). In the other windows, Paw returned to PEEP within 0.2 s.

Circuit limb resistance fitted on all windows (whole-breath RMSE): 1 0.405, 1.5 0.453, 2 0.485, 2.5 0.543, 3 0.590, 3.5 0.633. Best 1; CV stability: 1 cmH₂O/(L/s) (5/5 folds); AnaSim uses 1 cmH₂O/(L/s).

## Breath shape (RMSE, cmH₂O)

Airway sensor time constant fitted on all windows (transition RMSE): 10 ms 0.91, 15 ms 0.82, 20 ms 0.68, 25 ms 0.62, 30 ms 0.73, 40 ms 0.82. Best 25 ms; CV stability: 25 ms (3/5 folds), 20 ms (2/5 folds); AnaSim uses 20 ms.

| Segment (fivefold out-of-fold, n=60) | Single compartment (20 ms lag) | With tissue viscoelasticity (out-of-fold lag) |
|---|---|---|
| onset | 0.50 | 0.52 |
| ramp | 0.40 | 0.26 |
| end_flow | 0.55 | 0.52 |
| exp_fall | 0.76 | 0.69 |
| exp_tail | 0.29 | 0.28 |
| whole | 0.43 | 0.39 |

Tissue viscoelasticity lowered whole-breath RMSE in 47 of 60 out-of-fold windows.

## Pressure-control rise

10-90% Paw rise of 40 recorded pressure-control breaths: 0.245 (0.213–0.275) s. AnaSim through the airway sensor: 0.15 s ramp 0.136 s, 0.2 s ramp 0.170 s, 0.25 s ramp 0.207 s, 0.3 s ramp 0.244 s, 0.35 s ramp 0.283 s. AnaSim uses a 0.28 s ramp.

## Capnogram shape

Features come from the CO₂ track alone. Each capnograph parameter was fitted in turn on all windows to the one feature that it sets (median absolute error): ANALYZER_TAU 0.08: 0.154, 0.09: 0.120, 0.1: 0.087, 0.11: 0.054, 0.12: 0.022, 0.13: 0.028, 0.14: 0.053, 0.15: 0.081, 0.16: 0.111 (best 0.12); PHASE_II_VOLUME 0.05: 0.087, 0.075: 0.079, 0.1: 0.074, 0.125: 0.068, 0.15: 0.081, 0.175: 0.083, 0.2: 0.077, 0.25: 0.082 (best 0.125); PHASE_III_SLOPE 5: 2.067, 10: 1.638, 15: 1.249, 20: 0.980, 25: 0.759, 30: 0.679 (best 30). CV stability (5 folds): ANALYZER_TAU: 0.12 (5/5 folds); PHASE_II_VOLUME: 0.125 (4/5 folds), 0.2 (1/5 folds); PHASE_III_SLOPE: 30 (5/5 folds). AnaSim uses ANALYZER_TAU 0.12 s, PHASE_II_VOLUME 0.1 L, and PHASE_III_SLOPE 15 mmHg/L. The out-of-fold check below uses each fold's training-fitted values and AnaSim's PBW-based series dead space (2.2 mL/kg PBW, unfitted).

| Feature (fivefold out-of-fold, n=60) | Measured | Predicted | Paired difference |
|---|---|---|---|
| Fall 90-10% (s) | 0.424 (0.409–0.458) | 0.404 (0.403–0.404) | -0.0203 (-0.0541–-0.00528) |
| Rise 10-90% (s) | 0.581 (0.509–0.692) | 0.628 (0.573–0.729) | 0.046 (-0.0267–0.152) |
| Share of breath above 50% | 0.587 (0.569–0.604) | 0.605 (0.589–0.621) | 0.0181 (0.00155–0.0326) |
| Phase III slope (% of plateau/s) | 3.57 (2.66–4.83) | 3.29 (2.52–3.98) | -0.268 (-1.22–0.442) |

## Compliance by patient

Plateau compliance TV/(Pplat - PEEP) before incision in 2547 supine cases from numeric tracks: PEEP 0-2 32.5 (27.9–37.7), PEEP 4-6 46.6 (39.9–54.1) mL/cmH₂O.

log C = a + b log(PBW/60) + c (BMI - 23) + d PEEP over all cases (bootstrap 95% CI): b = 0.73 (0.68 to 0.78), c = -0.0217 (-0.0242 to -0.0192) per kg/m², d = 0.065 (0.062 to 0.069) per cmH₂O. C at PBW 60 kg, BMI 23, PEEP 5: 46.8 mL/cmH₂O. Age adds -0.0010 per year.

Fivefold out-of-fold cases at PEEP 4-6 (n = 986), mean absolute error in mL/cmH₂O: constant 8.54, body-size fit 7.37, AnaSim 7.31 (median bias -0.76). AnaSim's default patient: static 54.8, plateau 48.8 mL/cmH₂O.

| Compliance subgroup (PEEP 4-6) | n | Measured (mL/cmH₂O) | AnaSim MAE | AnaSim median bias |
|---|---:|---|---:|---:|
| Legacy core (open supine, age ≤ 70, BMI ≤ 32) | 371 | 45.2 (39.4–52.8) | 7.24 | +0.00 |
| BMI under 30 | 935 | 47.3 (40.5–54.5) | 7.48 | -0.84 |
| BMI 30 and over | 51 | 36.2 (31.9–40.8) | 4.21 | +0.08 |
| PFT Normal | 804 | 46.6 (40–54.2) | 7.00 | -1.21 |
| PFT Obstructive | 130 | 47.9 (42.3–56.6) | 8.40 | +0.16 |

### Settled `LungAeration` compliance and driving pressure across PEEP

Each supine case is settled for 5 min at its recorded pre-incision PEEP and tidal volume through `LungAeration` and `RespiratoryMechanics` (unfitted against PEEP 0-2).

| Subgroup | n | Measured C (mL/cmH₂O) | Predicted C (mL/cmH₂O) | C MAE | C bias | Measured ΔP (cmH₂O) | Predicted ΔP (cmH₂O) | ΔP bias |
|---|---:|---|---|---:|---:|---|---|---:|
| PEEP 0-2 cmH₂O (all) | 1501 | 32.5 (27.9–37.7) | 32.8 (29.5–35.7) | 4.02 | -0.05 | 11.2 (10.2–13.3) | 11.5 (10.6–12.5) | +0.04 |
| PEEP 4-6 cmH₂O (all) | 986 | 46.6 (39.9–54.1) | 46.1 (41.7–49.9) | 7.24 | -0.85 | 10.2 (8.16–11.2) | 10.1 (9.25–11.2) | +0.20 |
| PEEP 0-2, BMI >= 30 | 65 | 25.4 (21.9–29.4) | 25.8 (23.7–28.5) | 3.28 | +1.30 | 15.3 (13.3–16.3) | 14.4 (13.3–16) | -0.67 |
| PEEP 4-6, BMI >= 30 | 51 | 36.2 (31.9–40.8) | 35.4 (33.5–38.7) | 4.16 | -0.08 | 13.3 (11.7–15.3) | 13.9 (11.9–15.2) | -0.01 |
| PEEP 4-6, PFT Normal | 804 | 46.6 (40–54.2) | 45.3 (40.8–49.5) | 6.96 | -1.32 | 10.2 (8.16–11.2) | 10.3 (9.33–11.3) | +0.33 |
| PEEP 4-6, PFT Obstructive | 130 | 47.9 (42.3–56.6) | 48.7 (46–51.8) | 8.13 | +0.09 | 9.18 (8.16–11.2) | 9.67 (8.65–10.6) | +0.09 |

## Airway resistance by patient (VCV waveform cohort)

Measured inspiratory resistance from the waveform end-of-flow drop versus `Patient.airway_resistance()`.

| Resistance subgroup | n | Measured R (cmH₂O/(L/s)) | Predicted R (cmH₂O/(L/s)) | MAE | Median bias |
|---|---:|---|---|---:|---:|
| All VCV windows | 60 | 9.27 (8.23–10.7) | 9.96 (9.96–10.3) | 2.38 | +0.84 |
| BMI under 30 | 56 | 9.32 (8.23–10.7) | 9.96 (9.96–10.3) | 2.31 | +0.84 |
| BMI 30 and over | 4 | 9.07 (8.6–11.8) | 10.1 (9.96–10.4) | 3.41 | +0.89 |
| PFT Normal | 47 | 9.37 (8.29–10.8) | 9.96 (9.96–10.3) | 2.20 | +0.85 |
| PFT Obstructive | 10 | 8.58 (7.52–10.2) | 9.96 (9.96–9.96) | 3.04 | +1.38 |

## End-tidal O₂

| | Measured | Predicted |
|---|---|---|
| FiO₂ (%) | 36 (35–39) | 36.5 (35.5–39.5) |
| FiO₂ - EtO₂ (%) | 5.5 (5–6) | 6.14 (5.48–6.75) |

Paired difference, predicted minus measured: 0.523 (0.00122–1.14); mean absolute 0.90 percentage points (the Primus reports whole percent).

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
