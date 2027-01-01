# Head-to-head BIS comparison: AnaSim vs PAS 2.0 vs AReS (VitalDB TIVA)

Generated 2027-01-01. Uncalibrated BIS PK/PD comparison across eligible VitalDB TIVA cases with SQI >= 90 and pump rate within 5% or 0.5 mL of unwrapped volume; screened 1966, retained **n=308**. Errors are predicted minus measured BIS, and Varvel `PE = 100 * (measured - predicted) / predicted` uses 1,000-resample patient bootstrap 95% CIs. AReS is shown as released at `t_s = 5 s` and in exact 1-s diagnostic mode with Eleveld remifentanil PK; see README.

## All-phase performance (n=308)

| Model | Bias (BIS) | MAE (BIS) | RMSE (BIS) | MDPE (%) | MDAPE (%) | Wobble (%) | Divergence (%/h) |
|---|---|---|---|---|---|---|---|
| AnaSim (Eleveld + 2 s filter) | -6.71 (-7.67 to -5.79) | 11.05 (10.53 to 11.63) | 12.98 (12.45 to 13.54) | 18.0 (14.3 to 21.4) | 22.6 (20.9 to 24.3) | 12.8 (12.3 to 13.4) | -6.2 (-8.3 to -4.7) |
| PAS 2.0 (Eleveld PK/PD) | -6.68 (-7.64 to -5.77) | 11.03 (10.51 to 11.60) | 12.95 (12.42 to 13.51) | 17.9 (14.1 to 21.2) | 22.4 (20.8 to 24.1) | 12.7 (12.2 to 13.4) | -6.2 (-8.3 to -4.7) |
| PAS 2.0 (Eleveld PK + Bouillon BIS) | 5.04 (4.21 to 5.84) | 9.96 (9.56 to 10.39) | 11.63 (11.23 to 12.04) | -11.8 (-13.1 to -10.0) | 16.6 (15.7 to 18.1) | 9.3 (8.9 to 9.7) | -0.7 (-1.4 to -0.1) |
| AReS (as released, t_s=5 s, Surface) | -19.52 (-20.33 to -18.73) | 19.82 (19.08 to 20.58) | 21.33 (20.62 to 22.05) | 83.4 (76.6 to 90.0) | 83.4 (76.6 to 90.0) | 22.5 (21.2 to 23.9) | -9.8 (-14.3 to -6.2) |
| AReS (as released, t_s=5 s, No interaction) | -5.38 (-6.36 to -4.43) | 10.40 (9.91 to 10.93) | 12.23 (11.75 to 12.77) | 14.9 (11.0 to 18.2) | 20.7 (19.2 to 22.1) | 11.8 (11.2 to 12.4) | -3.0 (-4.5 to -2.1) |
| AReS (exact 1 s diag, Surface) | -20.45 (-21.27 to -19.66) | 20.79 (20.04 to 21.55) | 22.46 (21.76 to 23.18) | 90.8 (83.1 to 98.6) | 90.8 (83.1 to 98.6) | 26.7 (24.8 to 28.2) | -29.5 (-35.1 to -23.8) |
| AReS (exact 1 s diag, No interaction) | -6.74 (-7.70 to -5.82) | 11.02 (10.51 to 11.59) | 12.94 (12.41 to 13.49) | 17.5 (13.7 to 21.3) | 22.1 (20.4 to 24.0) | 12.7 (12.2 to 13.4) | -6.6 (-8.7 to -5.4) |
| Constant BIS = 40 comparator | -4.88 (-5.52 to -4.30) | 8.94 (8.55 to 9.35) | 11.71 (11.32 to 12.15) | 5.2 (4.0 to 7.0) | 14.7 (13.5 to 15.7) | 12.0 (11.2 to 12.5) | -1.1 (-2.9 to 0.0) |

## Phase breakdown (MAE and Bias in BIS points)

| Model | Induction Bias / MAE | Maintenance Bias / MAE | Emergence Bias / MAE |
|---|---|---|---|
| AnaSim (Eleveld + 2 s filter) | -10.41 / 15.69 (n=283) | -5.90 / 9.89 (n=303) | -6.91 / 12.43 (n=176) |
| PAS 2.0 (Eleveld PK/PD) | -10.53 / 15.64 (n=283) | -5.86 / 9.87 (n=303) | -6.87 / 12.41 (n=176) |
| PAS 2.0 (Eleveld PK + Bouillon BIS) | -4.60 / 10.47 (n=283) | +6.09 / 9.53 (n=303) | +5.90 / 10.68 (n=176) |
| AReS (as released, t_s=5 s, Surface) | -23.43 / 24.05 (n=283) | -19.25 / 19.34 (n=303) | -18.39 / 19.79 (n=176) |
| AReS (as released, t_s=5 s, No interaction) | -4.92 / 13.13 (n=283) | -4.99 / 9.50 (n=303) | -8.44 / 13.14 (n=176) |
| AReS (exact 1 s diag, Surface) | -30.02 / 30.16 (n=283) | -19.81 / 19.90 (n=303) | -15.16 / 17.31 (n=176) |
| AReS (exact 1 s diag, No interaction) | -12.94 / 16.06 (n=283) | -5.80 / 9.86 (n=303) | -6.14 / 12.09 (n=176) |
| Constant BIS = 40 comparator | -15.39 / 16.62 (n=283) | -1.87 / 6.74 (n=303) | -21.80 / 22.25 (n=176) |

## Paired all-phase MAE difference vs AnaSim (competitor minus AnaSim; >0 favors AnaSim)

| Comparator | Paired MAE diff (BIS, 95% CI) | AnaSim lower MAE (n / N) |
|---|---|---|
| PAS 2.0 (Eleveld PK/PD) | -0.03 (-0.03 to -0.02) | 64 / 308 (20.8%) |
| PAS 2.0 (Eleveld PK + Bouillon BIS) | -1.10 (-1.87 to -0.33) | 147 / 308 (47.7%) |
| AReS (as released, t_s=5 s, Surface) | 8.77 (8.24 to 9.29) | 289 / 308 (93.8%) |
| AReS (as released, t_s=5 s, No interaction) | -0.66 (-0.75 to -0.56) | 59 / 308 (19.2%) |
| AReS (exact 1 s diag, Surface) | 9.73 (9.22 to 10.27) | 293 / 308 (95.1%) |
| AReS (exact 1 s diag, No interaction) | -0.03 (-0.06 to -0.01) | 141 / 308 (45.8%) |
| Constant BIS = 40 comparator | -2.12 (-2.67 to -1.58) | 97 / 308 (31.5%) |

## Age stratification (all-phase Bias / MAE in BIS points)

| Subgroup | n | AnaSim | PAS 2.0 (Eleveld) | PAS 2.0 (Bouillon) | AReS (as released, Surface) | AReS (exact 1 s, Surface) |
|---|---:|---|---|---|---|---|
| Age < 45 | 62 | -0.3 / 9.5 | -0.3 / 9.5 | +6.2 / 10.4 | -17.0 / 17.6 | -17.9 / 18.6 |
| Age 45-59 | 92 | -5.4 / 9.5 | -5.3 / 9.5 | +5.5 / 9.9 | -18.7 / 18.9 | -19.7 / 19.9 |
| Age 60-69 | 95 | -9.8 / 12.5 | -9.8 / 12.4 | +3.6 / 9.9 | -21.3 / 21.5 | -22.3 / 22.5 |
| Age >= 70 | 59 | -10.4 / 12.8 | -10.4 / 12.7 | +5.5 / 9.7 | -20.7 / 20.9 | -21.4 / 21.6 |

Source: https://doi.org/10.1038/s41597-022-01411-5
