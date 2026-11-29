# Head-to-head BIS comparison: AnaSim vs PAS 2.0 vs AReS (VitalDB TIVA)

Generated 2026-11-28.

## Methods

Evaluates propofol-remifentanil BIS predictions across all eligible unique-subject VitalDB TIVA
recordings inside AnaSim's adult domain (SQI >= 90, exact recorded pump rates checked against
unwrapped cumulative volume within 5% or 0.5 mL). **None of the three simulators had its BIS
PK/PD parameters calibrated on VitalDB**, making this a clean out-of-sample benchmark across
all three platforms. Errors are predicted minus measured (BIS points); Varvel metrics use the
standard clinical convention PE = 100 * (measured - predicted) / predicted with patient-level
medians and 1,000-resample percentile bootstrap 95% CIs.

AReS is evaluated both **as shipped** (public `Simulator`, `t_s = 5 s`, Eleveld PK/PD) and in an
**exact 1 s diagnostic** mode that removes AReS's upstream `t = np.arange(0, t_s, 1)` 1-second-per-step
integration truncation (and uses Minto remifentanil PK to avoid AReS's Eleveld `V3` parenthesis bug).

Screened domain candidates: 1969. Retained: **n=218**.

## All-phase performance (n=218)

| Model | Bias (BIS) | MAE (BIS) | RMSE (BIS) | MDPE (%) | MDAPE (%) | Wobble (%) | Divergence (%/h) |
|---|---|---|---|---|---|---|---|
| AnaSim (Eleveld + 15 s filter) | -6.55 (-7.67 to -5.37) | 11.09 (10.43 to 11.74) | 13.11 (12.47 to 13.76) | 16.7 (11.6 to 21.2) | 21.8 (19.9 to 24.1) | 12.7 (11.9 to 13.4) | -11.7 (-15.2 to -8.2) |
| PAS 2.0 (Eleveld PK/PD) | -6.52 (-7.64 to -5.35) | 11.06 (10.40 to 11.72) | 13.08 (12.43 to 13.73) | 16.6 (11.7 to 21.1) | 21.9 (19.9 to 24.0) | 12.7 (11.9 to 13.4) | -11.6 (-14.9 to -8.1) |
| PAS 2.0 (Eleveld PK + Bouillon BIS) | 5.42 (4.43 to 6.44) | 10.41 (9.90 to 10.91) | 12.08 (11.56 to 12.58) | -12.6 (-16.0 to -10.7) | 17.8 (16.3 to 19.2) | 9.5 (8.9 to 10.0) | -0.6 (-1.9 to 0.8) |
| AReS (as shipped, t_s=5 s, Surface) | -19.24 (-20.26 to -18.19) | 19.57 (18.60 to 20.55) | 21.13 (20.19 to 22.06) | 76.0 (68.4 to 84.8) | 76.0 (68.4 to 84.8) | 21.2 (20.3 to 22.9) | -17.8 (-22.7 to -12.2) |
| AReS (as shipped, t_s=5 s, No interaction) | -5.10 (-6.27 to -3.96) | 10.38 (9.77 to 11.00) | 12.29 (11.71 to 12.89) | 14.0 (9.3 to 18.0) | 20.4 (18.5 to 22.1) | 11.5 (10.9 to 12.2) | -5.7 (-7.2 to -3.2) |
| AReS (exact 1 s diag, Surface) | -23.38 (-24.50 to -22.27) | 23.63 (22.58 to 24.69) | 25.25 (24.27 to 26.24) | 109.4 (97.2 to 128.2) | 109.4 (97.2 to 128.2) | 31.7 (29.0 to 34.1) | -54.9 (-65.8 to -47.7) |
| AReS (exact 1 s diag, No interaction) | -6.60 (-7.73 to -5.41) | 11.05 (10.39 to 11.69) | 13.04 (12.40 to 13.69) | 16.6 (11.4 to 20.7) | 21.7 (19.8 to 23.7) | 12.7 (12.1 to 13.5) | -12.0 (-15.5 to -8.7) |
| Constant BIS = 40 comparator | -5.77 (-6.54 to -4.97) | 9.68 (9.18 to 10.17) | 12.52 (12.02 to 13.01) | 6.9 (5.0 to 9.7) | 16.3 (14.9 to 19.3) | 13.1 (12.0 to 13.8) | -3.9 (-6.0 to -1.8) |

## Phase breakdown (MAE and Bias in BIS points)

| Model | Induction Bias / MAE | Maintenance Bias / MAE | Emergence Bias / MAE |
|---|---|---|---|
| AnaSim (Eleveld + 15 s filter) | -9.75 / 15.99 (n=201) | -5.71 / 9.72 (n=213) | -5.75 / 11.71 (n=124) |
| PAS 2.0 (Eleveld PK/PD) | -9.87 / 15.93 (n=201) | -5.67 / 9.69 (n=213) | -5.71 / 11.69 (n=124) |
| PAS 2.0 (Eleveld PK + Bouillon BIS) | -3.77 / 10.70 (n=201) | +6.65 / 9.89 (n=213) | +7.27 / 11.40 (n=124) |
| AReS (as shipped, t_s=5 s, Surface) | -22.92 / 23.76 (n=201) | -18.93 / 19.01 (n=213) | -17.53 / 18.80 (n=124) |
| AReS (as shipped, t_s=5 s, No interaction) | -4.35 / 13.58 (n=201) | -4.76 / 9.32 (n=213) | -7.40 / 12.40 (n=124) |
| AReS (exact 1 s diag, Surface) | -33.34 / 33.39 (n=201) | -22.50 / 22.54 (n=213) | -17.54 / 19.07 (n=124) |
| AReS (exact 1 s diag, No interaction) | -12.34 / 16.05 (n=201) | -5.59 / 9.67 (n=213) | -4.90 / 11.41 (n=124) |
| Constant BIS = 40 comparator | -15.00 / 16.41 (n=201) | -2.20 / 7.10 (n=213) | -20.75 / 21.29 (n=124) |

## Paired all-phase MAE difference vs AnaSim (competitor minus AnaSim; >0 favors AnaSim)

| Comparator | Paired MAE diff (BIS, 95% CI) | AnaSim lower MAE (n / N) |
|---|---|---|
| PAS 2.0 (Eleveld PK/PD) | -0.03 (-0.03 to -0.02) | 45 / 218 (20.6%) |
| PAS 2.0 (Eleveld PK + Bouillon BIS) | -0.68 (-1.61 to 0.29) | 111 / 218 (50.9%) |
| AReS (as shipped, t_s=5 s, Surface) | 8.48 (7.85 to 9.08) | 203 / 218 (93.1%) |
| AReS (as shipped, t_s=5 s, No interaction) | -0.71 (-0.84 to -0.58) | 44 / 218 (20.2%) |
| AReS (exact 1 s diag, Surface) | 12.54 (11.82 to 13.21) | 207 / 218 (95.0%) |
| AReS (exact 1 s diag, No interaction) | -0.04 (-0.08 to -0.01) | 95 / 218 (43.6%) |
| Constant BIS = 40 comparator | -1.41 (-2.04 to -0.81) | 79 / 218 (36.2%) |

## Age stratification (all-phase Bias / MAE in BIS points)

| Subgroup | n | AnaSim | PAS (Eleveld) | PAS (Bouillon) | AReS (shipped, Surface) | AReS (exact 1 s, Surface) |
|---|---:|---|---|---|---|---|
| Age < 45 | 36 | +0.8 / 9.5 | +0.8 / 9.5 | +7.2 / 10.8 | -16.2 / 16.9 | -16.5 / 17.5 |
| Age 45-59 | 69 | -5.5 / 9.7 | -5.5 / 9.6 | +5.3 / 10.0 | -18.7 / 19.0 | -22.3 / 22.5 |
| Age 60-69 | 71 | -10.0 / 13.0 | -10.0 / 12.9 | +3.4 / 10.2 | -21.6 / 21.7 | -26.6 / 26.7 |
| Age >= 70 | 42 | -8.6 / 11.7 | -8.6 / 11.6 | +7.5 / 11.1 | -18.8 / 19.1 | -25.6 / 25.6 |

Source: https://doi.org/10.1038/s41597-022-01411-5
