# External out-of-sample head-to-head comparison on MOVER (UCI Health)

Generated 2026-11-30.

## Methods

Strict out-of-sample comparison on UCI Health EPIC recordings (**neither AnaSim, PAS 2.0, nor AReS
was trained or calibrated on MOVER**). All simulators receive identical patient demographics,
recorded pre-induction MAP and HR, and exact MAR propofol/remifentanil/norepinephrine delivery.
Errors are model minus recorded with 1,000-resample patient bootstrap 95% CIs.

## 1. MOVER TIVA Induction (propofol + remifentanil, n=48)

| Model | Stop-rule MAP err (mmHg) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | 1-2 min | 2-5 min | 5-10 min | HR err (bpm) |
|---|---|---|---|---|---|---|---|---|---|
| AnaSim (default, VitalDB-cal) | -5.5 (-12.2 to 0.9) | 19.7 (16.1 to 23.8) | 21.2 (17.5 to 25.5) | 8.9 (2.4 to 15.1) | 17.9 (13.6 to 26.8) | +5.4 | +1.2 | -14.5 | -1.4 (-4.6 to 1.8) |
| PAS 2.0 (VitalDB + VitalDB dist) | 8.0 (2.1 to 13.8) | 19.0 (15.3 to 23.2) | 20.3 (16.5 to 24.5) | -5.0 (-9.7 to 1.9) | 15.1 (10.6 to 19.9) | +9.8 | +8.4 | +7.6 | -3.7 (-6.9 to -0.7) |
| AnaSim (Su 2023 uncalibrated) | -17.9 (-25.0 to -11.4) | 25.0 (20.9 to 29.8) | 26.7 (22.4 to 31.7) | 23.7 (16.7 to 36.4) | 28.2 (21.3 to 37.3) | -1.2 | -13.4 | -26.2 | 7.6 (4.3 to 10.8) |
| PAS 2.0 (Su 2023) | -12.6 (-18.7 to -6.7) | 21.1 (17.4 to 25.1) | 23.0 (19.0 to 27.2) | 18.1 (9.2 to 27.6) | 21.0 (17.3 to 33.9) | +7.7 | -5.1 | -23.9 | -4.5 (-7.8 to -1.4) |
| AReS (as shipped, t_s=5 s) | -9.1 (-15.1 to -3.3) | 20.1 (16.7 to 23.9) | 21.6 (17.7 to 25.7) | 12.0 (3.9 to 18.8) | 18.5 (14.6 to 28.7) | +7.9 | -2.2 | -19.5 | -5.7 (-9.0 to -2.9) |
| AReS (anchored-base, exact 1 s) | -7.1 (-13.1 to -1.3) | 19.5 (15.8 to 23.4) | 20.9 (17.1 to 25.1) | 12.3 (-0.8 to 20.0) | 19.1 (13.9 to 27.1) | +8.2 | -0.3 | -16.9 | -0.7 (-3.8 to 2.3) |

### Subgroup without pre-op midazolam (pure propofol + remifentanil, n=19)

| Model | Stop-rule MAP err (mmHg) | MAE (mmHg) | 2-5 min (mmHg) | 5-10 min (mmHg) | HR err (bpm) |
|---|---|---|---|---|---|
| AnaSim (default, VitalDB-cal) | -6.0 (-15.6 to 3.7) | 20.7 (14.8 to 26.5) | +1.6 | -17.2 | -1.9 (-6.9 to 2.8) |
| PAS 2.0 (VitalDB + VitalDB dist) | 5.7 (-4.0 to 16.8) | 21.6 (14.7 to 29.6) | +7.3 | +3.0 | -4.0 (-8.8 to 0.5) |
| AnaSim (Su 2023 uncalibrated) | -21.3 (-31.6 to -9.7) | 28.5 (20.8 to 36.1) | -16.0 | -30.1 | 7.9 (3.0 to 12.6) |
| PAS 2.0 (Su 2023) | -14.9 (-24.7 to -3.7) | 25.5 (19.0 to 32.7) | -3.5 | -29.1 | -4.4 (-9.2 to 0.3) |
| AReS (as shipped, t_s=5 s) | -13.0 (-22.3 to -2.8) | 23.3 (17.1 to 30.4) | -3.2 | -25.9 | -6.0 (-10.9 to -1.5) |
| AReS (anchored-base, exact 1 s) | -10.5 (-20.5 to 1.0) | 24.9 (18.2 to 31.7) | -0.2 | -22.9 | -1.1 (-6.1 to 3.6) |

## 2. MOVER Isolated Norepinephrine Infusion Starts (1-min invasive A-line, n=22, median 3.0 mcg/min)

Recorded median response: Peak dMAP (+1 to +4 min) **+5.5 mmHg**, Late dMAP (+6 to +8 min) **+4.2 mmHg**, Peak dHR **+0.0 bpm**.

| Model | Peak dMAP mod (mmHg) | Peak dMAP err (95% CI) | Peak MAE (mmHg) | Late dMAP mod (mmHg) | Late dMAP err (95% CI) | Peak dHR mod (bpm) |
|---|---:|---|---|---:|---|---:|
| AnaSim (Li PK + mechanistic alpha/beta) | +10.9 | 5.5 (1.5 to 9.5) | 9.1 (6.6 to 11.9) | +12.9 | 8.5 (1.8 to 14.9) | -1.1 |
| PAS 2.0 (Beloeil PK/PD) | +2.3 | -3.0 (-6.6 to 0.7) | 7.4 (5.3 to 9.7) | +3.9 | 0.4 (-5.7 to 6.0) | -0.3 |
| PAS 2.0 (Li PK + Beloeil PD) | +3.6 | -2.3 (-5.8 to 1.5) | 7.1 (5.0 to 9.5) | +4.2 | -0.3 (-6.2 to 5.2) | -0.5 |
| AReS (Joachim, as shipped t_s=5 s) | +42.5 | 40.3 (34.1 to 46.8) | 40.3 (34.1 to 46.8) | +51.8 | 50.6 (42.4 to 57.9) | -3.9 |
| AReS (Joachim, anchored-base exact 1 s) | +26.8 | 21.1 (15.7 to 26.3) | 21.9 (17.2 to 26.6) | +28.5 | 24.2 (15.9 to 32.8) | +0.0 |

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
