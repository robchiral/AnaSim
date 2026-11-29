# External out-of-sample head-to-head comparison on MOVER (UCI Health)

Generated 2026-11-28.

## Methods

Strict out-of-sample comparison on UCI Health EPIC recordings (**neither AnaSim, PAS 2.0, nor AReS
was trained or calibrated on MOVER**). All simulators receive identical patient demographics,
recorded pre-induction MAP and HR, and exact MAR propofol/remifentanil/norepinephrine delivery.
Errors are model minus recorded with 1,000-resample patient bootstrap 95% CIs.

## 1. MOVER TIVA Induction (propofol + remifentanil, n=37)

| Model | Stop-rule MAP err (mmHg) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | 1-2 min | 2-5 min | 5-10 min | HR err (bpm) |
|---|---|---|---|---|---|---|---|---|---|
| AnaSim (default, VitalDB-cal) | -9.3 (-15.5 to -3.6) | 19.4 (15.7 to 23.6) | 21.7 (17.6 to 26.4) | 14.4 (4.7 to 21.6) | 20.7 (13.6 to 28.4) | -3.5 | -3.1 | -18.2 | -1.8 (-5.6 to 2.0) |
| PAS 2.0 (VitalDB + VitalDB dist) | 6.8 (0.8 to 12.7) | 18.3 (14.1 to 23.0) | 20.0 (15.8 to 24.7) | -4.9 (-8.7 to 1.9) | 13.5 (10.2 to 15.6) | +3.1 | +8.4 | +4.9 | -3.5 (-7.3 to 0.3) |
| AnaSim (Su 2023 uncalibrated) | -21.2 (-28.1 to -14.6) | 26.1 (21.0 to 31.2) | 28.5 (23.0 to 33.9) | 32.9 (17.2 to 45.6) | 32.9 (21.1 to 45.6) | -16.2 | -16.8 | -29.5 | 8.2 (4.3 to 12.2) |
| PAS 2.0 (Su 2023) | -15.3 (-21.2 to -9.4) | 22.3 (18.1 to 27.2) | 24.9 (20.4 to 29.9) | 23.2 (10.5 to 33.9) | 26.2 (16.7 to 37.1) | -3.0 | -8.6 | -26.5 | -3.8 (-7.6 to 0.1) |
| AReS (as shipped, t_s=5 s) | -12.9 (-19.3 to -7.0) | 21.2 (17.2 to 26.0) | 23.4 (18.9 to 28.7) | 14.6 (10.2 to 28.7) | 18.8 (14.9 to 31.5) | -4.3 | -5.8 | -23.4 | -5.5 (-9.3 to -1.9) |
| AReS (anchored-base, exact 1 s) | -9.7 (-15.9 to -3.6) | 20.5 (16.4 to 24.8) | 22.6 (18.3 to 27.1) | 17.0 (1.9 to 22.7) | 21.5 (15.3 to 29.1) | -1.7 | -2.3 | -20.3 | -0.1 (-3.8 to 3.6) |

### Subgroup without pre-op midazolam (pure propofol + remifentanil, n=16)

| Model | Stop-rule MAP err (mmHg) | MAE (mmHg) | 2-5 min (mmHg) | 5-10 min (mmHg) | HR err (bpm) |
|---|---|---|---|---|---|
| AnaSim (default, VitalDB-cal) | -4.8 (-13.9 to 5.0) | 20.3 (14.3 to 26.5) | +2.4 | -16.9 | -0.9 (-6.8 to 4.9) |
| PAS 2.0 (VitalDB + VitalDB dist) | 8.6 (-2.4 to 20.4) | 22.8 (14.7 to 33.1) | +10.8 | +3.7 | -2.9 (-9.0 to 2.5) |
| AnaSim (Su 2023 uncalibrated) | -18.7 (-29.7 to -7.3) | 27.0 (19.8 to 33.9) | -13.5 | -29.6 | 9.2 (3.4 to 15.3) |
| PAS 2.0 (Su 2023) | -12.5 (-22.8 to -1.1) | 25.1 (18.2 to 32.7) | -2.0 | -28.2 | -2.9 (-9.0 to 2.8) |
| AReS (as shipped, t_s=5 s) | -11.3 (-21.1 to -1.3) | 23.0 (16.6 to 30.8) | -1.3 | -26.3 | -4.6 (-10.8 to 0.5) |
| AReS (anchored-base, exact 1 s) | -7.2 (-18.2 to 4.3) | 24.3 (17.4 to 31.8) | +3.4 | -22.0 | 0.5 (-5.5 to 6.4) |

## 2. MOVER Isolated Norepinephrine Infusion Starts (1-min invasive A-line, n=22, median 3.0 mcg/min)

Recorded median response: Peak dMAP (+1 to +4 min) **+5.5 mmHg**, Late dMAP (+6 to +8 min) **+4.2 mmHg**, Peak dHR **+0.0 bpm**.

| Model | Peak dMAP mod (mmHg) | Peak dMAP err (95% CI) | Peak MAE (mmHg) | Late dMAP mod (mmHg) | Late dMAP err (95% CI) | Peak dHR mod (bpm) |
|---|---:|---|---|---:|---|---:|
| AnaSim (Li PK + mechanistic alpha/beta) | +10.9 | 5.2 (1.1 to 9.4) | 8.9 (6.3 to 11.8) | +12.6 | 8.2 (1.6 to 14.5) | -1.2 |
| PAS 2.0 (Beloeil PK/PD) | +2.3 | -3.0 (-6.6 to 0.7) | 7.4 (5.3 to 9.7) | +3.9 | 0.4 (-5.7 to 6.0) | -0.3 |
| PAS 2.0 (Li PK + Beloeil PD) | +3.6 | -2.3 (-5.8 to 1.5) | 7.1 (5.0 to 9.5) | +4.2 | -0.3 (-6.2 to 5.2) | -0.5 |
| AReS (Joachim, as shipped t_s=5 s) | +42.5 | 40.3 (34.1 to 46.8) | 40.3 (34.1 to 46.8) | +51.8 | 50.6 (42.4 to 57.9) | -3.9 |
| AReS (Joachim, anchored-base exact 1 s) | +26.8 | 21.1 (15.7 to 26.3) | 21.9 (17.2 to 26.6) | +28.5 | 24.2 (15.9 to 32.8) | +0.0 |

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
