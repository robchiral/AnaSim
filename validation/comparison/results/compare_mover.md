# External head-to-head comparison on MOVER (UCI Health)

Generated 2026-12-27. External evaluation for AnaSim, PAS 2.0, and AReS with identical demographics, pre-induction MAP and HR, and MAR propofol and remifentanil delivery (20-s bolus pulses without midazolam or fentanyl, censored at first vasoactive drug and under the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule). Errors are predicted minus measured with 1,000-resample patient bootstrap 95% CIs.

## 1. MOVER TIVA induction (propofol + remifentanil, n=49)

| Model | Stopping-rule MAP err (mmHg) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | 1-2 min | 2-5 min | 5-10 min | HR err (bpm) |
|---|---|---|---|---|---|---|---|---|---|
| AnaSim (calibrated) | -2.2 (-8.3 to 3.5) | 19.4 (15.6 to 23.0) | 20.7 (16.8 to 24.6) | 4.1 (-2.1 to 12.5) | 21.7 (10.8 to 25.6) | +10.7 | +1.5 | -13.3 | -3.5 (-6.7 to -0.4) |
| PAS 2.0 (VitalDB) | 8.7 (3.1 to 14.2) | 19.5 (15.7 to 23.5) | 20.8 (16.8 to 24.9) | -5.2 (-10.0 to 1.1) | 15.6 (10.6 to 19.1) | +13.8 | +8.4 | +5.5 | -4.0 (-7.2 to -0.9) |
| AnaSim (Su) | -15.7 (-22.0 to -9.7) | 23.7 (19.3 to 28.1) | 25.4 (20.9 to 29.9) | 22.1 (15.0 to 30.6) | 24.3 (21.5 to 33.6) | +1.5 | -14.6 | -24.4 | 7.3 (4.0 to 10.4) |
| PAS 2.0 (Su) | -11.5 (-17.5 to -5.3) | 21.4 (17.7 to 25.5) | 23.3 (19.3 to 27.5) | 17.8 (8.9 to 27.6) | 21.7 (17.8 to 34.0) | +11.6 | -5.1 | -27.6 | -4.8 (-8.0 to -1.7) |
| AReS (as released, t_s=5 s) | -8.2 (-13.9 to -2.1) | 20.5 (16.8 to 24.1) | 21.9 (18.1 to 26.1) | 10.5 (3.5 to 18.8) | 18.8 (14.7 to 29.2) | +11.5 | -2.2 | -24.6 | -5.9 (-9.2 to -2.9) |
| AReS (anchored-base, exact 1 s) | -6.2 (-12.1 to -0.3) | 19.9 (16.2 to 23.8) | 21.3 (17.4 to 25.5) | 12.2 (-1.5 to 20.0) | 20.0 (13.9 to 29.1) | +12.0 | -0.3 | -20.1 | -0.9 (-4.1 to 2.1) |

### Subgroup without preoperative midazolam (propofol and remifentanil only, n=20)

| Model | Stopping-rule MAP err (mmHg) | MAE (mmHg) | 2-5 min (mmHg) | 5-10 min (mmHg) | HR err (bpm) |
|---|---|---|---|---|---|
| AnaSim (calibrated) | -1.6 (-10.8 to 8.3) | 21.0 (15.5 to 26.6) | +1.7 | -12.2 | -4.3 (-9.3 to 0.3) |
| PAS 2.0 (VitalDB) | 7.5 (-2.5 to 18.4) | 22.6 (15.9 to 30.3) | +7.3 | +3.0 | -4.6 (-9.4 to -0.4) |
| AnaSim (Su) | -18.0 (-29.0 to -7.2) | 27.5 (20.7 to 34.6) | -17.6 | -25.5 | 7.3 (2.1 to 12.1) |
| PAS 2.0 (Su) | -12.2 (-22.6 to -1.3) | 26.1 (20.1 to 32.7) | -3.5 | -29.3 | -5.1 (-10.1 to -0.6) |
| AReS (as released, t_s=5 s) | -10.5 (-19.9 to -0.2) | 23.9 (18.2 to 30.1) | -3.2 | -27.0 | -6.5 (-11.5 to -2.2) |
| AReS (anchored-base, exact 1 s) | -8.0 (-19.1 to 2.9) | 25.6 (19.6 to 32.0) | -0.2 | -23.1 | -1.7 (-6.8 to 2.9) |

## 2. MOVER isolated norepinephrine infusion starts (1-min arterial catheter, n=22, median 3.0 µg/min)

AnaSim starts settled at maintenance end-tidal sevoflurane; PAS 2.0 and AReS omit inhaled anesthetics and run from an unanesthetized baseline. Measured median response: Peak dMAP (+1 to +4 min) **+5.5 mmHg**, Late dMAP (+6 to +8 min) **+4.2 mmHg**, Peak dHR (+1 to +5 min nadir) **+0.0 bpm**.

| Model | Peak dMAP pred (mmHg) | Peak dMAP err (95% CI) | Peak MAE (mmHg) | Late dMAP pred (mmHg) | Late dMAP err (95% CI) | Peak dHR pred (bpm) |
|---|---:|---|---|---:|---|---:|
| AnaSim (Li PK + mechanistic alpha/beta) | +8.9 | 3.1 (-0.8 to 7.1) | 7.9 (5.4 to 10.5) | +10.1 | 6.1 (-0.4 to 12.7) | +0.1 |
| PAS 2.0 (Beloeil PK/PD) | +2.3 | -3.0 (-6.6 to 0.7) | 7.4 (5.3 to 9.7) | +3.9 | 0.4 (-5.7 to 6.0) | -0.3 |
| PAS 2.0 (Li PK + Beloeil PD) | +3.6 | -2.3 (-5.8 to 1.5) | 7.1 (5.0 to 9.5) | +4.2 | -0.3 (-6.2 to 5.2) | -0.5 |
| AReS (Joachim, as released, t_s=5 s) | +42.5 | 40.3 (34.1 to 46.8) | 40.3 (34.1 to 46.8) | +51.8 | 50.6 (42.4 to 57.9) | -3.9 |
| AReS (Joachim, anchored-base exact 1 s) | +26.8 | 21.1 (15.7 to 26.3) | 21.9 (17.2 to 26.6) | +28.5 | 24.2 (15.9 to 32.8) | +0.0 |

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
