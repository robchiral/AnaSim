# External head-to-head comparison on MOVER (UCI Health)

Generated 2027-01-01. External evaluation for AnaSim, PAS 2.0, and AReS with identical demographics, pre-induction MAP and HR, and MAR propofol and remifentanil delivery (20-s bolus pulses without midazolam or fentanyl, censored at first vasoactive drug and under the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule). Errors are predicted minus measured with 1,000-resample patient bootstrap 95% CIs.

## MOVER TIVA induction (propofol + remifentanil, n=49)

| Model | Stopping-rule MAP err (mmHg) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | 1-2 min | 2-5 min | 5-10 min | HR err (bpm) |
|---|---|---|---|---|---|---|---|---|---|
| AnaSim (calibrated) | -0.2 (-6.2 to 5.7) | 19.1 (15.2 to 22.7) | 20.4 (16.4 to 24.2) | 2.1 (-3.4 to 8.8) | 18.6 (9.3 to 25.1) | +11.4 | +3.7 | -11.0 | -2.5 (-5.7 to 0.5) |
| PAS 2.0 (VitalDB) | 8.7 (3.1 to 14.2) | 19.5 (15.7 to 23.5) | 20.8 (16.8 to 24.9) | -5.2 (-10.0 to 1.1) | 15.6 (10.6 to 19.1) | +13.8 | +8.4 | +5.5 | -4.0 (-7.2 to -0.9) |
| AnaSim (Su) | -15.7 (-22.0 to -9.7) | 23.7 (19.3 to 28.1) | 25.4 (20.9 to 29.9) | 22.1 (15.0 to 30.5) | 24.3 (21.5 to 33.5) | +1.5 | -14.6 | -24.4 | 7.3 (4.0 to 10.4) |
| PAS 2.0 (Su) | -11.5 (-17.5 to -5.3) | 21.4 (17.7 to 25.5) | 23.3 (19.3 to 27.5) | 17.8 (8.9 to 27.6) | 21.7 (17.8 to 34.0) | +11.6 | -5.1 | -27.6 | -4.8 (-8.0 to -1.7) |
| AReS (as released, t_s=5 s) | -8.2 (-13.9 to -2.1) | 20.5 (16.8 to 24.1) | 21.9 (18.1 to 26.1) | 10.5 (3.5 to 18.8) | 18.8 (14.7 to 29.2) | +11.5 | -2.2 | -24.6 | -5.9 (-9.2 to -2.9) |
| AReS (anchored-base, exact 1 s) | -7.2 (-13.1 to -1.3) | 19.8 (15.9 to 23.8) | 21.3 (17.4 to 25.5) | 12.5 (-0.2 to 20.2) | 18.4 (13.5 to 27.2) | +12.0 | -1.5 | -21.2 | -1.9 (-5.1 to 1.2) |

### Subgroup without preoperative midazolam (propofol and remifentanil only, n=20)

| Model | Stopping-rule MAP err (mmHg) | MAE (mmHg) | 2-5 min (mmHg) | 5-10 min (mmHg) | HR err (bpm) |
|---|---|---|---|---|---|
| AnaSim (calibrated) | 0.4 (-8.9 to 10.2) | 20.7 (15.3 to 26.5) | +3.7 | -10.0 | -3.4 (-8.3 to 1.1) |
| PAS 2.0 (VitalDB) | 7.5 (-2.5 to 18.4) | 22.6 (15.9 to 30.3) | +7.3 | +3.0 | -4.6 (-9.4 to -0.4) |
| AnaSim (Su) | -18.0 (-29.0 to -7.2) | 27.5 (20.7 to 34.6) | -17.6 | -25.5 | 7.3 (2.1 to 12.1) |
| PAS 2.0 (Su) | -12.2 (-22.6 to -1.3) | 26.1 (20.1 to 32.7) | -3.5 | -29.3 | -5.1 (-10.1 to -0.6) |
| AReS (as released, t_s=5 s) | -10.5 (-19.9 to -0.2) | 23.9 (18.2 to 30.1) | -3.2 | -27.0 | -6.5 (-11.5 to -2.2) |
| AReS (anchored-base, exact 1 s) | -8.7 (-19.5 to 2.3) | 25.1 (18.9 to 31.6) | -1.0 | -23.8 | -2.4 (-7.6 to 2.2) |

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
