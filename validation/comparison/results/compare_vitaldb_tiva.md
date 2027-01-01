# Head-to-head VitalDB TIVA hemodynamic comparison: AnaSim vs PAS 2.0 vs AReS

Generated 2027-01-01. Identical propofol and remifentanil pump delivery across 945 of 1664 eligible VitalDB TIVA cases. Because PAS 2.0 and AReS omit ventilation and fluid inputs, AnaSim uses simplified ventilation, fluid, and blood-loss inputs and models with an intubation response use a fixed 4-min intubation time (explaining differences from full VitalDB replays in `vitaldb_tiva.md`). Results separate VitalDB-calibrated and volunteer-parameter tiers; external comparisons are in `compare_mover.md`, `compare_dose_i.md`, and `compare_bis.md`.

## Propofol to incision (stopping-rule MAP error, predicted minus measured)

| Tier | Model | MAP error (mmHg, 95% CI) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | No-vasoactive HR err (bpm) |
|---|---|---|---|---|---|---|---|
| VitalDB-calibrated | AnaSim (calibrated) | -1.4 (-2.1 to -0.8) | 11.2 (10.8 to 11.6) | 13.3 (12.9 to 13.7) | -0.4 (-1.3 to 0.6) | 11.0 (10.5 to 11.5) | 0.4 (-0.4 to 1.2) |
| VitalDB-calibrated | PAS 2.0 (VitalDB) | 3.5 (2.8 to 4.2) | 12.8 (12.4 to 13.3) | 15.0 (14.6 to 15.5) | -5.9 (-6.5 to -4.5) | 12.2 (11.7 to 12.9) | 0.8 (-0.1 to 1.6) |
| Volunteer parameters | AnaSim (Su) | -17.3 (-18.0 to -16.6) | 18.5 (17.9 to 19.2) | 20.9 (20.2 to 21.7) | 24.0 (22.0 to 25.6) | 24.5 (22.8 to 26.2) | 12.3 (11.4 to 13.2) |
| Volunteer parameters | PAS 2.0 (Su) | -9.2 (-10.0 to -8.4) | 14.2 (13.7 to 14.8) | 16.6 (16.0 to 17.2) | 9.9 (8.4 to 11.5) | 14.7 (13.7 to 15.7) | 0.1 (-0.8 to 1.0) |
| Volunteer parameters | AReS (as released, t_s=5 s) | -7.4 (-8.3 to -6.6) | 13.8 (13.3 to 14.3) | 16.1 (15.5 to 16.6) | 7.2 (5.8 to 8.2) | 14.3 (13.3 to 15.0) | -3.2 (-4.0 to -2.4) |
| Volunteer parameters | AReS (anchored-base, exact 1 s) | -6.5 (-7.3 to -5.8) | 12.9 (12.5 to 13.4) | 15.2 (14.6 to 15.7) | 5.4 (4.1 to 6.9) | 12.9 (12.2 to 13.6) | 3.8 (3.0 to 4.8) |

## Median fall in MAP from pre-induction (all readings without stopping)

| Model | 1-2 min | 2-5 min | Lowest in 10 min | 10 min before incision |
|---|---:|---:|---:|---:|
| **Measured (VitalDB)** | -16% | -21% | -32% | -29% |
| AnaSim (calibrated) | -15% | -24% | -26% | -27% |
| PAS 2.0 (VitalDB) | -12% | -22% | -25% | -21% |
| AnaSim (Su) | -33% | -44% | -46% | -41% |
| PAS 2.0 (Su) | -17% | -30% | -41% | -43% |
| AReS (as released, t_s=5 s) | -14% | -26% | -38% | -42% |
| AReS (anchored-base, exact 1 s) | -16% | -28% | -37% | -38% |

## Open supine surgical maintenance without vasoactive drugs

| Tier | Model | n | Surgery MAP err (mmHg) | Surgery HR err (bpm) | Measured / Predicted surgical rise (mmHg) |
|---|---|---:|---|---|---|
| VitalDB-calibrated | AnaSim (calibrated) | 167 | -3.3 (-5.1 to -1.2) | -0.2 (-2.2 to 1.8) | +9.3 / +8.1 |
| VitalDB-calibrated | PAS 2.0 (VitalDB) | 167 | 3.2 (1.2 to 5.5) | 4.6 (2.8 to 6.4) | +9.3 / +7.8 |
| Volunteer parameters | AnaSim (Su) | 167 | -17.9 (-20.0 to -15.4) | 14.0 (11.6 to 16.6) | +9.3 / +5.5 |
| Volunteer parameters | PAS 2.0 (Su) | 167 | -28.8 (-30.7 to -26.7) | 13.0 (10.9 to 15.2) | +9.3 / -2.2 |
| Volunteer parameters | AReS (as released, t_s=5 s) | 167 | -25.4 (-27.3 to -23.1) | 5.5 (3.5 to 7.6) | +9.3 / +2.7 |
| Volunteer parameters | AReS (anchored-base, exact 1 s) | 167 | -18.2 (-20.2 to -15.9) | 21.4 (19.4 to 23.8) | +9.3 / +3.8 |

Source: https://doi.org/10.1038/s41597-022-01411-5
