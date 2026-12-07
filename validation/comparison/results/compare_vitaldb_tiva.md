# Head-to-head VitalDB TIVA hemodynamic comparison: AnaSim vs PAS 2.0 vs AReS

Generated 2026-12-07.

## Methods & Calibration Provenance

Replays identical recorded propofol and remifentanil pump delivery across all eligible unique-subject
VitalDB TIVA cases (n=511 of 1664 domain candidates) with recorded pre-induction cuff MAP
and HR. Because **both AnaSim (default) and PAS 2.0 (`VitalDB`) were calibrated on VitalDB**, results are
grouped into a **VitalDB-calibrated development tier** and an **uncalibrated literature-only tier**
(including AnaSim with Su 2023 uncalibrated hemodynamic overrides). Pure out-of-sample external comparison
is evaluated separately on MOVER (`compare_mover.md`).

## Propofol to incision (stop-rule censored MAP error, model minus recorded)

| Tier | Model | MAP error (mmHg, 95% CI) | MAE (mmHg) | RMSE (mmHg) | MDPE (%) | MDAPE (%) | Untreated HR err (bpm) |
|---|---|---|---|---|---|---|---|
| VitalDB-calibrated | AnaSim (default, calibrated) | -1.8 (-2.6 to -1.1) | 10.9 (10.4 to 11.4) | 13.0 (12.5 to 13.6) | 1.3 (-0.4 to 2.1) | 11.1 (10.5 to 11.6) | 2.1 (0.9 to 3.3) |
| VitalDB-calibrated | PAS 2.0 (VitalDB + VitalDB dist) | 4.9 (3.9 to 5.9) | 12.8 (12.2 to 13.4) | 14.9 (14.3 to 15.6) | -6.8 (-8.0 to -5.8) | 12.2 (11.5 to 13.1) | 2.9 (1.7 to 4.1) |
| Literature-only | AnaSim (Su 2023 uncalibrated) | -14.9 (-15.9 to -13.9) | 16.6 (15.8 to 17.4) | 18.9 (18.0 to 19.8) | 19.5 (18.0 to 21.5) | 20.4 (18.7 to 22.6) | 15.0 (13.6 to 16.3) |
| Literature-only | PAS 2.0 (Su 2023) | -8.0 (-9.1 to -6.7) | 13.2 (12.5 to 13.8) | 15.3 (14.5 to 16.1) | 8.5 (6.2 to 10.5) | 14.4 (13.2 to 15.5) | 2.2 (0.9 to 3.4) |
| Literature-only | AReS (as shipped, t_s=5 s) | -5.9 (-6.9 to -4.9) | 12.9 (12.3 to 13.5) | 15.0 (14.3 to 15.7) | 5.9 (3.2 to 7.5) | 14.2 (13.0 to 14.9) | -1.1 (-2.4 to 0.1) |
| Literature-only | AReS (anchored-base, exact 1 s) | -5.0 (-6.0 to -3.9) | 11.9 (11.3 to 12.5) | 14.0 (13.3 to 14.7) | 3.8 (1.7 to 5.5) | 12.6 (11.6 to 13.4) | 6.3 (5.1 to 7.6) |

## Median fall in MAP from pre-induction (all readings without stopping)

| Model | 1-2 min | 2-5 min | Lowest in 10 min | 10 min before incision |
|---|---:|---:|---:|---:|
| **Recorded (VitalDB)** | -18% | -22% | -33% | -29% |
| AnaSim (default, calibrated) | -18% | -26% | -28% | -27% |
| PAS 2.0 (VitalDB + VitalDB dist) | -12% | -21% | -24% | -19% |
| AnaSim (Su 2023 uncalibrated) | -31% | -43% | -45% | -40% |
| PAS 2.0 (Su 2023) | -16% | -30% | -41% | -43% |
| AReS (as shipped, t_s=5 s) | -14% | -25% | -37% | -41% |
| AReS (anchored-base, exact 1 s) | -16% | -27% | -36% | -38% |

## Untreated open supine surgical maintenance

| Tier | Model | n | Surgery MAP err (mmHg) | Surgery HR err (bpm) | Recorded / Model surgical rise (mmHg) |
|---|---|---:|---|---|---|
| VitalDB-calibrated | AnaSim (default, calibrated) | 91 | -1.5 (-3.7 to 0.8) | 0.7 (-1.4 to 3.1) | +10.1 / +8.7 |
| VitalDB-calibrated | PAS 2.0 (VitalDB + VitalDB dist) | 91 | 5.2 (2.6 to 8.0) | 8.0 (6.0 to 10.3) | +10.1 / +7.4 |
| Literature-only | AnaSim (Su 2023 uncalibrated) | 91 | -15.8 (-18.4 to -12.9) | 18.3 (15.7 to 21.1) | +10.1 / +5.9 |
| Literature-only | PAS 2.0 (Su 2023) | 91 | -26.8 (-29.1 to -24.2) | 16.8 (14.1 to 19.7) | +10.1 / -2.0 |
| Literature-only | AReS (as shipped, t_s=5 s) | 91 | -23.6 (-25.9 to -21.0) | 8.0 (5.5 to 10.5) | +10.1 / +2.7 |
| Literature-only | AReS (anchored-base, exact 1 s) | 91 | -11.7 (-14.3 to -9.1) | 27.4 (24.8 to 30.5) | +10.1 / +8.3 |

Source: https://doi.org/10.1038/s41597-022-01411-5
