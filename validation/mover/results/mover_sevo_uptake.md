# MOVER external evaluation: sevoflurane uptake and washout

Generated 2026-12-18. External `VolatilePK` evaluation with fixed AnaSim parameters across BMI-stratified non-CPB, non-OLV, non-LMA ASA 1-3 cases without isoflurane, desflurane, or N₂O. Uses linearly interpolated 1-min `SEV In` vs `SEV ET`, recorded ventilation in 235/235 cases (median VT 507 mL and RR 13.7/min), and a fixed cardiac index of 2.6 L/min/m². Errors are predicted minus measured in vol% with 500-resample patient bootstrap 95% CIs.

Screened candidates: 1000. Retained: 235.

## End-tidal sevoflurane error (vol%)

| Subgroup | n | Measured / Predicted EtSevo (vol%) | Maintenance bias (95% CI) | Maintenance MAE (95% CI) | Uptake 0-15m bias | Washout bias |
|---|---:|---|---|---|---|---|
| All patients | 235 | 1.80 / 1.77 | 0.01 (0.01 to 0.02) | 0.07 (0.07 to 0.07) | -0.10 (-0.12 to -0.08) | -0.02 (-0.05 to 0.02) |
| BMI under 25 | 57 | 1.80 / 1.87 | 0.02 (0.01 to 0.04) | 0.07 (0.06 to 0.08) | -0.11 (-0.14 to -0.08) | -0.06 (-0.11 to -0.02) |
| BMI 25-29.9 | 53 | 1.70 / 1.71 | 0.02 (0.01 to 0.04) | 0.07 (0.06 to 0.08) | -0.11 (-0.15 to -0.07) | 0.04 (-0.03 to 0.12) |
| BMI 30-34.9 | 65 | 1.80 / 1.79 | 0.01 (-0.01 to 0.02) | 0.07 (0.06 to 0.08) | -0.09 (-0.12 to -0.05) | -0.03 (-0.12 to 0.05) |
| BMI 35 and over | 60 | 1.80 / 1.79 | 0.01 (-0.01 to 0.02) | 0.07 (0.07 to 0.08) | -0.11 (-0.17 to -0.06) | -0.04 (-0.07 to -0.00) |
| Age under 45 | 87 | 2.00 / 2.00 | -0.00 (-0.02 to 0.01) | 0.07 (0.07 to 0.08) | -0.09 (-0.12 to -0.06) | -0.06 (-0.09 to -0.03) |
| Age 45-64 | 84 | 1.70 / 1.76 | 0.03 (0.02 to 0.04) | 0.07 (0.06 to 0.07) | -0.09 (-0.14 to -0.06) | -0.02 (-0.05 to 0.02) |
| Age 65 and over | 64 | 1.50 / 1.52 | 0.02 (0.01 to 0.04) | 0.07 (0.06 to 0.08) | -0.13 (-0.17 to -0.10) | 0.08 (0.01 to 0.17) |
| Female | 130 | 1.80 / 1.77 | 0.02 (0.01 to 0.03) | 0.07 (0.07 to 0.08) | -0.07 (-0.09 to -0.05) | -0.05 (-0.08 to -0.02) |
| Male | 105 | 1.80 / 1.75 | 0.00 (-0.01 to 0.01) | 0.06 (0.06 to 0.07) | -0.14 (-0.17 to -0.11) | 0.04 (-0.01 to 0.10) |

Exclusions: gas recording gap over 5 min: 434; insufficient sevoflurane administration: 9; isoflurane, desflurane, or nitrous oxide exposure: 193; less than 30 paired 1-min SEV In/ET samples: 118.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
