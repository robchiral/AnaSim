# MOVER external evaluation: sevoflurane uptake and washout

Generated 2027-01-01. External `VolatilePK` evaluation with fixed AnaSim parameters across BMI-stratified non-CPB, non-OLV, non-LMA, non-COPD ASA 1-3 cases without isoflurane, desflurane, or N₂O. Uses linearly interpolated 1-min `SEV In` vs `SEV ET`, recorded ventilation in 140/140 cases (median VT 502 mL and RR 12.7/min), and a fixed cardiac index of 2.6 L/min/m². Errors are predicted minus measured in vol% with 500-resample patient bootstrap 95% CIs.

Screened candidates: 1000. Retained: 140.

## End-tidal sevoflurane error (vol%)

| Subgroup | n | Measured / Predicted EtSevo (vol%) | Maintenance bias (95% CI) | Maintenance MAE (95% CI) | Uptake 0-15m bias | Washout bias |
|---|---:|---|---|---|---|---|
| All patients | 140 | 1.80 / 1.75 | 0.01 (0.00 to 0.02) | 0.07 (0.07 to 0.08) | -0.09 (-0.12 to -0.07) | -0.03 (-0.06 to 0.00) |
| BMI under 25 | 34 | 1.75 / 1.74 | 0.02 (-0.00 to 0.04) | 0.07 (0.06 to 0.08) | -0.08 (-0.13 to -0.05) | -0.03 (-0.08 to 0.03) |
| BMI 25-29.9 | 35 | 1.80 / 1.72 | 0.01 (-0.01 to 0.03) | 0.07 (0.06 to 0.08) | -0.10 (-0.16 to -0.05) | -0.05 (-0.14 to 0.04) |
| BMI 30-34.9 | 40 | 1.70 / 1.73 | 0.01 (-0.01 to 0.03) | 0.06 (0.06 to 0.07) | -0.10 (-0.13 to -0.07) | -0.02 (-0.05 to 0.00) |
| BMI 35 and over | 31 | 1.80 / 1.80 | 0.01 (-0.02 to 0.03) | 0.08 (0.07 to 0.09) | -0.08 (-0.12 to -0.04) | -0.02 (-0.09 to 0.05) |
| Age under 45 | 44 | 1.90 / 1.95 | -0.00 (-0.02 to 0.02) | 0.07 (0.06 to 0.08) | -0.08 (-0.13 to -0.04) | -0.08 (-0.15 to -0.02) |
| Age 45-64 | 51 | 1.70 / 1.71 | 0.01 (-0.00 to 0.03) | 0.07 (0.07 to 0.08) | -0.11 (-0.15 to -0.07) | -0.05 (-0.08 to -0.01) |
| Age 65 and over | 45 | 1.50 / 1.58 | 0.03 (0.01 to 0.05) | 0.07 (0.06 to 0.09) | -0.09 (-0.12 to -0.06) | 0.05 (0.00 to 0.12) |
| Female | 71 | 1.80 / 1.77 | 0.01 (-0.00 to 0.03) | 0.07 (0.07 to 0.08) | -0.08 (-0.11 to -0.06) | -0.06 (-0.10 to -0.03) |
| Male | 69 | 1.70 / 1.72 | 0.01 (-0.00 to 0.03) | 0.07 (0.06 to 0.08) | -0.10 (-0.14 to -0.07) | 0.00 (-0.05 to 0.05) |

Exclusions: gas recording gap over 5 min: 447; insufficient sevoflurane administration: 4; isoflurane, desflurane, or nitrous oxide exposure: 206; less than 30 paired 1-min SEV In/ET samples: 103.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
