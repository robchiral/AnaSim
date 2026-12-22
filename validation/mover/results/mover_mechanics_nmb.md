# MOVER external evaluation: respiratory mechanics (PIP) and neuromuscular block (TOF)

Generated 2026-12-18. External evaluation with fixed AnaSim parameters. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

## 1. Intraoperative peak inspiratory pressure (PIP Observed, cmH₂O)

Unique-MRN ASA 1-4 adult general anesthesia cases of at least 40 min, excluding CPB, OLV, LMA, COPD, and spontaneous or pressure-support ventilation (`Spont`/`PSP`). Each case is driven by mid-case median measured `Exhaled TV (ml)` (or `SET TV`), `Set Resp Rate` (or `Expired Min Volume / VT`), and `Set PEEP` under AnaSim VCV, or PCV-VG when the recorded mode is pressure-targeted, at I:E 1:2. Cohorts: open supine (n=600) and laparoscopic or robotic (n=400), modeled with CO2 pneumoperitoneum at 14 mmHg IAP. Measured laparoscopic minus open-supine PIP shift: **+5.6 cmH₂O** vs predicted **+6.5 cmH₂O**.

### Open supine across BMI strata

| Subgroup | n | Measured PIP med (mean) | Predicted PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |
|---|---:|---:|---:|---|---|---:|
| All open supine | 600 | 18.0 (19.0) | 20.3 (20.7) | 1.8 (1.5 to 2.1) | 3.3 (3.1 to 3.5) | 0.58 |
| BMI under 25 | 218 | 16.0 (17.1) | 18.2 (18.4) | 1.4 (1.0 to 1.8) | 2.8 (2.6 to 3.1) | 0.46 |
| BMI 25-29.9 | 225 | 18.0 (19.1) | 20.7 (20.7) | 1.6 (1.1 to 2.0) | 3.4 (3.1 to 3.8) | 0.38 |
| BMI 30-34.9 | 91 | 20.0 (20.3) | 22.5 (22.7) | 2.4 (1.7 to 3.1) | 3.6 (3.1 to 4.1) | 0.40 |
| BMI 35-39.9 | 43 | 22.0 (22.0) | 24.7 (25.0) | 3.1 (2.1 to 4.0) | 3.9 (3.2 to 4.5) | 0.61 |
| BMI 40 and over | 23 | 25.0 (25.3) | 26.9 (27.7) | 2.3 (0.4 to 4.1) | 3.9 (2.6 to 5.2) | 0.28 |

### Laparoscopic or robotic (14 mmHg CO2 pneumoperitoneum)

| Subgroup | n | Measured PIP med (mean) | Predicted PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |
|---|---:|---:|---:|---|---|---:|
| All laparoscopic (14 mmHg pneumoperitoneum) | 400 | 24.0 (24.5) | 26.6 (27.2) | 2.7 (2.3 to 3.1) | 4.4 (4.2 to 4.7) | 0.55 |
| All laparoscopic (open baseline, no pneumoperitoneum) | 400 | 24.0 (24.5) | 21.6 (22.2) | -2.3 (-2.7 to -1.9) | 3.9 (3.5 to 4.2) | 0.53 |
| BMI under 25 | 108 | 21.0 (21.6) | 24.0 (24.1) | 2.5 (1.8 to 3.3) | 4.0 (3.5 to 4.5) | 0.43 |
| BMI 25-29.9 | 150 | 23.0 (23.8) | 25.7 (25.9) | 2.1 (1.4 to 2.8) | 4.2 (3.8 to 4.6) | 0.31 |
| BMI 30-34.9 | 67 | 26.0 (27.0) | 28.6 (28.9) | 1.9 (0.7 to 3.2) | 4.7 (4.1 to 5.4) | 0.23 |
| BMI 35-39.9 | 40 | 27.0 (27.3) | 31.6 (31.8) | 4.5 (3.3 to 5.7) | 5.1 (4.2 to 6.1) | 0.53 |
| BMI 40 and over | 35 | 28.0 (28.8) | 33.7 (33.9) | 5.1 (3.7 to 6.5) | 5.6 (4.5 to 6.8) | 0.39 |

## 2. Intraoperative neuromuscular block and reversal (`TOF (x / 4)`)

Unique-MRN non-CPB adult general anesthesia cases given rocuronium as the sole neuromuscular blocker, with at least 3 valid `TOF (x / 4)` rows: n=1000 cases, 5964 observations, median initial rocuronium 0.71 mg/kg, sugammadex n=434, neostigmine n=444. Patient-clustered overall train-of-four (TOF) count: measured 2.23 vs predicted 2.00, bias -0.22 (-0.29 to -0.16), MAE 0.96 (0.92 to 1.00), exact match 51.9%, within 1 twitch 72.1%.

### Sugammadex reversal (patient-clustered)

| Window relative to dose | Cases (obs) | Measured mean (TOF 4/4 %) | Predicted mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |
|---|---:|---|---|---|---|
| -15 to 0 min (pre-reversal) | 206 (223) | 2.22 (34.6%) | 2.33 (44.2%) | 0.11 (-0.11 to 0.34) | 1.29 (1.13 to 1.44) |
| 0 to +5 min | 68 (68) | 3.88 (95.6%) | 4.00 (100.0%) | 0.12 (0.00 to 0.26) | 0.12 (0.00 to 0.26) |
| +5 to +15 min | 172 (180) | 3.94 (97.7%) | 4.00 (100.0%) | 0.06 (0.02 to 0.13) | 0.06 (0.02 to 0.13) |
| +15 to +30 min | 74 (74) | 3.97 (98.6%) | 4.00 (100.0%) | 0.03 (0.00 to 0.08) | 0.03 (0.00 to 0.08) |

### Neostigmine reversal (patient-clustered)

| Window relative to dose | Cases (obs) | Measured mean (TOF 4/4 %) | Predicted mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |
|---|---:|---|---|---|---|
| -15 to 0 min (pre-reversal) | 245 (262) | 3.50 (72.8%) | 3.21 (65.7%) | -0.29 (-0.44 to -0.13) | 0.88 (0.74 to 0.99) |
| 0 to +5 min | 48 (48) | 4.00 (100.0%) | 3.92 (95.8%) | -0.08 (-0.21 to 0.00) | 0.08 (0.00 to 0.21) |
| +5 to +15 min | 119 (122) | 4.00 (100.0%) | 3.98 (99.2%) | -0.02 (-0.05 to 0.00) | 0.02 (0.00 to 0.05) |
| +15 to +30 min | 81 (86) | 3.96 (98.1%) | 3.98 (97.5%) | 0.01 (-0.05 to 0.08) | 0.06 (0.01 to 0.12) |

### Spontaneous recovery after a single rocuronium bolus (before any reversal)

| Time post-bolus | Cases (obs) | Measured mean (TOF 0 / 4 %) | AnaSim + sevo (TOF 0 / 4 %) | AnaSim no-sevo sensitivity | Bias + sevo (95% CI) |
|---|---:|---|---|---|---|
| 0-15 min | 260 (284) | 0.15 (92% / 1%) | 0.07 (97% / 1%) | 0.07 (97% / 1%) | -0.09 (-0.18 to -0.01) |
| 15-30 min | 214 (220) | 0.54 (71% / 4%) | 0.02 (98% / 0%) | 0.08 (92% / 0%) | -0.52 (-0.64 to -0.39) |
| 30-45 min | 304 (313) | 1.12 (55% / 17%) | 0.50 (60% / 1%) | 1.27 (34% / 8%) | -0.62 (-0.76 to -0.46) |
| 45-60 min | 207 (211) | 1.63 (33% / 22%) | 1.36 (25% / 7%) | 2.82 (6% / 48%) | -0.27 (-0.47 to -0.06) |
| 60-90 min | 273 (320) | 2.04 (27% / 35%) | 2.29 (14% / 34%) | 3.44 (3% / 75%) | 0.25 (0.06 to 0.44) |
| 90-120 min | 130 (146) | 2.57 (16% / 48%) | 3.22 (2% / 64%) | 3.90 (0% / 93%) | 0.65 (0.41 to 0.92) |

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
