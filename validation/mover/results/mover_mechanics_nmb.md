# MOVER external evaluation: respiratory mechanics (PIP) and neuromuscular block (TOF)

Generated 2027-01-01. External evaluation with fixed AnaSim parameters. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

## 1. Intraoperative peak inspiratory pressure (PIP Observed, cmH₂O)

Unique-MRN ASA 1-4 adult general anesthesia cases of at least 40 min, excluding CPB, OLV, LMA, COPD, and spontaneous or pressure-support ventilation (`Spont`/`PSP`). Each case is driven by mid-case median measured `Exhaled TV (ml)` (or `SET TV`), `Set Resp Rate` (or `Expired Min Volume / VT`), and `Set PEEP` under AnaSim VCV, or PCV-VG when the recorded mode is pressure-targeted, at I:E 1:2. Cohorts: open supine (n=600) and laparoscopic or robotic (n=400), modeled with CO2 pneumoperitoneum at 14 mmHg IAP. Measured laparoscopic minus open-supine PIP shift: **+5.6 cmH₂O** vs predicted **+6.7 cmH₂O**.

### Open supine across BMI strata

| Subgroup | n | Measured PIP med (mean) | Predicted PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |
|---|---:|---:|---:|---|---|---:|
| All open supine | 600 | 18.0 (19.0) | 20.0 (20.5) | 1.6 (1.3 to 1.8) | 3.1 (2.9 to 3.3) | 0.59 |
| All open supine (PCV-VG when mode missing) | 600 | 18.0 (19.0) | 17.6 (18.2) | -0.8 (-1.1 to -0.5) | 2.8 (2.6 to 3.0) | 0.53 |
| Recorded vent mode present | 161 | 18.0 (18.6) | 19.4 (19.8) | 1.3 (0.7 to 1.9) | 3.0 (2.6 to 3.4) | 0.53 |
| Recorded vent mode missing (assumed VCV) | 439 | 18.0 (19.1) | 20.3 (20.8) | 1.7 (1.3 to 2.0) | 3.2 (3.0 to 3.4) | 0.61 |
| Recorded vent mode missing (assumed PCV-VG) | 439 | 18.0 (19.1) | 17.1 (17.5) | -1.6 (-1.9 to -1.3) | 2.7 (2.4 to 3.0) | 0.60 |
| BMI under 25 | 218 | 16.0 (17.1) | 18.0 (18.3) | 1.2 (0.8 to 1.5) | 2.7 (2.4 to 2.9) | 0.44 |
| BMI 25-29.9 | 224 | 18.0 (18.9) | 20.3 (20.4) | 1.5 (1.0 to 2.0) | 3.3 (2.9 to 3.6) | 0.40 |
| BMI 30-34.9 | 91 | 20.0 (20.5) | 22.3 (22.5) | 2.0 (1.1 to 2.8) | 3.5 (3.0 to 4.1) | 0.38 |
| BMI 35-39.9 | 42 | 21.0 (21.6) | 24.3 (24.7) | 3.0 (2.2 to 4.1) | 3.6 (3.0 to 4.4) | 0.65 |
| BMI 40 and over | 25 | 26.0 (26.0) | 27.0 (27.6) | 1.6 (-0.1 to 3.2) | 3.8 (2.6 to 5.0) | 0.29 |

### Laparoscopic or robotic (14 mmHg CO2 pneumoperitoneum)

| Subgroup | n | Measured PIP med (mean) | Predicted PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |
|---|---:|---:|---:|---|---|---:|
| All laparoscopic (14 mmHg pneumoperitoneum) | 400 | 24.0 (24.6) | 26.6 (27.3) | 2.7 (2.2 to 3.1) | 4.4 (4.1 to 4.7) | 0.54 |
| All laparoscopic (PCV-VG when mode missing) | 400 | 24.0 (24.6) | 23.1 (24.0) | -0.6 (-1.0 to -0.1) | 3.8 (3.5 to 4.1) | 0.49 |
| All laparoscopic (open baseline, no pneumoperitoneum) | 400 | 24.0 (24.6) | 21.4 (22.1) | -2.5 (-2.9 to -2.1) | 4.0 (3.7 to 4.3) | 0.53 |
| Recorded vent mode present | 104 | 24.0 (24.4) | 25.9 (26.3) | 2.0 (1.0 to 2.8) | 4.2 (3.6 to 4.8) | 0.53 |
| Position: Supine | 164 | 23.0 (23.7) | 26.4 (27.4) | 3.7 (3.0 to 4.4) | 4.7 (4.2 to 5.2) | 0.62 |
| Position: Trendelenburg | 93 | 26.0 (26.1) | 27.2 (27.0) | 0.9 (0.1 to 1.8) | 3.6 (3.1 to 4.2) | 0.55 |
| Position: Reverse Trendelenburg | 47 | 24.0 (24.5) | 28.4 (29.0) | 4.4 (3.3 to 5.5) | 5.0 (4.1 to 5.8) | 0.61 |
| Position: Other position | 65 | 24.0 (24.8) | 26.1 (26.4) | 1.7 (0.5 to 2.8) | 4.5 (3.6 to 5.2) | 0.48 |
| Position: Uncharted | 31 | 24.0 (24.5) | 25.3 (26.6) | 2.1 (0.4 to 3.7) | 4.4 (3.6 to 5.2) | 0.58 |
| BMI under 25 | 108 | 21.0 (21.7) | 24.3 (24.2) | 2.6 (1.9 to 3.3) | 4.0 (3.5 to 4.4) | 0.45 |
| BMI 25-29.9 | 151 | 23.0 (23.8) | 25.9 (26.1) | 2.3 (1.7 to 3.0) | 4.3 (3.8 to 4.7) | 0.35 |
| BMI 30-34.9 | 67 | 26.0 (27.0) | 28.7 (28.8) | 1.8 (0.5 to 3.1) | 5.0 (4.3 to 5.7) | 0.13 |
| BMI 35-39.9 | 39 | 27.0 (27.7) | 31.9 (31.8) | 4.1 (2.8 to 5.4) | 4.7 (3.6 to 5.7) | 0.50 |
| BMI 40 and over | 35 | 28.0 (28.8) | 33.4 (33.6) | 4.8 (3.5 to 6.2) | 5.3 (4.2 to 6.5) | 0.42 |

## 2. Intraoperative neuromuscular block and reversal (`TOF (x / 4)`)

Unique-MRN non-CPB adult general anesthesia cases given rocuronium as the sole neuromuscular blocker, with at least 3 valid `TOF (x / 4)` rows: n=1000 cases, 5659 observations, median initial rocuronium 0.71 mg/kg, sugammadex n=434, neostigmine n=454. Patient-clustered overall train-of-four (TOF) count: measured 2.18 vs predicted 1.99, bias -0.19 (-0.26 to -0.13), MAE 0.88 (0.85 to 0.92), exact match 54.3%, within 1 twitch 74.6%.

### Sugammadex reversal (patient-clustered)

| Window relative to dose | Cases (obs) | Measured mean (TOF 4/4 %) | Predicted mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |
|---|---:|---|---|---|---|
| -15 to 0 min (pre-reversal) | 207 (225) | 2.22 (35.4%) | 2.29 (41.8%) | 0.07 (-0.14 to 0.29) | 1.23 (1.06 to 1.40) |
| 0 to +5 min | 68 (68) | 3.91 (95.6%) | 4.00 (100.0%) | 0.09 (0.00 to 0.21) | 0.09 (0.00 to 0.21) |
| +5 to +15 min | 171 (178) | 3.97 (98.8%) | 4.00 (100.0%) | 0.03 (0.00 to 0.07) | 0.03 (0.00 to 0.07) |
| +15 to +30 min | 77 (77) | 3.97 (98.7%) | 4.00 (100.0%) | 0.03 (0.00 to 0.08) | 0.03 (0.00 to 0.08) |

### Neostigmine reversal (patient-clustered)

| Window relative to dose | Cases (obs) | Measured mean (TOF 4/4 %) | Predicted mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |
|---|---:|---|---|---|---|
| -15 to 0 min (pre-reversal) | 258 (273) | 3.50 (72.2%) | 3.18 (64.7%) | -0.31 (-0.48 to -0.14) | 0.87 (0.75 to 1.00) |
| 0 to +5 min | 52 (52) | 4.00 (100.0%) | 3.87 (92.3%) | -0.13 (-0.31 to -0.02) | 0.13 (0.02 to 0.31) |
| +5 to +15 min | 130 (136) | 4.00 (100.0%) | 3.98 (98.5%) | -0.02 (-0.06 to 0.00) | 0.02 (0.00 to 0.06) |
| +15 to +30 min | 88 (93) | 3.97 (98.3%) | 3.98 (97.7%) | 0.01 (-0.05 to 0.07) | 0.06 (0.01 to 0.11) |

### Spontaneous recovery after a single rocuronium bolus (before any reversal)

| Time post-bolus | Cases (obs) | Measured mean (TOF 0 / 4 %) | Predicted mean (TOF 0 / 4 %) | Bias (95% CI) |
|---|---:|---|---|---|
| 0-15 min | 273 (299) | 0.17 (91% / 2%) | 0.04 (99% / 1%) | -0.14 (-0.23 to -0.05) |
| 15-30 min | 218 (224) | 0.53 (71% / 4%) | 0.02 (98% / 0%) | -0.51 (-0.64 to -0.40) |
| 30-45 min | 317 (327) | 1.10 (54% / 15%) | 0.48 (59% / 0%) | -0.62 (-0.76 to -0.48) |
| 45-60 min | 213 (218) | 1.69 (32% / 25%) | 1.40 (24% / 8%) | -0.29 (-0.50 to -0.07) |
| 60-90 min | 285 (335) | 2.02 (27% / 34%) | 2.22 (15% / 31%) | 0.20 (0.01 to 0.39) |
| 90-120 min | 132 (148) | 2.61 (16% / 49%) | 3.14 (3% / 61%) | 0.54 (0.28 to 0.78) |

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
