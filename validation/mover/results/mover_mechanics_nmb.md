# MOVER external validation: respiratory mechanics (PIP) and neuromuscular block (TOF)

Generated 2026-11-30. Frozen AnaSim parameters (no refitting on MOVER).

## 1. Intraoperative peak inspiratory pressure (PIP Observed, cmH2O)

Unique-MRN non-CPB/non-OLV/non-LMA/non-COPD adult General Anesthesia cases driven by mid-case
median recorded `Exhaled TV (ml)` / `SET TV`, `Set Resp Rate`, and `Set PEEP` under AnaSim
volume-controlled ventilation (I:E 1:2): open supine (n=600) and
laparoscopic/robotic (n=400, modeled with CO2 pneumoperitoneum at
IAP 14 mmHg). Recorded laparoscopic minus open-supine PIP shift:
**+5.6 cmH2O** vs modeled **+6.7 cmH2O**.

### Open supine across BMI strata

| Subgroup | n | Recorded PIP med (mean) | Model PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |
|---|---:|---:|---:|---|---|---:|
| All open supine | 600 | 18.0 (19.0) | 20.4 (21.0) | 2.1 (1.8 to 2.4) | 3.5 (3.3 to 3.7) | 0.59 |
| BMI under 25 | 220 | 16.0 (17.0) | 18.3 (18.5) | 1.4 (1.0 to 1.8) | 2.8 (2.6 to 3.1) | 0.50 |
| BMI 25-29.9 | 221 | 18.0 (19.1) | 20.8 (20.9) | 1.8 (1.2 to 2.3) | 3.5 (3.2 to 3.9) | 0.37 |
| BMI 30-34.9 | 92 | 20.0 (20.2) | 22.6 (22.9) | 2.6 (1.8 to 3.4) | 3.7 (3.2 to 4.2) | 0.42 |
| BMI 35-39.9 | 43 | 22.0 (21.8) | 25.5 (26.0) | 4.2 (3.2 to 5.2) | 4.7 (3.9 to 5.5) | 0.62 |
| BMI 40 and over | 24 | 25.0 (25.1) | 29.0 (30.0) | 5.0 (3.4 to 6.5) | 5.5 (4.3 to 6.8) | 0.45 |

### Laparoscopic / robotic (with 14 mmHg CO2 pneumoperitoneum)

| Subgroup | n | Recorded PIP med (mean) | Model PIP med (mean) | Bias (95% CI) | MAE (95% CI) | r |
|---|---:|---:|---:|---|---|---:|
| All laparoscopic (with pneumo 14 mmHg) | 400 | 24.0 (24.5) | 26.6 (27.7) | 3.2 (2.8 to 3.7) | 4.8 (4.5 to 5.2) | 0.53 |
| All laparoscopic (open baseline, no pneumo) | 400 | 24.0 (24.5) | 21.6 (22.7) | -1.9 (-2.3 to -1.4) | 3.9 (3.6 to 4.2) | 0.52 |
| BMI under 25 | 108 | 21.0 (21.6) | 24.1 (24.1) | 2.5 (1.8 to 3.3) | 4.0 (3.5 to 4.5) | 0.42 |
| BMI 25-29.9 | 150 | 23.0 (23.8) | 25.7 (26.0) | 2.2 (1.5 to 2.9) | 4.2 (3.8 to 4.6) | 0.32 |
| BMI 30-34.9 | 67 | 26.0 (27.0) | 28.9 (29.4) | 2.4 (1.1 to 3.8) | 5.0 (4.4 to 5.8) | 0.17 |
| BMI 35-39.9 | 40 | 27.0 (27.3) | 33.0 (33.4) | 6.1 (4.9 to 7.4) | 6.4 (5.3 to 7.5) | 0.53 |
| BMI 40 and over | 35 | 28.0 (28.8) | 36.9 (36.6) | 7.7 (6.3 to 9.0) | 7.9 (6.6 to 9.2) | 0.42 |

## 2. Intraoperative neuromuscular block and reversal (`TOF (x / 4)`)

Unique-MRN non-CPB pure-rocuronium adult GA cases with >=3 valid `TOF (x / 4)` rows
(n=1000 cases, 5964 observations; median initial rocuronium
0.71 mg/kg; sugammadex n=434,
neostigmine n=444). Patient-clustered overall TOF count:
recorded 2.23 vs AnaSim 2.00 (bias -0.23 (-0.29 to -0.17),
MAE 0.96 (0.92 to 1.00), exact 52.4%, within 1 twitch 71.8%).

### Sugammadex reversal (patient-clustered)

| Window relative to dose | Cases (obs) | Rec mean (TOF 4/4 %) | Model mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |
|---|---:|---|---|---|---|
| -15 to 0 min (pre-reversal) | 206 (223) | 2.22 (34.6%) | 2.42 (46.4%) | 0.20 (-0.03 to 0.42) | 1.29 (1.14 to 1.44) |
| 0 to +5 min | 68 (68) | 3.88 (95.6%) | 4.00 (100.0%) | 0.12 (0.00 to 0.26) | 0.12 (0.00 to 0.26) |
| +5 to +15 min | 172 (180) | 3.94 (97.7%) | 4.00 (100.0%) | 0.06 (0.02 to 0.13) | 0.06 (0.02 to 0.13) |
| +15 to +30 min | 74 (74) | 3.97 (98.6%) | 4.00 (100.0%) | 0.03 (0.00 to 0.08) | 0.03 (0.00 to 0.08) |

### Neostigmine reversal (patient-clustered)

| Window relative to dose | Cases (obs) | Rec mean (TOF 4/4 %) | Model mean (TOF 4/4 %) | Bias (95% CI) | MAE (95% CI) |
|---|---:|---|---|---|---|
| -15 to 0 min (pre-reversal) | 245 (262) | 3.50 (72.8%) | 3.24 (66.9%) | -0.25 (-0.40 to -0.09) | 0.87 (0.73 to 0.99) |
| 0 to +5 min | 48 (48) | 4.00 (100.0%) | 3.92 (95.8%) | -0.08 (-0.21 to 0.00) | 0.08 (0.00 to 0.21) |
| +5 to +15 min | 119 (122) | 4.00 (100.0%) | 4.00 (100.0%) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| +15 to +30 min | 81 (86) | 3.96 (98.1%) | 3.98 (98.8%) | 0.01 (-0.06 to 0.09) | 0.06 (0.00 to 0.15) |

### Spontaneous recovery after single rocuronium bolus (before any reversal)

| Time post-bolus | Cases (obs) | Rec mean (TOF 0 / 4 %) | AnaSim + sevo (TOF 0 / 4 %) | AnaSim no-sevo sens. | Bias + sevo (95% CI) |
|---|---:|---|---|---|---|
| 0-15 min | 260 (284) | 0.15 (92% / 1%) | 0.05 (98% / 1%) | 0.07 (97% / 1%) | -0.10 (-0.19 to -0.03) |
| 15-30 min | 214 (220) | 0.54 (71% / 4%) | 0.01 (99% / 0%) | 0.08 (92% / 0%) | -0.53 (-0.65 to -0.40) |
| 30-45 min | 304 (313) | 1.12 (55% / 17%) | 0.39 (67% / 1%) | 1.27 (34% / 8%) | -0.73 (-0.88 to -0.56) |
| 45-60 min | 207 (211) | 1.63 (33% / 22%) | 1.24 (30% / 7%) | 2.82 (6% / 48%) | -0.39 (-0.60 to -0.20) |
| 60-90 min | 273 (320) | 2.04 (27% / 35%) | 2.26 (14% / 33%) | 3.44 (3% / 75%) | 0.21 (0.03 to 0.40) |
| 90-120 min | 130 (146) | 2.57 (16% / 48%) | 3.20 (2% / 63%) | 3.90 (0% / 93%) | 0.63 (0.39 to 0.89) |

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
