# MOVER external validation: intraoperative core temperature

Generated 2026-12-07. Frozen AnaSim parameters (no refitting on MOVER).

## Methods

Compares recorded `Temp` (converted from °F to °C) changes 30, 60, and 120 minutes after
probe equilibration (5 min after first reading >= 35.5 °C) across unique-MRN non-CPB
General Anesthesia cases against AnaSim's `ThermalModel`. Uses documented `Active warming device`
and `Fluid Warmer` status (`Extra` across all splits) plus `Temp Source` probe-site stratification
(Core: Esophageal, Nasal, Bladder, Core, Rectal; Peripheral: Temporal Artery, Axillary, Oral, Tympanic).

Screened long-case candidates: 1600. Retained with >= 60 min curve: 613 (verified core probe: 381; forced-air warming: 551; fluid warmer: 246).

## 60-minute post-equilibration core temperature change (°C)

| Subgroup | n | Recorded d60 (95% CI) | Matched-warming model d60 | Matched bias (95% CI) | Unwarmed / Forced-air d60 | Recorded d30 | Recorded d120 (n) |
|---|---:|---|---|---|---|---|---|
| All cases | 613 | -0.14 (-0.18 to -0.10) | -0.39 | -0.25 (-0.30 to -0.21) | -1.23 / -0.34 | -0.18 | +0.02 (389) |
| Core probe (all) | 381 | -0.13 (-0.18 to -0.08) | -0.36 | -0.23 (-0.29 to -0.18) | -1.24 / -0.35 | -0.20 | +0.00 (226) |
| Core probe + forced-air warming | 361 | -0.12 (-0.17 to -0.08) | -0.31 | -0.19 (-0.24 to -0.13) | -1.24 / -0.35 | -0.19 | +0.00 (214) |
| Core probe + no active warming | 20 | -0.32 (-0.52 to -0.07) | -1.28 | -0.96 (-1.23 to -0.72) | -1.28 / -0.40 | -0.33 | -0.07 (12) |
| Peripheral probe | 232 | -0.15 (-0.21 to -0.10) | -0.45 | -0.29 (-0.36 to -0.22) | -1.21 / -0.32 | -0.16 | +0.05 (163) |
| Forced-air warming (all) | 551 | -0.13 (-0.17 to -0.09) | -0.30 | -0.17 (-0.21 to -0.13) | -1.23 / -0.34 | -0.17 | +0.03 (346) |
| No active warming (all) | 62 | -0.23 (-0.35 to -0.10) | -1.24 | -1.01 (-1.15 to -0.89) | -1.25 / -0.37 | -0.26 | -0.04 (43) |
| Fluid warmer documented | 246 | -0.20 (-0.26 to -0.14) | -0.22 | -0.03 (-0.08 to 0.03) | -1.18 / -0.29 | -0.18 | -0.04 (178) |
| BMI under 22 | 73 | -0.25 (-0.38 to -0.12) | -0.63 | -0.38 (-0.52 to -0.26) | -1.59 / -0.58 | -0.28 | -0.11 (51) |
| BMI 22-26.9 | 238 | -0.20 (-0.26 to -0.14) | -0.54 | -0.34 (-0.42 to -0.28) | -1.39 / -0.48 | -0.22 | -0.04 (154) |
| BMI 27-31.9 | 166 | -0.07 (-0.13 to -0.00) | -0.33 | -0.25 (-0.33 to -0.18) | -1.15 / -0.29 | -0.13 | +0.12 (102) |
| BMI 32-39.9 | 107 | -0.07 (-0.17 to 0.01) | -0.14 | -0.07 (-0.17 to 0.03) | -0.90 / -0.07 | -0.13 | +0.09 (63) |
| BMI 40 and over | 29 | -0.04 (-0.22 to 0.16) | +0.10 | 0.14 (-0.11 to 0.37) | -0.66 / +0.14 | -0.09 | +0.16 (19) |
| Age under 50 | 247 | -0.07 (-0.13 to -0.01) | -0.43 | -0.36 (-0.44 to -0.29) | -1.27 / -0.38 | -0.16 | +0.21 (136) |
| Age 50-69 | 256 | -0.16 (-0.22 to -0.11) | -0.36 | -0.19 (-0.26 to -0.12) | -1.18 / -0.30 | -0.18 | -0.02 (180) |
| Age 70 and over | 110 | -0.25 (-0.33 to -0.15) | -0.39 | -0.15 (-0.25 to -0.04) | -1.25 / -0.35 | -0.24 | -0.22 (73) |
| Open | 423 | -0.17 (-0.21 to -0.13) | -0.42 | -0.25 (-0.30 to -0.19) | -1.24 / -0.35 | -0.21 | +0.04 (286) |
| Laparoscopic or robotic | 161 | -0.06 (-0.14 to 0.01) | -0.32 | -0.25 (-0.35 to -0.17) | -1.19 / -0.31 | -0.12 | -0.01 (91) |

Median equilibrated starting core temperature: 36.11 °C. Share within [unwarmed, forced-air warmed] ± 0.1 °C at 60 min: 39.6% (243/613).

## Exclusions

- insufficient valid temperature readings: 182
- temperature span under 70 min: 22

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
