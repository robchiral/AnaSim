# MOVER external evaluation: intraoperative core temperature

Generated 2026-12-27. External `ThermalModel` evaluation with fixed AnaSim parameters across non-CPB ASA 1-3 cases lasting at least 80 min. Compares predicted and measured 60-min temperature changes after equilibration, starting 5 min after the first reading >= 35.5 °C, alongside measured 30- and 120-min means. Stratified by documented warming and probe site: esophageal, nasal, bladder, core, or rectal vs any other charted site. Bias is predicted minus measured with 500-resample patient bootstrap 95% CIs.

Sampled long-case candidates: 1600 (capped at 800 valid tasks). Retained with >= 60 min curve: 613 (verified core probe: 381; forced-air warming: 551; fluid warmer: 246).

## 60-minute post-equilibration core temperature change (°C)

| Subgroup | n | Measured d60 (95% CI) | Matched-warming pred d60 | Matched bias (95% CI) | Unwarmed / Forced-air d60 | Measured d30 | Measured d120 (n) |
|---|---:|---|---|---|---|---|---|
| All cases | 613 | -0.14 (-0.18 to -0.10) | -0.46 | -0.32 (-0.36 to -0.27) | -1.25 / -0.41 | -0.18 | +0.02 (389) |
| Core probe (all) | 381 | -0.13 (-0.18 to -0.08) | -0.43 | -0.30 (-0.35 to -0.24) | -1.26 / -0.42 | -0.20 | +0.00 (226) |
| Core probe + forced-air warming | 361 | -0.12 (-0.17 to -0.08) | -0.38 | -0.26 (-0.31 to -0.20) | -1.26 / -0.42 | -0.19 | +0.00 (214) |
| Core probe + no active warming | 20 | -0.32 (-0.52 to -0.07) | -1.29 | -0.98 (-1.24 to -0.74) | -1.30 / -0.47 | -0.33 | -0.07 (12) |
| Peripheral probe | 232 | -0.15 (-0.21 to -0.10) | -0.50 | -0.35 (-0.42 to -0.27) | -1.22 / -0.38 | -0.16 | +0.05 (163) |
| Forced-air warming (all) | 551 | -0.13 (-0.17 to -0.09) | -0.36 | -0.23 (-0.27 to -0.19) | -1.24 / -0.40 | -0.17 | +0.03 (346) |
| No active warming (all) | 62 | -0.23 (-0.35 to -0.10) | -1.26 | -1.03 (-1.17 to -0.91) | -1.27 / -0.43 | -0.26 | -0.04 (43) |
| Fluid warmer documented | 246 | -0.20 (-0.26 to -0.14) | -0.29 | -0.09 (-0.15 to -0.03) | -1.20 / -0.36 | -0.18 | -0.04 (178) |
| BMI under 22 | 73 | -0.25 (-0.38 to -0.12) | -0.64 | -0.39 (-0.52 to -0.26) | -1.53 / -0.60 | -0.28 | -0.11 (51) |
| BMI 22-26.9 | 238 | -0.20 (-0.26 to -0.14) | -0.59 | -0.39 (-0.46 to -0.32) | -1.38 / -0.53 | -0.22 | -0.04 (154) |
| BMI 27-31.9 | 166 | -0.07 (-0.13 to -0.00) | -0.41 | -0.33 (-0.41 to -0.26) | -1.20 / -0.38 | -0.13 | +0.12 (102) |
| BMI 32-39.9 | 107 | -0.07 (-0.17 to 0.01) | -0.24 | -0.17 (-0.27 to -0.07) | -0.96 / -0.18 | -0.13 | +0.09 (63) |
| BMI 40 and over | 29 | -0.04 (-0.22 to 0.16) | +0.00 | 0.04 (-0.20 to 0.27) | -0.70 / +0.04 | -0.09 | +0.16 (19) |
| Age under 50 | 247 | -0.07 (-0.13 to -0.01) | -0.47 | -0.40 (-0.47 to -0.33) | -1.26 / -0.42 | -0.16 | +0.21 (136) |
| Age 50-69 | 256 | -0.16 (-0.22 to -0.11) | -0.42 | -0.25 (-0.32 to -0.19) | -1.19 / -0.36 | -0.18 | -0.02 (180) |
| Age 70 and over | 110 | -0.25 (-0.33 to -0.15) | -0.51 | -0.27 (-0.37 to -0.16) | -1.32 / -0.48 | -0.24 | -0.22 (73) |
| Open | 423 | -0.17 (-0.21 to -0.13) | -0.47 | -0.30 (-0.35 to -0.25) | -1.26 / -0.41 | -0.21 | +0.04 (286) |
| Laparoscopic or robotic | 161 | -0.06 (-0.14 to 0.01) | -0.40 | -0.33 (-0.42 to -0.25) | -1.21 / -0.39 | -0.12 | -0.01 (91) |

Median equilibrated starting core temperature: 36.11 °C. Share within [unwarmed, forced-air warmed] ± 0.1 °C at 60 min: 34.7% (213/613).

Exclusions: insufficient valid temperature readings: 182; temperature span under 70 min: 22.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
