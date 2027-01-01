# MOVER external evaluation: intraoperative core temperature

Generated 2027-01-01. External `ThermalModel` evaluation with fixed AnaSim parameters across non-CPB ASA 1-3 cases lasting at least 80 min. Compares predicted and measured 60-min temperature changes after equilibration, starting 5 min after the first reading >= 35.5 °C, alongside measured 30- and 120-min means. Primary active-warming simulation assumes Bair Hugger High (43 °C; 38 °C Medium reported as sensitivity since actual device settings are unavailable in MOVER). Probe site is restricted strictly to `intraop` flowsheets (esophageal, nasal, bladder, core, or rectal vs any other charted site); warming checklists are time-bounded around the surgery window and stratified into forced-air warming, fluid warmer only, warmed room, active warming off, and warming uncharted. Primary matched predictions and biases score only cases with charted warming (`has_warming_charted == True`); `Warming uncharted` cases are excluded from matched error scores and reported separately with their `[unwarmed, forced-air warmed]` simulated range. Bias is predicted minus measured with 500-resample patient bootstrap 95% CIs.

Sampled long-case candidates: 1600 (capped at 800 valid tasks). Retained with >= 60 min curve: 613 (verified core probe: 328; forced-air warming: 473; fluid warmer: 198; warmed room without forced air: 5; warming uncharted: 130).

## 60-minute post-equilibration core temperature change (°C)

| Subgroup | n | Measured d60 (95% CI) | Matched pred d60 (43 °C) | Matched bias (95% CI) | 38 °C sens. bias | Unwarmed / Forced-air d60 | Measured d30 | Measured d120 (n) |
|---|---:|---|---|---|---|---|---|---|
| All cases | 613 | -0.14 (-0.18 to -0.10) | -0.19 | -0.07 (-0.12 to -0.02) | -0.22 (-0.26 to -0.17) | -1.20 / -0.20 | -0.18 | +0.02 (389) |
| All cases (warming charted) | 483 | -0.12 (-0.16 to -0.08) | -0.19 | -0.07 (-0.12 to -0.02) | -0.22 (-0.26 to -0.17) | -1.19 / -0.20 | -0.17 | +0.05 (308) |
| Core probe (all) | 328 | -0.12 (-0.16 to -0.07) | -0.23 | -0.13 (-0.18 to -0.07) | -0.28 (-0.33 to -0.22) | -1.23 / -0.24 | -0.20 | +0.00 (186) |
| Core probe + warming charted | 268 | -0.10 (-0.15 to -0.04) | -0.23 | -0.13 (-0.18 to -0.07) | -0.28 (-0.33 to -0.22) | -1.23 / -0.24 | -0.18 | +0.01 (153) |
| Core probe + forced-air warming | 265 | -0.10 (-0.15 to -0.05) | -0.22 | -0.12 (-0.17 to -0.06) | -0.27 (-0.32 to -0.22) | -1.23 / -0.24 | -0.18 | +0.01 (151) |
| Core probe + warming uncharted | 60 | -0.22 (-0.35 to -0.09) | - | - | - | -1.20 / -0.22 | -0.26 | -0.05 (33) |
| Peripheral probe | 260 | -0.16 (-0.22 to -0.10) | -0.14 | -0.01 (-0.08 to 0.08) | -0.15 (-0.23 to -0.07) | -1.17 / -0.18 | -0.16 | +0.03 (186) |
| Forced-air warming (all) | 473 | -0.12 (-0.16 to -0.08) | -0.17 | -0.05 (-0.10 to -0.00) | -0.20 (-0.25 to -0.16) | -1.19 / -0.20 | -0.17 | +0.05 (302) |
| Fluid warmer only | 5 | -0.13 (-0.33 to 0.04) | -0.91 | -0.78 (-1.08 to -0.47) | -0.78 (-1.08 to -0.47) | -0.97 / +0.01 | -0.16 | - |
| Warmed room | 5 | -0.39 (-0.81 to -0.02) | -1.23 | -0.84 (-1.25 to -0.25) | -0.84 (-1.25 to -0.25) | -1.26 / -0.25 | -0.22 | - |
| Warming uncharted | 130 | -0.22 (-0.30 to -0.12) | - | - | - | -1.23 / -0.23 | -0.24 | -0.07 (81) |
| Fluid warmer documented | 198 | -0.18 (-0.24 to -0.10) | -0.09 | 0.09 (0.01 to 0.16) | -0.06 (-0.14 to 0.01) | -1.12 / -0.13 | -0.16 | +0.00 (144) |
| BMI under 22 | 73 | -0.25 (-0.38 to -0.12) | -0.32 | -0.18 (-0.33 to -0.02) | -0.34 (-0.49 to -0.19) | -1.46 / -0.36 | -0.28 | -0.11 (51) |
| BMI 22-26.9 | 238 | -0.20 (-0.26 to -0.14) | -0.31 | -0.13 (-0.20 to -0.06) | -0.28 (-0.35 to -0.21) | -1.34 / -0.33 | -0.22 | -0.04 (154) |
| BMI 27-31.9 | 166 | -0.07 (-0.13 to -0.00) | -0.16 | -0.08 (-0.17 to 0.01) | -0.23 (-0.31 to -0.14) | -1.15 / -0.18 | -0.13 | +0.12 (102) |
| BMI 32-39.9 | 107 | -0.07 (-0.17 to 0.01) | +0.03 | 0.09 (-0.01 to 0.18) | -0.05 (-0.14 to 0.04) | -0.91 / +0.02 | -0.13 | +0.09 (63) |
| BMI 40 and over | 29 | -0.04 (-0.22 to 0.16) | +0.20 | 0.26 (0.03 to 0.47) | 0.12 (-0.11 to 0.32) | -0.69 / +0.20 | -0.09 | +0.16 (19) |
| Age under 50 | 247 | -0.07 (-0.13 to -0.01) | -0.22 | -0.17 (-0.24 to -0.10) | -0.32 (-0.39 to -0.25) | -1.22 / -0.22 | -0.16 | +0.21 (136) |
| Age 50-69 | 256 | -0.16 (-0.22 to -0.11) | -0.14 | 0.02 (-0.05 to 0.08) | -0.13 (-0.20 to -0.07) | -1.14 / -0.16 | -0.18 | -0.02 (180) |
| Age 70 and over | 110 | -0.25 (-0.33 to -0.15) | -0.21 | -0.03 (-0.15 to 0.10) | -0.17 (-0.29 to -0.05) | -1.26 / -0.26 | -0.24 | -0.22 (73) |
| Open | 423 | -0.17 (-0.21 to -0.13) | -0.20 | -0.05 (-0.10 to 0.00) | -0.20 (-0.25 to -0.15) | -1.21 / -0.21 | -0.21 | +0.04 (286) |
| Laparoscopic or robotic | 159 | -0.06 (-0.15 to 0.02) | -0.14 | -0.09 (-0.18 to 0.00) | -0.24 (-0.32 to -0.15) | -1.15 / -0.18 | -0.12 | +0.01 (89) |

Median equilibrated starting core temperature: 36.11 °C. Share within [unwarmed, forced-air warmed] ± 0.1 °C at 60 min: 51.2% (314/613). Warming uncharted within [unwarmed, forced-air warmed] ± 0.1 °C: 56.9% (74/130).

Exclusions: insufficient valid temperature readings: 183; temperature span under 70 min: 22.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
