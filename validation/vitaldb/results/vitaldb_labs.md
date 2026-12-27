# VitalDB intraoperative ABGs, hemodilution, and glucose

Generated 2026-12-27.

First settled intraoperative ABG and chemistry panel at least 5 min after incision, excluding thoracic surgery and one-lung ventilation, RBC/FFP transfusion, and EBL over 500 mL. Driven by recorded FiO2, PEEP, TV, RR, preop Hb and glucose, fluids, and EBL. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Retained TIVA/Sevo candidates with lab rows: 555. Analyzed with valid ABG + vent: 83.

## Oxygenation (PaO2, mmHg; predicted minus measured)

| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error, mmHg (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 83 | 36 | 147 | 132 | -11.7 (-23.5 to -0.2) |
| Age under 50 | 19 | 34 | 164 | 147 | -6.7 (-31.4 to 27.5) |
| Age 50-69 | 46 | 36 | 142 | 123 | -4.7 (-19.3 to 9.3) |
| Age 70 and over | 18 | 36 | 148 | 123 | -35.0 (-63.9 to -10.3) |
| BMI under 25 | 61 | 36 | 158 | 137 | -21.9 (-36.2 to -6.6) |
| BMI 25 and over | 22 | 37 | 104 | 114 | 16.5 (1.5 to 33.8) |
| PEEP <= 2 cmH₂O | 44 | 37 | 142 | 120 | -12.0 (-32.3 to 7.7) |
| PEEP >= 4 cmH₂O | 38 | 35 | 155 | 141 | -12.7 (-24.6 to 0.1) |
| FiO2 <= 50% (routine) | 80 | 36 | 146 | 130 | -17.3 (-29.1 to -7.6) |
| FiO2 > 50% (elevated) | 3 | 91 | 294 | 441 | 136.1 (48.4 to 212.8) |

## PaCO2 - EtCO2 gradient (mmHg)

| Subgroup | n | Measured gradient | Predicted gradient | Error (95% CI) |
|---|---:|---:|---:|---|
| All ABGs | 83 | 6.0 | 6.1 | -0.3 (-0.9 to 0.5) |
| Open | 43 | 5.0 | 5.5 | -0.0 (-1.0 to 1.0) |
| Videoscopic/Robotic | 40 | 6.5 | 6.4 | -0.5 (-1.7 to 0.7) |
| Age under 60 | 40 | 4.0 | 4.9 | -0.2 (-1.2 to 0.8) |
| Age 60 and over | 43 | 7.0 | 7.0 | -0.4 (-1.4 to 0.7) |

## Acid-base, hemodilution Hb, and glucose

- **pH** (n=83): median measured 7.410 vs predicted 7.380, mean error -0.029 (-0.043 to -0.014).
- **HCO3-** (n=83): median measured 25.6 vs predicted 24.8 mmol/L, mean error -1.4 (-2.0 to -0.9).
- **Hemodilution dHb** (Hct/3 minus preop Hb, n=80): mean measured -1.12 (-1.41 to -0.86) vs predicted -0.67 (-0.74 to -0.60) g/dL, paired error 0.45 (0.22 to 0.71) g/dL.
  - EBL recorded (> 0 mL) (n=61): measured -1.25 (-1.54 to -0.95), predicted -0.74 (-0.82 to -0.67), paired error 0.51 (0.23 to 0.79) g/dL.
  - EBL missing (unrecorded in VitalDB) (n=19): measured -0.71 (-1.20 to -0.08), predicted -0.44 (-0.53 to -0.36), paired error 0.27 (-0.32 to 0.78) g/dL.
  - Simulated hemorrhage fidelity (n=61 bleeding cases): median actual/prescribed blood loss to ABG = 1.001 (mean 1.015, min 0.992).
- **Serial intraoperative dHb (ABG2 - ABG1, >=15 min apart)** (n=19, median dt 70 min): measured -0.14 (-0.46 to 0.19) vs predicted -0.20 (-0.33 to -0.09) g/dL, paired error -0.06 (-0.37 to 0.21) g/dL.
- **Separate VitalDB analyzer offset check (strict 1-to-1 intraop ABG Hct/3 minus CBC Hb within 10 min; non-overlapping cohort)**: 443 pairs across 124 cases (121 unique subjects), pair mean -0.41 g/dL, subject mean -0.39 (-0.53 to -0.26) g/dL.
- **Intraoperative dGlucose** (intraop minus preop, n=52): mean measured -0.3 (-14.1 to 11.3) vs predicted 1.2 (-3.4 to 5.1) mg/dL.
- **Lactate** (n=83): median measured 0.90 vs predicted 1.02 mmol/L.

Exclusions: no intraoperative ABG panel: 453; thoracic surgery / OLV: 19.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.

