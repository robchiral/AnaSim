# VitalDB intraoperative ABGs, hemodilution, and glucose

Generated 2027-01-01.

First settled intraoperative ABG and chemistry panel at least 5 min after incision, excluding thoracic surgery and one-lung ventilation, RBC/FFP transfusion, and EBL over 500 mL. Driven by recorded FiO2, PEEP, TV, RR, preop Hb and glucose, fluids, and EBL. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Retained TIVA/Sevo candidates with lab rows: 1073. Analyzed with valid ABG + vent: 290.

## Oxygenation (PaO2, mmHg; predicted minus measured)

| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error, mmHg (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 290 | 35 | 144 | 142 | 0.5 (-5.1 to 6.1) |
| Age under 50 | 66 | 35 | 180 | 156 | -15.0 (-25.1 to -4.3) |
| Age 50-69 | 168 | 35 | 140 | 138 | 2.2 (-4.4 to 8.5) |
| Age 70 and over | 56 | 36 | 130 | 140 | 13.3 (0.1 to 26.3) |
| BMI under 25 | 211 | 35 | 152 | 144 | -6.5 (-12.9 to -1.4) |
| BMI 25 and over | 79 | 35 | 122 | 135 | 18.9 (8.4 to 30.3) |
| PEEP <= 2 cmH₂O | 168 | 36 | 142 | 134 | -4.0 (-11.5 to 2.6) |
| PEEP >= 4 cmH₂O | 121 | 35 | 150 | 152 | 6.3 (-1.3 to 15.2) |
| FiO2 <= 50% (routine) | 280 | 35 | 144 | 141 | -3.2 (-7.7 to 1.3) |
| FiO2 > 50% (elevated) | 10 | 60 | 161 | 265 | 103.0 (39.2 to 161.3) |

## PaCO2 - EtCO2 gradient (mmHg)

| Subgroup | n | Measured gradient | Predicted gradient | Error (95% CI) |
|---|---:|---:|---:|---|
| All ABGs | 290 | 7.0 | 8.9 | 1.9 (1.4 to 2.4) |
| Open | 146 | 7.0 | 8.4 | 1.0 (0.2 to 1.8) |
| Videoscopic/Robotic | 144 | 7.0 | 9.5 | 2.7 (2.0 to 3.3) |
| Age under 60 | 144 | 5.5 | 8.3 | 2.3 (1.5 to 2.9) |
| Age 60 and over | 146 | 8.0 | 9.5 | 1.5 (0.8 to 2.2) |

## Acid-base, hemodilution Hb, and glucose

- **pH** (n=290): median measured 7.400 vs predicted 7.359, mean error -0.035 (-0.043 to -0.027).
- **HCO3-** (n=290): median measured 26.0 vs predicted 24.8 mmol/L, mean error -1.2 (-1.5 to -0.9).
- **Hemodilution dHb** (Hct/3 minus preop Hb, n=286): mean measured -1.28 (-1.43 to -1.12) vs predicted -0.77 (-0.81 to -0.73) g/dL, paired error 0.51 (0.35 to 0.66) g/dL.
  - EBL recorded (> 0 mL) (n=234): measured -1.30 (-1.45 to -1.14), predicted -0.81 (-0.86 to -0.78), paired error 0.48 (0.35 to 0.65) g/dL.
  - EBL recorded (explicit 0 mL) (n=2): measured 0.47 (-1.73 to 2.67), predicted -0.78 (-1.23 to -0.32), paired error -1.24 (-2.99 to 0.51) g/dL.
  - EBL missing (unrecorded in VitalDB) (n=50): measured -1.24 (-1.66 to -0.79), predicted -0.55 (-0.63 to -0.49), paired error 0.69 (0.25 to 1.09) g/dL.
  - Simulated hemorrhage fidelity (n=234 bleeding cases): median actual/prescribed blood loss to ABG = 1.005 (mean 1.016, min 0.992).
- **Serial intraoperative dHb (ABG2 - ABG1, >=15 min apart)** (n=130, median dt 85 min): measured -0.21 (-0.39 to -0.04) vs predicted -0.32 (-0.35 to -0.29) g/dL, paired error -0.11 (-0.29 to 0.07) g/dL.
- **Separate VitalDB analyzer offset check (strict 1-to-1 intraop ABG Hct/3 minus CBC Hb within 10 min; non-overlapping cohort)**: 442 pairs across 123 cases (120 unique subjects), pair mean -0.41 g/dL, subject mean -0.39 (-0.53 to -0.26) g/dL.
- **Intraoperative dGlucose** (intraop minus preop, n=177): mean measured 1.7 (-4.2 to 6.8) vs predicted 6.9 (5.4 to 8.4) mg/dL.
- **Lactate** (n=289): median measured 1.00 vs predicted 1.03 mmol/L.

Exclusions: no intraoperative ABG panel: 748; suspected venous blood gas: 1; thoracic surgery / OLV: 34.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.

