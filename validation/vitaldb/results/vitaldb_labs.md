# VitalDB intraoperative ABGs, hemodilution, and glucose

Generated 2026-12-18.

## Methods

Evaluates the first settled intraoperative ABG/chemistry panel (>= 5 min after incision)
across retained TIVA and sevoflurane cases (no RBC/FFP transfusion, EBL <= 500 mL) using
recorded FiO2, PEEP, TV, RR, preop Hb/glucose, crystalloid/colloid, and EBL.

Retained TIVA/Sevo candidates with lab rows: 555. Analyzed with valid ABG + vent: 83.

## Oxygenation (PaO2, mmHg; model minus recorded)

| Subgroup | n | Median FiO2 (%) | Recorded PaO2 | Model PaO2 | Mean error, mmHg (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 83 | 36 | 147 | 120 | -25.2 (-37.3 to -13.1) |
| Age under 50 | 19 | 34 | 164 | 137 | -15.7 (-38.9 to 15.4) |
| Age 50-69 | 46 | 36 | 142 | 116 | -18.0 (-33.2 to -4.4) |
| Age 70 and over | 18 | 36 | 148 | 102 | -53.7 (-82.8 to -27.9) |
| BMI under 25 | 61 | 36 | 158 | 127 | -35.7 (-49.9 to -21.2) |
| BMI 25 and over | 22 | 37 | 104 | 102 | 4.0 (-10.5 to 20.7) |
| PEEP <= 2 cmH2O | 44 | 37 | 142 | 106 | -29.2 (-49.1 to -10.4) |
| PEEP >= 4 cmH2O | 38 | 35 | 155 | 130 | -22.2 (-34.1 to -10.3) |
| FiO2 <= 50% (routine) | 80 | 36 | 146 | 119 | -30.4 (-43.0 to -20.3) |
| FiO2 > 50% (elevated) | 3 | 91 | 294 | 414 | 114.4 (40.3 to 183.2) |

## PaCO2 - EtCO2 gradient (mmHg)

| Subgroup | n | Recorded gradient | Model gradient | Error (95% CI) |
|---|---:|---:|---:|---|
| All ABGs | 83 | 6.0 | 6.8 | 0.2 (-0.6 to 0.9) |
| Open | 43 | 5.0 | 6.1 | -0.2 (-1.2 to 0.9) |
| Videoscopic/Robotic | 40 | 6.5 | 7.8 | 0.6 (-0.6 to 2.0) |
| Age under 60 | 40 | 4.0 | 6.4 | 1.1 (-0.0 to 2.2) |
| Age 60 and over | 43 | 7.0 | 6.9 | -0.7 (-1.8 to 0.4) |

## Acid-base, hemodilution Hb, and glucose (median recorded vs model)

- **pH** (n=83): recorded 7.410 vs model 7.374 (error -0.0 (-0.0 to -0.0)).
- **HCO3-** (n=83): recorded 25.6 vs model 24.9 mmol/L (error -1.4 (-1.9 to -0.8)).
- **Hemodilution dHb** (Hct/3 minus preop Hb, n=80): recorded -1.1 (-1.4 to -0.9) vs model -0.5 (-0.5 to -0.4) g/dL.
- **Intraoperative dGlucose** (intraop minus preop, n=52): recorded -6.5 (-20.0 to 5.8) vs model 1.5 (-3.6 to 5.4) mg/dL.
- **Lactate** (n=83): recorded 0.90 vs model 1.02 mmol/L.

Exclusions:

- no intraoperative ABG panel: 453
- thoracic surgery / OLV: 19

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.

