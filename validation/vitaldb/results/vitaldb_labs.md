# VitalDB intraoperative ABGs, hemodilution, and glucose

Generated 2026-11-30.

## Methods

Evaluates the first settled intraoperative ABG/chemistry panel (>= 5 min after incision)
across retained TIVA and sevoflurane cases (no RBC/FFP transfusion, EBL <= 500 mL) using
recorded FiO2, PEEP, TV, RR, preop Hb/glucose, crystalloid/colloid, and EBL.

Retained TIVA/Sevo candidates with lab rows: 555. Analyzed with valid ABG + vent: 94.

## Oxygenation (PaO2, mmHg; model minus recorded)

| Subgroup | n | Median FiO2 (%) | Recorded PaO2 | Model PaO2 | Mean error, mmHg (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 94 | 36 | 152 | 118 | -17.4 (-34.3 to 1.0) |
| Age under 50 | 20 | 34 | 166 | 125 | -10.5 (-38.1 to 25.9) |
| Age 50-69 | 53 | 37 | 143 | 118 | -9.1 (-28.6 to 12.9) |
| Age 70 and over | 21 | 37 | 155 | 91 | -45.0 (-82.0 to -7.8) |
| BMI under 25 | 69 | 36 | 160 | 122 | -25.7 (-46.1 to -3.9) |
| BMI 25 and over | 25 | 38 | 109 | 105 | 5.5 (-10.7 to 22.7) |
| PEEP <= 2 cmH2O | 45 | 37 | 143 | 93 | -43.5 (-64.6 to -21.3) |
| PEEP >= 4 cmH2O | 48 | 36 | 156 | 131 | 5.6 (-17.3 to 32.5) |

## PaCO2 - EtCO2 gradient (mmHg)

| Subgroup | n | Recorded gradient | Model gradient | Error (95% CI) |
|---|---:|---:|---:|---|
| All ABGs | 94 | 6.0 | 6.3 | -0.7 (-1.4 to -0.0) |
| Open | 45 | 5.0 | 6.5 | 0.5 (-0.5 to 1.5) |
| Videoscopic/Robotic | 49 | 7.0 | 5.6 | -1.8 (-2.9 to -0.8) |
| Age under 60 | 44 | 4.0 | 5.6 | -0.0 (-1.2 to 1.1) |
| Age 60 and over | 50 | 7.0 | 6.8 | -1.3 (-2.3 to -0.3) |

## Acid-base, hemodilution Hb, and glucose (median recorded vs model)

- **pH** (n=94): recorded 7.410 vs model 7.400 (error -0.0 (-0.0 to 0.0)).
- **HCO3-** (n=94): recorded 26.0 vs model 24.5 mmol/L (error -1.9 (-2.4 to -1.3)).
- **Hemodilution dHb** (Hct/3 minus preop Hb, n=88): recorded -1.1 (-1.4 to -0.9) vs model -0.5 (-0.5 to -0.4) g/dL.
- **Intraoperative dGlucose** (intraop minus preop, n=63): recorded -8.4 (-20.4 to 1.7) vs model -2.0 (-2.5 to -1.5) mg/dL.
- **Ionized Ca2+** (n=93): recorded 1.14 vs model 1.21 mmol/L.
- **Lactate** (n=94): recorded 0.90 vs model 1.02 mmol/L.

Exclusions:

- no intraoperative ABG panel: 461

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.

