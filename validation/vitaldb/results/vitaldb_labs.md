# VitalDB intraoperative ABGs, hemodilution, and glucose

Generated 2026-12-07.

## Methods

Evaluates the first settled intraoperative ABG/chemistry panel (>= 5 min after incision)
across retained TIVA and sevoflurane cases (no RBC/FFP transfusion, EBL <= 500 mL) using
recorded FiO2, PEEP, TV, RR, preop Hb/glucose, crystalloid/colloid, and EBL.

Retained TIVA/Sevo candidates with lab rows: 555. Analyzed with valid ABG + vent: 94.

## Oxygenation (PaO2, mmHg; model minus recorded)

| Subgroup | n | Median FiO2 (%) | Recorded PaO2 | Model PaO2 | Mean error, mmHg (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 94 | 36 | 152 | 123 | -8.9 (-26.0 to 9.2) |
| Age under 50 | 20 | 34 | 166 | 134 | -4.2 (-32.9 to 33.5) |
| Age 50-69 | 53 | 37 | 143 | 120 | -1.3 (-21.7 to 20.4) |
| Age 70 and over | 21 | 37 | 155 | 101 | -32.7 (-70.2 to 5.0) |
| BMI under 25 | 69 | 36 | 160 | 128 | -15.8 (-37.0 to 5.8) |
| BMI 25 and over | 25 | 38 | 109 | 109 | 10.0 (-6.1 to 28.7) |
| PEEP <= 2 cmH2O | 45 | 37 | 143 | 100 | -34.3 (-54.6 to -12.5) |
| PEEP >= 4 cmH2O | 48 | 36 | 156 | 137 | 13.9 (-9.9 to 42.5) |
| FiO2 <= 50% (routine) | 81 | 36 | 147 | 120 | -33.1 (-43.8 to -23.0) |
| FiO2 > 50% (elevated) | 13 | 75 | 178 | 343 | 141.5 (92.2 to 198.3) |

## PaCO2 - EtCO2 gradient (mmHg)

| Subgroup | n | Recorded gradient | Model gradient | Error (95% CI) |
|---|---:|---:|---:|---|
| All ABGs | 94 | 6.0 | 6.2 | -0.9 (-1.6 to -0.2) |
| Open | 45 | 5.0 | 6.4 | 0.3 (-0.7 to 1.2) |
| Videoscopic/Robotic | 49 | 7.0 | 5.4 | -2.0 (-3.0 to -0.9) |
| Age under 60 | 44 | 4.0 | 5.4 | -0.2 (-1.4 to 0.9) |
| Age 60 and over | 50 | 7.0 | 6.6 | -1.5 (-2.5 to -0.6) |

## Acid-base, hemodilution Hb, and glucose (median recorded vs model)

- **pH** (n=94): recorded 7.410 vs model 7.400 (error -0.0 (-0.0 to 0.0)).
- **HCO3-** (n=94): recorded 26.0 vs model 24.6 mmol/L (error -1.9 (-2.4 to -1.3)).
- **Hemodilution dHb** (Hct/3 minus preop Hb, n=88): recorded -1.1 (-1.4 to -0.9) vs model -0.5 (-0.6 to -0.4) g/dL.
- **Intraoperative dGlucose** (intraop minus preop, n=63): recorded -8.4 (-19.0 to 3.9) vs model -2.2 (-2.6 to -1.6) mg/dL.
- **Ionized Ca2+** (n=93): recorded 1.14 vs model 1.21 mmol/L.
- **Lactate** (n=94): recorded 0.90 vs model 1.02 mmol/L.

Exclusions:

- no intraoperative ABG panel: 461

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.

