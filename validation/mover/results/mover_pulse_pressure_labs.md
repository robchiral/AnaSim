# MOVER external validation: pulse pressure and intraoperative ABGs/labs

Generated 2026-12-07. Frozen AnaSim parameters (no refitting on MOVER).

## Awake pre-induction NIBP pulse pressure (model minus recorded)

| Subgroup | n | Recorded PP (mmHg) | Model PP (mmHg) | PP error (95% CI) | SBP error | DBP error |
|---|---:|---:|---:|---|---|---|
| All patients | 1500 | 58.0 | 61.0 | 1.1 (0.3 to 2.1) | 0.7 (0.1 to 1.4) | -0.4 (-0.7 to -0.2) |
| Age under 45 | 495 | 53.0 | 50.9 | -2.5 (-3.7 to -1.2) | -2.0 (-2.9 to -1.0) | 0.5 (0.1 to 0.9) |
| Age 45-59 | 422 | 56.0 | 59.4 | 2.2 (0.6 to 3.8) | 1.3 (0.2 to 2.5) | -0.8 (-1.3 to -0.4) |
| Age 60-69 | 301 | 62.0 | 67.3 | 3.7 (1.6 to 5.9) | 2.6 (1.1 to 4.1) | -1.1 (-1.7 to -0.5) |
| Age 70 and over | 282 | 78.0 | 79.4 | 3.2 (0.8 to 5.5) | 2.6 (0.8 to 4.2) | -0.6 (-1.3 to 0.0) |
| Normotensive | 1220 | 57.0 | 58.9 | 1.4 (0.5 to 2.5) | 0.9 (0.2 to 1.6) | -0.5 (-0.8 to -0.3) |
| Hypertensive | 280 | 68.5 | 69.5 | -0.3 (-2.8 to 2.3) | -0.1 (-2.0 to 1.7) | 0.1 (-0.6 to 0.9) |
| BMI under 30 | 1022 | 58.0 | 58.8 | -0.2 (-1.3 to 0.9) | -0.0 (-0.8 to 0.8) | 0.1 (-0.2 to 0.4) |
| BMI 30 and over | 478 | 59.0 | 64.6 | 3.8 (2.3 to 5.5) | 2.3 (1.2 to 3.4) | -1.6 (-2.0 to -1.1) |

## Intraoperative invasive arterial pulse pressure (MAP-matched)

| Subgroup | n | Recorded PP (mmHg) | Model PP (mmHg) | PP error (95% CI) |
|---|---:|---:|---:|---|
| All A-line | 500 | 53.0 | 53.7 | 0.5 (-1.0 to 2.0) |
| Age under 60 | 220 | 48.0 | 45.2 | -3.3 (-5.2 to -1.2) |
| Age 60 and over | 280 | 57.0 | 60.1 | 3.4 (1.6 to 5.5) |
| MAP under 75 mmHg | 167 | 48.0 | 46.9 | -2.8 (-5.2 to -0.6) |
| MAP 75 mmHg and over | 333 | 55.0 | 58.0 | 2.1 (0.2 to 4.0) |

## Intraoperative arterial oxygenation (PaO2, mmHg; model minus recorded)

Driven by recorded FiO2 (%) and pre-ABG ventilator settings from `Extra` (399/400 cases; median VT 494 mL, RR 12.1/min, PEEP 5.0 cmH2O; PBW fallback when unrecorded).

| Subgroup | n | Median FiO2 (%) | Recorded PaO2 | Model PaO2 | Mean error (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 400 | 46 | 180 | 167 | 10.2 (1.4 to 19.2) |
| Age under 50 | 104 | 46 | 184 | 191 | 25.6 (4.5 to 50.0) |
| Age 50-69 | 189 | 47 | 185 | 173 | 6.1 (-7.3 to 20.4) |
| Age 70 and over | 107 | 46 | 166 | 157 | 2.6 (-12.0 to 17.3) |
| BMI under 25 | 150 | 46 | 212 | 192 | -0.0 (-14.1 to 15.6) |
| BMI 25-29.9 | 134 | 46 | 184 | 162 | 14.0 (-3.5 to 31.9) |
| BMI 30-34.9 | 75 | 52 | 142 | 152 | 17.4 (-0.6 to 38.8) |
| BMI 35 and over | 41 | 46 | 116 | 120 | 22.4 (-2.9 to 51.3) |
| Open | 335 | 47 | 183 | 173 | 12.6 (2.4 to 23.2) |
| Laparoscopic or robotic | 65 | 46 | 166 | 158 | -2.2 (-17.7 to 16.3) |
| FiO2 <= 50% (routine) | 238 | 44 | 162 | 147 | -21.5 (-27.6 to -15.4) |
| FiO2 > 50% (elevated) | 162 | 56 | 209 | 226 | 56.9 (40.0 to 73.4) |

## Intraoperative acid-base, hemodilution Hb, and glucose (median recorded vs model)

- **PaCO2** (n=400): recorded 41.0 mmHg vs model 43.1 mmHg (err 1.2 (0.4 to 2.1))
- **EtCO2** (n=398): recorded 35.0 mmHg vs model 37.6 mmHg (err 1.4 (0.7 to 2.2))
- **pH** (n=400): recorded 7.390 vs model 7.372 (err 0.002 (-0.007 to 0.010))
- **HCO3-** (n=400): recorded 25.0 mmol/L vs model 24.6 mmol/L (err -0.1 (-0.4 to 0.2))
- **Ionized Ca2+** (n=400): recorded 1.14 mmol/L vs model 1.22 mmol/L (err 0.08 (0.07 to 0.09))
- **Hemodilution dHb** (n=9): recorded -1.20 g/dL vs model -0.50 g/dL (err 0.61 (0.07 to 1.11))
- **Intraoperative dGlucose** (n=188): recorded 1.0 mg/dL vs model -2.7 mg/dL (err -5.7 (-12.5 to 0.5))

## ABG Exclusions

- missing or unstable FiO2 before ABG: 114
- transfusion or QBL over 500 mL before ABG: 18

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
