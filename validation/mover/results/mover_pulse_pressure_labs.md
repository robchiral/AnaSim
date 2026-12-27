# MOVER external evaluation: pulse pressure and intraoperative ABGs and labs

Generated 2026-12-27. External evaluation with fixed AnaSim parameters across non-CPB, non-OLV ASA 1-3 cases. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.

## Awake pre-induction cuff pulse pressure (predicted minus measured)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) | SAP error | DAP error |
|---|---:|---:|---:|---|---|---|
| All patients | 1500 | 58.0 | 57.4 | -2.5 (-3.3 to -1.6) | -1.7 (-2.3 to -1.0) | 0.8 (0.5 to 1.0) |
| Age under 45 | 495 | 53.0 | 49.7 | -4.6 (-5.8 to -3.3) | -3.3 (-4.2 to -2.4) | 1.2 (0.9 to 1.6) |
| Age 45-59 | 422 | 56.0 | 56.4 | -1.6 (-3.1 to 0.1) | -1.2 (-2.3 to -0.0) | 0.4 (-0.0 to 0.9) |
| Age 60-69 | 301 | 62.0 | 62.9 | -1.0 (-3.0 to 1.1) | -0.6 (-2.0 to 0.9) | 0.5 (-0.1 to 1.0) |
| Age 70 and over | 282 | 78.0 | 74.4 | -1.9 (-4.3 to 0.1) | -0.9 (-2.6 to 0.7) | 1.0 (0.4 to 1.7) |
| Normotensive | 1220 | 57.0 | 56.1 | -1.9 (-2.8 to -0.9) | -1.3 (-2.0 to -0.6) | 0.6 (0.3 to 0.8) |
| Hypertensive | 280 | 68.5 | 64.5 | -5.2 (-7.8 to -2.8) | -3.4 (-5.3 to -1.7) | 1.8 (1.1 to 2.5) |
| BMI under 30 | 1022 | 58.0 | 57.0 | -2.5 (-3.5 to -1.4) | -1.6 (-2.3 to -0.8) | 0.9 (0.6 to 1.2) |
| BMI 30 and over | 478 | 59.0 | 58.3 | -2.6 (-4.1 to -1.1) | -2.0 (-3.0 to -0.9) | 0.6 (0.2 to 1.1) |

## Intraoperative arterial catheter pulse pressure (MAP-matched, median PP >= 15 mmHg)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) |
|---|---:|---:|---:|---|
| All arterial catheter | 500 | 53.0 | 50.2 | -3.2 (-4.5 to -1.8) |
| Age under 60 | 220 | 48.0 | 43.1 | -5.8 (-7.6 to -3.8) |
| Age 60 and over | 280 | 57.0 | 56.1 | -1.1 (-2.8 to 0.9) |
| MAP under 75 mmHg | 167 | 48.0 | 43.6 | -6.0 (-8.2 to -3.9) |
| MAP 75 mmHg and over | 333 | 55.0 | 54.1 | -1.7 (-3.3 to -0.1) |

## Intraoperative arterial oxygenation (PaO2, mmHg; predicted minus measured)

Settled ABGs at least 20 min after induction without RBC transfusion or QBL > 500 mL, driven by recorded FiO2 (`[-10, +1] min`) and steady-state ventilator settings (`[-15, +1] min`) from `Extra` (399/400 cases; median VT 494 mL, RR 12.1/min, PEEP 5.0 cmH₂O; PBW fallback when unrecorded; 14 mmHg CO₂ pneumoperitoneum for laparoscopic cases).

| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 400 | 46 | 184 | 198 | 33.3 (24.8 to 42.3) |
| Age under 50 | 104 | 46 | 193 | 210 | 39.2 (17.6 to 60.2) |
| Age 50-69 | 189 | 47 | 189 | 196 | 28.6 (15.4 to 43.0) |
| Age 70 and over | 107 | 46 | 167 | 191 | 35.8 (21.5 to 49.6) |
| BMI under 25 | 150 | 46 | 214 | 215 | 20.8 (7.3 to 35.0) |
| BMI 25-29.9 | 134 | 46 | 185 | 191 | 40.2 (22.9 to 58.3) |
| BMI 30-34.9 | 75 | 52 | 142 | 180 | 42.7 (26.2 to 62.2) |
| BMI 35 and over | 41 | 46 | 116 | 138 | 39.2 (13.1 to 68.4) |
| Open | 335 | 47 | 185 | 204 | 36.5 (26.9 to 46.9) |
| Laparoscopic or robotic | 65 | 46 | 169 | 185 | 17.0 (2.0 to 35.3) |
| FiO2 <= 50% (routine) | 238 | 44 | 164 | 175 | -0.1 (-6.3 to 6.2) |
| FiO2 > 50% (elevated) | 162 | 56 | 215 | 257 | 82.4 (66.1 to 97.7) |

## Intraoperative acid-base, hemodilution Hb, and glucose (median measured vs predicted)

- **PaCO2** (n=400): measured 41.0 mmHg vs predicted 40.4 mmHg (err -1.6 (-2.3 to -0.8))
- **EtCO2** (n=398): measured 35.0 mmHg vs predicted 36.2 mmHg (err -0.1 (-0.6 to 0.5))
- **pH** (n=400): measured 7.390 vs predicted 7.397 (err 0.021 (0.013 to 0.029))
- **HCO3-** (n=400): measured 25.0 mmol/L vs predicted 24.4 mmol/L (err -0.4 (-0.7 to -0.1))
- **Hemodilution dHb** (n=9): measured -1.10 g/dL vs predicted -0.58 g/dL (err 0.28 (-0.45 to 0.90))
  - Means: measured -1.03 (-1.55 to -0.48) g/dL vs predicted -0.76 (-1.08 to -0.48) g/dL.
  - QBL unrecorded (n=9): measured -1.03 (-1.55 to -0.48), predicted -0.76 (-1.08 to -0.48), paired err 0.28 (-0.45 to 0.90) g/dL.
- **Intraoperative dGlucose** (n=188): measured 1.5 mg/dL vs predicted 6.0 mg/dL (err 2.4 (-3.7 to 8.2))

ABG exclusions: missing or unstable FiO2 before ABG: 114; transfusion or QBL over 500 mL before ABG: 18.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
