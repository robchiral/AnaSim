# MOVER external evaluation: pulse pressure and intraoperative ABGs and labs

Generated 2027-01-01. External evaluation with fixed AnaSim parameters across non-CPB, non-OLV ASA 1-3 cases. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.

## Awake pre-induction cuff pulse pressure (predicted minus measured)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) | SAP error | DAP error |
|---|---:|---:|---:|---|---|---|
| All patients | 1500 | 58.0 | 58.5 | -1.3 (-2.1 to -0.5) | -0.9 (-1.5 to -0.3) | 0.4 (0.1 to 0.6) |
| Age under 45 | 490 | 53.0 | 50.0 | -3.9 (-5.2 to -2.7) | -2.9 (-3.8 to -2.1) | 1.0 (0.6 to 1.4) |
| Age 45-59 | 426 | 56.0 | 56.9 | -0.6 (-2.3 to 1.0) | -0.5 (-1.8 to 0.6) | 0.1 (-0.4 to 0.6) |
| Age 60-69 | 304 | 62.0 | 64.6 | 0.3 (-1.9 to 2.5) | 0.3 (-1.2 to 2.0) | 0.0 (-0.6 to 0.6) |
| Age 70 and over | 280 | 78.0 | 75.1 | 0.3 (-1.7 to 2.4) | 0.6 (-0.8 to 2.1) | 0.3 (-0.3 to 0.9) |
| Normotensive | 1223 | 57.0 | 56.7 | -0.8 (-1.7 to -0.0) | -0.6 (-1.3 to -0.0) | 0.2 (-0.0 to 0.5) |
| Hypertensive | 277 | 69.0 | 66.5 | -3.4 (-5.6 to -1.3) | -2.3 (-3.8 to -0.7) | 1.2 (0.6 to 1.8) |
| BMI under 30 | 1023 | 57.0 | 57.7 | -1.3 (-2.3 to -0.2) | -0.8 (-1.5 to -0.0) | 0.5 (0.2 to 0.8) |
| BMI 30 and over | 477 | 59.0 | 59.2 | -1.4 (-2.7 to 0.1) | -1.2 (-2.1 to -0.2) | 0.2 (-0.2 to 0.6) |

## Intraoperative arterial catheter pulse pressure (MAP-matched, median PP >= 15 mmHg)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) |
|---|---:|---:|---:|---|
| All arterial catheter | 500 | 53.0 | 52.1 | -2.0 (-3.3 to -0.8) |
| Age under 60 | 219 | 48.0 | 43.0 | -5.4 (-7.3 to -3.6) |
| Age 60 and over | 281 | 57.0 | 58.7 | 0.6 (-1.3 to 2.7) |
| MAP under 75 mmHg | 165 | 48.0 | 46.1 | -2.9 (-5.4 to -0.5) |
| MAP 75 mmHg and over | 335 | 54.5 | 54.8 | -1.5 (-3.3 to 0.0) |

## Intraoperative arterial oxygenation (PaO2, mmHg; predicted minus measured)

Settled ABGs at least 20 min after induction without RBC transfusion or QBL > 500 mL, driven by recorded FiO2 (`[-10, +1] min`) and steady-state ventilator settings (`[-15, +1] min`) from `Extra` (400/400 cases; median VT 498 mL, RR 12.1/min, PEEP 5.0 cmH₂O; PBW fallback when unrecorded; 14 mmHg CO₂ pneumoperitoneum for laparoscopic cases).

| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 400 | 46 | 184 | 188 | 12.4 (5.5 to 19.6) |
| Age under 50 | 107 | 46 | 193 | 194 | 12.6 (-3.9 to 30.3) |
| Age 50-69 | 189 | 46 | 186 | 187 | 7.8 (-2.3 to 17.4) |
| Age 70 and over | 104 | 46 | 172 | 189 | 20.5 (10.4 to 29.4) |
| BMI under 25 | 147 | 46 | 214 | 208 | 6.2 (-5.9 to 17.8) |
| BMI 25-29.9 | 135 | 46 | 186 | 186 | 17.5 (4.1 to 31.6) |
| BMI 30-34.9 | 77 | 52 | 140 | 169 | 22.9 (8.9 to 37.7) |
| BMI 35 and over | 41 | 45 | 121 | 119 | -2.2 (-19.8 to 14.5) |
| Open | 333 | 46 | 185 | 193 | 15.0 (7.0 to 22.9) |
| Laparoscopic or robotic | 66 | 46 | 183 | 178 | 0.3 (-11.4 to 12.0) |
| FiO2 <= 50% (routine) | 244 | 44 | 164 | 167 | -5.1 (-11.7 to 1.2) |
| FiO2 > 50% (elevated) | 156 | 55 | 212 | 235 | 39.8 (25.8 to 55.9) |

## Intraoperative acid-base, hemodilution Hb, and glucose (median measured vs predicted)

- **PaCO2** (n=400): measured 41.0 mmHg vs predicted 41.3 mmHg (err -0.6 (-1.2 to 0.1))
- **EtCO2** (n=399): measured 35.0 mmHg vs predicted 36.8 mmHg (err 1.3 (0.8 to 1.8))
- **pH** (n=400): measured 7.390 vs predicted 7.388 (err 0.012 (0.005 to 0.019))
- **HCO3-** (n=400): measured 25.0 mmol/L vs predicted 24.6 mmol/L (err -0.2 (-0.5 to 0.1))
- **Hemodilution dHb** (n=136): measured -1.10 g/dL vs predicted -0.49 g/dL (err 0.56 (0.40 to 0.73))
  - Means: measured -1.13 (-1.30 to -0.96) g/dL vs predicted -0.57 (-0.62 to -0.52) g/dL.
  - QBL > 0 mL (n=6): measured -0.65 (-1.54 to 0.60), predicted -0.69 (-0.91 to -0.51), paired err -0.04 (-1.20 to 0.83) g/dL.
  - QBL unrecorded (n=130): measured -1.15 (-1.32 to -1.00), predicted -0.56 (-0.62 to -0.51), paired err 0.59 (0.44 to 0.76) g/dL.
  - Simulated hemorrhage fidelity (n=6): median actual/prescribed QBL = 1.000 (mean 1.001).
- **Intraoperative dGlucose** (n=180): measured 2.5 mg/dL vs predicted 5.8 mg/dL (err 1.6 (-4.2 to 7.4))

ABG exclusions: ABG collected at or after emergence/extubation: 73; ABG collected over 12 h after induction: 1; COPD diagnosis: 7; LMA airway: 2; missing or unstable FiO2 before ABG: 68; thoracic or airway surgery: 10; transfusion or QBL over 500 mL before ABG: 11; unventilated or low-PIP (<10 cmH2O) ABG: 1.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
