# MOVER external evaluation: pulse pressure and intraoperative ABGs and labs

Generated 2026-12-18. External evaluation with fixed AnaSim parameters across non-CPB, non-OLV ASA 1-3 cases. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.

## Awake pre-induction cuff pulse pressure (predicted minus measured)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) | SAP error | DAP error |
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

## Intraoperative arterial catheter pulse pressure (MAP-matched, median PP >= 15 mmHg)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error (95% CI) |
|---|---:|---:|---:|---|
| All arterial catheter | 500 | 53.0 | 53.6 | 0.4 (-1.1 to 1.9) |
| Age under 60 | 220 | 48.0 | 45.2 | -3.3 (-5.2 to -1.2) |
| Age 60 and over | 280 | 57.0 | 59.9 | 3.4 (1.5 to 5.4) |
| MAP under 75 mmHg | 167 | 48.0 | 46.9 | -2.9 (-5.2 to -0.6) |
| MAP 75 mmHg and over | 333 | 55.0 | 57.9 | 2.0 (0.2 to 3.9) |

## Intraoperative arterial oxygenation (PaO2, mmHg; predicted minus measured)

Settled ABGs at least 20 min after induction without RBC transfusion or QBL > 500 mL, driven by recorded FiO2 (`[-10, +1] min`) and steady-state ventilator settings (`[-15, +1] min`) from `Extra` (399/400 cases; median VT 494 mL, RR 12.1/min, PEEP 5.0 cmH₂O; PBW fallback when unrecorded; 14 mmHg CO₂ pneumoperitoneum for laparoscopic cases).

| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 400 | 46 | 182 | 177 | 16.3 (7.9 to 25.4) |
| Age under 50 | 104 | 46 | 184 | 195 | 29.2 (8.7 to 48.7) |
| Age 50-69 | 189 | 47 | 186 | 179 | 12.2 (-0.7 to 26.1) |
| Age 70 and over | 107 | 46 | 166 | 166 | 11.1 (-3.2 to 25.3) |
| BMI under 25 | 150 | 46 | 213 | 197 | 4.0 (-9.6 to 17.7) |
| BMI 25-29.9 | 134 | 46 | 184 | 168 | 19.8 (2.9 to 37.2) |
| BMI 30-34.9 | 75 | 52 | 141 | 163 | 25.0 (7.3 to 45.9) |
| BMI 35 and over | 41 | 46 | 116 | 130 | 34.0 (11.2 to 61.6) |
| Open | 335 | 47 | 185 | 183 | 19.6 (10.0 to 29.9) |
| Laparoscopic or robotic | 65 | 46 | 166 | 160 | -0.7 (-15.7 to 16.4) |
| FiO2 <= 50% (routine) | 238 | 44 | 162 | 154 | -14.6 (-20.9 to -8.3) |
| FiO2 > 50% (elevated) | 162 | 56 | 212 | 236 | 61.7 (45.1 to 77.4) |

## Intraoperative acid-base, hemodilution Hb, and glucose (median measured vs predicted)

- **PaCO2** (n=400): measured 41.0 mmHg vs predicted 41.8 mmHg (err -0.6 (-1.3 to 0.2))
- **EtCO2** (n=398): measured 35.0 mmHg vs predicted 36.5 mmHg (err 0.1 (-0.5 to 0.8))
- **pH** (n=400): measured 7.390 vs predicted 7.383 (err 0.015 (0.006 to 0.022))
- **HCO3-** (n=400): measured 25.0 mmol/L vs predicted 24.5 mmol/L (err -0.3 (-0.6 to 0.0))
- **Hemodilution dHb** (n=9): measured -1.20 g/dL vs predicted -0.42 g/dL (err 0.69 (0.17 to 1.16))
- **Intraoperative dGlucose** (n=188): measured 1.5 mg/dL vs predicted 9.8 mg/dL (err 6.9 (0.9 to 12.6))

ABG exclusions: missing or unstable FiO2 before ABG: 114; transfusion or QBL over 500 mL before ABG: 18.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
