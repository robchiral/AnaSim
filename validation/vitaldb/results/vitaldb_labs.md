# VitalDB intraoperative ABGs, hemodilution, and glucose

Generated 2026-12-18.

First settled intraoperative ABG and chemistry panel at least 5 min after incision, excluding thoracic surgery and one-lung ventilation, RBC/FFP transfusion, and EBL over 500 mL. Driven by recorded FiO2, PEEP, TV, RR, preop Hb and glucose, fluids, and EBL. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Retained TIVA/Sevo candidates with lab rows: 555. Analyzed with valid ABG + vent: 83.

## Oxygenation (PaO2, mmHg; predicted minus measured)

| Subgroup | n | Median FiO2 (%) | Measured PaO2 | Predicted PaO2 | Mean error, mmHg (95% CI) |
|---|---:|---:|---:|---:|---|
| All ABGs | 83 | 36 | 147 | 120 | -25.2 (-37.3 to -13.1) |
| Age under 50 | 19 | 34 | 164 | 137 | -15.7 (-38.9 to 15.4) |
| Age 50-69 | 46 | 36 | 142 | 116 | -18.0 (-33.2 to -4.4) |
| Age 70 and over | 18 | 36 | 148 | 102 | -53.7 (-82.8 to -27.9) |
| BMI under 25 | 61 | 36 | 158 | 127 | -35.7 (-49.9 to -21.2) |
| BMI 25 and over | 22 | 37 | 104 | 102 | 4.0 (-10.5 to 20.7) |
| PEEP <= 2 cmH₂O | 44 | 37 | 142 | 106 | -29.2 (-49.1 to -10.4) |
| PEEP >= 4 cmH₂O | 38 | 35 | 155 | 130 | -22.2 (-34.1 to -10.3) |
| FiO2 <= 50% (routine) | 80 | 36 | 146 | 119 | -30.4 (-43.0 to -20.3) |
| FiO2 > 50% (elevated) | 3 | 91 | 294 | 414 | 114.4 (40.3 to 183.2) |

## PaCO2 - EtCO2 gradient (mmHg)

| Subgroup | n | Measured gradient | Predicted gradient | Error (95% CI) |
|---|---:|---:|---:|---|
| All ABGs | 83 | 6.0 | 6.8 | 0.2 (-0.6 to 0.9) |
| Open | 43 | 5.0 | 6.1 | -0.2 (-1.2 to 0.9) |
| Videoscopic/Robotic | 40 | 6.5 | 7.8 | 0.6 (-0.6 to 2.0) |
| Age under 60 | 40 | 4.0 | 6.4 | 1.1 (-0.0 to 2.2) |
| Age 60 and over | 43 | 7.0 | 6.9 | -0.7 (-1.8 to 0.4) |

## Acid-base, hemodilution Hb, and glucose

- **pH** (n=83): median measured 7.410 vs predicted 7.374, mean error -0.032 (-0.047 to -0.016).
- **HCO3-** (n=83): median measured 25.6 vs predicted 24.9 mmol/L, mean error -1.4 (-1.9 to -0.8).
- **Hemodilution dHb** (Hct/3 minus preop Hb, n=80): mean measured -1.1 (-1.4 to -0.9) vs predicted -0.5 (-0.5 to -0.4) g/dL.
- **Intraoperative dGlucose** (intraop minus preop, n=52): mean measured -6.5 (-20.0 to 5.8) vs predicted 1.5 (-3.6 to 5.4) mg/dL.
- **Lactate** (n=83): median measured 0.90 vs predicted 1.02 mmol/L.

Exclusions: no intraoperative ABG panel: 453; thoracic surgery / OLV: 19.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.

