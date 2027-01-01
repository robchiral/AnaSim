# VitalDB pulse pressure, SAP/DAP, and CVP

Generated 2027-01-01.

Awake pre-induction cuff SAP, DAP, and PP against `ArterialWaveformRenderer` resting arterial compliance, plus MAP- and HR-matched intraoperative arterial catheter PP and CVP during surgery without vasoactive drugs. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Candidate retained cases: 1201. With valid pre-induction SAP/DAP: 1198.

## Awake pre-induction pulse pressure (predicted minus measured)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error, mmHg (95% CI) | SAP error (mmHg) | DAP error (mmHg) |
|---|---:|---:|---:|---|---|---|
| All patients | 1198 | 64.0 | 62.2 | -2.3 (-3.5 to -1.2) | 0.2 (-0.7 to 1.2) | 2.6 (2.2 to 2.9) |
| TIVA cohort | 940 | 64.0 | 61.8 | -3.3 (-4.6 to -2.0) | -0.6 (-1.9 to 0.5) | 2.7 (2.2 to 3.2) |
| Sevoflurane cohort | 258 | 62.0 | 63.9 | 1.2 (-1.0 to 3.4) | 3.2 (1.5 to 5.1) | 2.0 (1.2 to 3.0) |
| Age under 45 | 229 | 58.0 | 50.1 | -9.3 (-11.6 to -7.1) | -6.2 (-7.9 to -4.4) | 3.1 (2.2 to 3.9) |
| Age 45-59 | 414 | 61.0 | 59.2 | -2.4 (-4.3 to -0.4) | 0.1 (-1.4 to 1.6) | 2.4 (1.7 to 3.1) |
| Age 60-69 | 368 | 66.0 | 67.7 | 0.3 (-1.6 to 2.3) | 2.6 (0.9 to 4.3) | 2.3 (1.5 to 3.0) |
| Age 70 and over | 187 | 74.0 | 72.3 | 1.0 (-1.7 to 3.9) | 3.7 (0.9 to 6.4) | 2.7 (1.7 to 3.8) |
| Normotensive | 847 | 62.0 | 59.2 | -2.6 (-3.9 to -1.2) | -0.1 (-1.2 to 0.9) | 2.5 (2.1 to 2.9) |
| Hypertensive | 351 | 69.0 | 68.0 | -1.8 (-4.1 to 0.4) | 0.9 (-1.2 to 2.8) | 2.7 (2.0 to 3.5) |

## Intraoperative arterial catheter pulse pressure (without vasoactive drugs, MAP- and HR-matched)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error, mmHg (95% CI) |
|---|---:|---:|---:|---|
| All arterial without vasoactive drugs | 170 | 58.0 | 46.2 | -11.1 (-13.4 to -8.9) |
| Age under 60 | 103 | 54.0 | 42.6 | -11.8 (-14.3 to -9.2) |
| Age 60 and over | 67 | 63.0 | 51.7 | -10.1 (-14.1 to -6.4) |
| MAP under 75 mmHg | 14 | 51.5 | 38.5 | -16.5 (-22.8 to -10.3) |
| MAP 75 mmHg and over | 156 | 58.0 | 46.7 | -10.6 (-12.9 to -8.4) |

## Intraoperative CVP (without vasoactive drugs)

n=32: median measured 6.0 vs predicted RAP 3.6 mmHg, mean error -2.8 (-3.9 to -1.6) mmHg.

Exclusions: missing pre-induction NIBP SBP/DBP: 3.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.

