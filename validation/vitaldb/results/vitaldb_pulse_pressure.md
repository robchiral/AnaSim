# VitalDB pulse pressure, SAP/DAP, and CVP

Generated 2026-12-27.

Awake pre-induction cuff SAP, DAP, and PP against `ArterialWaveformRenderer` resting arterial compliance, plus MAP- and HR-matched intraoperative arterial catheter PP and CVP during surgery without vasoactive drugs. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Candidate retained cases: 642. With valid pre-induction SAP/DAP: 512.

## Awake pre-induction pulse pressure (predicted minus measured)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error, mmHg (95% CI) | SAP error (mmHg) | DAP error (mmHg) |
|---|---:|---:|---:|---|---|---|
| All patients | 512 | 65.0 | 59.1 | -6.9 (-9.0 to -5.1) | -3.0 (-4.5 to -1.5) | 3.9 (3.4 to 4.7) |
| Age under 45 | 99 | 61.0 | 49.5 | -13.5 (-17.0 to -10.3) | -9.3 (-12.1 to -6.4) | 4.2 (3.0 to 5.5) |
| Age 45-59 | 173 | 62.0 | 57.2 | -7.4 (-11.0 to -4.1) | -3.5 (-6.0 to -0.8) | 3.8 (2.9 to 4.8) |
| Age 60-69 | 155 | 66.0 | 63.7 | -5.2 (-8.7 to -1.8) | -1.3 (-4.1 to 1.7) | 3.9 (2.7 to 5.3) |
| Age 70 and over | 85 | 75.0 | 70.4 | -1.4 (-5.5 to 2.7) | 2.4 (-1.0 to 5.6) | 3.9 (2.2 to 5.5) |
| Normotensive | 371 | 63.0 | 56.8 | -7.6 (-9.9 to -5.4) | -3.6 (-5.3 to -2.0) | 3.9 (3.2 to 4.7) |
| Hypertensive | 141 | 70.0 | 64.8 | -5.3 (-9.0 to -1.5) | -1.3 (-4.8 to 2.1) | 4.0 (2.7 to 5.2) |

## Intraoperative arterial catheter pulse pressure (without vasoactive drugs, MAP- and HR-matched)

| Subgroup | n | Measured PP (mmHg) | Predicted PP (mmHg) | PP error, mmHg (95% CI) |
|---|---:|---:|---:|---|
| All arterial without vasoactive drugs | 45 | 56.0 | 44.0 | -13.9 (-18.3 to -9.5) |
| Age under 60 | 24 | 52.0 | 38.5 | -14.5 (-19.7 to -9.7) |
| Age 60 and over | 21 | 61.0 | 49.4 | -13.2 (-20.1 to -5.8) |
| MAP under 75 mmHg | 5 | 47.0 | 34.9 | -15.1 (-31.9 to -2.7) |
| MAP 75 mmHg and over | 40 | 58.0 | 45.2 | -13.7 (-18.0 to -9.5) |

## Intraoperative CVP (without vasoactive drugs)

n=7: median measured 5.0 vs predicted RAP 3.9 mmHg, mean error -0.8 (-2.2 to 0.6) mmHg.

Exclusions: missing pre-induction NIBP SBP/DBP: 130.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.

