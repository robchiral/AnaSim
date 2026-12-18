# VitalDB pulse pressure, SBP/DBP, and CVP

Generated 2026-12-18.

## Methods

Compares awake pre-induction cuff SBP, DBP, and pulse pressure (NIBP_SBP - NIBP_DBP) across
retained TIVA and sevoflurane cases against AnaSim's ArterialWaveformRenderer resting Windkessel/arterial
compliance curve (Franklin 1997; Langewouters 1984), and evaluates intraoperative invasive arterial
pulse pressure (at matched MAP) and CVP during untreated surgery.

Candidate retained cases: 642. With valid pre-induction SBP/DBP: 512.

## Awake pre-induction pulse pressure (model minus recorded)

| Subgroup | n | Recorded PP (mmHg) | Model PP (mmHg) | PP error, mmHg (95% CI) | SBP error (mmHg) | DBP error (mmHg) |
|---|---:|---:|---:|---|---|---|
| All patients | 512 | 65.0 | 61.3 | -4.9 (-7.0 to -2.9) | -1.6 (-3.1 to -0.1) | 3.2 (2.7 to 4.0) |
| Age under 45 | 99 | 61.0 | 49.8 | -13.1 (-16.6 to -9.9) | -9.1 (-11.8 to -6.1) | 4.1 (2.9 to 5.3) |
| Age 45-59 | 173 | 62.0 | 59.4 | -5.6 (-9.3 to -2.3) | -2.3 (-4.8 to 0.5) | 3.3 (2.3 to 4.3) |
| Age 60-69 | 155 | 66.0 | 65.4 | -2.5 (-5.9 to 1.2) | 0.6 (-2.3 to 3.6) | 3.0 (1.8 to 4.3) |
| Age 70 and over | 85 | 75.0 | 75.9 | 1.9 (-2.3 to 6.0) | 4.6 (1.1 to 7.8) | 2.7 (1.0 to 4.5) |
| Normotensive | 371 | 63.0 | 58.6 | -5.8 (-8.3 to -3.7) | -2.5 (-4.1 to -0.8) | 3.3 (2.6 to 4.1) |
| Hypertensive | 141 | 70.0 | 68.2 | -2.4 (-6.1 to 1.5) | 0.7 (-2.9 to 4.1) | 3.0 (1.6 to 4.2) |

## Intraoperative invasive arterial pulse pressure (untreated surgery, MAP-matched)

| Subgroup | n | Recorded PP (mmHg) | Model PP (mmHg) | PP error, mmHg (95% CI) |
|---|---:|---:|---:|---|
| All untreated arterial | 45 | 56.0 | 46.9 | -11.4 (-15.8 to -6.9) |
| Age under 60 | 24 | 52.0 | 40.6 | -12.3 (-17.6 to -7.6) |
| Age 60 and over | 21 | 61.0 | 51.3 | -10.3 (-17.4 to -2.7) |
| MAP under 75 mmHg | 5 | 47.0 | 37.2 | -12.9 (-28.9 to -0.9) |
| MAP 75 mmHg and over | 40 | 58.0 | 48.0 | -11.2 (-15.8 to -6.7) |

## Intraoperative CVP (untreated surgery)

n=7: median recorded 5.0 vs model RAP 4.0 mmHg (error -0.8 (-2.1 to 0.7) mmHg).

Exclusions:

- missing pre-induction NIBP SBP/DBP: 130

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.

