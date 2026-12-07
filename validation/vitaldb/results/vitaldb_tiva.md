# VitalDB TIVA hemodynamics

Generated 2026-12-07.

## Methods

Recorded propofol and remifentanil pump delivery drives the full engine across all eligible unique-subject
oral single-lumen general anesthetics inside AnaSim's patient domain (ASA 1-3, normotensive and hypertensive).
Each patient starts from their last cuff MAP within 15 minutes before propofol, preceding 2-minute median HR,
and recorded preoperative hemoglobin (502/511) and Cockcroft-Gault CrCl (499/511).
Pre-intubation bag-mask ventilation starts from Primus airway pressure/TV (median 115 s, n=444/511), pausing for laryngoscopy/intubation stimulation 30 s before ETT mechanical ventilation with recorded VT, RR, and PEEP (median PEEP 0 cmH2O) starts at Primus ventilator onset (median 223 s, Primus-detected in 505/511; fallback 240 s). Recorded crystalloid, colloid, and blood loss run over surgery
with sustained stimulation; positioning and pneumoperitoneum are not modeled.

From propofol to incision, each cuff reading is compared with model MAP averaged over the 40 s
before the reading appears. A patient's readings stop at the first one with MAP below 65 mmHg, SBP below 90, or
HR below 45 (sensitivity analysis: 70, 100, and 45), so later treatment cannot bias the fit. A likelihood fit
with a patient offset and reading noise gives the mean error (model minus recorded), with 95% intervals from
500 patient bootstrap resamples.

Eligible candidates: 1664. Retained: 511.

## From propofol to incision

| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |
|---|---:|---:|---|---:|---:|
| All patients | 511 | 2788 | 0.8 (-0.1 to 1.8) | 8.5 | 12.2 |
| Legacy core (GenSurg, ASA 1-2, normotensive, BMI ≤ 32) | 330 | 1733 | 1.1 (-0.0 to 2.0) | 7.9 | 11.9 |
| Untreated | 282 | 1772 | -0.8 (-1.9 to 0.3) | 8.2 | 11.6 |
| Pressor-treated | 229 | 1016 | 3.0 (1.6 to 4.4) | 8.4 | 13.1 |
| Normotensive | 370 | 1949 | 0.7 (-0.2 to 1.7) | 7.9 | 11.9 |
| Hypertensive | 141 | 839 | 1.0 (-0.9 to 3.0) | 10.0 | 12.9 |
| ASA 1-2 | 470 | 2593 | 0.9 (-0.0 to 1.8) | 8.3 | 12.2 |
| ASA 3 | 41 | 195 | -0.1 (-4.2 to 4.2) | 10.6 | 11.9 |
| BMI under 30 | 486 | 2648 | 0.7 (-0.2 to 1.6) | 8.6 | 12.2 |
| BMI 30 and over | 25 | 140 | 2.0 (-1.2 to 5.3) | 6.9 | 11.1 |
| Open, supine | 265 | 1399 | 1.3 (-0.1 to 2.6) | 8.8 | 12.3 |
| Laparoscopic or robotic, supine | 115 | 607 | 2.2 (0.4 to 3.9) | 7.3 | 12.1 |
| Other positions | 131 | 782 | -1.4 (-3.2 to 0.3) | 8.6 | 12.0 |
| Age under 45 | 99 | 504 | 0.8 (-0.7 to 2.5) | 6.8 | 11.1 |
| Age 45-59 | 173 | 962 | 0.7 (-0.7 to 2.3) | 7.5 | 11.6 |
| Age 60-69 | 154 | 884 | 1.1 (-0.7 to 2.9) | 9.4 | 12.3 |
| Age 70 and over | 85 | 438 | 0.4 (-2.4 to 3.2) | 10.5 | 14.1 |

Sensitivity stopping rule, all patients: 0.2 (-0.6 to 1.0) mmHg.

By time after propofol, all patients: before 10 min 0.7 (-0.3 to 1.6); from 10 min 1.4 (0.2 to 2.9) mmHg.

Compared with model MAP when each reading appears, all patients: 0.0 (-0.9 to 0.9) mmHg.

5-fold stratified fold means: 1.7, 0.1, 0.8, 0.0, 1.5 mmHg (mean 0.8, SD 0.8).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Recorded | Model | Mean err, unstopped (mmHg) | Mean err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 331 | -18% (-24 to -9) | -18% (-20 to -15) | -0.6 (-1.9 to 0.9) | -0.6 (-2.1 to 0.6) |
| 2-5 min | 487 | -22% (-30 to -13) | -19% (-25 to -11) | 4.4 (3.0 to 5.8) | 3.7 (2.3 to 5.1) |
| 5-10 min | 461 | -25% (-34 to -14) | -20% (-26 to -13) | 3.8 (2.3 to 5.2) | 0.9 (-0.8 to 2.7) |
| 6-10 min | 446 | -26% (-34 to -16) | -21% (-27 to -14) | 4.0 (2.5 to 5.4) | 0.7 (-1.1 to 2.4) |
| lowest in 10 min | 510 | -33% (-40 to -25) | -26% (-29 to -22) | - | - |
| 10 min before incision | 441 | -29% (-37 to -21) | -26% (-31 to -21) | - | - |

Change in MAP from pre-induction, all readings without stopping, patients aged 70 and over, median (IQR):

| Measure | Patients | Recorded | Model | Mean err, unstopped (mmHg) | Mean err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 50 | -17% (-24 to -6) | -19% (-21 to -16) | -2.5 (-6.7 to 2.1) | -2.5 (-6.7 to 1.6) |
| 2-5 min | 81 | -26% (-32 to -16) | -22% (-27 to -15) | 3.9 (0.2 to 7.2) | 3.9 (-0.7 to 8.0) |
| 5-10 min | 77 | -27% (-39 to -12) | -24% (-28 to -19) | 1.2 (-3.4 to 6.0) | -2.7 (-8.9 to 3.2) |
| 6-10 min | 71 | -30% (-38 to -18) | -25% (-29 to -21) | 2.3 (-1.7 to 6.4) | -0.7 (-6.1 to 4.5) |
| lowest in 10 min | 85 | -37% (-45 to -26) | -29% (-32 to -25) | - | - |
| 10 min before incision | 69 | -32% (-39 to -24) | -31% (-34 to -27) | - | - |

ECG HR error 3-10 minutes after propofol, untreated: per-patient median 1.6 (0.3 to 2.8), n=281; highest 30-s median -1.6 (-3.4 to 0.3), n=281 bpm.

## Surgery

Untreated patients, from 15 minutes after incision to the end of surgery (arterial MAP used when recorded; rise is from the last 10 minutes before incision to surgery):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) | Recorded rise, mmHg | Model rise, mmHg |
|---|---:|---|---|---|---|
| All untreated | 182 | -1.1 (-2.9 to 0.7) | -0.6 (-2.3 to 1.0) | 11.0 (9.5 to 12.7) | 11.2 (10.7 to 11.8) |
| Open, supine | 91 | 1.4 (-1.0 to 3.6) | 2.2 (-0.0 to 4.6) | 10.1 (8.0 to 12.3) | 11.3 (10.6 to 12.1) |
| Laparoscopic or robotic, supine | 28 | -7.5 (-10.6 to -4.3) | -6.0 (-10.0 to -1.8) | 16.9 (12.8 to 20.7) | 11.1 (9.6 to 12.7) |
| Other positions | 63 | -1.9 (-5.0 to 1.1) | -2.1 (-5.1 to 0.8) | 9.8 (6.9 to 12.8) | 11.1 (10.2 to 12.0) |

Exclusions:

- delivery history starts too late for induction: 6
- incomplete input history: 378
- infusion rate and volume disagree by more than five percent or 0.5 mL: 257
- insufficient HR before induction: 3
- invalid or absent remifentanil delivery: 1
- invalid or insufficient propofol delivery: 1
- less than five minutes from induction to incision: 1
- less than thirty seconds of zero delivery before induction: 63
- no cuff MAP within 15 minutes before induction: 106
- no cuff reading between induction and incision: 9
- propofol delivery began before recording: 120
- recorded volatile or nitrous oxide exposure: 208

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.
