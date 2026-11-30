# VitalDB TIVA hemodynamics

Generated 2026-11-30.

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
| All patients | 511 | 2788 | 1.0 (0.0 to 1.9) | 8.1 | 12.5 |
| Legacy core (GenSurg, ASA 1-2, normotensive, BMI ≤ 32) | 330 | 1733 | 1.3 (0.2 to 2.1) | 7.6 | 12.2 |
| Untreated | 282 | 1772 | -0.7 (-1.8 to 0.3) | 7.7 | 11.9 |
| Pressor-treated | 229 | 1016 | 3.3 (2.0 to 4.7) | 7.9 | 13.5 |
| Normotensive | 370 | 1949 | 0.9 (-0.0 to 1.8) | 7.7 | 12.2 |
| Hypertensive | 141 | 839 | 1.4 (-0.5 to 3.2) | 8.9 | 13.1 |
| ASA 1-2 | 470 | 2593 | 1.1 (0.2 to 2.0) | 7.9 | 12.5 |
| ASA 3 | 41 | 195 | 0.0 (-4.1 to 3.8) | 9.8 | 12.4 |
| BMI under 30 | 486 | 2648 | 0.9 (0.0 to 1.7) | 8.1 | 12.5 |
| BMI 30 and over | 25 | 140 | 3.3 (0.2 to 6.6) | 6.2 | 11.4 |
| Open, supine | 265 | 1399 | 1.4 (0.1 to 2.7) | 8.2 | 12.6 |
| Laparoscopic or robotic, supine | 115 | 607 | 2.2 (0.4 to 4.0) | 7.1 | 12.0 |
| Other positions | 131 | 782 | -0.8 (-2.6 to 0.9) | 8.3 | 12.6 |
| Age under 45 | 99 | 504 | 1.0 (-0.6 to 2.8) | 7.3 | 10.9 |
| Age 45-59 | 173 | 962 | 1.1 (-0.2 to 2.6) | 7.1 | 12.1 |
| Age 60-69 | 154 | 884 | 1.1 (-0.6 to 2.8) | 8.5 | 12.9 |
| Age 70 and over | 85 | 438 | 0.8 (-2.1 to 3.5) | 9.8 | 14.1 |

Sensitivity stopping rule, all patients: 0.5 (-0.4 to 1.3) mmHg.

By time after propofol, all patients: before 10 min 0.6 (-0.3 to 1.5); from 10 min 3.4 (2.1 to 4.8) mmHg.

Compared with model MAP when each reading appears, all patients: 0.1 (-0.7 to 1.0) mmHg.

5-fold stratified fold means: 2.0, 0.5, 0.9, 0.2, 1.5 mmHg (mean 1.0, SD 0.8).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Recorded | Model | Mean err, unstopped (mmHg) | Mean err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 331 | -18% (-24 to -9) | -16% (-19 to -14) | 0.6 (-0.7 to 2.2) | 0.6 (-0.9 to 1.9) |
| 2-5 min | 487 | -22% (-30 to -13) | -17% (-22 to -11) | 5.7 (4.4 to 7.1) | 5.5 (4.0 to 6.8) |
| 5-10 min | 461 | -25% (-34 to -14) | -24% (-28 to -20) | -0.4 (-1.8 to 0.9) | -2.9 (-4.5 to -1.3) |
| 6-10 min | 446 | -26% (-34 to -16) | -25% (-29 to -21) | -0.5 (-1.8 to 0.7) | -3.2 (-4.8 to -1.7) |
| lowest in 10 min | 510 | -33% (-40 to -25) | -26% (-29 to -22) | - | - |
| 10 min before incision | 441 | -29% (-37 to -21) | -26% (-29 to -22) | - | - |

Change in MAP from pre-induction, all readings without stopping, patients aged 70 and over, median (IQR):

| Measure | Patients | Recorded | Model | Mean err, unstopped (mmHg) | Mean err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 50 | -17% (-24 to -6) | -18% (-20 to -16) | -1.1 (-5.8 to 3.8) | -1.1 (-5.6 to 3.3) |
| 2-5 min | 81 | -26% (-32 to -16) | -21% (-24 to -15) | 5.0 (1.6 to 7.9) | 5.5 (1.4 to 9.5) |
| 5-10 min | 77 | -27% (-39 to -12) | -27% (-30 to -22) | -1.7 (-6.1 to 2.8) | -5.4 (-11.2 to 0.1) |
| 6-10 min | 71 | -30% (-38 to -18) | -28% (-31 to -25) | -0.5 (-4.1 to 3.2) | -3.1 (-8.0 to 1.7) |
| lowest in 10 min | 85 | -37% (-45 to -26) | -29% (-32 to -25) | - | - |
| 10 min before incision | 69 | -32% (-39 to -24) | -29% (-33 to -25) | - | - |

ECG HR error 3-10 minutes after propofol, untreated: per-patient median 0.5 (-0.7 to 1.8), n=281; highest 30-s median 2.5 (0.5 to 4.5), n=281 bpm.

## Surgery

Untreated patients, from 15 minutes after incision to the end of surgery (arterial MAP used when recorded; rise is from the last 10 minutes before incision to surgery):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) | Recorded rise, mmHg | Model rise, mmHg |
|---|---:|---|---|---|---|
| All untreated | 182 | 1.5 (-0.3 to 3.4) | 0.6 (-1.1 to 2.3) | 11.0 (9.5 to 12.7) | 11.6 (11.1 to 12.1) |
| Open, supine | 91 | 4.0 (1.7 to 6.3) | 3.5 (1.1 to 5.9) | 10.1 (8.0 to 12.3) | 11.9 (11.3 to 12.6) |
| Laparoscopic or robotic, supine | 28 | -5.9 (-9.1 to -2.7) | -5.1 (-8.7 to -1.2) | 16.9 (12.8 to 20.7) | 10.8 (9.6 to 12.1) |
| Other positions | 63 | 1.1 (-2.3 to 4.4) | -1.0 (-4.1 to 1.9) | 9.8 (6.9 to 12.8) | 11.5 (10.6 to 12.5) |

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
