# VitalDB TIVA hemodynamics

Generated 2026-12-27.

Propofol-remifentanil pump replays across ASA 1-3 cases, passing recorded preop Hb (502/511), CrCl (499/511), and type 2 diabetes status; positioning and pneumoperitoneum are not modeled. Pre-intubation bag-mask ventilation starts once Primus plateau pressure reaches 8 cmH₂O and TV reaches 150 mL, median 115 s in 444/511 cases, and pauses for laryngoscopy stimulation 30 s before mechanical ventilator onset. ETT ventilation replays recorded VT, RR, and PEEP, median 0 cmH₂O, starting at Primus ventilator onset, median 223 s, detected in 505/511 cases with a 240 s fallback. Pre-incision cuff MAP uses the preceding 40-s mean and stops at `MAP < 65`, `SAP < 90`, or `HR < 45` (sensitivity 70, 100, and 45). Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 1664. Retained: 511.

## From propofol to incision

| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |
|---|---:|---:|---|---:|---:|
| All patients | 511 | 2788 | 0.1 (-0.8 to 1.1) | 8.3 | 11.4 |
| Legacy core (general surgery, ASA 1-2, normotensive, weight ≤ 100 kg, BMI ≤ 32) | 330 | 1733 | 0.1 (-1.1 to 0.9) | 7.8 | 11.1 |
| No vasoactive drug | 282 | 1772 | -1.9 (-3.0 to -0.8) | 7.9 | 10.9 |
| Vasoactive-treated | 229 | 1016 | 2.7 (1.3 to 4.1) | 8.1 | 12.2 |
| Normotensive | 370 | 1949 | -0.3 (-1.2 to 0.7) | 7.9 | 11.1 |
| Hypertensive | 141 | 839 | 1.0 (-0.8 to 2.9) | 9.4 | 12.1 |
| ASA 1-2 | 470 | 2593 | 0.1 (-0.7 to 1.0) | 8.2 | 11.4 |
| ASA 3 | 41 | 195 | -0.2 (-4.2 to 3.8) | 10.3 | 11.2 |
| BMI under 30 | 486 | 2648 | 0.0 (-0.9 to 0.9) | 8.4 | 11.4 |
| BMI 30 and over | 25 | 140 | 1.1 (-2.1 to 4.1) | 6.4 | 10.7 |
| Open, supine | 265 | 1399 | 0.2 (-1.0 to 1.4) | 8.3 | 11.4 |
| Laparoscopic or robotic, supine | 115 | 607 | 1.6 (-0.2 to 3.3) | 7.3 | 11.0 |
| Other positions | 131 | 782 | -1.5 (-3.3 to 0.2) | 9.0 | 11.7 |
| Age under 45 | 99 | 504 | -1.3 (-2.8 to 0.5) | 7.3 | 10.1 |
| Age 45-59 | 173 | 962 | -0.6 (-1.9 to 0.7) | 7.2 | 10.8 |
| Age 60-69 | 154 | 884 | 0.9 (-0.9 to 2.6) | 9.1 | 11.7 |
| Age 70 and over | 85 | 438 | 1.7 (-1.0 to 4.3) | 10.0 | 13.4 |

Sensitivity stopping rule, all patients: -0.2 (-1.0 to 0.7) mmHg.

By time after propofol, all patients: before 10 min -0.1 (-1.0 to 0.9); from 10 min 1.0 (-0.2 to 2.4) mmHg.

Compared with predicted MAP when each reading appears, all patients: -1.0 (-1.8 to -0.0) mmHg.

Fivefold stratified fold means: 0.6, -0.3, 0.3, -0.4, 0.3 mmHg (mean 0.1, SD 0.4).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 331 | -18% (-24 to -9) | -16% (-19 to -14) | 0.4 (-0.9 to 1.8) | 0.3 (-1.1 to 1.6) |
| 2-5 min | 487 | -22% (-30 to -13) | -21% (-24 to -16) | 1.3 (0.1 to 2.6) | 1.4 (-0.1 to 2.7) |
| 5-10 min | 461 | -25% (-34 to -14) | -22% (-26 to -17) | 1.6 (0.2 to 2.8) | -1.0 (-2.6 to 0.6) |
| 6-10 min | 446 | -26% (-34 to -16) | -23% (-27 to -18) | 2.2 (0.8 to 3.6) | -0.8 (-2.4 to 0.9) |
| lowest in 10 min | 510 | -33% (-40 to -25) | -26% (-29 to -22) | - | - |
| 10 min before incision | 441 | -29% (-37 to -21) | -27% (-32 to -23) | - | - |

Change in MAP from pre-induction, all readings without stopping, patients aged 70 and over, median (IQR):

| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 50 | -17% (-24 to -6) | -16% (-18 to -14) | -0.4 (-4.5 to 3.8) | -0.4 (-4.7 to 3.7) |
| 2-5 min | 81 | -26% (-32 to -16) | -22% (-25 to -17) | 4.1 (0.8 to 6.9) | 4.4 (0.3 to 8.1) |
| 5-10 min | 77 | -27% (-39 to -12) | -22% (-26 to -19) | 2.2 (-2.2 to 6.6) | -1.5 (-7.3 to 4.1) |
| 6-10 min | 71 | -30% (-38 to -18) | -24% (-28 to -20) | 3.8 (-0.1 to 7.5) | 1.0 (-4.0 to 6.1) |
| lowest in 10 min | 85 | -37% (-45 to -26) | -27% (-30 to -23) | - | - |
| 10 min before incision | 69 | -32% (-39 to -24) | -30% (-34 to -26) | - | - |

ECG HR error 3-10 minutes after propofol, without vasoactive drugs: per-patient median 0.0 (-1.2 to 1.3), n=281; highest 30-s median -6.9 (-8.7 to -5.2), n=281 bpm.

## Surgery

Patients without vasoactive drugs, from 15 minutes after incision to the end of surgery. Arterial catheter MAP is used when recorded, and the rise compares surgery against the window from 10 minutes after propofol onset to incision:

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) | Measured rise, mmHg | Predicted rise, mmHg |
|---|---:|---|---|---|---|
| All without vasoactive drugs | 182 | -2.4 (-4.0 to -0.6) | 0.1 (-1.6 to 1.7) | 11.0 (9.5 to 12.7) | 10.9 (10.5 to 11.4) |
| Open, supine | 91 | 0.1 (-2.1 to 2.1) | 2.8 (0.5 to 5.2) | 10.1 (8.0 to 12.3) | 10.8 (10.2 to 11.5) |
| Laparoscopic or robotic, supine | 28 | -8.8 (-11.9 to -5.7) | -5.3 (-9.3 to -1.3) | 16.9 (12.8 to 20.7) | 10.7 (9.4 to 12.1) |
| Other positions | 63 | -3.0 (-5.9 to -0.1) | -1.4 (-4.4 to 1.4) | 9.8 (6.9 to 12.8) | 11.1 (10.3 to 11.8) |

Exclusions: delivery history starts too late for induction: 6; incomplete input history: 378; infusion rate and volume disagree by more than five percent or 0.5 mL: 257; insufficient HR before induction: 3; invalid or absent remifentanil delivery: 1; invalid or insufficient propofol delivery: 1; less than five minutes from induction to incision: 1; less than thirty seconds of zero delivery before induction: 63; no cuff MAP within 15 minutes before induction: 106; no cuff reading between induction and incision: 9; propofol delivery began before recording: 120; recorded volatile or nitrous oxide exposure: 208.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
