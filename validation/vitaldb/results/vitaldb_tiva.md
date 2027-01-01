# VitalDB TIVA hemodynamics

Generated 2027-01-01.

Propofol-remifentanil pump replays across ASA 1-3 cases, passing recorded preop Hb (932/945), CrCl (929/945), and type 2 diabetes status; positioning and pneumoperitoneum are not modeled. Pre-intubation bag-mask ventilation starts once Primus plateau pressure reaches 8 cmH₂O and TV reaches 150 mL, median 115 s in 828/945 cases, and pauses for laryngoscopy stimulation 30 s before mechanical ventilator onset. ETT ventilation replays recorded VT, RR, and PEEP, median 0 cmH₂O, starting at Primus ventilator onset, median 232 s, detected in 919/945 cases with a 240 s fallback. Pre-incision cuff MAP uses the preceding 40-s mean and stops at `MAP < 65`, `SAP < 90`, or `HR < 45` (sensitivity 70, 100, and 45). Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 1664. Retained: 945.

## From propofol to incision

| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |
|---|---:|---:|---|---:|---:|
| All patients | 945 | 5621 | 0.4 (-0.2 to 1.1) | 9.0 | 11.7 |
| Legacy core (general surgery, ASA 1-2, normotensive, weight ≤ 100 kg, BMI ≤ 32) | 601 | 3545 | 0.5 (-0.5 to 1.3) | 9.0 | 11.3 |
| No vasoactive drug | 504 | 3561 | -1.9 (-2.9 to -1.1) | 9.0 | 11.3 |
| Vasoactive-treated | 441 | 2060 | 3.2 (2.2 to 4.2) | 8.1 | 12.5 |
| Normotensive | 662 | 3899 | 0.3 (-0.5 to 1.2) | 9.1 | 11.4 |
| Hypertensive | 283 | 1722 | 0.6 (-0.8 to 1.9) | 8.8 | 12.4 |
| ASA 1-2 | 879 | 5206 | 0.5 (-0.1 to 1.2) | 8.9 | 11.7 |
| ASA 3 | 66 | 415 | -1.6 (-4.6 to 0.9) | 10.1 | 12.0 |
| BMI under 30 | 897 | 5344 | 0.3 (-0.3 to 1.1) | 9.1 | 11.6 |
| BMI 30 and over | 48 | 277 | 0.9 (-1.7 to 3.6) | 6.8 | 13.3 |
| Open, supine | 450 | 2515 | -0.1 (-1.1 to 0.8) | 8.8 | 12.0 |
| Laparoscopic or robotic, supine | 223 | 1395 | 2.4 (1.1 to 3.8) | 8.5 | 10.9 |
| Other positions | 272 | 1711 | -0.6 (-1.7 to 0.8) | 9.5 | 12.0 |
| Age under 45 | 191 | 1117 | -0.2 (-1.5 to 1.1) | 7.5 | 10.0 |
| Age 45-59 | 322 | 1924 | 0.5 (-0.6 to 1.6) | 8.8 | 11.1 |
| Age 60-69 | 280 | 1704 | 0.4 (-0.8 to 1.7) | 9.1 | 12.5 |
| Age 70 and over | 152 | 876 | 0.7 (-1.3 to 2.9) | 10.8 | 13.3 |

Sensitivity stopping rule, all patients: -0.0 (-0.7 to 0.7) mmHg.

By time after propofol, all patients: before 10 min 0.3 (-0.4 to 1.0); from 10 min 1.0 (-0.1 to 2.1) mmHg.

Compared with predicted MAP when each reading appears, all patients: -0.7 (-1.4 to -0.0) mmHg.

Fivefold stratified fold means: 0.3, 0.9, -0.8, 0.1, 1.3 mmHg (mean 0.4, SD 0.8).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 651 | -16% (-25 to -7) | -15% (-17 to -12) | 1.2 (0.1 to 2.2) | 1.2 (0.2 to 2.1) |
| 2-5 min | 894 | -21% (-30 to -12) | -20% (-23 to -16) | 1.8 (0.9 to 2.7) | 1.8 (1.0 to 2.8) |
| 5-10 min | 821 | -23% (-32 to -11) | -21% (-25 to -16) | 1.1 (-0.1 to 2.2) | -1.6 (-3.1 to -0.3) |
| 6-10 min | 775 | -24% (-34 to -13) | -21% (-26 to -17) | 1.7 (0.5 to 2.7) | -1.3 (-2.6 to 0.0) |
| lowest in 10 min | 941 | -32% (-40 to -24) | -24% (-27 to -21) | - | - |
| 10 min before incision | 722 | -29% (-37 to -21) | -26% (-31 to -22) | - | - |

Change in MAP from pre-induction, all readings without stopping, patients aged 70 and over, median (IQR):

| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 98 | -15% (-25 to -6) | -15% (-17 to -13) | 0.9 (-1.9 to 3.6) | 0.9 (-1.9 to 3.7) |
| 2-5 min | 142 | -23% (-31 to -13) | -20% (-23 to -16) | 3.5 (1.1 to 6.3) | 3.5 (0.5 to 6.4) |
| 5-10 min | 130 | -23% (-36 to -7) | -22% (-26 to -17) | -1.2 (-4.8 to 2.2) | -5.2 (-9.6 to -0.7) |
| 6-10 min | 117 | -27% (-38 to -12) | -24% (-27 to -20) | 0.8 (-2.7 to 4.1) | -3.2 (-7.5 to 0.8) |
| lowest in 10 min | 152 | -35% (-43 to -24) | -25% (-28 to -22) | - | - |
| 10 min before incision | 108 | -33% (-42 to -24) | -29% (-35 to -25) | - | - |

ECG HR error 3-10 minutes after propofol, without vasoactive drugs: per-patient median -0.0 (-0.9 to 0.8), n=503; highest 30-s median -8.1 (-9.3 to -7.0), n=503 bpm.

## Surgery

Patients without vasoactive drugs, from 15 minutes after incision to the end of surgery. Arterial catheter MAP is used when recorded, and the rise compares surgery against the window from 10 minutes after propofol onset to incision:

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) | Measured rise, mmHg | Predicted rise, mmHg |
|---|---:|---|---|---|---|
| All without vasoactive drugs | 378 | -3.0 (-4.1 to -1.6) | -0.7 (-2.0 to 0.6) | 11.0 (9.8 to 12.2) | 10.7 (10.3 to 11.0) |
| Open, supine | 167 | -0.4 (-2.3 to 1.7) | 2.1 (0.3 to 4.1) | 9.3 (7.6 to 11.0) | 10.7 (10.1 to 11.2) |
| Laparoscopic or robotic, supine | 75 | -6.5 (-9.2 to -3.7) | -5.4 (-7.9 to -3.0) | 15.3 (13.0 to 17.6) | 10.5 (9.7 to 11.4) |
| Other positions | 136 | -4.3 (-6.3 to -2.3) | -1.5 (-3.3 to 0.6) | 10.8 (8.8 to 12.6) | 10.8 (10.2 to 11.4) |

Exclusions: baseline measured after remifentanil onset: 131; delivery history starts too late for induction: 8; incomplete input history: 56; infusion rate and volume disagree by more than five percent or 0.5 mL: 18; insufficient HR before induction: 4; invalid or absent remifentanil delivery: 1; invalid or insufficient propofol delivery: 1; less than five minutes from induction to incision: 3; less than thirty seconds of zero delivery before induction: 63; no cuff MAP within 15 minutes before induction: 149; no cuff reading between induction and incision: 10; propofol delivery began before recording: 119; propofol rate and volume disagree in first 5 min: 4; propofol volume ramp-down during induction: 42; recorded volatile or nitrous oxide exposure: 74; remifentanil delivery began before recording: 36.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
