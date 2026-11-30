# VitalDB bolus induction with sevoflurane

Generated 2026-11-30.

## Methods

Propofol runs over 20 s, starting 30 s after the time at which model BIS would first fall below
60 when recorded BIS does. Fentanyl is given 2 minutes earlier. Recorded inspired sevoflurane and remifentanil
pumps are replayed, with sustained surgical stimulation from incision. Pre-intubation bag-mask ventilation starts from Primus airway pressure/TV (median 95 s, n=124/136), pausing for laryngoscopy/intubation stimulation 30 s before ETT mechanical ventilation with recorded VT, RR, and PEEP (median PEEP 5 cmH2O) starts at Primus ventilator onset (median 202 s, Primus-detected in 136/136; fallback 210 s).
Eligibility covers all unique-subject oral single-lumen general anesthetics inside AnaSim's
patient domain (ASA 1-3, normotensive and hypertensive), wiring recorded preop hemoglobin (134/136)
and Cockcroft-Gault CrCl (135/136).

From propofol to incision, each cuff reading is compared with model MAP averaged over the 40 s
before the reading appears. A patient's readings stop at the first one with MAP below 65 mmHg, SBP below 90, or
HR below 45. A likelihood fit with a patient offset and reading noise gives the mean error (model minus recorded),
with 95% intervals from 500 patient bootstrap resamples.

Eligible candidates: 993. Retained: 136 (80 with fentanyl, 51 with remifentanil).

| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |
|---|---:|---:|---|---:|---:|
| All patients | 136 | 753 | -4.2 (-6.2 to -2.3) | 8.2 | 16.0 |
| Legacy core (open supine, age ≤ 70, ASA 1-2, normotensive, BMI ≤ 32) | 29 | 168 | -3.1 (-6.4 to 0.2) | 6.9 | 14.5 |
| Untreated | 57 | 388 | -7.0 (-9.6 to -4.0) | 7.9 | 16.8 |
| Pressor-treated | 79 | 365 | -1.8 (-4.3 to 0.6) | 7.9 | 15.0 |
| Normotensive | 100 | 607 | -5.9 (-8.1 to -3.8) | 8.0 | 16.7 |
| Hypertensive | 36 | 146 | 1.3 (-2.2 to 4.9) | 7.3 | 12.6 |
| ASA 1-2 | 128 | 717 | -4.4 (-6.5 to -2.6) | 8.2 | 16.2 |
| ASA 3 | 8 | 36 | -0.3 (-5.8 to 5.9) | 6.3 | 10.8 |
| BMI under 30 | 127 | 702 | -4.0 (-6.1 to -1.9) | 8.3 | 16.0 |
| BMI 30 and over | 9 | 51 | -6.6 (-13.2 to 0.0) | 7.0 | 15.6 |
| Open, supine | 45 | 261 | -2.3 (-5.1 to 0.2) | 6.4 | 13.9 |
| Laparoscopic or robotic, supine | 43 | 215 | -5.4 (-9.1 to -1.4) | 8.3 | 17.3 |
| Other positions | 48 | 277 | -5.1 (-8.4 to -1.3) | 9.0 | 16.8 |
| Age under 45 | 23 | 129 | -2.9 (-7.5 to 2.2) | 8.6 | 15.3 |
| Age 45-59 | 60 | 342 | -5.1 (-8.2 to -2.3) | 8.4 | 16.3 |
| Age 60-69 | 36 | 183 | -5.7 (-9.4 to -1.8) | 7.3 | 17.3 |
| Age 70 and over | 17 | 99 | -0.0 (-4.1 to 3.8) | 6.4 | 13.3 |

By time after propofol, all patients: before 10 min -4.8 (-6.8 to -2.8); from 10 min -1.2 (-4.7 to 1.8) mmHg.

5-fold stratified fold means: -5.4, -1.3, -2.8, -5.0, -6.5 mmHg (mean -4.2, SD 2.1).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Recorded | Model | Mean err, unstopped (mmHg) | Mean err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 86 | -17% (-25 to -6) | -13% (-17 to -9) | 0.8 (-2.0 to 4.0) | 0.7 (-3.0 to 3.6) |
| 2-5 min | 123 | -15% (-25 to -5) | -17% (-22 to -12) | -4.9 (-8.0 to -2.0) | -3.4 (-6.2 to -0.1) |
| 5-10 min | 94 | -16% (-27 to -4) | -28% (-32 to -24) | -13.0 (-16.5 to -9.4) | -15.0 (-19.2 to -10.3) |
| 6-10 min | 90 | -22% (-29 to -8) | -30% (-32 to -25) | -12.0 (-15.4 to -8.5) | -14.1 (-19.0 to -9.4) |
| lowest in 10 min | 136 | -29% (-36 to -20) | -28% (-32 to -21) | - | - |
| 10 min before incision | 82 | -27% (-32 to -18) | -27% (-30 to -23) | - | - |

End-tidal sevoflurane before incision, median: recorded 1.60%, model 1.70% (n=127).

End-tidal sevoflurane surgery, median: recorded 1.90%, model 2.04% (n=124).

ECG HR error (model minus recorded, per-patient medians, untreated): 0-5 min 1.8 (-0.1 to 3.9), n=57; 5-10 min -3.7 (-7.2 to -0.1), n=57; 10 min to incision 4.1 (1.6 to 7.2), n=56 bpm.

## Surgery

Primary cohort (untreated patients with BIS-timed induction, from 15 min after incision to end of surgery; arterial MAP used when recorded):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All untreated | 48 | 0.6 (-4.2 to 5.1) | 0.1 (-3.0 to 3.2) |
| Open, supine | 16 | 6.7 (-1.6 to 14.9) | 5.0 (-2.1 to 11.3) |
| Laparoscopic or robotic, supine | 7 | -0.1 (-8.1 to 9.9) | -5.4 (-12.5 to 0.4) |
| Other positions | 25 | -3.2 (-9.9 to 3.9) | -1.6 (-5.7 to 2.0) |

Extended untreated surgery cohort (including cases without pre-induction BIS fall, replayed from pre-sevoflurane baseline; n=171, +123 added):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All untreated | 171 | 0.0 (-2.3 to 2.5) | 0.4 (-1.5 to 2.4) |
| Open, supine | 54 | 2.4 (-1.9 to 6.7) | 1.6 (-2.0 to 5.0) |
| Laparoscopic or robotic, supine | 51 | -1.7 (-5.9 to 3.2) | -3.4 (-6.5 to 0.1) |
| Other positions | 66 | -0.6 (-4.9 to 2.9) | 2.5 (-0.5 to 5.7) |

Exclusions:

- delivery replay outside recorded interval: 84
- incomplete input history: 203
- insufficient HR before induction: 1
- insufficient or invalid sevoflurane: 3
- less than five minutes from induction to incision: 7
- model BIS does not fall below 60: 10
- nitrous oxide exposure: 6
- no BIS fall from awake values: 493
- no cuff MAP within 15 minutes before induction: 20
- no valid BIS: 25
- sevoflurane before induction: 5

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.
