# VitalDB bolus induction with sevoflurane

Generated 2026-12-18.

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
| All patients | 136 | 753 | -1.3 (-3.0 to 0.3) | 7.5 | 14.9 |
| Legacy core (open supine, age ≤ 70, ASA 1-2, normotensive, BMI ≤ 32) | 29 | 168 | 0.5 (-2.6 to 3.1) | 6.0 | 14.3 |
| Untreated | 57 | 388 | -3.7 (-6.0 to -1.0) | 7.5 | 15.6 |
| Pressor-treated | 79 | 365 | 0.8 (-1.5 to 2.8) | 7.2 | 14.1 |
| Normotensive | 100 | 607 | -2.4 (-4.5 to -0.5) | 7.7 | 15.4 |
| Hypertensive | 36 | 146 | 2.3 (-0.6 to 5.5) | 5.6 | 12.6 |
| ASA 1-2 | 128 | 717 | -1.4 (-3.4 to 0.3) | 7.6 | 15.1 |
| ASA 3 | 8 | 36 | 2.0 (-2.9 to 6.4) | 2.9 | 11.6 |
| BMI under 30 | 127 | 702 | -1.0 (-2.8 to 0.8) | 7.5 | 15.0 |
| BMI 30 and over | 9 | 51 | -4.4 (-10.8 to 1.9) | 6.7 | 14.4 |
| Open, supine | 45 | 261 | 0.9 (-1.4 to 3.5) | 5.6 | 14.4 |
| Laparoscopic or robotic, supine | 43 | 215 | -1.9 (-5.0 to 1.4) | 7.5 | 15.1 |
| Other positions | 48 | 277 | -2.9 (-6.0 to 0.3) | 8.5 | 15.2 |
| Age under 45 | 23 | 129 | -1.1 (-5.2 to 3.2) | 6.8 | 14.5 |
| Age 45-59 | 60 | 342 | -2.1 (-5.0 to 0.4) | 7.9 | 14.9 |
| Age 60-69 | 36 | 183 | -2.4 (-5.8 to 0.8) | 7.0 | 15.5 |
| Age 70 and over | 17 | 99 | 3.5 (-0.2 to 7.1) | 4.9 | 14.8 |

By time after propofol, all patients: before 10 min -1.8 (-3.6 to -0.1); from 10 min 1.1 (-2.3 to 4.0) mmHg.

5-fold stratified fold means: -1.7, 1.5, -0.7, -2.5, -3.1 mmHg (mean -1.3, SD 1.8).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Recorded | Model | Mean err, unstopped (mmHg) | Mean err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 86 | -17% (-25 to -6) | -16% (-19 to -12) | -1.4 (-4.1 to 1.6) | -1.5 (-5.1 to 1.3) |
| 2-5 min | 123 | -15% (-25 to -5) | -15% (-20 to -6) | -1.8 (-4.8 to 1.1) | -1.3 (-4.0 to 1.6) |
| 5-10 min | 94 | -16% (-27 to -4) | -16% (-19 to -10) | -0.5 (-4.2 to 3.2) | -2.6 (-7.0 to 2.0) |
| 6-10 min | 90 | -22% (-29 to -8) | -16% (-19 to -11) | 0.8 (-2.8 to 4.5) | -1.4 (-6.5 to 3.2) |
| lowest in 10 min | 136 | -29% (-36 to -20) | -21% (-26 to -17) | - | - |
| 10 min before incision | 82 | -27% (-32 to -18) | -22% (-26 to -18) | - | - |

End-tidal sevoflurane before incision, median: recorded 1.60%, model 1.61% (n=127).

End-tidal sevoflurane surgery, median: recorded 1.90%, model 1.97% (n=124).

ECG HR error (model minus recorded, per-patient medians, untreated): 0-5 min 1.1 (-0.9 to 3.2), n=57; 5-10 min -2.4 (-5.8 to 1.1), n=57; 10 min to incision 2.3 (-0.1 to 5.3), n=56 bpm.

## Surgery

Primary cohort (untreated patients with BIS-timed induction, from 15 min after incision to end of surgery; arterial MAP used when recorded):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All untreated | 48 | -1.2 (-5.3 to 2.8) | 2.0 (-1.0 to 5.1) |
| Open, supine | 16 | 5.4 (-1.7 to 12.4) | 6.7 (-0.6 to 13.1) |
| Laparoscopic or robotic, supine | 7 | -2.5 (-8.6 to 5.8) | -3.6 (-8.1 to 0.6) |
| Other positions | 25 | -5.1 (-11.3 to 1.0) | 0.5 (-3.5 to 4.1) |

Extended untreated surgery cohort (including cases without pre-induction BIS fall, replayed from pre-sevoflurane baseline; n=171, +123 added):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All untreated | 171 | -1.6 (-3.8 to 0.5) | 2.6 (0.6 to 4.4) |
| Open, supine | 54 | 0.4 (-3.6 to 4.4) | 2.7 (-0.7 to 6.0) |
| Laparoscopic or robotic, supine | 51 | -2.8 (-6.6 to 1.8) | -0.9 (-3.8 to 2.2) |
| Other positions | 66 | -2.4 (-6.3 to 0.8) | 5.1 (1.9 to 8.5) |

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
