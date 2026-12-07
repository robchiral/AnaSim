# VitalDB bolus induction with sevoflurane

Generated 2026-12-07.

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
| All patients | 136 | 753 | -1.7 (-3.5 to -0.1) | 7.5 | 15.2 |
| Legacy core (open supine, age ≤ 70, ASA 1-2, normotensive, BMI ≤ 32) | 29 | 168 | -0.0 (-3.0 to 2.6) | 5.8 | 14.2 |
| Untreated | 57 | 388 | -4.4 (-6.8 to -1.8) | 7.5 | 15.9 |
| Pressor-treated | 79 | 365 | 0.6 (-1.7 to 2.5) | 7.0 | 14.3 |
| Normotensive | 100 | 607 | -3.0 (-5.1 to -1.0) | 7.6 | 15.6 |
| Hypertensive | 36 | 146 | 2.3 (-0.8 to 5.5) | 5.8 | 13.0 |
| ASA 1-2 | 128 | 717 | -1.8 (-3.8 to -0.1) | 7.6 | 15.3 |
| ASA 3 | 8 | 36 | 0.9 (-3.9 to 5.7) | 3.6 | 11.4 |
| BMI under 30 | 127 | 702 | -1.5 (-3.3 to 0.4) | 7.5 | 15.2 |
| BMI 30 and over | 9 | 51 | -4.9 (-11.4 to 1.2) | 6.4 | 14.7 |
| Open, supine | 45 | 261 | 0.4 (-2.0 to 2.8) | 5.4 | 14.3 |
| Laparoscopic or robotic, supine | 43 | 215 | -2.4 (-5.5 to 1.1) | 7.5 | 15.6 |
| Other positions | 48 | 277 | -3.3 (-6.5 to 0.0) | 8.7 | 15.6 |
| Age under 45 | 23 | 129 | -1.7 (-5.8 to 2.7) | 6.8 | 14.7 |
| Age 45-59 | 60 | 342 | -2.6 (-5.5 to -0.1) | 8.0 | 15.0 |
| Age 60-69 | 36 | 183 | -2.7 (-6.2 to 0.5) | 7.0 | 15.9 |
| Age 70 and over | 17 | 99 | 2.8 (-0.9 to 6.3) | 4.9 | 14.9 |

By time after propofol, all patients: before 10 min -2.3 (-4.2 to -0.6); from 10 min 1.0 (-2.5 to 3.9) mmHg.

5-fold stratified fold means: -2.3, 1.1, -0.9, -2.6, -3.9 mmHg (mean -1.7, SD 1.9).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Recorded | Model | Mean err, unstopped (mmHg) | Mean err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 86 | -17% (-25 to -6) | -16% (-19 to -12) | -1.6 (-4.3 to 1.5) | -1.6 (-5.4 to 1.1) |
| 2-5 min | 123 | -15% (-25 to -5) | -16% (-21 to -8) | -2.9 (-5.9 to 0.1) | -2.1 (-4.9 to 1.0) |
| 5-10 min | 94 | -16% (-27 to -4) | -16% (-20 to -10) | -1.1 (-4.8 to 2.5) | -3.1 (-7.5 to 1.5) |
| 6-10 min | 90 | -22% (-29 to -8) | -17% (-20 to -11) | 0.1 (-3.5 to 3.7) | -2.0 (-7.1 to 2.7) |
| lowest in 10 min | 136 | -29% (-36 to -20) | -21% (-26 to -18) | - | - |
| 10 min before incision | 82 | -27% (-32 to -18) | -23% (-27 to -19) | - | - |

End-tidal sevoflurane before incision, median: recorded 1.60%, model 1.67% (n=127).

End-tidal sevoflurane surgery, median: recorded 1.90%, model 2.03% (n=124).

ECG HR error (model minus recorded, per-patient medians, untreated): 0-5 min -0.2 (-2.1 to 1.8), n=57; 5-10 min -3.8 (-7.1 to -0.2), n=57; 10 min to incision 2.2 (-0.2 to 5.1), n=56 bpm.

## Surgery

Primary cohort (untreated patients with BIS-timed induction, from 15 min after incision to end of surgery; arterial MAP used when recorded):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All untreated | 48 | 0.4 (-3.9 to 4.7) | 2.6 (-0.4 to 5.7) |
| Open, supine | 16 | 6.6 (-1.1 to 14.6) | 7.1 (-0.6 to 13.7) |
| Laparoscopic or robotic, supine | 7 | 0.2 (-7.1 to 9.1) | -2.9 (-7.8 to 1.6) |
| Other positions | 25 | -3.5 (-10.0 to 3.1) | 1.3 (-2.8 to 4.9) |

Extended untreated surgery cohort (including cases without pre-induction BIS fall, replayed from pre-sevoflurane baseline; n=171, +123 added):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All untreated | 171 | -0.5 (-2.7 to 1.8) | 3.0 (1.0 to 5.0) |
| Open, supine | 54 | 1.9 (-2.3 to 6.2) | 3.3 (-0.2 to 6.7) |
| Laparoscopic or robotic, supine | 51 | -2.0 (-6.1 to 2.8) | -0.6 (-3.4 to 2.6) |
| Other positions | 66 | -1.3 (-5.3 to 1.9) | 5.6 (2.4 to 9.1) |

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
