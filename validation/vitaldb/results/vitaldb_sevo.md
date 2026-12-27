# VitalDB bolus induction with sevoflurane

Generated 2026-12-27.

20-s propofol bolus inferred from measured BIS shifted +30 s, with fentanyl 2 min earlier and recorded inspired sevoflurane and remifentanil across ASA 1-3 cases, passing preop Hb (134/136), CrCl (135/136), and type 2 diabetes status. Pre-intubation bag-mask ventilation starts once Primus plateau pressure reaches 8 cmH₂O and TV reaches 150 mL, median 95 s in 124/136 cases, and pauses for laryngoscopy stimulation 30 s before mechanical ventilator onset. ETT ventilation replays recorded VT, RR, and PEEP, median 5 cmH₂O, starting at Primus ventilator onset, median 202 s, detected in 136/136 cases with a 210 s fallback. Pre-incision cuff MAP uses the preceding 40-s mean and stops at `MAP < 65`, `SAP < 90`, or `HR < 45`. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 993. Retained: 136 (80 with fentanyl, 51 with remifentanil).

| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |
|---|---:|---:|---|---:|---:|
| All patients | 136 | 753 | 0.0 (-1.7 to 1.6) | 7.5 | 15.0 |
| Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, ASA 1-2, normotensive, BMI ≤ 32) | 29 | 168 | 1.6 (-1.6 to 4.3) | 6.0 | 14.6 |
| No vasoactive drug | 57 | 388 | -2.3 (-4.7 to 0.3) | 7.7 | 15.7 |
| Vasoactive-treated | 79 | 365 | 2.0 (-0.3 to 4.0) | 7.0 | 14.2 |
| Normotensive | 100 | 607 | -1.2 (-3.3 to 0.7) | 7.7 | 15.5 |
| Hypertensive | 36 | 146 | 3.8 (1.1 to 6.9) | 5.4 | 12.7 |
| ASA 1-2 | 128 | 717 | -0.2 (-2.1 to 1.6) | 7.6 | 15.2 |
| ASA 3 | 8 | 36 | 4.1 (-0.8 to 7.5) | 0.0 | 11.7 |
| BMI under 30 | 127 | 702 | 0.2 (-1.6 to 2.1) | 7.5 | 15.1 |
| BMI 30 and over | 9 | 51 | -3.1 (-9.7 to 3.1) | 7.0 | 14.2 |
| Open, supine | 45 | 261 | 2.3 (-0.1 to 4.8) | 5.7 | 14.7 |
| Laparoscopic or robotic, supine | 43 | 215 | -0.6 (-3.5 to 2.8) | 7.3 | 15.2 |
| Other positions | 48 | 277 | -1.7 (-4.9 to 1.5) | 8.6 | 15.2 |
| Age under 45 | 23 | 129 | -1.0 (-5.0 to 3.1) | 6.3 | 14.7 |
| Age 45-59 | 60 | 342 | -1.0 (-3.9 to 1.5) | 7.8 | 14.9 |
| Age 60-69 | 36 | 183 | -0.8 (-4.2 to 2.3) | 7.0 | 15.5 |
| Age 70 and over | 17 | 99 | 6.1 (2.3 to 9.6) | 4.5 | 15.3 |

By time after propofol, all patients: before 10 min -0.6 (-2.4 to 1.1); from 10 min 2.7 (-0.8 to 5.7) mmHg.

Fivefold stratified fold means: -0.5, 2.9, 0.7, -1.3, -1.7 mmHg (mean 0.0, SD 1.9).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 86 | -17% (-25 to -6) | -15% (-18 to -12) | -0.8 (-3.5 to 2.2) | -0.9 (-4.4 to 1.8) |
| 2-5 min | 123 | -15% (-25 to -5) | -13% (-20 to -5) | -0.5 (-3.4 to 2.5) | -0.1 (-2.7 to 2.9) |
| 5-10 min | 94 | -16% (-27 to -4) | -13% (-17 to -8) | 1.5 (-2.2 to 5.2) | -0.6 (-5.2 to 4.1) |
| 6-10 min | 90 | -22% (-29 to -8) | -14% (-18 to -9) | 2.9 (-0.9 to 6.5) | 0.7 (-4.5 to 5.3) |
| lowest in 10 min | 136 | -29% (-36 to -20) | -20% (-24 to -17) | - | - |
| 10 min before incision | 82 | -27% (-32 to -18) | -21% (-24 to -17) | - | - |

End-tidal sevoflurane before incision, median: measured 1.60 vol%, predicted 1.58 vol% (n=127).

End-tidal sevoflurane surgery, median: measured 1.90 vol%, predicted 1.93 vol% (n=124).

ECG HR error (predicted minus measured, per-patient medians, without vasoactive drugs): 0-5 min -0.1 (-2.0 to 2.0), n=57; 5-10 min -2.4 (-5.7 to 1.0), n=57; 10 min to incision 2.8 (0.4 to 5.7), n=56 bpm.

## Surgery

Primary cohort: patients without vasoactive drugs and with BIS-timed induction, from 15 min after incision to the end of surgery. Arterial catheter MAP is used when recorded:

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All without vasoactive drugs | 48 | -0.2 (-4.3 to 4.1) | 2.1 (-0.9 to 5.2) |
| Open, supine | 16 | 6.7 (-0.6 to 14.0) | 6.9 (-0.4 to 13.3) |
| Laparoscopic or robotic, supine | 7 | -1.2 (-7.3 to 7.0) | -3.4 (-8.2 to 0.9) |
| Other positions | 25 | -4.4 (-10.6 to 1.8) | 0.5 (-3.6 to 4.1) |

Extended surgery cohort without vasoactive drugs: adds cases that have a BIS track without a pre-induction BIS fall, replayed from pre-sevoflurane baseline (n=171, +123 added):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All without vasoactive drugs | 171 | -0.6 (-2.8 to 1.5) | 2.5 (0.5 to 4.4) |
| Open, supine | 54 | 1.5 (-2.6 to 5.5) | 2.9 (-0.6 to 6.2) |
| Laparoscopic or robotic, supine | 51 | -1.7 (-5.4 to 3.0) | -1.1 (-3.9 to 2.0) |
| Other positions | 66 | -1.6 (-5.6 to 1.7) | 5.0 (1.9 to 8.5) |

Exclusions: delivery replay outside recorded interval: 84; incomplete input history: 203; insufficient or invalid sevoflurane: 3; less than five minutes from induction to incision: 7; model BIS does not fall below 60: 10; nitrous oxide exposure: 6; no BIS fall from awake values: 493; no cuff MAP within 15 minutes before induction: 21; no valid BIS: 25; sevoflurane before induction: 5.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
