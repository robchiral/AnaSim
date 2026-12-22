# VitalDB bolus induction with sevoflurane

Generated 2026-12-19.

20-s propofol bolus inferred from measured BIS shifted +30 s, with fentanyl 2 min earlier and recorded inspired sevoflurane and remifentanil across ASA 1-3 cases, passing preop Hb (134/136), CrCl (135/136), and type 2 diabetes status. Pre-intubation bag-mask ventilation starts once Primus plateau pressure reaches 8 cmH₂O and TV reaches 150 mL, median 95 s in 124/136 cases, and pauses for laryngoscopy stimulation 30 s before mechanical ventilator onset. ETT ventilation replays recorded VT, RR, and PEEP, median 5 cmH₂O, starting at Primus ventilator onset, median 202 s, detected in 136/136 cases with a 210 s fallback. Pre-incision cuff MAP uses the preceding 40-s mean and stops at `MAP < 65`, `SAP < 90`, or `HR < 45`. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 993. Retained: 136 (80 with fentanyl, 51 with remifentanil).

| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |
|---|---:|---:|---|---:|---:|
| All patients | 136 | 753 | -1.0 (-2.7 to 0.6) | 7.5 | 14.9 |
| Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, ASA 1-2, normotensive, BMI ≤ 32) | 29 | 168 | 0.8 (-2.3 to 3.4) | 6.1 | 14.4 |
| No vasoactive drug | 57 | 388 | -3.4 (-5.8 to -0.7) | 7.5 | 15.6 |
| Vasoactive-treated | 79 | 365 | 1.1 (-1.2 to 3.1) | 7.2 | 14.1 |
| Normotensive | 100 | 607 | -2.1 (-4.2 to -0.2) | 7.8 | 15.4 |
| Hypertensive | 36 | 146 | 2.6 (-0.3 to 5.7) | 5.6 | 12.5 |
| ASA 1-2 | 128 | 717 | -1.1 (-3.1 to 0.6) | 7.6 | 15.1 |
| ASA 3 | 8 | 36 | 2.2 (-2.6 to 6.7) | 3.0 | 11.6 |
| BMI under 30 | 127 | 702 | -0.8 (-2.5 to 1.1) | 7.5 | 15.0 |
| BMI 30 and over | 9 | 51 | -4.1 (-10.6 to 2.2) | 6.7 | 14.3 |
| Open, supine | 45 | 261 | 1.2 (-1.1 to 3.7) | 5.6 | 14.4 |
| Laparoscopic or robotic, supine | 43 | 215 | -1.6 (-4.6 to 1.8) | 7.5 | 15.1 |
| Other positions | 48 | 277 | -2.6 (-5.8 to 0.6) | 8.5 | 15.2 |
| Age under 45 | 23 | 129 | -0.8 (-4.9 to 3.5) | 6.9 | 14.6 |
| Age 45-59 | 60 | 342 | -1.8 (-4.7 to 0.7) | 8.0 | 14.8 |
| Age 60-69 | 36 | 183 | -2.1 (-5.5 to 1.1) | 7.1 | 15.5 |
| Age 70 and over | 17 | 99 | 3.7 (0.0 to 7.4) | 4.8 | 14.8 |

By time after propofol, all patients: before 10 min -1.5 (-3.3 to 0.2); from 10 min 1.2 (-2.3 to 4.1) mmHg.

Fivefold stratified fold means: -1.4, 1.8, -0.4, -2.3, -2.7 mmHg (mean -1.0, SD 1.8).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 86 | -17% (-25 to -6) | -15% (-18 to -12) | -1.0 (-3.7 to 2.0) | -1.1 (-4.8 to 1.6) |
| 2-5 min | 123 | -15% (-25 to -5) | -15% (-20 to -6) | -1.4 (-4.4 to 1.5) | -0.9 (-3.5 to 2.0) |
| 5-10 min | 94 | -16% (-27 to -4) | -16% (-19 to -10) | -0.3 (-3.9 to 3.4) | -2.3 (-6.8 to 2.3) |
| 6-10 min | 90 | -22% (-29 to -8) | -16% (-19 to -11) | 1.1 (-2.6 to 4.7) | -1.2 (-6.3 to 3.4) |
| lowest in 10 min | 136 | -29% (-36 to -20) | -20% (-26 to -17) | - | - |
| 10 min before incision | 82 | -27% (-32 to -18) | -22% (-26 to -18) | - | - |

End-tidal sevoflurane before incision, median: measured 1.60 vol%, predicted 1.61 vol% (n=127).

End-tidal sevoflurane surgery, median: measured 1.90 vol%, predicted 1.97 vol% (n=124).

ECG HR error (predicted minus measured, per-patient medians, without vasoactive drugs): 0-5 min 0.9 (-1.1 to 3.1), n=57; 5-10 min -2.7 (-6.1 to 0.8), n=57; 10 min to incision 2.2 (-0.2 to 5.1), n=56 bpm.

## Surgery

Primary cohort: patients without vasoactive drugs and with BIS-timed induction, from 15 min after incision to the end of surgery. Arterial catheter MAP is used when recorded:

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All without vasoactive drugs | 48 | -1.2 (-5.2 to 2.9) | 1.7 (-1.3 to 4.8) |
| Open, supine | 16 | 5.4 (-1.7 to 12.4) | 6.5 (-0.6 to 13.0) |
| Laparoscopic or robotic, supine | 7 | -2.4 (-8.6 to 5.9) | -3.7 (-8.6 to 0.7) |
| Other positions | 25 | -5.2 (-11.3 to 1.0) | 0.1 (-4.0 to 3.7) |

Extended surgery cohort without vasoactive drugs: adds cases that have a BIS track without a pre-induction BIS fall, replayed from pre-sevoflurane baseline (n=171, +123 added):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All without vasoactive drugs | 171 | -1.6 (-3.8 to 0.5) | 2.2 (0.1 to 4.1) |
| Open, supine | 54 | 0.4 (-3.6 to 4.5) | 2.5 (-0.9 to 5.9) |
| Laparoscopic or robotic, supine | 51 | -2.8 (-6.6 to 1.8) | -1.5 (-4.3 to 1.7) |
| Other positions | 66 | -2.4 (-6.3 to 0.8) | 4.7 (1.6 to 8.2) |

Exclusions: delivery replay outside recorded interval: 84; incomplete input history: 203; insufficient HR before induction: 1; insufficient or invalid sevoflurane: 3; less than five minutes from induction to incision: 7; model BIS does not fall below 60: 10; nitrous oxide exposure: 6; no BIS fall from awake values: 493; no cuff MAP within 15 minutes before induction: 20; no valid BIS: 25; sevoflurane before induction: 5.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
