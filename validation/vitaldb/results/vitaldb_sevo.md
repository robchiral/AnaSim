# VitalDB bolus induction with sevoflurane

Generated 2027-01-01.

20-s propofol bolus inferred from measured BIS shifted +30 s, with fentanyl 120 s earlier (pre-fentanyl baseline preferred: 79 pre-fentanyl, 41 fallback within -30 s) and recorded inspired sevoflurane and remifentanil across ASA 1-3 cases, passing preop Hb (256/259), CrCl (257/259), and type 2 diabetes status. Pre-intubation bag-mask ventilation starts once Primus plateau pressure reaches 8 cmH₂O and TV reaches 150 mL, median 95 s in 244/259 cases, and pauses for laryngoscopy stimulation 30 s before mechanical ventilator onset. ETT ventilation replays recorded VT, RR, and PEEP, median 5 cmH₂O, starting at Primus ventilator onset, median 202 s, detected in 256/259 cases with a 210 s fallback. Pre-incision cuff MAP uses the preceding 40-s mean and stops at `MAP < 65`, `SAP < 90`, or `HR < 45`. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 955. Retained: 259 (120 with fentanyl, 155 with remifentanil).

| Patients | n | Readings | Mean error, mmHg (95% CI) | Patient SD | Reading SD |
|---|---:|---:|---|---:|---:|
| All patients | 259 | 1409 | 1.1 (-0.3 to 2.5) | 9.3 | 13.3 |
| Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, ASA 1-2, normotensive, BMI ≤ 32) | 52 | 304 | 0.3 (-2.5 to 3.4) | 9.1 | 12.2 |
| No vasoactive drug | 85 | 582 | -2.2 (-4.6 to -0.0) | 9.3 | 13.0 |
| Vasoactive-treated | 174 | 827 | 2.9 (1.3 to 4.8) | 8.8 | 13.5 |
| Normotensive | 188 | 1057 | 0.2 (-1.5 to 1.8) | 9.4 | 13.3 |
| Hypertensive | 71 | 352 | 3.8 (1.3 to 6.5) | 8.5 | 13.1 |
| ASA 1-2 | 242 | 1331 | 0.7 (-0.6 to 2.1) | 9.2 | 13.3 |
| ASA 3 | 17 | 78 | 7.2 (1.5 to 12.9) | 9.2 | 13.5 |
| BMI under 30 | 249 | 1349 | 1.2 (-0.2 to 2.8) | 9.3 | 13.4 |
| BMI 30 and over | 10 | 60 | -1.0 (-7.2 to 5.0) | 8.9 | 9.5 |
| Open, supine | 83 | 489 | 2.2 (-0.4 to 5.0) | 9.5 | 12.7 |
| Laparoscopic or robotic, supine | 78 | 379 | 1.1 (-1.8 to 3.9) | 9.5 | 13.6 |
| Other positions | 98 | 541 | 0.2 (-1.9 to 2.4) | 9.0 | 13.5 |
| Age under 45 | 39 | 239 | 0.3 (-3.2 to 4.1) | 10.4 | 12.4 |
| Age 45-59 | 94 | 486 | 0.6 (-1.5 to 2.4) | 7.6 | 12.3 |
| Age 60-69 | 90 | 482 | 1.1 (-1.5 to 3.7) | 9.9 | 14.3 |
| Age 70 and over | 36 | 202 | 3.2 (-0.9 to 7.3) | 10.1 | 14.1 |

By time after propofol, all patients: before 10 min 0.7 (-0.6 to 2.1); from 10 min 3.3 (0.8 to 5.6) mmHg.

Fivefold stratified fold means: 0.0, 0.2, 1.2, 2.5, 1.6 mmHg (mean 1.1, SD 1.0).

Change in MAP from pre-induction, all readings without stopping, median (IQR):

| Measure | Patients | Measured | Predicted | Mean err, unstopped (mmHg) | Mean err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 180 | -17% (-26 to -7) | -14% (-17 to -12) | 1.5 (-0.6 to 3.4) | 1.4 (-0.4 to 3.4) |
| 2-5 min | 230 | -16% (-26 to -5) | -13% (-20 to -5) | 1.7 (-0.3 to 3.6) | 2.1 (0.1 to 4.3) |
| 5-10 min | 171 | -19% (-28 to -5) | -16% (-21 to -12) | 0.5 (-2.2 to 3.3) | -0.9 (-4.2 to 2.4) |
| 6-10 min | 157 | -20% (-30 to -8) | -17% (-21 to -13) | 0.9 (-2.3 to 3.8) | -0.8 (-4.2 to 3.0) |
| lowest in 10 min | 258 | -28% (-37 to -19) | -21% (-25 to -17) | - | - |
| 10 min before incision | 138 | -26% (-33 to -18) | -25% (-28 to -21) | - | - |

End-tidal sevoflurane before incision, median: measured 1.60 vol%, predicted 1.61 vol% (n=259).

End-tidal sevoflurane surgery, median: measured 1.90 vol%, predicted 1.94 vol% (n=253).

ECG HR error (predicted minus measured, per-patient medians, without vasoactive drugs): 0-5 min -1.8 (-3.2 to -0.5), n=85; 5-10 min -5.2 (-7.8 to -2.4), n=85; 10 min to incision 0.6 (-1.2 to 2.6), n=83 bpm.

## Surgery

Primary cohort: patients without vasoactive drugs and with BIS-timed induction, from 15 min after incision to the end of surgery. Arterial catheter MAP is used when recorded:

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All without vasoactive drugs | 83 | -1.3 (-4.2 to 1.8) | 0.6 (-1.6 to 3.0) |
| Open, supine | 28 | 0.8 (-3.9 to 6.0) | -0.1 (-4.6 to 5.1) |
| Laparoscopic or robotic, supine | 19 | 0.2 (-5.1 to 5.7) | 1.0 (-2.4 to 4.1) |
| Other positions | 36 | -3.7 (-8.2 to 0.9) | 0.9 (-2.5 to 4.1) |

Extended surgery cohort without vasoactive drugs: adds cases excluded only during induction (primarily missing BIS track/fall or pre-induction cuff readings), replayed from pre-sevoflurane baseline (n=236, +153 added):

| Procedure | n | MAP error, mmHg (95% CI) | HR error, bpm (95% CI) |
|---|---:|---|---|
| All without vasoactive drugs | 236 | -0.9 (-2.5 to 1.1) | 1.6 (0.1 to 3.2) |
| Open, supine | 83 | -0.0 (-3.1 to 3.5) | 2.1 (-0.3 to 4.5) |
| Laparoscopic or robotic, supine | 71 | -1.6 (-4.7 to 1.5) | -0.7 (-2.9 to 1.3) |
| Other positions | 82 | -1.1 (-4.3 to 2.1) | 3.1 (0.1 to 5.9) |

Exclusions: baseline measured after remifentanil onset: 6; incomplete input history: 11; insufficient HR before induction: 2; less than five minutes from induction to incision: 5; model BIS does not fall below 60: 8; nitrous oxide exposure: 3; no BIS fall from awake values: 475; no BIS track: 41; no cuff MAP within 15 minutes before induction: 57; no cuff reading between induction and incision: 1; no recorded opioid administration: 9; no valid BIS: 21; recorded desflurane exposure: 90; remifentanil delivery began before recording: 5; sevoflurane before induction: 3.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
