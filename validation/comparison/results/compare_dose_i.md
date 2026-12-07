# Head-to-head external simulator comparison on DOSE-I (opioid-free propofol sedation)

Generated 2026-12-07. Out-of-sample for all six simulator configurations.

## Methods

Replays identical propofol bolus trajectories (10-s pulses, zero opioids, no intubation
or surgical disturbance) across adult endoscopic and bronchoscopic sedation recordings
inside AnaSim's patient domain (excluding propofol extravasation `PARA`). Primary MAP
evaluation uses strict pre-drug NIBP (`t < 0 s`, n=65; VitalDB stopping rule
`MAP < 65`, `SBP < 90`, or `HR < 45` plus unstopped sensitivity). ECG HR is evaluated
across all subjects with pre-drug HR (n=159). Confidence intervals use 2,000
patient-level percentile bootstrap resamples.

## 1. Opioid-free propofol MAP prediction (strict pre-drug NIBP, n=65)

| Simulator | Stop-rule bias (95% CI) | Unstopped bias (95% CI) | Stop-rule MAE (95% CI) | 1-5 min | 5-10 min | 10-20 min | Med. nadir rec / mod |
|---|---|---|---|---:|---:|---:|---|
| AnaSim (default, VitalDB-cal) | -2.4 (-5.5 to +0.9) | -2.2 (-5.4 to +1.0) | 13.1 (11.2 to 15.0) | -5.5 | -5.7 | -4.2 | -26% / -20% |
| PAS 2.0 (VitalDB) | -1.3 (-4.9 to +2.5) | -2.1 (-5.7 to +1.5) | 14.0 (11.9 to 16.1) | -3.6 | -1.9 | -3.1 | -26% / -18% |
| AnaSim (Su 2023 uncalibrated) | -10.1 (-13.6 to -6.5) | -9.2 (-12.7 to -5.5) | 16.3 (13.9 to 18.6) | -15.0 | -13.5 | -9.9 | -26% / -29% |
| PAS 2.0 (Su 2023) | -7.5 (-10.9 to -4.0) | -7.9 (-11.2 to -4.4) | 14.7 (12.6 to 16.8) | -10.1 | -9.8 | -9.7 | -26% / -26% |
| AReS (as shipped, t_s=5 s) | -3.8 (-6.9 to -0.3) | -3.3 (-6.4 to +0.0) | 13.6 (11.6 to 15.7) | -6.5 | -6.2 | -6.8 | -26% / -19% |
| AReS (anchored-base, exact 1 s) | -4.5 (-7.9 to -1.1) | -4.4 (-7.8 to -1.0) | 13.8 (11.7 to 15.8) | -8.4 | -6.5 | -5.6 | -26% / -22% |

### Age-stratified stop-rule MAP bias (mmHg, strict pre-drug NIBP)

| Simulator | Age < 50 | Age 50-69 | Age >= 70 |
|---|---|---|---|
| AnaSim (default, VitalDB-cal) | +2.7 (-3.0 to +8.5) | -4.8 (-9.2 to -0.2) | -1.4 (-7.3 to +4.5) |
| PAS 2.0 (VitalDB) | +7.3 (-0.7 to +16.1) | -2.5 (-7.3 to +2.3) | -4.4 (-10.7 to +2.3) |
| AnaSim (Su 2023 uncalibrated) | +1.3 (-5.3 to +8.6) | -10.6 (-15.3 to -6.0) | -16.1 (-22.2 to -10.3) |
| PAS 2.0 (Su 2023) | -0.4 (-7.1 to +6.9) | -9.2 (-13.7 to -4.5) | -9.1 (-15.2 to -2.7) |
| AReS (as shipped, t_s=5 s) | +1.6 (-1.8 to +4.8) | -5.4 (-9.7 to -0.8) | -4.3 (-11.2 to +2.4) |
| AReS (anchored-base, exact 1 s) | +3.0 (-3.9 to +10.6) | -6.2 (-10.7 to -1.7) | -6.3 (-12.2 to -0.1) |

### Paired patient-level differences vs AnaSim (default, VitalDB-cal) — comparator minus AnaSim

| Comparator | Stop-rule |bias| diff (95% CI) | Stop-rule MAE diff (95% CI) | Unstopped |bias| diff (95% CI) |
|---|---|---|---|
| PAS 2.0 (VitalDB) | -1.1 (-2.1 to +1.8) | +0.9 (+0.1 to +1.9) | -0.1 (-1.3 to +1.4) |
| AnaSim (Su 2023 uncalibrated) | +7.8 (+5.7 to +9.1) | +3.2 (+1.6 to +4.8) | +7.0 (+4.7 to +8.3) |
| PAS 2.0 (Su 2023) | +5.1 (+3.1 to +5.8) | +1.6 (+0.6 to +2.6) | +5.6 (+3.5 to +6.4) |
| AReS (as shipped, t_s=5 s) | +1.4 (-0.7 to +3.1) | +0.5 (-0.6 to +1.6) | +1.1 (-1.1 to +3.0) |
| AReS (anchored-base, exact 1 s) | +2.1 (+0.2 to +2.9) | +0.7 (-0.0 to +1.5) | +2.2 (-0.0 to +3.0) |

## 2. ECG heart rate prediction (n=159; no beta-blocker n=107)

| Simulator | HR bias, all (95% CI) | HR MAE, all (95% CI) | HR bias, no beta-blocker (95% CI) |
|---|---|---|---|
| AnaSim (default, VitalDB-cal) | +6.2 (+4.7 to +7.7) | 10.7 (9.7 to 11.7) | +6.4 (+4.5 to +8.4) |
| PAS 2.0 (VitalDB) | +1.2 (-0.3 to +2.7) | 9.2 (8.4 to 10.1) | +1.2 (-0.7 to +3.1) |
| AnaSim (Su 2023 uncalibrated) | +13.2 (+11.5 to +15.0) | 15.6 (14.3 to 17.0) | +13.2 (+11.1 to +15.3) |
| PAS 2.0 (Su 2023) | +4.7 (+3.1 to +6.3) | 10.5 (9.6 to 11.5) | +4.7 (+2.7 to +6.7) |
| AReS (as shipped, t_s=5 s) | -2.2 (-3.6 to -0.7) | 9.2 (8.4 to 10.0) | -1.9 (-3.6 to -0.2) |
| AReS (anchored-base, exact 1 s) | +7.9 (+6.3 to +9.5) | 12.2 (11.1 to 13.4) | +7.9 (+5.8 to +9.9) |

## 3. Cuff-window baseline sensitivity (`t <= +30 s`, n=96)

| Simulator | Stop-rule bias (95% CI) | Unstopped bias (95% CI) | Stop-rule MAE (95% CI) |
|---|---|---|---|
| AnaSim (default, VitalDB-cal) | -4.6 (-7.3 to -1.5) | -4.7 (-7.5 to -1.8) | 14.6 (13.0 to 16.2) |
| PAS 2.0 (VitalDB) | -3.5 (-6.4 to -0.4) | -4.6 (-7.4 to -1.6) | 15.0 (13.4 to 16.7) |
| AnaSim (Su 2023 uncalibrated) | -12.8 (-15.6 to -9.6) | -12.0 (-14.9 to -8.8) | 18.1 (16.1 to 20.3) |
| PAS 2.0 (Su 2023) | -9.9 (-12.7 to -6.9) | -10.5 (-13.2 to -7.5) | 16.4 (14.6 to 18.3) |
| AReS (as shipped, t_s=5 s) | -6.1 (-8.9 to -3.2) | -5.9 (-8.7 to -3.1) | 15.2 (13.4 to 17.0) |
| AReS (anchored-base, exact 1 s) | -6.9 (-9.6 to -3.9) | -7.0 (-9.8 to -4.0) | 15.3 (13.6 to 17.0) |

Source: Garbe et al., DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for Endoscopy ([Zenodo DOI 10.5281/zenodo.18483292](https://doi.org/10.5281/zenodo.18483292); technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570); AIME 2026).
