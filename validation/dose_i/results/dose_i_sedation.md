# DOSE-I external evaluation: opioid-free propofol procedural sedation

Generated 2026-12-27. External evaluation with fixed AnaSim parameters, open-mask spontaneous breathing at FiO2 0.35 with zero CPAP, left lateral decubitus for GI endoscopy and supine for bronchoscopy/EBUS, instantaneous propofol boluses, and `strict` cuff baseline. Cuff readings are compared against the preceding 40-s predicted MAP mean both without stopping and under the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule; `P(LOC)` (`SimulationState.loc`) is scored against `MOAA/S <= 1` and `SOC = 0`. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Total DOSE-I records: 171. Eligible in-domain no-PARA subjects: 160. Evaluated: cuff MAP 65, HR 159, RR 160, SpO2 159.

## Hemodynamics: cuff MAP and ECG HR (MAP n=65, HR n=159)

| Subgroup | n (MAP) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | SAP err (mmHg) | n (HR) | HR err (bpm) |
|---|---:|---|---|---|---:|---|
| All | 65 | -1.9 (-5.2 to 1.4) | -2.2 (-5.2 to 0.9) | -6.7 (-11.1 to -2.3) | 159 | 2.3 (0.8 to 3.7) |
| Strict pre-drug cuff (<0 s) | 65 | -1.9 (-5.2 to 1.4) | -2.2 (-5.2 to 0.9) | -6.7 (-11.1 to -2.3) | 65 | 3.0 (0.8 to 5.2) |
| No chronic opioid | 60 | -1.8 (-5.0 to 1.4) | -1.7 (-5.0 to 1.5) | -6.9 (-11.3 to -2.8) | 147 | 2.7 (0.9 to 4.1) |
| Chronic home opioid | 5 | -4.0 (-14.0 to 6.0) | -7.6 (-16.7 to 2.1) | -4.0 (-20.4 to 12.4) | 12 | -1.7 (-6.2 to 2.0) |
| Age under 50 | 12 | 2.6 (-3.5 to 8.5) | 1.8 (-3.9 to 7.6) | -2.7 (-9.6 to 5.3) | 37 | 2.1 (-1.2 to 5.6) |
| Age 50-64 | 25 | -4.9 (-9.2 to 0.2) | -3.2 (-8.3 to 2.4) | -10.6 (-17.2 to -3.9) | 51 | 2.4 (-0.9 to 5.2) |
| Age 65-74 | 11 | -4.8 (-11.8 to 1.9) | -7.1 (-13.4 to -0.5) | -6.1 (-17.0 to 4.6) | 33 | 2.8 (0.5 to 4.9) |
| Age 75 and over | 17 | 1.1 (-5.2 to 7.1) | -0.2 (-6.4 to 5.3) | -4.3 (-11.9 to 3.6) | 38 | 2.0 (-0.8 to 4.9) |
| BMI under 25 | 27 | -0.0 (-6.3 to 5.5) | -0.9 (-6.7 to 4.5) | -5.9 (-13.2 to 1.5) | 63 | 0.5 (-1.9 to 3.0) |
| BMI 25-29.9 | 23 | -0.9 (-4.6 to 3.6) | -0.6 (-4.6 to 4.2) | -4.7 (-10.8 to 3.2) | 53 | 3.5 (1.2 to 5.9) |
| BMI 30 and over | 15 | -6.9 (-11.6 to -1.8) | -6.9 (-12.0 to -1.5) | -11.3 (-18.6 to -3.7) | 43 | 3.5 (0.9 to 6.3) |
| ASA 1-2 | 45 | -5.0 (-8.7 to -1.3) | -4.8 (-8.5 to -1.1) | -10.0 (-15.4 to -5.2) | 111 | 2.7 (0.9 to 4.8) |
| ASA 3 | 20 | 5.1 (0.7 to 10.0) | 3.9 (-0.9 to 8.7) | 0.7 (-4.9 to 7.0) | 48 | 1.5 (-0.9 to 4.0) |
| GI endoscopy | 52 | -1.2 (-4.9 to 2.2) | -1.3 (-4.8 to 2.3) | -6.3 (-11.1 to -1.3) | 133 | 3.1 (1.6 to 4.7) |
| Bronchoscopy / EBUS | 13 | -5.0 (-9.8 to -0.2) | -5.8 (-11.0 to -1.1) | -8.6 (-14.7 to -2.3) | 26 | -1.6 (-4.4 to 1.5) |

Time-course change in MAP from baseline (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| pre-endoscopy | 14 | -11% (-16 to -5) | -5% (-6 to -4) | 6.1 (-0.1 to 12.1) | 6.1 (-0.1 to 12.1) |
| 1-5 min | 65 | -6% (-16 to 9) | -9% (-12 to -7) | -5.7 (-10.8 to -1.1) | -5.6 (-10.7 to -1.0) |
| 5-10 min | 65 | -13% (-23 to -5) | -17% (-20 to -14) | -3.9 (-7.6 to -0.5) | -5.5 (-9.2 to -2.0) |
| 10-20 min | 59 | -14% (-26 to -7) | -17% (-20 to -13) | -0.7 (-3.8 to 3.0) | -3.9 (-7.8 to -0.2) |
| during endoscopy | 65 | -12% (-20 to -2) | -15% (-18 to -12) | -2.9 (-6.5 to 0.7) | -3.5 (-7.0 to -0.1) |
| post-endoscopy | 37 | -19% (-30 to -6) | -16% (-22 to -11) | -2.1 (-8.9 to 3.8) | -2.9 (-8.3 to 3.2) |
| lowest in 10 min | 65 | -16% (-27 to -8) | -17% (-22 to -14) | - | - |
| lowest overall | 65 | -26% (-36 to -17) | -20% (-23 to -16) | - | - |

## Sedation depth: P(LOC) vs MOAA/S <= 1 and SOC transitions (n=160)

- Pooled AUROC (`SimulationState.loc` vs `MOAA/S <= 1`, 6648 assessments): 0.754
- Subject-level Brier score: 0.239 (0.219 to 0.259) | calibration bias (predicted minus observed): 0.152 (0.114 to 0.190)
- First LOC onset error (predicted `loc >= 0.5` minus measured `SOC = 0`, n=159): -38.6 (-59.1 to -19.7) s (median -21 s (-67 to 17))

| MOAA/S level | Subjects | Mean predicted P(LOC) | Mean predicted BIS |
|---|---:|---|---|
| MOAA/S 5 | 156 | 0.22 (0.18 to 0.25) | 71.9 (70.3 to 73.7) |
| MOAA/S 4 | 160 | 0.39 (0.35 to 0.43) | 69.9 (68.4 to 71.4) |
| MOAA/S 3 | 159 | 0.58 (0.54 to 0.62) | 66.0 (64.5 to 67.7) |
| MOAA/S 2 | 152 | 0.67 (0.63 to 0.71) | 64.1 (62.2 to 66.0) |
| MOAA/S 1 | 160 | 0.82 (0.79 to 0.85) | 56.2 (54.7 to 57.8) |

## Spontaneous ventilation and oxygenation (RR n=160, SpO2 n=159)

- RR error (predicted minus ECG-derived RR): -1.0 (-1.6 to -0.4) /min; delta-from-baseline RR error: -1.0 (-1.6 to -0.4) /min.
- SpO2 error (predicted at FiO2=0.35 minus measured): -0.8 (-1.2 to -0.4) %; 1st-percentile SpO2 median measured 93.6% (87.8 to 96.7) vs predicted 91.7% (87.6 to 94.2).

Exclusions: outside AnaSim adult patient domain: 9; propofol extravasation (PARA): 2.

Source: Garbe et al., DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for Endoscopy ([Zenodo DOI 10.5281/zenodo.18483292](https://doi.org/10.5281/zenodo.18483292); technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570); AIME 2026).
