# DOSE-I external evaluation: opioid-free propofol procedural sedation

Generated 2027-01-01. External evaluation with fixed AnaSim parameters, open-mask spontaneous breathing at FiO2 0.35 (15 L/min total FGF, 120-s pre-equilibration, zero CPAP), left lateral decubitus for GI endoscopy and supine for bronchoscopy/EBUS, instantaneous propofol boluses, and strict pre-drug (`t < 0 s`) cuff baseline. Cuff readings are compared against the preceding 40-s predicted MAP mean both without stopping and under the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule; `P(LOC)` (`SimulationState.loc`) is scored against `MOAA/S <= 1` and `SOC = 0`. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Total DOSE-I records: 171. Eligible in-domain no-PARA subjects: 160. Evaluated: cuff MAP 65, HR 159, RR 160, SpO2 159.

## Hemodynamics: cuff MAP and ECG HR (MAP n=65, HR n=159)

| Subgroup | n (MAP) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | SAP err (mmHg) | n (HR) | HR err (bpm) |
|---|---:|---|---|---|---:|---|
| All | 65 | -1.3 (-4.5 to 2.1) | -1.4 (-4.4 to 1.7) | -5.9 (-10.3 to -1.5) | 159 | 2.5 (1.0 to 4.0) |
| Strict pre-drug cuff (<0 s) | 65 | -1.3 (-4.5 to 2.1) | -1.4 (-4.4 to 1.7) | -5.9 (-10.3 to -1.5) | 65 | 3.2 (1.0 to 5.5) |
| No chronic opioid | 60 | -1.1 (-4.3 to 2.1) | -0.9 (-4.3 to 2.4) | -6.1 (-10.5 to -1.9) | 147 | 2.9 (1.1 to 4.4) |
| Chronic home opioid | 5 | -3.4 (-13.4 to 6.5) | -7.0 (-16.0 to 2.7) | -3.3 (-19.6 to 12.9) | 12 | -1.6 (-6.0 to 2.2) |
| Age under 50 | 12 | 3.2 (-2.9 to 9.3) | 2.6 (-3.3 to 8.6) | -1.9 (-9.0 to 6.5) | 37 | 2.4 (-0.9 to 5.9) |
| Age 50-64 | 25 | -4.2 (-8.6 to 0.9) | -2.5 (-7.5 to 3.2) | -9.8 (-16.5 to -3.1) | 51 | 2.7 (-0.6 to 5.5) |
| Age 65-74 | 11 | -4.2 (-11.2 to 2.5) | -6.4 (-12.7 to 0.2) | -5.2 (-16.1 to 5.7) | 33 | 2.9 (0.6 to 5.1) |
| Age 75 and over | 17 | 1.8 (-4.4 to 7.9) | 0.6 (-5.7 to 6.0) | -3.5 (-11.1 to 4.4) | 38 | 2.3 (-0.6 to 5.1) |
| BMI under 25 | 27 | 0.8 (-5.5 to 6.2) | -0.0 (-5.9 to 5.5) | -5.0 (-12.3 to 2.6) | 63 | 0.8 (-1.6 to 3.2) |
| BMI 25-29.9 | 23 | -0.4 (-4.1 to 4.3) | 0.1 (-4.0 to 4.9) | -4.0 (-10.2 to 4.0) | 53 | 3.7 (1.4 to 6.2) |
| BMI 30 and over | 15 | -6.2 (-11.0 to -1.2) | -6.2 (-11.3 to -0.7) | -10.5 (-17.7 to -2.8) | 43 | 3.6 (1.1 to 6.4) |
| ASA 1-2 | 45 | -4.4 (-8.1 to -0.6) | -4.1 (-7.9 to -0.3) | -9.2 (-14.7 to -4.5) | 111 | 2.9 (1.1 to 4.9) |
| ASA 3 | 20 | 5.8 (1.3 to 10.8) | 4.7 (-0.2 to 9.6) | 1.6 (-4.1 to 8.1) | 48 | 1.8 (-0.6 to 4.3) |
| GI endoscopy | 52 | -0.5 (-4.3 to 2.9) | -0.5 (-4.0 to 3.1) | -5.5 (-10.3 to -0.5) | 133 | 3.3 (1.8 to 5.0) |
| Bronchoscopy / EBUS | 13 | -4.3 (-9.1 to 0.5) | -5.1 (-10.4 to -0.4) | -7.7 (-13.7 to -1.5) | 26 | -1.5 (-4.3 to 1.6) |

Time-course change in MAP from baseline (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| pre-endoscopy | 14 | -11% (-16 to -5) | -4% (-5 to -3) | 6.8 (0.6 to 13.0) | 6.8 (0.6 to 13.0) |
| 1-5 min | 65 | -6% (-16 to 9) | -8% (-11 to -6) | -4.8 (-9.9 to -0.1) | -4.7 (-9.8 to -0.1) |
| 5-10 min | 65 | -13% (-23 to -5) | -15% (-19 to -13) | -2.8 (-6.5 to 0.5) | -4.4 (-8.1 to -0.9) |
| 10-20 min | 59 | -14% (-26 to -7) | -16% (-19 to -12) | -0.1 (-3.2 to 3.5) | -3.3 (-7.2 to 0.5) |
| during endoscopy | 65 | -12% (-20 to -2) | -14% (-17 to -11) | -2.2 (-5.8 to 1.4) | -2.7 (-6.3 to 0.7) |
| post-endoscopy | 37 | -19% (-30 to -6) | -16% (-21 to -10) | -1.7 (-8.5 to 4.2) | -2.4 (-7.9 to 3.5) |
| lowest in 10 min | 65 | -16% (-27 to -8) | -16% (-20 to -13) | - | - |
| lowest overall | 65 | -26% (-36 to -17) | -19% (-22 to -16) | - | - |

## Sedation depth: P(LOC) vs MOAA/S <= 1 and SOC transitions (n=160)

- Pooled AUROC (`SimulationState.loc` vs `MOAA/S <= 1`, 6648 assessments; subject-clustered 95% CI): 0.754 (0.727 to 0.780)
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

- RR error (predicted minus ECG-derived RR): -1.0 (-1.6 to -0.3) /min; delta-from-baseline RR error: -1.0 (-1.6 to -0.3) /min.
- SpO2 error (predicted at FiO2=0.35 minus measured): 0.1 (-0.3 to 0.4) %; 1st-percentile SpO2 median measured 93.6% (87.8 to 96.7) vs predicted 94.4% (92.5 to 96.1).

Exclusions: outside AnaSim adult patient domain: 9; propofol extravasation (PARA): 2.

Source: Garbe et al., DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for Endoscopy ([Zenodo DOI 10.5281/zenodo.18483292](https://doi.org/10.5281/zenodo.18483292); technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570); AIME 2026).
