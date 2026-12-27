# DOSE-I external evaluation: opioid-free propofol procedural sedation

Generated 2026-12-27. External evaluation with fixed AnaSim parameters, open-mask spontaneous breathing at FiO2 0.35 with zero CPAP, left lateral decubitus for GI endoscopy and supine for bronchoscopy/EBUS, instantaneous propofol boluses, and `cuff` cuff baseline. Cuff readings are compared against the preceding 40-s predicted MAP mean both without stopping and under the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule; `P(LOC)` (`SimulationState.loc`) is scored against `MOAA/S <= 1` and `SOC = 0`. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Total DOSE-I records: 171. Eligible in-domain no-PARA subjects: 160. Evaluated: cuff MAP 96, HR 159, RR 160, SpO2 159.

## Hemodynamics: cuff MAP and ECG HR (MAP n=96, HR n=159)

| Subgroup | n (MAP) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | SAP err (mmHg) | n (HR) | HR err (bpm) |
|---|---:|---|---|---|---:|---|
| All | 96 | -4.3 (-6.9 to -1.9) | -4.3 (-6.9 to -1.9) | -10.2 (-13.6 to -6.8) | 159 | 2.3 (0.8 to 3.8) |
| Strict pre-drug cuff (<0 s) | 65 | -1.6 (-5.0 to 1.7) | -1.9 (-5.1 to 1.2) | -6.3 (-10.8 to -1.9) | 65 | 3.0 (0.8 to 5.2) |
| No chronic opioid | 89 | -4.6 (-7.5 to -1.5) | -4.3 (-7.2 to -1.1) | -10.8 (-14.6 to -6.5) | 147 | 2.7 (1.0 to 4.2) |
| Chronic home opioid | 7 | -0.5 (-9.8 to 7.6) | -4.8 (-12.8 to 2.9) | -2.6 (-18.0 to 11.0) | 12 | -1.7 (-6.2 to 2.0) |
| Age under 50 | 20 | -4.9 (-10.3 to 0.8) | -4.5 (-10.3 to 1.4) | -10.8 (-17.3 to -3.7) | 37 | 2.2 (-1.2 to 5.6) |
| Age 50-64 | 35 | -6.0 (-10.2 to -1.6) | -4.9 (-9.2 to 0.1) | -11.7 (-18.1 to -5.1) | 51 | 2.4 (-0.8 to 5.2) |
| Age 65-74 | 16 | -5.9 (-12.0 to 0.8) | -7.8 (-13.5 to -1.7) | -9.3 (-20.0 to 2.1) | 33 | 2.8 (0.6 to 5.0) |
| Age 75 and over | 25 | -0.6 (-6.3 to 4.9) | -1.2 (-6.9 to 4.7) | -8.2 (-16.9 to -0.3) | 38 | 2.1 (-0.8 to 4.9) |
| BMI under 25 | 36 | -2.3 (-7.7 to 3.0) | -2.9 (-8.0 to 2.2) | -9.1 (-16.3 to -2.5) | 63 | 0.6 (-1.8 to 3.0) |
| BMI 25-29.9 | 36 | -3.8 (-7.5 to 0.2) | -3.0 (-6.9 to 1.2) | -9.3 (-16.0 to -2.3) | 53 | 3.5 (1.2 to 6.0) |
| BMI 30 and over | 24 | -8.1 (-12.5 to -3.9) | -8.5 (-12.9 to -4.0) | -13.1 (-19.5 to -6.6) | 43 | 3.5 (0.9 to 6.4) |
| ASA 1-2 | 64 | -6.9 (-10.1 to -3.5) | -6.5 (-9.8 to -3.1) | -13.0 (-18.1 to -7.9) | 111 | 2.7 (0.9 to 4.8) |
| ASA 3 | 32 | 0.8 (-3.5 to 5.1) | -0.0 (-4.4 to 3.9) | -4.6 (-10.3 to 2.0) | 48 | 1.5 (-1.0 to 4.0) |
| GI endoscopy | 78 | -4.3 (-7.6 to -0.9) | -3.9 (-7.1 to -0.3) | -10.9 (-15.7 to -6.7) | 133 | 3.1 (1.6 to 4.7) |
| Bronchoscopy / EBUS | 18 | -4.6 (-10.2 to 0.8) | -6.2 (-11.5 to -1.2) | -7.2 (-13.9 to -0.2) | 26 | -1.6 (-4.5 to 1.5) |

Time-course change in MAP from baseline (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| pre-endoscopy | 15 | -11% (-16 to -5) | -5% (-7 to -4) | 5.7 (-0.4 to 11.8) | 5.8 (-0.2 to 11.9) |
| 1-5 min | 95 | -4% (-17 to 12) | -10% (-12 to -7) | -6.9 (-10.7 to -3.4) | -6.8 (-10.6 to -3.3) |
| 5-10 min | 95 | -10% (-23 to 2) | -17% (-21 to -14) | -6.2 (-9.0 to -3.0) | -7.9 (-11.0 to -4.6) |
| 10-20 min | 89 | -12% (-25 to -4) | -17% (-20 to -13) | -3.1 (-6.5 to 0.1) | -5.7 (-9.4 to -2.2) |
| during endoscopy | 96 | -9% (-20 to 6) | -15% (-18 to -12) | -5.8 (-8.4 to -2.8) | -6.4 (-9.4 to -3.3) |
| post-endoscopy | 53 | -17% (-28 to -5) | -17% (-22 to -12) | -3.8 (-9.4 to 1.1) | -5.8 (-10.6 to -1.2) |
| lowest in 10 min | 96 | -16% (-26 to -8) | -17% (-22 to -14) | - | - |
| lowest overall | 96 | -25% (-35 to -16) | -20% (-23 to -17) | - | - |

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
