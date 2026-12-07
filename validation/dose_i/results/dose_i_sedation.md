# DOSE-I external validation: opioid-free propofol procedural sedation

Generated 2026-12-07. Frozen AnaSim parameters (no refitting on DOSE-I).

## Methods

Replays adult gastrointestinal and bronchoscopic procedural sedation recordings inside AnaSim's
supported domain (age 18-85, weight 50-200 kg, height 150-200 cm, BMI 18-60 kg/m², excluding
propofol extravasation `PARA`) using recorded propofol bolus timestamps (`concomitant_opioids=False`,
`sevoflurane_enabled=False`, spontaneous breathing on assumed FiO2=0.35 with zero CPAP,
positioning=left lateral decubitus for GI endoscopy and supine for bronchoscopy/EBUS, bolus duration=0 s, endoscopy stimulus=`none`,
baseline NIBP criterion=`strict`, observed baseline RR=True).
NIBP readings are compared against model MAP averaged over the preceding 40 s cuff window,
both unstopped and censored at VitalDB's stop rule (`MAP < 65`, `SBP < 90`, or `HR < 45`).
EtCO2 and proprietary Medtronic BIS are not recorded in DOSE-I; clinical sedation depth is
evaluated via `SimulationState.loc` against bedside MOAA/S <= 1 and SOC = 0 transitions.

Total DOSE-I records: 171. Eligible in-domain no-PARA subjects: 160.
Evaluated: NIBP MAP 65, HR 159, RR 160, SpO2 159.

## Hemodynamics: NIBP MAP and ECG HR (MAP n=65, HR n=159)

| Subgroup | n (MAP) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | SBP err (mmHg) | n (HR) | HR err (bpm) |
|---|---:|---|---|---|---:|---|
| All | 65 | -2.2 (-5.5 to 1.1) | -2.4 (-5.5 to 0.6) | -6.9 (-11.2 to -2.6) | 159 | 6.2 (4.6 to 7.7) |
| Strict pre-drug NIBP (<0 s) | 65 | -2.2 (-5.5 to 1.1) | -2.4 (-5.5 to 0.6) | -6.9 (-11.2 to -2.6) | 65 | 6.9 (4.6 to 9.2) |
| No beta-blocker | 40 | -3.0 (-6.5 to 0.7) | -2.4 (-6.0 to 1.4) | -8.8 (-13.4 to -4.0) | 107 | 6.4 (4.5 to 8.5) |
| Chronic beta-blocker | 25 | -0.9 (-7.7 to 5.4) | -2.3 (-8.6 to 4.0) | -3.8 (-12.5 to 3.9) | 52 | 5.6 (3.2 to 8.0) |
| No chronic opioid | 60 | -2.0 (-5.3 to 1.1) | -1.9 (-5.3 to 1.4) | -7.1 (-11.6 to -2.7) | 147 | 6.5 (4.7 to 8.1) |
| Chronic home opioid | 5 | -4.3 (-14.0 to 5.2) | -7.9 (-16.6 to 1.4) | -4.3 (-20.1 to 11.6) | 12 | 1.9 (-2.8 to 6.0) |
| Age under 50 | 12 | 3.4 (-2.8 to 9.5) | 2.7 (-3.2 to 8.7) | -1.9 (-9.1 to 6.5) | 37 | 6.0 (2.6 to 9.6) |
| Age 50-64 | 25 | -4.7 (-9.0 to 0.3) | -3.0 (-8.0 to 2.7) | -9.8 (-16.7 to -3.0) | 51 | 6.1 (2.9 to 9.1) |
| Age 65-74 | 11 | -5.6 (-12.5 to 1.0) | -7.9 (-14.0 to -1.2) | -6.2 (-16.5 to 4.0) | 33 | 6.4 (4.0 to 8.6) |
| Age 75 and over | 17 | -0.3 (-6.7 to 5.8) | -1.5 (-7.8 to 3.9) | -6.5 (-14.2 to 1.4) | 38 | 6.2 (3.3 to 9.1) |
| BMI under 25 | 27 | -0.6 (-6.8 to 5.2) | -1.4 (-7.1 to 4.0) | -7.4 (-15.0 to 0.4) | 63 | 4.5 (2.1 to 7.0) |
| BMI 25-29.9 | 23 | -1.0 (-4.7 to 3.5) | -0.6 (-4.5 to 4.2) | -4.8 (-10.9 to 2.7) | 53 | 7.4 (4.9 to 10.0) |
| BMI 30 and over | 15 | -6.9 (-11.7 to -1.8) | -6.9 (-12.1 to -1.3) | -9.1 (-16.4 to -1.5) | 43 | 7.1 (4.5 to 10.0) |
| ASA 1-2 | 45 | -5.3 (-9.0 to -1.5) | -5.1 (-8.8 to -1.3) | -10.2 (-15.6 to -5.5) | 111 | 6.5 (4.7 to 8.6) |
| ASA 3 | 20 | 4.8 (0.3 to 9.6) | 3.6 (-1.0 to 8.5) | 0.6 (-5.3 to 6.9) | 48 | 5.4 (2.9 to 7.9) |
| GI endoscopy | 52 | -1.3 (-5.1 to 2.1) | -1.4 (-4.9 to 2.2) | -6.4 (-11.0 to -1.7) | 133 | 7.0 (5.4 to 8.6) |
| Bronchoscopy / EBUS | 13 | -5.7 (-10.4 to -1.1) | -6.6 (-11.6 to -2.0) | -8.8 (-15.1 to -2.4) | 26 | 2.1 (-0.8 to 5.2) |

Time-course change in MAP from baseline (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| pre-endoscopy | 14 | -11% (-16 to -5) | -5% (-6 to -3) | 6.1 (-0.1 to 12.1) | 6.1 (-0.1 to 12.1) |
| 1-5 min | 65 | -6% (-16 to 9) | -9% (-12 to -7) | -5.8 (-11.0 to -1.2) | -5.7 (-10.9 to -1.1) |
| 5-10 min | 65 | -13% (-23 to -5) | -17% (-20 to -14) | -4.0 (-7.7 to -0.9) | -5.6 (-9.3 to -2.3) |
| 10-20 min | 59 | -14% (-26 to -7) | -18% (-20 to -13) | -1.1 (-4.2 to 2.6) | -4.1 (-8.0 to -0.5) |
| during endoscopy | 65 | -12% (-20 to -2) | -16% (-19 to -12) | -3.1 (-6.8 to 0.4) | -3.7 (-7.3 to -0.1) |
| post-endoscopy | 37 | -19% (-30 to -6) | -17% (-22 to -12) | -2.6 (-9.4 to 3.2) | -3.4 (-8.5 to 2.5) |
| lowest in 10 min | 65 | -16% (-27 to -8) | -17% (-21 to -14) | - | - |
| lowest overall | 65 | -26% (-36 to -17) | -20% (-24 to -16) | - | - |

## Sedation depth: P(LOC) vs MOAA/S <= 1 and SOC transitions (n=160)

- Pooled AUROC (`SimulationState.loc` vs `MOAA/S <= 1`, 6648 assessments): 0.754
- Subject-level Brier score: 0.238 (0.218 to 0.258) | calibration bias (pred - obs): 0.151 (0.113 to 0.189)
- First LOC onset error (model `loc >= 0.5` minus recorded `SOC = 0`, n=159): -38.6 (-59.1 to -19.7) s (median -21 s (-67 to 17))

| MOAA/S level | Subjects | Mean model P(LOC) | Mean model BIS |
|---|---:|---|---|
| MOAA/S 5 | 156 | 0.21 (0.18 to 0.25) | 72.0 (70.4 to 73.8) |
| MOAA/S 4 | 160 | 0.39 (0.35 to 0.43) | 70.0 (68.4 to 71.4) |
| MOAA/S 3 | 159 | 0.58 (0.53 to 0.62) | 66.1 (64.5 to 67.7) |
| MOAA/S 2 | 152 | 0.67 (0.63 to 0.71) | 64.2 (62.2 to 66.0) |
| MOAA/S 1 | 160 | 0.82 (0.79 to 0.84) | 56.2 (54.7 to 57.8) |

## Spontaneous ventilation and oxygenation (RR n=160, SpO2 n=159)

- RR error (model minus ECG-derived RR): -0.4 (-0.9 to 0.3) /min; delta-from-baseline RR error: -0.4 (-0.9 to 0.3) /min.
- SpO2 error (model at FiO2=0.35 minus recorded): -1.0 (-1.3 to -0.6) %; 1st-percentile SpO2 median observed 93.6% (87.8 to 96.7) vs model 92.1% (89.3 to 93.9).

## Exclusions during cohort screening

- outside AnaSim adult patient domain: 9
- propofol extravasation (PARA): 2

Source: Garbe et al., DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for Endoscopy ([Zenodo DOI 10.5281/zenodo.18483292](https://doi.org/10.5281/zenodo.18483292); technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570); AIME 2026).
