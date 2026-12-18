# DOSE-I external validation: opioid-free propofol procedural sedation

Generated 2026-12-18. Frozen AnaSim parameters (no refitting on DOSE-I).

## Methods

Replays adult gastrointestinal and bronchoscopic procedural sedation recordings inside AnaSim's
supported domain (age 18-85, weight 50-200 kg, height 150-200 cm, BMI 18-60 kg/m², excluding
propofol extravasation `PARA`) using recorded propofol bolus timestamps (`concomitant_opioids=False`,
`sevoflurane_enabled=False`, spontaneous breathing on assumed FiO2=0.35 with zero CPAP,
positioning=left lateral decubitus for GI endoscopy and supine for bronchoscopy/EBUS, bolus duration=0 s, endoscopy stimulus=`none`,
baseline NIBP criterion=`cuff`, observed baseline RR=True).
NIBP readings are compared against model MAP averaged over the preceding 40 s cuff window,
both unstopped and censored at VitalDB's stop rule (`MAP < 65`, `SBP < 90`, or `HR < 45`).
EtCO2 and proprietary Medtronic BIS are not recorded in DOSE-I; clinical sedation depth is
evaluated via `SimulationState.loc` against bedside MOAA/S <= 1 and SOC = 0 transitions.

Total DOSE-I records: 171. Eligible in-domain no-PARA subjects: 160.
Evaluated: NIBP MAP 96, HR 159, RR 160, SpO2 159.

## Hemodynamics: NIBP MAP and ECG HR (MAP n=96, HR n=159)

| Subgroup | n (MAP) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | SBP err (mmHg) | n (HR) | HR err (bpm) |
|---|---:|---|---|---|---:|---|
| All | 96 | -4.7 (-7.2 to -2.2) | -4.6 (-7.2 to -2.1) | -10.3 (-13.9 to -6.8) | 159 | 6.2 (4.7 to 7.7) |
| Strict pre-drug NIBP (<0 s) | 65 | -1.9 (-5.3 to 1.3) | -2.1 (-5.4 to 1.0) | -6.5 (-11.0 to -2.3) | 65 | 6.9 (4.7 to 9.2) |
| No chronic opioid | 89 | -4.9 (-7.8 to -1.9) | -4.5 (-7.4 to -1.3) | -10.9 (-14.8 to -6.6) | 147 | 6.6 (4.8 to 8.1) |
| Chronic home opioid | 7 | -1.0 (-10.0 to 7.1) | -5.3 (-13.1 to 2.2) | -2.9 (-18.2 to 10.9) | 12 | 1.9 (-2.8 to 6.0) |
| Age under 50 | 20 | -4.0 (-9.4 to 1.9) | -3.6 (-9.2 to 2.4) | -9.7 (-16.0 to -2.8) | 37 | 6.1 (2.6 to 9.6) |
| Age 50-64 | 35 | -5.9 (-10.0 to -1.5) | -4.7 (-9.1 to 0.3) | -10.7 (-17.3 to -3.9) | 51 | 6.1 (2.8 to 9.1) |
| Age 65-74 | 16 | -6.8 (-12.8 to -0.2) | -8.6 (-14.1 to -2.5) | -9.8 (-20.2 to 1.4) | 33 | 6.5 (4.1 to 8.7) |
| Age 75 and over | 25 | -2.1 (-7.9 to 3.4) | -2.6 (-8.5 to 3.4) | -10.4 (-19.2 to -2.4) | 38 | 6.3 (3.4 to 9.2) |
| BMI under 25 | 36 | -2.9 (-8.2 to 2.5) | -3.4 (-8.5 to 1.7) | -10.5 (-17.7 to -3.7) | 63 | 4.6 (2.1 to 7.0) |
| BMI 25-29.9 | 36 | -4.1 (-7.7 to -0.0) | -3.2 (-7.0 to 1.1) | -9.6 (-16.5 to -2.7) | 53 | 7.4 (4.9 to 10.1) |
| BMI 30 and over | 24 | -8.1 (-12.4 to -4.0) | -8.4 (-12.9 to -3.9) | -10.9 (-17.4 to -3.9) | 43 | 7.1 (4.6 to 10.1) |
| ASA 1-2 | 64 | -7.1 (-10.4 to -3.8) | -6.7 (-10.0 to -3.1) | -13.1 (-18.3 to -8.0) | 111 | 6.5 (4.7 to 8.6) |
| ASA 3 | 32 | 0.3 (-3.8 to 4.7) | -0.4 (-4.5 to 3.5) | -4.7 (-10.5 to 1.6) | 48 | 5.5 (3.0 to 8.0) |
| GI endoscopy | 78 | -4.5 (-7.9 to -1.1) | -4.1 (-7.3 to -0.4) | -11.0 (-15.9 to -6.8) | 133 | 7.0 (5.5 to 8.6) |
| Bronchoscopy / EBUS | 18 | -5.3 (-10.6 to 0.1) | -6.9 (-12.0 to -1.9) | -7.0 (-13.9 to 0.0) | 26 | 2.2 (-0.7 to 5.3) |

Time-course change in MAP from baseline (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| pre-endoscopy | 15 | -11% (-16 to -5) | -5% (-6 to -4) | 5.7 (-0.5 to 11.9) | 5.8 (-0.2 to 12.0) |
| 1-5 min | 95 | -4% (-17 to 12) | -10% (-12 to -7) | -6.9 (-10.8 to -3.4) | -6.8 (-10.7 to -3.3) |
| 5-10 min | 95 | -10% (-23 to 2) | -17% (-21 to -15) | -6.5 (-9.3 to -3.3) | -8.2 (-11.4 to -5.0) |
| 10-20 min | 89 | -12% (-25 to -4) | -17% (-20 to -14) | -3.6 (-6.9 to -0.3) | -6.1 (-9.8 to -2.7) |
| during endoscopy | 96 | -9% (-20 to 6) | -15% (-19 to -13) | -6.0 (-8.7 to -3.1) | -6.5 (-9.6 to -3.5) |
| post-endoscopy | 53 | -17% (-28 to -5) | -18% (-22 to -12) | -4.3 (-9.9 to 0.5) | -6.3 (-11.1 to -1.8) |
| lowest in 10 min | 96 | -16% (-26 to -8) | -18% (-22 to -15) | - | - |
| lowest overall | 96 | -25% (-35 to -16) | -21% (-24 to -17) | - | - |

## Sedation depth: P(LOC) vs MOAA/S <= 1 and SOC transitions (n=160)

- Pooled AUROC (`SimulationState.loc` vs `MOAA/S <= 1`, 6648 assessments): 0.754
- Subject-level Brier score: 0.238 (0.218 to 0.258) | calibration bias (pred - obs): 0.151 (0.112 to 0.189)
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
- SpO2 error (model at FiO2=0.35 minus recorded): -0.9 (-1.3 to -0.5) %; 1st-percentile SpO2 median observed 93.6% (87.8 to 96.7) vs model 92.2% (89.3 to 94.0).

## Exclusions during cohort screening

- outside AnaSim adult patient domain: 9
- propofol extravasation (PARA): 2

Source: Garbe et al., DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for Endoscopy ([Zenodo DOI 10.5281/zenodo.18483292](https://doi.org/10.5281/zenodo.18483292); technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570); AIME 2026).
