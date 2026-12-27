# Head-to-head external simulator comparison on DOSE-I (opioid-free propofol sedation)

Generated 2026-12-27. External evaluation for all six configurations, replaying identical 10-s propofol bolus pulses with no opioids, intubation, or surgical stimulation and excluding `PARA`. Primary MAP uses the last pre-drug cuff reading at `t < 0 s` across n=65 subjects under both without-stopping and `MAP < 65`, `SAP < 90`, or `HR < 45` stopping-rule scoring; ECG HR uses n=159. Errors are predicted minus measured with 2,000-resample patient bootstrap 95% CIs.

## 1. Opioid-free propofol MAP prediction (strict pre-drug cuff, n=65)

| Simulator | Stopping-rule bias (95% CI) | Unstopped bias (95% CI) | Stopping-rule MAE (95% CI) | 1-5 min | 5-10 min | 10-20 min | Med. nadir meas / pred |
|---|---|---|---|---:|---:|---:|---|
| AnaSim (calibrated) | -2.2 (-5.3 to +1.1) | -2.0 (-5.1 to +1.3) | 13.0 (11.2 to 14.9) | -5.4 | -5.5 | -4.0 | -26% / -20% |
| PAS 2.0 (VitalDB) | -1.3 (-4.9 to +2.5) | -2.1 (-5.7 to +1.5) | 14.0 (11.9 to 16.1) | -3.6 | -1.9 | -3.1 | -26% / -18% |
| AnaSim (Su) | -11.1 (-14.7 to -7.4) | -10.0 (-13.6 to -6.3) | 16.7 (14.3 to 19.2) | -16.5 | -14.4 | -10.4 | -26% / -30% |
| PAS 2.0 (Su) | -7.5 (-10.9 to -4.0) | -7.9 (-11.2 to -4.4) | 14.7 (12.6 to 16.8) | -10.1 | -9.8 | -9.7 | -26% / -26% |
| AReS (as released, t_s=5 s) | -3.8 (-6.9 to -0.3) | -3.3 (-6.4 to +0.0) | 13.6 (11.6 to 15.7) | -6.5 | -6.2 | -6.8 | -26% / -19% |
| AReS (anchored-base, exact 1 s) | -4.5 (-7.9 to -1.1) | -4.4 (-7.8 to -1.0) | 13.8 (11.7 to 15.8) | -8.4 | -6.5 | -5.6 | -26% / -22% |

### Age-stratified stopping-rule MAP bias (mmHg, strict pre-drug cuff)

| Simulator | Age < 50 | Age 50-69 | Age >= 70 |
|---|---|---|---|
| AnaSim (calibrated) | +1.8 (-3.8 to +7.4) | -4.8 (-9.1 to -0.3) | -0.1 (-5.9 to +5.8) |
| PAS 2.0 (VitalDB) | +7.3 (-0.7 to +16.1) | -2.5 (-7.3 to +2.3) | -4.4 (-10.7 to +2.3) |
| AnaSim (Su) | +1.0 (-5.6 to +8.4) | -11.4 (-15.9 to -6.8) | -18.1 (-24.0 to -12.3) |
| PAS 2.0 (Su) | -0.4 (-7.1 to +6.9) | -9.2 (-13.7 to -4.5) | -9.1 (-15.2 to -2.7) |
| AReS (as released, t_s=5 s) | +1.6 (-1.8 to +4.8) | -5.4 (-9.7 to -0.8) | -4.3 (-11.2 to +2.4) |
| AReS (anchored-base, exact 1 s) | +3.0 (-3.9 to +10.6) | -6.2 (-10.7 to -1.7) | -6.3 (-12.2 to -0.1) |

### Paired patient-level differences vs AnaSim (calibrated; comparator minus AnaSim)

| Comparator | Stopping-rule \|bias\| diff (95% CI) | Stopping-rule MAE diff (95% CI) | Unstopped \|bias\| diff (95% CI) |
|---|---|---|---|
| PAS 2.0 (VitalDB) | -0.9 (-2.0 to +1.7) | +1.0 (+0.0 to +2.1) | +0.2 (-1.2 to +1.7) |
| AnaSim (Su) | +9.0 (+6.5 to +10.7) | +3.7 (+1.8 to +5.6) | +8.1 (+5.2 to +9.7) |
| PAS 2.0 (Su) | +5.4 (+3.0 to +6.2) | +1.7 (+0.6 to +2.8) | +5.9 (+3.2 to +6.8) |
| AReS (as released, t_s=5 s) | +1.6 (-0.5 to +3.3) | +0.6 (-0.6 to +1.7) | +1.4 (-0.9 to +3.2) |
| AReS (anchored-base, exact 1 s) | +2.4 (+0.1 to +3.3) | +0.8 (-0.1 to +1.6) | +2.5 (-0.3 to +3.4) |

## 2. ECG heart rate prediction (n=159)

| Simulator | HR bias, all (95% CI) | HR MAE, all (95% CI) |
|---|---|---|
| AnaSim (calibrated) | +2.3 (+0.8 to +3.8) | 9.3 (8.5 to 10.2) |
| PAS 2.0 (VitalDB) | +1.2 (-0.3 to +2.7) | 9.2 (8.4 to 10.1) |
| AnaSim (Su) | +13.6 (+11.9 to +15.4) | 15.9 (14.6 to 17.3) |
| PAS 2.0 (Su) | +4.7 (+3.1 to +6.3) | 10.5 (9.6 to 11.5) |
| AReS (as released, t_s=5 s) | -2.2 (-3.6 to -0.7) | 9.2 (8.4 to 10.0) |
| AReS (anchored-base, exact 1 s) | +7.9 (+6.3 to +9.5) | 12.2 (11.1 to 13.4) |

## 3. Cuff-window baseline sensitivity (last reading `t <= +30 s`, n=96)

| Simulator | Stopping-rule bias (95% CI) | Unstopped bias (95% CI) | Stopping-rule MAE (95% CI) |
|---|---|---|---|
| AnaSim (calibrated) | -4.3 (-7.1 to -1.3) | -4.4 (-7.2 to -1.4) | 14.6 (12.9 to 16.2) |
| PAS 2.0 (VitalDB) | -3.5 (-6.4 to -0.4) | -4.6 (-7.4 to -1.6) | 15.0 (13.4 to 16.7) |
| AnaSim (Su) | -13.8 (-16.7 to -10.6) | -12.9 (-15.8 to -9.6) | 18.7 (16.5 to 20.9) |
| PAS 2.0 (Su) | -9.9 (-12.7 to -6.9) | -10.5 (-13.2 to -7.5) | 16.4 (14.6 to 18.3) |
| AReS (as released, t_s=5 s) | -6.1 (-8.9 to -3.2) | -5.9 (-8.7 to -3.1) | 15.2 (13.4 to 17.0) |
| AReS (anchored-base, exact 1 s) | -6.9 (-9.6 to -3.9) | -7.0 (-9.8 to -4.0) | 15.3 (13.6 to 17.0) |

Source: Garbe et al., DOSE-I: A Multimodal Biosignal Dataset of Procedural Sedation for Endoscopy ([Zenodo DOI 10.5281/zenodo.18483292](https://doi.org/10.5281/zenodo.18483292); technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570); AIME 2026).
