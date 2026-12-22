# VitalDB anesthetic comparisons

Generated 2026-12-18. Unfitted isolated replays at 1-s steps sampled every 5 s, requiring at least 10 usable minutes per case with seed 20261013. Errors are predicted minus measured with 2,000-resample patient bootstrap 95% CIs.

## Propofol and BIS

Propofol delivery comes from `PPF20_RATE` (20 mg/mL), integrated in mL and checked against cumulative `PPF20_VOL` (with syringe-change counter resets unwrapped) within 5% or 0.5 mL. Delivery gaps over 5 s, supplemental propofol/midazolam/fentanyl boluses, dexmedetomidine pumps, volatile or N₂O exposure, and BIS samples with SQI below 90 are excluded. The comparator is a constant BIS of 40.

Cases with the required tracks: 1986. After metadata rules: 1969.
Screened: 1969. Retained: 218 (all eligible).

| Phase | Patients | Usable minutes | Bias (95% CI) | MAE (95% CI) | RMSE (95% CI) | Comparator MAE (95% CI) |
|---|---:|---:|---|---|---|---|
| all | 218 | 10914.6 | -6.55 (-7.73 to -5.42) | 11.09 (10.46 to 11.78) | 13.11 (12.44 to 13.75) | 9.68 (9.19 to 10.18) |
| induction | 201 | 858.3 | -9.75 (-11.37 to -8.18) | 15.99 (15.03 to 16.94) | 17.86 (16.90 to 18.80) | 16.41 (15.42 to 17.44) |
| maintenance | 213 | 6753.2 | -5.71 (-6.90 to -4.53) | 9.72 (9.01 to 10.44) | 11.03 (10.37 to 11.74) | 7.10 (6.63 to 7.64) |
| emergence | 124 | 472.8 | -5.75 (-7.72 to -3.58) | 11.71 (10.51 to 12.98) | 12.90 (11.69 to 14.14) | 21.29 (19.68 to 22.84) |

Paired all-phase MAE difference, AnaSim minus comparator: 1.41 (0.79 to 2.01).
AnaSim has lower MAE in 79 of 218 patients.
Usable endpoint coverage: median 47.7% (IQR 38.1% to 56.6%) of the replay sampling interval.

| Subgroup (all phases) | Patients | Bias (95% CI) | MAE (95% CI) | RMSE (95% CI) |
|---|---:|---|---|---|
| Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, BMI ≤ 32) | 96 | -4.77 (-6.52 to -3.10) | 10.48 (9.64 to 11.43) | 12.48 (11.66 to 13.35) |
| Age under 45 | 36 | 0.76 (-1.69 to 3.30) | 9.52 (8.65 to 10.42) | 11.45 (10.53 to 12.34) |
| Age 45-59 | 69 | -5.53 (-7.12 to -3.95) | 9.65 (8.81 to 10.52) | 11.80 (10.90 to 12.74) |
| Age 60-69 | 71 | -10.05 (-12.10 to -7.98) | 12.95 (11.53 to 14.37) | 14.85 (13.62 to 16.25) |
| Age 70 and over | 42 | -8.58 (-10.91 to -6.29) | 11.65 (10.19 to 13.14) | 13.77 (12.36 to 15.20) |
| BMI under 30 | 213 | -6.54 (-7.71 to -5.37) | 11.10 (10.41 to 11.77) | 13.13 (12.50 to 13.80) |
| BMI 30 and over | 5 | -6.91 (-14.99 to 0.10) | 10.88 (7.13 to 17.32) | 12.60 (8.90 to 18.75) |

Exclusions: delivery history starts too late for induction: 7; gas monitoring began after propofol induction: 117; incomplete input history: 1025; infusion rate and volume disagree by more than five percent or 0.5 mL: 95; invalid or absent remifentanil delivery: 1; invalid or insufficient propofol delivery: 1; less than ten minutes of usable endpoint measurements: 1; less than thirty seconds of zero delivery before induction: 82; propofol delivery began before recording: 143; recorded volatile or nitrous oxide exposure: 279.

## Sevoflurane uptake

Recorded inspired sevoflurane, tidal volume, and respiratory rate drive `VolatilePK` with PBW-based anatomic dead space (2.2 mL/kg PBW), age-dependent PPV alveolar dead space, assumed cardiac output 5 L/min (plus BSA-scaled `max(2.5, 2.6 * BSA)` L/min, 3 L/min, and 7 L/min sensitivity runs), and fixed patient FRC. The comparator sets end-tidal concentration equal to recorded inspired concentration.

Cases with the required tracks: 2290. After metadata rules: 2290.
Screened: 2290. Retained: 305 (all eligible).

| Phase | Patients | Usable minutes | Bias (vol%, 95% CI) | MAE (vol%, 95% CI) | RMSE (vol%, 95% CI) | Comparator MAE (vol%, 95% CI) |
|---|---:|---:|---|---|---|---|
| all | 305 | 46436.0 | 0.01 (0.01 to 0.02) | 0.09 (0.08 to 0.09) | 0.15 (0.14 to 0.16) | 0.36 (0.35 to 0.37) |
| washin | 305 | 2776.4 | -0.05 (-0.07 to -0.04) | 0.23 (0.22 to 0.25) | 0.42 (0.39 to 0.44) | 0.66 (0.63 to 0.68) |
| maintenance | 305 | 41617.8 | 0.02 (0.02 to 0.03) | 0.07 (0.07 to 0.07) | 0.09 (0.08 to 0.09) | 0.33 (0.32 to 0.34) |
| washout | 291 | 2036.6 | -0.02 (-0.03 to -0.01) | 0.11 (0.10 to 0.12) | 0.13 (0.12 to 0.14) | 0.39 (0.38 to 0.41) |

Paired all-phase MAE difference, AnaSim minus comparator: -0.27 (-0.28 to -0.26).
AnaSim has lower MAE in 304 of 305 patients.
Usable endpoint coverage: median 97.8% (IQR 96.2% to 98.7%) of the replay sampling interval.

| Subgroup (all phases) | Patients | Bias (vol%, 95% CI) | MAE (vol%, 95% CI) | RMSE (vol%, 95% CI) |
|---|---:|---|---|---|
| Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, BMI ≤ 32) | 95 | 0.01 (0.00 to 0.02) | 0.09 (0.08 to 0.09) | 0.15 (0.14 to 0.16) |
| Age under 45 | 64 | -0.00 (-0.02 to 0.01) | 0.09 (0.08 to 0.10) | 0.17 (0.15 to 0.19) |
| Age 45-59 | 122 | 0.01 (0.00 to 0.02) | 0.09 (0.08 to 0.09) | 0.14 (0.13 to 0.16) |
| Age 60-69 | 72 | 0.02 (0.01 to 0.03) | 0.08 (0.07 to 0.09) | 0.15 (0.13 to 0.16) |
| Age 70 and over | 47 | 0.03 (0.01 to 0.04) | 0.09 (0.08 to 0.09) | 0.15 (0.13 to 0.16) |
| BMI under 30 | 293 | 0.01 (0.01 to 0.02) | 0.09 (0.08 to 0.09) | 0.15 (0.14 to 0.16) |
| BMI 30 and over | 12 | 0.05 (0.02 to 0.07) | 0.10 (0.08 to 0.11) | 0.17 (0.14 to 0.19) |

Cardiac output sensitivity (all-phase and maintenance mean error in vol%, 95% CI):

| Assumed CO (L/min) | All Bias (vol%) | All MAE (vol%) | Maint Bias (vol%) | Maint MAE (vol%) |
|---|---:|---:|---:|---:|
| 3.0 | 0.08 (0.08 to 0.09) | 0.12 (0.12 to 0.13) | 0.10 (0.09 to 0.10) | 0.11 (0.10 to 0.11) |
| max(2.5, 2.6 x BSA) | 0.03 (0.02 to 0.04) | 0.09 (0.09 to 0.09) | 0.04 (0.03 to 0.05) | 0.07 (0.07 to 0.08) |
| 5.0 | 0.01 (0.01 to 0.02) | 0.09 (0.08 to 0.09) | 0.02 (0.02 to 0.03) | 0.07 (0.07 to 0.07) |
| 7.0 | -0.03 (-0.04 to -0.02) | 0.09 (0.09 to 0.09) | -0.03 (-0.03 to -0.02) | 0.08 (0.07 to 0.08) |

Exclusions: expired sevoflurane already present at recording start: 22; incomplete input history: 316; insufficient sevoflurane exposure in common interval: 2; recorded nitrous oxide exposure: 3; sevoflurane exposure already present or insufficient exposure: 1311; short zero-agent baseline or exposure interval: 262; ventilation inputs outside comparison range: 58; ventilation recording began after sevoflurane exposure: 11.

Per-patient outputs: `vitaldb_anesthetics.json`, `vitaldb_anesthetics_cases.csv`. Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
