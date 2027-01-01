# VitalDB sevoflurane uptake comparison

Generated 2027-01-01. Unfitted isolated replays at 1-s steps sampled every 5 s, requiring at least 10 usable minutes per case with seed 20261013. Errors are predicted minus measured with 2,000-resample patient bootstrap 95% CIs.

## Sevoflurane uptake

Recorded inspired sevoflurane, tidal volume, and respiratory rate drive `VolatilePK` with ETT-adjusted anatomic dead space, age-dependent PPV alveolar dead space, BSA-scaled cardiac output (`max(2.5, 2.6 * BSA)` L/min), and fixed patient FRC. The comparator sets end-tidal concentration equal to recorded inspired concentration.

Cases with the required tracks: 2234. After metadata rules: 2234.
Screened: 2234. Retained: 273 (all eligible).

| Phase | Patients | Usable minutes | Bias (vol%, 95% CI) | MAE (vol%, 95% CI) | RMSE (vol%, 95% CI) | Comparator MAE (vol%, 95% CI) |
|---|---:|---:|---|---|---|---|
| all | 273 | 43227.4 | 0.02 (0.02 to 0.03) | 0.09 (0.08 to 0.09) | 0.15 (0.14 to 0.16) | 0.36 (0.35 to 0.37) |
| washin | 273 | 2481.0 | -0.03 (-0.05 to -0.02) | 0.24 (0.22 to 0.25) | 0.42 (0.39 to 0.45) | 0.66 (0.64 to 0.69) |
| maintenance | 273 | 38868.7 | 0.03 (0.02 to 0.04) | 0.07 (0.07 to 0.08) | 0.09 (0.08 to 0.09) | 0.33 (0.32 to 0.34) |
| washout | 263 | 1874.7 | -0.04 (-0.05 to -0.02) | 0.12 (0.11 to 0.12) | 0.14 (0.13 to 0.15) | 0.41 (0.39 to 0.42) |

Paired all-phase MAE difference, AnaSim minus comparator: -0.27 (-0.28 to -0.26).
AnaSim has lower MAE in 272 of 273 patients.
Usable endpoint coverage: median 97.7% (IQR 96.1% to 98.6%) of the replay sampling interval.

| Subgroup (all phases) | Patients | Bias (vol%, 95% CI) | MAE (vol%, 95% CI) | RMSE (vol%, 95% CI) |
|---|---:|---|---|---|
| Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, BMI ≤ 32) | 79 | 0.02 (0.01 to 0.03) | 0.09 (0.08 to 0.09) | 0.15 (0.14 to 0.16) |
| Age under 45 | 56 | 0.01 (-0.01 to 0.02) | 0.09 (0.08 to 0.10) | 0.16 (0.14 to 0.18) |
| Age 45-59 | 108 | 0.02 (0.01 to 0.03) | 0.09 (0.08 to 0.09) | 0.15 (0.13 to 0.16) |
| Age 60-69 | 66 | 0.03 (0.02 to 0.04) | 0.08 (0.07 to 0.09) | 0.14 (0.13 to 0.16) |
| Age 70 and over | 43 | 0.04 (0.02 to 0.05) | 0.09 (0.08 to 0.10) | 0.15 (0.13 to 0.16) |
| BMI under 30 | 264 | 0.02 (0.02 to 0.03) | 0.09 (0.08 to 0.09) | 0.15 (0.14 to 0.16) |
| BMI 30 and over | 9 | 0.04 (0.01 to 0.07) | 0.10 (0.09 to 0.11) | 0.16 (0.14 to 0.19) |

Exclusions: expired sevoflurane already present at recording start: 19; incomplete input history: 239; insufficient sevoflurane exposure in common interval: 2; recorded desflurane exposure: 137; recorded nitrous oxide exposure: 3; sevoflurane exposure already present or insufficient exposure: 1296; short zero-agent baseline or exposure interval: 202; ventilation inputs outside comparison range: 53; ventilation recording began after sevoflurane exposure: 10.

Per-patient outputs: `vitaldb_anesthetics.json`, `vitaldb_anesthetics_cases.csv`. Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
