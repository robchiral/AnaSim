# VitalDB sevoflurane to BIS evaluation

Generated 2027-01-01.

Unfitted replay of recorded `EXP_SEVO` and optional remifentanil infusions into `BISModel` during surgical maintenance from 15 min after incision with SQI >= 90 and EtSevo >= 0.4 vol%, plus emergence washout against a constant BIS=40 comparator. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 1205. Retained: 879 (531 with remifentanil, 348 without).

## Surgical maintenance BIS (predicted minus measured)

| Subgroup | n | Median brain MAC | Measured / Predicted BIS | Bias (95% CI) | MAE (95% CI) | Comparator MAE (BIS=40) |
|---|---:|---:|---|---|---|---|
| All maintenance | 879 | 1.20 | 40.7 / 40.0 | -1.0 (-1.4 to -0.6) | 6.1 (5.9 to 6.4) | 6.7 (6.5 to 7.0) |
| Without remifentanil | 348 | 1.22 | 40.3 / 39.5 | -1.1 (-1.8 to -0.4) | 6.4 (6.1 to 6.7) | 7.2 (6.8 to 7.5) |
| With remifentanil | 531 | 1.18 | 41.1 / 40.3 | -0.9 (-1.5 to -0.4) | 6.0 (5.7 to 6.2) | 6.4 (6.1 to 6.7) |
| Age under 45 | 156 | 1.11 | 37.6 / 38.2 | 0.0 (-0.9 to 1.2) | 6.5 (6.0 to 7.0) | 7.5 (7.0 to 8.1) |
| Age 45-59 | 311 | 1.18 | 39.4 / 39.4 | -0.7 (-1.3 to 0.0) | 6.1 (5.8 to 6.4) | 6.8 (6.4 to 7.1) |
| Age 60-69 | 245 | 1.22 | 41.7 / 40.4 | -1.9 (-2.7 to -1.2) | 5.9 (5.4 to 6.4) | 6.3 (5.9 to 6.7) |
| Age 70 and over | 167 | 1.26 | 42.3 / 41.5 | -1.3 (-2.3 to -0.4) | 6.2 (5.7 to 6.8) | 6.6 (6.0 to 7.2) |
| BMI under 30 | 843 | 1.20 | 40.9 / 40.0 | -1.0 (-1.5 to -0.6) | 6.1 (5.9 to 6.4) | 6.7 (6.4 to 6.9) |
| BMI 30 and over | 36 | 1.18 | 39.6 / 39.5 | -0.2 (-2.1 to 1.6) | 6.1 (5.2 to 7.1) | 7.8 (6.3 to 9.5) |
| Brain MAC under 0.85 | 26 | 0.76 | 48.5 / 49.9 | 3.9 (0.8 to 7.3) | 8.7 (6.9 to 10.7) | 11.2 (9.0 to 13.5) |
| Brain MAC 0.85-1.05 | 126 | 0.99 | 43.5 / 42.5 | -0.4 (-1.7 to 0.9) | 6.9 (6.4 to 7.5) | 7.6 (6.9 to 8.3) |
| Brain MAC 1.05 and over | 727 | 1.23 | 40.1 / 39.7 | -1.3 (-1.7 to -0.8) | 5.9 (5.7 to 6.1) | 6.4 (6.2 to 6.6) |

## Emergence / washout BIS

Retained emergence traces: n=461. Bias: -0.7 (-1.8 to 0.3); MAE: 11.0 (10.5 to 11.6) (comparator BIS=40 MAE: 24.7 (23.9 to 25.4)).

Exclusions: desflurane co-exposure: 101; incomplete EtSevo track: 13; invalid remifentanil delivery: 1; large EtSevo dropout during maintenance: 38; less than 10 min usable surgical maintenance BIS: 41; nitrous oxide exposure: 3; short surgery under 30 min: 54; short usable BIS/sevoflurane overlap: 75.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.

