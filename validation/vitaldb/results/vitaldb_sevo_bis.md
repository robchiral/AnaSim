# VitalDB sevoflurane to BIS validation

Generated 2026-12-07.

## Methods

Replays recorded end-tidal sevoflurane (Primus/EXP_SEVO) through VolatilePK cerebral equilibration
and optional remifentanil infusions through RemifentanilPKEleveld into BISModel without fitting
parameters or offsets. Evaluates surgical maintenance (>= 15 min after incision to opend, SQI >= 90,
EtSevo >= 0.4%) and post-surgery washout against recorded BIS/BIS and a constant BIS=40 comparator.

Eligible candidates: 1295. Retained: 1081 (635 with remifentanil, 446 without).

## Surgical maintenance BIS (predicted minus recorded)

| Subgroup | n | Median EtMAC | Recorded / Model BIS | Bias (95% CI) | MAE (95% CI) | Comparator MAE (BIS=40) |
|---|---:|---:|---|---|---|---|
| All maintenance | 1081 | 1.03 | 40.7 / 40.5 | 0.3 (-0.1 to 0.7) | 6.7 (6.5 to 7.0) | 6.7 (6.5 to 6.9) |
| Without remifentanil | 446 | 1.05 | 39.8 / 39.6 | 0.5 (-0.2 to 1.2) | 7.2 (6.7 to 7.5) | 7.1 (6.8 to 7.5) |
| With remifentanil | 635 | 1.03 | 41.2 / 40.7 | 0.2 (-0.3 to 0.7) | 6.4 (6.2 to 6.7) | 6.4 (6.1 to 6.6) |
| Age under 45 | 199 | 0.96 | 37.5 / 39.7 | 2.3 (1.3 to 3.3) | 7.2 (6.6 to 7.9) | 7.4 (7.0 to 7.9) |
| Age 45-59 | 387 | 1.03 | 39.4 / 40.2 | 0.9 (0.1 to 1.6) | 6.7 (6.3 to 7.1) | 6.7 (6.3 to 7.0) |
| Age 60-69 | 293 | 1.06 | 41.7 / 40.7 | -1.0 (-1.7 to -0.1) | 6.4 (5.9 to 6.9) | 6.3 (5.9 to 6.7) |
| Age 70 and over | 202 | 1.10 | 42.2 / 41.4 | -0.9 (-1.8 to 0.2) | 6.8 (6.3 to 7.3) | 6.6 (6.0 to 7.2) |
| BMI under 30 | 1029 | 1.04 | 40.7 / 40.6 | 0.3 (-0.2 to 0.7) | 6.7 (6.5 to 7.0) | 6.6 (6.4 to 6.8) |
| BMI 30 and over | 52 | 1.00 | 39.6 / 40.1 | 1.3 (-0.6 to 3.1) | 6.9 (5.9 to 8.1) | 7.8 (6.7 to 8.9) |
| EtMAC under 0.85 | 120 | 0.77 | 44.0 / 48.0 | 6.8 (5.2 to 8.6) | 10.3 (9.0 to 11.5) | 7.9 (6.9 to 8.7) |
| EtMAC 0.85-1.05 | 457 | 0.97 | 41.1 / 41.7 | 0.7 (0.2 to 1.4) | 6.5 (6.2 to 6.8) | 6.9 (6.6 to 7.2) |
| EtMAC 1.05 and over | 504 | 1.16 | 39.6 / 38.6 | -1.6 (-2.2 to -1.1) | 6.1 (5.8 to 6.4) | 6.2 (6.0 to 6.5) |

## Emergence / washout BIS

Retained emergence traces: n=542. Bias: 1.9 (0.7 to 3.1); MAE: 11.5 (10.9 to 12.2) (comparator BIS=40 MAE: 24.5 (23.9 to 25.3)).

Exclusions:

- incomplete EtSevo track: 15
- less than 10 min usable surgical maintenance BIS: 55
- nitrous oxide exposure: 3
- short surgery under 30 min: 56
- short usable BIS/sevoflurane overlap: 85

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.

