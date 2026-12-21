# VitalDB sevoflurane to BIS validation

Generated 2026-12-21.

## Methods

Replays recorded end-tidal sevoflurane (Primus/EXP_SEVO) through VolatilePK cerebral equilibration
and optional remifentanil infusions through RemifentanilPKEleveld into BISModel without fitting
parameters or offsets. Evaluates surgical maintenance (>= 15 min after incision to opend, SQI >= 90,
EtSevo >= 0.4%) and post-surgery washout against recorded BIS/BIS and a constant BIS=40 comparator.

Eligible candidates: 1295. Retained: 1081 (635 with remifentanil, 446 without).

## Surgical maintenance BIS (predicted minus recorded)

| Subgroup | n | Median EtMAC | Recorded / Model BIS | Bias (95% CI) | MAE (95% CI) | Comparator MAE (BIS=40) |
|---|---:|---:|---|---|---|---|
| All maintenance | 1081 | 1.18 | 40.7 / 40.1 | -0.1 (-0.5 to 0.3) | 6.6 (6.4 to 6.8) | 6.7 (6.5 to 6.9) |
| Without remifentanil | 446 | 1.20 | 39.8 / 39.6 | 0.2 (-0.5 to 0.9) | 7.0 (6.6 to 7.4) | 7.1 (6.8 to 7.5) |
| With remifentanil | 635 | 1.17 | 41.2 / 40.5 | -0.3 (-0.8 to 0.1) | 6.3 (6.0 to 6.6) | 6.4 (6.1 to 6.6) |
| Age under 45 | 199 | 1.09 | 37.5 / 38.5 | 1.2 (0.2 to 2.2) | 7.2 (6.6 to 7.8) | 7.4 (7.0 to 7.9) |
| Age 45-59 | 387 | 1.17 | 39.4 / 39.5 | 0.4 (-0.4 to 1.1) | 6.6 (6.3 to 7.1) | 6.7 (6.3 to 7.0) |
| Age 60-69 | 293 | 1.21 | 41.7 / 40.6 | -1.2 (-1.9 to -0.4) | 6.2 (5.8 to 6.7) | 6.3 (5.9 to 6.7) |
| Age 70 and over | 202 | 1.25 | 42.2 / 41.6 | -0.8 (-1.7 to 0.1) | 6.6 (6.1 to 7.0) | 6.6 (6.0 to 7.2) |
| BMI under 30 | 1029 | 1.18 | 40.7 / 40.1 | -0.2 (-0.6 to 0.3) | 6.6 (6.4 to 6.9) | 6.6 (6.4 to 6.8) |
| BMI 30 and over | 52 | 1.14 | 39.6 / 39.7 | 0.6 (-1.1 to 2.6) | 6.8 (5.9 to 7.9) | 7.8 (6.7 to 8.9) |
| EtMAC under 0.85 | 49 | 0.76 | 45.3 / 50.5 | 9.6 (6.5 to 12.5) | 12.8 (10.6 to 15.3) | 9.1 (7.7 to 10.6) |
| EtMAC 0.85-1.05 | 174 | 0.98 | 42.9 / 42.6 | 0.5 (-0.6 to 1.5) | 7.1 (6.6 to 7.7) | 7.3 (6.7 to 7.9) |
| EtMAC 1.05 and over | 858 | 1.23 | 40.0 / 39.7 | -0.8 (-1.2 to -0.4) | 6.1 (5.9 to 6.4) | 6.4 (6.2 to 6.7) |

## Emergence / washout BIS

Retained emergence traces: n=542. Bias: 1.3 (0.1 to 2.5); MAE: 12.3 (11.6 to 12.9) (comparator BIS=40 MAE: 24.5 (23.9 to 25.3)).

Exclusions:

- incomplete EtSevo track: 15
- less than 10 min usable surgical maintenance BIS: 55
- nitrous oxide exposure: 3
- short surgery under 30 min: 56
- short usable BIS/sevoflurane overlap: 85

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.

