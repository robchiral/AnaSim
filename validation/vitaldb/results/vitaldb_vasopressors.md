# VitalDB continuous vasopressor infusions

Generated 2026-12-27.

Single continuous Orchestra norepinephrine at 20 µg/mL or phenylephrine at 100 µg/mL with arterial catheter MAP and ECG HR in ASA 1-4 cases without RBC/FFP transfusion or EBL over 1500 mL. Replays pair recorded infusions with no-vasopressor counterfactuals because steady-state errors are confounded by indication. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs (patient-clustered bootstrap CIs for step-ups).

Eligible candidates: 49. Retained: 26.

## Active infusion steady state (predicted minus measured)

| Drug | n | Median rate (µg/kg/min) | MAP err WITH vasopressor (mmHg) | MAP err WITHOUT vasopressor (mmHg) | Predicted MAP gain (mmHg) | HR err WITH (bpm) | HR delta WITH-WITHOUT (bpm) |
|---|---:|---:|---|---|---|---|---|
| Norepinephrine | 11 | 0.021 | 15.6 (7.8 to 22.8) | 9.7 (1.1 to 16.6) | 5.9 (3.8 to 8.1) | -0.3 (-6.6 to 6.3) | 0.7 (0.1 to 1.1) |
| Phenylephrine | 15 | 0.287 | 18.2 (11.1 to 25.7) | 11.0 (4.3 to 18.2) | 7.2 (4.6 to 10.0) | -0.9 (-8.3 to 5.7) | -1.3 (-2.2 to -0.6) |

## Acute infusion step-ups (+2 to +5 min vs preceding 3 min)

- **Norepinephrine** (6 step-ups in 5 patients, median +0.016 µg/kg/min): measured dMAP -6.8 (-17.8 to +2.8) vs predicted dMAP +7.1 (+4.4 to +9.5) mmHg; measured dHR -1.4 (-7.5 to +8.8) vs predicted dHR +0.7 (-0.1 to +1.8) bpm.
- **Phenylephrine** (17 step-ups in 12 patients, median +0.284 µg/kg/min): measured dMAP -0.1 (-3.8 to +6.6) vs predicted dMAP +7.3 (+5.6 to +9.8) mmHg; measured dHR +5.2 (-0.9 to +16.5) vs predicted dHR -0.4 (-1.1 to +0.2) bpm.

Exclusions: desflurane exposure: 9; incomplete input history: 5; insufficient HR before induction: 1; nitrous oxide exposure: 1; no cuff MAP within 15 minutes before induction: 2; propofol delivery began before recording: 1; recorded volatile or nitrous oxide exposure: 4.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
