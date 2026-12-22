# VitalDB continuous vasopressor infusions

Generated 2026-12-18.

Single continuous Orchestra norepinephrine at 20 µg/mL or phenylephrine at 100 µg/mL with arterial catheter MAP and ECG HR in ASA 1-4 cases without RBC/FFP transfusion or EBL over 1500 mL. Replays pair recorded infusions with no-vasopressor counterfactuals because steady-state errors are confounded by indication. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs (event-level CIs across patients for step-ups).

Eligible candidates: 49. Retained: 26.

## Active infusion steady state (predicted minus measured)

| Drug | n | Median rate (µg/kg/min) | MAP err WITH vasopressor (mmHg) | MAP err WITHOUT vasopressor (mmHg) | Predicted MAP gain (mmHg) | HR err WITH (bpm) | HR delta WITH-WITHOUT (bpm) |
|---|---:|---:|---|---|---|---|---|
| Norepinephrine | 11 | 0.021 | 15.0 (7.3 to 22.0) | 9.2 (1.0 to 15.9) | 5.7 (3.6 to 8.0) | -0.2 (-6.6 to 6.4) | 0.7 (0.2 to 1.2) |
| Phenylephrine | 15 | 0.287 | 17.9 (10.8 to 25.4) | 10.7 (3.9 to 17.6) | 7.1 (4.6 to 9.9) | -0.4 (-7.5 to 6.5) | -1.2 (-2.1 to -0.6) |

## Acute infusion step-ups (+2 to +5 min vs preceding 3 min)

- **Norepinephrine** (7 step-ups, median +0.019 µg/kg/min): measured dMAP -9.6 (-21.4 to -1.2) vs predicted dMAP 5.3 (3.4 to 7.1) mmHg; measured dHR -1.5 (-6.4 to 4.8) vs predicted dHR 0.4 (-0.2 to 1.1) bpm.
- **Phenylephrine** (19 step-ups, median +0.284 µg/kg/min): measured dMAP -1.6 (-7.0 to 3.8) vs predicted dMAP 5.1 (3.0 to 7.0) mmHg; measured dHR 4.3 (-1.6 to 12.9) vs predicted dHR -0.5 (-1.5 to 0.4) bpm.

Exclusions: desflurane exposure: 9; incomplete input history: 5; insufficient HR before induction: 1; nitrous oxide exposure: 1; no cuff MAP within 15 minutes before induction: 2; propofol delivery began before recording: 1; recorded volatile or nitrous oxide exposure: 4.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
