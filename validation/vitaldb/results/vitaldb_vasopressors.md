# VitalDB continuous vasopressor infusions

Generated 2026-12-07.

## Methods

Replays eligible unique-subject domain cases (ASA 1-4, no RBC/FFP transfusion, EBL <= 1500 mL)
receiving a single continuous Orchestra norepinephrine (20 mcg/mL) or phenylephrine (100 mcg/mL)
infusion with invasive arterial MAP (Solar8000/ART_MBP) and ECG HR. Each case is run both with
the recorded pump infusion and as a zero-pressor counterfactual. Steady-state errors reflect
confounding by indication because pressors are started and titrated upward in patients who are
already more hypotensive than typical population predictions.

Eligible candidates: 49. Retained: 26.

## Active infusion steady state (model minus recorded)

| Drug | n | Median rate (mcg/kg/min) | MAP err WITH pressor (mmHg) | MAP err WITHOUT pressor (mmHg) | Modeled MAP gain (mmHg) | HR err WITH (bpm) | HR delta WITH-WITHOUT (bpm) |
|---|---:|---:|---|---|---|---|---|
| Norepinephrine | 11 | 0.021 | 16.6 (8.7 to 23.9) | 10.7 (3.1 to 17.2) | 5.9 (3.7 to 8.2) | -0.0 (-6.8 to 7.1) | 0.8 (0.2 to 1.2) |
| Phenylephrine | 15 | 0.287 | 18.9 (11.5 to 27.0) | 11.0 (4.2 to 18.1) | 7.9 (5.1 to 10.8) | -0.1 (-8.1 to 7.2) | -0.7 (-1.1 to -0.4) |

## Acute infusion step-ups (+2 to +5 min vs preceding 3 min)

- **Norepinephrine** (7 step-ups, median +0.019 mcg/kg/min): recorded dMAP -9.6 (-21.4 to -1.2) vs model dMAP 5.6 (3.4 to 7.5) mmHg; recorded dHR -1.5 (-6.4 to 4.8) vs model dHR 0.4 (-0.3 to 1.1) bpm.
- **Phenylephrine** (19 step-ups, median +0.284 mcg/kg/min): recorded dMAP -1.6 (-7.0 to 3.8) vs model dMAP 5.7 (3.3 to 7.9) mmHg; recorded dHR 4.3 (-1.6 to 12.9) vs model dHR -0.5 (-1.5 to 0.5) bpm.

Exclusions:

- desflurane exposure: 9
- incomplete input history: 5
- insufficient HR before induction: 1
- nitrous oxide exposure: 1
- no cuff MAP within 15 minutes before induction: 2
- propofol delivery began before recording: 1
- recorded volatile or nitrous oxide exposure: 4

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.
