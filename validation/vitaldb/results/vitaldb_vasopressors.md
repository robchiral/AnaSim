# VitalDB continuous vasopressor infusions

Generated 2026-11-30.

## Methods

Replays eligible unique-subject domain cases (ASA 1-4, no RBC/FFP transfusion, EBL <= 1500 mL)
receiving a single continuous Orchestra norepinephrine (20 mcg/mL) or phenylephrine (100 mcg/mL)
infusion with invasive arterial MAP (Solar8000/ART_MBP) and ECG HR. Each case is run both with
the recorded pump infusion and as a zero-pressor counterfactual. Steady-state errors reflect
confounding by indication because pressors are started and titrated upward in patients who are
already more hypotensive than typical population predictions.

Eligible candidates: 29. Retained: 11.

## Active infusion steady state (model minus recorded)

| Drug | n | Median rate (mcg/kg/min) | MAP err WITH pressor (mmHg) | MAP err WITHOUT pressor (mmHg) | Modeled MAP gain (mmHg) | HR err WITH (bpm) | HR delta WITH-WITHOUT (bpm) |
|---|---:|---:|---|---|---|---|---|
| Norepinephrine | 2 | 0.036 | 9.0 (-5.4 to 23.3) | -0.8 (-17.5 to 15.9) | 9.8 (7.4 to 12.1) | 2.5 (-0.2 to 5.3) | -1.0 (-1.3 to -0.8) |
| Phenylephrine | 9 | 0.274 | 30.2 (17.2 to 44.0) | 18.1 (7.8 to 27.7) | 12.2 (8.7 to 16.5) | -7.5 (-13.3 to -1.4) | -0.6 (-1.6 to 0.0) |

## Acute infusion step-ups (+2 to +5 min vs preceding 3 min)

- **Phenylephrine** (13 step-ups, median +0.237 mcg/kg/min): recorded dMAP 1.0 (-5.3 to 8.3) vs model dMAP 6.5 (3.7 to 9.6) mmHg; recorded dHR 6.5 (-1.4 to 19.0) vs model dHR -0.8 (-1.5 to -0.1) bpm.

Exclusions:

- inactive or implausible pressor rate: 1
- incomplete input history: 4
- infusion rate and volume disagree: 4
- insufficient HR before induction: 1
- nitrous oxide exposure: 1
- pressor rate and volume disagree: 2
- recorded volatile or nitrous oxide exposure: 5

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.
