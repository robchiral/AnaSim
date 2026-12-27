# MOVER external evaluation: acute vasoactive, beta-blocker, and reversal responses

Generated 2026-12-27. External evaluation with fixed AnaSim parameters. Screens isolated maintenance events at least 15 min after induction (>= 20 min and >= 5 min before extubation for neostigmine reversal) with no competing drug within ±5 min (±3 min for competing boluses on norepinephrine starts), a stable -3 to -1 min baseline, and at most one event per patient per arm. Scored against 1-min arterial catheter MAP (pulse pressure >= 12 mmHg) for vasopressors and beta-blockers and 1-min HR (ECG with pulse fallback) for reversal; dMAP uses +1 to +4 min peak for vasopressors, +1 to +6 min nadir for beta-blockers, and +1 to +5 min mean for glycopyrrolate and reversal. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.

## Acute response summary (measured vs predicted)

| Arm | n | Median dose | Pre-event MAP / HR | dMAP meas / pred (mmHg) | dMAP err (95% CI) | Peak/early dHR meas / pred (bpm) | Late dHR +4-8m meas / pred (bpm) |
|---|---:|---|---|---|---|---|---|
| Phenylephrine bolus (all) | 180 | 100.0 | 68 / 79 | +12.2 / +14.7 | 0.6 (-1.6 to 2.7) | -4.0 / -2.6 | -1.3 / -0.3 |
|   Phenylephrine 50 µg | 27 | 50.0 | 70 / 75 | +12.0 / +8.4 | -3.9 (-8.2 to -0.5) | -5.0 / -1.2 | -2.2 / -0.1 |
|   Phenylephrine 100 µg | 130 | 100.0 | 69 / 80 | +12.0 / +14.8 | 0.5 (-1.9 to 2.9) | -4.0 / -2.7 | -1.2 / -0.3 |
|   Phenylephrine 200 µg | 23 | 200.0 | 67 / 80 | +15.0 / +24.7 | 6.3 (-1.5 to 12.3) | -4.0 / -4.8 | -1.6 / -1.3 |
| Ephedrine bolus (all) | 180 | 5.0 | 69 / 63 | +12.0 / +11.2 | -2.0 (-4.3 to 0.3) | +5.0 / +4.4 | +3.0 / +4.5 |
|   Ephedrine 5 mg (first dose) | 56 | 5.0 | 69 / 61 | +10.0 / +11.5 | -0.5 (-4.1 to 2.9) | +5.0 / +4.3 | +5.5 / +4.2 |
|   Ephedrine 5 mg (repeat dose) | 67 | 5.0 | 68 / 63 | +12.0 / +7.6 | -7.7 (-12.3 to -3.5) | +4.0 / +3.5 | +2.0 / +3.6 |
|   Ephedrine 10 mg (first dose) | 39 | 10.0 | 69 / 63 | +17.0 / +20.9 | 4.6 (-0.4 to 10.3) | +6.0 / +7.3 | +5.0 / +7.3 |
|   Ephedrine 10 mg (repeat dose) | 18 | 10.0 | 68 / 65 | +10.0 / +10.8 | 0.1 (-3.5 to 3.6) | +4.0 / +5.8 | +1.9 / +5.9 |
| Norepinephrine infusion start | 22 | 3.0 | 68 / 90 | +5.5 / +9.1 | 3.6 (-0.3 to 7.4) | +0.0 / +0.1 | +0.4 / +0.5 |
| Esmolol bolus | 32 | 17.5 | 90 / 100 | -5.0 / -5.8 | 1.3 (-3.1 to 5.0) | -15.0 / -5.4 | -11.8 / -2.5 |
| Labetalol bolus | 21 | 5.0 | 102 / 81 | -6.0 / -8.2 | 1.7 (-3.5 to 6.7) | -4.0 / -3.6 | -1.6 / -3.6 |
| Neostigmine + Glycopyrrolate | 180 | 3.4 | 80 / 77 | +3.0 / -0.1 | -3.2 (-4.4 to -2.2) | +5.0 / +2.3 | +5.1 / +1.2 |
| Glycopyrrolate alone | 180 | 0.2 | 76 / 56 | +1.7 / +2.0 | -1.1 (-2.7 to 0.4) | +1.7 / +4.5 | +8.8 / +6.7 |

## Sustained +6 to +8 min dMAP (phenylephrine vs ephedrine)

- **Phenylephrine** (n=178): measured 5.4 mmHg (0.0 to 12.2) vs predicted 4.8 mmHg (3.5 to 6.1)
- **Ephedrine** (n=180): measured 9.0 mmHg (1.7 to 17.8) vs predicted 7.6 mmHg (4.3 to 11.6)

Exclusions: active volatile washout during neostigmine reversal: 133; incomplete post-event HR: 40; incomplete post-event arterial MAP: 7; unstable or missing pre-event HR: 343; unstable or missing pre-event arterial MAP: 220.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
