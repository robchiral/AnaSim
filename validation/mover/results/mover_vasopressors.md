# MOVER external evaluation: acute vasoactive, beta-blocker, and reversal responses

Generated 2026-12-19. External evaluation with fixed AnaSim parameters. Screens isolated maintenance events at least 15 min after induction (>= 20 min and >= 5 min before extubation for neostigmine reversal) with no competing drug within ±5 min (±3 min for competing boluses on norepinephrine starts), a stable -3 to -1 min baseline, and at most one event per patient per arm. Scored against 1-min arterial catheter MAP (pulse pressure >= 12 mmHg) for vasopressors and beta-blockers and 1-min HR (ECG with pulse fallback) for reversal; dMAP uses +1 to +4 min peak for vasopressors, +1 to +6 min nadir for beta-blockers, and +1 to +5 min mean for glycopyrrolate and reversal. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.

## Acute response summary (measured vs predicted)

| Arm | n | Median dose | Pre-event MAP / HR | dMAP meas / pred (mmHg) | dMAP err (95% CI) | Peak/early dHR meas / pred (bpm) | Late dHR +4-8m meas / pred (bpm) |
|---|---:|---|---|---|---|---|---|
| Phenylephrine bolus (all) | 180 | 100.0 | 68 / 79 | +12.2 / +14.5 | 0.4 (-1.8 to 2.4) | -5.0 / -2.8 | -1.4 / -0.3 |
|   Phenylephrine 50 µg | 26 | 50.0 | 69 / 74 | +12.0 / +7.8 | -3.9 (-7.8 to -0.8) | -5.0 / -1.3 | -2.4 / +0.0 |
|   Phenylephrine 100 µg | 132 | 100.0 | 69 / 80 | +12.0 / +14.7 | 0.3 (-2.1 to 2.6) | -4.5 / -2.8 | -1.2 / -0.3 |
|   Phenylephrine 200 µg | 22 | 200.0 | 67 / 82 | +15.0 / +23.9 | 5.9 (-2.5 to 12.7) | -4.5 / -5.1 | -2.0 / -1.4 |
| Ephedrine bolus (all) | 180 | 5.0 | 69 / 63 | +12.0 / +11.0 | -1.8 (-4.2 to 0.4) | +5.0 / +4.5 | +3.2 / +4.5 |
|   Ephedrine 5 mg (first dose) | 57 | 5.0 | 69 / 61 | +10.0 / +11.3 | -0.7 (-4.5 to 2.6) | +5.0 / +4.4 | +5.8 / +4.5 |
|   Ephedrine 5 mg (repeat dose) | 66 | 5.0 | 68 / 63 | +12.0 / +8.7 | -7.2 (-12.0 to -2.8) | +4.0 / +3.5 | +2.0 / +3.4 |
|   Ephedrine 10 mg (first dose) | 39 | 10.0 | 69 / 63 | +17.0 / +21.2 | 4.7 (-0.4 to 10.3) | +6.0 / +7.5 | +5.0 / +7.4 |
|   Ephedrine 10 mg (repeat dose) | 18 | 10.0 | 68 / 65 | +10.0 / +12.9 | 0.7 (-3.1 to 4.4) | +4.0 / +5.6 | +1.9 / +4.9 |
| Norepinephrine infusion start | 22 | 3.0 | 68 / 90 | +5.5 / +8.5 | 3.4 (-0.4 to 7.2) | +0.0 / +0.1 | +0.4 / +0.7 |
| Esmolol bolus | 32 | 17.5 | 90 / 100 | -5.0 / -7.5 | -0.3 (-4.7 to 3.2) | -15.0 / -8.1 | -11.8 / -3.6 |
| Labetalol bolus | 22 | 5.0 | 102 / 82 | -6.0 / -11.1 | -0.6 (-5.3 to 4.6) | -4.5 / -7.5 | -1.7 / -7.3 |
| Neostigmine + Glycopyrrolate | 180 | 3.4 | 80 / 77 | +3.0 / +0.0 | -3.4 (-4.5 to -2.3) | +5.0 / +2.5 | +5.1 / +1.4 |
| Glycopyrrolate alone | 180 | 0.2 | 76 / 56 | +1.7 / +1.9 | -1.3 (-2.8 to 0.2) | +1.7 / +4.9 | +8.8 / +7.2 |

## Sustained +6 to +8 min dMAP (phenylephrine vs ephedrine)

- **Phenylephrine** (n=178): measured 5.5 mmHg (0.0 to 12.6) vs predicted 4.5 mmHg (3.2 to 6.1)
- **Ephedrine** (n=180): measured 9.0 mmHg (1.9 to 18.0) vs predicted 6.9 mmHg (3.3 to 11.3)

Exclusions: active volatile washout during neostigmine reversal: 133; incomplete post-event HR: 40; incomplete post-event arterial MAP: 7; unstable or missing pre-event HR: 347; unstable or missing pre-event arterial MAP: 226.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
