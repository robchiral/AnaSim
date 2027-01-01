# MOVER external evaluation: acute vasoactive, beta-blocker, and reversal responses

Generated 2027-01-01. External evaluation with fixed AnaSim parameters using matched balanced sevoflurane + fentanyl (EtSevo >= 0.2%) or propofol-remifentanil TIVA (charted active propofol infusion when EtSevo < 0.2% or absent), with paired zero-drug sham-drift subtraction. Screens isolated maintenance events at least 15 min after induction (>= 20 min, >= 15 min before emergence, and >= 5 min before extubation for neostigmine reversal) with no competing drug within ±5 min, no concurrent vasoactive infusion, constant norepinephrine rate during infusion evaluation, a stable -3 to -1 min baseline, and at most one event per patient per arm. Scored against 1-min arterial catheter MAP (pulse pressure >= 12 mmHg, flush spikes removed) for vasopressors and beta-blockers and 1-min HR (ECG with pulse fallback) for reversal; predicted summaries are masked to each patient's exact finite measured minutes (+1 to +4 min peak dMAP for vasopressors, +1 to +6 min nadir for beta-blockers, and +1 to +5 min mean for glycopyrrolate and reversal). Endpoint-specific sample sizes are reported when missing MAP/HR windows reduce n. Medians are reported alongside mean predicted minus measured errors with 500-resample patient bootstrap 95% CIs.

## Acute response summary (measured vs predicted)

| Arm | n | Median dose | Pre-event MAP / HR | dMAP meas / pred (mmHg) | dMAP err (95% CI) | Peak/early dHR meas / pred (bpm) | Late dHR +4-8m meas / pred (bpm) |
|---|---:|---|---|---|---|---|---|
| Phenylephrine bolus (all) | 180 | 100.0 | 67 / 78 | +14.0 / +14.7 | -0.6 (-2.7 to 1.4) | -5.0 / -2.6 | -1.3 / -0.8 |
|   Phenylephrine 50 µg | 31 | 50.0 | 69 / 73 | +12.0 / +8.3 | -3.6 (-7.1 to -0.4) | -5.0 / -1.3 | -1.8 / -0.4 |
|   Phenylephrine 100 µg | 124 | 100.0 | 67 / 79 | +14.2 / +14.9 | -0.8 (-3.6 to 1.9) | -5.0 / -2.6 | -1.0 / -0.8 |
|   Phenylephrine 200 µg | 25 | 200.0 | 67 / 79 | +16.0 / +24.5 | 4.5 (-2.3 to 11.4) | -5.0 / -5.2 | -1.4 / -2.0 |
| Ephedrine bolus (all) | 180 | 5.0 | 68 / 63 | +12.0 / +10.9 | -1.1 (-3.3 to 1.0) | +5.0 / +4.0 | +3.0 / +4.0 |
|   Ephedrine 5 mg (first dose) | 61 | 5.0 | 69 / 61 | +10.0 / +10.8 | -0.2 (-3.5 to 2.5) | +5.0 / +3.9 | +5.2 / +3.9 |
|   Ephedrine 5 mg (repeat dose) | 67 | 5.0 | 68 / 63 | +10.0 / +7.9 | -4.9 (-8.4 to -1.2) | +4.0 / +2.9 | +2.0 / +2.9 |
|   Ephedrine 10 mg (first dose) | 33 | 10.0 | 66 / 63 | +16.0 / +19.7 | 3.9 (-2.1 to 10.6) | +6.0 / +6.8 | +5.0 / +6.5 |
|   Ephedrine 10 mg (repeat dose) | 19 | 10.0 | 68 / 66 | +15.0 / +12.7 | 1.0 (-2.8 to 4.9) | +4.0 / +5.5 | +2.0 / +5.4 |
| Norepinephrine infusion start | 6 | 2.0 | 71 / 90 | +0.5 / +4.9 | 4.5 (-5.3 to 11.7) | +0.0 / -0.1 | +0.0 / +0.1 |
| Esmolol bolus | 33 | 10.0 | 90 / 94 | -6.0 / -5.5 | 4.3 (0.5 to 8.4) | -13.0 / -5.1 | -10.0 / -2.5 |
| Labetalol bolus | 19 | 5.0 | 102 / 81 | -6.0 / -8.7 | 1.5 (-3.6 to 8.4) | -4.0 / -3.8 | -1.6 / -3.6 |
| Neostigmine + Glycopyrrolate | 180 (MAP 162) | 3.0 | 79 / 74 | +2.0 / -0.6 | -2.7 (-3.4 to -1.9) | +6.0 / +2.2 | +6.1 / +0.5 |
| Glycopyrrolate alone | 180 (MAP 164) | 0.2 | 74 / 56 | +1.5 / +1.6 | -1.5 (-3.2 to -0.1) | +2.0 / +4.5 | +9.0 / +6.5 |

## Sustained +6 to +8 min dMAP (phenylephrine vs ephedrine)

- **Phenylephrine** (n=180): measured 6.0 mmHg (0.0 to 12.4) vs predicted 3.4 mmHg (2.7 to 4.8)
- **Ephedrine** (n=180): measured 8.3 mmHg (0.7 to 16.3) vs predicted 7.3 mmHg (5.6 to 10.2)

Background regimens simulated: balanced_sevo: 698, tiva: 80.

Exclusions: active volatile washout during neostigmine reversal: 30; desflurane, isoflurane, or nitrous oxide co-exposure: 70; incomplete post-event HR: 31; incomplete post-event arterial MAP: 8; low recorded EtSevo (<0.2%) without active propofol TIVA: 4; missing pre-event EtSevo without active propofol TIVA: 3; unstable or missing pre-event HR: 321; unstable or missing pre-event arterial MAP: 219.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
