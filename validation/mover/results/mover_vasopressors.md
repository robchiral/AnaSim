# MOVER external validation: acute vasopressor, beta-blocker, and reversal responses

Generated 2026-11-30. Frozen AnaSim parameters (no refitting on MOVER).

## Methods

Screens settled intraoperative maintenance episodes (>= 15 min after Induction, no competing
vasoactive, autonomic, or anesthetic bolus within ±5 min, stable pre-event baseline over
-3 to -1 min) with 1-minute invasive arterial MAP (`MAP-ART A-line`) for vasopressors and
beta-blockers, and 1-minute ECG HR across all General Anesthesia cases for neostigmine +
glycopyrrolate versus glycopyrrolate alone. At most one isolated event per unique patient per
drug arm is evaluated.

## Acute response summary (recorded vs model)

| Arm | n | Median dose | Pre-event MAP / HR | Peak dMAP rec / mod (mmHg) | dMAP err (95% CI) | Peak/early dHR rec / mod (bpm) | Late dHR +4-8m rec / mod (bpm) |
|---|---:|---|---|---|---|---|---|
| Phenylephrine bolus (all) | 180 | 100.0 | 68 / 79 | +13.0 / +17.5 | 3.2 (1.1 to 5.1) | -4.5 / -3.4 | -1.3 / -1.2 |
|   Phenylephrine 50 mcg | 24 | 50.0 | 66 / 74 | +12.0 / +10.4 | -1.7 (-6.0 to 2.0) | -5.0 / -1.8 | -2.3 / -0.5 |
|   Phenylephrine 100 mcg | 133 | 100.0 | 69 / 79 | +12.0 / +17.6 | 4.0 (1.6 to 6.3) | -4.0 / -3.4 | -1.2 / -1.2 |
|   Phenylephrine 200 mcg | 23 | 200.0 | 67 / 80 | +15.0 / +22.5 | 3.7 (-4.1 to 10.6) | -5.0 / -4.8 | -2.4 / -2.5 |
| Ephedrine bolus (all) | 180 | 5.0 | 69 / 63 | +12.0 / +10.7 | -2.5 (-4.8 to -0.1) | +5.0 / +3.8 | +3.0 / +3.6 |
|   Ephedrine 5 mg (first dose) | 55 | 5.0 | 69 / 61 | +10.0 / +11.0 | -1.0 (-4.7 to 2.2) | +5.0 / +3.5 | +5.8 / +3.4 |
|   Ephedrine 5 mg (repeat dose) | 67 | 5.0 | 68 / 63 | +12.0 / +7.9 | -7.8 (-12.1 to -3.9) | +4.0 / +2.8 | +2.0 / +2.5 |
|   Ephedrine 10 mg (first dose) | 39 | 10.0 | 67 / 63 | +19.0 / +20.1 | 3.1 (-2.6 to 9.4) | +6.0 / +6.5 | +4.8 / +6.4 |
|   Ephedrine 10 mg (repeat dose) | 19 | 10.0 | 69 / 64 | +10.0 / +11.4 | 0.3 (-3.7 to 3.9) | +4.0 / +4.7 | +1.6 / +3.7 |
| Norepinephrine infusion start | 22 | 3.0 | 68 / 90 | +5.5 / +10.7 | 5.7 (1.8 to 9.6) | +0.0 / -1.1 | +0.4 / -1.0 |
| Esmolol bolus | 32 | 17.5 | 90 / 100 | -5.0 / -7.4 | -0.2 (-4.5 to 3.4) | -15.0 / -8.8 | -11.8 / -4.3 |
| Labetalol bolus | 22 | 5.0 | 102 / 82 | -6.0 / -10.9 | -0.1 (-4.8 to 5.3) | -4.5 / -6.4 | -1.7 / -6.3 |
| Neostigmine + Glycopyrrolate | 180 | 3.4 | 80 / 77 | +3.0 / +0.9 | -2.3 (-3.4 to -1.2) | +5.0 / +3.3 | +5.1 / +0.1 |
| Glycopyrrolate alone | 180 | 0.2 | 76 / 56 | +2.1 / +3.1 | -0.1 (-1.6 to 1.4) | +1.7 / +5.7 | +8.8 / +6.7 |

## Sustained +6 to +8 min dMAP (phenylephrine vs ephedrine)

- **Phenylephrine** (n=180): recorded 5.5 mmHg (0.0 to 12.7) vs model 6.3 mmHg (4.4 to 8.0)
- **Ephedrine** (n=180): recorded 8.8 mmHg (1.9 to 18.0) vs model 6.3 mmHg (2.4 to 10.6)

## Exclusions

- active volatile washout during neostigmine reversal: 133
- incomplete post-event HR: 40
- incomplete post-event arterial MAP: 6
- unstable or missing pre-event HR: 347
- unstable or missing pre-event arterial MAP: 234

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
