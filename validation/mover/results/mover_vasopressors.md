# MOVER external validation: acute vasopressor, beta-blocker, and reversal responses

Generated 2026-12-07. Frozen AnaSim parameters (no refitting on MOVER).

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
| Phenylephrine bolus (all) | 180 | 100.0 | 68 / 79 | +12.2 / +14.6 | 0.5 (-1.7 to 2.5) | -5.0 / -2.8 | -1.4 / -0.2 |
|   Phenylephrine 50 mcg | 26 | 50.0 | 69 / 74 | +12.0 / +7.8 | -3.9 (-7.8 to -0.8) | -5.0 / -1.3 | -2.4 / +0.0 |
|   Phenylephrine 100 mcg | 132 | 100.0 | 69 / 80 | +12.0 / +14.7 | 0.4 (-2.0 to 2.7) | -4.5 / -2.8 | -1.2 / -0.2 |
|   Phenylephrine 200 mcg | 22 | 200.0 | 67 / 82 | +15.0 / +24.2 | 6.1 (-2.3 to 13.0) | -4.5 / -5.1 | -2.0 / -1.4 |
| Ephedrine bolus (all) | 180 | 5.0 | 69 / 63 | +12.0 / +11.0 | -2.0 (-4.4 to 0.1) | +5.0 / +4.6 | +3.2 / +4.4 |
|   Ephedrine 5 mg (first dose) | 57 | 5.0 | 69 / 61 | +10.0 / +11.2 | -0.9 (-4.7 to 2.4) | +5.0 / +4.5 | +5.8 / +4.5 |
|   Ephedrine 5 mg (repeat dose) | 66 | 5.0 | 68 / 63 | +12.0 / +8.6 | -7.5 (-12.3 to -3.1) | +4.0 / +3.4 | +2.0 / +3.4 |
|   Ephedrine 10 mg (first dose) | 39 | 10.0 | 69 / 63 | +17.0 / +21.1 | 4.6 (-0.5 to 10.3) | +6.0 / +7.4 | +5.0 / +7.4 |
|   Ephedrine 10 mg (repeat dose) | 18 | 10.0 | 68 / 65 | +10.0 / +12.7 | 0.6 (-3.4 to 4.3) | +4.0 / +5.4 | +1.9 / +4.4 |
| Norepinephrine infusion start | 22 | 3.0 | 68 / 90 | +5.5 / +8.1 | 3.1 (-0.7 to 6.9) | +0.0 / +0.2 | +0.4 / +0.8 |
| Esmolol bolus | 32 | 17.5 | 90 / 100 | -5.0 / -7.6 | -0.4 (-4.8 to 3.1) | -15.0 / -8.3 | -11.8 / -3.4 |
| Labetalol bolus | 22 | 5.0 | 102 / 82 | -6.0 / -11.2 | -0.7 (-5.4 to 4.7) | -4.5 / -6.1 | -1.7 / -6.0 |
| Neostigmine + Glycopyrrolate | 180 | 3.4 | 80 / 77 | +3.0 / +0.1 | -3.2 (-4.3 to -2.1) | +5.0 / +3.6 | +5.1 / +0.8 |
| Glycopyrrolate alone | 180 | 0.2 | 76 / 56 | +1.7 / +2.2 | -1.1 (-2.6 to 0.4) | +1.7 / +5.7 | +8.8 / +7.0 |

## Sustained +6 to +8 min dMAP (phenylephrine vs ephedrine)

- **Phenylephrine** (n=178): recorded 5.5 mmHg (0.0 to 12.6) vs model 4.2 mmHg (2.9 to 5.6)
- **Ephedrine** (n=180): recorded 9.0 mmHg (1.9 to 18.0) vs model 6.6 mmHg (2.4 to 11.2)

## Exclusions

- active volatile washout during neostigmine reversal: 133
- incomplete post-event HR: 40
- incomplete post-event arterial MAP: 7
- unstable or missing pre-event HR: 347
- unstable or missing pre-event arterial MAP: 226

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
