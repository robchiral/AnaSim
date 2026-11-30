# VitalDB cardiac output, stroke volume, and SVR

Generated 2026-11-30.

## Methods

Replays all eligible unique-subject domain cases (ASA 1-3, no vasoactive infusions or transfusion,
EBL <= 500 mL) recording EV1000 or Vigileo continuous CO and SV. Because pulse-contour CO monitors
are uncalibrated and typically placed after induction, the primary endpoint is the paired percentage
change from the pre-incision window to surgery (>= 15 min after incision) in untreated patients.
Derived SVR uses MAP / CO (Wood units) alongside EV1000 SVR when recorded.

Eligible candidates: 286. Retained: 66 (TIVA: 42, Sevoflurane: 24; untreated: 27, paired pre-incision + surgery: 22).

## Pre-incision to surgery relative changes (untreated, paired)

| Subgroup | n | dMAP rec / mod (%) | dHR rec / mod (%) | dCO rec / mod (%) | dSV rec / mod (%) | dSVR rec / mod (%) |
|---|---:|---|---|---|---|---|
| All paired untreated | 22 | +16.9% / +12.3% | +6.3% / -7.6% | +4.6% / -3.3% | +0.5% / +5.1% | +15.1% / +16.3% |
| TIVA, all | 14 | +18.5% / +13.6% | +6.4% / -4.9% | +3.8% / -4.7% | -0.2% / +0.4% | +18.0% / +19.3% |
| TIVA, Open supine | 7 | +29.6% / +14.2% | +1.0% / -6.8% | +6.1% / -4.8% | +7.5% / +2.0% | +22.6% / +19.8% |
| TIVA, Other positions | 7 | +7.3% / +13.0% | +11.8% / -2.9% | +1.6% / -4.6% | -7.9% / -1.2% | +13.4% / +18.8% |
| Sevoflurane, all | 8 | +14.2% / +10.0% | +6.0% / -12.3% | +6.1% / -1.0% | +1.7% / +13.4% | +10.0% / +10.9% |

Open supine TIVA MAP % change error (model minus recorded): -15.4 (-24.3 to -7.2), n=7 percentage points.
Open supine TIVA CO % change error (model minus recorded): -10.9 (-19.6 to -3.4), n=7 percentage points.
Open supine TIVA SV % change error (model minus recorded): -5.5 (-13.3 to 2.2), n=7 percentage points.
Open supine TIVA SVR (MAP/CO) % change error (model minus recorded): -2.8 (-22.7 to 10.0), n=7 percentage points.

## Steady-state surgery medians (untreated; uncalibrated pulse-contour absolute values)

| Subgroup | n | CO rec / mod (L/min) | SV rec / mod (mL) | MAP/CO rec / mod (Wood) | MAP err (mmHg) |
|---|---:|---|---|---|---|
| All untreated | 27 | 4.20 / 3.42 | 63 / 57 | 19.2 / 25.2 | 1.1 (-4.6 to 7.1) |
| TIVA, Open supine | 9 | 3.70 / 3.32 | 63 / 57 | 25.3 / 25.5 | -1.5 (-9.0 to 5.8) |
| TIVA, Other positions | 10 | 4.40 / 3.68 | 64 / 58 | 18.5 / 24.7 | 5.7 (-2.2 to 15.1) |
| Sevoflurane, all | 8 | 4.60 / 3.46 | 65 / 55 | 18.1 / 21.3 | -1.8 (-13.8 to 10.3) |

EV1000 direct SVR during surgery (untreated, n=2): median recorded 2056 vs model 2088 dyn*s/cm^5.

Exclusions:

- incomplete input history: 39
- infusion rate and volume disagree: 85
- insufficient HR before induction: 1
- insufficient induction or surgery duration: 6
- insufficient valid surgery CO/SV readings: 1
- less than thirty seconds of zero delivery before induction: 8
- no cuff MAP within 15 minutes before induction: 16
- propofol delivery began before recording: 19
- recorded volatile or nitrous oxide exposure: 44
- short surgery window: 1

Source: [Lee et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01411-5). VitalDB data are used under CC BY-NC-SA 4.0
and its data use agreement.
