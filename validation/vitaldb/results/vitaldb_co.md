# VitalDB cardiac output, stroke volume, and SVR

Generated 2026-12-18.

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
| All paired untreated | 22 | +16.9% / +11.8% | +6.3% / -3.4% | +4.6% / +1.2% | +0.5% / +4.7% | +15.1% / +10.8% |
| TIVA, all | 14 | +18.5% / +14.5% | +6.4% / -2.9% | +3.8% / -0.4% | -0.2% / +2.6% | +18.0% / +15.1% |
| TIVA, Open supine | 7 | +29.6% / +14.5% | +1.0% / -3.3% | +6.1% / -0.2% | +7.5% / +3.1% | +22.6% / +14.6% |
| TIVA, Other positions | 7 | +7.3% / +14.5% | +11.8% / -2.4% | +1.6% / -0.7% | -7.9% / +2.0% | +13.4% / +15.5% |
| Sevoflurane, all | 8 | +14.2% / +7.0% | +6.0% / -4.3% | +6.1% / +4.0% | +1.7% / +8.5% | +10.0% / +3.3% |

Open supine TIVA MAP % change error (model minus recorded): -15.2 (-22.6 to -9.5), n=7 percentage points.
Open supine TIVA CO % change error (model minus recorded): -6.2 (-16.2 to 2.4), n=7 percentage points.
Open supine TIVA SV % change error (model minus recorded): -4.3 (-12.7 to 4.0), n=7 percentage points.
Open supine TIVA SVR (MAP/CO) % change error (model minus recorded): -8.0 (-27.8 to 5.5), n=7 percentage points.

## Steady-state surgery medians (untreated; uncalibrated pulse-contour absolute values)

| Subgroup | n | CO rec / mod (L/min) | SV rec / mod (mL) | MAP/CO rec / mod (Wood) | MAP err (mmHg) |
|---|---:|---|---|---|---|
| All untreated | 27 | 4.20 / 3.84 | 63 / 61 | 19.2 / 22.5 | -0.3 (-5.5 to 5.3) |
| TIVA, Open supine | 9 | 3.70 / 3.56 | 63 / 60 | 25.3 / 24.8 | -3.6 (-10.3 to 3.3) |
| TIVA, Other positions | 10 | 4.40 / 3.95 | 64 / 62 | 18.5 / 22.8 | 3.0 (-3.9 to 10.7) |
| Sevoflurane, all | 8 | 4.60 / 4.00 | 65 / 60 | 18.1 / 18.9 | -0.6 (-12.5 to 10.9) |

EV1000 direct SVR during surgery (untreated, n=2): median recorded 2056 vs model 1890 dyn*s/cm^5.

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
