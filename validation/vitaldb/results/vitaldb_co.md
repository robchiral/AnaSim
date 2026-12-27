# VitalDB cardiac output, stroke volume, and SVR

Generated 2026-12-27.

EV1000 and Vigileo continuous CO and SV replays in ASA 1-3 cases without vasoactive infusions, transfusion, or EBL over 500 mL. Because pulse contour CO is uncalibrated, the primary endpoint is the mean paired pre-incision to surgery percentage change at least 15 min after incision; derived SVR uses MAP / CO in Wood units. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 286. Retained: 66 (TIVA: 42, Sevoflurane: 24; without vasoactive drugs: 27, paired pre-incision and surgery: 22).

## Pre-incision to surgery mean relative changes (without vasoactive drugs, paired)

| Subgroup | n | dMAP meas / pred (%) | dHR meas / pred (%) | dCO meas / pred (%) | dSV meas / pred (%) | dSVR meas / pred (%) |
|---|---:|---|---|---|---|---|
| All paired without vasoactive drugs | 22 | +16.9% / +10.8% | +6.3% / -3.6% | +4.6% / -0.7% | +0.5% / +3.1% | +15.1% / +11.8% |
| TIVA, all | 14 | +18.5% / +13.4% | +6.4% / -2.4% | +3.8% / -1.8% | -0.2% / +0.7% | +18.0% / +15.4% |
| TIVA, Open supine | 7 | +29.6% / +14.0% | +1.0% / -2.9% | +6.1% / -1.7% | +7.5% / +1.2% | +22.6% / +15.9% |
| TIVA, Other positions | 7 | +7.3% / +12.9% | +11.8% / -1.9% | +1.6% / -1.9% | -7.9% / +0.2% | +13.4% / +14.8% |
| Sevoflurane, all | 8 | +14.2% / +6.2% | +6.0% / -5.6% | +6.1% / +1.1% | +1.7% / +7.2% | +10.0% / +5.4% |

Open supine TIVA MAP % change error (predicted minus measured): -15.6 (-23.5 to -9.6), n=7 percentage points.
Open supine TIVA CO % change error (predicted minus measured): -7.8 (-17.9 to 1.2), n=7 percentage points.
Open supine TIVA SV % change error (predicted minus measured): -6.3 (-14.7 to 2.4), n=7 percentage points.
Open supine TIVA SVR (MAP/CO) % change error (predicted minus measured): -6.7 (-27.4 to 7.4), n=7 percentage points.

## Steady-state surgery medians (without vasoactive drugs; uncalibrated pulse contour values)

| Subgroup | n | CO meas / pred (L/min) | SV meas / pred (mL) | MAP/CO meas / pred (Wood) | MAP err (mmHg) |
|---|---:|---|---|---|---|
| All without vasoactive drugs | 27 | 4.20 / 3.74 | 63 / 58 | 19.2 / 22.6 | -1.4 (-6.7 to 4.2) |
| TIVA, Open supine | 9 | 3.70 / 3.41 | 63 / 56 | 25.3 / 25.8 | -5.7 (-12.4 to 0.8) |
| TIVA, Other positions | 10 | 4.40 / 3.73 | 64 / 59 | 18.5 / 23.5 | 1.0 (-6.1 to 8.9) |
| Sevoflurane, all | 8 | 4.60 / 3.94 | 65 / 60 | 18.1 / 19.3 | 0.5 (-11.4 to 12.3) |

EV1000 direct SVR during surgery (without vasoactive drugs, n=2): median measured 2056 vs predicted 1958 dyn*s/cm^5.

Exclusions: incomplete input history: 39; infusion rate and volume disagree: 85; insufficient HR before induction: 1; insufficient induction or surgery duration: 6; insufficient valid surgery CO/SV readings: 1; less than thirty seconds of zero delivery before induction: 8; no cuff MAP within 15 minutes before induction: 16; propofol delivery began before recording: 19; recorded volatile or nitrous oxide exposure: 44; short surgery window: 1.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
