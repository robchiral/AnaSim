# VitalDB cardiac output, stroke volume, and SVR

Generated 2026-12-19.

EV1000 and Vigileo continuous CO and SV replays in ASA 1-3 cases without vasoactive infusions, transfusion, or EBL over 500 mL. Because pulse contour CO is uncalibrated, the primary endpoint is the mean paired pre-incision to surgery percentage change at least 15 min after incision; derived SVR uses MAP / CO in Wood units. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 286. Retained: 66 (TIVA: 42, Sevoflurane: 24; without vasoactive drugs: 27, paired pre-incision and surgery: 22).

## Pre-incision to surgery mean relative changes (without vasoactive drugs, paired)

| Subgroup | n | dMAP meas / pred (%) | dHR meas / pred (%) | dCO meas / pred (%) | dSV meas / pred (%) | dSVR meas / pred (%) |
|---|---:|---|---|---|---|---|
| All paired without vasoactive drugs | 22 | +16.9% / +11.6% | +6.3% / -4.1% | +4.6% / +0.5% | +0.5% / +4.9% | +15.1% / +11.3% |
| TIVA, all | 14 | +18.5% / +14.2% | +6.4% / -3.6% | +3.8% / -1.1% | -0.2% / +2.6% | +18.0% / +15.6% |
| TIVA, Open supine | 7 | +29.6% / +14.1% | +1.0% / -4.2% | +6.1% / -1.0% | +7.5% / +3.3% | +22.6% / +15.1% |
| TIVA, Other positions | 7 | +7.3% / +14.3% | +11.8% / -2.9% | +1.6% / -1.3% | -7.9% / +2.0% | +13.4% / +16.0% |
| Sevoflurane, all | 8 | +14.2% / +6.9% | +6.0% / -5.1% | +6.1% / +3.4% | +1.7% / +8.8% | +10.0% / +3.8% |

Open supine TIVA MAP % change error (predicted minus measured): -15.6 (-22.9 to -10.0), n=7 percentage points.
Open supine TIVA CO % change error (predicted minus measured): -7.1 (-17.3 to 1.9), n=7 percentage points.
Open supine TIVA SV % change error (predicted minus measured): -4.2 (-12.4 to 4.1), n=7 percentage points.
Open supine TIVA SVR (MAP/CO) % change error (predicted minus measured): -7.5 (-27.2 to 6.3), n=7 percentage points.

## Steady-state surgery medians (without vasoactive drugs; uncalibrated pulse contour values)

| Subgroup | n | CO meas / pred (L/min) | SV meas / pred (mL) | MAP/CO meas / pred (Wood) | MAP err (mmHg) |
|---|---:|---|---|---|---|
| All without vasoactive drugs | 27 | 4.20 / 3.81 | 63 / 61 | 19.2 / 23.0 | -0.6 (-5.8 to 5.0) |
| TIVA, Open supine | 9 | 3.70 / 3.45 | 63 / 60 | 25.3 / 25.4 | -4.2 (-11.1 to 2.9) |
| TIVA, Other positions | 10 | 4.40 / 3.85 | 64 / 62 | 18.5 / 23.3 | 2.7 (-4.1 to 10.5) |
| Sevoflurane, all | 8 | 4.60 / 3.95 | 65 / 60 | 18.1 / 19.1 | -0.7 (-12.5 to 10.9) |

EV1000 direct SVR during surgery (without vasoactive drugs, n=2): median measured 2056 vs predicted 1936 dyn*s/cm^5.

Exclusions: incomplete input history: 39; infusion rate and volume disagree: 85; insufficient HR before induction: 1; insufficient induction or surgery duration: 6; insufficient valid surgery CO/SV readings: 1; less than thirty seconds of zero delivery before induction: 8; no cuff MAP within 15 minutes before induction: 16; propofol delivery began before recording: 19; recorded volatile or nitrous oxide exposure: 44; short surgery window: 1.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
