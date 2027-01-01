# VitalDB cardiac output, stroke volume, and SVR

Generated 2027-01-01.

EV1000 and Vigileo continuous CO and SV replays in ASA 1-3 cases without vasoactive infusions, transfusion, or EBL over 500 mL. Because pulse contour CO is uncalibrated, the primary endpoint is the mean paired pre-incision to surgery percentage change at least 15 min after incision; derived SVR uses MAP / CO in Wood units. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Eligible candidates: 294. Retained: 153 (TIVA: 139, Sevoflurane: 14; without vasoactive drugs: 71, paired pre-incision and surgery: 62).

## Pre-incision to surgery mean relative changes (without vasoactive drugs, paired)

| Subgroup | n | dMAP meas / pred (%) | dHR meas / pred (%) | dCO meas / pred (%) | dSV meas / pred (%) | d(MAP/CO) meas / pred (%) |
|---|---:|---|---|---|---|---|
| All paired without vasoactive drugs | 62 | +18.9% / +13.7% | +16.5% / -1.9% | +24.6% / -1.6% | +7.5% / +0.3% | +1.8% / +15.8% |
| TIVA, all | 58 | +19.8% / +14.1% | +16.3% / -1.7% | +25.5% / -1.9% | +8.4% / -0.2% | +2.2% / +16.4% |
| TIVA, Open supine | 31 | +20.7% / +14.4% | +11.4% / -2.0% | +24.7% / -1.6% | +12.0% / +0.4% | +2.5% / +16.5% |
| TIVA, Laparoscopic/robotic supine | 6 | +21.1% / +13.8% | +21.1% / -2.0% | +43.6% / -1.4% | +18.2% / +0.4% | -10.7% / +15.3% |
| TIVA, Other positions | 21 | +18.2% / +13.6% | +22.3% / -1.1% | +21.6% / -2.4% | +0.2% / -1.3% | +5.5% / +16.4% |
| Sevoflurane, all | 4 | +5.5% / +8.4% | +18.4% / -5.1% | +10.6% / +1.8% | -4.7% / +7.3% | -4.0% / +7.0% |

Open supine TIVA MAP % change error (predicted minus measured): -6.3 (-12.8 to 0.5), n=31 percentage points.
Open supine TIVA CO % change error (predicted minus measured): -26.3 (-42.4 to -12.5), n=31 percentage points.
Open supine TIVA SV % change error (predicted minus measured): -11.6 (-20.9 to -1.5), n=31 percentage points.
Open supine TIVA MAP/CO % change error (predicted minus measured): 14.0 (3.7 to 22.8), n=31 percentage points.

## Steady-state surgery medians (without vasoactive drugs; uncalibrated pulse contour values)

| Subgroup | n | CO meas / pred (L/min) | SV meas / pred (mL) | MAP/CO meas / pred (Wood) | MAP err (mmHg) |
|---|---:|---|---|---|---|
| All without vasoactive drugs | 71 | 5.00 / 3.83 | 69 / 60 | 18.2 / 21.6 | -4.0 (-6.7 to -1.1) |
| TIVA, Open supine | 36 | 4.25 / 3.64 | 64 / 59 | 19.2 / 22.0 | -4.8 (-8.9 to -0.7) |
| TIVA, Laparoscopic/robotic supine | 6 | 6.50 / 3.64 | 84 / 56 | 13.5 / 21.2 | -1.1 (-13.7 to 15.7) |
| TIVA, Other positions | 25 | 5.10 / 3.94 | 69 / 63 | 17.4 / 20.7 | -4.0 (-8.4 to 0.5) |
| Sevoflurane, all | 4 | 4.90 / 4.07 | 66 / 62 | 18.1 / 20.9 | -0.5 (-7.8 to 5.2) |

EV1000 direct SVR during surgery (without vasoactive drugs, n=13, predicted as (MAP - RAP)/CO * 80): median measured 1273 vs predicted 1690 dyn*s/cm^5.

Exclusions: baseline measured after remifentanil onset: 23; incomplete input history: 12; infusion rate and volume disagree: 1; insufficient HR before induction: 1; insufficient induction or surgery duration: 9; insufficient valid surgery CO/SV readings: 1; less than thirty seconds of zero delivery before induction: 8; no cuff MAP within 15 minutes before induction: 23; propofol delivery began before recording: 19; propofol rate and volume disagree in first 5 min: 1; propofol volume ramp-down during induction: 9; recorded desflurane exposure: 14; recorded volatile or nitrous oxide exposure: 13; remifentanil delivery began before recording: 6; short surgery window: 1.

Source: [VitalDB](https://doi.org/10.1038/s41597-022-01411-5), Lee et al., *Scientific Data* 2022, CC BY 4.0.
