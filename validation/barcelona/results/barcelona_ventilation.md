# Barcelona surgical ICU respiratory waveform validation

Generated 2026-12-22. External evaluation of fixed AnaSim models against 125 Hz `AWP_WAV`/`FLOW_WAV` and 62.5 Hz `CO2` from [Barcelona SICU 1.0.0](https://physionet.org/content/barcelona-sicu-signals/1.0.0/), CC BY 4.0. Values are median (IQR).

Screened **145** paired sessions out of 4,349. Excluded 33 disconnected or under 2 min, 30 HFNC, 53 spontaneous weaning, and 8 effort, leak, or non-stationary sessions, leaving **21** sessions and **24** steady 2-minute windows: **19** VCV and **5** PCV.

## Recorded settings

| Mode | Windows | RR (/min) | VTi (mL) | \|VTi - VTe\|/VTe (%) | Ti (s) | Pause (% of Ti) | PEEP (cmH₂O) | Peak Paw (cmH₂O) | Exp circuit R (cmH₂O/(L/s)) |
|---|---:|---|---|---|---|---|---|---|---|
| VCV | 19 | 20.0 (16.0 to 22.0) | 329 (323 to 386) | 2.7 (1.9 to 3.2) | 1.09 (0.93 to 1.30) | 26 (25 to 27) | 8.0 (5.7 to 9.9) | 26.9 (24.0 to 29.0) | 1.94 (1.75 to 2.89) |
| PCV | 5 | 22.0 (18.0 to 22.0) | 368 (337 to 409) | 2.2 (1.8 to 3.2) | 1.02 (0.90 to 1.04) | 0 (0 to 0) | 7.9 (7.1 to 7.9) | 22.6 (19.4 to 23.6) | 3.33 (1.67 to 3.44) |

## Breath shape and passive expiration

R and C are identified from inspiration alone, leaving passive expiration unconditioned. Measured ICU expiratory circuit R is **1.98 (1.72 to 3.26) cmH₂O/(L/s)**; the table shows both AnaSim's frozen OR valve (`PEEP_VALVE = 7.0`) and a zero-orifice ICU valve reference (`PEEP_VALVE = 0`).

| Mode | Model | n | Whole Paw RMSE (cmH₂O) | Exp Paw RMSE (cmH₂O) | Whole Flow RMSE (L/s) | Exp Flow RMSE (L/s) | Recorded Peak Exp Flow (L/s) | Simulated Peak Exp Flow (L/s) |
|---|---|---:|---|---|---|---|---|---|
| VCV | Single compartment (linear R, OR valve) | 19 | 1.14 (0.85 to 1.26) | 0.69 (0.60 to 0.78) | 0.055 (0.051 to 0.064) | 0.035 (0.028 to 0.042) | 0.60 (0.52 to 0.66) | 0.52 (0.48 to 0.58) |
| VCV | Viscoelastic (linear R, OR valve) | 19 | 1.12 (0.83 to 1.24) | 0.69 (0.59 to 0.77) | 0.058 (0.052 to 0.069) | 0.046 (0.037 to 0.049) | 0.60 (0.52 to 0.66) | 0.53 (0.49 to 0.59) |
| VCV | Viscoelastic (linear R, ICU valve) | 19 | 1.09 (0.86 to 1.21) | 0.77 (0.54 to 0.85) | 0.072 (0.065 to 0.079) | 0.063 (0.057 to 0.070) | 0.60 (0.52 to 0.66) | 0.64 (0.58 to 0.73) |
| VCV | AnaSim OR workstation (Rohrer ETT) | 19 | 1.12 (0.83 to 1.24) | 0.69 (0.59 to 0.77) | 0.057 (0.051 to 0.068) | 0.045 (0.035 to 0.048) | 0.60 (0.52 to 0.66) | 0.53 (0.48 to 0.58) |
| VCV | AnaSim + zero-orifice ICU valve (Rohrer ETT) | 19 | 1.13 (0.86 to 1.21) | 0.80 (0.55 to 0.86) | 0.067 (0.063 to 0.078) | 0.059 (0.053 to 0.065) | 0.60 (0.52 to 0.66) | 0.62 (0.57 to 0.71) |
| PCV | Single compartment (linear R, OR valve) | 5 | 1.00 (0.79 to 1.14) | 0.70 (0.70 to 1.02) | 0.049 (0.048 to 0.059) | 0.042 (0.033 to 0.053) | 0.68 (0.62 to 0.71) | 0.56 (0.55 to 0.60) |
| PCV | Viscoelastic (linear R, OR valve) | 5 | 0.99 (0.79 to 1.13) | 0.74 (0.67 to 1.01) | 0.060 (0.050 to 0.061) | 0.057 (0.043 to 0.058) | 0.68 (0.62 to 0.71) | 0.55 (0.54 to 0.63) |
| PCV | Viscoelastic (linear R, ICU valve) | 5 | 1.19 (0.72 to 1.35) | 0.90 (0.60 to 1.01) | 0.063 (0.057 to 0.082) | 0.053 (0.051 to 0.067) | 0.68 (0.62 to 0.71) | 0.69 (0.63 to 0.75) |
| PCV | AnaSim OR workstation (Rohrer ETT) | 5 | 1.01 (0.80 to 1.12) | 0.73 (0.73 to 1.00) | 0.049 (0.049 to 0.058) | 0.054 (0.044 to 0.057) | 0.68 (0.62 to 0.71) | 0.58 (0.56 to 0.66) |
| PCV | AnaSim + zero-orifice ICU valve (Rohrer ETT) | 5 | 1.18 (0.72 to 1.34) | 0.94 (0.59 to 1.00) | 0.062 (0.055 to 0.085) | 0.066 (0.061 to 0.095) | 0.68 (0.62 to 0.71) | 0.70 (0.68 to 0.81) |

### VCV breath-shape RMSE by phase (VitalDB segment definitions)

| Segment | Single compartment Paw (cmH₂O) | AnaSim OR Paw (cmH₂O) | AnaSim OR Flow (L/s) |
|---|---|---|---|
| onset (0 to 0.15 s) | 2.87 (1.93 to 2.98) | 2.73 (1.83 to 2.89) | 0.151 (0.123 to 0.190) |
| ramp (0.15 s to t_flow - 0.05 s) | 1.00 (0.72 to 1.13) | 0.92 (0.70 to 1.11) | 0.064 (0.044 to 0.073) |
| end_flow (t_flow - 0.05 s to +0.10 s) | 2.32 (2.00 to 3.34) | 2.30 (2.00 to 3.33) | 0.091 (0.082 to 0.097) |
| pause (t_flow + 0.10 s to Ti) | 0.38 (0.27 to 0.52) | 0.32 (0.21 to 0.51) | 0.004 (0.003 to 0.004) |
| exp_fall (Ti to Ti + 0.22 s) | 1.88 (1.50 to 2.06) | 1.89 (1.52 to 2.07) | 0.107 (0.089 to 0.123) |
| exp_tail (Ti + 0.22 s to min(end, Ti + 2.5 s)) | 0.34 (0.17 to 0.43) | 0.33 (0.14 to 0.41) | 0.022 (0.015 to 0.030) |
| whole | 1.14 (0.85 to 1.26) | 1.12 (0.83 to 1.24) | 0.057 (0.051 to 0.068) |

## Passive expiratory time constants (Guttmann 1995 five-slice partition)

Excludes early inertial expiration up to the post-peak flow inflection point, median 18.7 (16.6 to 21.9)% of `VTe`, then divides the remaining `VTe` into five equal 20% slices in milliseconds.

| Slice (`% post-IP VTe`) | Recorded τE (ms) | Viscoelastic, linear R + ICU valve (ms) | AnaSim OR workstation (ms) | AnaSim Rohrer ETT + ICU valve (ms) |
|---|---|---|---|---|
| Slice 1 (0 to 20%) | 453 (353 to 702) | 411 (349 to 470) | 567 (497 to 655) | 426 (357 to 488) |
| Slice 2 (20 to 40%) | 623 (529 to 825) | 419 (354 to 481) | 545 (466 to 630) | 421 (343 to 488) |
| Slice 3 (40 to 60%) | 653 (543 to 743) | 443 (373 to 508) | 526 (436 to 605) | 422 (340 to 493) |
| Slice 4 (60 to 80%) | 552 (511 to 666) | 490 (416 to 560) | 521 (419 to 599) | 455 (360 to 527) |
| Slice 5 (80 to 100%) | 465 (393 to 625) | 683 (602 to 764) | 663 (570 to 715) | 650 (556 to 716) |
| 5-slice mean τE | 575 (519 to 674) | 486 (417 to 546) | 560 (471 to 635) | 469 (388 to 532) |
| Late / early ratio (Slice 5 / Slice 1) | 0.89 (0.61 to 1.58) | 1.57 (1.48 to 1.77) | 1.07 (1.03 to 1.13) | 1.41 (1.34 to 1.56) |

## Capnogram shape (`n = 23` windows with simultaneous `CO2` waveform)

| Feature | Measured | Predicted | Paired difference (predicted minus measured) |
|---|---|---|---|
| Fall 90 to 10% (s) | 0.05 (0.05 to 0.06) | 0.40 (0.40 to 0.40) | 0.34 (0.34 to 0.35) |
| Rise 10 to 90% (s) | 0.37 (0.24 to 0.62) | 0.52 (0.50 to 0.54) | 0.14 (-0.12 to 0.29) |
| Share of breath above 50% | 0.60 (0.57 to 0.61) | 0.56 (0.52 to 0.58) | -0.03 (-0.05 to -0.02) |
| Phase III slope (% of plateau/s) | 2.8 (0.6 to 8.9) | 3.9 (2.6 to 4.5) | -1.1 (-3.8 to 1.7) |
