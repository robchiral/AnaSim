# Head-to-head published clinical studies and performance benchmark

Generated 2027-01-01. These 25 TIVA studies (36 arms) and 9 N₂O-free sevoflurane studies (14 endpoints) served as calibration constraints for AnaSim (calibrated). All endpoints are expressed as percentage change from baseline with protocol-matched airway, PEEP, fluid preload, TCI models, and empirical VitalDB measurement-noise operators (cuff within-patient SD 6.41 mmHg for Morley 2010; detrended 90-s VitalDB `ART_SBP` residuals for Sjøen 2023, 2024, and 2026 nadirs). Discrepancy-adjusted standardized errors use `z = (predicted - measured) / sqrt(SE^2 + tau^2)` at `tau = 3` percentage points, with equal study weight `w_i = 1 / k` across `k` arms per study. PAS 2.0 and AReS output MAP only and are omitted from SAP-only arms.

## 1. Published TIVA clinical studies (25 studies, 36 arms)

| Study | n (w) | Reported | AnaSim (calibrated) | AnaSim (Su) | PAS 2.0 (Su) | PAS 2.0 (VitalDB) | AReS (as released) | AReS (corrected) |
|---|---:|---|---|---|---|---|---|---|
| Bolliger 2011 (remifentanil-only Minto Ce 2.0 ng/mL, age 26) | 12 (1.00) | +3.8% (79->82 mmHg, SE 4.2%) | +3.0% (z=-0.16) | -1.0% (z=-0.93) | -4.6% (z=-1.62) | -5.2% (z=-1.74) | +10.0% (z=+1.20) | -4.8% (z=-1.66) |
| Noseir 2003 (remifentanil-only Study 2 normocapnic 2 ng/mL, age 24) | 7 (0.50) | -2.5% (88.2->86.0 mmHg, SE 4.4%) | -4.2% (z=-0.33) | -9.7% (z=-1.34) | -4.8% (z=-0.42) | -5.4% (z=-0.54) | -1.0% (z=+0.29) | -4.6% (z=-0.40) |
| Noseir 2003 (remifentanil-only Study 2 normocapnic 4 ng/mL, age 24) | 7 (0.50) | -3.2% (88.2->85.4 mmHg, SE 5.0%) | -5.6% (z=-0.41) | -14.0% (z=-1.86) | -3.7% (z=-0.09) | -4.4% (z=-0.21) | -0.6% (z=+0.44) | -4.1% (z=-0.15) |
| Billard 1994 (propofol-only 2.0 mg/kg, age 44) | 10 (0.25) | -12.7% (126->110 mmHg, SE 4.77%) | -19.0% (z=-1.13) | -23.4% (z=-1.90) | — | — | — | — |
| Billard 1994 (propofol-only 2.5 mg/kg, age 41) | 10 (0.25) | -13.0% (131->114 mmHg, SE 4.35%) | -22.2% (z=-1.73) | -26.2% (z=-2.50) | — | — | — | — |
| Billard 1994 (propofol-only 3.0 mg/kg, age 46) | 10 (0.25) | -19.7% (142->114 mmHg, SE 2.00%) | -26.3% (z=-1.83) | -31.1% (z=-3.15) | — | — | — | — |
| Billard 1994 (propofol-only 3.5 mg/kg, age 40) | 10 (0.25) | -19.3% (140->113 mmHg, SE 2.71%) | -28.2% (z=-2.19) | -31.3% (z=-2.97) | — | — | — | — |
| Ebert 1992 (propofol-only 2.5 mg/kg + 200 mcg/kg/min, age 37) | 16 (1.00) | -20.4% (131.9->105 mmHg, SE 3.03%) | -19.4% (z=+0.24) | -27.8% (z=-1.75) | — | — | — | — |
| Carlier 1989 (propofol-only Group A 2.5 mg/kg 100% O2, age 46) | 10 (1.00) | -23.3% (99.0->75.9 mmHg, SE 2.83%) | -19.0% (z=+1.05) | -27.5% (z=-1.02) | -16.6% (z=+1.63) | -6.3% (z=+4.13) | -15.1% (z=+1.98) | -14.4% (z=+2.16) |
| Fairfield 1991 (propofol-only bolus 2.5 mg/kg, age 23) | 9 (1.00) | -23.9% (88->67 mmHg, SE 1.97%) | -16.0% (z=+2.20) | -18.8% (z=+1.43) | -15.4% (z=+2.38) | -6.1% (z=+4.97) | -10.5% (z=+3.73) | -12.2% (z=+3.26) |
| Sawano 2013 (propofol-only normotensive TCI 4 mcg/mL, age 65) | 15 (1.00) | -23.0% (100->77 mmHg, SE 3.61%) | -15.4% (z=+1.62) | -28.4% (z=-1.16) | -21.3% (z=+0.36) | -11.1% (z=+2.53) | -18.4% (z=+0.97) | -18.6% (z=+0.93) |
| Morley 2010 (propofol-only 40->8 mg/kg/h, age 38) | 130 (1.00) | -25.6% (SD 7.3%, SE 0.64%) | -31.5% (z=-1.93) | -32.5% (z=-2.24) | -32.6% (z=-2.28) | -20.9% (z=+1.52) | -31.0% (z=-1.76) | -28.8% (z=-1.04) |
| Keyl 2000 (propofol-only 2.5 mg/kg + 100 mcg/kg/min, age 37) | 20 (1.00) | -14.4% (125->107 mmHg, SE 3.04%) | -14.9% (z=-0.12) | -16.4% (z=-0.46) | — | — | — | — |
| Sitsen 2021 (propofol-only Marsh TCI 1->6 mcg/mL, age 45) | 7 (1.00) | -41.0% (100->59 mmHg, SE 3.8%) | -34.5% (z=+1.35) | -37.0% (z=+0.83) | -34.5% (z=+1.35) | -15.4% (z=+5.28) | -34.5% (z=+1.33) | -30.8% (z=+2.11) |
| Sato 2005 (propofol-only TCI 5 mcg/mL 60 min, age 26) | 13 (1.00) | -17.4% (115->95 mmHg, SE 2.65%) | -16.8% (z=+0.15) | -21.0% (z=-0.89) | — | — | — | — |
| Guignard 2000 (propofol Ce 4 + remi 0 ng/mL, age 39) | 10 (0.33) | -13.8% (99.3->85.6 mmHg, SE 5.35%) | -16.0% (z=-0.35) | -18.2% (z=-0.72) | -18.8% (z=-0.82) | -7.7% (z=+0.99) | -17.7% (z=-0.64) | -15.8% (z=-0.33) |
| Guignard 2000 (propofol Ce 4 + remi 2 ng/mL, age 42) | 10 (0.33) | -18.1% (98.2->80.4 mmHg, SE 4.44%) | -21.5% (z=-0.63) | -28.6% (z=-1.96) | -26.1% (z=-1.49) | -15.5% (z=+0.49) | -22.3% (z=-0.79) | -22.7% (z=-0.85) |
| Guignard 2000 (propofol Ce 4 + remi 4 ng/mL, age 54) | 10 (0.33) | -18.5% (91.7->74.7 mmHg, SE 4.41%) | -25.1% (z=-1.23) | -40.2% (z=-4.06) | -32.3% (z=-2.58) | -21.9% (z=-0.64) | -24.6% (z=-1.15) | -28.8% (z=-1.94) |
| Sjøen 2023 low-dose (propofol 1.4 mg/kg + remi, age 35) | 34 (0.50) | -31.0% (SAP, SE 1.13%) | -23.2% (z=+2.44) | -31.5% (z=-0.17) | — | — | — | — |
| Sjøen 2023 high-dose (propofol 2.7 mg/kg + remi, age 36) | 31 (0.50) | -36.0% (SAP, SE 1.31%) | -27.0% (z=+2.75) | -35.8% (z=+0.06) | — | — | — | — |
| Sjøen 2024 low-remi (propofol 1.8 mg/kg + remi Ce 2, age 36) | 31 (0.33) | -30.0% (SAP, SE 1.19%) | -23.4% (z=+2.03) | -26.6% (z=+1.05) | — | — | — | — |
| Sjøen 2024 med-remi (propofol 1.8 mg/kg + remi Ce 4, age 36) | 33 (0.33) | -32.0% (SAP, SE 1.17%) | -25.5% (z=+2.01) | -32.1% (z=-0.03) | — | — | — | — |
| Sjøen 2024 high-remi (propofol 1.8 mg/kg + remi Ce 8, age 35) | 30 (0.33) | -32.0% (SAP, SE 1.17%) | -25.6% (z=+2.00) | -40.3% (z=-2.58) | — | — | — | — |
| Sjøen 2026 placebo (propofol 1.8 mg/kg + remi 8->5, age 41) | 32 (1.00) | -32.0% (SAP, SE 1.06%) | -26.5% (z=+1.73) | -36.8% (z=-1.50) | — | — | — | — |
| Poterman 2017 (Schnider Ce 2.5 + Minto Ce 8, 10 min, age 50) | 26 (1.00) | -33.0% (-37 mmHg of 112, SE 1.6%) | -27.9% (z=+1.49) | -48.0% (z=-4.40) | -47.8% (z=-4.34) | -31.1% (z=+0.55) | -49.3% (z=-4.78) | -42.4% (z=-2.76) |
| Oh 2025 (Schnider propofol Ce 3.5 + Minto remi Ce 2->3, age 73) | 209 (1.00) | -25.8% (SD 10.1%, SE 0.70%) | -23.5% (z=+0.75) | -47.1% (z=-6.92) | -38.3% (z=-4.07) | -30.5% (z=-1.54) | -29.3% (z=-1.15) | -33.6% (z=-2.52) |
| Nakasuji 2021 Group Y (propofol 2 mg/kg + remi 0.3, age 30) | 28 (1.00) | -25.0% (83->62 mmHg, SD 11%, SE 2.08%) | -20.5% (z=+1.24) | -31.6% (z=-1.79) | -29.0% (z=-1.09) | -22.2% (z=+0.75) | -18.1% (z=+1.90) | -25.7% (z=-0.19) |
| Yokoe 2014 Group P (propofol TCI Cp 1.5 ug/mL 30m, age 33) | 13 (1.00) | -14.9% (76.0->64.7 mmHg, SE 1.93%) | -5.8% (z=+2.54) | -7.1% (z=+2.18) | -13.6% (z=+0.35) | -11.1% (z=+1.05) | +11.0% (z=+7.24) | -8.4% (z=+1.81) |
| Niwa 2006 (propofol 4 mg/kg/h 35 min, age 30) | 9 (1.00) | -12.4% (SD 7.0%, SE 2.33%) | -6.5% (z=+1.56) | -6.7% (z=+1.49) | -13.5% (z=-0.28) | -10.9% (z=+0.40) | -1.5% (z=+2.87) | -8.2% (z=+1.10) |
| Larsen 1994 Group J (age 48) (propofol 2+12 mg/kg/h 10m) | 10 (0.50) | -19.6% (102->82 mmHg, SE 3.72%) | -24.7% (z=-1.06) | -26.8% (z=-1.51) | -28.3% (z=-1.82) | -13.1% (z=+1.36) | -27.9% (z=-1.74) | -24.6% (z=-1.05) |
| Larsen 1994 Group A (age 72) (propofol 2+12 mg/kg/h 10m) | 10 (0.50) | -22.2% (117->91 mmHg, SE 3.78%) | -31.0% (z=-1.81) | -40.1% (z=-3.70) | -36.1% (z=-2.87) | -22.7% (z=-0.10) | -40.5% (z=-3.79) | -32.5% (z=-2.12) |
| Robinson 1994 (propofol 2+10 mg/kg/h 5-10m, age 28) | 10 (1.00) | -28.4% (SAP 143.4->102.7 mmHg, SE 3.28%) | -22.6% (z=+1.31) | -22.2% (z=+1.39) | — | — | — | — |
| Inada 1999 Group C (propofol 3+10/8/6 mg/kg/h 30m, age 50) | 17 (1.00) | -22.5% (SAP 129->100 mmHg, SE 3.38%) | -17.1% (z=+1.18) | -20.9% (z=+0.36) | — | — | — | — |
| Kawaguchi 2008 Group S (propofol-only) (Cp 6->3, 7m, age 55) | 17 (0.50) | -19.6% (102->82 mmHg, SE 3.57%) | -17.7% (z=+0.41) | -21.8% (z=-0.48) | -21.2% (z=-0.34) | -12.2% (z=+1.59) | -21.4% (z=-0.38) | -17.6% (z=+0.43) |
| Kawaguchi 2008 Group R (propofol + remi) (Cp 6->3, 7m, age 54) | 14 (0.50) | -35.0% (100->65 mmHg, SE 2.14%) | -26.7% (z=+2.24) | -40.8% (z=-1.57) | -38.3% (z=-0.90) | -31.1% (z=+1.06) | -34.0% (z=+0.28) | -33.9% (z=+0.30) |
| Sneyd 1992 Group 1 (elderly propofol 1.65+10 mg/kg/h, age 76) | 10 (1.00) | -23.3% (118.1->90.6 mmHg, SE 5.57%) | -22.4% (z=+0.14) | -45.5% (z=-3.51) | -29.0% (z=-0.91) | -17.4% (z=+0.93) | -29.5% (z=-0.99) | -26.1% (z=-0.45) |

### Summary across all 25 TIVA studies (36 arms; AnaSim configurations)

| Simulator | J_TIVA_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \|z\|<=2 | \|z\|<=3 | max \|z\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (calibrated) | 53.10 | 2.12 | 1.87 | 4.60 | +2.58 | 28/36 | 36/36 | 2.75 |
| AnaSim (Su) | 137.82 | 5.51 | 6.11 | 8.99 | -5.00 | 25/36 | 30/36 | 6.92 |

### Summary across matched MAP-reporting TIVA studies (16 studies, 21 arms; all simulators)

| Simulator | J_TIVA_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \|z\|<=2 | \|z\|<=3 | max \|z\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (calibrated) | 33.00 | 2.06 | 1.90 | 4.51 | +2.47 | 18/21 | 21/21 | 2.54 |
| AnaSim (Su) | 119.69 | 7.48 | 7.75 | 10.56 | -6.34 | 14/21 | 16/21 | 6.92 |
| PAS 2.0 (Su) | 65.23 | 4.08 | 4.34 | 6.95 | -3.30 | 15/21 | 19/21 | 4.34 |
| PAS 2.0 (VitalDB) | 90.25 | 5.64 | 5.97 | 9.68 | +5.46 | 17/21 | 18/21 | 5.28 |
| AReS (as released) | 124.18 | 7.76 | 6.26 | 9.96 | +2.16 | 16/21 | 17/21 | 7.24 |
| AReS (corrected) | 47.78 | 2.99 | 3.04 | 6.03 | +0.01 | 15/21 | 20/21 | 3.26 |

## 2. Published N₂O-free sevoflurane studies (9 studies, 14 steady-state endpoints)

Note: Su 2023 models propofol and remifentanil only and has no volatile anesthetic submodel. In this section, `AnaSim (Su background)` (JSON key `AnaSim (Su 2023)`) pairs AnaSim's sevoflurane PD with the uncalibrated Su 2023 baroreflex and propofol/remifentanil hemodynamic background.

| Study | n (w) | Reported | AnaSim (calibrated) | AnaSim (Su background) |
|---|---:|---|---|---|
| Malan 1995 (sevoflurane 1.0 MAC / 2.05% ET, age 26) | 7 (0.50) | -30.4% (92->64 mmHg, SE 2.2%) | -25.1% (z=+1.42, ET 2.06%) | -22.5% (z=+2.12, ET 2.06%) |
| Malan 1995 (sevoflurane 1.5 MAC / 3.075% ET, age 26) | 7 (0.50) | -37.6% (92->57.4 mmHg, SE 2.2%) | -32.7% (z=+1.31, ET 3.08%) | -28.2% (z=+2.52, ET 3.08%) |
| Ebert 1995 (sevoflurane 0.41 MAC / 1.0% ET, age 25) | 12 (0.33) | -21.2% (92.5->72.9 mmHg, SE 3.6%) | -11.0% (z=+2.17, ET 0.99%) | -9.4% (z=+2.53, ET 0.99%) |
| Ebert 1995 (sevoflurane 0.83 MAC / 2.0% ET, age 25) | 12 (0.33) | -27.2% (92.5->67.3 mmHg, SE 3.6%) | -24.1% (z=+0.65, ET 2.01%) | -21.4% (z=+1.23, ET 2.01%) |
| Ebert 1995 (sevoflurane 1.24 MAC / 3.0% ET, age 25) | 12 (0.33) | -38.6% (92.5->56.8 mmHg, SE 3.6%) | -32.0% (z=+1.41, ET 3.01%) | -27.6% (z=+2.36, ET 3.01%) |
| M. Tanaka 2001 (sevoflurane 2.02% ET 20 min, age 23) | 10 (1.00) | -26.0% (123->91 mmHg, SE 1.54%) | -24.9% (z=+0.33, ET 2.03%) | -24.5% (z=+0.45, ET 2.03%) |
| Nagasaki 2001 (sevoflurane 2.00% ET 20 min, age 23) | 10 (1.00) | -26.2% (126->93 mmHg, SE 1.51%) | -24.8% (z=+0.42, ET 2.01%) | -24.3% (z=+0.56, ET 2.01%) |
| Umehara 2006 (sevoflurane 2.00% ET 30 min, age 24) | 11 (1.00) | -17.8% (118->97 mmHg, SE 1.02%) | -24.1% (z=-1.99, ET 2.00%) | -23.9% (z=-1.91, ET 2.00%) |
| Keyl 2002 (sevoflurane 1.0 MAC / 1.8% ET, age 32) | 20 (1.00) | -26.4% (91->67 mmHg, SE 1.97%) | -24.1% (z=+0.64, ET 1.82%) | -20.8% (z=+1.56, ET 1.82%) |
| Kaisti 2002 (sevoflurane 1.0 MAC / 2.0% ET, age 23) | 8 (0.33) | -22.3% (102.8->79.9 mmHg, SE 3.44%) | -24.7% (z=-0.52, ET 2.03%) | -22.0% (z=+0.06, ET 2.03%) |
| Kaisti 2002 (sevoflurane 1.5 MAC / 3.0% ET, age 23) | 8 (0.33) | -30.7% (102.8->71.2 mmHg, SE 3.37%) | -33.2% (z=-0.54, ET 3.01%) | -27.7% (z=+0.67, ET 3.01%) |
| Kaisti 2002 (sevoflurane 2.0 MAC / 4.0% ET, age 23) | 8 (0.33) | -39.0% (102.8->62.7 mmHg, SE 2.75%) | -37.6% (z=+0.35, ET 4.02%) | -31.4% (z=+1.87, ET 4.01%) |
| Oda 2005 Control (sevoflurane 1.0 MAC / 1.7% ET 12m, age 44) | 15 (1.00) | -22.3% (94->73 mmHg, SE 3.30%) | -18.6% (z=+0.83, ET 1.70%) | -18.1% (z=+0.96, ET 1.70%) |
| Arain 2016 Placebo (sevoflurane 1.0 MAC / 2.3% ET, age 23) | 8 (1.00) | -23.8% (101.7->77.6 mmHg, SE 1.77%) | -29.0% (z=-1.51, ET 2.32%) | -23.9% (z=-0.03, ET 2.32%) |

| Simulator | J_sevo_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \|z\|<=2 | \|z\|<=3 | max \|z\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (calibrated) | 12.09 | 1.34 | 1.16 | 3.66 | +0.83 | 13/14 | 14/14 | 2.17 |
| AnaSim (Su background) | 18.77 | 2.09 | 2.29 | 5.13 | +3.22 | 10/14 | 14/14 | 2.53 |

## 3. Computational performance (60-minute TIVA patient simulation)

| Simulator configuration | Wall-clock time (s) | Real-time factor (x) |
|---|---:|---:|
| AnaSim (full multi-system engine, headless, dt=1 s) | 4.714 | 764x |
| AnaSim (full engine + 100 Hz monitor waveforms, dt=1 s) | 6.880 | 523x |
| PAS 2.0 (PK + Su hemo full_sim, dt=1 s) | 1.294 | 2781x |
| AReS (as released Simulator, t_s=5 s) | 0.795 | 4526x |
