# Head-to-head published clinical studies and performance benchmark

Generated 2026-12-19. These 20 TIVA studies (30 arms) and 5 N₂O-free sevoflurane studies (8 endpoints) served as calibration constraints for AnaSim (calibrated). All endpoints are expressed as percentage change from baseline with protocol-matched airway, PEEP, fluid preload, TCI models, and empirical VitalDB measurement-noise operators (cuff within-patient SD 6.02 mmHg for Morley 2010; detrended 90-s VitalDB `ART_SBP` residuals for Sjøen 2023, 2024, and 2026 nadirs). Discrepancy-adjusted standardized errors use `z = (predicted - measured) / sqrt(SE^2 + tau^2)` at `tau = 3` percentage points, with equal study weight `w_i = 1 / k` across `k` arms per study. PAS 2.0 and AReS output MAP only and are omitted from SAP-only arms.

## 1. Published TIVA clinical studies (20 studies, 30 arms)

| Study | n (w) | Reported | AnaSim (calibrated) | AnaSim (Su) | PAS 2.0 (Su) | PAS 2.0 (VitalDB) | AReS (as released) | AReS (corrected) |
|---|---:|---|---|---|---|---|---|---|
| Bolliger 2011 (remifentanil-only Minto Ce 2.0 ng/mL, age 26) | 12 (1.00) | +3.8% (79->82 mmHg, SE 4.2%) | +1.3% (z=-0.49) | -2.6% (z=-1.24) | -4.6% (z=-1.62) | -5.2% (z=-1.74) | +10.0% (z=+1.20) | -4.8% (z=-1.66) |
| Noseir 2003 (remifentanil-only Study 2 normocapnic 2 ng/mL, age 24) | 7 (0.50) | -2.5% (88.2->86.0 mmHg, SE 4.4%) | -4.3% (z=-0.33) | -9.7% (z=-1.35) | -4.8% (z=-0.42) | -5.4% (z=-0.54) | -1.0% (z=+0.29) | -4.6% (z=-0.40) |
| Noseir 2003 (remifentanil-only Study 2 normocapnic 4 ng/mL, age 24) | 7 (0.50) | -3.2% (88.2->85.4 mmHg, SE 5.0%) | -5.6% (z=-0.41) | -14.1% (z=-1.86) | -3.7% (z=-0.09) | -4.4% (z=-0.21) | -0.6% (z=+0.44) | -4.1% (z=-0.15) |
| Billard 1994 (propofol-only 2.0 mg/kg, age 44) | 10 (0.25) | -12.7% (126->110 mmHg, SE 4.77%) | -17.4% (z=-0.83) | -22.4% (z=-1.72) | — | — | — | — |
| Billard 1994 (propofol-only 2.5 mg/kg, age 41) | 10 (0.25) | -13.0% (131->114 mmHg, SE 4.35%) | -20.3% (z=-1.37) | -25.1% (z=-2.30) | — | — | — | — |
| Billard 1994 (propofol-only 3.0 mg/kg, age 46) | 10 (0.25) | -19.7% (142->114 mmHg, SE 2.00%) | -24.6% (z=-1.37) | -29.8% (z=-2.80) | — | — | — | — |
| Billard 1994 (propofol-only 3.5 mg/kg, age 40) | 10 (0.25) | -19.3% (140->113 mmHg, SE 2.71%) | -26.3% (z=-1.73) | -30.1% (z=-2.68) | — | — | — | — |
| Ebert 1992 (propofol-only 2.5 mg/kg + 200 mcg/kg/min, age 37) | 16 (1.00) | -20.4% (131.9->105 mmHg, SE 3.03%) | -18.8% (z=+0.38) | -30.7% (z=-2.41) | — | — | — | — |
| Carlier 1989 (propofol-only Group A 2.5 mg/kg 100% O2, age 46) | 10 (1.00) | -23.3% (99.0->75.9 mmHg, SE 2.83%) | -18.3% (z=+1.22) | -27.9% (z=-1.12) | -16.6% (z=+1.63) | -6.3% (z=+4.13) | -15.1% (z=+1.98) | -14.4% (z=+2.16) |
| Fairfield 1991 (propofol-only bolus 2.5 mg/kg, age 23) | 9 (1.00) | -23.9% (88->67 mmHg, SE 1.97%) | -15.4% (z=+2.37) | -18.9% (z=+1.40) | -15.4% (z=+2.38) | -6.1% (z=+4.97) | -10.5% (z=+3.73) | -12.2% (z=+3.26) |
| Sawano 2013 (propofol-only normotensive TCI 4 mcg/mL, age 65) | 15 (1.00) | -23.0% (100->77 mmHg, SE 3.61%) | -17.0% (z=+1.27) | -28.5% (z=-1.17) | -21.3% (z=+0.36) | -11.1% (z=+2.53) | -18.4% (z=+0.97) | -18.6% (z=+0.93) |
| Morley 2010 (propofol-only 40->8 mg/kg/h, age 38) | 130 (1.00) | -25.6% (SD 7.3%, SE 0.64%) | -30.6% (z=-1.64) | -32.3% (z=-2.19) | -32.0% (z=-2.07) | -20.3% (z=+1.72) | -30.4% (z=-1.56) | -28.2% (z=-0.84) |
| Robinson 1997 (propofol-only 125 mcg/kg/min, age 22) | 6 (0.50) | -18.8% (85->69 mmHg, SE 5.9%) | -16.4% (z=+0.36) | -18.6% (z=+0.03) | -23.4% (z=-0.69) | -10.6% (z=+1.23) | -11.9% (z=+1.05) | -19.1% (z=-0.05) |
| Robinson 1997 (propofol-only 200 mcg/kg/min, age 22) | 6 (0.50) | -22.4% (85->66 mmHg, SE 4.7%) | -18.4% (z=+0.71) | -23.6% (z=-0.21) | -28.4% (z=-1.08) | -10.9% (z=+2.06) | -17.3% (z=+0.91) | -24.6% (z=-0.39) |
| Keyl 2000 (propofol-only 2.5 mg/kg + 100 mcg/kg/min, age 37) | 20 (1.00) | -14.4% (125->107 mmHg, SE 3.04%) | -19.0% (z=-1.08) | -21.2% (z=-1.58) | — | — | — | — |
| Claeys 1988 (propofol-only 2 mg/kg + 6 mg/kg/h, age 62) | 10 (1.00) | -29.5% (89.3->63.0 mmHg, SE 4.4%) | -21.0% (z=+1.60) | -27.4% (z=+0.39) | -28.4% (z=+0.21) | -21.4% (z=+1.53) | -21.1% (z=+1.58) | -23.9% (z=+1.06) |
| Sitsen 2021 (propofol-only Marsh TCI 1->6 mcg/mL, age 45) | 7 (1.00) | -41.0% (100->59 mmHg, SE 3.8%) | -29.8% (z=+2.31) | -37.0% (z=+0.82) | -34.5% (z=+1.35) | -15.4% (z=+5.28) | -34.5% (z=+1.33) | -30.8% (z=+2.11) |
| Sato 2005 (propofol-only TCI 5 mcg/mL 60 min, age 26) | 13 (1.00) | -17.4% (115->95 mmHg, SE 2.65%) | -17.5% (z=-0.03) | -22.6% (z=-1.31) | — | — | — | — |
| Guignard 2000 (propofol Ce 4 + remi 0 ng/mL, age 39) | 10 (0.33) | -13.8% (99.3->85.6 mmHg, SE 5.35%) | -15.9% (z=-0.34) | -18.3% (z=-0.74) | -18.8% (z=-0.82) | -7.7% (z=+0.99) | -17.7% (z=-0.64) | -15.8% (z=-0.33) |
| Guignard 2000 (propofol Ce 4 + remi 2 ng/mL, age 42) | 10 (0.33) | -18.1% (98.2->80.4 mmHg, SE 4.44%) | -23.0% (z=-0.91) | -28.5% (z=-1.94) | -26.1% (z=-1.49) | -15.5% (z=+0.49) | -22.3% (z=-0.79) | -22.7% (z=-0.85) |
| Guignard 2000 (propofol Ce 4 + remi 4 ng/mL, age 54) | 10 (0.33) | -18.5% (91.7->74.7 mmHg, SE 4.41%) | -28.1% (z=-1.79) | -40.3% (z=-4.08) | -32.3% (z=-2.58) | -21.9% (z=-0.64) | -24.6% (z=-1.15) | -28.8% (z=-1.94) |
| Sjøen 2023 low-dose (propofol 1.4 mg/kg + remi, age 35) | 34 (0.50) | -31.0% (SAP, SE 1.13%) | -23.0% (z=+2.50) | -32.2% (z=-0.37) | — | — | — | — |
| Sjøen 2023 high-dose (propofol 2.7 mg/kg + remi, age 36) | 31 (0.50) | -36.0% (SAP, SE 1.31%) | -26.4% (z=+2.94) | -36.9% (z=-0.26) | — | — | — | — |
| Sjøen 2024 low-remi (propofol 1.8 mg/kg + remi Ce 2, age 36) | 31 (0.33) | -30.0% (SAP, SE 1.19%) | -22.9% (z=+2.19) | -26.7% (z=+1.03) | — | — | — | — |
| Sjøen 2024 med-remi (propofol 1.8 mg/kg + remi Ce 4, age 36) | 33 (0.33) | -32.0% (SAP, SE 1.17%) | -24.8% (z=+2.23) | -32.1% (z=-0.02) | — | — | — | — |
| Sjøen 2024 high-remi (propofol 1.8 mg/kg + remi Ce 8, age 35) | 30 (0.33) | -32.0% (SAP, SE 1.17%) | -24.4% (z=+2.37) | -40.6% (z=-2.68) | — | — | — | — |
| Sjøen 2026 placebo (propofol 1.8 mg/kg + remi 8->5, age 41) | 32 (1.00) | -32.0% (SAP, SE 1.06%) | -25.4% (z=+2.08) | -36.6% (z=-1.46) | — | — | — | — |
| Poterman 2017 (Schnider Ce 2.5 + Minto Ce 8, 10 min, age 50) | 26 (1.00) | -33.0% (-37 mmHg of 112, SE 1.6%) | -24.0% (z=+2.64) | -46.9% (z=-4.10) | -47.8% (z=-4.34) | -31.1% (z=+0.55) | -49.3% (z=-4.78) | -42.4% (z=-2.76) |
| Oh 2025 (Schnider propofol Ce 3.5 + Minto remi Ce 2->3, age 73) | 209 (1.00) | -25.8% (SD 10.1%, SE 0.70%) | -26.2% (z=-0.13) | -47.0% (z=-6.90) | -38.3% (z=-4.07) | -30.5% (z=-1.54) | -29.3% (z=-1.15) | -33.6% (z=-2.52) |
| Nakasuji 2021 Group Y (propofol 2 mg/kg + remi 0.3, age 30) | 28 (1.00) | -25.0% (83->62 mmHg, SD 11%, SE 2.08%) | -21.5% (z=+0.95) | -31.5% (z=-1.77) | -29.0% (z=-1.09) | -22.2% (z=+0.75) | -18.1% (z=+1.90) | -25.7% (z=-0.19) |

### Summary across all 20 TIVA studies (30 arms; AnaSim configurations)

| Simulator | J_TIVA_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \|z\|<=2 | \|z\|<=3 | max \|z\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (calibrated) | 49.35 | 2.47 | 2.36 | 5.23 | +2.65 | 21/30 | 30/30 | 2.94 |
| AnaSim (Su) | 109.68 | 5.48 | 6.29 | 8.06 | -5.80 | 21/30 | 27/30 | 6.90 |

### Summary across matched MAP-reporting TIVA studies (13 studies, 17 arms; all simulators)

| Simulator | J_TIVA_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \|z\|<=2 | \|z\|<=3 | max \|z\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (calibrated) | 29.29 | 2.25 | 2.42 | 5.21 | +3.02 | 14/17 | 17/17 | 2.64 |
| AnaSim (Su) | 88.83 | 6.83 | 7.29 | 8.76 | -5.80 | 13/17 | 14/17 | 6.90 |
| PAS 2.0 (Su) | 57.94 | 4.46 | 4.79 | 6.98 | -2.85 | 12/17 | 15/17 | 4.34 |
| PAS 2.0 (VitalDB) | 91.24 | 7.02 | 7.48 | 11.01 | +6.63 | 12/17 | 14/17 | 5.28 |
| AReS (as released) | 56.61 | 4.35 | 4.67 | 7.20 | +2.53 | 15/17 | 15/17 | 4.78 |
| AReS (corrected) | 40.95 | 3.15 | 3.41 | 6.16 | +0.26 | 12/17 | 16/17 | 3.26 |

## 2. Published N₂O-free sevoflurane studies (5 studies, 8 steady-state endpoints)

| Study | n (w) | Reported | AnaSim (calibrated) | AnaSim (Su) |
|---|---:|---|---|---|
| Malan 1995 (sevoflurane 1.0 MAC / 2.05% ET, age 26) | 7 (0.50) | -30.4% (92->64 mmHg, SE 2.2%) | -24.0% (z=+1.72, ET 2.06%) | -22.0% (z=+2.25, ET 2.06%) |
| Malan 1995 (sevoflurane 1.5 MAC / 3.075% ET, age 26) | 7 (0.50) | -37.6% (92->57.4 mmHg, SE 2.2%) | -33.0% (z=+1.23, ET 3.08%) | -28.7% (z=+2.39, ET 3.08%) |
| Ebert 1995 (sevoflurane 0.41 MAC / 1.0% ET, age 25) | 12 (0.33) | -21.2% (92.5->72.9 mmHg, SE 3.6%) | -14.9% (z=+1.34, ET 0.99%) | -13.6% (z=+1.61, ET 0.99%) |
| Ebert 1995 (sevoflurane 0.83 MAC / 2.0% ET, age 25) | 12 (0.33) | -27.2% (92.5->67.3 mmHg, SE 3.6%) | -24.4% (z=+0.60, ET 2.01%) | -22.3% (z=+1.05, ET 2.01%) |
| Ebert 1995 (sevoflurane 1.24 MAC / 3.0% ET, age 25) | 12 (0.33) | -38.6% (92.5->56.8 mmHg, SE 3.6%) | -32.7% (z=+1.26, ET 3.01%) | -28.7% (z=+2.10, ET 3.01%) |
| M. Tanaka 2001 (sevoflurane 2.02% ET 20 min, age 23) | 10 (1.00) | -26.0% (123->91 mmHg, SE 1.54%) | -24.3% (z=+0.50, ET 2.03%) | -24.1% (z=+0.55, ET 2.03%) |
| Nagasaki 2001 (sevoflurane 2.00% ET 20 min, age 23) | 10 (1.00) | -26.2% (126->93 mmHg, SE 1.51%) | -24.2% (z=+0.59, ET 2.01%) | -23.9% (z=+0.67, ET 2.01%) |
| Umehara 2006 (sevoflurane 2.00% ET 30 min, age 24) | 11 (1.00) | -17.8% (118->97 mmHg, SE 1.02%) | -24.2% (z=-2.02, ET 2.00%) | -24.1% (z=-1.99, ET 2.00%) |

| Simulator | J_sevo_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | \|z\|<=2 | \|z\|<=3 | max \|z\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (calibrated) | 8.16 | 1.63 | 1.68 | 4.06 | +1.55 | 7/8 | 8/8 | 2.02 |
| AnaSim (Su) | 12.80 | 2.56 | 3.22 | 5.63 | +2.78 | 5/8 | 8/8 | 2.39 |

## 3. Computational performance (60-minute TIVA patient simulation)

| Simulator configuration | Wall-clock time (s) | Real-time factor (x) |
|---|---:|---:|
| AnaSim (full multi-system engine, headless, dt=1 s) | 4.229 | 851x |
| AnaSim (full engine + 100 Hz monitor waveforms, dt=1 s) | 6.338 | 568x |
| PAS 2.0 (PK + Su hemo full_sim, dt=1 s) | 1.214 | 2966x |
| AReS (as released Simulator, t_s=5 s) | 0.742 | 4853x |
