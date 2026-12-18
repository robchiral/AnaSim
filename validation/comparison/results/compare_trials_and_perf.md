# Head-to-head prospective clinical trials and performance benchmark

Generated 2026-12-18.

## 1. Controlled prospective TIVA trials (19 studies, 29 arms)

All endpoints are expressed on a unified percentage-change-from-baseline scale with protocol-matched
airway/PEEP, preloads, TCI models, and empirical VitalDB measurement-noise operators (cuff within-patient
SD 6.02 mmHg for Morley 2010; detrended 90-s VitalDB ART_SBP residuals for Sjøen 2023/2024/2026 10-s/5-s
nadirs). Discrepancy-aware standardized errors use `z = (model - obs) / sqrt(SE^2 + tau^2)` at `tau = 3`
percentage points, with equal trial weight `w_i = 1 / k` across `k` arms per trial. PAS 2.0 and AReS
output MAP only and fall back to MAP on SAP-only trials.

| Trial | n (w) | Observed | AnaSim (default) | AnaSim (Su 2023) | PAS (Su) | PAS (VitalDB) | AReS (shipped) | AReS (corrected) |
|---|---:|---|---|---|---|---|---|---|
| Bolliger 2011 (remifentanil-only Minto Ce 2.0 ng/mL, age 26) | 12 (1.00) | +3.8% (79->82 mmHg, SE 4.2%) | +1.2% (z=-0.50) | -2.6% (z=-1.24) | -4.6% (z=-1.62) | -5.2% (z=-1.74) | +10.0% (z=+1.20) | -4.8% (z=-1.66) |
| Noseir 2003 (remifentanil-only Study 2 normocapnic 2 ng/mL, age 24) | 7 (0.50) | -2.5% (88.2->86.0 mmHg, SE 4.4%) | -4.2% (z=-0.31) | -9.7% (z=-1.35) | -4.8% (z=-0.42) | -5.4% (z=-0.54) | -1.0% (z=+0.29) | -4.6% (z=-0.40) |
| Noseir 2003 (remifentanil-only Study 2 normocapnic 4 ng/mL, age 24) | 7 (0.50) | -3.2% (88.2->85.4 mmHg, SE 5.0%) | -5.1% (z=-0.33) | -14.1% (z=-1.86) | -3.7% (z=-0.09) | -4.4% (z=-0.21) | -0.6% (z=+0.44) | -4.1% (z=-0.15) |
| Billard 1994 (propofol-only 2.0 mg/kg, age 44) | 10 (0.25) | -12.7% (126->110 mmHg, SE 4.77%) | -17.4% (z=-0.83) | -21.8% (z=-1.62) | -16.6% (MAP) (z=-0.69) | -7.5% (MAP) (z=+0.92) | -14.7% (MAP) (z=-0.36) | -13.7% (MAP) (z=-0.18) |
| Billard 1994 (propofol-only 2.5 mg/kg, age 41) | 10 (0.25) | -13.0% (131->114 mmHg, SE 4.35%) | -20.3% (z=-1.37) | -24.7% (z=-2.22) | -17.8% (MAP) (z=-0.90) | -7.4% (MAP) (z=+1.06) | -17.3% (MAP) (z=-0.81) | -14.9% (MAP) (z=-0.35) |
| Billard 1994 (propofol-only 3.0 mg/kg, age 46) | 10 (0.25) | -19.7% (142->114 mmHg, SE 2.00%) | -24.6% (z=-1.37) | -29.4% (z=-2.68) | -19.6% (MAP) (z=+0.02) | -8.2% (MAP) (z=+3.18) | -20.7% (MAP) (z=-0.27) | -16.8% (MAP) (z=+0.81) |
| Billard 1994 (propofol-only 3.5 mg/kg, age 40) | 10 (0.25) | -19.3% (140->113 mmHg, SE 2.71%) | -26.3% (z=-1.73) | -29.8% (z=-2.61) | -19.8% (MAP) (z=-0.12) | -7.6% (MAP) (z=+2.89) | -21.9% (MAP) (z=-0.65) | -16.9% (MAP) (z=+0.59) |
| Ebert 1992 (propofol-only 2.5 mg/kg + 200 mcg/kg/min, age 37) | 16 (1.00) | -20.4% (131.9->105 mmHg, SE 3.03%) | -18.8% (z=+0.38) | -30.4% (z=-2.35) | -19.4% (MAP) (z=+0.23) | -6.7% (MAP) (z=+3.22) | -13.1% (MAP) (z=+1.70) | -16.8% (MAP) (z=+0.84) |
| Carlier 1989 (propofol-only Group A 2.5 mg/kg 100% O2, age 46) | 10 (1.00) | -23.3% (99.0->75.9 mmHg, SE 2.83%) | -18.3% (z=+1.22) | -27.4% (z=-1.00) | -16.6% (z=+1.63) | -6.3% (z=+4.13) | -15.1% (z=+1.98) | -14.4% (z=+2.16) |
| Fairfield 1991 (propofol-only bolus 2.5 mg/kg, age 23) | 9 (1.00) | -23.9% (88->67 mmHg, SE 1.97%) | -15.4% (z=+2.37) | -18.7% (z=+1.45) | -15.4% (z=+2.38) | -6.1% (z=+4.97) | -10.5% (z=+3.73) | -12.2% (z=+3.26) |
| Sawano 2013 (propofol-only normotensive TCI 4 mcg/mL, age 65) | 15 (1.00) | -23.0% (100->77 mmHg, SE 3.61%) | -17.0% (z=+1.27) | -27.2% (z=-0.90) | -21.3% (z=+0.36) | -11.1% (z=+2.53) | -18.4% (z=+0.97) | -18.6% (z=+0.93) |
| Morley 2010 (propofol-only 40->8 mg/kg/h, age 38) | 130 (1.00) | -25.6% (SD 7.3%, SE 0.64%) | -30.6% (z=-1.64) | -32.1% (z=-2.11) | -32.0% (z=-2.07) | -20.3% (z=+1.72) | -30.4% (z=-1.56) | -28.2% (z=-0.84) |
| Robinson 1997 (propofol-only 125 mcg/kg/min, age 22) | 6 (0.50) | -18.8% (85->69 mmHg, SE 5.9%) | -16.4% (z=+0.36) | -18.5% (z=+0.04) | -23.4% (z=-0.69) | -10.6% (z=+1.23) | -11.9% (z=+1.05) | -19.1% (z=-0.05) |
| Robinson 1997 (propofol-only 200 mcg/kg/min, age 22) | 6 (0.50) | -22.4% (85->66 mmHg, SE 4.7%) | -18.4% (z=+0.71) | -23.5% (z=-0.19) | -28.4% (z=-1.08) | -10.9% (z=+2.06) | -17.3% (z=+0.91) | -24.6% (z=-0.39) |
| Keyl 2000 (propofol-only 2.5 mg/kg + 100 mcg/kg/min, age 37) | 20 (1.00) | -14.4% (125->107 mmHg, SE 3.04%) | -19.0% (z=-1.08) | -20.9% (z=-1.52) | -21.5% (MAP) (z=-1.67) | -12.4% (MAP) (z=+0.48) | -12.6% (MAP) (z=+0.41) | -17.1% (MAP) (z=-0.62) |
| Claeys 1988 (propofol-only 2 mg/kg + 6 mg/kg/h, age 62) | 10 (1.00) | -29.5% (89.3->63.0 mmHg, SE 4.4%) | -21.0% (z=+1.60) | -26.9% (z=+0.48) | -28.4% (z=+0.21) | -21.4% (z=+1.53) | -21.1% (z=+1.58) | -23.9% (z=+1.06) |
| Sitsen 2021 (propofol-only Marsh TCI 1->6 mcg/mL, age 45) | 7 (1.00) | -41.0% (100->59 mmHg, SE 3.8%) | -29.8% (z=+2.31) | -36.9% (z=+0.84) | -34.5% (z=+1.35) | -15.4% (z=+5.28) | -34.5% (z=+1.33) | -30.8% (z=+2.11) |
| Sato 2005 (propofol-only TCI 5 mcg/mL 60 min, age 26) | 13 (1.00) | -17.4% (115->95 mmHg, SE 2.65%) | -17.5% (z=-0.03) | -22.5% (z=-1.28) | -30.0% (MAP) (z=-3.14) | -11.8% (MAP) (z=+1.40) | -16.0% (MAP) (z=+0.34) | -26.2% (MAP) (z=-2.21) |
| Guignard 2000 (propofol Ce 4 + remi 0 ng/mL, age 39) | 10 (0.33) | -13.8% (99.3->85.6 mmHg, SE 5.35%) | -15.9% (z=-0.34) | -18.0% (z=-0.68) | -18.8% (z=-0.82) | -7.7% (z=+0.99) | -17.7% (z=-0.64) | -15.8% (z=-0.33) |
| Guignard 2000 (propofol Ce 4 + remi 2 ng/mL, age 42) | 10 (0.33) | -18.1% (98.2->80.4 mmHg, SE 4.44%) | -23.7% (z=-1.04) | -28.1% (z=-1.87) | -26.1% (z=-1.49) | -15.5% (z=+0.49) | -22.3% (z=-0.79) | -22.7% (z=-0.85) |
| Guignard 2000 (propofol Ce 4 + remi 4 ng/mL, age 54) | 10 (0.33) | -18.5% (91.7->74.7 mmHg, SE 4.41%) | -28.0% (z=-1.78) | -39.8% (z=-4.00) | -32.3% (z=-2.58) | -21.9% (z=-0.64) | -24.6% (z=-1.15) | -28.8% (z=-1.94) |
| Sjøen 2023 low-dose (propofol 1.4 mg/kg + remi, age 35) | 34 (0.50) | -31.0% (SAP, SE 1.13%) | -22.6% (z=+2.63) | -32.3% (z=-0.39) | -30.2% (MAP) (z=+0.24) | -26.8% (MAP) (z=+1.30) | -29.8% (MAP) (z=+0.38) | -27.9% (MAP) (z=+0.98) |
| Sjøen 2023 high-dose (propofol 2.7 mg/kg + remi, age 36) | 31 (0.50) | -36.0% (SAP, SE 1.31%) | -26.0% (z=+3.07) | -37.2% (z=-0.35) | -32.4% (MAP) (z=+1.09) | -26.7% (MAP) (z=+2.83) | -29.4% (MAP) (z=+2.01) | -30.1% (MAP) (z=+1.80) |
| Sjøen 2024 low-remi (propofol 1.8 mg/kg + remi Ce 2, age 36) | 31 (0.33) | -30.0% (SAP, SE 1.19%) | -23.1% (z=+2.14) | -26.8% (z=+0.98) | -22.6% (MAP) (z=+2.30) | -16.0% (MAP) (z=+4.33) | -21.4% (MAP) (z=+2.66) | -20.4% (MAP) (z=+2.96) |
| Sjøen 2024 med-remi (propofol 1.8 mg/kg + remi Ce 4, age 36) | 33 (0.33) | -32.0% (SAP, SE 1.17%) | -24.6% (z=+2.31) | -32.2% (z=-0.07) | -27.5% (MAP) (z=+1.39) | -21.9% (MAP) (z=+3.12) | -26.7% (MAP) (z=+1.66) | -25.4% (MAP) (z=+2.05) |
| Sjøen 2024 high-remi (propofol 1.8 mg/kg + remi Ce 8, age 35) | 30 (0.33) | -32.0% (SAP, SE 1.17%) | -23.3% (z=+2.70) | -40.8% (z=-2.72) | -35.6% (MAP) (z=-1.13) | -31.4% (MAP) (z=+0.18) | -32.8% (MAP) (z=-0.24) | -34.1% (MAP) (z=-0.65) |
| Sjøen 2026 placebo (propofol 1.8 mg/kg + remi 8->5, age 41) | 32 (1.00) | -32.0% (SAP, SE 1.06%) | -24.8% (z=+2.26) | -36.8% (z=-1.52) | -31.3% (MAP) (z=+0.23) | -25.8% (MAP) (z=+1.95) | -29.2% (MAP) (z=+0.87) | -29.1% (MAP) (z=+0.90) |
| Poterman 2017 (Schnider Ce 2.5 + Minto Ce 8, 10 min, age 50) | 26 (1.00) | -33.0% (-37 mmHg of 112, SE 1.6%) | -23.0% (z=+2.96) | -46.6% (z=-4.01) | -47.8% (z=-4.34) | -31.1% (z=+0.55) | -49.3% (z=-4.78) | -42.4% (z=-2.76) |
| Oh 2025 (Schnider propofol Ce 3.5 + Minto remi Ce 2->3, age 73) | 209 (1.00) | -25.8% (SD 10.1%, SE 0.70%) | -26.1% (z=-0.10) | -45.9% (z=-6.52) | -38.3% (z=-4.07) | -30.5% (z=-1.54) | -29.3% (z=-1.15) | -33.6% (z=-2.52) |

### Summary across 19 TIVA studies (29 arms, total study weight 19.0)

| Simulator | J_TIVA_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | |z|<=2 | |z|<=3 | max |z| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (default) | 52.40 | 2.76 | 2.62 | 5.54 | +2.74 | 20/29 | 28/29 | 3.07 |
| AnaSim (Su 2023) | 98.82 | 5.20 | 5.99 | 7.83 | -5.48 | 20/29 | 26/29 | 6.52 |
| PAS (Su) | 73.27 | 3.86 | 4.69 | 6.63 | -2.54 | 22/29 | 26/29 | 4.34 |
| PAS (VitalDB) | 126.53 | 6.66 | 7.03 | 10.33 | +7.07 | 18/29 | 22/29 | 5.28 |
| AReS (shipped) | 62.65 | 3.30 | 3.73 | 6.14 | +2.36 | 25/29 | 27/29 | 4.78 |
| AReS (corrected) | 54.57 | 2.87 | 3.27 | 5.78 | +0.47 | 21/29 | 28/29 | 3.26 |

## 2. Controlled N2O-free sevoflurane trials (5 studies, 8 steady-state endpoints)

| Trial | n (w) | Observed | AnaSim (default) | AnaSim (Su 2023) |
|---|---:|---|---|---|
| Malan 1995 (sevoflurane 1.0 MAC / 2.05% ET, age 26) | 7 (0.50) | -30.4% (92->64 mmHg, SE 2.2%) | -24.0% (z=+1.72, ET 2.06%) | -22.0% (z=+2.25, ET 2.06%) |
| Malan 1995 (sevoflurane 1.5 MAC / 3.075% ET, age 26) | 7 (0.50) | -37.6% (92->57.4 mmHg, SE 2.2%) | -33.0% (z=+1.23, ET 3.08%) | -28.7% (z=+2.39, ET 3.08%) |
| Ebert 1995 (sevoflurane 0.41 MAC / 1.0% ET, age 25) | 12 (0.33) | -21.2% (92.5->72.9 mmHg, SE 3.6%) | -14.9% (z=+1.34, ET 0.99%) | -13.6% (z=+1.63, ET 0.99%) |
| Ebert 1995 (sevoflurane 0.83 MAC / 2.0% ET, age 25) | 12 (0.33) | -27.2% (92.5->67.3 mmHg, SE 3.6%) | -24.4% (z=+0.60, ET 2.01%) | -22.2% (z=+1.06, ET 2.01%) |
| Ebert 1995 (sevoflurane 1.24 MAC / 3.0% ET, age 25) | 12 (0.33) | -38.6% (92.5->56.8 mmHg, SE 3.6%) | -32.7% (z=+1.26, ET 3.01%) | -28.7% (z=+2.11, ET 3.01%) |
| M. Tanaka 2001 (sevoflurane 2.02% ET 20 min, age 23) | 10 (1.00) | -26.0% (123->91 mmHg, SE 1.54%) | -24.3% (z=+0.50, ET 2.03%) | -24.1% (z=+0.55, ET 2.03%) |
| Nagasaki 2001 (sevoflurane 2.00% ET 20 min, age 23) | 10 (1.00) | -26.2% (126->93 mmHg, SE 1.51%) | -24.2% (z=+0.59, ET 2.01%) | -23.9% (z=+0.67, ET 2.01%) |
| Umehara 2006 (sevoflurane 2.00% ET 30 min, age 24) | 11 (1.00) | -17.8% (118->97 mmHg, SE 1.02%) | -24.2% (z=-2.02, ET 2.00%) | -24.1% (z=-1.99, ET 2.00%) |

| Simulator | J_sevo_lit (tau=3) | Per study | Cluster-wt / cluster | tau_hat (%) | Bias (%) | |z|<=2 | |z|<=3 | max |z| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AnaSim (default) | 8.16 | 1.63 | 1.68 | 4.06 | +1.55 | 7/8 | 8/8 | 2.02 |
| AnaSim (Su 2023) | 12.83 | 2.57 | 3.23 | 5.65 | +2.79 | 5/8 | 8/8 | 2.39 |

## 3. Computational performance (60-minute TIVA patient simulation)

| Simulator configuration | Wall-clock time (s) | Real-time factor (x) |
|---|---:|---:|
| AnaSim (full multi-system engine, headless, dt=1 s) | 4.228 | 852x |
| AnaSim (full engine + 100 Hz monitor waveforms, dt=1 s) | 6.345 | 567x |
| PAS 2.0 (PK + Su hemo full_sim, dt=1 s) | 1.225 | 2940x |
| AReS (as shipped Simulator, t_s=5 s) | 0.748 | 4816x |
