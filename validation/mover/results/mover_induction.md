# MOVER external evaluation: induction hemodynamics

Generated 2026-12-27. External evaluation with fixed AnaSim parameters, excluding CPB, OLV, LMA, ketamine, dexmedetomidine, isoflurane, desflurane, and N₂O. Uses exact MAR timestamps, recorded induction and intubation events, causal zero-order held 1-min `SEV In`, bag-mask ventilation when airway pressure (`>= 8 cmH₂O`) and exhaled flow indicate positive-pressure breaths (or flow alone after 60 s when PIP is absent), and causal ventilator and FGF settings. Scores `+1` to `+10 min` through `Anesthesia Ready` (bounded to 2-10 min; 10 min when missing) and first vasoactive drug, alongside the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Screened unique-MRN GA encounters with Induction + Intubation: 13229 (eligible Sevoflurane pool: 9703). Evaluated: Sevoflurane random cohort 540 (446 without vasoactive drugs, 94 vasoactive-censored), Sevoflurane all pre-induction arterial catheter 59, TIVA 49, Etomidate 48.

## Propofol + Sevoflurane induction (random cohort, censored at first vasoactive drug) (n=540)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 540 | -2.9 (-4.3 to -1.6) | -2.6 (-4.0 to -1.3) | -6.7 (-7.7 to -5.7) |
| No vasoactive drug (<=11 min) | 446 | -4.7 (-6.0 to -3.4) | -4.3 (-5.7 to -3.0) | -7.6 (-8.5 to -6.5) |
| Vasoactive-treated (censored <= first vasoactive drug) | 94 | 5.5 (1.7 to 9.1) | 5.3 (1.5 to 9.0) | -2.5 (-4.7 to -0.3) |
| Age under 45 | 182 | -1.0 (-3.2 to 1.2) | -0.8 (-3.0 to 1.5) | -9.5 (-11.1 to -7.7) |
| Age 45-59 | 139 | -4.1 (-6.9 to -1.5) | -4.1 (-7.0 to -1.5) | -6.1 (-7.8 to -4.4) |
| Age 60-69 | 111 | -5.1 (-8.5 to -1.8) | -4.4 (-7.8 to -1.2) | -5.6 (-7.9 to -3.4) |
| Age 70 and over | 108 | -2.5 (-5.9 to 0.8) | -2.1 (-5.6 to 1.4) | -3.9 (-5.7 to -2.2) |
| BMI under 25 | 169 | -0.9 (-3.3 to 1.9) | -0.6 (-2.9 to 2.1) | -7.8 (-9.5 to -6.0) |
| BMI 25-29.9 | 196 | -3.5 (-6.0 to -1.2) | -2.9 (-5.4 to -0.5) | -6.7 (-8.2 to -5.1) |
| BMI 30-34.9 | 101 | -4.0 (-7.3 to -1.0) | -4.2 (-7.3 to -1.2) | -5.1 (-7.4 to -3.2) |
| BMI 35 and over | 74 | -4.5 (-7.7 to -1.4) | -4.5 (-7.5 to -1.3) | -6.6 (-9.1 to -3.8) |
| Normotensive (no HTN dx) | 435 | -3.0 (-4.5 to -1.5) | -2.6 (-4.2 to -1.1) | -7.1 (-8.1 to -6.0) |
| Hypertensive (HTN dx) | 105 | -2.9 (-6.1 to 0.1) | -2.6 (-6.0 to 0.6) | -5.3 (-7.4 to -3.1) |
| ASA 1-2 | 254 | -1.2 (-3.2 to 0.5) | -0.9 (-2.9 to 0.8) | -8.0 (-9.3 to -6.6) |
| ASA 3+ | 286 | -4.5 (-6.3 to -2.5) | -4.2 (-6.1 to -2.3) | -5.6 (-7.1 to -4.3) |
| No pre-op midazolam | 141 | -3.8 (-6.5 to -0.6) | -3.5 (-6.4 to -0.3) | -4.6 (-6.5 to -2.9) |
| With pre-op midazolam | 399 | -2.7 (-4.4 to -1.2) | -2.3 (-4.1 to -0.9) | -7.4 (-8.7 to -6.4) |
| Arterial catheter | 3 | -5.8 (-33.5 to 15.5) | -9.1 (-33.5 to 15.5) | -10.0 (-17.5 to 0.6) |
| Oscillometric cuff | 537 | -2.9 (-4.3 to -1.7) | -2.6 (-4.0 to -1.3) | -6.7 (-7.6 to -5.7) |

Telemetry-aligned intubation sensitivity (shifted in 392/540 cases, median shift +60 s): MAP err all -4.3 (-5.6 to -2.8), stopping rule -4.0 (-5.4 to -2.5) mmHg (2-5 min -4.7 (-6.5 to -2.9); 5-10 min -3.9 (-6.1 to -1.9)); EtSevo bias -0.26 (-0.29 to -0.24) vol%, MAE 0.37 (0.35 to 0.41) vol%.

Post-intubation EtCO2 (n=476): bias 1.4 (0.9 to 1.9) mmHg, MAE 5.0 (4.6 to 5.4) mmHg. Pre-intubation bag-mask ventilation recorded: 287/540 (53.1%).
Same-case induction EtSevo (1-10 min, n=514): bias -0.25 (-0.28 to -0.23) vol%, MAE 0.37 (0.34 to 0.40) vol%.
Same-case induction EtSevo (1-4 min, n=473): bias -0.31 (-0.35 to -0.28) vol%, MAE 0.40 (0.36 to 0.44) vol%.
Same-case induction EtSevo (5-10 min, n=410): bias -0.18 (-0.21 to -0.15) vol%, MAE 0.35 (0.32 to 0.38) vol%.
Same-case induction EtSevo (EtSevo >= 0.1 vol% and nearby EtCO2 >= 15 mmHg when present, 1-10 min, n=473): bias -0.42 (-0.45 to -0.39) vol%, MAE 0.50 (0.47 to 0.53) vol%.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 146 | -2% (-8 to 3) | -10% (-12 to -7) | -4.1 (-6.5 to -1.8) | -4.1 (-6.5 to -1.8) |
| 2-5 min | 445 | -7% (-19 to 3) | -14% (-19 to 3) | -3.0 (-4.9 to -1.2) | -3.0 (-4.8 to -1.1) |
| 5-10 min | 356 | -7% (-18 to 5) | -9% (-15 to -2) | -3.5 (-5.6 to -1.5) | -3.9 (-6.0 to -1.8) |
| lowest in 10 min | 540 | -14% (-24 to -4) | -16% (-21 to -10) | - | - |
| post-intubation peak | 467 | -3% (-17 to 13) | 1% (-11 to 8) | -0.8 (-3.0 to 1.5) | - |

## Propofol + Sevoflurane induction (all eligible pre-induction arterial catheter cases) (n=59)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 59 | -2.2 (-6.3 to 1.3) | -1.8 (-5.0 to 1.3) | -1.8 (-4.1 to 0.3) |
| No vasoactive drug (<=11 min) | 33 | -2.2 (-7.4 to 3.1) | -1.8 (-7.2 to 2.9) | -3.6 (-7.5 to -0.4) |
| Vasoactive-treated (censored <= first vasoactive drug) | 26 | -2.2 (-7.7 to 2.8) | -1.6 (-6.1 to 2.7) | 0.6 (-2.3 to 3.3) |
| Age under 45 | 12 | -2.3 (-12.8 to 6.8) | -3.6 (-13.4 to 5.8) | -4.7 (-10.1 to 0.3) |
| Age 45-59 | 15 | -0.7 (-7.0 to 5.2) | -1.6 (-7.8 to 4.6) | -2.1 (-7.9 to 3.4) |
| Age 60-69 | 16 | -7.5 (-16.2 to 0.5) | -2.8 (-9.9 to 3.0) | -0.7 (-4.8 to 2.9) |
| Age 70 and over | 16 | 1.8 (-4.1 to 7.3) | 0.5 (-5.0 to 5.6) | -0.3 (-3.2 to 2.8) |
| BMI under 25 | 20 | 1.5 (-3.7 to 6.6) | -0.4 (-5.3 to 4.4) | -2.0 (-7.9 to 2.7) |
| BMI 25-29.9 | 18 | -3.2 (-10.1 to 3.8) | -0.7 (-6.3 to 4.5) | 0.7 (-2.4 to 3.5) |
| BMI 30-34.9 | 11 | -12.6 (-24.0 to -1.7) | -8.8 (-20.8 to 2.2) | -5.7 (-9.3 to -2.1) |
| BMI 35 and over | 10 | 3.8 (-2.9 to 10.2) | 1.4 (-4.5 to 7.1) | -1.5 (-8.5 to 4.2) |
| Normotensive (no HTN dx) | 36 | -2.2 (-7.8 to 2.9) | -1.1 (-6.1 to 3.1) | -1.0 (-4.0 to 1.8) |
| Hypertensive (HTN dx) | 23 | -2.1 (-7.3 to 2.7) | -2.8 (-7.5 to 2.1) | -2.9 (-6.8 to 0.4) |
| ASA 1-2 | 4 | 2.2 (-12.7 to 17.1) | -1.0 (-12.7 to 15.5) | -4.3 (-8.3 to -1.2) |
| ASA 3+ | 55 | -2.5 (-6.6 to 1.2) | -1.8 (-5.2 to 1.6) | -1.6 (-3.9 to 0.5) |
| No pre-op midazolam | 21 | 4.0 (-1.2 to 8.6) | 2.2 (-2.3 to 6.6) | -1.1 (-5.2 to 2.2) |
| With pre-op midazolam | 38 | -5.6 (-11.0 to -0.3) | -4.0 (-8.8 to 1.1) | -2.2 (-5.4 to 0.6) |
| Arterial catheter | 59 | -2.2 (-6.3 to 1.3) | -1.8 (-5.0 to 1.3) | -1.8 (-4.1 to 0.3) |

Telemetry-aligned intubation sensitivity (shifted in 40/59 cases, median shift +60 s): MAP err all -5.1 (-9.1 to -1.8), stopping rule -4.5 (-8.1 to -1.3) mmHg (2-5 min -7.0 (-12.0 to -2.6); 5-10 min 0.9 (-6.2 to 7.5)); EtSevo bias -0.23 (-0.31 to -0.16) vol%, MAE 0.29 (0.22 to 0.38) vol%.

Post-intubation EtCO2 (n=39): bias 2.1 (0.5 to 3.6) mmHg, MAE 4.8 (3.8 to 5.7) mmHg. Pre-intubation bag-mask ventilation recorded: 32/59 (54.2%).
Same-case induction EtSevo (1-10 min, n=53): bias -0.23 (-0.32 to -0.16) vol%, MAE 0.29 (0.22 to 0.37) vol%.
Same-case induction EtSevo (1-4 min, n=50): bias -0.27 (-0.36 to -0.17) vol%, MAE 0.30 (0.21 to 0.40) vol%.
Same-case induction EtSevo (5-10 min, n=35): bias -0.19 (-0.25 to -0.13) vol%, MAE 0.28 (0.21 to 0.36) vol%.
Same-case induction EtSevo (EtSevo >= 0.1 vol% and nearby EtCO2 >= 15 mmHg when present, 1-10 min, n=43): bias -0.41 (-0.50 to -0.33) vol%, MAE 0.45 (0.37 to 0.52) vol%.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 55 | 0% (-6 to 6) | -10% (-14 to -6) | -9.1 (-13.1 to -5.6) | -9.1 (-13.1 to -5.6) |
| 2-5 min | 55 | -10% (-20 to -0) | -12% (-20 to -4) | -2.4 (-7.9 to 2.4) | -1.2 (-5.7 to 3.2) |
| 5-10 min | 35 | -12% (-22 to 2) | -7% (-13 to -3) | 3.2 (-4.2 to 10.6) | 0.8 (-6.3 to 8.7) |
| lowest in 10 min | 59 | -22% (-30 to -10) | -20% (-24 to -14) | - | - |
| post-intubation peak | 47 | 1% (-10 to 9) | 8% (0 to 16) | 5.1 (-1.6 to 11.3) | - |

## TIVA (Propofol + Remifentanil infusion) induction (n=49)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 49 | -6.1 (-11.8 to -0.6) | -6.0 (-11.7 to -0.2) | -6.0 (-9.3 to -3.3) |
| No vasoactive drug (<=11 min) | 34 | -11.9 (-17.9 to -5.7) | -11.8 (-17.8 to -5.6) | -7.0 (-10.8 to -3.0) |
| Vasoactive-treated (censored <= first vasoactive drug) | 15 | 6.9 (-2.1 to 16.9) | 7.0 (-2.3 to 16.9) | -3.9 (-7.6 to -0.1) |
| Age under 45 | 11 | -0.2 (-10.0 to 8.7) | -0.5 (-10.1 to 8.4) | -7.4 (-17.1 to 1.2) |
| Age 45-59 | 10 | -17.7 (-26.2 to -9.8) | -17.0 (-26.0 to -9.0) | -5.0 (-9.1 to -0.6) |
| Age 60-69 | 14 | -7.7 (-20.0 to 2.7) | -7.7 (-20.0 to 2.7) | -5.4 (-10.1 to -0.6) |
| Age 70 and over | 14 | -1.0 (-12.1 to 10.4) | -0.8 (-11.8 to 10.5) | -6.3 (-12.0 to -1.6) |
| BMI under 25 | 17 | 0.5 (-9.0 to 10.3) | 0.8 (-8.4 to 10.5) | -8.9 (-13.2 to -4.7) |
| BMI 25-29.9 | 18 | -13.0 (-21.5 to -4.6) | -12.7 (-21.4 to -4.3) | -5.0 (-8.2 to -1.8) |
| BMI 30-34.9 | 12 | -4.9 (-13.7 to 7.5) | -5.1 (-14.0 to 7.0) | -2.9 (-8.8 to 3.7) |
| Normotensive (no HTN dx) | 37 | -5.2 (-12.0 to 1.9) | -5.1 (-11.9 to 1.9) | -5.2 (-8.0 to -2.4) |
| Hypertensive (HTN dx) | 12 | -8.9 (-17.2 to -0.5) | -8.9 (-17.2 to -0.5) | -8.5 (-16.1 to -1.6) |
| ASA 1-2 | 18 | -13.4 (-20.4 to -6.8) | -13.1 (-20.3 to -6.4) | -10.6 (-14.7 to -6.6) |
| ASA 3+ | 31 | -1.9 (-9.3 to 5.6) | -1.9 (-9.5 to 5.6) | -3.3 (-6.9 to -0.0) |
| No pre-op midazolam | 20 | -6.0 (-15.8 to 3.7) | -6.1 (-15.6 to 3.4) | -6.3 (-10.5 to -1.8) |
| With pre-op midazolam | 29 | -6.2 (-12.9 to 1.2) | -6.0 (-12.9 to 1.9) | -5.8 (-10.2 to -2.4) |
| Oscillometric cuff | 49 | -6.1 (-11.8 to -0.6) | -6.0 (-11.7 to -0.2) | -6.0 (-9.3 to -3.3) |

Telemetry-aligned intubation sensitivity (shifted in 32/49 cases, median shift +60 s): MAP err all -7.6 (-13.2 to -1.6), stopping rule -7.6 (-13.3 to -1.7) mmHg (2-5 min -4.6 (-11.1 to 2.6); 5-10 min -12.8 (-19.2 to -5.8)).

Post-intubation EtCO2 (n=44): bias 1.1 (-1.0 to 3.1) mmHg, MAE 5.5 (4.3 to 6.9) mmHg. Pre-intubation bag-mask ventilation recorded: 20/49 (40.8%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 8 | -8% (-19 to -4) | -9% (-12 to -3) | 7.4 (-2.1 to 19.3) | 7.4 (-2.1 to 19.3) |
| 2-5 min | 44 | -12% (-24 to 1) | -16% (-23 to -6) | -2.0 (-8.1 to 4.1) | -3.0 (-9.5 to 3.1) |
| 5-10 min | 39 | -10% (-22 to 0) | -21% (-26 to -16) | -12.6 (-19.4 to -5.8) | -16.2 (-22.9 to -9.1) |
| lowest in 10 min | 49 | -22% (-28 to -8) | -23% (-29 to -17) | - | - |
| post-intubation peak | 40 | -7% (-22 to 5) | -10% (-17 to -2) | -1.7 (-8.8 to 5.4) | - |

## Etomidate bolus induction (ASA 1-4) (n=48)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 48 | 2.9 (-1.0 to 7.0) | 3.2 (-0.8 to 7.1) | 2.8 (-0.3 to 5.6) |
| No vasoactive drug (<=11 min) | 33 | 4.7 (-0.3 to 9.6) | 5.1 (0.1 to 10.0) | 2.4 (-0.9 to 5.8) |
| Vasoactive-treated (censored <= first vasoactive drug) | 15 | -1.3 (-8.0 to 5.2) | -0.9 (-7.9 to 5.6) | 3.5 (-0.7 to 8.4) |
| Age under 45 | 13 | 0.3 (-4.1 to 5.0) | 1.2 (-3.5 to 5.9) | 1.6 (-4.6 to 8.8) |
| Age 45-59 | 8 | 5.3 (-6.1 to 18.0) | 5.3 (-6.1 to 18.0) | 8.5 (5.1 to 12.9) |
| Age 60-69 | 10 | 4.2 (-4.8 to 12.9) | 4.2 (-4.8 to 12.9) | -0.5 (-7.1 to 6.4) |
| Age 70 and over | 17 | 2.9 (-4.1 to 9.3) | 3.2 (-3.8 to 9.7) | 2.8 (-0.1 to 5.3) |
| BMI under 25 | 23 | 1.5 (-4.6 to 7.8) | 2.0 (-4.3 to 8.5) | -1.0 (-3.7 to 1.7) |
| BMI 25-29.9 | 12 | 8.7 (2.9 to 15.1) | 8.7 (2.9 to 15.1) | 6.2 (-0.0 to 12.7) |
| BMI 30-34.9 | 6 | -1.0 (-10.2 to 12.7) | -0.3 (-9.8 to 13.2) | 4.4 (-4.4 to 10.6) |
| BMI 35 and over | 7 | 0.5 (-9.3 to 12.0) | 0.5 (-9.3 to 12.0) | 7.8 (2.3 to 15.4) |
| Normotensive (no HTN dx) | 35 | 3.0 (-2.2 to 7.6) | 3.3 (-1.9 to 8.0) | 2.8 (-0.8 to 6.5) |
| Hypertensive (HTN dx) | 13 | 2.5 (-3.7 to 9.7) | 2.9 (-3.5 to 10.1) | 2.8 (-0.8 to 6.0) |
| ASA 1-2 | 5 | 4.2 (-2.5 to 11.7) | 5.1 (-0.7 to 11.7) | -5.8 (-13.1 to 1.9) |
| ASA 3+ | 43 | 2.7 (-1.4 to 7.6) | 3.0 (-1.3 to 7.9) | 3.8 (1.0 to 6.6) |
| No pre-op midazolam | 30 | 1.7 (-3.4 to 8.0) | 1.9 (-3.3 to 8.1) | 4.7 (1.2 to 8.1) |
| With pre-op midazolam | 18 | 4.7 (-1.4 to 11.3) | 5.4 (-0.8 to 11.8) | -0.4 (-4.6 to 3.3) |
| Arterial catheter | 19 | -0.0 (-5.4 to 5.4) | 0.8 (-4.6 to 6.4) | 2.3 (-2.0 to 6.5) |
| Oscillometric cuff | 29 | 4.8 (-0.8 to 10.8) | 4.8 (-0.8 to 10.8) | 3.0 (-0.6 to 6.4) |

Telemetry-aligned intubation sensitivity (shifted in 34/48 cases, median shift +60 s): MAP err all 0.7 (-2.8 to 4.9), stopping rule 1.2 (-2.3 to 5.4) mmHg (2-5 min -3.5 (-8.3 to 1.7); 5-10 min 6.8 (-0.6 to 14.7)).

Post-intubation EtCO2 (n=35): bias 1.2 (-1.0 to 3.4) mmHg, MAE 5.5 (4.1 to 7.0) mmHg. Pre-intubation bag-mask ventilation recorded: 20/48 (41.7%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 27 | 1% (-8 to 10) | -2% (-4 to 0) | -1.3 (-6.0 to 3.6) | -1.3 (-6.0 to 3.6) |
| 2-5 min | 39 | 7% (-2 to 19) | 4% (-2 to 23) | 1.6 (-2.8 to 6.6) | 1.5 (-3.3 to 6.9) |
| 5-10 min | 26 | 5% (-12 to 20) | 11% (1 to 15) | 6.0 (-1.0 to 13.4) | 6.7 (-1.4 to 14.1) |
| lowest in 10 min | 48 | -5% (-16 to 6) | -2% (-7 to -0) | - | - |
| post-intubation peak | 38 | 17% (3 to 29) | 26% (17 to 32) | 8.1 (2.7 to 14.2) | - |

Exclusions: intubation outside 0-10 min of induction: 350; isoflurane, desflurane, or nitrous oxide exposure: 33; ketamine or dexmedetomidine during induction: 499; no inspired sevoflurane recorded: 42; no pre-induction HR within 5 min: 32; no pre-induction MAP within 15 min: 129; vasoactive drug before +1 min: 940; volatile exposure in TIVA candidate: 64.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
