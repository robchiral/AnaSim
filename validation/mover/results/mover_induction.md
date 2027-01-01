# MOVER external evaluation: induction hemodynamics

Generated 2027-01-01. External evaluation with fixed AnaSim parameters, excluding CPB, OLV, LMA, ketamine, dexmedetomidine, isoflurane, desflurane, and N₂O. Uses exact MAR timestamps, recorded induction and intubation events, causal zero-order held 1-min `SEV In`, bag-mask ventilation when airway pressure (`>= 8 cmH₂O`) and exhaled flow indicate positive-pressure breaths (or flow alone after 60 s when PIP is absent), and causal ventilator and FGF settings. Scores `+1` to `+10 min` through `Anesthesia Ready` (bounded to 2-10 min; 10 min when missing) and first vasoactive drug, alongside the `MAP < 65`, `SAP < 90`, or `HR < 45` stopping rule. Errors are predicted minus measured with 500-resample patient bootstrap 95% CIs.

Screened unique-MRN GA encounters with Induction + Intubation: 13229 (eligible Sevoflurane pool: 9647). Evaluated: Sevoflurane random cohort 539 (446 without vasoactive drugs, 93 vasoactive-censored), Sevoflurane all pre-induction arterial catheter 52, TIVA 49, Etomidate 44.

## Propofol + Sevoflurane induction (random cohort, censored at first vasoactive drug) (n=539)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 539 | -1.7 (-3.1 to -0.1) | -1.3 (-2.7 to 0.2) | -5.9 (-6.8 to -4.9) |
| No vasoactive drug (<=11 min) | 446 | -3.4 (-4.9 to -2.0) | -3.0 (-4.4 to -1.6) | -6.9 (-7.9 to -5.9) |
| Vasoactive-treated (censored <= first vasoactive drug) | 93 | 6.6 (2.4 to 10.7) | 6.6 (2.3 to 10.8) | -1.0 (-3.0 to 1.3) |
| Age under 45 | 182 | 0.0 (-2.0 to 2.3) | 0.3 (-1.6 to 2.6) | -8.8 (-10.5 to -7.1) |
| Age 45-59 | 140 | -3.2 (-5.7 to -0.5) | -3.2 (-5.7 to -0.4) | -5.2 (-6.9 to -3.3) |
| Age 60-69 | 112 | -3.4 (-6.4 to -0.1) | -2.5 (-5.6 to 0.8) | -4.4 (-6.1 to -2.3) |
| Age 70 and over | 105 | -0.9 (-4.1 to 2.4) | -0.4 (-3.8 to 2.9) | -3.2 (-5.2 to -1.3) |
| BMI under 25 | 169 | 0.5 (-1.9 to 3.0) | 0.9 (-1.5 to 3.3) | -6.7 (-8.4 to -4.8) |
| BMI 25-29.9 | 195 | -2.4 (-5.0 to 0.2) | -1.7 (-4.2 to 0.9) | -6.0 (-7.4 to -4.3) |
| BMI 30-34.9 | 102 | -2.8 (-5.8 to 0.2) | -2.9 (-5.8 to 0.0) | -4.1 (-6.2 to -2.0) |
| BMI 35 and over | 73 | -3.3 (-6.8 to 0.1) | -3.2 (-6.7 to 0.1) | -5.9 (-8.7 to -3.4) |
| Normotensive (no HTN dx) | 440 | -1.7 (-3.2 to -0.3) | -1.4 (-2.8 to 0.0) | -6.3 (-7.3 to -5.2) |
| Hypertensive (HTN dx) | 99 | -1.4 (-5.2 to 1.9) | -1.0 (-4.9 to 2.5) | -3.9 (-5.9 to -2.0) |
| ASA 1-2 | 255 | 0.1 (-1.6 to 2.0) | 0.4 (-1.3 to 2.4) | -7.2 (-8.5 to -5.9) |
| ASA 3+ | 284 | -3.3 (-5.4 to -1.1) | -2.9 (-5.0 to -0.7) | -4.7 (-5.9 to -3.4) |
| No pre-op midazolam | 139 | -2.5 (-5.4 to 0.6) | -2.2 (-5.2 to 0.8) | -3.9 (-5.6 to -2.2) |
| With pre-op midazolam | 400 | -1.4 (-2.9 to -0.0) | -1.0 (-2.7 to 0.3) | -6.5 (-7.4 to -5.4) |
| Oscillometric cuff | 537 | -1.7 (-3.1 to -0.4) | -1.3 (-2.8 to 0.0) | -5.9 (-6.9 to -4.9) |

Post-intubation EtCO2 (n=473): bias 1.3 (0.9 to 1.8) mmHg, MAE 5.0 (4.7 to 5.4) mmHg. Pre-intubation bag-mask ventilation recorded: 287/539 (53.2%).
Same-case induction EtSevo (1-10 min, n=512): bias -0.25 (-0.28 to -0.22) vol%, MAE 0.37 (0.35 to 0.40) vol%.
Same-case induction EtSevo (1-4 min, n=472): bias -0.31 (-0.35 to -0.28) vol%, MAE 0.39 (0.36 to 0.43) vol%.
Same-case induction EtSevo (5-10 min, n=406): bias -0.18 (-0.21 to -0.15) vol%, MAE 0.35 (0.32 to 0.37) vol%.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 143 | -2% (-8 to 2) | -9% (-11 to -6) | -3.1 (-5.4 to -0.6) | -3.1 (-5.4 to -0.6) |
| 2-5 min | 445 | -7% (-18 to 3) | -12% (-17 to 4) | -1.1 (-3.0 to 0.9) | -1.0 (-3.0 to 0.7) |
| 5-10 min | 352 | -7% (-18 to 5) | -8% (-15 to -2) | -2.9 (-4.9 to -0.7) | -3.3 (-5.4 to -1.3) |
| lowest in 10 min | 539 | -14% (-24 to -4) | -15% (-20 to -9) | - | - |
| post-intubation peak | 465 | -3% (-16 to 13) | 3% (-10 to 10) | 0.8 (-1.2 to 3.1) | - |

## Propofol + Sevoflurane induction (all eligible pre-induction arterial catheter cases) (n=52)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 52 | 0.0 (-5.1 to 4.8) | -0.0 (-4.3 to 4.4) | -0.6 (-3.4 to 2.0) |
| No vasoactive drug (<=11 min) | 31 | -0.3 (-6.3 to 5.8) | 0.3 (-4.9 to 5.7) | -2.6 (-6.1 to 1.1) |
| Vasoactive-treated (censored <= first vasoactive drug) | 21 | 0.5 (-5.9 to 6.3) | -0.4 (-6.6 to 5.0) | 2.5 (-0.2 to 4.9) |
| Age under 45 | 11 | -2.6 (-13.7 to 7.5) | -3.9 (-14.6 to 6.2) | -4.6 (-10.3 to 0.9) |
| Age 45-59 | 12 | 3.0 (-4.4 to 10.6) | 1.9 (-5.1 to 9.7) | -2.0 (-9.5 to 4.1) |
| Age 60-69 | 13 | -5.9 (-16.6 to 4.1) | -2.5 (-11.2 to 4.6) | 1.6 (-2.3 to 4.6) |
| Age 70 and over | 16 | 4.4 (-1.7 to 11.6) | 3.2 (-2.5 to 9.8) | 1.4 (-2.1 to 5.2) |
| BMI under 25 | 18 | 3.9 (-1.6 to 9.5) | 2.4 (-2.2 to 7.4) | -0.2 (-5.5 to 4.9) |
| BMI 25-29.9 | 14 | -1.4 (-11.3 to 8.6) | 2.0 (-5.9 to 9.1) | 2.0 (-2.4 to 6.2) |
| BMI 30-34.9 | 10 | -9.6 (-20.9 to 3.6) | -9.6 (-20.9 to 3.6) | -4.7 (-8.8 to -0.8) |
| BMI 35 and over | 10 | 4.7 (-2.3 to 11.2) | 2.5 (-3.3 to 8.2) | -0.8 (-8.2 to 4.8) |
| Normotensive (no HTN dx) | 32 | -0.1 (-6.0 to 6.4) | -0.1 (-5.5 to 5.2) | 0.2 (-3.2 to 3.4) |
| Hypertensive (HTN dx) | 20 | 0.2 (-5.9 to 5.6) | 0.0 (-5.5 to 5.1) | -1.9 (-5.7 to 1.9) |
| ASA 1-2 | 3 | 7.9 (-14.0 to 27.5) | 3.8 (-14.0 to 27.5) | -4.8 (-9.0 to -1.0) |
| ASA 3+ | 49 | -0.4 (-5.0 to 4.5) | -0.3 (-4.6 to 3.8) | -0.4 (-3.3 to 2.3) |
| No pre-op midazolam | 17 | 6.9 (1.6 to 12.2) | 4.9 (-0.1 to 9.7) | -0.7 (-5.3 to 3.5) |
| With pre-op midazolam | 35 | -3.3 (-9.4 to 2.2) | -2.4 (-8.3 to 2.6) | -0.6 (-3.9 to 2.4) |
| Arterial catheter | 52 | 0.0 (-5.1 to 4.8) | -0.0 (-4.3 to 4.4) | -0.6 (-3.4 to 2.0) |

Post-intubation EtCO2 (n=37): bias 1.6 (0.1 to 3.2) mmHg, MAE 4.5 (3.5 to 5.4) mmHg. Pre-intubation bag-mask ventilation recorded: 29/52 (55.8%).
Same-case induction EtSevo (1-10 min, n=48): bias -0.22 (-0.29 to -0.16) vol%, MAE 0.28 (0.22 to 0.36) vol%.
Same-case induction EtSevo (1-4 min, n=45): bias -0.26 (-0.37 to -0.18) vol%, MAE 0.31 (0.22 to 0.42) vol%.
Same-case induction EtSevo (5-10 min, n=33): bias -0.19 (-0.26 to -0.13) vol%, MAE 0.29 (0.21 to 0.36) vol%.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 48 | 0% (-7 to 6) | -10% (-12 to -6) | -7.9 (-12.3 to -4.2) | -7.9 (-12.3 to -4.2) |
| 2-5 min | 49 | -11% (-21 to -1) | -11% (-18 to -3) | 1.1 (-4.7 to 6.8) | 1.0 (-4.6 to 6.7) |
| 5-10 min | 33 | -12% (-23 to 2) | -7% (-13 to -3) | 4.8 (-3.7 to 13.4) | 2.3 (-5.8 to 11.3) |
| lowest in 10 min | 52 | -24% (-33 to -10) | -20% (-23 to -14) | - | - |
| post-intubation peak | 44 | -1% (-13 to 8) | 10% (3 to 16) | 7.2 (0.2 to 14.4) | - |

## TIVA (Propofol + Remifentanil infusion) induction (n=49)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 49 | -3.9 (-8.8 to 1.5) | -3.8 (-8.9 to 1.5) | -4.8 (-7.8 to -1.8) |
| No vasoactive drug (<=11 min) | 34 | -9.5 (-15.6 to -3.8) | -9.3 (-15.4 to -3.6) | -5.6 (-9.7 to -2.2) |
| Vasoactive-treated (censored <= first vasoactive drug) | 15 | 8.8 (0.4 to 17.7) | 8.8 (0.5 to 17.7) | -2.8 (-6.1 to 0.5) |
| Age under 45 | 11 | 2.0 (-7.4 to 11.9) | 1.6 (-7.8 to 11.6) | -5.9 (-14.2 to 1.7) |
| Age 45-59 | 10 | -15.5 (-23.8 to -7.3) | -14.9 (-23.3 to -6.6) | -3.7 (-7.8 to 1.3) |
| Age 60-69 | 14 | -5.3 (-15.5 to 5.2) | -5.3 (-15.5 to 5.2) | -4.1 (-9.0 to 0.5) |
| Age 70 and over | 14 | 1.2 (-9.6 to 11.3) | 1.4 (-9.6 to 11.7) | -5.2 (-10.5 to 0.0) |
| BMI under 25 | 17 | 2.7 (-6.9 to 12.6) | 2.8 (-7.1 to 12.6) | -7.9 (-12.6 to -3.5) |
| BMI 25-29.9 | 18 | -10.7 (-18.8 to -3.2) | -10.5 (-18.8 to -2.7) | -3.7 (-7.1 to -0.1) |
| BMI 30-34.9 | 12 | -2.4 (-12.5 to 10.0) | -2.7 (-12.7 to 9.8) | -1.5 (-7.3 to 4.4) |
| Normotensive (no HTN dx) | 37 | -3.1 (-9.7 to 4.2) | -3.0 (-9.8 to 4.2) | -4.0 (-6.6 to -1.3) |
| Hypertensive (HTN dx) | 12 | -6.1 (-14.4 to 2.3) | -6.1 (-14.4 to 2.3) | -7.2 (-14.6 to 0.0) |
| ASA 1-2 | 18 | -11.2 (-18.4 to -5.5) | -10.9 (-18.2 to -5.1) | -9.3 (-14.5 to -4.7) |
| ASA 3+ | 31 | 0.4 (-7.4 to 8.2) | 0.3 (-7.6 to 8.3) | -2.1 (-6.3 to 1.4) |
| No pre-op midazolam | 20 | -3.8 (-12.3 to 5.3) | -4.0 (-12.3 to 5.0) | -5.1 (-9.6 to -0.6) |
| With pre-op midazolam | 29 | -3.9 (-11.5 to 2.6) | -3.7 (-11.6 to 3.1) | -4.5 (-8.4 to -0.7) |
| Oscillometric cuff | 49 | -3.9 (-8.8 to 1.5) | -3.8 (-8.9 to 1.5) | -4.8 (-7.8 to -1.8) |

Post-intubation EtCO2 (n=44): bias 1.1 (-0.8 to 3.3) mmHg, MAE 5.5 (4.2 to 7.0) mmHg. Pre-intubation bag-mask ventilation recorded: 20/49 (40.8%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 8 | -8% (-19 to -4) | -8% (-11 to -3) | 8.4 (-2.0 to 21.6) | 8.4 (-2.0 to 21.6) |
| 2-5 min | 44 | -12% (-24 to 1) | -14% (-20 to -3) | 0.5 (-6.6 to 6.7) | -0.5 (-7.1 to 5.9) |
| 5-10 min | 39 | -10% (-22 to 0) | -19% (-24 to -14) | -10.4 (-17.1 to -3.2) | -13.8 (-21.2 to -7.0) |
| lowest in 10 min | 49 | -22% (-28 to -8) | -21% (-27 to -16) | - | - |
| post-intubation peak | 40 | -7% (-22 to 5) | -7% (-16 to 0) | 0.8 (-7.2 to 8.2) | - |

## Etomidate bolus induction (ASA 1-4) (n=44)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 44 | 2.4 (-2.1 to 7.0) | 2.8 (-1.8 to 7.5) | 2.9 (0.5 to 5.5) |
| No vasoactive drug (<=11 min) | 31 | 4.8 (-0.2 to 10.3) | 5.2 (0.0 to 10.7) | 2.3 (-0.7 to 5.4) |
| Vasoactive-treated (censored <= first vasoactive drug) | 13 | -3.3 (-10.7 to 4.5) | -2.9 (-10.7 to 4.7) | 4.3 (-0.6 to 9.7) |
| Age under 45 | 12 | 0.7 (-4.5 to 6.2) | 1.7 (-3.7 to 7.6) | -0.0 (-5.7 to 6.6) |
| Age 45-59 | 8 | 5.4 (-8.4 to 19.3) | 5.4 (-8.4 to 19.3) | 8.6 (4.7 to 13.5) |
| Age 60-69 | 9 | 3.4 (-6.1 to 13.6) | 3.4 (-6.1 to 13.6) | 0.9 (-5.6 to 9.3) |
| Age 70 and over | 15 | 1.6 (-6.3 to 9.2) | 2.0 (-6.1 to 9.5) | 3.5 (0.7 to 6.0) |
| BMI under 25 | 22 | 1.0 (-5.7 to 8.6) | 1.5 (-5.3 to 9.2) | -0.6 (-3.2 to 2.8) |
| BMI 25-29.9 | 10 | 10.1 (2.7 to 17.8) | 10.1 (2.7 to 17.8) | 6.5 (0.6 to 12.6) |
| BMI 30-34.9 | 6 | -1.1 (-10.4 to 12.8) | -0.4 (-9.6 to 13.5) | 4.4 (-3.1 to 11.0) |
| BMI 35 and over | 6 | -1.6 (-11.3 to 9.0) | -1.6 (-11.3 to 9.0) | 8.2 (1.2 to 15.6) |
| Normotensive (no HTN dx) | 33 | 2.9 (-2.2 to 8.1) | 3.2 (-1.9 to 8.6) | 2.2 (-1.2 to 5.7) |
| Hypertensive (HTN dx) | 11 | 1.1 (-5.7 to 8.4) | 1.5 (-5.2 to 8.9) | 5.1 (2.7 to 7.6) |
| ASA 1-2 | 5 | 4.0 (-2.6 to 12.9) | 4.9 (-0.8 to 12.9) | -5.9 (-13.2 to 2.4) |
| ASA 3+ | 39 | 2.2 (-2.8 to 6.7) | 2.5 (-2.4 to 7.2) | 4.0 (1.5 to 6.8) |
| No pre-op midazolam | 27 | 0.6 (-5.2 to 6.8) | 0.8 (-5.0 to 7.0) | 5.8 (2.4 to 9.1) |
| With pre-op midazolam | 17 | 5.3 (-1.3 to 11.2) | 6.0 (-0.8 to 12.1) | -1.7 (-5.4 to 2.2) |
| Arterial catheter | 16 | -1.2 (-7.6 to 5.0) | -0.2 (-7.0 to 6.4) | 1.7 (-2.1 to 5.4) |
| Oscillometric cuff | 28 | 4.5 (-1.8 to 10.4) | 4.5 (-1.8 to 10.4) | 3.6 (0.6 to 7.1) |

Post-intubation EtCO2 (n=31): bias 1.5 (-0.9 to 3.8) mmHg, MAE 5.3 (4.0 to 7.1) mmHg. Pre-intubation bag-mask ventilation recorded: 18/44 (40.9%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (predicted minus measured):

| Window | n | Measured dMAP (%) | Predicted dMAP (%) | MAP err, all (mmHg) | MAP err, stopping rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 24 | -0% (-10 to 10) | -2% (-3 to 0) | -0.6 (-5.9 to 4.5) | -0.6 (-5.9 to 4.5) |
| 2-5 min | 36 | 9% (-2 to 19) | 3% (-2 to 20) | 1.2 (-3.9 to 5.9) | 1.1 (-4.6 to 6.2) |
| 5-10 min | 24 | 9% (-10 to 21) | 11% (2 to 16) | 4.9 (-2.9 to 11.9) | 5.6 (-1.6 to 14.0) |
| lowest in 10 min | 44 | -5% (-16 to 7) | -2% (-6 to 0) | - | - |
| post-intubation peak | 35 | 18% (3 to 28) | 26% (18 to 32) | 8.2 (2.5 to 14.5) | - |

Exclusions: intubation outside 0-10 min of induction: 350; isoflurane, desflurane, or nitrous oxide exposure: 31; ketamine or dexmedetomidine during induction: 504; no inspired sevoflurane recorded: 40; no pre-induction HR within 5 min: 32; no pre-induction MAP within 15 min: 130; vasoactive drug before +1 min: 994; volatile exposure in TIVA candidate: 64.

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
