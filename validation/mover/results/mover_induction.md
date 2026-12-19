# MOVER external validation: induction hemodynamics

Generated 2026-12-19. Frozen AnaSim parameters (no refitting on MOVER).

## Methods

Replays unique-patient adult General Anesthesia encounters (age 18-85, weight 50-200 kg,
height 150-200 cm, BMI 18-60 kg/m², no CPB, OLV, LMA, ketamine, dexmedetomidine, isoflurane,
desflurane, or N₂O) using exact MAR bolus/infusion timestamps (including pre-op midazolam),
recorded `Induction` and `Intubation` events,
causal zero-order held 1-minute `SEV In`,
PIP-gated pre-intubation manual mask ventilation (`PIP Observed >= 8 cmH2O`) and causal
post-intubation ventilator settings (`VT`, `RR`, `Set PEEP`, `O2`/`Air` FGF from `Extra`),
pre-op hemoglobin and Cockcroft-Gault CrCl, and 1-minute arterial line or NIBP MAP, ECG HR,
and `ETCO2`. Primary Propofol + Sevoflurane sampling draws uniformly from all eligible cases
without conditioning on future pressor use, evaluating readings from `+1` to `+10 min`
post-induction up to `Anesthesia Ready` and through the first vasoactive drug timestamp (`<=`),
alongside VitalDB's stop rule (`MAP < 65`, `SBP < 90`, or `HR < 45`). All remaining eligible
Sevoflurane encounters with pre-induction invasive arterial lines are evaluated in a dedicated
A-line section.

Screened unique-MRN GA encounters with Induction + Intubation: 13229 (eligible Sevoflurane pool: 9703). Evaluated: Sevoflurane random cohort 540 (446 pressor-free, 94 pressor-censored), Sevoflurane all pre-induction A-line 59, TIVA 49, Etomidate 48.

## Propofol + Sevoflurane induction (unbiased cohort, censored at first pressor) (n=540)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 540 | -3.4 (-4.8 to -2.0) | -3.1 (-4.4 to -1.6) | -4.5 (-5.4 to -3.4) |
| Pressor-free (<=11 min) | 446 | -5.1 (-6.4 to -3.7) | -4.6 (-6.0 to -3.3) | -5.4 (-6.3 to -4.3) |
| Pressor-treated (censored <= first pressor) | 94 | 4.6 (0.9 to 8.5) | 4.5 (0.6 to 8.3) | -0.1 (-2.3 to 2.2) |
| Age under 45 | 182 | -0.2 (-2.4 to 2.0) | 0.1 (-2.2 to 2.3) | -7.3 (-9.0 to -5.5) |
| Age 45-59 | 139 | -4.3 (-7.2 to -1.8) | -4.4 (-7.3 to -1.8) | -3.9 (-5.6 to -2.1) |
| Age 60-69 | 111 | -6.2 (-9.6 to -3.0) | -5.4 (-8.9 to -2.3) | -3.6 (-5.9 to -1.2) |
| Age 70 and over | 108 | -4.7 (-8.1 to -1.3) | -4.2 (-7.7 to -0.6) | -1.3 (-3.2 to 0.5) |
| BMI under 25 | 169 | -1.1 (-3.5 to 1.7) | -0.7 (-3.1 to 1.9) | -5.7 (-7.4 to -3.9) |
| BMI 25-29.9 | 196 | -4.2 (-6.6 to -1.8) | -3.5 (-6.1 to -1.1) | -4.4 (-6.0 to -2.8) |
| BMI 30-34.9 | 101 | -4.4 (-7.6 to -1.5) | -4.6 (-7.7 to -1.6) | -2.7 (-5.0 to -0.8) |
| BMI 35 and over | 74 | -5.2 (-8.4 to -2.1) | -5.1 (-8.2 to -2.0) | -4.1 (-6.6 to -1.3) |
| Normotensive (no HTN dx) | 435 | -3.2 (-4.8 to -1.7) | -2.9 (-4.4 to -1.3) | -4.8 (-5.8 to -3.8) |
| Hypertensive (HTN dx) | 105 | -4.1 (-7.4 to -1.0) | -3.8 (-7.2 to -0.6) | -3.0 (-5.1 to -0.8) |
| ASA 1-2 | 254 | -1.2 (-3.1 to 0.6) | -0.9 (-2.8 to 0.9) | -5.8 (-7.2 to -4.5) |
| ASA 3+ | 286 | -5.4 (-7.2 to -3.4) | -5.0 (-7.0 to -3.1) | -3.2 (-4.8 to -1.9) |
| No pre-op midazolam | 141 | -5.1 (-7.8 to -1.9) | -4.8 (-7.7 to -1.5) | -2.0 (-3.9 to -0.2) |
| With pre-op midazolam | 399 | -2.8 (-4.6 to -1.3) | -2.4 (-4.2 to -0.9) | -5.3 (-6.6 to -4.3) |
| Invasive A-line | 3 | -6.2 (-34.3 to 15.5) | -9.4 (-34.3 to 15.5) | -7.5 (-15.3 to 2.9) |
| Non-invasive NIBP | 537 | -3.4 (-4.8 to -2.1) | -3.0 (-4.4 to -1.7) | -4.4 (-5.4 to -3.4) |

Telemetry-aligned intubation sensitivity (shifted in 392/540 cases, median shift +60 s): MAP err all -4.8 (-6.1 to -3.3), stop-rule -4.4 (-5.9 to -3.0) mmHg (2-5 min -4.9 (-6.8 to -3.2); 5-10 min -5.0 (-7.3 to -3.1)); EtSevo bias -0.24 (-0.27 to -0.22) % atm, MAE 0.37 (0.34 to 0.40) % atm.

Post-intubation EtCO2 (n=476): bias 2.9 (2.3 to 3.4) mmHg, MAE 5.6 (5.2 to 6.1) mmHg. Pre-intubation bag-mask ventilation recorded: 287/540 (53.1%).
Same-case induction EtSevo (1-10 min, n=514): bias -0.23 (-0.26 to -0.21) % atm, MAE 0.37 (0.34 to 0.40) % atm.
Same-case induction EtSevo (1-4 min, n=473): bias -0.30 (-0.33 to -0.26) % atm, MAE 0.39 (0.36 to 0.43) % atm.
Same-case induction EtSevo (5-10 min, n=410): bias -0.16 (-0.19 to -0.13) % atm, MAE 0.35 (0.32 to 0.37) % atm.
Same-case induction EtSevo (ventilated samples >=0.1% and EtCO2>=15, 1-10 min, n=473): bias -0.40 (-0.43 to -0.37) % atm, MAE 0.50 (0.46 to 0.53) % atm.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 146 | -2% (-8 to 3) | -9% (-12 to -6) | -3.9 (-6.2 to -1.5) | -3.9 (-6.2 to -1.5) |
| 2-5 min | 445 | -7% (-19 to 3) | -13% (-19 to 2) | -3.2 (-5.1 to -1.4) | -3.2 (-5.0 to -1.3) |
| 5-10 min | 356 | -7% (-18 to 5) | -10% (-17 to -4) | -4.6 (-6.7 to -2.6) | -5.0 (-7.0 to -2.8) |
| lowest in 10 min | 540 | -14% (-24 to -4) | -17% (-21 to -10) | - | - |
| post-intubation peak | 467 | -3% (-17 to 13) | -0% (-11 to 8) | -1.4 (-3.6 to 0.9) | - |

## Propofol + Sevoflurane induction (all eligible pre-induction A-line cases) (n=59)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 59 | -2.9 (-7.1 to 0.5) | -2.4 (-5.9 to 0.8) | 0.7 (-1.7 to 3.0) |
| Pressor-free (<=11 min) | 33 | -3.1 (-8.4 to 2.5) | -2.6 (-8.1 to 2.3) | -1.1 (-5.1 to 2.1) |
| Pressor-treated (censored <= first pressor) | 26 | -2.8 (-8.1 to 2.0) | -2.2 (-6.6 to 2.0) | 3.2 (0.0 to 6.2) |
| Age under 45 | 12 | -1.7 (-12.3 to 7.5) | -2.8 (-13.0 to 6.7) | -1.7 (-7.2 to 3.7) |
| Age 45-59 | 15 | -1.1 (-7.6 to 5.1) | -1.9 (-8.4 to 4.4) | 0.2 (-6.1 to 6.2) |
| Age 60-69 | 16 | -8.5 (-17.2 to -0.8) | -3.9 (-10.9 to 2.0) | 1.9 (-2.4 to 5.7) |
| Age 70 and over | 16 | -0.0 (-6.2 to 5.4) | -1.2 (-6.8 to 4.0) | 2.1 (-0.9 to 5.1) |
| BMI under 25 | 20 | 0.7 (-4.6 to 5.9) | -1.2 (-6.4 to 3.8) | 0.5 (-5.8 to 5.5) |
| BMI 25-29.9 | 18 | -3.8 (-10.5 to 3.2) | -1.2 (-6.5 to 4.1) | 3.2 (-0.1 to 6.6) |
| BMI 30-34.9 | 11 | -12.9 (-24.4 to -1.1) | -9.1 (-21.3 to 2.7) | -3.1 (-6.5 to 0.5) |
| BMI 35 and over | 10 | 2.4 (-5.2 to 9.2) | 0.3 (-6.3 to 6.5) | 0.9 (-5.8 to 6.4) |
| Normotensive (no HTN dx) | 36 | -2.7 (-8.4 to 2.6) | -1.5 (-6.4 to 2.7) | 1.7 (-1.4 to 4.7) |
| Hypertensive (HTN dx) | 23 | -3.3 (-8.6 to 1.2) | -3.9 (-8.6 to 0.8) | -0.8 (-4.9 to 2.7) |
| ASA 1-2 | 4 | 3.4 (-12.0 to 18.7) | 0.3 (-12.0 to 17.5) | -1.8 (-5.4 to 1.1) |
| ASA 3+ | 55 | -3.4 (-7.4 to 0.3) | -2.6 (-6.0 to 0.8) | 0.9 (-1.5 to 3.2) |
| No pre-op midazolam | 21 | 2.8 (-2.2 to 7.3) | 1.2 (-3.3 to 5.6) | 1.4 (-2.9 to 4.8) |
| With pre-op midazolam | 38 | -6.1 (-11.6 to -0.7) | -4.4 (-9.3 to 0.7) | 0.4 (-2.8 to 3.2) |
| Invasive A-line | 59 | -2.9 (-7.1 to 0.5) | -2.4 (-5.9 to 0.8) | 0.7 (-1.7 to 3.0) |

Telemetry-aligned intubation sensitivity (shifted in 40/59 cases, median shift +60 s): MAP err all -5.9 (-9.9 to -2.6), stop-rule -5.2 (-8.8 to -2.0) mmHg (2-5 min -7.6 (-12.4 to -3.2); 5-10 min -0.9 (-8.2 to 5.9)); EtSevo bias -0.22 (-0.30 to -0.15) % atm, MAE 0.28 (0.21 to 0.37) % atm.

Post-intubation EtCO2 (n=39): bias 4.5 (2.7 to 6.0) mmHg, MAE 5.7 (4.6 to 6.9) mmHg. Pre-intubation bag-mask ventilation recorded: 32/59 (54.2%).
Same-case induction EtSevo (1-10 min, n=53): bias -0.21 (-0.30 to -0.15) % atm, MAE 0.28 (0.21 to 0.37) % atm.
Same-case induction EtSevo (1-4 min, n=50): bias -0.26 (-0.35 to -0.16) % atm, MAE 0.30 (0.20 to 0.39) % atm.
Same-case induction EtSevo (5-10 min, n=35): bias -0.17 (-0.23 to -0.11) % atm, MAE 0.28 (0.21 to 0.36) % atm.
Same-case induction EtSevo (ventilated samples >=0.1% and EtCO2>=15, 1-10 min, n=43): bias -0.39 (-0.48 to -0.31) % atm, MAE 0.44 (0.36 to 0.51) % atm.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 55 | 0% (-6 to 6) | -11% (-14 to -6) | -9.1 (-12.9 to -5.5) | -9.1 (-12.9 to -5.5) |
| 2-5 min | 55 | -10% (-20 to -0) | -13% (-19 to -5) | -3.1 (-8.5 to 1.9) | -1.8 (-6.4 to 2.6) |
| 5-10 min | 35 | -12% (-22 to 2) | -10% (-14 to -3) | 1.6 (-5.9 to 8.9) | -1.0 (-8.3 to 7.2) |
| lowest in 10 min | 59 | -22% (-30 to -10) | -20% (-25 to -13) | - | - |
| post-intubation peak | 47 | 1% (-10 to 9) | 8% (-1 to 15) | 3.9 (-2.9 to 10.1) | - |

## TIVA (Propofol + Remifentanil infusion) induction (n=49)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 49 | -6.8 (-12.6 to -1.3) | -6.7 (-12.6 to -1.0) | -5.1 (-8.3 to -2.4) |
| Pressor-free (<=11 min) | 34 | -12.5 (-18.5 to -6.1) | -12.3 (-18.2 to -6.0) | -6.1 (-10.0 to -2.0) |
| Pressor-treated (censored <= first pressor) | 15 | 6.1 (-2.9 to 16.1) | 6.2 (-3.1 to 16.2) | -2.7 (-6.1 to 1.0) |
| Age under 45 | 11 | 0.4 (-9.3 to 9.4) | 0.1 (-9.5 to 9.1) | -6.6 (-16.3 to 2.2) |
| Age 45-59 | 10 | -17.6 (-25.9 to -9.9) | -16.9 (-25.7 to -9.0) | -4.5 (-8.7 to 0.4) |
| Age 60-69 | 14 | -8.5 (-20.8 to 1.9) | -8.5 (-20.8 to 1.9) | -4.5 (-8.8 to 0.1) |
| Age 70 and over | 14 | -2.9 (-14.3 to 8.7) | -2.7 (-14.1 to 8.7) | -4.8 (-10.5 to 0.0) |
| BMI under 25 | 17 | 0.2 (-9.4 to 10.1) | 0.5 (-8.7 to 10.3) | -7.4 (-11.5 to -3.1) |
| BMI 25-29.9 | 18 | -13.7 (-22.3 to -5.4) | -13.5 (-22.3 to -5.2) | -4.3 (-7.8 to -0.9) |
| BMI 30-34.9 | 12 | -5.9 (-14.9 to 6.7) | -6.2 (-15.1 to 6.2) | -2.2 (-8.2 to 4.6) |
| Normotensive (no HTN dx) | 37 | -5.6 (-12.4 to 1.5) | -5.4 (-12.4 to 1.5) | -4.3 (-7.0 to -1.6) |
| Hypertensive (HTN dx) | 12 | -10.5 (-19.1 to -2.0) | -10.5 (-19.1 to -2.0) | -7.2 (-14.7 to -0.5) |
| ASA 1-2 | 18 | -14.0 (-21.0 to -7.3) | -13.7 (-20.8 to -6.9) | -9.9 (-13.9 to -5.9) |
| ASA 3+ | 31 | -2.6 (-10.0 to 5.0) | -2.6 (-10.1 to 5.0) | -2.2 (-5.8 to 1.2) |
| No pre-op midazolam | 20 | -7.0 (-17.1 to 3.0) | -7.1 (-16.8 to 2.6) | -5.2 (-9.5 to -0.6) |
| With pre-op midazolam | 29 | -6.6 (-13.6 to 0.9) | -6.3 (-13.5 to 1.4) | -4.9 (-9.1 to -1.6) |
| Non-invasive NIBP | 49 | -6.8 (-12.6 to -1.3) | -6.7 (-12.6 to -1.0) | -5.1 (-8.3 to -2.4) |

Telemetry-aligned intubation sensitivity (shifted in 32/49 cases, median shift +60 s): MAP err all -8.4 (-14.2 to -2.5), stop-rule -8.3 (-14.0 to -2.5) mmHg (2-5 min -5.4 (-11.8 to 1.7); 5-10 min -13.6 (-20.1 to -6.6)).

Post-intubation EtCO2 (n=44): bias 2.7 (0.5 to 4.7) mmHg, MAE 6.2 (4.9 to 7.6) mmHg. Pre-intubation bag-mask ventilation recorded: 20/49 (40.8%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 8 | -8% (-19 to -4) | -10% (-12 to -3) | 6.9 (-2.5 to 18.6) | 6.9 (-2.5 to 18.6) |
| 2-5 min | 44 | -12% (-24 to 1) | -17% (-24 to -7) | -2.8 (-8.9 to 3.3) | -3.8 (-10.2 to 2.4) |
| 5-10 min | 39 | -10% (-22 to 0) | -21% (-28 to -17) | -13.2 (-19.9 to -6.2) | -16.8 (-23.5 to -9.6) |
| lowest in 10 min | 49 | -22% (-28 to -8) | -24% (-30 to -19) | - | - |
| post-intubation peak | 40 | -7% (-22 to 5) | -11% (-19 to -3) | -2.8 (-10.0 to 4.5) | - |

## Etomidate bolus induction (ASA 1-4) (n=48)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 48 | 3.2 (-0.6 to 7.4) | 3.5 (-0.4 to 7.5) | 2.9 (-0.2 to 5.9) |
| Pressor-free (<=11 min) | 33 | 5.0 (0.1 to 9.9) | 5.4 (0.5 to 10.2) | 2.7 (-0.6 to 6.1) |
| Pressor-treated (censored <= first pressor) | 15 | -0.9 (-7.7 to 5.4) | -0.6 (-7.6 to 6.0) | 3.4 (-1.1 to 8.3) |
| Age under 45 | 13 | 0.6 (-3.8 to 5.2) | 1.4 (-3.1 to 6.0) | 2.0 (-4.4 to 9.4) |
| Age 45-59 | 8 | 5.6 (-5.9 to 18.3) | 5.6 (-5.9 to 18.3) | 9.0 (5.4 to 13.3) |
| Age 60-69 | 10 | 4.3 (-4.6 to 13.0) | 4.3 (-4.6 to 13.0) | -0.5 (-7.0 to 6.4) |
| Age 70 and over | 17 | 3.4 (-3.6 to 9.8) | 3.7 (-3.4 to 10.1) | 2.8 (-0.3 to 5.4) |
| BMI under 25 | 23 | 1.7 (-4.2 to 8.0) | 2.3 (-4.1 to 8.6) | -1.3 (-4.1 to 1.4) |
| BMI 25-29.9 | 12 | 8.9 (3.2 to 15.0) | 8.9 (3.2 to 15.0) | 6.7 (0.3 to 13.3) |
| BMI 30-34.9 | 6 | -0.4 (-9.7 to 13.4) | 0.3 (-9.2 to 13.7) | 5.0 (-3.2 to 11.0) |
| BMI 35 and over | 7 | 1.1 (-8.7 to 12.6) | 1.1 (-8.7 to 12.6) | 8.8 (3.3 to 16.3) |
| Normotensive (no HTN dx) | 35 | 3.4 (-1.9 to 8.0) | 3.7 (-1.5 to 8.4) | 3.0 (-0.6 to 6.8) |
| Hypertensive (HTN dx) | 13 | 2.7 (-3.6 to 9.9) | 3.1 (-3.4 to 10.4) | 2.7 (-1.3 to 5.9) |
| ASA 1-2 | 5 | 4.2 (-2.0 to 11.2) | 4.9 (-0.4 to 11.2) | -5.6 (-12.8 to 2.0) |
| ASA 3+ | 43 | 3.1 (-1.0 to 7.9) | 3.4 (-0.8 to 8.2) | 3.9 (1.1 to 6.9) |
| No pre-op midazolam | 30 | 2.0 (-3.1 to 8.2) | 2.1 (-3.0 to 8.4) | 4.6 (1.1 to 8.1) |
| With pre-op midazolam | 18 | 5.2 (-0.8 to 11.6) | 5.8 (-0.3 to 12.1) | 0.1 (-4.3 to 4.2) |
| Invasive A-line | 19 | 0.3 (-5.2 to 5.9) | 1.2 (-4.5 to 6.8) | 2.5 (-1.9 to 6.9) |
| Non-invasive NIBP | 29 | 5.1 (-0.6 to 11.1) | 5.1 (-0.6 to 11.1) | 3.2 (-0.7 to 6.5) |

Telemetry-aligned intubation sensitivity (shifted in 34/48 cases, median shift +60 s): MAP err all 1.0 (-2.4 to 5.2), stop-rule 1.5 (-2.1 to 5.7) mmHg (2-5 min -3.2 (-8.0 to 2.0); 5-10 min 7.0 (-0.3 to 14.9)).

Post-intubation EtCO2 (n=35): bias 2.4 (0.2 to 4.5) mmHg, MAE 6.2 (5.0 to 7.6) mmHg. Pre-intubation bag-mask ventilation recorded: 20/48 (41.7%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 27 | 1% (-8 to 10) | -1% (-3 to 0) | -1.0 (-5.7 to 3.9) | -1.0 (-5.7 to 3.9) |
| 2-5 min | 39 | 7% (-2 to 19) | 4% (-2 to 23) | 1.9 (-2.4 to 6.9) | 1.9 (-2.9 to 7.3) |
| 5-10 min | 26 | 5% (-12 to 20) | 11% (1 to 15) | 6.3 (-0.6 to 13.7) | 6.9 (-1.0 to 14.2) |
| lowest in 10 min | 48 | -5% (-16 to 6) | -2% (-7 to 0) | - | - |
| post-intubation peak | 38 | 17% (3 to 29) | 25% (18 to 33) | 8.4 (3.2 to 14.4) | - |

## Exclusions during candidate screening

- intubation outside 0-10 min of induction: 350
- isoflurane, desflurane, or nitrous oxide exposure: 33
- ketamine or dexmedetomidine during induction: 499
- no inspired sevoflurane recorded: 42
- no pre-induction HR within 5 min: 32
- no pre-induction MAP within 15 min: 129
- vasoactive drug before +1 min: 940
- volatile exposure in TIVA candidate: 64

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
