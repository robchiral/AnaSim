# MOVER external validation: induction hemodynamics

Generated 2026-12-07. Frozen AnaSim parameters (no refitting on MOVER).

## Methods

Replays unique-patient adult General Anesthesia encounters (age 18-85, weight 50-200 kg,
height 150-200 cm, BMI 18-60 kg/m², no CPB, OLV, LMA, ketamine, dexmedetomidine, isoflurane,
desflurane, or N₂O) using exact MAR bolus/infusion timestamps (including pre-op midazolam),
recorded `Induction` and `Intubation` events, causal zero-order held 1-minute `SEV In`,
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
| All | 540 | -5.8 (-7.2 to -4.5) | -5.4 (-6.8 to -4.1) | -6.0 (-7.0 to -4.9) |
| Pressor-free (<=11 min) | 446 | -7.5 (-8.7 to -6.2) | -7.0 (-8.3 to -5.7) | -6.9 (-7.8 to -5.8) |
| Pressor-treated (censored <= first pressor) | 94 | 2.1 (-1.7 to 5.8) | 2.1 (-1.7 to 5.7) | -1.6 (-3.8 to 0.6) |
| Age under 45 | 182 | -2.8 (-4.9 to -0.7) | -2.5 (-4.6 to -0.3) | -9.1 (-10.8 to -7.3) |
| Age 45-59 | 139 | -7.0 (-9.8 to -4.5) | -7.0 (-9.8 to -4.6) | -5.4 (-7.1 to -3.6) |
| Age 60-69 | 111 | -8.8 (-12.1 to -5.6) | -7.9 (-11.3 to -4.6) | -4.9 (-7.2 to -2.5) |
| Age 70 and over | 108 | -6.5 (-9.7 to -3.0) | -6.0 (-9.4 to -2.3) | -2.7 (-4.6 to -0.9) |
| BMI under 25 | 169 | -3.6 (-6.0 to -1.0) | -3.1 (-5.6 to -0.6) | -7.4 (-9.1 to -5.7) |
| BMI 25-29.9 | 196 | -6.6 (-8.9 to -4.2) | -5.9 (-8.4 to -3.5) | -5.8 (-7.4 to -4.2) |
| BMI 30-34.9 | 101 | -6.8 (-9.9 to -3.9) | -6.9 (-10.0 to -4.1) | -4.3 (-6.6 to -2.3) |
| BMI 35 and over | 74 | -7.7 (-10.7 to -4.6) | -7.5 (-10.6 to -4.5) | -5.6 (-8.1 to -2.7) |
| Normotensive (no HTN dx) | 435 | -5.7 (-7.2 to -4.2) | -5.3 (-6.8 to -3.7) | -6.3 (-7.4 to -5.3) |
| Hypertensive (HTN dx) | 105 | -6.4 (-9.6 to -3.5) | -6.1 (-9.3 to -2.9) | -4.5 (-6.6 to -2.2) |
| ASA 1-2 | 254 | -3.9 (-5.7 to -2.3) | -3.6 (-5.4 to -1.9) | -7.5 (-8.9 to -6.1) |
| ASA 3+ | 286 | -7.5 (-9.3 to -5.7) | -7.1 (-9.0 to -5.2) | -4.6 (-6.2 to -3.3) |
| No pre-op midazolam | 141 | -6.4 (-9.1 to -3.3) | -6.1 (-9.0 to -2.9) | -3.3 (-5.1 to -1.4) |
| With pre-op midazolam | 399 | -5.6 (-7.3 to -4.2) | -5.2 (-6.9 to -3.7) | -6.9 (-8.2 to -5.8) |
| Invasive A-line | 3 | -8.1 (-35.4 to 12.4) | -11.0 (-35.4 to 12.4) | -8.3 (-16.5 to 1.7) |
| Non-invasive NIBP | 537 | -5.8 (-7.1 to -4.6) | -5.4 (-6.8 to -4.1) | -6.0 (-6.9 to -5.0) |

Telemetry-aligned intubation sensitivity (shifted in 392/540 cases, median shift +60 s): MAP err all -7.1 (-8.4 to -5.7), stop-rule -6.7 (-8.1 to -5.3) mmHg (2-5 min -7.3 (-9.1 to -5.5); 5-10 min -7.9 (-10.1 to -6.0)).

Post-intubation EtCO2 (n=476): bias 2.8 (2.2 to 3.3) mmHg, MAE 5.7 (5.3 to 6.1) mmHg. Pre-intubation bag-mask ventilation recorded: 285/540 (52.8%).
Same-case induction EtSevo (5-10 min, n=410): bias -0.15 (-0.18 to -0.12) % atm, MAE 0.35 (0.32 to 0.38) % atm.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 146 | -2% (-8 to 3) | -10% (-13 to -7) | -4.6 (-6.9 to -2.3) | -4.6 (-6.9 to -2.3) |
| 2-5 min | 445 | -7% (-19 to 3) | -14% (-20 to -3) | -5.8 (-7.7 to -4.1) | -5.7 (-7.4 to -4.0) |
| 5-10 min | 356 | -7% (-18 to 5) | -13% (-19 to -7) | -7.4 (-9.4 to -5.5) | -7.7 (-9.9 to -5.6) |
| lowest in 10 min | 540 | -14% (-24 to -4) | -18% (-23 to -11) | - | - |
| post-intubation peak | 467 | -3% (-17 to 13) | -5% (-15 to 3) | -5.5 (-7.7 to -3.3) | - |

## Propofol + Sevoflurane induction (all eligible pre-induction A-line cases) (n=59)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 59 | -4.6 (-8.8 to -1.3) | -4.0 (-7.4 to -0.8) | -0.5 (-2.9 to 1.9) |
| Pressor-free (<=11 min) | 33 | -4.9 (-10.2 to 0.3) | -4.3 (-9.7 to 0.5) | -2.6 (-6.6 to 0.7) |
| Pressor-treated (censored <= first pressor) | 26 | -4.3 (-9.4 to 0.5) | -3.6 (-7.8 to 0.6) | 2.3 (-1.0 to 5.6) |
| Age under 45 | 12 | -3.3 (-13.7 to 5.4) | -4.2 (-14.2 to 4.6) | -2.7 (-8.3 to 2.8) |
| Age 45-59 | 15 | -3.4 (-9.5 to 2.6) | -4.2 (-10.2 to 1.9) | -1.1 (-7.8 to 5.1) |
| Age 60-69 | 16 | -9.7 (-18.3 to -2.1) | -4.9 (-11.9 to 1.1) | 0.9 (-3.3 to 4.9) |
| Age 70 and over | 16 | -1.7 (-8.4 to 3.8) | -2.8 (-8.7 to 2.7) | 0.6 (-2.2 to 3.7) |
| BMI under 25 | 20 | -0.8 (-6.0 to 4.4) | -2.6 (-7.6 to 2.1) | -0.6 (-7.3 to 4.6) |
| BMI 25-29.9 | 18 | -5.2 (-11.6 to 1.5) | -2.4 (-7.6 to 3.0) | 2.1 (-1.5 to 5.7) |
| BMI 30-34.9 | 11 | -14.9 (-25.8 to -4.1) | -11.0 (-23.1 to 0.3) | -4.3 (-7.7 to -0.7) |
| BMI 35 and over | 10 | -0.2 (-7.4 to 6.6) | -2.0 (-8.4 to 4.0) | -0.5 (-7.1 to 4.8) |
| Normotensive (no HTN dx) | 36 | -4.4 (-9.9 to 0.7) | -3.1 (-7.9 to 0.9) | 0.5 (-2.7 to 3.6) |
| Hypertensive (HTN dx) | 23 | -5.0 (-10.1 to -0.5) | -5.4 (-10.0 to -0.8) | -1.9 (-6.1 to 1.7) |
| ASA 1-2 | 4 | 1.2 (-12.7 to 15.1) | -1.5 (-12.7 to 13.5) | -3.3 (-6.8 to -0.3) |
| ASA 3+ | 55 | -5.1 (-8.9 to -1.6) | -4.2 (-7.6 to -0.7) | -0.2 (-2.8 to 2.0) |
| No pre-op midazolam | 21 | 1.7 (-3.2 to 6.1) | 0.2 (-4.3 to 4.6) | 0.1 (-4.0 to 3.7) |
| With pre-op midazolam | 38 | -8.1 (-13.3 to -3.0) | -6.3 (-11.2 to -1.6) | -0.8 (-4.2 to 2.1) |
| Invasive A-line | 59 | -4.6 (-8.8 to -1.3) | -4.0 (-7.4 to -0.8) | -0.5 (-2.9 to 1.9) |

Telemetry-aligned intubation sensitivity (shifted in 40/59 cases, median shift +60 s): MAP err all -7.3 (-11.3 to -4.1), stop-rule -6.5 (-10.0 to -3.4) mmHg (2-5 min -9.0 (-13.9 to -4.8); 5-10 min -3.0 (-10.2 to 3.6)).

Post-intubation EtCO2 (n=39): bias 4.4 (2.6 to 5.9) mmHg, MAE 5.7 (4.6 to 6.9) mmHg. Pre-intubation bag-mask ventilation recorded: 31/59 (52.5%).
Same-case induction EtSevo (5-10 min, n=35): bias -0.16 (-0.23 to -0.10) % atm, MAE 0.28 (0.21 to 0.36) % atm.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 55 | 0% (-6 to 6) | -11% (-14 to -7) | -9.6 (-13.5 to -6.0) | -9.6 (-13.5 to -6.0) |
| 2-5 min | 55 | -10% (-20 to -0) | -15% (-21 to -7) | -5.0 (-10.2 to -0.1) | -3.8 (-8.1 to 0.6) |
| 5-10 min | 35 | -12% (-22 to 2) | -13% (-18 to -6) | -0.8 (-8.1 to 6.3) | -3.3 (-10.5 to 4.7) |
| lowest in 10 min | 59 | -22% (-30 to -10) | -21% (-26 to -14) | - | - |
| post-intubation peak | 47 | 1% (-10 to 9) | 2% (-6 to 8) | -0.5 (-7.0 to 5.7) | - |

## TIVA (Propofol + Remifentanil infusion) induction (n=49)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 49 | -9.9 (-15.4 to -4.1) | -9.6 (-15.2 to -3.7) | -6.0 (-9.2 to -3.2) |
| Pressor-free (<=11 min) | 34 | -15.3 (-21.7 to -8.9) | -15.2 (-21.6 to -8.8) | -6.9 (-10.7 to -2.8) |
| Pressor-treated (censored <= first pressor) | 15 | 2.4 (-7.6 to 13.0) | 2.9 (-7.1 to 13.7) | -3.8 (-7.3 to -0.2) |
| Age under 45 | 11 | -2.9 (-13.2 to 6.6) | -2.8 (-13.0 to 6.7) | -7.2 (-16.6 to 1.3) |
| Age 45-59 | 10 | -20.4 (-29.5 to -12.5) | -19.6 (-29.2 to -11.2) | -5.1 (-9.5 to -0.4) |
| Age 60-69 | 14 | -11.2 (-23.8 to -0.4) | -11.2 (-23.8 to -0.4) | -5.4 (-9.9 to -0.7) |
| Age 70 and over | 14 | -6.4 (-18.7 to 5.6) | -6.2 (-18.6 to 5.9) | -6.2 (-11.7 to -1.4) |
| BMI under 25 | 17 | -2.7 (-12.5 to 7.5) | -2.2 (-12.1 to 8.2) | -8.4 (-12.5 to -4.0) |
| BMI 25-29.9 | 18 | -16.8 (-24.9 to -9.0) | -16.5 (-24.9 to -8.6) | -5.3 (-8.6 to -1.9) |
| BMI 30-34.9 | 12 | -9.4 (-19.4 to 4.0) | -9.5 (-19.5 to 4.0) | -3.1 (-9.0 to 3.6) |
| Normotensive (no HTN dx) | 37 | -8.5 (-15.5 to -1.3) | -8.2 (-15.1 to -0.8) | -5.2 (-7.8 to -2.4) |
| Hypertensive (HTN dx) | 12 | -14.0 (-23.5 to -4.8) | -14.0 (-23.5 to -4.8) | -8.3 (-15.9 to -1.6) |
| ASA 1-2 | 18 | -17.2 (-24.9 to -9.7) | -16.6 (-24.3 to -8.8) | -10.8 (-14.8 to -6.6) |
| ASA 3+ | 31 | -5.6 (-12.5 to 2.3) | -5.6 (-12.9 to 2.4) | -3.1 (-6.5 to 0.2) |
| No pre-op midazolam | 20 | -7.7 (-17.7 to 2.5) | -7.7 (-17.5 to 2.4) | -5.7 (-10.0 to -1.2) |
| With pre-op midazolam | 29 | -11.4 (-18.7 to -3.5) | -10.9 (-18.4 to -2.7) | -6.2 (-10.4 to -2.9) |
| Non-invasive NIBP | 49 | -9.9 (-15.4 to -4.1) | -9.6 (-15.2 to -3.7) | -6.0 (-9.2 to -3.2) |

Telemetry-aligned intubation sensitivity (shifted in 32/49 cases, median shift +60 s): MAP err all -11.2 (-16.7 to -5.0), stop-rule -10.8 (-16.4 to -4.8) mmHg (2-5 min -7.6 (-14.1 to -0.8); 5-10 min -17.3 (-24.2 to -10.5)).

Post-intubation EtCO2 (n=44): bias 2.5 (0.2 to 4.5) mmHg, MAE 6.1 (4.8 to 7.5) mmHg. Pre-intubation bag-mask ventilation recorded: 19/49 (38.8%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 8 | -8% (-19 to -4) | -11% (-12 to -5) | 6.5 (-3.0 to 18.3) | 6.5 (-3.0 to 18.3) |
| 2-5 min | 44 | -12% (-24 to 1) | -20% (-25 to -11) | -5.8 (-11.4 to 0.3) | -6.8 (-13.2 to -0.6) |
| 5-10 min | 39 | -10% (-22 to 0) | -25% (-31 to -19) | -16.5 (-23.2 to -9.6) | -19.9 (-26.7 to -12.5) |
| lowest in 10 min | 49 | -22% (-28 to -8) | -26% (-32 to -21) | - | - |
| post-intubation peak | 40 | -7% (-22 to 5) | -14% (-22 to -7) | -7.1 (-14.7 to 0.3) | - |

## Etomidate bolus induction (ASA 1-4) (n=48)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 48 | 1.0 (-2.5 to 5.1) | 1.5 (-2.2 to 5.4) | 1.8 (-1.5 to 4.9) |
| Pressor-free (<=11 min) | 33 | 2.5 (-2.2 to 7.3) | 3.0 (-1.7 to 7.8) | 1.4 (-2.1 to 4.9) |
| Pressor-treated (censored <= first pressor) | 15 | -2.2 (-8.8 to 3.9) | -1.9 (-8.7 to 4.5) | 2.8 (-1.9 to 7.7) |
| Age under 45 | 13 | -0.9 (-5.0 to 3.6) | 0.3 (-4.2 to 5.0) | 0.9 (-5.8 to 8.4) |
| Age 45-59 | 8 | 3.9 (-7.9 to 16.9) | 3.9 (-7.9 to 16.9) | 7.8 (4.3 to 12.0) |
| Age 60-69 | 10 | 1.4 (-7.0 to 9.5) | 1.4 (-7.0 to 9.5) | -1.5 (-8.1 to 5.4) |
| Age 70 and over | 17 | 1.0 (-5.8 to 7.0) | 1.2 (-5.6 to 7.4) | 1.7 (-1.5 to 4.7) |
| BMI under 25 | 23 | -0.8 (-6.8 to 5.0) | -0.1 (-6.2 to 5.9) | -2.5 (-5.3 to 0.4) |
| BMI 25-29.9 | 12 | 7.5 (1.6 to 13.4) | 7.5 (1.6 to 13.4) | 5.4 (-0.9 to 11.9) |
| BMI 30-34.9 | 6 | -2.6 (-10.6 to 9.2) | -1.8 (-10.1 to 9.8) | 4.1 (-4.4 to 10.3) |
| BMI 35 and over | 7 | -0.7 (-10.2 to 10.3) | -0.7 (-10.2 to 10.3) | 8.2 (2.4 to 16.0) |
| Normotensive (no HTN dx) | 35 | 1.0 (-4.1 to 5.6) | 1.5 (-3.6 to 6.1) | 1.8 (-1.8 to 5.7) |
| Hypertensive (HTN dx) | 13 | 1.1 (-5.0 to 8.2) | 1.5 (-4.8 to 8.7) | 1.9 (-2.3 to 5.3) |
| ASA 1-2 | 5 | 0.6 (-5.1 to 8.0) | 1.6 (-3.3 to 8.2) | -7.2 (-14.7 to 0.9) |
| ASA 3+ | 43 | 1.1 (-2.8 to 5.6) | 1.5 (-2.6 to 6.2) | 2.9 (0.0 to 5.8) |
| No pre-op midazolam | 30 | -0.1 (-5.1 to 6.0) | 0.0 (-5.0 to 6.2) | 3.7 (0.2 to 7.4) |
| With pre-op midazolam | 18 | 3.0 (-2.9 to 9.0) | 3.9 (-2.0 to 10.0) | -1.3 (-6.0 to 3.1) |
| Invasive A-line | 19 | -1.4 (-6.9 to 3.9) | -0.3 (-6.1 to 5.6) | 1.5 (-3.2 to 6.2) |
| Non-invasive NIBP | 29 | 2.7 (-3.0 to 8.5) | 2.7 (-3.0 to 8.5) | 2.1 (-1.7 to 5.5) |

Telemetry-aligned intubation sensitivity (shifted in 34/48 cases, median shift +60 s): MAP err all -0.9 (-4.3 to 3.1), stop-rule -0.4 (-3.8 to 3.7) mmHg (2-5 min -4.9 (-9.6 to -0.1); 5-10 min 3.8 (-3.4 to 11.5)).

Post-intubation EtCO2 (n=35): bias 2.3 (0.2 to 4.5) mmHg, MAE 6.2 (5.0 to 7.5) mmHg. Pre-intubation bag-mask ventilation recorded: 20/48 (41.7%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 27 | 1% (-8 to 10) | -2% (-4 to 0) | -1.3 (-6.2 to 3.7) | -1.3 (-6.2 to 3.7) |
| 2-5 min | 39 | 7% (-2 to 19) | 3% (-3 to 18) | -0.8 (-5.1 to 3.9) | -0.8 (-5.4 to 4.3) |
| 5-10 min | 26 | 5% (-12 to 20) | 7% (-4 to 12) | 3.2 (-3.3 to 10.5) | 3.7 (-4.1 to 10.9) |
| lowest in 10 min | 48 | -5% (-16 to 6) | -3% (-8 to -1) | - | - |
| post-intubation peak | 38 | 17% (3 to 29) | 18% (12 to 28) | 3.9 (-1.5 to 9.9) | - |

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
