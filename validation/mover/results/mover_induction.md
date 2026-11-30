# MOVER external validation: induction hemodynamics

Generated 2026-11-30. Frozen AnaSim parameters (no refitting on MOVER).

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

Screened unique-MRN GA encounters with Induction + Intubation: 13229 (eligible Sevoflurane pool: 9703). Evaluated: Sevoflurane random cohort 540 (447 pressor-free, 93 pressor-censored), Sevoflurane all pre-induction A-line 88, TIVA 48, Etomidate 48.

## Propofol + Sevoflurane induction (unbiased cohort, censored at first pressor) (n=540)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 540 | -7.8 (-9.3 to -6.3) | -7.2 (-8.5 to -5.7) | -3.2 (-4.2 to -2.2) |
| Pressor-free (<=11 min) | 447 | -9.6 (-10.9 to -8.2) | -8.9 (-10.3 to -7.5) | -4.1 (-5.2 to -3.0) |
| Pressor-treated (censored <= first pressor) | 93 | 0.8 (-3.4 to 4.4) | 1.0 (-3.3 to 4.8) | 1.4 (-0.8 to 3.4) |
| Age under 45 | 183 | -4.8 (-6.8 to -2.7) | -4.4 (-6.4 to -2.4) | -6.3 (-8.2 to -4.4) |
| Age 45-59 | 137 | -9.8 (-12.6 to -7.0) | -9.7 (-12.4 to -7.0) | -2.4 (-4.4 to -0.6) |
| Age 60-69 | 112 | -11.4 (-15.2 to -7.7) | -10.2 (-13.8 to -6.8) | -2.0 (-3.9 to 0.2) |
| Age 70 and over | 108 | -6.5 (-9.9 to -2.9) | -5.8 (-9.3 to -2.1) | -0.1 (-2.1 to 1.7) |
| BMI under 25 | 170 | -5.9 (-8.5 to -3.4) | -5.2 (-7.8 to -2.5) | -4.8 (-6.6 to -3.0) |
| BMI 25-29.9 | 195 | -8.6 (-11.0 to -5.8) | -7.7 (-10.2 to -4.9) | -2.8 (-4.4 to -1.1) |
| BMI 30-34.9 | 100 | -7.9 (-11.1 to -5.0) | -8.0 (-11.1 to -5.2) | -1.1 (-3.2 to 1.0) |
| BMI 35 and over | 75 | -9.8 (-13.3 to -6.2) | -9.5 (-13.2 to -6.1) | -3.1 (-6.2 to -0.6) |
| Normotensive (no HTN dx) | 436 | -8.0 (-9.8 to -6.7) | -7.5 (-9.2 to -6.1) | -3.6 (-4.8 to -2.7) |
| Hypertensive (HTN dx) | 104 | -6.7 (-10.2 to -3.4) | -6.2 (-9.8 to -2.7) | -1.3 (-3.3 to 0.8) |
| ASA 1-2 | 253 | -6.0 (-8.0 to -4.3) | -5.5 (-7.6 to -3.6) | -4.7 (-6.0 to -3.2) |
| ASA 3+ | 287 | -9.3 (-11.2 to -7.4) | -8.7 (-10.7 to -6.7) | -1.8 (-3.1 to -0.5) |
| No pre-op midazolam | 141 | -6.0 (-8.9 to -2.8) | -5.6 (-8.7 to -2.1) | -0.6 (-2.5 to 1.2) |
| With pre-op midazolam | 399 | -8.4 (-10.0 to -6.9) | -7.8 (-9.5 to -6.2) | -4.1 (-5.3 to -2.9) |
| Invasive A-line | 5 | -4.8 (-18.8 to 7.9) | -6.2 (-19.3 to 6.8) | -4.9 (-12.8 to 2.6) |
| Non-invasive NIBP | 535 | -7.8 (-9.3 to -6.4) | -7.2 (-8.7 to -5.9) | -3.1 (-4.1 to -2.2) |

Telemetry-aligned intubation sensitivity (shifted in 392/540 cases, median shift +60 s): MAP err all -8.0 (-9.5 to -6.6), stop-rule -7.5 (-8.9 to -6.0) mmHg (2-5 min -5.7 (-7.7 to -3.7); 5-10 min -12.3 (-14.4 to -10.2)).

Post-intubation EtCO2 (n=476): bias 2.4 (1.8 to 3.0) mmHg, MAE 5.7 (5.3 to 6.1) mmHg. Pre-intubation bag-mask ventilation recorded: 284/540 (52.6%).
Same-case induction EtSevo (5-10 min, n=409): bias -0.16 (-0.19 to -0.13) % atm, MAE 0.35 (0.33 to 0.38) % atm.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 148 | -2% (-8 to 3) | -9% (-12 to -6) | -4.0 (-6.6 to -1.8) | -4.0 (-6.6 to -1.8) |
| 2-5 min | 445 | -7% (-18 to 3) | -13% (-18 to -5) | -5.0 (-6.9 to -3.1) | -4.9 (-6.8 to -3.0) |
| 5-10 min | 356 | -6% (-17 to 5) | -19% (-26 to -14) | -13.5 (-15.5 to -11.5) | -13.9 (-16.1 to -11.8) |
| lowest in 10 min | 540 | -14% (-24 to -4) | -20% (-26 to -13) | - | - |
| post-intubation peak | 467 | -3% (-17 to 13) | -9% (-16 to 2) | -6.5 (-8.7 to -4.3) | - |

## Propofol + Sevoflurane induction (all eligible pre-induction A-line cases) (n=88)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 88 | -4.9 (-7.9 to -1.7) | -4.1 (-7.1 to -0.7) | 1.0 (-0.7 to 2.9) |
| Pressor-free (<=11 min) | 52 | -6.0 (-9.9 to -2.3) | -5.4 (-9.2 to -2.0) | -2.0 (-4.7 to 0.4) |
| Pressor-treated (censored <= first pressor) | 36 | -3.3 (-8.5 to 1.4) | -2.1 (-7.4 to 2.5) | 5.5 (3.2 to 7.7) |
| Age under 45 | 15 | -2.7 (-9.9 to 3.8) | -3.0 (-10.2 to 3.6) | -1.8 (-6.7 to 3.8) |
| Age 45-59 | 23 | -4.5 (-9.7 to 0.6) | -4.3 (-9.6 to 0.8) | 1.1 (-3.3 to 5.3) |
| Age 60-69 | 27 | -6.4 (-12.4 to -0.8) | -4.1 (-9.4 to 1.6) | 1.3 (-1.6 to 4.1) |
| Age 70 and over | 23 | -5.1 (-12.3 to 1.9) | -4.5 (-11.7 to 2.4) | 2.5 (-0.3 to 5.5) |
| BMI under 25 | 28 | -1.9 (-6.7 to 2.8) | -2.4 (-7.2 to 2.0) | 0.6 (-3.3 to 4.9) |
| BMI 25-29.9 | 26 | -2.7 (-7.3 to 1.9) | -1.4 (-5.8 to 3.0) | 2.9 (0.0 to 5.7) |
| BMI 30-34.9 | 19 | -13.8 (-21.5 to -4.5) | -10.6 (-19.0 to -0.7) | -2.2 (-4.8 to 0.5) |
| BMI 35 and over | 15 | -3.2 (-9.3 to 2.7) | -3.4 (-9.6 to 2.3) | 2.5 (-2.5 to 6.0) |
| Normotensive (no HTN dx) | 57 | -5.6 (-10.2 to -1.7) | -4.2 (-8.4 to 0.2) | 1.4 (-0.8 to 3.6) |
| Hypertensive (HTN dx) | 31 | -3.7 (-7.5 to 0.4) | -3.9 (-7.7 to 0.1) | 0.3 (-3.3 to 3.8) |
| ASA 1-2 | 10 | -5.5 (-10.7 to 0.0) | -4.9 (-9.9 to 0.4) | -4.3 (-8.3 to -0.2) |
| ASA 3+ | 78 | -4.8 (-8.1 to -1.4) | -4.0 (-7.1 to -0.2) | 1.7 (-0.2 to 3.7) |
| No pre-op midazolam | 34 | -1.0 (-6.1 to 3.3) | -0.8 (-5.9 to 3.3) | 1.0 (-1.7 to 3.9) |
| With pre-op midazolam | 54 | -7.4 (-11.1 to -3.4) | -6.1 (-9.7 to -2.2) | 1.0 (-1.5 to 3.3) |
| Invasive A-line | 88 | -4.9 (-7.9 to -1.7) | -4.1 (-7.1 to -0.7) | 1.0 (-0.7 to 2.9) |

Telemetry-aligned intubation sensitivity (shifted in 63/88 cases, median shift +60 s): MAP err all -6.1 (-8.9 to -3.0), stop-rule -5.4 (-8.3 to -2.3) mmHg (2-5 min -5.9 (-9.3 to -2.3); 5-10 min -5.1 (-9.4 to -0.3)).

Post-intubation EtCO2 (n=62): bias 3.7 (2.4 to 5.2) mmHg, MAE 5.5 (4.6 to 6.6) mmHg. Pre-intubation bag-mask ventilation recorded: 47/88 (53.4%).
Same-case induction EtSevo (5-10 min, n=57): bias -0.15 (-0.20 to -0.11) % atm, MAE 0.28 (0.24 to 0.33) % atm.

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 86 | 0% (-4 to 5) | -9% (-12 to -5) | -7.4 (-10.5 to -4.3) | -7.4 (-10.5 to -4.3) |
| 2-5 min | 84 | -4% (-17 to 0) | -10% (-16 to -5) | -3.7 (-7.1 to 0.3) | -3.4 (-7.9 to 1.5) |
| 5-10 min | 57 | -5% (-21 to 3) | -15% (-19 to -10) | -5.4 (-10.0 to -0.2) | -7.3 (-15.1 to 0.6) |
| lowest in 10 min | 88 | -13% (-28 to -2) | -19% (-24 to -13) | - | - |
| post-intubation peak | 74 | 0% (-5 to 6) | 6% (-0 to 14) | 2.9 (-1.6 to 7.0) | - |

## TIVA (Propofol + Remifentanil infusion) induction (n=48)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 48 | -11.2 (-17.0 to -5.0) | -10.7 (-16.6 to -4.4) | -3.4 (-6.3 to -0.3) |
| Pressor-free (<=11 min) | 34 | -16.0 (-22.4 to -9.8) | -15.7 (-22.3 to -9.5) | -4.7 (-8.6 to -0.5) |
| Pressor-treated (censored <= first pressor) | 14 | 0.5 (-10.0 to 11.2) | 1.6 (-9.0 to 12.6) | -0.3 (-4.1 to 3.6) |
| Age under 45 | 11 | -2.0 (-11.9 to 7.7) | -1.9 (-12.0 to 7.5) | -3.7 (-13.7 to 5.7) |
| Age 45-59 | 10 | -21.4 (-30.9 to -12.5) | -19.9 (-30.3 to -10.3) | -2.8 (-7.3 to 1.9) |
| Age 60-69 | 14 | -12.7 (-25.7 to -1.2) | -12.7 (-25.7 to -1.2) | -3.2 (-8.1 to 1.8) |
| Age 70 and over | 13 | -9.4 (-19.8 to 2.7) | -9.0 (-19.8 to 3.6) | -3.7 (-9.2 to 1.8) |
| BMI under 25 | 16 | -5.4 (-15.3 to 4.6) | -4.2 (-13.8 to 6.2) | -5.8 (-10.9 to -1.5) |
| BMI 25-29.9 | 18 | -17.6 (-25.7 to -10.3) | -17.3 (-25.6 to -10.0) | -2.9 (-6.4 to 0.5) |
| BMI 30-34.9 | 12 | -9.1 (-20.2 to 5.1) | -9.2 (-20.4 to 5.0) | -0.4 (-6.3 to 6.1) |
| Normotensive (no HTN dx) | 36 | -10.1 (-16.9 to -3.0) | -9.5 (-16.5 to -2.3) | -2.5 (-5.8 to 1.1) |
| Hypertensive (HTN dx) | 12 | -14.2 (-22.7 to -5.2) | -14.2 (-22.7 to -5.2) | -6.1 (-13.6 to 1.0) |
| ASA 1-2 | 18 | -16.8 (-24.9 to -9.0) | -15.8 (-24.1 to -7.4) | -8.0 (-11.8 to -3.8) |
| ASA 3+ | 30 | -7.8 (-15.3 to 0.2) | -7.7 (-15.3 to 0.5) | -0.6 (-4.5 to 3.0) |
| No pre-op midazolam | 19 | -8.7 (-18.6 to 0.6) | -8.3 (-18.2 to 1.2) | -3.5 (-8.2 to 0.9) |
| With pre-op midazolam | 29 | -12.8 (-20.2 to -4.6) | -12.3 (-19.7 to -3.8) | -3.3 (-8.0 to 0.3) |
| Non-invasive NIBP | 48 | -11.2 (-17.0 to -5.0) | -10.7 (-16.6 to -4.4) | -3.4 (-6.3 to -0.3) |

Telemetry-aligned intubation sensitivity (shifted in 32/48 cases, median shift +60 s): MAP err all -11.3 (-17.0 to -5.1), stop-rule -10.8 (-16.6 to -4.4) mmHg (2-5 min -7.2 (-13.7 to 0.0); 5-10 min -17.1 (-24.4 to -10.2)).

Post-intubation EtCO2 (n=43): bias 2.2 (0.1 to 4.5) mmHg, MAE 6.1 (4.9 to 7.7) mmHg. Pre-intubation bag-mask ventilation recorded: 18/48 (37.5%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 7 | -8% (-10 to -3) | -9% (-11 to -4) | 4.0 (-5.2 to 15.8) | 4.0 (-5.2 to 15.8) |
| 2-5 min | 43 | -10% (-23 to 2) | -18% (-23 to -13) | -5.9 (-12.2 to 0.9) | -5.9 (-12.2 to 0.9) |
| 5-10 min | 39 | -10% (-22 to 0) | -27% (-34 to -20) | -18.1 (-24.7 to -11.4) | -21.6 (-28.6 to -14.7) |
| lowest in 10 min | 48 | -20% (-27 to -7) | -28% (-34 to -21) | - | - |
| post-intubation peak | 39 | -7% (-22 to 6) | -15% (-22 to -8) | -8.1 (-16.0 to -0.6) | - |

## Etomidate bolus induction (ASA 1-4) (n=48)

| Subgroup | n | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) | HR err (bpm) |
|---|---:|---|---|---|
| All | 48 | -0.3 (-3.9 to 3.5) | 0.2 (-3.4 to 4.1) | -2.3 (-5.3 to 0.7) |
| Pressor-free (<=11 min) | 33 | -0.7 (-5.5 to 3.8) | -0.2 (-4.8 to 4.4) | -3.8 (-7.0 to -0.5) |
| Pressor-treated (censored <= first pressor) | 15 | 0.6 (-6.4 to 7.5) | 0.9 (-6.3 to 7.9) | 1.0 (-3.5 to 5.8) |
| Age under 45 | 13 | -3.1 (-8.8 to 3.3) | -1.5 (-7.6 to 5.1) | -4.6 (-11.0 to 2.3) |
| Age 45-59 | 8 | -0.6 (-11.2 to 10.8) | -1.0 (-11.4 to 10.2) | 2.1 (-1.8 to 6.4) |
| Age 60-69 | 10 | -1.1 (-9.2 to 6.4) | -1.1 (-9.2 to 6.4) | -5.8 (-11.8 to 1.1) |
| Age 70 and over | 17 | 2.4 (-4.2 to 8.5) | 2.7 (-4.2 to 8.9) | -0.6 (-3.6 to 2.3) |
| BMI under 25 | 23 | -1.1 (-6.8 to 4.9) | -0.5 (-6.5 to 5.9) | -5.4 (-8.3 to -2.3) |
| BMI 25-29.9 | 12 | 4.6 (-2.3 to 11.3) | 4.4 (-2.7 to 10.9) | 0.2 (-6.4 to 6.7) |
| BMI 30-34.9 | 6 | -6.2 (-14.0 to 4.5) | -4.3 (-12.3 to 5.9) | -0.7 (-10.3 to 7.0) |
| BMI 35 and over | 7 | -1.2 (-11.9 to 9.7) | -1.2 (-11.9 to 9.7) | 2.0 (-3.6 to 9.6) |
| Normotensive (no HTN dx) | 35 | -1.5 (-6.4 to 2.8) | -1.0 (-5.9 to 3.4) | -2.6 (-6.3 to 1.0) |
| Hypertensive (HTN dx) | 13 | 2.9 (-3.6 to 10.3) | 3.2 (-3.5 to 11.1) | -1.5 (-5.5 to 1.9) |
| ASA 1-2 | 5 | -3.1 (-9.4 to 3.9) | -0.9 (-4.7 to 4.4) | -13.5 (-20.5 to -5.9) |
| ASA 3+ | 43 | 0.0 (-3.7 to 4.5) | 0.3 (-3.5 to 4.9) | -1.0 (-3.8 to 2.0) |
| No pre-op midazolam | 30 | -1.2 (-6.0 to 4.3) | -1.0 (-6.0 to 4.6) | 0.2 (-3.4 to 3.7) |
| With pre-op midazolam | 18 | 1.1 (-5.4 to 7.9) | 2.1 (-4.3 to 9.1) | -6.5 (-10.7 to -2.4) |
| Invasive A-line | 20 | -1.5 (-7.8 to 4.8) | -0.3 (-7.1 to 5.7) | -1.3 (-5.8 to 2.7) |
| Non-invasive NIBP | 28 | 0.5 (-4.3 to 6.9) | 0.5 (-4.3 to 6.9) | -3.0 (-7.0 to 0.7) |

Telemetry-aligned intubation sensitivity (shifted in 34/48 cases, median shift +60 s): MAP err all -1.9 (-5.2 to 2.1), stop-rule -1.4 (-4.8 to 2.7) mmHg (2-5 min -3.5 (-8.8 to 2.1); 5-10 min -2.0 (-8.9 to 5.8)).

Post-intubation EtCO2 (n=35): bias 1.8 (-0.4 to 4.0) mmHg, MAE 6.2 (5.0 to 7.5) mmHg. Pre-intubation bag-mask ventilation recorded: 20/48 (41.7%).

Time-course change in MAP from pre-induction (median, IQR) and window MAP error (model minus recorded):

| Window | n | Recorded dMAP (%) | Model dMAP (%) | MAP err, all (mmHg) | MAP err, stop-rule (mmHg) |
|---|---:|---|---|---|---|
| 1-2 min | 27 | 1% (-7 to 10) | 1% (-0 to 2) | 0.3 (-4.1 to 4.5) | 0.3 (-4.1 to 4.5) |
| 2-5 min | 39 | 7% (-2 to 19) | 8% (2 to 20) | 1.2 (-3.3 to 6.6) | 0.8 (-4.9 to 6.5) |
| 5-10 min | 26 | 5% (-10 to 20) | -0% (-8 to 3) | -4.4 (-10.4 to 2.5) | -4.3 (-11.6 to 2.8) |
| lowest in 10 min | 48 | -4% (-16 to 6) | -2% (-12 to 2) | - | - |
| post-intubation peak | 38 | 17% (3 to 29) | 17% (6 to 29) | 2.9 (-3.2 to 9.8) | - |

## Exclusions during candidate screening

- intubation outside 0-10 min of induction: 350
- isoflurane, desflurane, or nitrous oxide exposure: 35
- ketamine or dexmedetomidine during induction: 499
- no inspired sevoflurane recorded: 43
- no pre-induction HR within 5 min: 31
- no pre-induction MAP within 15 min: 174
- vasoactive drug before +1 min: 940
- volatile exposure in TIVA candidate: 64

Source: [Samad et al., JAMIA Open, 2023](https://pubmed.ncbi.nlm.nih.gov/37860605/) (MOVER EPIC dataset, UCI Health, 2017-2022, DOI 10.1093/jamiaopen/ooad084).
