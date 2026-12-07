# Head-to-head prospective clinical trials, NMB, and performance benchmark

Generated 2026-12-07.

## 1. Controlled prospective propofol, remifentanil, and TIVA induction trials

Compares calibrated AnaSim, uncalibrated AnaSim (Su 2023), PAS 2.0 (Su), PAS 2.0 (VitalDB),
and AReS (as shipped and baseline/dt-corrected) on primary-literature propofol-only trials
(directly testing whether VitalDB tuning preserves unstimulated propofol hypotension),
remifentanil-only hemodynamic stability, and propofol-remifentanil TIVA induction trials.

| Trial | Endpoint | Observed | AnaSim (default) | AnaSim (Su 2023) | PAS (Su) | PAS (VitalDB) | AReS (shipped) | AReS (corrected) |
|---|---|---|---|---|---|---|---|---|
| Claeys 1988 (propofol-only 2 mg/kg + 6 mg/kg/h, age 62) | MAP at 30 min (mmHg) | 63.0 mmHg (-29.5%) | 72.5 mmHg | 67.5 mmHg | 64.0 mmHg | 70.3 mmHg | 70.6 mmHg | 68.1 mmHg |
| Morley 2010 (propofol-only 40->8 mg/kg/h, age 38) | Nadir MAP fall (%), 0-15 min | -25.6% (SD 7.3) | -21.2% | -22.1% | -23.1% | -12.1% | -21.9% | -18.9% |
| Fairfield 1991 (propofol-only bolus 2.5 mg/kg, age 23) | MAP at 5 min (mmHg) | 67.0 mmHg (-23.9%, 95% CI 63-71) | 72.2 mmHg | 69.8 mmHg | 74.5 mmHg | 82.7 mmHg | 78.8 mmHg | 77.3 mmHg |
| Robinson 1997 (propofol-only 125 mcg/kg/min, age 22) | MAP at 20 min (mmHg) | 69.0 mmHg (-18.8%, SEM 5) | 70.8 mmHg | 69.9 mmHg | 66.3 mmHg | 76.2 mmHg | 76.3 mmHg | 70.0 mmHg |
| Robinson 1997 (propofol-only 200 mcg/kg/min, age 22) | MAP at 20 min (mmHg) | 66.0 mmHg (-22.4%, SEM 4) | 68.5 mmHg | 65.0 mmHg | 61.3 mmHg | 75.9 mmHg | 70.7 mmHg | 64.6 mmHg |
| Sitsen 2021 (propofol-only Marsh TCI 1->6 mcg/mL, age 45) | Nadir MAP fall (%), 0-30 min | -41.0% (59 +/- 10.1 mmHg) | -29.9% | -32.9% | -34.5% | -15.4% | -34.6% | -30.8% |
| Bolliger 2011 (remifentanil-only Minto Ce 2.0 ng/mL, age 26) | dMAP at steady state (mmHg) | +3.0 mmHg (79->82, NS) | +2.6 mmHg | -1.2 mmHg | -3.6 mmHg | -4.2 mmHg | +8.1 mmHg | -3.8 mmHg |
| Sjøen 2023 high-dose (propofol 2.7 mg/kg + remifentanil) | Nadir MAP fall (%), pre-intub | -36% (SAP) | -24.2% SAP (-25.7% MAP) | -35.7% SAP (-36.6% MAP) | -30.5% | -25.0% | -25.9% | -28.3% |
| Sjøen 2024 (propofol 1.8 mg/kg + remifentanil Ce 4 ng/mL) | Nadir MAP fall (%), pre-intub | -32% (SAP) | -22.5% SAP (-23.2% MAP) | -31.3% SAP (-31.7% MAP) | -25.3% | -20.3% | -21.6% | -23.2% |
| Poterman 2017 (propofol Ce 2.5 + remifentanil Ce 8, 10 min) | dMAP at 10 min (mmHg) | -37 mmHg (IQR -41 to -31) | -27.6 mmHg | -49.6 mmHg | -54.2 mmHg | -33.6 mmHg | -56.1 mmHg | -48.1 mmHg |
| Oh 2025 (Schnider propofol Ce 3.5 + Minto remi Ce 2->3, age 73) | Pre-intub MAP change (%), 6.2 min | -25.8% (SD 10.1, n=209) | -26.7% | -46.0% | -38.3% | -30.5% | -29.3% | -33.5% |

## 2. Rocuronium 0.6 mg/kg (2x ED95) onset and clinical duration under TIVA

Reference adult TIVA ranges: onset to T1 <= 10% ~60-90 s; clinical duration to T1 >= 25% ~30-42 min
(Wierda 1991; van Miert 1997; Lowry 1998).

| Simulator / Model | Output | Peak Ce (ug/mL) | Onset <=10% (s) | Duration T1>=25% (min) | TOF>=70% (min) | TOF>=90% (min) |
|---|---|---:|---:|---:|---:|---:|
| AnaSim (Kleijn, TIVA) | Continuous T1 & TOF (%) | 3.65 | 58 | 33.4 | 58.4 | 70.4 |
| PAS 2.0 (Wierda) | Continuous T1/T0 (%) | 2.92 | 101 | 34.0 | 44.5 | 50.8 |
| PAS 2.0 (Szenohradszky) | Continuous T1/T0 (%) | 3.88 | 75 | 35.1 | 44.3 | 49.9 |
| AReS (De Haes / Couto) (P(deep+profound >= 0.5)) | Categorical P(m0..m3) | 3.58 | 64 | 53.3 | - | - |

## 3. Computational performance (60-minute TIVA patient simulation)

| Simulator configuration | Wall-clock time (s) | Real-time factor (x) |
|---|---:|---:|
| AnaSim (full multi-system engine, headless, dt=1 s) | 3.638 | 989x |
| AnaSim (full engine + 100 Hz monitor waveforms, dt=1 s) | 5.718 | 630x |
| PAS 2.0 (PK + Su hemo full_sim, dt=1 s) | 1.249 | 2882x |
| AReS (as shipped Simulator, t_s=5 s) | 0.747 | 4818x |
