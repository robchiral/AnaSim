# Head-to-head prospective clinical trials, NMB, and performance benchmark

Generated 2026-11-28.

## 1. Controlled prospective propofol and TIVA induction trials

Compares calibrated AnaSim, uncalibrated AnaSim (Su 2023), PAS 2.0 (Su), PAS 2.0 (VitalDB),
and AReS (as shipped and baseline/dt-corrected) on primary-literature propofol-only trials
(directly testing whether VitalDB tuning preserves unstimulated propofol hypotension) and
propofol-remifentanil TIVA induction trials.

| Trial | Endpoint | Observed | AnaSim (default) | AnaSim (Su 2023) | PAS (Su) | PAS (VitalDB) | AReS (shipped) | AReS (corrected) |
|---|---|---|---|---|---|---|---|---|
| Claeys 1988 (propofol-only 2 mg/kg + 6 mg/kg/h, age 62) | MAP at 30 min (mmHg) | 63.0 mmHg (-29.5%) | 72.1 mmHg | 66.7 mmHg | 64.0 mmHg | 70.3 mmHg | 70.6 mmHg | 68.1 mmHg |
| Morley 2010 (propofol-only 40->8 mg/kg/h, age 38) | Nadir MAP fall (%), 0-15 min | -25.6% (SD 7.3) | -20.7% | -21.6% | -23.1% | -12.1% | -21.9% | -18.9% |
| Sjoen 2023 high-dose (propofol 2.7 mg/kg + remifentanil) | Nadir MAP fall (%), pre-intub | -36% (SAP) | -24.9% | -36.4% | -30.5% | -25.0% | -25.9% | -28.3% |
| Sjoen 2024 (propofol 1.8 mg/kg + remifentanil Ce 4 ng/mL) | Nadir MAP fall (%), pre-intub | -32% (SAP) | -22.4% | -29.7% | -25.3% | -20.3% | -21.6% | -23.2% |
| Poterman 2017 (propofol Ce 2.5 + remifentanil Ce 8, 10 min) | dMAP at 10 min (mmHg) | -37 mmHg (IQR -41 to -31) | -32.9 mmHg | -54.5 mmHg | -54.2 mmHg | -33.6 mmHg | -56.1 mmHg | -48.1 mmHg |

## 2. Rocuronium 0.6 mg/kg (2x ED95) onset and clinical duration under TIVA

Reference adult TIVA ranges: onset to T1 <= 10% ~60-90 s; clinical duration to T1 >= 25% ~30-42 min
(Wierda 1991; van Miert 1997; Lowry 1998).

| Simulator / Model | Output | Peak Ce (ug/mL) | Onset <=10% (s) | Duration T1>=25% (min) | TOF>=70% (min) | TOF>=90% (min) |
|---|---|---:|---:|---:|---:|---:|
| AnaSim (Wierda/Masui, TIVA) | Continuous T1 & TOF (%) | 3.65 | 97 | 38.6 | 54.4 | 64.3 |
| PAS 2.0 (Wierda) | Continuous T1/T0 (%) | 2.92 | 101 | 34.0 | 44.5 | 50.8 |
| PAS 2.0 (Szenohradszky) | Continuous T1/T0 (%) | 3.88 | 75 | 35.1 | 44.3 | 49.9 |
| AReS (Da Haes / Couto) (P(deep+profound >= 0.5)) | Categorical P(m0..m3) | 3.58 | 64 | 53.3 | - | - |

## 3. Computational performance (60-minute TIVA patient simulation)

| Simulator configuration | Wall-clock time (s) | Real-time factor (x) |
|---|---:|---:|
| AnaSim (full multi-system engine, headless, dt=1 s) | 4.720 | 763x |
| AnaSim (full engine + 100 Hz monitor waveforms, dt=1 s) | 9.981 | 361x |
| PAS 2.0 (PK + Su hemo full_sim, dt=1 s) | 1.313 | 2742x |
| AReS (as shipped Simulator, t_s=5 s) | 0.879 | 4096x |
