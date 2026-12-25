# VitalDB calibration and development evaluations

Calibration and development evaluations against
[VitalDB](https://doi.org/10.1038/s41597-022-01411-5) (Seoul National
University Hospital, Korea; Lee et al., *Scientific Data*, 2022), used under
CC BY 4.0 and the VitalDB Data Use Agreement. Hemodynamic, intubation, and
ventilation mechanics parameters were calibrated to VitalDB and published
clinical studies; the remaining scripts evaluate uncalibrated outcomes in the
development database.

Scripts screen unique adult single-lumen oral tracheal-tube general anesthetics
within AnaSim's [input limits](../../docs/CLI_USAGE.md#fields), pass recorded
preoperative hemoglobin, Cockcroft-Gault creatinine clearance, and diabetes
history into `Patient`, and report predicted minus measured errors where model
predictions are compared against clinical recordings.

## Run

Run from the repository root with the `validation` dependency group defined in
[`pyproject.toml`](../../pyproject.toml) (`duckdb`, `matplotlib`, `scipy`).
Downloaded tracks cache under `validation/vitaldb/.vitaldb_cache/`. Shared
loaders and replay helpers live in [`vitaldb_data.py`](vitaldb_data.py) and
[`vitaldb_replay.py`](vitaldb_replay.py).

All scripts except `vitaldb_peep.py` accept `--workers N`; `--help` lists
script-specific options such as `--dt`, cohort caps, `--override`, `--cv-grid`,
and figure flags. Run `vitaldb_tiva.py` and `vitaldb_sevo.py` before
`vitaldb_pulse_pressure.py`, `vitaldb_laparoscopy.py`, `vitaldb_labs.py`, and
`vitaldb_temperature.py`, which reuse their retained case lists.
`vitaldb_labs.py` also requires `labs.csv` in `validation/vitaldb/.vitaldb_cache/`.

```bash
python -m validation.vitaldb.vitaldb_ventilation
python -m validation.vitaldb.vitaldb_peep          # pass --fetch to download new PEEP-step tracks
python -m validation.vitaldb.vitaldb_anesthetics
python -m validation.vitaldb.vitaldb_sevo_bis
python -m validation.vitaldb.vitaldb_tiva
python -m validation.vitaldb.vitaldb_sevo
python -m validation.vitaldb.vitaldb_pulse_pressure
python -m validation.vitaldb.vitaldb_co
python -m validation.vitaldb.vitaldb_vasopressors
python -m validation.vitaldb.vitaldb_laparoscopy
python -m validation.vitaldb.vitaldb_labs
python -m validation.vitaldb.vitaldb_temperature
```

## Reports

| Script | Report | Scope |
|--------|--------|-------|
| `vitaldb_ventilation.py` | [results/vitaldb_ventilation.md](results/vitaldb_ventilation.md) | Circuit resistance, airway sensor lag, PCV rise, capnography, airway resistance, fivefold supine compliance CV, PEEP aeration, and EtO₂ |
| `vitaldb_peep.py` | [results/vitaldb_peep.json](results/vitaldb_peep.json) | Pre-incision PEEP step audit and `LungAeration` / `RespiratoryMechanics` replay |
| `vitaldb_anesthetics.py` | [results/vitaldb_anesthetics.md](results/vitaldb_anesthetics.md) | Uncalibrated propofol-to-BIS and inspired-to-end-tidal sevoflurane uptake |
| `vitaldb_sevo_bis.py` | [results/vitaldb_sevo_bis.md](results/vitaldb_sevo_bis.md) | Uncalibrated end-tidal sevoflurane with optional remifentanil to BIS in maintenance and emergence |
| `vitaldb_tiva.py` | [results/vitaldb_tiva.md](results/vitaldb_tiva.md) | Propofol-remifentanil TIVA induction and surgical hemodynamics |
| `vitaldb_sevo.py` | [results/vitaldb_sevo.md](results/vitaldb_sevo.md) | Propofol bolus induction and sevoflurane surgical hemodynamics |
| `vitaldb_pulse_pressure.py` | [results/vitaldb_pulse_pressure.md](results/vitaldb_pulse_pressure.md) | Awake cuff and intraoperative MAP- and HR-matched arterial catheter pulse pressure, plus CVP |
| `vitaldb_co.py` | [results/vitaldb_co.md](results/vitaldb_co.md) | Paired pre-incision to surgery CO, SV, and SVR against EV1000 and Vigileo pulse contour monitors |
| `vitaldb_vasopressors.py` | [results/vitaldb_vasopressors.md](results/vitaldb_vasopressors.md) | Continuous norepinephrine and phenylephrine infusions and acute rate step-ups |
| `vitaldb_laparoscopy.py` | [results/vitaldb_laparoscopy.md](results/vitaldb_laparoscopy.md) | Empirical open vs laparoscopic or robotic compliance, EtCO₂, VCO₂ proxy, and MAP |
| `vitaldb_labs.py` | [results/vitaldb_labs.md](results/vitaldb_labs.md) | Settled intraoperative ABGs, `PaCO2 - EtCO2`, acid-base, hemodilution Hb, glucose, and lactate |
| `vitaldb_temperature.py` | [results/vitaldb_temperature.md](results/vitaldb_temperature.md) | 30- and 60-minute core temperature changes across BMI, age, and surgical approach against unwarmed and forced-air bounds |

## Notes

- **TIVA and sevoflurane hemodynamics**: Both scripts drive the full engine
  across ASA 1 to 3 cases with recorded drugs, fluids, blood loss, causal
  airway and ventilator timing, and surgical stimulation, without modeling
  positioning or pneumoperitoneum. Primary pre-incision cuff MAP analyses apply
  a stopping rule that retains the first reading with `MAP < 65 mmHg`,
  `SAP < 90 mmHg`, or `HR < 45 bpm` and excludes later readings. Both scripts
  accept `--override` and `--cv-grid`; `vitaldb_co.py` and
  `vitaldb_vasopressors.py` also accept `--override`.
- **`vitaldb_sevo.py`**: Infers propofol bolus onset from recorded BIS shifted
  30 s later and also evaluates an extended surgery cohort without
  pre-induction BIS gating among cases with a `BIS/BIS` track.
- **`vitaldb_anesthetics.py`**: Unwraps syringe-change volume resets, writes
  per-patient CSV and JSON outputs alongside Markdown, and reports per-patient
  MAE rather than Varvel MDAPE.
- **`vitaldb_co.py`**: EV1000 and Vigileo are uncalibrated pulse contour
  monitors, so paired pre-incision to surgery percentage changes are primary.
- **`vitaldb_vasopressors.py`**: Steady-state vasopressor intervals are
  confounded by indication, so replays pair recorded infusions with
  no-vasopressor counterfactuals and acute rate step-ups.
