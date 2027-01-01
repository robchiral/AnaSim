# VitalDB calibration and development evaluations

Calibration and development evaluations against
[VitalDB](https://doi.org/10.1038/s41597-022-01411-5) (Seoul National
University Hospital, Korea; Lee et al., *Scientific Data*, 2022), used under
CC BY 4.0 and the VitalDB Data Use Agreement. Hemodynamic, intubation, and
ventilation mechanics parameters were calibrated to VitalDB and published
clinical studies; the remaining scripts evaluate uncalibrated outcomes in the
development database.

Scripts screen unique adult general anesthesia cases with a single-lumen oral
tracheal tube within AnaSim's [input limits](../../docs/CLI_USAGE.md#fields),
pass recorded preoperative hemoglobin, Cockcroft-Gault creatinine clearance,
and diabetes history into `Patient`, and report predicted minus measured errors
where model predictions are compared against clinical recordings.

## Run

Run from the repository root with the `validation` dependency group defined in
[`pyproject.toml`](../../pyproject.toml) (`duckdb`, `matplotlib`, `scipy`).
Downloaded tracks are cached under `validation/vitaldb/.vitaldb_cache/` as
loose CSVs or a packed `tracks.zip` archive created by `pack_track_cache()`.
Reading zstd-compressed archives on Python versions before 3.14 requires
`zstandard`. Shared loaders and replay helpers live in
[`vitaldb_data.py`](vitaldb_data.py) and [`vitaldb_replay.py`](vitaldb_replay.py).

All scripts except `vitaldb_peep.py` accept `--workers N`; pass `--help` for
script-specific options such as `--dt`, cohort caps, `--override`, `--cv-grid`,
and figure flags. Run `vitaldb_tiva.py` and `vitaldb_sevo.py` before
`vitaldb_pulse_pressure.py`, `vitaldb_labs.py`, and `vitaldb_temperature.py`,
which reuse their retained case lists. `vitaldb_labs.py` also requires
`labs.csv` placed manually in `validation/vitaldb/.vitaldb_cache/`.

```bash
python -m validation.vitaldb.vitaldb_ventilation
python -m validation.vitaldb.vitaldb_peep          # pass --fetch to download new PEEP-step tracks
python -m validation.vitaldb.vitaldb_anesthetics
python -m validation.vitaldb.vitaldb_sevo_bis
python -m validation.vitaldb.vitaldb_tiva
python -m validation.vitaldb.vitaldb_sevo
python -m validation.vitaldb.vitaldb_pulse_pressure
python -m validation.vitaldb.vitaldb_co
python -m validation.vitaldb.vitaldb_labs
python -m validation.vitaldb.vitaldb_temperature
```

## Reports

| Script | Report | Scope |
|--------|--------|-------|
| `vitaldb_ventilation.py` | [results/vitaldb_ventilation.md](results/vitaldb_ventilation.md) | Circuit resistance, airway sensor lag, PCV rise, capnography, airway resistance, fivefold supine compliance CV, PEEP aeration, and EtO₂ |
| `vitaldb_peep.py` | [results/vitaldb_peep.json](results/vitaldb_peep.json) | Pre-incision PEEP step audit and lung-aeration / respiratory-mechanics replay |
| `vitaldb_anesthetics.py` | [results/vitaldb_anesthetics.md](results/vitaldb_anesthetics.md) | Uncalibrated inspired-to-end-tidal sevoflurane uptake |
| `vitaldb_sevo_bis.py` | [results/vitaldb_sevo_bis.md](results/vitaldb_sevo_bis.md) | Uncalibrated end-tidal sevoflurane with optional remifentanil to BIS in maintenance and emergence |
| `vitaldb_tiva.py` | [results/vitaldb_tiva.md](results/vitaldb_tiva.md) | Propofol-remifentanil TIVA induction and surgical hemodynamics |
| `vitaldb_sevo.py` | [results/vitaldb_sevo.md](results/vitaldb_sevo.md) | Propofol bolus induction and sevoflurane surgical hemodynamics |
| `vitaldb_pulse_pressure.py` | [results/vitaldb_pulse_pressure.md](results/vitaldb_pulse_pressure.md) | Awake cuff and intraoperative MAP- and HR-matched arterial catheter pulse pressure, plus CVP |
| `vitaldb_co.py` | [results/vitaldb_co.md](results/vitaldb_co.md) | Paired pre-incision to surgery CO, SV, and SVR against EV1000 and Vigileo pulse contour monitors |
| `vitaldb_labs.py` | [results/vitaldb_labs.md](results/vitaldb_labs.md) | Settled intraoperative ABGs, `PaCO2 - EtCO2`, acid-base, hemodilution Hb, glucose, and lactate |
| `vitaldb_temperature.py` | [results/vitaldb_temperature.md](results/vitaldb_temperature.md) | 30- and 60-minute core temperature changes across BMI, age, and surgical approach against unwarmed and forced-air bounds (43 °C primary, 38 °C sensitivity) |

## Notes

- **TIVA and sevoflurane hemodynamics**: Both scripts drive the full engine
  across ASA 1 to 3 cases with recorded drugs, fluids, blood loss, 38 °C
  background forced-air warming, causal airway and ventilator timing, and
  surgical stimulation, without modeling positioning or pneumoperitoneum.
  Primary pre-incision cuff MAP analyses apply a stopping rule that retains the
  first reading with `MAP < 65 mmHg`, `SAP < 90 mmHg`, or `HR < 45 bpm` and
  excludes later readings. Both scripts also accept parameter overrides,
  cross-validation sweeps, and cohort-subset flags (see `--help`);
  `vitaldb_co.py` also accepts `--override`.
- **`vitaldb_sevo.py`**: Infers propofol bolus onset from the recorded BIS drop
  (subtracting simulated BIS latency and adding a 30-second monitor-lag offset)
  and evaluates an extended surgery cohort combining BIS-tracked cases excluded
  during induction with untreated sevoflurane cases lacking a `BIS/BIS` track.
- **`vitaldb_anesthetics.py`**: Writes per-patient CSV and JSON outputs
  alongside the Markdown report.
- **`vitaldb_co.py`**: EV1000 and Vigileo are uncalibrated pulse contour
  monitors, so paired pre-incision to surgery percentage changes are primary.
