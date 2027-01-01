# DOSE-I external evaluation

External evaluation of AnaSim against the Database of Sedation in Endoscopy
([DOSE-I](https://doi.org/10.5281/zenodo.18483292); University Hospital Halle,
Germany; Garbe et al., 2026; [arXiv:2607.02570](https://arxiv.org/abs/2607.02570),
CC BY 4.0). All 171 recordings are opioid-free propofol procedural sedation
during spontaneous breathing, with no procedural opioids, midazolam, inhaled
anesthetics, or positive-pressure ventilation. Twelve of the 160 eligible
subjects reported chronic home opioid use and are retained in the primary
cohort. No AnaSim parameters were calibrated to DOSE-I; all parameters were
held fixed.

## Setup and run

Run from the repository root with the `validation` dependency group defined in
[`pyproject.toml`](../../pyproject.toml) (`duckdb`, `matplotlib`, `scipy`).

[`dose_i_data.py`](dose_i_data.py) extracts monitor numerics, propofol boluses,
clinical annotations, demographics, and precomputed pEEG and artifact features
into ZSTD Parquet files under `validation/dose_i/.dose_i_cache/`. It skips raw
high-rate waveforms; pass `--no-peeg` to skip pEEG and artifact archives too.
Set `DOSE_I_RAW_DIR` or pass `--raw-dir PATH` (pass `--help` for cache, worker,
and output options):

```bash
python -m validation.dose_i.dose_i_data --raw-dir /path/to/dose-i --rebuild
```

Then run the sedation evaluation (pass `--dry-run` or `--workers N` as needed):

```bash
python -m validation.dose_i.dose_i_sedation
```

## Reports

| Script | Report | Scope |
|--------|--------|-------|
| `dose_i_sedation.py` | [results/dose_i_sedation.md](results/dose_i_sedation.md) (`dose_i_sedation.json`) | Cuff MAP (strict pre-drug baseline), HR, RR, SpO₂, and `P(LOC)` vs MOAA/S |

## Notes

- **Baseline window**: Uses the last valid cuff reading in `[-300, 0) s` before
  the first bolus. Heart rate uses ECG HR with pulse-oximetry HR fallback when
  ECG HR is missing.
- **Unrecorded inputs**: Supplemental O₂ flow and EtCO₂ are not logged, so
  replays default to open-mask spontaneous breathing at `--fio2 0.35`, zero
  CPAP, 100 mL/h maintenance crystalloid, left lateral decubitus positioning
  for gastrointestinal endoscopy, and supine positioning for bronchoscopy.
- **Sedation endpoint**: DOSE-I omits Medtronic BIS, so predicted `P(LOC)`
  (`SimulationState.loc`) is scored directly against bedside `MOAA/S <= 1` and
  first `SOC = 0` onset time.
