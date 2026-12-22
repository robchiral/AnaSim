# Barcelona surgical ICU respiratory waveform evaluation

External evaluation of fixed AnaSim respiratory mechanics, ventilator, airway
sensor, and capnograph models against paired 125 Hz airway pressure and flow
recordings from the
[Hospital Clínic de Barcelona surgical ICU dataset](https://physionet.org/content/barcelona-sicu-signals/1.0.0/),
version 1.0.0 under CC BY 4.0, plus simultaneous 62.5 Hz CO₂ capnography where
available. No AnaSim parameters, offsets, or time shifts were calibrated to
this dataset.

## Setup and run

Run from the repository root with the `validation` dependency group defined in
[`pyproject.toml`](../../pyproject.toml) (`duckdb`, `matplotlib`, `scipy`).
Only 145 of 4,349 `.vital` files in the 80.2 GB release contain paired
`AWP_WAV` and `FLOW_WAV` tracks. [`barcelona_data.py`](barcelona_data.py)
probes file headers via HTTP `Range` requests (`8 KB`, expanding to `64 KB` if
needed) and caches only respiratory waveforms and 1-Hz numerics from those 145
sessions under `validation/barcelona/.barcelona_cache/`.

Set `PHYSIONET_USERNAME` and `PHYSIONET_PASSWORD` in your environment or
`~/.env`, then run:

```bash
python -m validation.barcelona.barcelona_ventilation --download
python -m validation.barcelona.barcelona_ventilation
```

Subsequent runs read offline from `.barcelona_cache/`. Pass `--dry-run` to
check cohort screening or `--workers N` to set parallelism.

## Reports

| Script | Report | Scope |
|--------|--------|-------|
| `barcelona_ventilation.py` | [results/barcelona_ventilation.md](results/barcelona_ventilation.md) | 125 Hz pressure and flow breath shape, peak expiratory flow, Guttmann 1995 five-slice passive expiratory time constants, and 62.5 Hz capnogram shape |

## Notes

- **Screening**: Excludes rail-sentinel disconnects, continuous high-flow nasal
  cannula sessions, and spontaneous weaning (`VENT_RR_SPONT` median above 0.2
  or IQR above 0.5 /min). Eligible 2-minute windows require regular mandatory
  timing, balanced tidal volumes (`|VTi - VTe| / VTe <= 8%`), and smooth
  monotonic passive expiration.
- **Channel alignment**: VueLink and IntelliBridge serial bridges introduce a
  fixed channel offset between `AWP_WAV` and `FLOW_WAV` (`48 to 88 ms` across
  the 24 eligible windows). Breath templates align airway pressure at its
  departure from PEEP and flow at its zero-flow inspiratory crossing on both
  measured and simulated traces.
- **Unconditioned expiration**: Because anonymization strips patient
  demographics, case resistance and compliance are identified from inspiration
  alone. Passive expiratory trajectories and five-slice time constants remain
  unconditioned.
- **Capnogram scaling**: Barcelona's 62.5 Hz `CO2` waveform uses a 0 to 100
  normalized scale; all four capnogram shape metrics are amplitude-normalized
  and invariant to scale and offset, while `AWAY_CO2_ET` (fallback 38 mmHg)
  sets the simulated EtCO₂ target.
