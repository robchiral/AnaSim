# DOSE-I external validation

These scripts evaluate frozen AnaSim parameters out of sample against the
Database of Sedation in Endoscopy
([DOSE-I](https://doi.org/10.5281/zenodo.18483292); Garbe et al., 2026;
technical report [arXiv:2607.02570](https://arxiv.org/abs/2607.02570)). All 171
recordings are opioid-free propofol bolus sedation during spontaneous breathing
(zero midazolam, opioids, volatile agents, or positive-pressure ventilation). No
AnaSim parameters, offsets, or time shifts are fitted to DOSE-I.

## Setup

Raw DOSE-I Zenodo archives (`data.zip`, `pEEG.zip`, `artifacts.zip`,
`static.zip`, and `metadata.zip`) contain 171 multimodal recordings.
[`dose_i_data.py`](dose_i_data.py) skips the raw 250 Hz ECG and 125 Hz EEG/PPG
waveforms and extracts non-waveform monitor numerics (1-Hz ECG/pleth HR, RR,
SpO₂, and intermittent NIBP), propofol boluses and clinical annotations (MOAA/S,
consciousness transitions, endoscopy markers, and extravasation flags), subject
demographics and comorbidities, 40 precomputed 1-Hz pEEG features, 2-s artifact
flags, and release documentation into compact ZSTD Parquet files under
`validation/dose_i/.dose_i_cache/`. Pass `--no-peeg` to skip pEEG and artifact
extraction.

```bash
python -m validation.dose_i.dose_i_data --raw-dir /path/to/dose-i --rebuild
```

## Run

Run from the repository root after completing the
[contributor setup](../../CONTRIBUTING.md#setup) with the `validation`
dependency group. Pass `--dry-run` to verify cohort screening and input parsing
without running simulations, and `--workers N` to set parallelism.

```bash
python -m validation.dose_i.dose_i_sedation
python -m validation.dose_i.dose_i_sedation --baseline-window cuff --stem dose_i_sedation_cuff
```

## Reports

Generated reports in `results/` hold the current cohort counts, summary tables,
and 95% confidence intervals.

| Script | Report | Scope |
|--------|--------|-------|
| `dose_i_sedation.py` | [results/dose_i_sedation.md](results/dose_i_sedation.md) | Strict pre-drug cuff baseline MAP, ECG HR, RR, SpO₂, and P(LOC) vs MOAA/S |
| `dose_i_sedation.py --baseline-window cuff` | [results/dose_i_sedation_cuff.md](results/dose_i_sedation_cuff.md) | Same cohort using first cuff reading through `+30 s` as baseline |

## Modeling notes

Screening excludes subjects outside AnaSim's
[input limits](../../docs/CLI_USAGE.md#fields) (`n = 9`) or with documented
propofol extravasation (`PARA`; `n = 2`), leaving 160 of 171 subjects.
`--baseline-window strict` (default, `n = 65`) requires a valid cuff reading
strictly before the first propofol bolus, whereas `--baseline-window cuff`
(`n = 96`) allows the first reading posted up to 30 seconds after the bolus to
reflect the 30 to 40 s oscillometric cuff cycle.

DOSE-I does not log supplemental oxygen flow rates or EtCO₂, and baseline SpO₂
(median 100%) reflects routine nasal-cannula oxygen. Replays default to
spontaneous breathing on an open mask with zero CPAP (`p_max = 0`),
`--fio2 0.35`, and clinical positioning (left lateral for GI endoscopy, supine
for bronchoscopy). Because DOSE-I records raw EEG and 40 pEEG features rather than
proprietary Medtronic BIS, the script scores `SimulationState.loc` directly
against bedside `MOAA/S <= 1` and first `SOC = 0` onset time.
