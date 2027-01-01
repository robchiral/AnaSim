# Contributing

## Setup

Use Python 3.12 or later. Browser tests and Pyodide checks also require Node.js
22.

```bash
git clone https://github.com/robchiral/AnaSim.git
cd AnaSim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

See the [architecture guide](docs/ARCHITECTURE.md#main-modules) for the code
structure and [CLI and Python usage](docs/CLI_USAGE.md) for scripted runs.

## Checks

Run these commands after changing shared Python code. They run both the native
Python test suite and the Pyodide suite used by the hosted browser app.

```bash
ruff check .
mypy
python -m pytest -q -n auto
node --test tests/test_*.mjs
npm install --no-save "pyodide@$(python scripts/build_web.py --pyodide-version)"
node scripts/pyodide_tests.mjs -q
```

Each type of change also needs the checks below.

| Change | Relevant checks |
|--------|-----------------|
| Physiology, pharmacology, or ventilation | `python -m pytest -m "invariant or clinical" -q`, `python -m tests.intubation_replays`, relevant `validation/` scripts, and tests of the affected subsystem at several step sizes |
| Validation or calibration scripts | `tests/test_*_validation.py` with `python -m pip install --group validation` |
| Browser commands or state fields | `tests/test_web.py`, `tests/test_core_engine.py`, and local and hosted browser previews |
| Settings controls or monitor display | `node --test tests/test_*.mjs` and browser checks |
| Cases | `tests/test_scenarios.py`, `tests/test_case_runtime.py`, and complete browser runs of the changed case in guided and independent modes |
| Local server | `tests/test_local.py` in native Python |
| Documentation | Run changed examples and check links |

Use published data to set expected clinical responses where available. Check
conservation of gas or drug when a change affects either one.

## Cases

Model a new case on the [hemorrhage case](anasim/scenarios/hemorrhage.py),
using the [requirement helpers](anasim/scenarios/base.py), and register it with
a `ScenarioSpec` in the [registry](anasim/scenarios/__init__.py). Use
`tci_instruction` for guidance that changes with target-controlled infusion
(TCI).

Add the browser commands that complete each guided step to
`SCENARIO_WALKTHROUGHS` in `tests/test_scenarios.py`. The test runs each
walkthrough in manual mode, plus TCI mode for TCI-applicable cases, and
requires every debrief outcome.

## Interface changes

Run the local interface and a preview of the hosted app in separate terminals.

```bash
anasim
python scripts/build_web.py --serve
```

The hosted preview runs at `http://localhost:8000/` and requires internet access
to load Pyodide. Re-run `scripts/build_web.py` after changing Python files or
`anasim/web_assets/`. In both versions, check the changed controls, settings
edits, CSV recordings, and starting a new session.

Regenerate the README demo after interface changes that affect it.

```bash
python -m pip install --group demo
playwright install chromium
python scripts/capture_demo.py
```

## Performance changes

```bash
python scripts/run_benchmarks.py --bench engine,tci,monitor --repeat 3
node scripts/pyodide_tests.mjs tests/test_web.py tests/test_core_engine.py -q
```

Add a workload that exercises the change if none exists. Compare timings,
numerical results, and waveforms with the same seeds, settings, and step sizes,
and confirm Pyodide parity after engine or web changes. Use `--profile` to find
slow functions, but measure timings without it.

## Documentation

Keep each kind of information in one place:

- Model behavior and main modeling choices go in the [model
  guide](docs/MODELS.md).
- Code structure and step order go in the [architecture
  guide](docs/ARCHITECTURE.md).
- Inputs, units, and defaults go in [CLI and Python
  usage](docs/CLI_USAGE.md#fields).
- Citations with brief topic labels go in [Model
  references](docs/REFERENCES.md).
- User-visible changes go in the [changelog](CHANGELOG.md).

## License

Submit only work you have the authority to license. Identify any third-party
material and its license.

When you submit original work for inclusion in AnaSim, you retain its copyright
and license it under [AGPLv3](LICENSE). You also grant Robert Chen a worldwide,
perpetual, irrevocable, nonexclusive, royalty-free license to use, reproduce,
modify, prepare derivative works, publicly display, publicly perform, distribute,
and sublicense that work under other terms, including commercial licenses.
