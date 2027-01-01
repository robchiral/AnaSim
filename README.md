# AnaSim

AnaSim is an open-source adult anesthesia simulator designed for clinical
accuracy in education and research. It combines a patient monitor and
anesthesia machine with coupled models of pharmacology, circulation, and
ventilation. It is calibrated and evaluated against published clinical studies
and thousands of operating-room, sedation, and ICU recordings.

[![Run AnaSim in your browser](https://raw.githubusercontent.com/robchiral/AnaSim/main/docs/images/run_anasim.svg)](https://robche.com/AnaSim/)

![AnaSim patient monitor and controls during guided induction](https://raw.githubusercontent.com/robchiral/AnaSim/main/docs/images/anasim_demo.gif)

[![CI](https://github.com/robchiral/AnaSim/actions/workflows/ci.yml/badge.svg)](https://github.com/robchiral/AnaSim/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/anasim-simulator.svg)](https://pypi.org/project/anasim-simulator/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: AGPLv3](https://img.shields.io/badge/license-AGPLv3-blue.svg)](https://github.com/robchiral/AnaSim/blob/main/LICENSE)

## Features

- **Patients:** Adults (18 to 85 years) with configurable comorbidities,
  pregnancy, seven surgical positions, and optional inter-individual
  variability. Cardiac output, blood volume, temperature, and hemodilution feed
  back to drug kinetics.
- **Pharmacology:** 42 intravenous drugs covering hypnotics, opioids,
  neuromuscular blockers, reversal agents, vasoactive drugs, local anesthetics,
  anticoagulants, and crisis antidotes, plus sevoflurane, nitrous oxide, and
  inhaled albuterol. Intravenous drugs can be given by bolus, manual infusion,
  or plasma and effect-site TCI.
- **Airway and ventilation:** Gas supply, breathing circuit, airway management
  (facemask, SGA, ETT, one-lung ventilation, eFONA), and eight ventilator modes
  (`VCV` through `CPAP`).
- **Monitoring:** Real-time ECG, SpO₂, NIBP, arterial line, CVP, capnography,
  spirometry loops, BIS, neuromuscular monitoring, point-of-care labs (ABG,
  coagulation and ROTEM, glucose), bedside exam, ultrasound, and alarms.
- **Support and cases:** Fluids and blood products, neuraxial anesthesia, ECMO,
  cardiopulmonary bypass, resuscitation (CPR, defibrillation, and pacing), and
  24 guided or independent cases with debriefs.

See [Models](https://github.com/robchiral/AnaSim/blob/main/docs/MODELS.md) for
model details and full drug and monitor coverage.

## Run locally

To run locally or from Python, install with Python 3.12 or later:

```bash
pip install anasim-simulator
anasim
```

To run a 60-second headless simulation and save a CSV recording:

```bash
anasim --mode headless --duration 60 --record
```

## Documentation

- **[CLI and Python usage](https://github.com/robchiral/AnaSim/blob/main/docs/CLI_USAGE.md):** Patient configuration, headless scripts, and CSV output.
- **[Models](https://github.com/robchiral/AnaSim/blob/main/docs/MODELS.md) and [References](https://github.com/robchiral/AnaSim/blob/main/docs/REFERENCES.md):** Physiology and pharmacology assumptions and source studies.
- **[Architecture](https://github.com/robchiral/AnaSim/blob/main/docs/ARCHITECTURE.md):** Code layout and simulation step order.
- **Validation:** [Calibration](https://github.com/robchiral/AnaSim/blob/main/validation/calibration/README.md), [VitalDB](https://github.com/robchiral/AnaSim/blob/main/validation/vitaldb/README.md), [MOVER](https://github.com/robchiral/AnaSim/blob/main/validation/mover/README.md), [DOSE-I](https://github.com/robchiral/AnaSim/blob/main/validation/dose_i/README.md), [Barcelona SICU](https://github.com/robchiral/AnaSim/blob/main/validation/barcelona/README.md), and [simulator comparison](https://github.com/robchiral/AnaSim/blob/main/validation/comparison/README.md).
- **[Contributing](https://github.com/robchiral/AnaSim/blob/main/CONTRIBUTING.md) and [Changelog](https://github.com/robchiral/AnaSim/blob/main/CHANGELOG.md):** Development setup, tests, and release history.

## Citation and license

To cite AnaSim, use [`CITATION.cff`](https://github.com/robchiral/AnaSim/blob/main/CITATION.cff).

Copyright © 2026–2027 Robert Chen. Starting with version 26.12, AnaSim is licensed
under the [GNU Affero General Public License version 3](https://www.gnu.org/licenses/agpl-3.0.html).
You may use, modify, and redistribute AnaSim under the license terms.
AnaSim comes without warranty.
