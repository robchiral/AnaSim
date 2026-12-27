# AnaSim

AnaSim simulates adult anesthesia for education and research. It combines
published pharmacology and cardiorespiratory models with an interface for the
patient monitor and anesthesia machine.

[![CI](https://github.com/robchiral/AnaSim/actions/workflows/ci.yml/badge.svg)](https://github.com/robchiral/AnaSim/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/anasim-simulator.svg)](https://pypi.org/project/anasim-simulator/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: AGPLv3](https://img.shields.io/badge/license-AGPLv3-blue.svg)](https://github.com/robchiral/AnaSim/blob/main/LICENSE)

[![Run AnaSim in your browser](https://raw.githubusercontent.com/robchiral/AnaSim/main/docs/images/run_anasim.svg)](https://robche.com/AnaSim/)

![AnaSim patient monitor and controls during guided induction](https://raw.githubusercontent.com/robchiral/AnaSim/main/docs/images/anasim_demo.gif)

## Run AnaSim

Open [robche.com/AnaSim](https://robche.com/AnaSim/) in your browser.

To run it locally, install it with Python 3.12 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install anasim-simulator
anasim
```

In Windows Command Prompt, use `python` in place of `python3` and activate with
`.venv\Scripts\activate.bat`.

## Features

- **Patient physiology and comorbidities:** Adults aged 18 to 85 years with
  configurable body size, renal and hepatic impairment, coronary disease, heart
  failure, severe aortic stenosis, chronic pulmonary hypertension, chronic
  ACEi/ARB or beta-blocker therapy, COPD, obesity, type 2 diabetes, pregnancy,
  surgical positioning (supine, left and right lateral, Trendelenburg, reverse
  Trendelenburg, prone, and sitting), and optional individual variation in drug
  kinetics and response.
- **Pharmacology and delivery:** Intravenous hypnotics, opioids, neuromuscular
  blockers and reversal agents, sevoflurane, nitrous oxide, local anesthetics,
  vasopressors, inotropes, vasodilators, diuretics, beta-blockers,
  anticholinergics, antiarrhythmics, and inhaled albuterol, given as boluses,
  manual infusions, or plasma and effect-site TCI.
- **Anesthesia machine, airway, and ventilation:** Medical-gas pipelines with
  backup E-cylinders, fresh gas flow, vaporizer, APL valve, facemask, SGA, ETT,
  one-lung ventilation, difficult-airway escalation, emergency front-of-neck
  access, and eight ventilator modes (`VCV`, `PCV`, `PCV-VG`, `SIMV-VC`,
  `SIMV-PC`, `SIMV-VG`, `PSV`, and `CPAP`).
- **Monitoring and diagnostics:** Real-time ECG (leads II and V5), pulse
  oximetry with pulse rate, invasive and noninvasive blood pressure, central
  venous pressure, capnography, ventilation waveforms and loops, gas
  concentrations, BIS, neuromuscular monitoring (`TOF`, `PTC`, single twitch),
  temperature, blood gases, ACT, coagulation panels, live ROTEM, blood glucose,
  bedside exam and focused ultrasound, fluid balance, trends, and alarms.
- **Fluids, resuscitation, neuraxial, and extracorporeal support:**
  Crystalloids, packed red cells and plasma blood products, insulin and
  dextrose, heparin, protamine, and tranexamic acid, spinal and epidural
  anesthesia, VV and VA ECMO, cardiopulmonary bypass with cardioplegia, chest
  compressions, defibrillation and cardioversion, temporary pacing, crisis
  antidotes (dantrolene, lipid emulsion, methylene blue), and thermal
  management.
- **Events and cases (24 scenarios):** Routine TIVA and balanced induction and
  emergence alongside airway, thoracic, circulatory, metabolic, and
  extracorporeal crises (such as difficult airway, hemorrhage, anaphylaxis,
  malignant hyperthermia, cardiac arrest, and CPB weaning), each in guided or
  independent mode with a debrief.

## Headless use

Run a 60-second simulation and save a CSV recording.

```bash
anasim --mode headless --duration 60 --record
```

## Documentation

| Task | Guide |
|------|-------|
| Configure patients, run scripts, or interpret CSV files | [CLI and Python usage](https://github.com/robchiral/AnaSim/blob/main/docs/CLI_USAGE.md) |
| Understand model behavior and assumptions | [Models](https://github.com/robchiral/AnaSim/blob/main/docs/MODELS.md) |
| Understand the code structure and step order | [Architecture](https://github.com/robchiral/AnaSim/blob/main/docs/ARCHITECTURE.md) |
| Find the source studies | [Model references](https://github.com/robchiral/AnaSim/blob/main/docs/REFERENCES.md) |
| Compare model outputs with clinical recordings | [VitalDB](https://github.com/robchiral/AnaSim/blob/main/validation/vitaldb/README.md), [Calibration](https://github.com/robchiral/AnaSim/blob/main/validation/calibration/README.md), [MOVER](https://github.com/robchiral/AnaSim/blob/main/validation/mover/README.md), [DOSE-I](https://github.com/robchiral/AnaSim/blob/main/validation/dose_i/README.md), [Barcelona SICU](https://github.com/robchiral/AnaSim/blob/main/validation/barcelona/README.md), and [simulator comparison](https://github.com/robchiral/AnaSim/blob/main/validation/comparison/README.md) |
| Change the code and choose which checks to run | [Contributing](https://github.com/robchiral/AnaSim/blob/main/CONTRIBUTING.md) |
| Review release changes | [Changelog](https://github.com/robchiral/AnaSim/blob/main/CHANGELOG.md) |

## Citation and license

To cite AnaSim, use [`CITATION.cff`](https://github.com/robchiral/AnaSim/blob/main/CITATION.cff).

Copyright © 2026 Robert Chen. Starting with version 26.12, AnaSim is licensed
under the [GNU Affero General Public License version 3](https://www.gnu.org/licenses/agpl-3.0.html).
You may use, modify, and redistribute AnaSim under the license terms.
AnaSim comes without warranty.
