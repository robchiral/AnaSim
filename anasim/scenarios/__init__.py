"""Typed registry of cases for guided and independent practice."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .airway import (
        create_esophageal_intubation,
        create_failed_laryngoscopy,
        create_right_mainstem_intubation,
    )
    from .anaphylaxis import create_anaphylaxis_scenario
    from .base import Scenario, ScenarioStep
    from .cardiac_arrest import create_cardiac_arrest
    from .emergence import create_emergence
    from .extracorporeal import (
        create_cpb_weaning,
        create_protamine_reversal,
        create_va_ecmo_harlequin,
        create_vv_ecmo_ards,
    )
    from .hemorrhage import create_hemorrhage_response
    from .induction import create_induction_balanced, create_induction_tiva
    from .last_crisis import create_last_crisis
    from .malignant_hyperthermia import create_malignant_hyperthermia
    from .neuraxial import create_high_spinal
    from .oxygen_supply import create_oxygen_supply_failure
    from .sepsis import create_sepsis_response
    from .thoracic_embolism import (
        create_cardiac_tamponade,
        create_olv_hypoxemia,
        create_pulmonary_embolism,
        create_tension_pneumothorax,
        create_venous_air_embolism,
    )


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Scenario builder and the session configuration it requires."""

    id: str
    label: str
    summary: str  # Shown under the setup screen's case picker
    start_mode: Literal["awake", "steady_state"]
    maint_type: Literal["tiva", "balanced"]
    builder: Callable[[], Scenario]
    surgery: bool = False  # Starts with sustained surgical stimulation in progress
    category: Literal["routine", "crisis"] | None = None  # Defaults to crisis when surgery=True
    arterial_line: bool = False  # Case starts with an invasive arterial line in place
    central_line: bool = False  # Case starts with a central line in place
    position: str | None = None  # Required starting surgical position, if any


def _lazy_builder(module: str, attr: str, *args: object) -> Callable[[], Scenario]:
    def _build() -> Scenario:
        mod = importlib.import_module(f".{module}", __name__)
        return getattr(mod, attr)(*args)

    return _build


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Scenario": ("base", "Scenario"),
    "ScenarioStep": ("base", "ScenarioStep"),
    "create_anaphylaxis_scenario": ("anaphylaxis", "create_anaphylaxis_scenario"),
    "create_cardiac_arrest": ("cardiac_arrest", "create_cardiac_arrest"),
    "create_cardiac_tamponade": ("thoracic_embolism", "create_cardiac_tamponade"),
    "create_cpb_weaning": ("extracorporeal", "create_cpb_weaning"),
    "create_emergence": ("emergence", "create_emergence"),
    "create_esophageal_intubation": ("airway", "create_esophageal_intubation"),
    "create_failed_laryngoscopy": ("airway", "create_failed_laryngoscopy"),
    "create_hemorrhage_response": ("hemorrhage", "create_hemorrhage_response"),
    "create_high_spinal": ("neuraxial", "create_high_spinal"),
    "create_induction_balanced": ("induction", "create_induction_balanced"),
    "create_induction_tiva": ("induction", "create_induction_tiva"),
    "create_last_crisis": ("last_crisis", "create_last_crisis"),
    "create_malignant_hyperthermia": ("malignant_hyperthermia", "create_malignant_hyperthermia"),
    "create_olv_hypoxemia": ("thoracic_embolism", "create_olv_hypoxemia"),
    "create_oxygen_supply_failure": ("oxygen_supply", "create_oxygen_supply_failure"),
    "create_protamine_reversal": ("extracorporeal", "create_protamine_reversal"),
    "create_pulmonary_embolism": ("thoracic_embolism", "create_pulmonary_embolism"),
    "create_right_mainstem_intubation": ("airway", "create_right_mainstem_intubation"),
    "create_sepsis_response": ("sepsis", "create_sepsis_response"),
    "create_tension_pneumothorax": ("thoracic_embolism", "create_tension_pneumothorax"),
    "create_va_ecmo_harlequin": ("extracorporeal", "create_va_ecmo_harlequin"),
    "create_venous_air_embolism": ("thoracic_embolism", "create_venous_air_embolism"),
    "create_vv_ecmo_ards": ("extracorporeal", "create_vv_ecmo_ards"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod = importlib.import_module(f".{target[0]}", __name__)
        val = getattr(mod, target[1])
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


SCENARIO_REGISTRY = (
    ScenarioSpec(
        "induction_tiva",
        "TIVA induction",
        "Preoxygenate, induce with propofol and rocuronium, intubate, and start propofol-remifentanil maintenance.",
        "awake",
        "tiva",
        _lazy_builder("induction", "create_induction_tiva"),
    ),
    ScenarioSpec(
        "induction_balanced",
        "Balanced induction",
        "Preoxygenate, induce with fentanyl, propofol, and rocuronium, intubate, and start sevoflurane maintenance.",
        "awake",
        "balanced",
        _lazy_builder("induction", "create_induction_balanced"),
    ),
    ScenarioSpec(
        "emergence_tiva",
        "TIVA emergence",
        "End of surgery: reverse residual neuromuscular block, wake the patient, and extubate.",
        "steady_state",
        "tiva",
        _lazy_builder("emergence", "create_emergence", "tiva"),
    ),
    ScenarioSpec(
        "emergence_balanced",
        "Inhalational emergence",
        "End of surgery: reverse residual neuromuscular block, wash out sevoflurane, and extubate.",
        "steady_state",
        "balanced",
        _lazy_builder("emergence", "create_emergence", "balanced"),
    ),
    ScenarioSpec(
        "oxygen_supply_failure",
        "O₂ supply failure",
        "Pipeline oxygen supply fails during surgery.",
        "steady_state",
        "tiva",
        _lazy_builder("oxygen_supply", "create_oxygen_supply_failure"),
        surgery=True,
    ),
    ScenarioSpec(
        "hemorrhage_response",
        "Hemorrhage response",
        "Brisk surgical bleeding causes hypovolemic shock.",
        "steady_state",
        "tiva",
        _lazy_builder("hemorrhage", "create_hemorrhage_response"),
        surgery=True,
    ),
    ScenarioSpec(
        "anaphylaxis_response",
        "Anaphylaxis response",
        "Severe anaphylaxis after an intraoperative antibiotic infusion.",
        "steady_state",
        "tiva",
        _lazy_builder("anaphylaxis", "create_anaphylaxis_scenario"),
        surgery=True,
    ),
    ScenarioSpec(
        "sepsis_response",
        "Septic shock response",
        "Intraoperative septic shock from an intra-abdominal infection.",
        "steady_state",
        "tiva",
        _lazy_builder("sepsis", "create_sepsis_response"),
        surgery=True,
    ),
    ScenarioSpec(
        "malignant_hyperthermia",
        "Malignant hyperthermia",
        "Rising EtCO₂, tachycardia, and muscle rigidity under sevoflurane.",
        "steady_state",
        "balanced",
        _lazy_builder("malignant_hyperthermia", "create_malignant_hyperthermia"),
        surgery=True,
    ),
    ScenarioSpec(
        "cardiac_arrest",
        "Cardiac arrest",
        "Sudden ventricular fibrillation during surgery.",
        "steady_state",
        "tiva",
        _lazy_builder("cardiac_arrest", "create_cardiac_arrest"),
        surgery=True,
    ),
    ScenarioSpec(
        "failed_laryngoscopy",
        "Failed laryngoscopy",
        "Unexpected Grade III anterior airway after induction: call for help, optimize mask oxygenation, and secure via alternate technique.",
        "awake",
        "tiva",
        _lazy_builder("airway", "create_failed_laryngoscopy"),
        category="crisis",
    ),
    ScenarioSpec(
        "esophageal_intubation",
        "Esophageal intubation",
        "Decaying capnography and low VTe after blind intubation: default to immediate tube removal, reoxygenate, and re-intubate.",
        "awake",
        "tiva",
        _lazy_builder("airway", "create_esophageal_intubation"),
        category="crisis",
    ),
    ScenarioSpec(
        "right_mainstem_intubation",
        "Right mainstem ETT migration",
        "Rising airway pressures and unilateral absent breath sounds after laparoscopic Trendelenburg insufflation: increase FiO₂ and withdraw the ETT.",
        "steady_state",
        "balanced",
        _lazy_builder("airway", "create_right_mainstem_intubation"),
        surgery=True,
        position="supine",
    ),
    ScenarioSpec(
        "olv_hypoxemia",
        "One-lung ventilation (OLV) hypoxemia",
        "Thoracotomy hypoxemia under high-MAC sevoflurane and low PEEP: optimize dependent PEEP, protect HPV, and apply non-dependent O₂ CPAP.",
        "steady_state",
        "balanced",
        _lazy_builder("thoracic_embolism", "create_olv_hypoxemia"),
        surgery=True,
        arterial_line=True,
        position="left_lateral",
    ),
    ScenarioSpec(
        "tension_pneumothorax",
        "Tension pneumothorax",
        "Rising peak and plateau airway pressures with obstructive shock under N₂O: stop N₂O, decompress, and stabilize.",
        "steady_state",
        "balanced",
        _lazy_builder("thoracic_embolism", "create_tension_pneumothorax"),
        surgery=True,
        central_line=True,
    ),
    ScenarioSpec(
        "venous_air_embolism",
        "Venous air embolism (VAE)",
        "Abrupt EtCO₂ drop and shock during sitting craniotomy: deliver 100% O₂, flood field, aspirate CVC air, and support RV perfusion.",
        "steady_state",
        "balanced",
        _lazy_builder("thoracic_embolism", "create_venous_air_embolism"),
        surgery=True,
        central_line=True,
        position="sitting",
    ),
    ScenarioSpec(
        "pulmonary_embolism",
        "Massive pulmonary embolism",
        "Sudden dead-space EtCO₂ plunge and RV obstructive shock: deliver 100% O₂, support MAP, anticoagulate, and initiate rescue reperfusion.",
        "steady_state",
        "tiva",
        _lazy_builder("thoracic_embolism", "create_pulmonary_embolism"),
        surgery=True,
    ),
    ScenarioSpec(
        "cardiac_tamponade",
        "Cardiac tamponade",
        "Elevated equalized CVP, pulsus paradoxus, and RV diastolic collapse: preserve spontaneous breathing, bridge perfusion, and drain the pericardium.",
        "awake",
        "tiva",
        _lazy_builder("thoracic_embolism", "create_cardiac_tamponade"),
        category="crisis",
        arterial_line=True,
        central_line=True,
        position="supine",
    ),
    ScenarioSpec(
        "high_spinal",
        "High / total spinal",
        "Accidental intrathecal epidural top-up ascending past T4 and C4: treat hypotension/bradycardia and secure the airway.",
        "awake",
        "tiva",
        _lazy_builder("neuraxial", "create_high_spinal"),
        category="crisis",
    ),
    ScenarioSpec(
        "last_crisis",
        "Local anesthetic toxicity (LAST)",
        "Accidental intravascular bupivacaine epidural top-up: treat seizures, ventilate with 100% O₂, and give 20% lipid rescue.",
        "awake",
        "tiva",
        _lazy_builder("last_crisis", "create_last_crisis"),
        category="crisis",
    ),
    ScenarioSpec(
        "vv_ecmo_ards",
        "VV ECMO for severe ARDS",
        "Initiate and titrate venovenous ECMO for refractory ARDS hypoxemia.",
        "steady_state",
        "tiva",
        _lazy_builder("extracorporeal", "create_vv_ecmo_ards"),
        arterial_line=True,
    ),
    ScenarioSpec(
        "va_ecmo_harlequin",
        "VA ECMO differential hypoxia",
        "Recognize and treat upper-body (Harlequin) hypoxemia on peripheral femoral VA ECMO.",
        "steady_state",
        "tiva",
        _lazy_builder("extracorporeal", "create_va_ecmo_harlequin"),
        arterial_line=True,
    ),
    ScenarioSpec(
        "cpb_weaning",
        "CPB rewarming and weaning",
        "Rewarm on bypass, release the aortic cross-clamp, resume ventilation, refill the heart, and separate from CPB.",
        "steady_state",
        "tiva",
        _lazy_builder("extracorporeal", "create_cpb_weaning"),
        arterial_line=True,
    ),
    ScenarioSpec(
        "protamine_reversal",
        "Post-CPB protamine reversal",
        "Measure post-bypass ACT, reverse residual heparin slowly with protamine, and confirm ACT normalization.",
        "steady_state",
        "tiva",
        _lazy_builder("extracorporeal", "create_protamine_reversal"),
        arterial_line=True,
    ),
)

__all__ = [
    "SCENARIO_REGISTRY",
    "Scenario",
    "ScenarioSpec",
    "ScenarioStep",
    "create_anaphylaxis_scenario",
    "create_cardiac_arrest",
    "create_cardiac_tamponade",
    "create_cpb_weaning",
    "create_emergence",
    "create_esophageal_intubation",
    "create_failed_laryngoscopy",
    "create_hemorrhage_response",
    "create_high_spinal",
    "create_induction_balanced",
    "create_induction_tiva",
    "create_last_crisis",
    "create_malignant_hyperthermia",
    "create_olv_hypoxemia",
    "create_oxygen_supply_failure",
    "create_protamine_reversal",
    "create_pulmonary_embolism",
    "create_right_mainstem_intubation",
    "create_sepsis_response",
    "create_tension_pneumothorax",
    "create_va_ecmo_harlequin",
    "create_venous_air_embolism",
    "create_vv_ecmo_ards",
]
