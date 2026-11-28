"""Typed registry of cases for guided and independent practice."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .airway import create_esophageal_intubation, create_failed_laryngoscopy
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
    modules: tuple[str, ...] = ()  # Optional UI modules enabled automatically for this case


def _create_emergence_tiva() -> Scenario:
    return create_emergence("tiva")


def _create_emergence_balanced() -> Scenario:
    return create_emergence("balanced")


SCENARIO_REGISTRY = (
    ScenarioSpec(
        "induction_tiva",
        "TIVA induction",
        "Preoxygenate, induce with propofol and rocuronium, intubate, and start propofol-remifentanil maintenance.",
        "awake",
        "tiva",
        create_induction_tiva,
    ),
    ScenarioSpec(
        "induction_balanced",
        "Balanced induction",
        "Preoxygenate, induce with fentanyl, propofol, and rocuronium, intubate, and start sevoflurane maintenance.",
        "awake",
        "balanced",
        create_induction_balanced,
    ),
    ScenarioSpec(
        "emergence_tiva",
        "TIVA emergence",
        "End of surgery: reverse residual neuromuscular block, wake the patient, and extubate.",
        "steady_state",
        "tiva",
        _create_emergence_tiva,
    ),
    ScenarioSpec(
        "emergence_balanced",
        "Inhalational emergence",
        "End of surgery: reverse residual neuromuscular block, wash out sevoflurane, and extubate.",
        "steady_state",
        "balanced",
        _create_emergence_balanced,
    ),
    ScenarioSpec(
        "oxygen_supply_failure",
        "O₂ supply failure",
        "Pipeline oxygen supply fails during surgery.",
        "steady_state",
        "tiva",
        create_oxygen_supply_failure,
        surgery=True,
        modules=("gas_supply",),
    ),
    ScenarioSpec(
        "hemorrhage_response",
        "Hemorrhage response",
        "Brisk surgical bleeding causes hypovolemic shock.",
        "steady_state",
        "tiva",
        create_hemorrhage_response,
        surgery=True,
        modules=("coag_labs",),
    ),
    ScenarioSpec(
        "anaphylaxis_response",
        "Anaphylaxis response",
        "Severe anaphylaxis after an intraoperative antibiotic infusion.",
        "steady_state",
        "tiva",
        create_anaphylaxis_scenario,
        surgery=True,
    ),
    ScenarioSpec(
        "sepsis_response",
        "Septic shock response",
        "Intraoperative septic shock from an intra-abdominal infection.",
        "steady_state",
        "tiva",
        create_sepsis_response,
        surgery=True,
    ),
    ScenarioSpec(
        "malignant_hyperthermia",
        "Malignant hyperthermia",
        "Rising EtCO₂, tachycardia, and muscle rigidity under sevoflurane.",
        "steady_state",
        "balanced",
        create_malignant_hyperthermia,
        surgery=True,
    ),
    ScenarioSpec(
        "cardiac_arrest",
        "Cardiac arrest",
        "Sudden ventricular fibrillation during surgery.",
        "steady_state",
        "tiva",
        create_cardiac_arrest,
        surgery=True,
        modules=("extracorporeal",),
    ),
    ScenarioSpec(
        "failed_laryngoscopy",
        "Failed laryngoscopy",
        "Unexpected Grade III anterior airway after induction: call for help, optimize mask oxygenation, and secure via alternate technique.",
        "awake",
        "tiva",
        create_failed_laryngoscopy,
        category="crisis",
    ),
    ScenarioSpec(
        "esophageal_intubation",
        "Esophageal intubation",
        "Decaying capnography and low VTe after blind intubation: default to immediate tube removal, reoxygenate, and re-intubate.",
        "awake",
        "tiva",
        create_esophageal_intubation,
        category="crisis",
    ),
    ScenarioSpec(
        "tension_pneumothorax",
        "Tension pneumothorax",
        "Rising peak and plateau airway pressures with obstructive shock under N₂O: stop N₂O, decompress, and stabilize.",
        "steady_state",
        "balanced",
        create_tension_pneumothorax,
        surgery=True,
        modules=("crisis_procedures",),
    ),
    ScenarioSpec(
        "venous_air_embolism",
        "Venous air embolism (VAE)",
        "Abrupt EtCO₂ drop and shock during sitting craniotomy: deliver 100% O₂, flood field, aspirate CVC air, and support RV perfusion.",
        "steady_state",
        "balanced",
        create_venous_air_embolism,
        surgery=True,
        modules=("crisis_procedures",),
    ),
    ScenarioSpec(
        "pulmonary_embolism",
        "Massive pulmonary embolism",
        "Sudden dead-space EtCO₂ plunge and RV obstructive shock: deliver 100% O₂, support MAP, anticoagulate, and initiate rescue reperfusion.",
        "steady_state",
        "tiva",
        create_pulmonary_embolism,
        surgery=True,
        modules=("crisis_procedures", "coag_labs"),
    ),
    ScenarioSpec(
        "high_spinal",
        "High / total spinal",
        "Accidental intrathecal epidural top-up ascending past T4 and C4: treat hypotension/bradycardia and secure the airway.",
        "awake",
        "tiva",
        create_high_spinal,
        category="crisis",
        modules=("neuraxial",),
    ),
    ScenarioSpec(
        "last_crisis",
        "Local anesthetic toxicity (LAST)",
        "Accidental intravascular bupivacaine epidural top-up: treat seizures, ventilate with 100% O₂, and give 20% lipid rescue.",
        "awake",
        "tiva",
        create_last_crisis,
        category="crisis",
        modules=("neuraxial",),
    ),
    ScenarioSpec(
        "vv_ecmo_ards",
        "VV ECMO for severe ARDS",
        "Initiate and titrate venovenous ECMO for refractory ARDS hypoxemia.",
        "steady_state",
        "tiva",
        create_vv_ecmo_ards,
        modules=("extracorporeal", "coag_labs"),
    ),
    ScenarioSpec(
        "va_ecmo_harlequin",
        "VA ECMO differential hypoxia",
        "Recognize and treat upper-body (Harlequin) hypoxemia on peripheral femoral VA ECMO.",
        "steady_state",
        "tiva",
        create_va_ecmo_harlequin,
        modules=("extracorporeal", "coag_labs"),
    ),
    ScenarioSpec(
        "cpb_weaning",
        "CPB rewarming and weaning",
        "Rewarm on bypass, release the aortic cross-clamp, resume ventilation, refill the heart, and separate from CPB.",
        "steady_state",
        "tiva",
        create_cpb_weaning,
        modules=("extracorporeal", "coag_labs"),
    ),
    ScenarioSpec(
        "protamine_reversal",
        "Post-CPB protamine reversal",
        "Measure post-bypass ACT, reverse residual heparin slowly with protamine, and confirm ACT normalization.",
        "steady_state",
        "tiva",
        create_protamine_reversal,
        modules=("extracorporeal", "coag_labs"),
    ),
)

__all__ = [
    "SCENARIO_REGISTRY",
    "Scenario",
    "ScenarioSpec",
    "ScenarioStep",
    "create_anaphylaxis_scenario",
    "create_cardiac_arrest",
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
    "create_oxygen_supply_failure",
    "create_protamine_reversal",
    "create_pulmonary_embolism",
    "create_sepsis_response",
    "create_tension_pneumothorax",
    "create_va_ecmo_harlequin",
    "create_venous_air_embolism",
    "create_vv_ecmo_ards",
]
