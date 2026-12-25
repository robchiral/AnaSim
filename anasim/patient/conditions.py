"""Patient disease profiles and pregnancy factors; see docs/REFERENCES.md."""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HeartFailureProfile:
    output_factor: float = 1.0
    filling_pressure: float = 9.0  # Resting LAP, mmHg
    stiffness_factor: float = 1.0
    coupling_ratio: float = 0.0  # Ea/Ees
    tachycardia_gain: float = 0.0


# Schwartzenberg 2012, Table 2: HFrEF PCWP and Ea/Ees for both profiles.
# Westermann 2008, Tables 3 and 5, and Reddy 2023 (RAPID-HF): HFpEF EDP,
# stiffness constant, and moderate rate sensitivity (avoiding severe CO collapse
# at 100-120 bpm pacing). Output factors, HFrEF stiffness, and rate gains are calibrations.
HEART_FAILURE_PROFILES = {
    "none": HeartFailureProfile(),
    "hfref": HeartFailureProfile(output_factor=0.70, filling_pressure=25.0,
                                 stiffness_factor=2.0, coupling_ratio=3.3, tachycardia_gain=0.15),
    "hfpef": HeartFailureProfile(output_factor=0.90, filling_pressure=16.1,
                                 stiffness_factor=0.028 / 0.0098, coupling_ratio=0.58, tachycardia_gain=0.22),
}
POSITIONS = (
    "supine",
    "left_lateral",
    "right_lateral",
    "trendelenburg",
    "reverse_trendelenburg",
    "prone",
    "sitting",
)
HORIZONTAL_POSITIONS: tuple[str, ...] = (
    "supine",
    "left_lateral",
    "right_lateral",
    "trendelenburg",
    "reverse_trendelenburg",
)


def allowed_intraop_positions(
    initial_position: str,
    current_position: str | None = None,
) -> tuple[str, ...]:
    """Return clinically valid intraoperative bed positions for a surgical setup.

    Patients positioned horizontally on a standard OR table (supine, left or right
    lateral, Trendelenburg, or reverse Trendelenburg) can be tilted head-down,
    head-up, leveled supine, or rolled laterally, but cannot be moved to prone or
    sitting mid-case. Patients positioned sitting (beach chair) can be lowered to
    reverse Trendelenburg, supine, Trendelenburg, or lateral and raised back to
    sitting, but not flipped prone. Patients positioned prone can stay prone or
    be emergently flipped supine (after which horizontal table tilts are also
    available), but cannot be placed sitting.
    """
    init = initial_position.strip().lower()
    curr = init if current_position is None else current_position.strip().lower()
    if init == "sitting":
        return ("sitting", "reverse_trendelenburg", "supine", "trendelenburg", "left_lateral", "right_lateral")
    if init == "prone":
        if curr == "prone":
            return ("prone", "supine")
        return ("supine", "left_lateral", "right_lateral", "trendelenburg", "reverse_trendelenburg", "prone")
    return HORIZONTAL_POSITIONS
COPD_RESISTANCE = 7.5  # cmH2O/(L/s) inspiratory added at severity 1 (Lourens 2000; Jubran 1995)
COPD_EXPIRATORY_RESISTANCE = 18.0  # cmH2O/(L/s) dynamic expiratory collapse scaling at severity 1
# Share of anesthetized airway closure that persists after emergence. After
# upper abdominal surgery, supine FRC is 66-78% of its preoperative value
# (Putensen-Himmer 1992 at 6 h; Wahba 1975), at or below its value under
# anesthesia. The lower abdominal share (0.55) is calibrated to postoperative
# hypoxemia 2 h after lower abdominal surgery at mean age 68 (Lindberg 1992).
SURGICAL_SITE_CLOSURE = {"other": 0.0, "lower_abdominal": 0.55, "upper_abdominal": 1.0}


@dataclass(frozen=True, slots=True)
class PregnancyFactors:
    cardiac_output: float = 1.0
    blood_volume: float = 1.0
    extracellular_water: float = 1.0
    filtration: float = 1.0
    heart_rate: float = 1.0
    metabolism: float = 1.0
    frc: float = 1.0
    compliance: float = 1.0
    paco2: float = 40.0
    ph: float = 7.4
    supine_output_loss: float = 0.0
    mac_factor: float = 1.0
    propofol_c50_factor: float = 1.0
    insulin_clearance: float = 1.0
    insulin_sensitivity: float = 1.0


def pregnancy_factors(gestational_age_weeks: float) -> PregnancyFactors:
    """Maternal factors relative to the nonpregnant state; 0 weeks means no pregnancy.

    Gestational age counts from the last menstrual period, about two weeks
    before fertilization.
    """
    if (
        isinstance(gestational_age_weeks, bool)
        or not isinstance(gestational_age_weeks, (int, float))
        or not math.isfinite(gestational_age_weeks)
        or gestational_age_weeks < 0.0
        or gestational_age_weeks > 42.0
    ):
        raise ValueError("gestational_age_weeks must be finite and between 0 and 42 weeks")
    if gestational_age_weeks <= 2.0:
        return PregnancyFactors()
    fa = gestational_age_weeks - 2.0
    # Dallmann 2017 equations 19, 21, and 29 use fertilization age; normalize
    # them to their values at conception.
    co = 6.09 * math.exp(-math.exp(-0.352 * math.log(fa) + 1.36)) + 5.14
    hct = (0.000401 * fa**3 - 0.0180 * fa**2 + 0.0299 * fa + 40.1) / 100.0
    plasma = -0.0000817 * fa**3 + 0.00395 * fa**2 + 0.0000841 * fa + 2.36
    blood = (plasma / (1.0 - hct)) / (2.36 / (1.0 - 0.401))
    # The printed GFR polynomial has inconsistent units. Interpolate the
    # reported 113 to 150 mL/min rise by FA 14, then keep the reported plateau.
    filtration = 1.0 + (150.0 / 113.0 - 1.0) * min(fa / 14.0, 1.0)
    early = min(fa / 12.0, 1.0)
    late = max(0.0, min((gestational_age_weeks - 13.0) / 24.0, 1.0))
    compression = max(0.0, min((gestational_age_weeks - 20.0) / 16.0, 1.0))
    # Maternal plasma expansion (Dallmann 2017 Eq. 29) plus a calibrated 1 L of
    # late-pregnancy interstitial water relative to a 12 L nonpregnant ECF,
    # matching cesarean calcium dilution in Ansari 2025.
    extracellular = 1.0 + ((plasma - 2.36) + late) / 12.0
    # Contreras 1991: FRC 2184 mL at week 37 and 2524 mL postpartum. Heart
    # rate, metabolic rise, compensated PCO2, and the time courses are calibrations.
    return PregnancyFactors(
        cardiac_output=co / 5.14,
        blood_volume=blood,
        extracellular_water=extracellular,
        filtration=filtration,
        heart_rate=1.0 + 0.20 * early,
        metabolism=1.0 + 0.20 * fa / 38.0,
        frc=1.0 - (1.0 - 2184.0 / 2524.0) * late,
        # Marx 1970: supine term pregnancy lowers total compliance ~16% via chest-wall stiffness.
        compliance=1.0 - 0.16 * late,
        paco2=40.0 - 8.0 * early,
        ph=7.4 + 0.04 * early,
        # Humphries 2019: supine CO is 16.4% below left lateral at 35 to 38 weeks.
        supine_output_loss=0.164 * compression,
        # Gin and Chan 1994: 28% lower isoflurane MAC at 8-12 wk; scaled to full effect by 14 wk and extended across volatiles through term.
        mac_factor=1.0 - 0.28 * early,
        # Mongardon 2009 (-8.4% propofol Ce at LOC in early pregnancy) and Higuchi 2001
        # (-5% venous C50, NS): modest pregnancy propofol PD sensitization offsetting V1 expansion.
        propofol_c50_factor=1.0 - 0.085 * early - 0.015 * late,
        # Catalano 1998: insulin MCR rises +22% by 12-14 wk and +24% by 34-36 wk.
        insulin_clearance=1.0 + 0.22 * early + 0.02 * late,
        # Catalano 1991, 1992: clamp GIR/FFM falls 22% by 12-14 wk and 56% by 34-36 wk
        # with >90% clamp EGP suppression; applied across late gestation to -55% at term.
        insulin_sensitivity=1.0 - 0.55 * late,
    )
