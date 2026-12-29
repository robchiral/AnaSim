"""Shared physiologic and numerical constants."""

from dataclasses import dataclass


class RecordingError(RuntimeError):
    """A recording could not be started, written, flushed, or closed."""


HR_MIN = 10.0  # bpm
HR_MAX = 220.0  # bpm
MIN_DT_S = 1e-6  # Minimum supported positive step or sample interval (s)
MAX_SIMULATION_TIME_S = 12.0 * 3600.0  # Maximum simulation duration per session (12 simulated hours)
MAX_INFUSION_RATE_INTERNAL = 1e5  # Upper safety cap on model-unit infusion rate (/s)
CIRCULATION_LIMIT_FRACTION = 0.3  # Below this share of resting CO, drug transport is flow-limited.
BLOOD_VOLUME_MIN = 500.0  # mL

ARREST_HR_BPM = 10.0
# PEA: negligible forward flow and pulse pressure with an organized rhythm.
ARREST_CO_L_MIN = 0.3
ARREST_PULSE_PRESSURE_MMHG = 5.0
ARREST_MAP_MMHG = 20.0
PULSELESS_VT_MAP_MMHG = 25.0
ARREST_CONFIRM_S = 15.0

APL_DEFAULT_CMH2O = 0.0  # Fully open
APL_RANGE_CMH2O = (0.0, 70.0)
O2_FLUSH_FLOW_L_MIN = 45.0  # L/min pure O2 bypassing vaporizer (ISO 80601-2-13: 25-75 L/min)
O2_FLUSH_DURATION_S = 1.5  # s per button press (~1.1 L pulse)

CMH2O_TO_MMHG = 0.7356

# Spontaneous rates below 2 breaths/min or tidal volumes below 100 mL count as apnea.
RR_APNEA_THRESHOLD = 2.0
VT_MIN = 100.0  # mL; smaller breaths count as apnea

# Hill function guards.
HILL_EPSILON = 1e-12
GAMMA_MAX = 20.0
CONCENTRATION_RATIO_SATURATION = 100.0

# Metabolic rate (VO2/VCO2) changes about 7% per °C around 37 °C.
TEMP_METABOLIC_COEFFICIENT = 0.93
# Calibrated 10% TPR rise per °C below the vasoconstriction threshold (cold vasoconstriction; Frank 1997).
TEMP_TPR_COEFFICIENT = 0.10

# Shivering starts near 35.8 °C when awake (~0.7-1.0 °C below vasoconstriction;
# Kurz 1995b, 1995c), is suppressed by anesthetics and opioids, and can raise metabolic
# rate 3-4 times.
SHIVER_BASE_THRESHOLD = 35.8
SHIVER_DEPTH_DROP_MAX = 2.0
SHIVER_REMI_DROP_MAX = 0.8
SHIVER_DELTA_FULL = 1.3
SHIVER_BIS_ON = 60.0
SHIVER_BIS_FULL = 80.0
SHIVER_MAX_MULTIPLIER = 3.0
SHIVER_TAU_ON = 30.0
SHIVER_TAU_OFF = 90.0

@dataclass(frozen=True)
class AirwayTuning:
    """Airway complication parameters."""

    # Laryngospasm onset and offset time constants (s).
    laryngospasm_tau_on: float = 1.0
    laryngospasm_tau_off: float = 8.0
    # Added resistance at full severity, cmH2O/(L/s).
    upper_resistance_gain: float = 40.0
    bronch_resistance_gain: float = 20.1
    # Epinephrine bronchodilation (Larsson 1985); C50 and maximum are calibrated.
    epi_bronchodilation_c50: float = 1.0  # ng/mL
    epi_bronchodilation_max: float = 0.9
    vent_efficiency_bronch_weight: float = 0.5
    vent_efficiency_upper_weight: float = 0.2
    vent_efficiency_min: float = 0.1
    capno_obstruction_upper_weight: float = 1.0
    capno_obstruction_bronch_weight: float = 0.7
    vq_mismatch_bronch_weight: float = 0.85
    vq_mismatch_upper_weight: float = 0.0

    # Upper-airway obstruction at full loss of consciousness without an ETT or
    # positive pressure. Scales with LOC because collapsibility rises abruptly
    # there (Hillman 2009); partial because closing pressure reaches only about
    # +1.4 cmH2O at deep propofol (Eastwood 2005).
    unsupported_collapse_max: float = 0.4
    # Lateral decubitus lowers passive pharyngeal closing pressure by ~3 cmH2O
    # at both retropalatal and retroglossal sites (paralyzed OSA patients,
    # Isono 2002 Table 2); 0.45 is a calibrated unsupported-collapse multiplier.
    lateral_collapse_multiplier: float = 0.45
    # Airway pressure that fully relieves this collapse (calibrated).
    collapse_relief_pressure: float = 5.0  # cmH2O
    # Bouvet 2014: gastric insufflation rises near 15-20 cmH2O during facemask
    # ventilation; external leak above 20 cmH2O (and 24 cmH2O with two-handed hold)
    # is a simulator calibration.
    mask_seal_pressure: float = 20.0  # cmH2O at full seal
    two_hand_seal_pressure: float = 24.0  # cmH2O with two-handed jaw thrust
    # Calibrated second-generation supraglottic airway oropharyngeal leak pressure.
    sga_seal_pressure: float = 28.0  # cmH2O
    # Calibrated added airway resistance for a 6.0 mm cuffed eFONA tube (tube size: Ahmad 2026).
    fona_resistance_add: float = 3.0  # cmH2O/(L/s)
    mask_overpressure_leak: float = 0.5


@dataclass(frozen=True)
class ThermalTuning:
    """Heat balance parameters."""

    ambient_temp_c: float = 20.0
    # Matsukawa 1995a: core temperature fell 1.6 °C in the first hour of
    # propofol-fentanyl anesthesia (81% redistribution) and 2.8 °C by 3 h, as
    # redistribution continued and heat production fell a third. Fitted at
    # propofol 3.5 mcg/mL with the metabolic reduction below. Conductance is at
    # full depth and 1.9 m² BSA; awake heat loss matches heat production.
    anesthetized_conductance_w_per_c: float = 5.3
    redistribution_core_drop_c: float = 2.0  # At full depth
    redistribution_tau_s: float = 2800.0
    bair_hugger_gain_w_per_c: float = 10.6
    # Saturates forced-air convective transfer across large air-to-core gradients so
    # 38 °C maintenance matches draped OR balance while 43 °C avoids 3-hour overheating
    # (Hynson and Sessler 1992; Just 1993; Giesbrecht 1994).
    bair_hugger_sat_delta_c: float = 3.5
    # Assumed; removes about 350 W at 39 °C, falling to zero at temp_min_c.
    surface_cooling_w_per_c: float = 25.0
    # Normothermic GA metabolic drop (~25.6% at 36 °C; Jakobsson 2019: -21% to -25%).
    metabolic_reduction_max: float = 0.2
    # Propofol Ce (mcg/mL) for full thermoregulatory redistribution (Matsukawa 1995a).
    depth_propofol_scale: float = 4.0
    # Surgical propofol Ce (mcg/mL) for full metabolic suppression (matches 1 MAC volatile; extended from Jakobsson 2019).
    metabolic_propofol_scale: float = 3.0
    specific_heat_j_kg_k: float = 3470.0
    temp_min_c: float = 25.0
    temp_max_c: float = 42.0


CPB_REPERFUSION_FLOW_L_MIN = 0.20  # Minimum arterial pump flow to trigger post-unclamp reperfusion rhythm roll
