import math
from dataclasses import dataclass, field

from .conditions import (
    COPD_RESISTANCE,
    HEART_FAILURE_PROFILES,
    POSITIONS,
    SURGICAL_SITE_CLOSURE,
    PregnancyFactors,
    pregnancy_factors,
)
from .domain import (
    AGE_RANGE_YEARS,
    BASELINE_GLUCOSE_RANGE_MG_DL,
    BMI_RANGE_KG_M2,
    COPD_SEVERITY_RANGE,
    CORONARY_FLOW_RESERVE_RANGE,
    CREATININE_CLEARANCE_RANGE_ML_MIN,
    GESTATIONAL_AGE_RANGE_WEEKS,
    HEIGHT_RANGE_CM,
    HEMATOCRIT_RANGE,
    HEMOGLOBIN_RANGE_G_DL,
    HEPATIC_FUNCTION_RANGE,
    RENAL_FUNCTION_RANGE,
    WEIGHT_RANGE_KG,
    bounded_number,
    janmahasatian_ffm,
)
from .variability import TYPICAL, PatientVariability


@dataclass
class Patient:
    """Patient demographics and baseline physiology."""

    age: float = 40.0
    # kg; the pre-pregnancy weight during pregnancy, since the gestational
    # factors already include the pregnancy's own mass and volume changes.
    weight: float = 70.0
    height: float = 170.0
    sex: str = "male"
    baseline_temp: float = 37.0
    baseline_hb: float = 13.5
    baseline_hct: float | None = None
    baseline_glucose: float | None = None  # mg/dL; None resolves to 150 in T2D, else 90
    renal_function: float = 1.0
    creatinine_clearance_ml_min: float | None = None
    hepatic_function: float = 1.0
    coronary_flow_reserve: float = 5.0
    heart_failure: str = "none"
    aortic_stenosis: bool = False
    pulmonary_hypertension: bool = False
    chronic_acei_arb: bool = False
    chronic_beta_blocker: bool = False
    copd_severity: float = 0.0
    type2_diabetes: bool = False
    surgical_site: str = "other"
    gestational_age_weeks: float = 0.0
    position: str = "supine"  # Starting patient position
    pregnancy: PregnancyFactors = field(init=False)
    renal_status: str = field(init=False)
    hepatic_status: str = field(init=False)

    baseline_hr: float = 70.0
    baseline_map: float = 90.0
    baseline_rr: float = 12.0
    baseline_vt: float | None = None  # mL; None follows CO2 production and dead space

    bmi: float = field(init=False)
    bsa: float = field(init=False)
    # Set by the engine when the session samples an individual patient.
    variability: PatientVariability = field(default=TYPICAL, init=False, repr=False)

    def __post_init__(self):
        self._validate_demographics()
        self._calculate_metrics()
        self._validate_body_composition()
        self._validate_conditions()
        self._validate_organ_function()

    def _validate_demographics(self):
        """Normalize categorical values and enforce supported numeric inputs."""
        self.age = bounded_number("age", self.age, *AGE_RANGE_YEARS, unit="years")
        self.weight = bounded_number("weight", self.weight, *WEIGHT_RANGE_KG, unit="kg")
        self.height = bounded_number("height", self.height, *HEIGHT_RANGE_CM, unit="cm")

        if not isinstance(self.sex, str):
            raise ValueError("sex must be 'male' or 'female'")
        self.sex = self.sex.strip().lower()
        if self.sex not in ("male", "female"):
            raise ValueError("sex must be 'male' or 'female'")

        self.baseline_hr = bounded_number("baseline_hr", self.baseline_hr, 10.0, 220.0, unit="bpm")
        self.baseline_map = bounded_number("baseline_map", self.baseline_map, 20.0, 200.0, unit="mmHg")
        self.baseline_rr = bounded_number("baseline_rr", self.baseline_rr, 0.0, 60.0, unit="breaths/min")
        if self.baseline_vt is not None:
            self.baseline_vt = bounded_number("baseline_vt", self.baseline_vt, 50.0, 2000.0, unit="mL")
        self.baseline_temp = bounded_number(
            "baseline_temp", self.baseline_temp, 25.0, 42.0, unit="°C"
        )
        self.baseline_hb = bounded_number(
            "baseline_hb", self.baseline_hb, *HEMOGLOBIN_RANGE_G_DL, unit="g/dL"
        )
        expected_hct = 0.03 * self.baseline_hb
        if self.baseline_hct is None:
            self.baseline_hct = expected_hct
        else:
            self.baseline_hct = bounded_number(
                "baseline_hct", self.baseline_hct, *HEMATOCRIT_RANGE
            )
            if abs(self.baseline_hct - expected_hct) > 0.12:
                raise ValueError(
                    f"baseline_hb={self.baseline_hb:.1f} g/dL and "
                    f"baseline_hct={self.baseline_hct:.2f} are grossly inconsistent"
                )

    def _calculate_metrics(self):
        """Derive BMI and BSA (Du Bois)."""
        self.bmi = self.weight / ((self.height / 100.0) ** 2)
        self.bsa = 0.007184 * (self.weight**0.425) * (self.height**0.725)

    def _validate_body_composition(self):
        """Reject weight and height combinations outside the supported BMI range."""
        minimum, maximum = BMI_RANGE_KG_M2
        # Accept boundary entries that round, such as 173.4 kg at 170 cm.
        if not minimum - 1e-10 <= self.bmi <= maximum + 1e-10:
            bmi_text = (
                f"{self.bmi:.3f}"
                if (abs(self.bmi - minimum) < 0.05 or abs(self.bmi - maximum) < 0.05)
                else f"{self.bmi:.1f}"
            )
            raise ValueError(
                f"bmi derived from weight and height must be between {minimum:g} "
                f"and {maximum:g} kg/m²; got {bmi_text}"
            )

    def _validate_organ_function(self):
        """Validate organ-function inputs, reconcile creatinine clearance, and set status labels."""
        self.renal_function = bounded_number(
            "renal_function", self.renal_function, *RENAL_FUNCTION_RANGE
        )
        if self.creatinine_clearance_ml_min is not None:
            self.creatinine_clearance_ml_min = bounded_number(
                "creatinine_clearance_ml_min", self.creatinine_clearance_ml_min,
                *CREATININE_CLEARANCE_RANGE_ML_MIN, unit="mL/min",
            )
            normal_crcl = self._baseline_creatinine_clearance() * self.pregnancy.filtration
            lo, hi = RENAL_FUNCTION_RANGE
            inferred = min(hi, max(lo, self.creatinine_clearance_ml_min / normal_crcl))
            if self.renal_function == 1.0:
                self.renal_function = inferred
            elif abs(self.renal_function - inferred) > 0.45:
                raise ValueError(
                    f"renal_function={self.renal_function:.2f} and "
                    f"creatinine_clearance_ml_min={self.creatinine_clearance_ml_min:.1f} mL/min "
                    "are grossly inconsistent"
                )
        self.hepatic_function = bounded_number(
            "hepatic_function", self.hepatic_function, *HEPATIC_FUNCTION_RANGE
        )
        if self.renal_function >= 0.9:
            self.renal_status = "Normal"
        elif self.renal_function >= 0.7:
            self.renal_status = "Mild"
        elif self.renal_function >= 0.5:
            self.renal_status = "Moderate"
        else:
            self.renal_status = "Severe"

        if self.hepatic_function >= 0.95:
            self.hepatic_status = "Normal"
        elif self.hepatic_function >= 0.8:
            self.hepatic_status = "Mild"
        elif self.hepatic_function >= 0.6:
            self.hepatic_status = "Moderate"
        else:
            self.hepatic_status = "Severe"

    def _validate_conditions(self):
        """Enforce supported disease profiles and pregnancy inputs."""
        self.coronary_flow_reserve = bounded_number(
            "coronary_flow_reserve", self.coronary_flow_reserve, *CORONARY_FLOW_RESERVE_RANGE
        )
        self.copd_severity = bounded_number("copd_severity", self.copd_severity, *COPD_SEVERITY_RANGE)
        if not isinstance(self.heart_failure, str) or self.heart_failure not in HEART_FAILURE_PROFILES:
            raise ValueError("heart_failure must be 'none', 'hfref', or 'hfpef'")
        for flag_name in (
            "aortic_stenosis",
            "pulmonary_hypertension",
            "chronic_acei_arb",
            "chronic_beta_blocker",
            "type2_diabetes",
        ):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be a boolean")
        if self.baseline_glucose is None:
            self.baseline_glucose = 150.0 if self.type2_diabetes else 90.0
        else:
            self.baseline_glucose = bounded_number(
                "baseline_glucose", self.baseline_glucose, *BASELINE_GLUCOSE_RANGE_MG_DL, unit="mg/dL"
            )
        if not isinstance(self.surgical_site, str) or self.surgical_site not in SURGICAL_SITE_CLOSURE:
            raise ValueError("surgical_site must be 'other', 'lower_abdominal', or 'upper_abdominal'")
        if not isinstance(self.position, str) or self.position not in POSITIONS:
            allowed = ", ".join(repr(p) for p in POSITIONS)
            raise ValueError(f"position must be one of {allowed}")
        minimum, maximum = GESTATIONAL_AGE_RANGE_WEEKS
        weeks = bounded_number("gestational_age_weeks", self.gestational_age_weeks, 0.0, maximum, unit="weeks")
        if weeks and (self.sex != "female" or weeks < minimum or self.age > 55.0):
            raise ValueError(
                f"gestational_age_weeks must be 0, or {minimum:g} to {maximum:g} weeks in a female patient aged <= 55"
            )
        self.gestational_age_weeks = weeks
        self.pregnancy = pregnancy_factors(weeks)

    def predicted_body_weight(self) -> float:
        """Devine predicted body weight (kg), which tracks lung size."""
        return (50.0 if self.sex == "male" else 45.5) + 0.91 * (self.height - 152.4)

    def lean_weight_kg(self) -> float:
        """Lean-scaled equivalent body weight (kg) from Janmahasatian FFM (Ingrande and Lemmens 2010).

        Equals actual weight when BMI <= 27 kg/m^2; above BMI 27 adds only the
        excess Janmahasatian fat-free mass above the BMI 27 reference weight.
        """
        ref_w = 27.0 * (self.height / 100.0) ** 2
        if self.weight <= ref_w:
            return self.weight
        male = self.sex == "male"
        ref_ffm = janmahasatian_ffm(ref_w, self.height, male)
        actual_ffm = janmahasatian_ffm(self.weight, self.height, male)
        return ref_w + max(0.0, actual_ffm - ref_ffm)

    @staticmethod
    def bmr_age_factor(age: float) -> float:
        """Pontzer 2021 / Henry 2005 adult metabolic age factor (flat ages 20-60, -0.7%/yr above 60)."""
        return max(0.50, 1.0 - 0.007 * max(0.0, age - 60.0))

    @staticmethod
    def mifflin_bmr_scale(age: float, weight: float, height: float, sex: str) -> float:
        """Adult resting energy expenditure relative to a 40 yr, 70 kg, 170 cm male (1570 kcal/d).

        Uses Mifflin-St Jeor Eq. 3 (Mifflin 1990; Frankenfield 2005, 2013; Weijs 2008; Cioffi 2021)
        on the age 20-60 adult plateau with a -0.7%/yr decline above 60 (Pontzer 2021; Henry 2005).
        """
        age_f = bounded_number("age", age, *AGE_RANGE_YEARS, unit="years")
        weight_f = bounded_number("weight", weight, *WEIGHT_RANGE_KG, unit="kg")
        height_f = bounded_number("height", height, *HEIGHT_RANGE_CM, unit="cm")
        if not isinstance(sex, str):
            raise ValueError("sex must be 'male' or 'female'")
        sex_norm = sex.strip().lower()
        if sex_norm not in ("male", "female"):
            raise ValueError("sex must be 'male' or 'female'")
        sex_offset = 5.0 if sex_norm == "male" else -161.0
        ree_adult_kcal_day = 9.99 * weight_f + 6.25 * height_f - 4.92 * 40.0 + sex_offset
        age_factor = Patient.bmr_age_factor(age_f)
        return max(0.25, (ree_adult_kcal_day * age_factor) / 1570.0)

    def bmr_scale(self) -> float:
        """Resting basal metabolic rate multiplier relative to a 40 yr, 70 kg, 170 cm male."""
        return self.mifflin_bmr_scale(self.age, self.weight, self.height, self.sex)

    def respiratory_compliance(self) -> float:
        """Static respiratory-system compliance (L/cmH2O) anesthetized and supine at PEEP 5.

        It grows with lung size and falls exponentially with BMI (Pelosi 1998).
        Exponents come from VitalDB recordings; the constant gives the recorded
        plateau compliance once AnaSim's tissue viscoelasticity is included. See
        docs/REFERENCES.md#ventilator-waveforms. Above BMI 32, the VitalDB fit
        gives way to Pelosi's saturating curve. The COPD rise is a calibration.
        """
        bmi = min(self.bmi, 32.0)
        apparent = 0.0484 * (self.predicted_body_weight() / 60.0) ** 0.69 * math.exp(-0.0230 * (bmi - 23.0))
        if self.bmi > 32.0:
            # Pelosi 1998's ZEEP curve saturates more gently at PEEP 5 because moderate PEEP
            # reopens obese dependent airways (Pelosi 1999 Table 2); LungAeration adds the
            # remaining ZEEP small-airway closure drop below PEEP 5.
            apparent *= (233.3 * math.exp(-0.086 * self.bmi) + 75.0) / (233.3 * math.exp(-0.086 * 32.0) + 75.0)
        return 1.09 * apparent * (1.0 + 0.15 * self.copd_severity) * self.pregnancy.compliance

    def functional_residual_capacity(self) -> float:
        """Supine FRC (L), scaled by lung size, sex, BMI, COPD, and pregnancy.

        BMI follows Pelosi 1998 (saturating above 32); female supine scale 0.85 matches
        Edmark 2003 (~1.8-1.9 L vs ~2.5 L in men, Hedenstierna and Edmark 2015).
        """
        sex_factor = 0.85 if self.sex == "female" else 1.0
        frc = (
            2.5
            * sex_factor
            * (self.predicted_body_weight() / 65.0) ** 0.8
            * math.exp(-0.04 * (min(self.bmi, 32.0) - 24.0))
        )
        if self.bmi > 32.0:
            frc *= (11.97 * math.exp(-0.096 * self.bmi) + 0.46) / (11.97 * math.exp(-0.096 * 32.0) + 0.46)
        return frc * (1.0 + self.copd_severity) * self.pregnancy.frc

    def intrinsic_airway_resistance(self) -> float:
        """Patent native upper- and lower-airway linear resistance (K1), cmH2O/(L/s).

        Supraglottic airways bypass nasal/pharyngeal resistance and avoid narrow-lumen
        endotracheal tube turbulence and tracheal reflex bronchomotor tone (Berry 1999;
        Wright 1989; Guttmann 1993; Jonson 1993); the BMI slope above 32 follows Pelosi 1998.
        """
        return 10.0 + 0.23 * max(0.0, self.bmi - 32.0) + COPD_RESISTANCE * self.copd_severity

    def device_rohrer_k2(self, airway: str = "ETT") -> tuple[float, float]:
        """Inspiratory and expiratory Rohrer quadratic device coefficients (K2I, K2E), cmH2O/(L/s)^2.

        Anchored to Wright 1989 Table 1 dynamic two-term Rohrer fits (8.0-8.5 mm ID
        male, 7.0-7.5 mm ID female, 6.0 mm ID cricothyrotomy) with Guttmann 1993
        inspiratory-to-expiratory expansion asymmetry and Berry 1999 LMA measurements.
        Native unintubated airways (NONE, MASK) have no artificial tube (0.0, 0.0).
        """
        mode = airway.strip().upper()
        if mode == "ETT":
            return (2.4, 2.0) if self.sex == "male" else (3.2, 2.7)
        if mode == "SGA":
            return (0.8, 0.8)
        if mode == "FONA":
            return (7.9, 6.8)
        return (0.0, 0.0)

    def airway_resistance(self, flow_l_s: float = 0.38, airway: str = "ETT") -> float:
        """Effective inspiratory airway and device resistance at flow_l_s, cmH2O/(L/s)."""
        mode = airway.strip().upper()
        r_lin = self.intrinsic_airway_resistance()
        if mode == "ETT":
            r_lin = max(1.0, r_lin - 0.95)
        elif mode == "SGA":
            r_lin = max(1.0, r_lin - 4.5)
        elif mode == "FONA":
            r_lin = max(1.0, r_lin) + 3.0
        k2_insp, _ = self.device_rohrer_k2(mode)
        return r_lin + k2_insp * abs(flow_l_s)

    def max_inspiratory_pressure(self) -> float:
        """Unfatigued maximal inspiratory pressure from FRC (cmH2O).

        Age and sex scaling is anchored to FRC measurements (García-Río 2007)
        and RV reference equations converted by the ~16% RV-to-FRC offset
        (Evans and Whitelaw 2009; Lista-Paz 2023), with steeper decline above
        age 60 and a conservative HFrEF reduction (Hughes 1999).
        """
        age_over_60 = max(0.0, self.age - 60.0)
        if self.sex == "male":
            pimax = 112.0 - 0.30 * self.age - 0.45 * age_over_60
        else:
            pimax = 93.0 - 0.30 * self.age - 0.35 * age_over_60
        if self.heart_failure == "hfref":
            pimax *= 0.85
        return max(35.0, pimax)

    @property
    def cardiac_output_factor(self) -> float:
        """Resting cardiac output relative to a healthy nonpregnant adult."""
        return HEART_FAILURE_PROFILES[self.heart_failure].output_factor * self.pregnancy.cardiac_output

    @property
    def renal_clearance_factor(self) -> float:
        """Renal function scaled by the rise in filtration during pregnancy."""
        return self.renal_function * self.pregnancy.filtration

    def _baseline_creatinine_clearance(self) -> float:
        """Nonpregnant baseline creatinine clearance (mL/min), unified with lean body size.

        Follows Kleijn 2011's adult age imputation (``183 - 1.34 * age``, equal to
        129.4 mL/min at age 40) scaled allometrically by lean weight
        (``(lean_weight_kg / 70)^0.75``) so that ``creatinine_clearance()``,
        ``_validate_organ_function()``, and ``FurosemidePK`` share one reference and
        round-trip consistently with ``renal_function``.
        """
        return max(1.0, (183.0 - 1.34 * self.age) * ((self.lean_weight_kg() / 70.0) ** 0.75))

    def creatinine_clearance(self) -> float:
        """Absolute creatinine clearance (mL/min) for renally cleared drug models.

        A supplied measurement already includes renal and pregnancy effects.
        Otherwise uses the lean-weight, sex, and age baseline scaled by renal
        function and pregnancy filtration, clamped to Kleijn 2011's valid range.
        """
        if self.creatinine_clearance_ml_min is not None:
            return self.creatinine_clearance_ml_min
        lo, hi = CREATININE_CLEARANCE_RANGE_ML_MIN
        return min(hi, max(lo, self._baseline_creatinine_clearance() * self.renal_clearance_factor))

    def estimate_blood_volume(self) -> float:
        """Estimate total blood volume in mL using Nadler's formula."""
        h_m = self.height / 100.0

        if self.sex == "male":
            vol_l = 0.3669 * (h_m**3) + 0.03219 * self.weight + 0.6041
        else:
            vol_l = 0.3561 * (h_m**3) + 0.03308 * self.weight + 0.1833

        return vol_l * 1000.0 * self.pregnancy.blood_volume
