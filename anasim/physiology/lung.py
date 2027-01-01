"""Pressure history, aeration, and the static pressure-volume relation."""

import math
from typing import ClassVar

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.conditions import SURGICAL_SITE_CLOSURE
from anasim.patient.domain import finite_number
from anasim.patient.patient import Patient

_R20 = 36.0 + (20.0 ** 3) / 1400.0
_R20_HEADROOM = 65.0 - _R20


def airway_closure_low_vq(patient: Patient) -> float:
    """Anesthetized cyclic dependent-airway closure low-V/Q perfusion fraction.

    Matches Gunnarsson 1991's age slope, Rothen 1998's BMI slope through BMI 32,
    and continued cyclic closure above BMI 32 (Hedenstierna 2020 Fig. 4;
    Santesson 1976; Pelosi 1998), attenuated by COPD hyperinflation (Ora 2009).
    """
    ob_copd_keep = 1.0 - patient.copd_severity
    bmi_below25 = min(patient.bmi, 25.0) - 25.0
    bmi_25_32 = max(0.0, min(patient.bmi, 32.0) - 25.0)
    bmi_32_50 = max(0.0, min(patient.bmi, 50.0) - 32.0) * ob_copd_keep
    return max(
        0.0,
        0.00215 * max(0.0, patient.age - 30.0)
        + 0.0025 * bmi_below25
        + 0.0040 * bmi_25_32
        + 0.0014 * bmi_32_50,
    )


def airway_opening_pressure_cmh2o(patient: Patient) -> float:
    """End-expiratory pressure (cmH2O) that holds closing small airways open.

    Anchored at 6.0 cmH2O for BMI <= 25 (Hedenstierna and McCarthy 1980;
    Hedenstierna and Edmark 2015 6-8 cmH2O rule of thumb; Bergman and Tien 1983).
    """
    return 6.0 + 0.45 * max(0.0, patient.bmi - 25.0)


class LungAeration:
    """Aeration, atelectatic shunt, and alveolar flooding.

    Pressure and timing follow Rothen 1993, 1999 and Bates and Irvin 2002.
    BMI shifts, perfusion, and timing away from 40 cmH2O are approximations.
    Most FRC loss reflects diaphragm displacement (Hedenstierna and Edmark 2015).
    After a preoxygenated induction without PEEP, shunt averages about 5%
    (Gunnarsson 1991 4.8%, Tokics 1996 5.0%, Rothen 1995 6.5%). Atelectasis
    persists early after emergence (Benoît 2002) and clears over hours to days
    of awake unintubated breathing (Strandberg 1986; Eichenberger 2002). Lung
    water above 3 mL/kg floods alveoli. PEEP 13 vs 3 cmH2O reduced shunt and
    alveolar flooding by about 70% in canine pulmonary edema (Malo 1984).
    """

    INTERVAL = 0.1  # s; independent of the engine's outer step
    REFERENCE_RECRUITED = 0.9  # Compliance calibration at PEEP 5 under anesthesia
    MIN_RECRUITED = 0.65  # Maximum modeled aeration loss under anesthesia
    ATELECTASIS_SHUNT = 0.2  # Perfusion per unit of atelectatic fraction
    INDUCTION_ATELECTASIS = 0.25  # Left by preoxygenation and apnea at induction
    OPENING_WIDTH = 4.5  # cmH2O; logistic pressure response, Rothen 1993
    OPENING_RATE = 1.0 / 2.6  # /s; CT reopening time constant at 40 cmH2O, Rothen 1999
    # Low-pressure reversible small-airway / poorly-aerated compartment
    # (Pelosi 1999 P_flex,L; Maisch 2008 pre-RM PEEP compliance gain; Reinius 2009
    # poorly-aerated -500..-100 HU shift without clearing dense CT atelectasis;
    # Bates and Irvin 2002 separate static opening > closing pressures).
    SMALL_AIRWAY_OPEN_PRESSURE = 14.5  # cmH2O; inspiratory reopening threshold
    SMALL_AIRWAY_OPEN_WIDTH = 1.1  # cmH2O; logistic slope across ZEEP-to-PEEP5 plateau
    SMALL_AIRWAY_CLOSE_PRESSURE = 5.0  # cmH2O; end-expiratory closure threshold
    SMALL_AIRWAY_OPEN_RATE = 0.30  # /s above opening pressure
    SMALL_AIRWAY_CLOSE_RATE = 0.019  # /s at zero distending pressure
    SMALL_AIRWAY_COMPLIANCE_WEIGHT = 0.21  # Compliance share in normal-BMI adults
    # Gas-dependent absorption collapse at end-expiratory pressure (Rothen 1995; Neumann 1999; Edmark 2003, 2011; Akça 1999).
    ABSORPTION_RATE = 0.010  # /s at zero end-expiratory pressure without inert gas
    INERT_GAS_PROTECTION = 8.0  # Aggregate inert-gas splinting exponent
    # Reversible high-FiO2 conversion of closing low-V/Q units into true shunt
    # (Dantzker 1975; Lundh and Hedenstierna 1984: FiO2 0.53 -> 0.85 raised shunt 7 -> 10%).
    CLOSURE_SHUNT_MAX_FRAC = 0.75
    CLOSURE_SHUNT_FN2_MID = 0.15
    CLOSURE_SHUNT_FN2_WIDTH = 0.08
    CLOSURE_SHUNT_TAU_ON = 600.0  # s
    CLOSURE_SHUNT_TAU_OFF = 600.0  # s
    CLOSURE_SHUNT_TAU_OPEN = 180.0  # s, faster clearance when PEEP >= opening pressure or awake
    _CLOSURE_SIG0 = 1.0 / (1.0 + math.exp(-CLOSURE_SHUNT_FN2_MID / CLOSURE_SHUNT_FN2_WIDTH))
    # Reversible high-FiO2 absorption shunt in dependent low-V/Q units under general anesthesia
    # (Dantzker 1975; Rothen 1995; Edmark 2003; Gunnarsson 1991; Hedenstierna 2020).
    HYPEROX_SHUNT_MAX = 0.060
    HYPEROX_FN2_MID = 0.34
    HYPEROX_FN2_WIDTH = 0.08
    HYPEROX_PEEP_REF = 12.0
    HYPEROX_TAU_ON = 900.0  # s
    HYPEROX_TAU_OFF = 600.0  # s
    HYPEROX_TAU_OPEN = 180.0  # s, faster clearance on emergence
    _HYPEROX_SIG0 = 1.0 / (1.0 + math.exp(-HYPEROX_FN2_MID / HYPEROX_FN2_WIDTH))
    # Gas-independent compressive recollapse above BMI 30 when end-expiratory pressure falls below
    # closing pressure (Reinius 2009; Talab 2009; Santesson 1976; Eichenberger 2002; Hedenstierna 2020).
    OBESITY_COLLAPSE_RATE = 0.0055  # /s at full closing-pressure deficit
    OBESITY_COMPRESSION_SHARE = 0.68  # Gas-independent share of max_atelectatic
    OBESITY_COMPRESSION_ONSET_DEFICIT = 0.22  # End-expiratory deficit threshold for recollapse
    OBESITY_COMPRESSION_SAT_DEFICIT = 0.70  # Deficit fraction for full dependent compression
    FLOOD_ONSET = 3.0  # mL/kg lung water above normal
    FLOOD_SLOPE = 0.05  # Flooded fraction per mL/kg
    FLOOD_MAX = 0.6
    FLOOD_RELIEF_MAX = 0.7
    FLOOD_RELIEF_PRESSURES = (6.0, 16.0)  # Mean distending pressure (PEEP + ~3), cmH2O
    FLOOD_RATE = 1.0 / 60.0  # /s
    # High-FiO2 absorption shunt behind severely obstructed bronchospastic airways
    # (Ballester 1989: 0.8 -> 2.1% in moderate asthma; Rodríguez-Roisin 1989: 1.5 -> 8.3% in status asthmaticus).
    # Relieving bronchospasm or applying recruitment clears shunt rapidly, whereas
    # lowering FiO2 alone behind persistently obstructed airways resolves slowly
    # (Rothen 1995; Elliott 2020).
    BRONCH_SHUNT_MAX = 0.075
    BRONCH_SHUNT_TAU_ON = 900.0  # s
    BRONCH_SHUNT_TAU_OFF = 300.0  # s, clearance once bronchospasm resolves
    BRONCH_SHUNT_PERSIST_TAU_OFF = 3600.0  # s, passive clearance without airway reopening or recruitment
    # Postoperative awake clearance and persistent basal share by surgical site,
    # calibrated to Strandberg 1986, Lindberg 1992, Putensen-Himmer 1992, and
    # Eichenberger 2002.
    AWAKE_CLEARANCE_TAU_S: ClassVar[dict[str, float]] = {
        "other": 3000.0,
        "lower_abdominal": 6000.0,
        "upper_abdominal": 7200.0,
    }
    PERSISTENT_ATELECTASIS_SHARE: ClassVar[dict[str, float]] = {
        "other": 0.15,
        "lower_abdominal": 0.21,
        "upper_abdominal": 0.265,
    }
    PERSISTENT_CLEARANCE_TAU_S = 259200.0  # s

    @classmethod
    def induction_atelectasis(cls, patient: Patient) -> float:
        """Post-induction atelectatic fraction scaled for obesity above BMI 30 (Eichenberger 2002; Reinius 2009)."""
        ob_eff = max(0.0, patient.bmi - 30.0) * (1.0 - patient.copd_severity)
        collapse_excess = 1.0 - math.exp(-0.075 * ob_eff)
        return cls.INDUCTION_ATELECTASIS + 0.08 * collapse_excess

    def __init__(self, patient: Patient, recruited: float = 1.0, atelectatic: float | None = None):
        recruited_val = finite_number("recruited", recruited)
        if not 0.0 <= recruited_val <= 1.0:
            raise ValueError("recruited must be between 0 and 1")
        if atelectatic is None:
            atelectatic_val = 1.0 - recruited_val
        else:
            atelectatic_val = finite_number("atelectatic", atelectatic)
            if not 0.0 <= atelectatic_val <= 1.0:
                raise ValueError("atelectatic must be between 0 and 1")
        self.recruited = recruited_val
        self.atelectatic = atelectatic_val
        self.persistent_share = self.PERSISTENT_ATELECTASIS_SHARE[patient.surgical_site]
        self.persistent_atelectatic = self.persistent_share * self.atelectatic
        self.inert_fraction = 0.75
        self.unconscious = 0.0
        self.spontaneous_breathing: bool | float = False
        self.glottic_intact = True
        self.surgical_site = patient.surgical_site
        self._obesity_clearance = clamp01((40.0 - patient.bmi) / 12.0)
        self.awake_clearance_rate = self._obesity_clearance / self.AWAKE_CLEARANCE_TAU_S[patient.surgical_site]
        self.persistent_clearance_rate = self._obesity_clearance / self.PERSISTENT_CLEARANCE_TAU_S
        self.reference_volume = patient.functional_residual_capacity()
        self.frc = self.reference_volume * recruited_val
        # Term pregnancy lowers total respiratory compliance ~16% via chest-wall stiffening
        # with unchanged static lung compliance (Gee 1967; Marx 1970); obesity adds modest
        # chest-wall elastance (~1.14-1.18x at BMI 48; Pelosi 1998; Behazin 2010) alongside
        # low-FRC mass loading. Separating chest-wall elastance and obesity recoil prevents
        # lower baseline compliance from falsely boosting transpulmonary airway opening at ZEEP.
        preg_cw_stiff = 1.0 / max(0.5, patient.pregnancy.compliance)
        bmi_cw_stiff = 1.0 + 0.006 * max(0.0, patient.bmi - 25.0)
        self.baseline_chest_wall_stiffness = preg_cw_stiff * bmi_cw_stiff
        self.reference_compliance = patient.respiratory_compliance()
        if patient.bmi > 25.0:
            bmi_cap = min(patient.bmi, 32.0)
            bmi_comp_ratio = math.exp(-0.0230 * (bmi_cap - 25.0))
            if patient.bmi > 32.0:
                bmi_comp_ratio *= (
                    (233.3 * math.exp(-0.086 * patient.bmi) + 75.0)
                    / (233.3 * math.exp(-0.086 * 32.0) + 75.0)
                )
            self.distending_recoil_scale = clamp(bmi_comp_ratio * bmi_cw_stiff, 0.35, 1.0)
        else:
            self.distending_recoil_scale = 1.0
        self._lean_elastance_scale = (60.0 / max(25.0, patient.predicted_body_weight())) ** 0.69
        self.opening_midpoint = 31.0 + 0.35 * (patient.bmi - 24.0)
        # Dependent closing pressure rises with BMI (Behazin 2010; Nestler 2017; Hedenstierna and Edmark 2015),
        # offset by COPD hyperinflation above BMI 30 (Ora 2009). Bulk compliance uses a fixed 5 cmH2O threshold
        # because patient.respiratory_compliance() already includes Pelosi 1998's BMI curve.
        ob_copd_keep = 1.0 - patient.copd_severity
        obesity_bmi_eff = max(0.0, patient.bmi - 30.0) * ob_copd_keep
        collapse_excess = 1.0 - math.exp(-0.075 * obesity_bmi_eff)
        self.closing_pressure = (
            5.0
            + 0.30 * max(0.0, min(patient.bmi, 30.0) - 25.0)
            + 0.45 * obesity_bmi_eff
        )
        self.bulk_closing_pressure = 5.0
        bmi_factor = clamp01((patient.bmi - 30.0) / 20.0)
        self.small_airway_open = 1.0
        self.small_airway_open_pressure = self.SMALL_AIRWAY_OPEN_PRESSURE + 0.14 * max(0.0, patient.bmi - 25.0)
        self.small_airway_close_pressure = self.SMALL_AIRWAY_CLOSE_PRESSURE + 0.06 * max(0.0, patient.bmi - 25.0)
        self.small_airway_compliance_weight = self.SMALL_AIRWAY_COMPLIANCE_WEIGHT + 0.08 * bmi_factor
        self.min_recruited = self.MIN_RECRUITED
        self.max_atelectatic = (1.0 - self.MIN_RECRUITED) + 0.30 * collapse_excess
        self._obesity_comp_rate = self.OBESITY_COLLAPSE_RATE * collapse_excess
        # CT atelectasis rises with BMI through 30 then plateaus, peaking near age 47-50 (Hedenstierna 2020);
        # anchored at BMI 25 to match ~5% baseline shunt (Gunnarsson 1991; Tokics 1996; Rothen 1998).
        ct_bmi = 10.0 ** (
            0.0235 * (min(patient.bmi, 30.0) - 25.0)
            + 0.0029 * obesity_bmi_eff
        )
        ct_age = 10.0 ** (
            0.0006 * (patient.age - 47.0)
            - 0.0005 * ((patient.age - 47.0) ** 2)
        )
        age_shunt_scale = clamp(0.55 + 0.45 * ct_age, 0.60, 1.05)
        self.atelectasis_shunt = clamp(
            self.ATELECTASIS_SHUNT * ct_bmi * age_shunt_scale, 0.08, 0.32
        )
        self.collapse_deficit = 0.0
        self.bronchospasm = 0.0
        self.bronch_absorption_shunt = 0.0
        self._low_vq_closure = airway_closure_low_vq(patient)
        self._airway_opening_pressure = airway_opening_pressure_cmh2o(patient)
        self._postoperative_closure = SURGICAL_SITE_CLOSURE[patient.surgical_site]
        self._anesthetized = 0.0
        self.ppv_stent_share = 0.0
        self.closure_absorption_shunt = 0.0
        self.hyperoxic_absorption_shunt = 0.0
        # Age and BMI susceptibility to hyperoxic absorption collapse (Gunnarsson 1991; Hedenstierna 2020),
        # attenuated in COPD hyperinflation where obesity-driven collapse is offset (Ora 2009).
        self._hyperox_suscept = clamp(
            0.15
            + 0.022 * max(0.0, patient.age - 26.0)
            + 0.06 * max(0.0, patient.bmi - 24.0) * ob_copd_keep,
            0.15,
            1.0,
        )
        self.lung_water = 0.0  # mL/kg predicted body weight above normal
        self.flooded = 0.0
        self.extra_shunt = 0.0  # Optional parenchymal shunt (e.g. severe ARDS), 0-0.95
        self.crisis_shunt = 0.0  # Acute crisis shunt (pneumothorax / embolism), 0-0.80
        self.pleural_collapse = 0.0  # Unilateral lung collapse from pneumothorax, 0-0.50
        self.one_lung_ventilated_fraction = 1.0  # Ventilated anatomical lung share during OLV/mainstem (0.35-1.0)
        self.one_lung_nonvent_perfusion = 0.0  # Fraction of CO perfusing the non-ventilated lung (0-0.85)
        self.one_lung_shunt_fraction = 0.0  # Non-ventilated compartment shunt during OLV/mainstem (0-0.80)
        self.chest_wall_stiffness = 1.0
        self.chest_wall_elastance_add = 0.0  # Additive Ecw (cmH2O/L at 60 kg PBW), e.g. pneumoperitoneum
        self.lung_elastance_add = 0.0  # Additive EL (cmH2O/L at 60 kg PBW), e.g. Trendelenburg low FRC
        self.closing_pressure_add = 0.0  # Additive dependent airway closing pressure shift (cmH2O)
        self.airway_opening_pressure_add = 0.0  # Additive AOP (cmH2O) during head-down airway closure
        self.position_frc_scale = 1.0  # Positional FRC multiplier (reverse-T obese, prone, sitting)
        self.prone_vq_homogenization = 0.0  # Prone dorsal V/Q homogenization fraction (0-1; Nyrén 2010; Henderson 2013)
        self.hpv_keep_factor = 1.0  # Intact hypoxic pulmonary vasoconstriction fraction (0.25-1.0)
        self.vasodilator_hpv_inhib = 0.0  # Direct IV vasodilator HPV inhibition in atelectatic units (0-1)
        self.pressure_transmission = 1.0
        self.pulmonary_circulation = 1.0  # Pulmonary perfusion fraction (0-1) governing gas absorption
        self.elapsed = 0.0
        self.pressure_area = 0.0
        self._eep_area = 0.0
        self._open_comp_cache_key: tuple[float, float, float, float, float, float, float] | None = None
        self._open_comp_cache_val: float = 0.0
        self._open_comp_raw_val: float = 0.0
        self._sm_raw_c_open: float = -1.0
        self._sm_cw_s: float = 0.0
        self._sm_ecw_add: float = 0.0
        self._sm_compliance: float = 0.05
        self._sm_c_open: float = 0.05
        self._inert_exp_frac: float = self.inert_fraction
        self._inert_exp_val: float = math.exp(-self.INERT_GAS_PROTECTION * self.inert_fraction)
        self._inert_sig_frac: float = -1.0
        self._inert_closure_sig: float = 0.0
        self._inert_hyperox_sig: float = 0.0

    @property
    def aerated(self) -> float:
        if self.flooded == 0.0 and self.pleural_collapse == 0.0 and self.one_lung_ventilated_fraction == 1.0:
            return self.recruited
        pc = self.pleural_collapse
        pc_c = (pc if pc < 1.0 else 1.0) if pc > 0.0 else 0.0
        ol = self.one_lung_ventilated_fraction
        ol_c = 1.0 if ol >= 1.0 else (0.25 if ol <= 0.25 else ol)
        return self.recruited * (1.0 - self.flooded) * (1.0 - pc_c) * ol_c

    @property
    def relaxed_volume(self) -> float:
        ps = self.position_frc_scale
        if (
            ps == 1.0
            and self.flooded == 0.0
            and self.pleural_collapse == 0.0
            and self.one_lung_ventilated_fraction == 1.0
        ):
            return self.reference_volume * self.recruited
        scale = ps if 0.5 <= ps <= 2.5 else clamp_finite(ps, 0.5, 2.5, 1.0)
        return self.reference_volume * scale * self.aerated

    @property
    def shunt_fraction(self) -> float:
        # Atelectatic and flooded units retain perfusion; closed-airway O2 absorption
        # collapse adds shunt once gas volume falls past closing capacity (~55% of FRC).
        # Basal induction atelectasis already reflects two-lung volatile anesthesia (Gunnarsson 1991;
        # Beck 2001; Pruszkowski 2007); HPV inhibition acts on flooded, bronchospasm, and extra shunt
        # (Lumb and Slinger 2015; Kellow 1995). Prone positioning homogenizes dorsal V/Q and
        # cuts gravitational shunt (Pelosi 1995, 1996; Nyrén 2010; Henderson 2013; Guérin 2013).
        hpv_keep = (
            clamp(self.hpv_keep_factor, 0.25, 1.0)
            if not math.isnan(self.hpv_keep_factor)
            else 1.0
        )
        hpv_shunt_mult = 1.0 + 0.45 * (1.0 - hpv_keep)
        vaso_hpv = (
            clamp01(self.vasodilator_hpv_inhib)
            if not math.isnan(self.vasodilator_hpv_inhib)
            else 0.0
        )
        vaso_atel_mult = 1.0 + 0.85 * vaso_hpv if vaso_hpv > 0.0 else 1.0
        prone_vq = (
            clamp01(self.prone_vq_homogenization)
            if not math.isnan(self.prone_vq_homogenization)
            else 0.0
        )
        prone_shunt_keep = 1.0 - 0.36 * prone_vq
        atel = clamp01(self.atelectatic)
        flood = clamp01(self.flooded)
        base_shunt = (
            self.atelectasis_shunt * atel * vaso_atel_mult * prone_shunt_keep
            + (1.0 - atel) * flood * hpv_shunt_mult * prone_shunt_keep
        )
        if self.collapse_deficit > 0.36:
            eff_collapse = clamp01((clamp01(self.collapse_deficit) - 0.36) / 0.54)
            collapse_shunt = 0.55 * (eff_collapse ** 1.5)
            base_shunt = min(0.70, base_shunt + (1.0 - base_shunt) * collapse_shunt)
        else:
            base_shunt = min(0.70, base_shunt)
        if self.closure_absorption_shunt > 0.0:
            closure_shunt = clamp01(self.closure_absorption_shunt * vaso_atel_mult * prone_shunt_keep)
            base_shunt = min(0.75, base_shunt + (1.0 - base_shunt) * closure_shunt)
        if self.hyperoxic_absorption_shunt > 0.0:
            hyperox_shunt = clamp01(self.hyperoxic_absorption_shunt * vaso_atel_mult * prone_shunt_keep)
            base_shunt = min(0.75, base_shunt + (1.0 - base_shunt) * hyperox_shunt)
        if self.bronch_absorption_shunt > 0.0:
            bronch_shunt = clamp01(self.bronch_absorption_shunt * hpv_shunt_mult)
            base_shunt = min(0.75, base_shunt + (1.0 - base_shunt) * bronch_shunt)
        if self.one_lung_nonvent_perfusion > 0.0 or self.one_lung_shunt_fraction > 0.0:
            q_nv = clamp(self.one_lung_nonvent_perfusion, 0.0, 0.85)
            ol_shunt = clamp(self.one_lung_shunt_fraction, 0.0, 0.80)
            base_shunt = min(0.90, max(ol_shunt, q_nv * base_shunt) + (1.0 - q_nv) * base_shunt)
        if self.crisis_shunt > 0.0:
            crisis = min(0.80, max(0.0, self.crisis_shunt))
            base_shunt = min(0.90, base_shunt + (1.0 - base_shunt) * crisis)
        if self.extra_shunt > 0.0:
            extra = min(0.95, max(0.0, self.extra_shunt * hpv_shunt_mult * prone_shunt_keep))
            return min(0.95, base_shunt + (1.0 - base_shunt) * extra)
        return base_shunt

    @classmethod
    def _step_absorption_shunt(
        cls,
        cur: float,
        target: float,
        fraction: float,
        tau_on: float,
        tau_off_fast: float,
        tau_off_slow: float,
        slow_weight: float,
        pulm_circ: float,
        elapsed: float,
        zero_floor: float = 0.0,
    ) -> float:
        if fraction <= 0.20:
            if target == cur:
                return cur
            if target > cur:
                if pulm_circ <= 0.0:
                    return cur
                drive_rate = pulm_circ / tau_on
            else:
                drive_rate = 1.0 / (tau_off_fast + (tau_off_slow - tau_off_fast) * slow_weight)
            eq_shunt = (drive_rate * target) / drive_rate
            nxt = eq_shunt + (cur - eq_shunt) * math.exp(-elapsed * drive_rate)
            return nxt if nxt > zero_floor else 0.0
        rec_raw = (fraction - 0.20) / 0.15
        recruit_rate = cls.OPENING_RATE * fraction * (rec_raw if rec_raw < 1.0 else 1.0)
        if target > cur:
            drive_rate = (pulm_circ / tau_on) if pulm_circ > 0.0 else 0.0
        elif target < cur:
            drive_rate = 1.0 / (tau_off_fast + (tau_off_slow - tau_off_fast) * slow_weight)
        else:
            drive_rate = 0.0
        tot_rate = drive_rate + recruit_rate
        if tot_rate <= 0.0:
            return cur
        eq_shunt = (drive_rate * target) / tot_rate
        nxt = eq_shunt + (cur - eq_shunt) * math.exp(-elapsed * tot_rate)
        return nxt if nxt > zero_floor else 0.0

    def advance(
        self,
        dt: float,
        pressure_area: float,
        *,
        end_expiratory_pressure: float | None = None,
    ) -> bool:
        """Accumulate distending pressure; change aeration at fixed physical times."""
        if not (dt > 0.0 and math.isfinite(dt + pressure_area)):
            return False
        elapsed = self.elapsed + dt
        self.elapsed = elapsed
        self.pressure_area += pressure_area
        if end_expiratory_pressure is None:
            if pressure_area > 0.0:
                self._eep_area += pressure_area
        elif 0.0 <= end_expiratory_pressure <= 200.0:
            self._eep_area += end_expiratory_pressure * dt
        elif math.isnan(end_expiratory_pressure):
            if pressure_area > 0.0:
                self._eep_area += pressure_area
        else:
            eep_f = float(end_expiratory_pressure)
            self._eep_area += (200.0 if eep_f > 200.0 else 0.0) * dt
        if elapsed < self.INTERVAL - 1e-12:
            return False
        exp_fn = math.exp
        pressure = self.pressure_area / elapsed
        eep_pressure = self._eep_area / elapsed
        open_arg = (self.opening_midpoint - pressure) / self.OPENING_WIDTH
        if open_arg > 700.0:
            open_arg = 700.0
        elif open_arg < -700.0:
            open_arg = -700.0
        fraction = 1.0 / (1.0 + exp_fn(open_arg))
        min_rec = self.min_recruited
        recruited = self.recruited
        target = min_rec + (1.0 - min_rec) * fraction
        opening = self.OPENING_RATE if target > recruited else 0.0
        u_raw = self.unconscious
        unconscious = float(u_raw) if 0.0 <= u_raw <= 1.0 else clamp_finite(u_raw, 0.0, 1.0, 0.0)
        if self.glottic_intact:
            sb = float(self.spontaneous_breathing)
            spont_w = (sb if sb < 1.0 else 1.0) if sb > 0.0 else 0.0
        else:
            spont_w = 0.0
        awake_spont = (1.0 - unconscious) * spont_w if (spont_w > 0.0 and unconscious < 1.0) else 0.0
        # Postoperative FRC recovery tracks site- and BMI-dependent atelectasis
        # clearance (Wahba 1975; Putensen-Himmer 1992; Eichenberger 2002).
        if awake_spont > 0.0:
            spontaneous_cap = 1.0 - self.atelectatic
            if recruited > spontaneous_cap:
                spontaneous_cap = recruited
            if recruited < spontaneous_cap - 1e-12:
                spont_base_rate = (
                    max(self.awake_clearance_rate, 0.002 * self._obesity_clearance)
                    if self.surgical_site == "other"
                    else self.awake_clearance_rate
                )
                spontaneous = spont_base_rate * awake_spont
            else:
                spontaneous = 0.0
        else:
            spontaneous_cap = recruited
            spontaneous = 0.0
        minimum = 1.0 - (1.0 - min_rec) * unconscious
        if recruited > minimum and pressure < self.bulk_closing_pressure:
            closing = (self.bulk_closing_pressure - pressure) / 300.0
        else:
            closing = 0.0
        rate = opening + spontaneous + closing
        if rate > 0.0:
            equilibrium = (opening * target + spontaneous * spontaneous_cap + closing * minimum) / rate
            if equilibrium != recruited:
                self.recruited = equilibrium + (recruited - equilibrium) * exp_fn(-rate * elapsed)
        # Low-pressure small-airway reopening/closure responds to PEEP 0-10 cmH2O
        # without clearing dense CT atelectatic shunt (Maisch 2008; Reinius 2009).
        s_arg = (self.small_airway_open_pressure - pressure) / self.SMALL_AIRWAY_OPEN_WIDTH
        if s_arg > 700.0:
            s_arg = 700.0
        elif s_arg < -700.0:
            s_arg = -700.0
        s_open_frac = 1.0 / (1.0 + exp_fn(s_arg))
        s_open = self.SMALL_AIRWAY_OPEN_RATE * (s_open_frac - 0.02) / 0.98 if s_open_frac > 0.02 else 0.0
        s_awake = 0.015 * awake_spont if awake_spont > 0.0 else 0.0
        # Pneumoperitoneum raises chest-wall elastance without shifting lung opening/closing thresholds (Loring 2014).
        eff_small_close = self.small_airway_close_pressure
        s_min = 1.0 - unconscious
        s_cur = self.small_airway_open
        if pressure < eff_small_close and unconscious > 0.0 and s_cur > s_min:
            s_close = (
                self.SMALL_AIRWAY_CLOSE_RATE
                * unconscious
                * (eff_small_close - pressure)
                / eff_small_close
            )
        else:
            s_close = 0.0
        s_rate = s_open + s_awake + s_close
        if s_rate > 0.0:
            s_eq = (s_open + s_awake + s_close * s_min) / s_rate
            if s_eq != s_cur:
                s_next = s_eq + (s_cur - s_eq) * exp_fn(-s_rate * elapsed)
                self.small_airway_open = (s_next if s_next < 1.0 else 1.0) if s_next > 0.0 else 0.0
            elif s_cur < 0.0:
                self.small_airway_open = 0.0
            elif s_cur > 1.0:
                self.small_airway_open = 1.0
        # Gas composition changes shunt separately from bulk compliance (Rothen 1995).
        max_atel = self.max_atelectatic
        closed_target = max_atel * (1.0 - fraction)
        s = self.persistent_share
        atel = self.atelectatic
        p_atel = self.persistent_atelectatic
        reopening = self.OPENING_RATE if atel > closed_target else 0.0
        reopening_p = self.OPENING_RATE if p_atel > s * closed_target else 0.0
        if awake_spont > 0.0:
            awake_reopening = self.awake_clearance_rate * awake_spont
            persistent_rate = self.persistent_clearance_rate * awake_spont
        else:
            awake_reopening = 0.0
            persistent_rate = 0.0
        closed_max = max_atel * unconscious
        pc_raw = self.pulmonary_circulation
        pulm_circ = (pc_raw if pc_raw < 1.0 else 1.0) if pc_raw > 0.0 else 0.0
        c_add = self.closing_pressure_add
        closing_add = float(c_add) if (-20.0 < c_add < math.inf) else 0.0
        eff_closing_p = self.closing_pressure + closing_add
        if eff_closing_p < 1.5:
            eff_closing_p = 1.5
        if_raw = self.inert_fraction
        inert_f = float(if_raw) if 0.0 <= if_raw <= 1.0 else clamp_finite(if_raw, 0.0, 1.0, 0.0)
        deficit_frac = (
            min(1.0, (eff_closing_p - eep_pressure) / eff_closing_p)
            if (eep_pressure < eff_closing_p and eff_closing_p > 0.0)
            else 0.0
        )
        if deficit_frac > 0.0 and closed_max > 0.0 and pulm_circ > 0.0 and (atel < closed_max or p_atel < s * closed_max):
            if inert_f == self._inert_exp_frac:
                inert_prot = self._inert_exp_val
            else:
                inert_prot = exp_fn(-self.INERT_GAS_PROTECTION * inert_f)
                self._inert_exp_frac = inert_f
                self._inert_exp_val = inert_prot
            raw_absorption = (
                self.ABSORPTION_RATE
                * pulm_circ
                * inert_prot
                * deficit_frac
            )
            absorption = raw_absorption if atel < closed_max else 0.0
            absorption_p = raw_absorption if p_atel < s * closed_max else 0.0
        else:
            absorption = absorption_p = 0.0

        comp_rate_base = self._obesity_comp_rate
        onset = self.OBESITY_COMPRESSION_ONSET_DEFICIT
        if deficit_frac > onset and comp_rate_base > 0.0 and closed_max > 0.0:
            spatial_frac = (deficit_frac - onset) / (self.OBESITY_COMPRESSION_SAT_DEFICIT - onset)
            if spatial_frac > 1.0:
                spatial_frac = 1.0
            comp_target = self.OBESITY_COMPRESSION_SHARE * closed_max * spatial_frac
            raw_comp = comp_rate_base * deficit_frac
            compression = raw_comp if atel < comp_target else 0.0
            compression_p = raw_comp if p_atel < s * comp_target else 0.0
        else:
            comp_target = 0.0
            compression = compression_p = 0.0

        p0 = p_atel if p_atel < atel else atel
        p_rate = reopening_p + persistent_rate + absorption_p + compression_p
        if p_rate > 0.0:
            p_eq = (
                reopening_p * s * closed_target
                + absorption_p * s * closed_max
                + compression_p * s * comp_target
            ) / p_rate
            dp0 = p0 - p_eq
            if dp0 != 0.0:
                exp_pers = exp_fn(-p_rate * elapsed)
                p_new = p_eq + dp0 * exp_pers
            else:
                exp_pers = 1.0
                p_new = p0
        else:
            p_eq = p0
            dp0 = 0.0
            exp_pers = 1.0
            p_new = p0

        total = reopening + awake_reopening + absorption + compression
        if total > 0.0:
            eq_const = (
                reopening * closed_target
                + absorption * closed_max
                + compression * comp_target
                + awake_reopening * p_eq
            ) / total
            da0 = atel - eq_const
            if da0 != 0.0 or (awake_reopening > 0.0 and dp0 != 0.0):
                exp_total = exp_fn(-total * elapsed)
                if awake_reopening > 0.0 and dp0 != 0.0:
                    if abs(total - p_rate) > 1e-12:
                        pers_term = dp0 * (awake_reopening / (total - p_rate)) * (exp_pers - exp_total)
                    else:
                        pers_term = dp0 * awake_reopening * elapsed * exp_total
                else:
                    pers_term = 0.0
                atel = eq_const + da0 * exp_total + pers_term
                self.atelectatic = atel
        p_bound = p_new if p_new < atel else atel
        self.persistent_atelectatic = p_bound if p_bound > 0.0 else 0.0
        if self.lung_water > self.FLOOD_ONSET:
            flood = self.FLOOD_SLOPE * (self.lung_water - self.FLOOD_ONSET)
            if flood > self.FLOOD_MAX:
                flood = self.FLOOD_MAX
            low, high = self.FLOOD_RELIEF_PRESSURES
            rel_raw = (pressure - low) / (high - low)
            relief = self.FLOOD_RELIEF_MAX * ((rel_raw if rel_raw < 1.0 else 1.0) if rel_raw > 0.0 else 0.0)
            flood *= 1.0 - relief
            if flood != self.flooded:
                self.flooded = flood + (self.flooded - flood) * exp_fn(-self.FLOOD_RATE * elapsed)
        elif self.flooded != 0.0:
            self.flooded *= exp_fn(-self.FLOOD_RATE * elapsed)
        if unconscious > self._anesthetized:
            self._anesthetized = unconscious
        postop_c = self._postoperative_closure * self._anesthetized
        closed_airway = unconscious if unconscious >= postop_c else postop_c
        ps_raw = self.ppv_stent_share
        ppv_stent = float(ps_raw) if 0.0 <= ps_raw <= 1.0 else clamp_finite(ps_raw, 0.0, 1.0, 0.0)
        if ppv_stent > 0.0 and eep_pressure < 5.0:
            stent_w = (5.0 - eep_pressure) / 5.0
            if stent_w > 1.0:
                stent_w = 1.0
            eep_closure = eep_pressure + 1.8 * ppv_stent * stent_w
        else:
            eep_closure = eep_pressure
        aop_add = self.airway_opening_pressure_add
        eff_aop = self._airway_opening_pressure + (
            float(aop_add) if (0.0 < aop_add < math.inf) else 0.0
        )
        c_raw = 1.0 - eep_closure / eff_aop
        closure_frac = closed_airway * ((c_raw if c_raw < 1.0 else 1.0) if c_raw > 0.0 else 0.0)
        active_closure_vq = closure_frac * self._low_vq_closure
        c_shunt_raw = self.closure_absorption_shunt
        c_cur = float(c_shunt_raw) if 0.0 <= c_shunt_raw <= 1.0 else clamp_finite(c_shunt_raw, 0.0, 1.0, 0.0)
        if c_cur != c_shunt_raw:
            self.closure_absorption_shunt = c_cur
        h_shunt_raw = self.hyperoxic_absorption_shunt
        h_cur = float(h_shunt_raw) if 0.0 <= h_shunt_raw <= 1.0 else clamp_finite(h_shunt_raw, 0.0, 1.0, 0.0)
        if h_cur != h_shunt_raw:
            self.hyperoxic_absorption_shunt = h_cur
        need_closure = active_closure_vq > 0.0 or c_cur > 0.0
        need_hyperox = unconscious > 0.0 or h_cur > 0.0
        if (need_closure or need_hyperox) and inert_f != self._inert_sig_frac:
            sig_arg = (inert_f - self.CLOSURE_SHUNT_FN2_MID) / self.CLOSURE_SHUNT_FN2_WIDTH
            if sig_arg > 700.0:
                sig_arg = 700.0
            elif sig_arg < -700.0:
                sig_arg = -700.0
            self._inert_closure_sig = (1.0 / (1.0 + exp_fn(sig_arg))) / self._CLOSURE_SIG0
            h_sig_arg = (inert_f - self.HYPEROX_FN2_MID) / self.HYPEROX_FN2_WIDTH
            if h_sig_arg > 700.0:
                h_sig_arg = 700.0
            elif h_sig_arg < -700.0:
                h_sig_arg = -700.0
            self._inert_hyperox_sig = (1.0 / (1.0 + exp_fn(h_sig_arg))) / self._HYPEROX_SIG0
            self._inert_sig_frac = inert_f
        if need_closure:
            closure_target = active_closure_vq * self.CLOSURE_SHUNT_MAX_FRAC * self._inert_closure_sig
            if not (closure_target == c_cur and fraction <= 0.20):
                self.closure_absorption_shunt = self._step_absorption_shunt(
                    c_cur, closure_target, fraction,
                    self.CLOSURE_SHUNT_TAU_ON, self.CLOSURE_SHUNT_TAU_OPEN, self.CLOSURE_SHUNT_TAU_OFF,
                    closure_frac, pulm_circ, elapsed, zero_floor=1e-12,
                )
        if need_hyperox:
            peep_floor = eff_closing_p - 5.0
            if peep_floor < 5.0:
                peep_floor = 5.0
            peep_ref = eff_closing_p + 2.0
            if peep_ref < self.HYPEROX_PEEP_REF:
                peep_ref = self.HYPEROX_PEEP_REF
            peep_over = eep_pressure - peep_floor
            if peep_over > 0.0:
                peep_span = peep_ref - peep_floor
                pk_raw = 1.0 - peep_over / (peep_span if peep_span > 1.0 else 1.0)
                peep_keep = 0.15 if pk_raw < 0.15 else (1.0 if pk_raw > 1.0 else pk_raw)
            else:
                peep_keep = 1.0
            hyperox_target = self.HYPEROX_SHUNT_MAX * self._hyperox_suscept * unconscious * self._inert_hyperox_sig * peep_keep
            if not (hyperox_target == h_cur and fraction <= 0.20):
                self.hyperoxic_absorption_shunt = self._step_absorption_shunt(
                    h_cur, hyperox_target, fraction,
                    self.HYPEROX_TAU_ON, self.HYPEROX_TAU_OPEN, self.HYPEROX_TAU_OFF,
                    unconscious, pulm_circ, elapsed, zero_floor=1e-12,
                )
        if self.bronchospasm > 0.25 or self.bronch_absorption_shunt > 0.0:
            if self.bronchospasm > 0.25:
                sev_raw = (self.bronchospasm - 0.25) / 0.75
                sev = sev_raw if sev_raw < 1.0 else 1.0
                bronch_shunt_target = self.BRONCH_SHUNT_MAX * sev * exp_fn(-5.0 * inert_f)
            else:
                sev = 0.0
                bronch_shunt_target = 0.0
            self.bronch_absorption_shunt = self._step_absorption_shunt(
                self.bronch_absorption_shunt, bronch_shunt_target, fraction,
                self.BRONCH_SHUNT_TAU_ON, self.BRONCH_SHUNT_TAU_OFF, self.BRONCH_SHUNT_PERSIST_TAU_OFF,
                sev, pulm_circ, elapsed,
            )
        self.elapsed = self.pressure_area = self._eep_area = 0.0
        return True

    @property
    def _open_compliance(self) -> float:
        """Baseline respiratory-system compliance before external chest-wall stiffening, L/cmH2O."""
        el_add = self.lung_elastance_add
        el_key = (
            el_add
            if (0.0 < el_add < math.inf)
            else (1e4 if (math.isinf(el_add) and el_add > 0.0) else 0.0)
        )
        ol_vent = self.one_lung_ventilated_fraction
        ol_key = 1.0 if ol_vent >= 1.0 else (0.25 if ol_vent <= 0.25 else float(ol_vent))
        key = (
            self.recruited,
            self.flooded,
            self.pleural_collapse,
            self.small_airway_open,
            self.reference_compliance,
            el_key,
            ol_key,
        )
        if key == self._open_comp_cache_key:
            return self._open_comp_cache_val
        non_dense = (1.0 - self.flooded) * (1.0 - clamp01(self.pleural_collapse))
        if non_dense <= 0.0:
            raw_open = 0.0
            val = 0.0
        else:
            dense_scale = ((self.recruited / self.REFERENCE_RECRUITED) ** 0.45) * non_dense
            low_p_scale = 1.0 - self.small_airway_compliance_weight * (1.0 - self.small_airway_open)
            # Scaling only the pulmonary share (~55%) of baseline elastance leaves chest-wall
            # compliance in series, yielding ~30-40% Crs loss during OLV (Szegedi 1997; Slinger and Lesiuk 1998).
            olv_comp_scale = 1.0 / (0.45 + 0.55 / ol_key) if ol_key < 1.0 else 1.0
            raw_open = (
                self.reference_compliance
                * self.baseline_chest_wall_stiffness
                * dense_scale
                * low_p_scale
                * olv_comp_scale
            )
            if el_key > 0.0:
                el_add_eff = (el_key * self._lean_elastance_scale) / self.baseline_chest_wall_stiffness
                val = raw_open / (1.0 + raw_open * el_add_eff)
            else:
                val = raw_open
        self._open_comp_cache_key = key
        self._open_comp_raw_val = raw_open
        self._open_comp_cache_val = val
        return val

    @property
    def effective_distending_recoil_scale(self) -> float:
        """Scale mapping tidal recoil to lung-equivalent distending pressure without false ZEEP stenting."""
        el_add = self.lung_elastance_add
        if not (0.0 < el_add < math.inf) and not (math.isinf(el_add) and el_add > 0.0):
            return self.distending_recoil_scale
        c_open = self._open_compliance
        raw_open = self._open_comp_raw_val
        if raw_open <= 0.0 or c_open <= 0.0:
            return self.distending_recoil_scale
        return self.distending_recoil_scale * (c_open / raw_open)

    def _chest_wall_stiffness_for(self, c_open: float) -> float:
        cw_s = self.chest_wall_stiffness
        base_stiff = ((cw_s if cw_s > 0.2 else 0.2) if math.isfinite(cw_s) else 1.0) * self.baseline_chest_wall_stiffness
        ecw_add = self.chest_wall_elastance_add
        if not (0.0 < ecw_add < math.inf):
            if math.isinf(ecw_add) and ecw_add > 0.0:
                ecw_add = 1e4
            else:
                return base_stiff
        if c_open <= 0.0:
            return base_stiff
        return base_stiff + c_open * ecw_add * self._lean_elastance_scale

    @property
    def effective_chest_wall_stiffness(self) -> float:
        """Total elastance ratio combining baseline, multiplicative, and additive chest-wall elastance."""
        ecw_add = self.chest_wall_elastance_add
        if not (0.0 < ecw_add < math.inf) and not (math.isinf(ecw_add) and ecw_add > 0.0):
            cw_s = self.chest_wall_stiffness
            return ((cw_s if cw_s > 0.2 else 0.2) if math.isfinite(cw_s) else 1.0) * self.baseline_chest_wall_stiffness
        return self._chest_wall_stiffness_for(self._open_compliance)

    @property
    def static_compliance(self) -> float:
        """Low-inflation compliance at the current aeration, L/cmH2O."""
        c_open = self._open_compliance
        if c_open <= 0.0:
            return 0.0
        return c_open / self._chest_wall_stiffness_for(c_open)

    def static_mechanics(self, volume: float) -> tuple[float, float]:
        """Static recoil and tangent compliance at an absolute gas volume (L)."""
        raw_c_open = self._open_compliance
        cw_s = self.chest_wall_stiffness
        ecw_add = self.chest_wall_elastance_add
        if (
            raw_c_open == self._sm_raw_c_open
            and cw_s == self._sm_cw_s
            and ecw_add == self._sm_ecw_add
        ):
            compliance = self._sm_compliance
            c_open = self._sm_c_open
        else:
            if raw_c_open <= 0.0:
                compliance = 1e-4
                c_open = 1e-4
            else:
                static_c = raw_c_open / self._chest_wall_stiffness_for(raw_c_open)
                compliance = static_c if static_c > 1e-4 else 1e-4
                c_open = raw_c_open if raw_c_open > compliance else compliance
            self._sm_raw_c_open = raw_c_open
            self._sm_cw_s = cw_s
            self._sm_ecw_add = ecw_add
            self._sm_compliance = compliance
            self._sm_c_open = c_open
        relaxed = self.relaxed_volume
        vol = volume if math.isfinite(volume) else relaxed
        dv = vol - relaxed
        inflation = dv / compliance
        if -15.0 <= inflation <= _R20 and dv <= 16.0 * c_open:
            return inflation, compliance
        if inflation < -15.0:
            neg_headroom = 20.0
            recoil = -15.0 - neg_headroom * math.tanh((-15.0 - inflation) / neg_headroom)
            return recoil, compliance
        # Alveolar overdistension stiffening depends on transpulmonary/lung inflation
        # rather than chest-wall or pneumoperitoneum elastance (Loring 2014).
        lung_inflation = dv / c_open
        excess = lung_inflation - 16.0 if lung_inflation > 16.0 else 0.0
        eff_excess = 20.0 if excess > 20.0 else excess
        cubic = (eff_excess * eff_excess * eff_excess) / 1400.0
        cubic_slope = (3.0 * eff_excess * eff_excess / 1400.0) / c_open
        if excess > 20.0:
            cubic += (3.0 * 20.0 * 20.0 / 1400.0) * (excess - 20.0)
        raw_recoil = inflation + cubic
        raw_elastance = (1.0 / compliance) + cubic_slope
        if raw_recoil <= _R20:
            tang = 1.0 / raw_elastance
            return raw_recoil, (tang if tang > 1e-4 else 1e-4)
        # Bound trapped-gas recoil smoothly under severe collapse/flooding so static
        # recoil cannot diverge while maintaining stiff tangent compliance.
        recoil = _R20 + _R20_HEADROOM * math.tanh((raw_recoil - _R20) / _R20_HEADROOM)
        cap_excess = 40.0 if excess > 40.0 else excess
        elastance = (1.0 / compliance) + (3.0 * cap_excess * cap_excess / 1400.0) / c_open
        tang = 1.0 / elastance
        return recoil, (tang if tang > 1e-4 else 1e-4)
