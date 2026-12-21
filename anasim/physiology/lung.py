"""Pressure history, aeration, and the static pressure-volume relation."""

import math
from typing import ClassVar

from anasim.core.utils import clamp, clamp01
from anasim.patient.patient import Patient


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
    # Gas-dependent closure calibrated to Rothen 1995.
    ABSORPTION_RATE = 0.02  # /s at zero distending pressure without inert gas
    INERT_GAS_PROTECTION = 9.0  # Aggregate gas effect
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

    def __init__(self, patient: Patient, recruited: float = 1.0, atelectatic: float | None = None):
        self.recruited = recruited
        self.atelectatic = 1.0 - recruited if atelectatic is None else atelectatic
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
        self.frc = self.reference_volume * recruited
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
        # Dependent airway closing pressure for gas absorption rises steeply with BMI
        # (Hedenstierna and Edmark 2015), while bulk compliance recruitment uses a
        # gentler threshold because patient.respiratory_compliance() already embeds
        # Pelosi 1998's supine BMI curve (Behazin 2010).
        self.closing_pressure = 5.0 + 0.30 * max(0.0, patient.bmi - 25.0)
        self.bulk_closing_pressure = 5.0
        bmi_factor = clamp01((patient.bmi - 30.0) / 20.0)
        self.small_airway_open = 1.0
        self.small_airway_open_pressure = self.SMALL_AIRWAY_OPEN_PRESSURE + 0.14 * max(0.0, patient.bmi - 25.0)
        self.small_airway_close_pressure = self.SMALL_AIRWAY_CLOSE_PRESSURE + 0.06 * max(0.0, patient.bmi - 25.0)
        self.small_airway_compliance_weight = self.SMALL_AIRWAY_COMPLIANCE_WEIGHT + 0.08 * bmi_factor
        self.min_recruited = self.MIN_RECRUITED
        self.max_atelectatic = (1.0 - self.MIN_RECRUITED) + 0.22 * bmi_factor
        # Hedenstierna 2020 (n=243 CT): atelectasis rises with BMI across 18-30 then
        # plateaus above 30, and peaks near age 47-50 before declining in older adults
        # whose small airways close early and retain nitrogen. A Rothen 1998 floor keeps
        # shunt realistic across age extremes while matching morbid obesity.
        ct_bmi = 10.0 ** (
            0.0235 * (min(patient.bmi, 30.0) - 23.0)
            + 0.0029 * max(0.0, patient.bmi - 30.0)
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
        self.lung_water = 0.0  # mL/kg predicted body weight above normal
        self.flooded = 0.0
        self.extra_shunt = 0.0  # Optional parenchymal shunt (e.g. severe ARDS), 0-0.95
        self.crisis_shunt = 0.0  # Acute crisis shunt (pneumothorax / embolism), 0-0.80
        self.pleural_collapse = 0.0  # Unilateral lung collapse from pneumothorax, 0-0.50
        self.chest_wall_stiffness = 1.0
        self.chest_wall_elastance_add = 0.0  # Additive Ecw (cmH2O/L at 60 kg PBW), e.g. pneumoperitoneum
        self.closing_pressure_add = 0.0  # Additive dependent airway closing pressure (cmH2O), e.g. pneumoperitoneum
        self.hpv_keep_factor = 1.0  # Intact hypoxic pulmonary vasoconstriction fraction (0.25-1.0)
        self.pressure_transmission = 1.0
        self.pulmonary_circulation = 1.0  # Pulmonary perfusion fraction (0-1) governing gas absorption
        self.elapsed = 0.0
        self.pressure_area = 0.0
        self._open_comp_cache_key: tuple[float, float, float, float, float] | None = None
        self._open_comp_cache_val: float = 0.0
        self._static_mech_cache_key: tuple[float, float, float, float, float] | None = None
        self._static_mech_cache_val: tuple[float, float] = (0.0, 0.05)

    @property
    def aerated(self) -> float:
        pc = self.pleural_collapse
        pc_c = (pc if pc < 1.0 else 1.0) if pc > 0.0 else 0.0
        return self.recruited * (1.0 - self.flooded) * (1.0 - pc_c)

    @property
    def relaxed_volume(self) -> float:
        return self.reference_volume * self.aerated

    @property
    def shunt_fraction(self) -> float:
        # Atelectatic and flooded units retain perfusion; closed-airway O2 absorption
        # collapse adds shunt once gas volume falls past closing capacity (~55% of FRC).
        # Volatile anesthetics and milrinone blunt hypoxic pulmonary vasoconstriction,
        # increasing blood flow through atelectatic, flooded, and shunted lung units
        # (Lumb and Slinger 2015; Beck 2001; Kellow 1995; Pruszkowski 2007).
        hpv_keep = (
            clamp(self.hpv_keep_factor, 0.25, 1.0)
            if not math.isnan(self.hpv_keep_factor)
            else 1.0
        )
        hpv_shunt_mult = 1.0 + 0.45 * (1.0 - hpv_keep)
        base_shunt = (
            self.atelectasis_shunt * self.atelectatic + (1.0 - self.atelectatic) * self.flooded
        ) * hpv_shunt_mult
        if self.collapse_deficit > 0.36:
            eff_collapse = clamp01((clamp01(self.collapse_deficit) - 0.36) / 0.54)
            collapse_shunt = 0.55 * (eff_collapse ** 1.5)
            base_shunt = min(0.70, base_shunt + (1.0 - base_shunt) * collapse_shunt)
        else:
            base_shunt = min(0.70, base_shunt)
        if self.bronch_absorption_shunt > 0.0:
            bronch_shunt = clamp01(self.bronch_absorption_shunt * hpv_shunt_mult)
            base_shunt = min(0.75, base_shunt + (1.0 - base_shunt) * bronch_shunt)
        if self.crisis_shunt > 0.0:
            crisis = min(0.80, max(0.0, self.crisis_shunt))
            base_shunt = min(0.90, base_shunt + (1.0 - base_shunt) * crisis)
        if self.extra_shunt > 0.0:
            extra = min(0.95, max(0.0, self.extra_shunt * hpv_shunt_mult))
            return min(0.95, base_shunt + (1.0 - base_shunt) * extra)
        return base_shunt

    def advance(self, dt: float, pressure_area: float) -> bool:
        """Accumulate distending pressure; change aeration at fixed physical times."""
        if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(pressure_area):
            return False
        self.elapsed += dt
        self.pressure_area += pressure_area
        if self.elapsed < self.INTERVAL - 1e-12:
            return False
        pressure = self.pressure_area / self.elapsed
        fraction = 1.0 / (1.0 + math.exp(clamp((self.opening_midpoint - pressure) / self.OPENING_WIDTH, -700.0, 700.0)))
        target = self.min_recruited + (1.0 - self.min_recruited) * fraction
        opening = self.OPENING_RATE if target > self.recruited else 0.0
        spont_w = clamp01(float(self.spontaneous_breathing)) if self.glottic_intact else 0.0
        # Postoperative FRC recovery tracks site- and BMI-dependent atelectasis
        # clearance (Wahba 1975; Putensen-Himmer 1992; Eichenberger 2002).
        spontaneous_cap = max(self.recruited, 1.0 - self.atelectatic)
        if spont_w > 0.0 and self.recruited < spontaneous_cap - 1e-12:
            spont_base_rate = (
                max(self.awake_clearance_rate, 0.002 * self._obesity_clearance)
                if self.surgical_site == "other"
                else self.awake_clearance_rate
            )
            spontaneous = spont_base_rate * (1.0 - self.unconscious) * spont_w
        else:
            spontaneous = 0.0
        closing = max(0.0, self.bulk_closing_pressure - pressure) / 300.0
        minimum = 1.0 - (1.0 - self.min_recruited) * self.unconscious
        if self.recruited <= minimum:
            closing = 0.0
        rate = opening + spontaneous + closing
        if rate > 0.0:
            equilibrium = (opening * target + spontaneous * spontaneous_cap + closing * minimum) / rate
            if equilibrium != self.recruited:
                self.recruited = equilibrium + (self.recruited - equilibrium) * math.exp(-rate * self.elapsed)
        # Low-pressure small-airway reopening/closure responds to PEEP 0-10 cmH2O
        # without clearing dense CT atelectatic shunt (Maisch 2008; Reinius 2009).
        s_open_frac = 1.0 / (
            1.0 + math.exp(clamp((self.small_airway_open_pressure - pressure) / self.SMALL_AIRWAY_OPEN_WIDTH, -700.0, 700.0))
        )
        s_open = self.SMALL_AIRWAY_OPEN_RATE * max(0.0, s_open_frac - 0.02) / 0.98
        s_awake = 0.015 * (1.0 - self.unconscious) * spont_w if spont_w > 0.0 else 0.0
        closing_add = max(0.0, float(self.closing_pressure_add)) if math.isfinite(self.closing_pressure_add) else 0.0
        eff_small_close = self.small_airway_close_pressure + 0.5 * closing_add
        if pressure < eff_small_close and self.unconscious > 0.0:
            s_close = (
                self.SMALL_AIRWAY_CLOSE_RATE
                * self.unconscious
                * (eff_small_close - pressure)
                / eff_small_close
            )
        else:
            s_close = 0.0
        s_min = 1.0 - self.unconscious
        if self.small_airway_open <= s_min:
            s_close = 0.0
        s_rate = s_open + s_awake + s_close
        if s_rate > 0.0:
            s_eq = (s_open * 1.0 + s_awake * 1.0 + s_close * s_min) / s_rate
            if s_eq != self.small_airway_open:
                self.small_airway_open = clamp01(
                    s_eq + (self.small_airway_open - s_eq) * math.exp(-s_rate * self.elapsed)
                )
            elif self.small_airway_open < 0.0:
                self.small_airway_open = 0.0
            elif self.small_airway_open > 1.0:
                self.small_airway_open = 1.0
        # Gas composition changes shunt separately from bulk compliance (Rothen 1995).
        closed_target = self.max_atelectatic * (1.0 - fraction)
        s = self.persistent_share
        reopening = self.OPENING_RATE if self.atelectatic > closed_target else 0.0
        reopening_p = self.OPENING_RATE if self.persistent_atelectatic > s * closed_target else 0.0
        awake_reopening = self.awake_clearance_rate * (1.0 - self.unconscious) * spont_w if spont_w > 0.0 else 0.0
        persistent_rate = self.persistent_clearance_rate * (1.0 - self.unconscious) * spont_w if spont_w > 0.0 else 0.0
        closed_max = self.max_atelectatic * self.unconscious
        pulm_circ = clamp01(self.pulmonary_circulation)
        eff_closing_p = self.closing_pressure + closing_add
        if pressure < eff_closing_p and closed_max > 0.0 and pulm_circ > 0.0:
            raw_absorption = (
                self.ABSORPTION_RATE
                * pulm_circ
                * math.exp(-self.INERT_GAS_PROTECTION * self.inert_fraction)
                * (eff_closing_p - pressure) / eff_closing_p
            )
            absorption = raw_absorption if self.atelectatic < closed_max else 0.0
            absorption_p = raw_absorption if self.persistent_atelectatic < s * closed_max else 0.0
        else:
            absorption = absorption_p = 0.0

        p0 = min(self.persistent_atelectatic, self.atelectatic)
        p_rate = reopening_p + persistent_rate + absorption_p
        if p_rate > 0.0:
            p_eq = (reopening_p * s * closed_target + absorption_p * s * closed_max) / p_rate
            dp0 = p0 - p_eq
            if dp0 != 0.0:
                exp_pers = math.exp(-p_rate * self.elapsed)
                p_new = p_eq + dp0 * exp_pers
            else:
                exp_pers = 1.0
                p_new = p0
        else:
            p_eq = p0
            dp0 = 0.0
            exp_pers = 1.0
            p_new = p0

        total = reopening + awake_reopening + absorption
        if total > 0.0:
            eq_const = (reopening * closed_target + absorption * closed_max + awake_reopening * p_eq) / total
            da0 = self.atelectatic - eq_const
            if da0 != 0.0 or (awake_reopening > 0.0 and dp0 != 0.0):
                exp_total = math.exp(-total * self.elapsed)
                if awake_reopening > 0.0 and dp0 != 0.0:
                    if abs(total - p_rate) > 1e-12:
                        pers_term = dp0 * (awake_reopening / (total - p_rate)) * (exp_pers - exp_total)
                    else:
                        pers_term = dp0 * awake_reopening * self.elapsed * exp_total
                else:
                    pers_term = 0.0
                self.atelectatic = eq_const + da0 * exp_total + pers_term
        self.persistent_atelectatic = max(0.0, min(p_new, self.atelectatic))
        if self.lung_water > self.FLOOD_ONSET:
            flood = min(self.FLOOD_MAX, self.FLOOD_SLOPE * (self.lung_water - self.FLOOD_ONSET))
            low, high = self.FLOOD_RELIEF_PRESSURES
            relief = self.FLOOD_RELIEF_MAX * clamp01((pressure - low) / (high - low))
            flood *= 1.0 - relief
        else:
            flood = 0.0
        if flood != self.flooded:
            self.flooded = flood + (self.flooded - flood) * math.exp(-self.FLOOD_RATE * self.elapsed)
        if self.bronchospasm > 0.25:
            sev = clamp01((self.bronchospasm - 0.25) / 0.75)
            bronch_shunt_target = self.BRONCH_SHUNT_MAX * (sev ** 1.8) * math.exp(-5.0 * self.inert_fraction)
        else:
            sev = 0.0
            bronch_shunt_target = 0.0
        if bronch_shunt_target != self.bronch_absorption_shunt or self.bronch_absorption_shunt > 0.0:
            recruit_rate = self.OPENING_RATE * fraction * clamp01((fraction - 0.20) / 0.15)
            if bronch_shunt_target != self.bronch_absorption_shunt or recruit_rate > 0.0:
                if bronch_shunt_target > self.bronch_absorption_shunt:
                    drive_rate = (pulm_circ / self.BRONCH_SHUNT_TAU_ON) if pulm_circ > 0.0 else 0.0
                elif bronch_shunt_target < self.bronch_absorption_shunt:
                    passive_tau = (
                        self.BRONCH_SHUNT_TAU_OFF
                        + (self.BRONCH_SHUNT_PERSIST_TAU_OFF - self.BRONCH_SHUNT_TAU_OFF) * sev
                    )
                    drive_rate = 1.0 / passive_tau
                else:
                    drive_rate = 0.0
                tot_rate = drive_rate + recruit_rate
                if tot_rate > 0.0:
                    eq_shunt = (drive_rate * bronch_shunt_target) / tot_rate
                    self.bronch_absorption_shunt = (
                        eq_shunt
                        + (self.bronch_absorption_shunt - eq_shunt) * math.exp(-self.elapsed * tot_rate)
                    )
        self.elapsed = self.pressure_area = 0.0
        return True

    @property
    def _open_compliance(self) -> float:
        """Baseline respiratory-system compliance before external chest-wall stiffening, L/cmH2O."""
        key = (self.recruited, self.flooded, self.pleural_collapse, self.small_airway_open, self.reference_compliance)
        if key == self._open_comp_cache_key:
            return self._open_comp_cache_val
        non_dense = (1.0 - self.flooded) * (1.0 - clamp01(self.pleural_collapse))
        if non_dense <= 0.0:
            val = 0.0
        else:
            dense_scale = ((self.recruited / self.REFERENCE_RECRUITED) ** 0.45) * non_dense
            low_p_scale = 1.0 - self.small_airway_compliance_weight * (1.0 - self.small_airway_open)
            val = self.reference_compliance * self.baseline_chest_wall_stiffness * dense_scale * low_p_scale
        self._open_comp_cache_key = key
        self._open_comp_cache_val = val
        return val

    @property
    def effective_chest_wall_stiffness(self) -> float:
        """Total elastance ratio combining baseline, multiplicative, and additive chest-wall elastance."""
        cw_s = self.chest_wall_stiffness
        base_stiff = (max(0.2, cw_s) if math.isfinite(cw_s) else 1.0) * self.baseline_chest_wall_stiffness
        ecw_add = self.chest_wall_elastance_add
        if not (0.0 < ecw_add < math.inf):
            if math.isinf(ecw_add) and ecw_add > 0.0:
                ecw_add = 1e4
            else:
                return base_stiff
        c_open = self._open_compliance
        if c_open <= 0.0:
            return base_stiff
        return base_stiff + c_open * ecw_add * self._lean_elastance_scale

    @property
    def static_compliance(self) -> float:
        """Low-inflation compliance at the current aeration, L/cmH2O."""
        c_open = self._open_compliance
        if c_open <= 0.0:
            return 0.0
        cw_s = self.chest_wall_stiffness
        base_stiff = (max(0.2, cw_s) if math.isfinite(cw_s) else 1.0) * self.baseline_chest_wall_stiffness
        ecw_add = self.chest_wall_elastance_add
        if not (0.0 < ecw_add < math.inf):
            if math.isinf(ecw_add) and ecw_add > 0.0:
                ecw_add = 1e4
            else:
                return c_open / base_stiff
        return c_open / (base_stiff + c_open * ecw_add * self._lean_elastance_scale)

    def static_mechanics(self, volume: float) -> tuple[float, float]:
        """Static recoil and tangent compliance at an absolute gas volume (L)."""
        raw_c_open = self._open_compliance
        relaxed = self.relaxed_volume
        cw_s = self.chest_wall_stiffness
        ecw_add = self.chest_wall_elastance_add
        cache_key = (raw_c_open, relaxed, cw_s, ecw_add, volume)
        if cache_key == self._static_mech_cache_key:
            return self._static_mech_cache_val
        if raw_c_open <= 0.0:
            compliance = 1e-4
            c_open = 1e-4
        else:
            base_stiff = (max(0.2, cw_s) if math.isfinite(cw_s) else 1.0) * self.baseline_chest_wall_stiffness
            if not (0.0 < ecw_add < math.inf):
                stiff = (
                    base_stiff + raw_c_open * 1e4 * self._lean_elastance_scale
                    if (math.isinf(ecw_add) and ecw_add > 0.0)
                    else base_stiff
                )
            else:
                stiff = base_stiff + raw_c_open * ecw_add * self._lean_elastance_scale
            static_c = raw_c_open / stiff
            compliance = static_c if static_c > 1e-4 else 1e-4
            c_open = raw_c_open if raw_c_open > compliance else compliance
        vol = volume if math.isfinite(volume) else relaxed
        dv = vol - relaxed
        inflation = dv / compliance
        if inflation < -15.0:
            neg_headroom = 20.0
            recoil = -15.0 - neg_headroom * math.tanh((-15.0 - inflation) / neg_headroom)
            res = (recoil, compliance)
            self._static_mech_cache_key = cache_key
            self._static_mech_cache_val = res
            return res
        # Alveolar overdistension stiffening depends on transpulmonary/lung inflation
        # rather than chest-wall or pneumoperitoneum elastance (Loring 2014).
        lung_inflation = dv / c_open
        excess = max(0.0, lung_inflation - 16.0)
        eff_excess = min(excess, 20.0)
        cubic = (eff_excess ** 3) / 1400.0
        cubic_slope = (3.0 * eff_excess * eff_excess / 1400.0) / c_open
        if excess > 20.0:
            cubic += (3.0 * 20.0 * 20.0 / 1400.0) * (excess - 20.0)
        raw_recoil = inflation + cubic
        raw_elastance = (1.0 / compliance) + cubic_slope
        r20 = 36.0 + (20.0 ** 3) / 1400.0
        if raw_recoil <= r20:
            res = (raw_recoil, max(1e-4, 1.0 / raw_elastance))
            self._static_mech_cache_key = cache_key
            self._static_mech_cache_val = res
            return res
        # Bound trapped-gas recoil smoothly under severe collapse/flooding so static
        # recoil cannot diverge while maintaining stiff tangent compliance.
        headroom = 65.0 - r20
        recoil = r20 + headroom * math.tanh((raw_recoil - r20) / headroom)
        cap_excess = min(excess, 40.0)
        elastance = (1.0 / compliance) + (3.0 * cap_excess * cap_excess / 1400.0) / c_open
        res = (recoil, max(1e-4, 1.0 / elastance))
        self._static_mech_cache_key = cache_key
        self._static_mech_cache_val = res
        return res
