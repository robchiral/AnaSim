"""Core temperature with anesthetic heat redistribution and shivering."""

import math

from anasim.core.constants import (
    SHIVER_BASE_THRESHOLD,
    SHIVER_BIS_FULL,
    SHIVER_BIS_ON,
    SHIVER_DELTA_FULL,
    SHIVER_DEPTH_DROP_MAX,
    SHIVER_MAX_MULTIPLIER,
    SHIVER_REMI_DROP_MAX,
    SHIVER_TAU_OFF,
    SHIVER_TAU_ON,
    TEMP_METABOLIC_COEFFICIENT,
    ThermalTuning,
)
from anasim.core.utils import clamp, clamp01, clamp_finite, hill_function
from anasim.patient.patient import Patient


def dex_vasoconstriction_shift_c(ce_dex_resp: float) -> float:
    """Talke 1997: dexmedetomidine linear vasoconstriction threshold drop (-1.61 °C/(ng/mL), capped)."""
    val = clamp_finite(ce_dex_resp, 0.0, 1e6, 0.0)
    if val <= 0.0:
        return 0.0
    return min(3.5, 1.61 * val)


def dex_shivering_shift_c(ce_dex_resp: float) -> float:
    """Talke 1997: dexmedetomidine linear shivering threshold drop (-2.40 °C/(ng/mL), capped)."""
    val = clamp_finite(ce_dex_resp, 0.0, 1e6, 0.0)
    if val <= 0.0:
        return 0.0
    return min(4.5, 2.40 * val)


def age_vasoconstriction_shift(age: float) -> float:
    """Ozaki 1997: additional anesthetized vasoconstriction threshold drop (°C) with age."""
    return 0.55 * clamp01((age - 45.0) / 30.0)


def age_shivering_shift(age: float) -> float:
    """Calibrated elderly shivering threshold drop (°C; informed by Vassilieff 1995 spinal data,
    where >=80 yr patients shivered 0.9 °C lower with cephalad spread contributing the remainder)."""
    return 0.65 * clamp01((age - 60.0) / 25.0)


def cold_vasoparesis(temp_c: float) -> float:
    """Smooth-muscle vasoconstriction attenuation during moderate-to-severe hypothermia."""
    return clamp(1.0 - 0.18 * max(0.0, 32.5 - temp_c), 0.2, 1.0)


class ThermalModel:
    """Core heat balance, anesthetic depth, and the metabolic rate they set."""

    def __init__(self, patient: Patient, tuning: ThermalTuning | None = None):
        self.tuning = tuning or ThermalTuning()
        # 70 W baseline for a 40 yr, 70 kg, 170 cm male; shares Patient.bmr_scale() with RespiratoryModel.
        self.heat_production_basal = 70.0 * patient.bmr_scale() * patient.pregnancy.metabolism  # W
        # Excess adipose tissue above BMI 25 has lower specific heat (~2300 J/kg/K)
        # than normal body composition (~3470 J/kg/K).
        normal_weight = 25.0 * (patient.height / 100.0) ** 2
        excess_fat = max(0.0, patient.weight - normal_weight)
        base_mass = patient.weight - excess_fat
        self.heat_capacity = (
            base_mass * self.tuning.specific_heat_j_kg_k + excess_fat * 2300.0
        )  # J/K
        self._inv_heat_capacity = 1.0 / self.heat_capacity
        self.surface_area = patient.bsa  # m^2
        self._bsa_scale = self.surface_area / 1.9
        # Kurz 1995a (Anesth Analg 80:562): first-hour redistribution core cooling
        # falls linearly with weight-to-surface-area ratio (~1.4 °C near 38 kg/m²
        # vs ~0.5 °C near 55 kg/m²) because obese periphery is warmer preoperatively.
        wt_per_bsa = patient.weight / max(0.5, self.surface_area)
        self.redistribution_morphometric_factor = clamp(1.0 - 0.042 * (wt_per_bsa - 38.7), 0.22, 1.15)
        # Awake vasomotor tone holds core temperature at baseline: heat loss
        # matches basal production there. Anchor conductance at >= 36.5 °C so
        # hypothermic startups do not distort skin conductance after rewarming.
        conductance_ref_temp = max(patient.baseline_temp, 36.5)
        basal_temp_factor = max(0.25, TEMP_METABOLIC_COEFFICIENT ** (37.0 - conductance_ref_temp))
        self.awake_conductance = (
            self.heat_production_basal * basal_temp_factor
            / max(1.0, conductance_ref_temp - self.tuning.ambient_temp_c)
        )
        # Scale anesthetized conductance from adult-plateau awake conductance so cooling
        # matches across sex (Kurz 1995a; Ozaki 1997) while post-60 BMR decline speeds cooling.
        ref_bsa_scale = (0.007184 * (70.0**0.425) * (170.0**0.725)) / 1.9
        ref_awake_conductance = 70.0 / max(1.0, 37.0 - self.tuning.ambient_temp_c)
        anesthetized_ratio = max(
            1.12,
            (self.tuning.anesthetized_conductance_w_per_c * ref_bsa_scale) / ref_awake_conductance,
        )
        adult_awake_conductance = self.awake_conductance / Patient.bmr_age_factor(patient.age)
        self._anesthetized_conductance = max(
            1.12 * self.awake_conductance,
            anesthetized_ratio * adult_awake_conductance,
        )
        self._plateau_conductance = 0.72 * self.awake_conductance
        self.baseline_temp = patient.baseline_temp
        self._base_ref_temp = max(patient.baseline_temp, 37.0)
        self._age_vc_shift = age_vasoconstriction_shift(patient.age)
        self._age_shiver_shift = age_shivering_shift(patient.age)
        self.redistributed_heat_j = 0.0  # Core heat moved to the periphery
        self.depth_index = 0.0
        self.shiver_level = 0.0
        self.metabolic_factor = 1.0
        self.extra_heat_w = 0.0
        self._pending_fluid_heat_j = 0.0
        self._pending_ec_heat_j = 0.0
        # Two-compartment peripheral tissue temperature tracked continuously so
        # extracorporeal cooling/rewarming and post-CPB afterdrop (Rajek 1998;
        # Rajek 2000) engage and disengage with zero enthalpy discontinuity.
        self.peripheral_temp_c = self._equilibrium_peripheral_temp(patient.baseline_temp, 0.0)
        self._extracorporeal_thermal_engaged = False
        self._thermal_2cpt_weight = 0.0

    def reset(self) -> None:
        """Reset transient thermal redistribution, shivering, fluid/EC heat, and shell state."""
        self.redistributed_heat_j = 0.0
        self.depth_index = 0.0
        self.shiver_level = 0.0
        self.metabolic_factor = 1.0
        self.extra_heat_w = 0.0
        self._pending_fluid_heat_j = 0.0
        self._pending_ec_heat_j = 0.0
        self.peripheral_temp_c = self._equilibrium_peripheral_temp(self.baseline_temp, 0.0)
        self._extracorporeal_thermal_engaged = False
        self._thermal_2cpt_weight = 0.0

    def _equilibrium_peripheral_temp(self, core_temp_c: float, depth_index: float) -> float:
        """Steady-state passive peripheral shell temperature (°C) at core_temp_c and depth_index."""
        t_core = clamp_finite(core_temp_c, 15.0, self.tuning.temp_max_c, self.baseline_temp)
        depth = clamp01(depth_index)
        cond = self.awake_conductance + (self._anesthetized_conductance - self.awake_conductance) * depth
        k_cp_ref = (24.0 + 28.0 * depth) * self._bsa_scale
        periph_eff = 0.80 * cond
        periph_cond = (
            (periph_eff * k_cp_ref) / (k_cp_ref - periph_eff)
            if k_cp_ref > periph_eff + 0.5
            else periph_eff
        )
        t_periph = (k_cp_ref * t_core + periph_cond * self.tuning.ambient_temp_c) / max(1.0, k_cp_ref + periph_cond)
        if depth > 0.0:
            for _ in range(8):
                eff_vc = 0.20 * clamp01((35.5 - t_periph) / 4.5)
                k_cp = (24.0 + 28.0 * depth * (1.0 - 0.65 * eff_vc)) * self._bsa_scale
                t_periph = (k_cp * t_core + periph_cond * self.tuning.ambient_temp_c) / max(1.0, k_cp + periph_cond)
        return float(clamp(t_periph, 15.0, self.tuning.temp_max_c))

    def add_fluid_heat_j(
        self, volume_ml: float, infusate_temp_c: float, core_temp_c: float, *, is_blood: bool = False,
        extracorporeal: bool = False,
    ) -> None:
        """Accumulate sensible heat transfer (J) from infused fluids, blood products, or circuit fluids."""
        if not math.isfinite(volume_ml + infusate_temp_c + core_temp_c) or volume_ml <= 0.0:
            return
        specific_heat_j_per_ml_c = 3.85 if is_blood else 4.186
        heat_j = volume_ml * specific_heat_j_per_ml_c * (infusate_temp_c - core_temp_c)
        if not math.isfinite(heat_j):
            return
        if extracorporeal:
            updated = self._pending_ec_heat_j + heat_j
            if math.isfinite(updated):
                self._pending_ec_heat_j = updated
        else:
            updated = self._pending_fluid_heat_j + heat_j
            if math.isfinite(updated):
                self._pending_fluid_heat_j = updated

    def scale_pending_extracorporeal_heat(self, keep_fraction: float) -> None:
        """Scale unmixed extracorporeal fluid heat on partial or complete circuit discard."""
        keep = clamp_finite(keep_fraction, 0.0, 1.0, 0.0)
        self._pending_ec_heat_j *= keep
        if abs(self._pending_ec_heat_j) < 1.0:
            self._pending_ec_heat_j = 0.0

    def vasoconstriction_threshold(
        self,
        opioid_effect: float = 0.0,
        neuraxial_vc_shift_c: float = 0.0,
        *,
        depth_index: float | None = None,
        sepsis_severity: float = 0.0,
        dex_vc_shift_c: float = 0.0,
    ) -> float:
        """Central thermoregulatory vasoconstriction threshold (°C).

        General anesthesia shifts the threshold steeply (Sessler 2000; Ozaki 1997;
        Kurz 1995c), neuraxial block adds a modest ~0.4-0.5 °C shift (Kurz 1993),
        dexmedetomidine lowers it linearly at 1.61 °C/(ng/mL) (Talke 1997), and
        pyrogenic fever shifts the setpoint upward while partially offsetting
        volatile vasoconstriction suppression (Lenhardt 1999).
        """
        ga_depth = clamp01(self.depth_index if depth_index is None else depth_index)
        sepsis = clamp01(sepsis_severity)
        ga_drop = (2.4 + self._age_vc_shift) * ga_depth * (1.0 - 0.35 * sepsis)
        safe_nx_vc = clamp_finite(neuraxial_vc_shift_c, 0.0, 5.0, 0.0)
        safe_dex_vc = clamp_finite(dex_vc_shift_c, 0.0, 5.0, 0.0)
        return (
            self._base_ref_temp
            + 1.6 * sepsis
            - 0.3
            - ga_drop
            - SHIVER_REMI_DROP_MAX * clamp01(opioid_effect)
            - safe_nx_vc
            - safe_dex_vc
        )

    def shivering_threshold(
        self,
        opioid_effect: float = 0.0,
        neuraxial_shiver_shift_c: float = 0.0,
        *,
        depth_index: float | None = None,
        sepsis_severity: float = 0.0,
        dex_shiver_shift_c: float = 0.0,
    ) -> float:
        """Central shivering threshold (°C; Kurz 1993, Ozaki 1994, Vassilieff 1995,
        Talke 1997 dexmedetomidine -2.40 °C/(ng/mL); fever shift extrapolated from
        sweating/vasoconstriction in Lenhardt 1999)."""
        ga_depth = clamp01(self.depth_index if depth_index is None else depth_index)
        sepsis = clamp01(sepsis_severity)
        base_shiver = self._base_ref_temp - (37.0 - SHIVER_BASE_THRESHOLD)
        safe_nx_shiver = clamp_finite(neuraxial_shiver_shift_c, 0.0, 5.0, 0.0)
        safe_dex_shiver = clamp_finite(dex_shiver_shift_c, 0.0, 5.0, 0.0)
        return (
            base_shiver
            + 1.6 * sepsis
            - SHIVER_DEPTH_DROP_MAX * ga_depth
            - SHIVER_REMI_DROP_MAX * clamp01(opioid_effect)
            - safe_nx_shiver
            - safe_dex_shiver
            - max(self._age_shiver_shift, self._age_vc_shift * ga_depth)
        )

    @staticmethod
    def _perfusion_weight(perfusing: bool | float) -> float:
        if isinstance(perfusing, bool):
            return 1.0 if perfusing else 0.0
        return clamp_finite(perfusing, 0.0, 1.0, 0.0)

    def _target_shivering_scaled(
        self,
        temp_c: float,
        bis: float,
        opioid_effect: float,
        muscle_factor: float,
        unconscious: float,
        perf_scale: float,
        neuraxial_shiver_shift_c: float,
        neuraxial_muscle_keep: float,
        brainstem_viability: float,
        sepsis_severity: float,
        dex_shiver_shift_c: float = 0.0,
    ) -> float:
        viability = clamp01(brainstem_viability)
        if perf_scale <= 0.0 or temp_c <= 31.0 or viability <= 0.0:
            return 0.0
        threshold = self.shivering_threshold(
            opioid_effect, neuraxial_shiver_shift_c, sepsis_severity=sepsis_severity,
            dex_shiver_shift_c=dex_shiver_shift_c,
        )
        temp_deficit = max(0.0, threshold - temp_c)
        cold_drive = clamp01(temp_deficit / SHIVER_DELTA_FULL)
        if temp_c < 33.0:
            # Brown 2012: shivering ceases below 32 °C (modeled as tapering from 33 °C to zero at 31 °C).
            cold_drive *= clamp01((temp_c - 31.0) / 2.0)

        emergence_bis = clamp01((bis - SHIVER_BIS_ON) / (SHIVER_BIS_FULL - SHIVER_BIS_ON))
        emergence = min(emergence_bis, clamp01(1.0 - unconscious))
        # Anesthetics lower the shivering threshold above and attenuate gain rather than
        # imposing a hard zero gate when core temperature falls below the anesthetized threshold.
        anesthetic_gain = 0.35 + 0.65 * emergence
        return clamp01(
            cold_drive * anesthetic_gain * muscle_factor * clamp01(neuraxial_muscle_keep) * viability * perf_scale
        )

    def target_shivering(
        self, temp_c: float, bis: float, opioid_effect: float, muscle_factor: float,
        unconscious: float = 0.0, *, perfusing: bool | float = True,
        neuraxial_shiver_shift_c: float = 0.0,
        neuraxial_muscle_keep: float = 1.0,
        brainstem_viability: float = 1.0,
        circulation: float | None = None,
        sepsis_severity: float = 0.0,
        dex_shiver_shift_c: float = 0.0,
    ) -> float:
        """Equilibrium shivering intensity (0-1) from cold, emergence, opioids, muscle strength, and perfusion."""
        perf_w = self._perfusion_weight(perfusing)
        if perf_w <= 0.0:
            return 0.0
        perf_scale = perf_w * (1.0 if circulation is None else clamp01(circulation))
        return self._target_shivering_scaled(
            temp_c, bis, opioid_effect, muscle_factor, unconscious, perf_scale,
            neuraxial_shiver_shift_c, neuraxial_muscle_keep, brainstem_viability, sepsis_severity,
            dex_shiver_shift_c,
        )

    def depth_and_metabolism(
        self, temp_c: float, prop_ce: float, mac: float, shiver_level: float = 0.0,
        *, ce_dex: float = 0.0,
    ) -> tuple[float, float]:
        """Return the anesthetic depth index and metabolic rate relative to baseline."""
        tuning = self.tuning
        if math.isfinite(temp_c + prop_ce + mac):
            safe_temp = clamp(temp_c, 10.0, 45.0)
            safe_prop = clamp(prop_ce, 0.0, 1e6)
            safe_mac = clamp(mac, 0.0, 1e6)
        else:
            safe_temp = clamp_finite(temp_c, 10.0, 45.0, 37.0)
            safe_prop = clamp_finite(prop_ce, 0.0, 1e6, 0.0)
            safe_mac = clamp_finite(mac, 0.0, 1e6, 0.0)
        safe_shiver = clamp01(shiver_level)
        depth_index = safe_mac + safe_prop / tuning.depth_propofol_scale
        met_depth = safe_mac + safe_prop / tuning.metabolic_propofol_scale
        metabolic_factor = TEMP_METABOLIC_COEFFICIENT ** (37.0 - safe_temp) if safe_temp != 37.0 else 1.0
        metabolic_factor *= 1.0 - tuning.metabolic_reduction_max * clamp01(met_depth)
        dex_safe = clamp_finite(ce_dex, 0.0, 1e6, 0.0)
        if dex_safe > 0.0:
            # Belleville 1992: 1-2 mcg/kg dexmedetomidine lowers VO2 ~17.5% at 60 min
            # (overlapping sub-additively with GA metabolic suppression).
            dex_met_drop = 0.16 * hill_function(dex_safe, 0.50, 1.2)
            metabolic_factor *= 1.0 - dex_met_drop * (1.0 - clamp01(met_depth))
        # 0.93/°C gives Q10 ~2.07; combined with 20% anesthetic depression, 20 °C VO2 is ~23%
        # of awake normothermic baseline (matching Fox 1982: 20 °C human CPB asymptote 35 vs
        # 160 mL/min/m^2 normothermic animal composite, ~22%, apparent Q10 ~2.4); 0.12 floor preserves DHCA to 15-18 °C.
        metabolic_factor = max(0.12, metabolic_factor) * (1.0 + SHIVER_MAX_MULTIPLIER * safe_shiver)
        return depth_index, metabolic_factor

    def update_depth(self, temp_c: float, prop_ce: float, mac: float, *, ce_dex: float = 0.0) -> None:
        self.depth_index, self.metabolic_factor = self.depth_and_metabolism(
            temp_c, prop_ce, mac, self.shiver_level, ce_dex=ce_dex,
        )

    def redistribution_target_j(self, depth_index: float) -> float:
        """Core heat moved to the periphery at steady anesthetic depth."""
        return (
            self.tuning.redistribution_core_drop_c
            * self.redistribution_morphometric_factor
            * clamp01(depth_index)
            * self.heat_capacity
        )

    def settle_at_depth(self) -> None:
        """Start as if the current depth had been held: no shivering, redistribution and shell settled."""
        self.shiver_level = 0.0
        self.redistributed_heat_j = self.redistribution_target_j(self.depth_index)
        self.peripheral_temp_c = self._equilibrium_peripheral_temp(self.baseline_temp, self.depth_index)

    def step_shivering(
        self, dt: float, temp_c: float, bis: float, opioid_effect: float, muscle_factor: float,
        unconscious: float = 0.0, *, perfusing: bool | float = True,
        neuraxial_shiver_shift_c: float = 0.0,
        neuraxial_muscle_keep: float = 1.0,
        brainstem_viability: float = 1.0,
        circulation: float | None = None,
        sepsis_severity: float = 0.0,
        dex_shiver_shift_c: float = 0.0,
    ) -> float:
        """Advance shivering intensity (0-1) from cold, emergence, opioid effect, and muscle strength."""
        if not math.isfinite(dt) or dt <= 0.0:
            return self.shiver_level
        perf_w = self._perfusion_weight(perfusing)
        circ_eff = perf_w * (1.0 if circulation is None else clamp01(circulation))
        target = self._target_shivering_scaled(
            temp_c, bis, opioid_effect, muscle_factor, unconscious, circ_eff,
            neuraxial_shiver_shift_c, neuraxial_muscle_keep, brainstem_viability, sepsis_severity,
            dex_shiver_shift_c,
        )
        if target != self.shiver_level:
            if target > self.shiver_level:
                tau = SHIVER_TAU_ON
            else:
                # Smoothly accelerate shivering decay at low flow without a zero-flow cliff.
                tau = SHIVER_TAU_OFF * max(0.06, clamp01(circ_eff / 0.25))
            self.shiver_level = clamp01(
                self.shiver_level + (target - self.shiver_level) * -math.expm1(-dt / tau)
            )
            if target == 0.0 and self.shiver_level < 1e-4:
                self.shiver_level = 0.0
        return self.shiver_level

    def step_temperature(self, dt: float, temp_c: float, warmer_target_c: float,
                         surface_cooling: bool = False, *,
                         oxygen_supply_fraction: float = 1.0,
                         sepsis_severity: float = 0.0,
                         perfusing: bool | float = True,
                         opioid_effect: float = 0.0,
                         extracorporeal_heat_w: float = 0.0,
                         extracorporeal_active: bool | float = False,
                         neuraxial_redistribution_depth: float = 0.0,
                         neuraxial_vc_shift_c: float = 0.0,
                         neuraxial_sweat_shift_c: float = 0.0,
                         neuraxial_vasoconst_block: float | None = None,
                         circulation: float | None = None,
                         brainstem_viability: float = 1.0,
                         dex_vc_shift_c: float = 0.0) -> float:
        """Return core temperature after metabolic heat, environmental loss, and redistribution.

        A forced-air warmer target of 0 °C is off. When extracorporeal support
        (ECMO or CPB) has been engaged, a coupled peripheral thermal compartment
        tracks limb/subcutaneous heat storage so CPB cooling, rewarming, and
        post-bypass core afterdrop (Rajek 1998; Rajek 2000) emerge naturally.
        """
        if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(temp_c):
            return float(temp_c) if math.isfinite(temp_c) else self.baseline_temp
        dt = min(dt, 3600.0)
        if math.isfinite(
            warmer_target_c + extracorporeal_heat_w + neuraxial_vc_shift_c + neuraxial_sweat_shift_c + dex_vc_shift_c
        ):
            warmer_target_c = clamp(warmer_target_c, 0.0, 45.0)
            extracorporeal_heat_w = clamp(extracorporeal_heat_w, -5000.0, 5000.0)
            neuraxial_vc_shift_c = clamp(neuraxial_vc_shift_c, 0.0, 5.0)
            neuraxial_sweat_shift_c = clamp(neuraxial_sweat_shift_c, 0.0, 5.0)
            dex_vc_shift_c = clamp(dex_vc_shift_c, 0.0, 5.0)
        else:
            warmer_target_c = clamp_finite(warmer_target_c, 0.0, 45.0, 0.0)
            extracorporeal_heat_w = clamp_finite(extracorporeal_heat_w, -5000.0, 5000.0, 0.0)
            neuraxial_vc_shift_c = clamp_finite(neuraxial_vc_shift_c, 0.0, 5.0, 0.0)
            neuraxial_sweat_shift_c = clamp_finite(neuraxial_sweat_shift_c, 0.0, 5.0, 0.0)
            dex_vc_shift_c = clamp_finite(dex_vc_shift_c, 0.0, 5.0, 0.0)
        opioid_effect = clamp01(opioid_effect)
        sepsis_severity = clamp01(sepsis_severity)
        neuraxial_redistribution_depth = clamp01(neuraxial_redistribution_depth)
        tuning = self.tuning
        ga_depth = clamp01(self.depth_index)
        viability = clamp01(brainstem_viability)
        # Brain death produces poikilothermic loss of cutaneous vasoconstrictor tone,
        # while neuraxial sympathetic redistribution requires intact central outflow.
        redist_depth = clamp01(max(self.depth_index, neuraxial_redistribution_depth * viability, 1.0 - viability))

        aerobic_gate = clamp01(oxygen_supply_fraction)
        production = (
            self.heat_production_basal * max(0.12, self.metabolic_factor) * aerobic_gate
            + self.extra_heat_w
        )
        perf_w = self._perfusion_weight(perfusing)
        circ = perf_w if circulation is None else clamp01(circulation)
        thermo_scale = perf_w * circ * viability
        # Phase-3 thermoregulatory vasoconstriction (Sessler 2000; opioid shift in
        # Kurz 1995c; age shift in Ozaki 1997; neuraxial shift in Kurz 1993): below
        # the vasoconstriction threshold, cutaneous constriction limits passive heat
        # loss to establish a thermal plateau. Scaling convective transfer smoothly
        # with circulation avoids low-flow cliffs and bounds zero-flow heat loss to conduction.
        vasoconst = 0.0
        cond_perf = self.awake_conductance + (self._anesthetized_conductance - self.awake_conductance) * redist_depth
        vasoconst_threshold = self.vasoconstriction_threshold(
            opioid_effect, neuraxial_vc_shift_c, sepsis_severity=sepsis_severity,
            dex_vc_shift_c=dex_vc_shift_c,
        )
        # Neuraxial sympathectomy prevents vasoconstriction in blocked lower-body dermatomes,
        # leaving only unblocked upper-body skin to constrict (Kurz 1993; Matsukawa 1995b).
        nx_vc_block = (
            clamp_finite(neuraxial_vasoconst_block, 0.0, 1.0, 0.55 * neuraxial_redistribution_depth)
            if neuraxial_vasoconst_block is not None
            else 0.55 * neuraxial_redistribution_depth
        )
        if thermo_scale > 0.0 and temp_c < vasoconst_threshold:
            vasoconst = (
                clamp01(vasoconst_threshold - temp_c)
                * cold_vasoparesis(temp_c)
                * viability
                * perf_w
                * (1.0 - nx_vc_block)
            )
            cond_perf += (self._plateau_conductance - cond_perf) * vasoconst
        conductance = self._plateau_conductance + circ * (cond_perf - self._plateau_conductance)
        # Forced-air warming shields 60% of BSA from room air while delivering
        # saturating convective heat (Hynson and Sessler 1992; Just 1993; Giesbrecht 1994).
        warmer_active = warmer_target_c > 0.0
        exposed_fraction = 0.40 if warmer_active else 1.0
        heat_loss = conductance * exposed_fraction * (temp_c - tuning.ambient_temp_c)

        # Active sweating and cutaneous vasodilation limit fever above the sweating
        # threshold (setpoint raised by sepsis; threshold raised by GA, Sessler 2000,
        # and slightly by neuraxial block, Ozaki 1994). Requires intact hypothalamic control.
        sweating_w = 0.0
        if thermo_scale > 0.0:
            febrile_setpoint = self._base_ref_temp + 1.8 * sepsis_severity
            sweat_threshold = febrile_setpoint + 0.25 + 1.2 * ga_depth + neuraxial_sweat_shift_c
            if temp_c > sweat_threshold:
                sweating_w = (
                    140.0
                    * self._bsa_scale
                    * (1.0 - 0.45 * ga_depth)
                    * (temp_c - sweat_threshold)
                    * thermo_scale
                )

        # Anesthetic vasodilation moves core heat to the periphery over the first
        # hour (Matsukawa 1995a; epidural redistribution in Matsukawa 1995b).
        # Vasoconstriction on lightening traps it peripherally until normothermic awake recovery,
        # and convective redistribution scales smoothly to zero during arrest.
        if circ > 0.0:
            deficit_gap = self.redistribution_target_j(redist_depth) - self.redistributed_heat_j
            if deficit_gap > 0.0:
                moved_j = deficit_gap * -math.expm1(-dt * circ / tuning.redistribution_tau_s)
                redistribution_w = moved_j / dt
                self.redistributed_heat_j += moved_j
            else:
                redistribution_w = 0.0
                if self.redistributed_heat_j > 0.0:
                    recover_gate = (
                        clamp01((0.15 - redist_depth) / 0.15)
                        * clamp01((temp_c - (self._base_ref_temp - 0.8)) / 0.6)
                        * circ
                    )
                    if recover_gate > 0.0:
                        self.redistributed_heat_j *= math.exp(-dt * recover_gate / (2.0 * tuning.redistribution_tau_s))
                        if self.redistributed_heat_j < 1.0:
                            self.redistributed_heat_j = 0.0
        else:
            redistribution_w = 0.0

        if warmer_active:
            warmer_dt = warmer_target_c - temp_c
            sat_dt = tuning.bair_hugger_sat_delta_c
            eff_warmer_dt = (
                warmer_dt / (1.0 + abs(warmer_dt) / sat_dt) if sat_dt > 0.0 else warmer_dt
            )
            warming = tuning.bair_hugger_gain_w_per_c * self._bsa_scale * eff_warmer_dt
        else:
            warming = 0.0
        cooling = (
            tuning.surface_cooling_w_per_c * self._bsa_scale * max(0.0, temp_c - tuning.temp_min_c)
            if surface_cooling
            else 0.0
        )
        iv_heat_j = 0.0
        ec_heat_j = 0.0
        if circ > 0.0 and (self._pending_fluid_heat_j != 0.0 or self._pending_ec_heat_j != 0.0):
            # Continuous circulation-scaled thermal wash-in (tau ~15 s at normal CO,
            # ~45-60 s during CPR informed by canine Emerman 1988) avoids single-step ROSC cliffs.
            flush = -math.expm1(-dt * circ / 15.0)
            if self._pending_fluid_heat_j != 0.0:
                iv_heat = self._pending_fluid_heat_j * flush
                self._pending_fluid_heat_j -= iv_heat
                if abs(self._pending_fluid_heat_j) < 1.0 and circ >= 0.01:
                    iv_heat += self._pending_fluid_heat_j
                    self._pending_fluid_heat_j = 0.0
                iv_heat_j += iv_heat
            if self._pending_ec_heat_j != 0.0:
                ec_heat = self._pending_ec_heat_j * flush
                self._pending_ec_heat_j -= ec_heat
                if abs(self._pending_ec_heat_j) < 1.0 and circ >= 0.01:
                    ec_heat += self._pending_ec_heat_j
                    self._pending_ec_heat_j = 0.0
                ec_heat_j += ec_heat

        # Reference core-to-periphery conductance fixes skin-to-air conductance so
        # vasoconstriction or arrest lowers series environmental heat loss.
        k_cp_ref = (24.0 + 28.0 * redist_depth * circ) * self._bsa_scale
        periph_cond_eff = 0.80 * conductance * exposed_fraction
        periph_cond_fixed = (
            (periph_cond_eff * k_cp_ref) / (k_cp_ref - periph_cond_eff)
            if k_cp_ref > periph_cond_eff + 0.5
            else periph_cond_eff
        )

        # Core-to-periphery conductance (W/°C): cold peripheral vasoconstriction limits
        # heat transfer during hypothermic CPB rewarming, while warm post-bypass
        # anesthetic vasodilation drives convective core-to-periphery afterdrop.
        periph_cold_vc = clamp01((35.5 - self.peripheral_temp_c) / 4.5)
        hx_vc_blend = (
            clamp01(abs(extracorporeal_heat_w) / 50.0)
            if (extracorporeal_active or self._extracorporeal_thermal_engaged or self._thermal_2cpt_weight > 0.0)
            else 0.0
        )
        eff_vc = max(
            vasoconst,
            (0.20 + 0.55 * hx_vc_blend) * periph_cold_vc,
        )
        k_cp_perf = (24.0 + 28.0 * redist_depth * (1.0 - 0.65 * eff_vc)) * self._bsa_scale
        k_cp_arrest = 14.0 * self._bsa_scale
        k_cp = k_cp_arrest + circ * (k_cp_perf - k_cp_arrest)
        periph_cond = periph_cond_fixed
        c_periph = 0.44 * self.heat_capacity

        # Preserve continuous peripheral enthalpy across 1-cpt <-> 2-cpt transitions:
        # never teleport peripheral_temp_c on entry or exit, and only return to the
        # 1-cpt core equation once active warming/cooling has ended and the peripheral
        # shell has returned to its passive resting gradient.
        if isinstance(extracorporeal_active, bool):
            ec_blend = 1.0 if extracorporeal_active else 0.0
        elif math.isfinite(extracorporeal_active):
            ec_blend = clamp01(float(extracorporeal_active))
        else:
            ec_blend = 0.0
        if ec_blend >= 1.0 and not self._extracorporeal_thermal_engaged:
            self._extracorporeal_thermal_engaged = True
        elif ec_blend <= 0.0 and self._extracorporeal_thermal_engaged:
            # Evaluate resting peripheral equilibrium at normoperfused k_cp_perf and require
            # near-normal circulation so transient post-CPB low flow never disengages afterdrop.
            t_periph_passive = float(
                clamp(
                    (k_cp_perf * temp_c + periph_cond * tuning.ambient_temp_c) / max(1.0, k_cp_perf + periph_cond),
                    15.0,
                    tuning.temp_max_c,
                )
            )
            if (
                circ >= 0.8
                and not warmer_active
                and not surface_cooling
                and temp_c >= tuning.temp_min_c + 1.0
                and abs(self.peripheral_temp_c - t_periph_passive) <= 0.25
            ):
                self._extracorporeal_thermal_engaged = False

        target_w_2cpt = 1.0 if self._extracorporeal_thermal_engaged else ec_blend
        w_prev = self._thermal_2cpt_weight
        if target_w_2cpt >= w_prev:
            self._thermal_2cpt_weight = target_w_2cpt
        else:
            # Blend 2-cpt back to 1-cpt smoothly after disengagement so dT_core/dt has no step jump.
            self._thermal_2cpt_weight = w_prev + (target_w_2cpt - w_prev) * -math.expm1(-dt / 120.0)
            if self._thermal_2cpt_weight - target_w_2cpt < 1e-4:
                self._thermal_2cpt_weight = target_w_2cpt
        w_2cpt = 0.5 * (w_prev + self._thermal_2cpt_weight) if target_w_2cpt < w_prev else self._thermal_2cpt_weight
        n_sub = 1 if dt <= 2.0 else math.ceil(dt / 2.0)
        sub_dt = dt / n_sub
        t_1cpt = float(temp_c)
        p_1cpt = float(self.peripheral_temp_c)
        # Core convective share of surface cooling scales with circulation (matching 1-cpt
        # conductive-only 10% core coupling during zero-flow arrest).
        periph_fluid_w = (0.44 * iv_heat_j) / dt
        core_cool_frac = 0.10 + 0.20 * circ
        periph_cool_frac = 1.0 - core_cool_frac
        sat_dt = tuning.bair_hugger_sat_delta_c
        if w_2cpt < 1.0:
            # Cutaneous-to-core forced-air warming and surface cooling rely on convective
            # blood return; at zero flow only weak conductive coupling (~10%) reaches the core.
            skin_core_gain = 0.10 + 0.90 * circ
            min_temp_1cpt = 18.0 if (extracorporeal_heat_w < 0.0 or temp_c < tuning.temp_min_c) else tuning.temp_min_c
            if n_sub == 1:
                net_heat_w = (
                    production
                    + extracorporeal_heat_w
                    + warming * skin_core_gain
                    - heat_loss
                    - sweating_w
                    - redistribution_w
                    - cooling * skin_core_gain
                )
                t_1cpt = clamp(
                    temp_c + (net_heat_w * dt + iv_heat_j + ec_heat_j) * self._inv_heat_capacity,
                    min_temp_1cpt,
                    tuning.temp_max_c,
                )
            else:
                iv_sub_j = iv_heat_j / n_sub
                ec_sub_j = ec_heat_j / n_sub
                sweat_slope = 140.0 * self._bsa_scale * (1.0 - 0.45 * ga_depth) * thermo_scale if thermo_scale > 0.0 else 0.0
                sweat_thresh = (
                    self._base_ref_temp + 1.8 * sepsis_severity + 0.25 + 1.2 * ga_depth
                    + clamp_finite(neuraxial_sweat_shift_c, 0.0, 5.0, 0.0)
                    if thermo_scale > 0.0
                    else 0.0
                )
                t_cur = float(temp_c)
                for _ in range(n_sub):
                    cond_cur = self.awake_conductance + (self._anesthetized_conductance - self.awake_conductance) * redist_depth
                    if thermo_scale > 0.0 and t_cur < vasoconst_threshold:
                        vc_cur = (
                            clamp01(vasoconst_threshold - t_cur)
                            * cold_vasoparesis(t_cur)
                            * viability
                            * perf_w
                            * (1.0 - nx_vc_block)
                        )
                        cond_cur += (self._plateau_conductance - cond_cur) * vc_cur
                    cond_eff_cur = self._plateau_conductance + circ * (cond_cur - self._plateau_conductance)
                    hl_cur = cond_eff_cur * exposed_fraction * (t_cur - tuning.ambient_temp_c)
                    sw_cur = sweat_slope * (t_cur - sweat_thresh) if (sweat_slope > 0.0 and t_cur > sweat_thresh) else 0.0
                    if warmer_active:
                        w_dt = warmer_target_c - t_cur
                        eff_w_dt = w_dt / (1.0 + abs(w_dt) / sat_dt) if sat_dt > 0.0 else w_dt
                        warm_cur = tuning.bair_hugger_gain_w_per_c * self._bsa_scale * eff_w_dt
                    else:
                        warm_cur = 0.0
                    cool_cur = (
                        tuning.surface_cooling_w_per_c * self._bsa_scale * max(0.0, t_cur - tuning.temp_min_c)
                        if surface_cooling
                        else 0.0
                    )
                    net_cur = (
                        production
                        + extracorporeal_heat_w
                        + warm_cur * skin_core_gain
                        - hl_cur
                        - sw_cur
                        - redistribution_w
                        - cool_cur * skin_core_gain
                    )
                    t_cur = clamp(
                        t_cur + (net_cur * sub_dt + iv_sub_j + ec_sub_j) * self._inv_heat_capacity,
                        min_temp_1cpt,
                        tuning.temp_max_c,
                    )
                t_1cpt = t_cur
            # Advance peripheral temperature continuously under the same physical shell
            # balance so engaging extracorporeal support never teleports thermal energy.
            t_periph = float(self.peripheral_temp_c)
            for _ in range(n_sub):
                q_cp = k_cp * (t_1cpt - t_periph)
                periph_env_loss = periph_cond * (t_periph - tuning.ambient_temp_c)
                if warmer_active:
                    p_dt = warmer_target_c - t_periph
                    eff_p_dt = p_dt / (1.0 + abs(p_dt) / sat_dt) if sat_dt > 0.0 else p_dt
                    periph_warming = tuning.bair_hugger_gain_w_per_c * self._bsa_scale * eff_p_dt
                else:
                    periph_warming = 0.0
                periph_cooling = (
                    tuning.surface_cooling_w_per_c * self._bsa_scale * max(0.0, t_periph - tuning.temp_min_c)
                    if surface_cooling
                    else 0.0
                )
                periph_w = (
                    q_cp + periph_warming + periph_fluid_w - periph_env_loss - periph_cool_frac * periph_cooling
                )
                t_periph = clamp(t_periph + (periph_w * sub_dt) / c_periph, 15.0, tuning.temp_max_c)
            p_1cpt = t_periph
            if w_2cpt <= 0.0:
                self.peripheral_temp_c = p_1cpt
                return t_1cpt

        # Two-compartment core (56%) and peripheral (44%) thermal balance during and after
        # extracorporeal heat exchange (model split informed by Rajek 1998 and Rajek 2000).
        c_core = 0.56 * self.heat_capacity
        min_temp = 18.0
        t_core = float(temp_c)
        t_periph = float(self.peripheral_temp_c)
        core_fluid_w = (0.56 * iv_heat_j + ec_heat_j) / dt
        for _ in range(n_sub):
            q_cp = k_cp * (t_core - t_periph)
            core_env_loss = 0.20 * conductance * exposed_fraction * (t_core - tuning.ambient_temp_c)
            periph_env_loss = periph_cond * (t_periph - tuning.ambient_temp_c)
            # Forced-air warming heats peripheral tissues directly with the same saturating
            # skin gradient as 1-cpt and reduces post-CPB afterdrop (Hynson and Sessler 1992; Rajek 2000).
            if warmer_active:
                p_dt = warmer_target_c - t_periph
                eff_p_dt = p_dt / (1.0 + abs(p_dt) / sat_dt) if sat_dt > 0.0 else p_dt
                periph_warming = tuning.bair_hugger_gain_w_per_c * self._bsa_scale * eff_p_dt
            else:
                periph_warming = 0.0
            core_cooling = (
                tuning.surface_cooling_w_per_c * self._bsa_scale * max(0.0, t_core - tuning.temp_min_c)
                if surface_cooling
                else 0.0
            )
            periph_cooling = (
                tuning.surface_cooling_w_per_c * self._bsa_scale * max(0.0, t_periph - tuning.temp_min_c)
                if surface_cooling
                else 0.0
            )
            core_w = (
                production
                + extracorporeal_heat_w
                + core_fluid_w
                - core_env_loss
                - sweating_w
                - q_cp
                - core_cool_frac * core_cooling
            )
            periph_w = (
                q_cp + periph_warming + periph_fluid_w - periph_env_loss - periph_cool_frac * periph_cooling
            )
            t_core = clamp(t_core + (core_w * sub_dt) / c_core, min_temp, tuning.temp_max_c)
            t_periph = clamp(t_periph + (periph_w * sub_dt) / c_periph, 15.0, tuning.temp_max_c)
        if w_2cpt < 1.0:
            self.peripheral_temp_c = (1.0 - w_2cpt) * p_1cpt + w_2cpt * t_periph
            return (1.0 - w_2cpt) * t_1cpt + w_2cpt * t_core
        self.peripheral_temp_c = t_periph
        return t_core
