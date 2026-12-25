"""Endobronchial intubation, one-lung ventilation (OLV), and split-lung HPV.

Models ETT tip-to-carina geometry, laparoscopic/Trendelenburg migration
(Lobato 1998; Kim 2007b; Chang 2010), Murphy-eye partial-to-complete mainstem
exclusion (Ezri 2006; Sitzwohl 2010), double-lumen tube Rohrer resistance
(Spaeth 2016), biphasic hypoxic pulmonary vasoconstriction coupled to volatile
and vasodilator inhibition (Marshall and Marshall 1983; Talbot 2005; Lumb and
Slinger 2015; Schorer 2023), dependent PEEP flow diversion (Domino and Pinsky 1990;
Michelet 2005), and non-dependent CPAP apneic oxygenation (Alfery 1981;
Hogue 1994; Kim 2012b).
"""

from __future__ import annotations

import math

from anasim.core.utils import clamp, clamp01, clamp_finite, hill_function
from anasim.patient.domain import bounded_number, finite_number

LUNG_ISOLATION_MODES: tuple[str, ...] = (
    "none",
    "dlt_left",
    "dlt_right",
    "blocker_left",
    "blocker_right",
)
ISOLATED_LUNG_CHOICES: tuple[str, ...] = ("none", "left", "right")
DLT_SIZES_FR: tuple[int, ...] = (35, 37, 39, 41)

ETT_DEPTH_MIN_CM = 15.0
ETT_DEPTH_MAX_CM = 32.0
NONDEP_CPAP_MAX_CMH2O = 15.0

# Mallinckrodt Broncho-Cath DLT Rohrer coefficients (Spaeth 2016, Table 1):
# (linear resistance add cmH2O/(L/s), K2_insp, K2_exp in cmH2O/(L/s)^2).
_DLT_TLV_ROHRER: dict[int, tuple[float, float, float]] = {
    35: (0.8, 5.4, 4.9),
    37: (0.7, 4.3, 4.0),
    39: (0.4, 3.2, 3.1),
    41: (0.3, 2.8, 2.6),
}
_DLT_OLV_ROHRER: dict[int, tuple[float, float, float]] = {
    35: (2.6, 21.6, 20.3),
    37: (2.4, 18.8, 17.1),
    39: (2.0, 15.1, 13.2),
    41: (1.7, 14.3, 12.2),
}

# Biphasic human HPV time constants (Talbot 2005: tau1 ~2.2-3.4 min, phase-2
# onset ~43 min, tau2 ~63-67 min).
HPV_PHASE1_TAU_S = 180.0
HPV_PHASE2_DELAY_S = 2400.0
HPV_PHASE2_TAU_S = 3600.0
HPV_HUMAN_ED50_MMHG = 62.0
HPV_HUMAN_HILL = 3.2


def _smoothstep01(x: float) -> float:
    t = clamp01(x)
    return t * t * (3.0 - 2.0 * t)


class OneLungModel:
    """Split ventilated vs non-ventilated lung mechanics, gas collapse, and HPV."""

    def __init__(
        self,
        *,
        sex: str = "male",
        height_cm: float = 170.0,
        bmi: float = 24.0,
        copd_severity: float = 0.0,
    ) -> None:
        sex_norm = sex.strip().lower() if isinstance(sex, str) else "male"
        self.sex: str = "female" if sex_norm == "female" else "male"
        self.height_cm: float = clamp(finite_number("height_cm", height_cm), 120.0, 220.0)
        self.bmi: float = clamp(finite_number("bmi", bmi), 12.0, 80.0)
        self.copd_severity: float = clamp01(finite_number("copd_severity", copd_severity))

        # Neutral upper-incisor to carina distance (Sitzwohl 2010; Owen and Cheney 1987; Kim 2007b).
        if self.sex == "female":
            self.carina_neutral_cm: float = clamp(24.5 + 0.09 * (self.height_cm - 163.0), 20.5, 28.5)
            self.default_dlt_size_fr: int = 37
        else:
            self.carina_neutral_cm = clamp(26.0 + 0.09 * (self.height_cm - 175.0), 22.0, 30.5)
            self.default_dlt_size_fr = 39
        self.optimal_ett_depth_cm: float = round(self.carina_neutral_cm - 3.2, 1)

        # Airway / isolation controls
        self.ett_depth_cm: float = self.optimal_ett_depth_cm
        self.lung_isolation_mode: str = "none"
        self.isolated_lung: str = "none"
        self.dlt_size_fr: int = self.default_dlt_size_fr
        self.nondep_cpap_cmh2o: float = 0.0
        self.nondep_cpap_fio2: float = 1.0
        self.migration_sensitivity: float = 1.0
        self._ett_in_trachea: bool = False
        self._last_o2_available: bool = True

        # Dynamic anatomical shift and isolation outputs
        self.carina_shift_cm: float = 0.0
        self.isolation_strength: float = 0.0
        self.rul_occlusion: float = 0.0
        self.active_nonvent_lung: str = "none"
        self.ventilated_lung: str = "both"

        # Non-ventilated compartment collapse and HPV states
        self.nondep_gas_fraction: float = 1.0
        self.nondep_open_fraction: float = 1.0
        self.nondep_pao2_mmhg: float = 100.0
        self._nondep_fn2: float = 0.79
        self._nondep_fn2o: float = 0.0
        self._reinflate_boost_s: float = 0.0
        self._hpv_h1: float = 0.0
        self._hpv_h2: float = 0.0
        self._hpv_exposure_s: float = 0.0

        # Perfusion and shunt outputs (neutral when inactive)
        self.nonvent_perfusion_fraction: float = 0.0
        self.olv_shunt_fraction: float = 0.0
        self.pvr_factor: float = 1.0
        self.dependent_closing_pressure_add: float = 0.0

    @property
    def carina_effective_cm(self) -> float:
        return self.carina_neutral_cm + self.carina_shift_cm

    @property
    def ett_tip_to_carina_cm(self) -> float:
        """Signed distance from ETT tip to carina (cm); negative indicates mainstem entry."""
        return self.carina_effective_cm - self.ett_depth_cm

    @property
    def is_intentional_olv(self) -> bool:
        return self._ett_in_trachea and self.lung_isolation_mode != "none" and self.isolated_lung != "none"

    @property
    def is_endobronchial(self) -> bool:
        return (
            self._ett_in_trachea
            and self.lung_isolation_mode == "none"
            and self.isolation_strength > 1e-4
        )

    @property
    def is_active(self) -> bool:
        return self._ett_in_trachea and (
            self.isolation_strength > 1e-4
            or self.lung_isolation_mode != "none"
            or self.nondep_cpap_cmh2o > 0.0
        )

    @property
    def contralateral_ventilation_fraction(self) -> float:
        """Ventilation fraction reaching the excluded/contralateral lung (0-1)."""
        return clamp01(1.0 - self.isolation_strength)

    @property
    def ventilated_lung_fraction(self) -> float:
        """Fraction of anatomical bilateral lung volume currently ventilated (0.35-1.0)."""
        if not self._ett_in_trachea or self.isolation_strength <= 1e-6:
            return 1.0
        if self.active_nonvent_lung == "left":
            single_frac = max(0.35, 0.55 - 0.20 * self.rul_occlusion)
        elif self.active_nonvent_lung == "right":
            single_frac = 0.45
        else:
            return 1.0
        return clamp(1.0 - (1.0 - single_frac) * self.isolation_strength, 0.35, 1.0)

    @property
    def surgical_exposure_impaired(self) -> bool:
        """Non-dependent CPAP >= 8 cmH2O interferes with thoracic surgical exposure (Kim 2012b)."""
        return (
            self.is_intentional_olv
            and self._last_o2_available
            and self.nondep_cpap_cmh2o >= 8.0
            and self.nondep_open_fraction >= 0.45
        )

    def rohrer_overrides(self, base_k2_insp: float, base_k2_exp: float) -> tuple[float, float, float]:
        """Return (resistance_add, k2_insp, k2_exp) for the current ETT/DLT/blocker state."""
        if not self._ett_in_trachea:
            return 0.0, base_k2_insp, base_k2_exp
        mode = self.lung_isolation_mode
        iso = self.isolation_strength
        if mode in ("dlt_left", "dlt_right"):
            size = self.dlt_size_fr if self.dlt_size_fr in _DLT_OLV_ROHRER else self.default_dlt_size_fr
            if iso > 1e-4:
                k1_olv, k2i_olv, k2e_olv = _DLT_OLV_ROHRER[size]
                k1_tlv, k2i_tlv, k2e_tlv = _DLT_TLV_ROHRER[size]
                # Single-lung bronchial conducting airway halving adds linear patient resistance.
                r_add = k1_tlv + (k1_olv - k1_tlv + 2.8) * iso
                k2i = k2i_tlv + (k2i_olv - k2i_tlv) * iso
                k2e = k2e_tlv + (k2e_olv - k2e_tlv) * iso
                return r_add, k2i, k2e
            k1_tlv, k2i_tlv, k2e_tlv = _DLT_TLV_ROHRER[size]
            return k1_tlv, k2i_tlv, k2e_tlv
        if mode in ("blocker_left", "blocker_right"):
            # Coaxial bronchial blocker narrows single-lumen ETT modestly; OLV halves parallel bronchi.
            r_add = 1.1 + 3.2 * iso
            return r_add, base_k2_insp * 1.35, base_k2_exp * 1.35
        if iso > 1e-4:
            # Unintentional right mainstem intubation: standard ETT K2 with single-lung bronchial
            # conducting resistance increase (Szegedi 1997 resistive drop 4.9 -> 9.2 cmH2O).
            r_add = 3.8 * iso + 4.5 * self.rul_occlusion
            return r_add, base_k2_insp, base_k2_exp
        return 0.0, base_k2_insp, base_k2_exp

    def set_ett_in_trachea(self, in_trachea: bool, *, reset_depth: bool = False) -> None:
        """Update whether an intratracheal ETT/DLT is currently in place."""
        self._ett_in_trachea = bool(in_trachea)
        if not self._ett_in_trachea:
            self.lung_isolation_mode = "none"
            self.isolated_lung = "none"
            self.nondep_cpap_cmh2o = 0.0
            self._clear_isolation_outputs()
            return
        if reset_depth:
            self.ett_depth_cm = self.optimal_ett_depth_cm
        self._update_geometry_outputs()

    def set_ett_depth(self, depth_cm: float) -> None:
        """Set ETT depth at upper incisors (15-32 cm)."""
        self.ett_depth_cm = bounded_number("ETT depth", depth_cm, ETT_DEPTH_MIN_CM, ETT_DEPTH_MAX_CM, unit="cm")
        self._update_geometry_outputs()

    def reposition_ett(self) -> float:
        """Withdraw/reposition ETT to optimal tracheal depth (~3 cm above effective carina)."""
        target = clamp(
            round(self.carina_effective_cm - 3.0, 1),
            ETT_DEPTH_MIN_CM,
            ETT_DEPTH_MAX_CM,
        )
        self.ett_depth_cm = target
        self._update_geometry_outputs()
        return self.ett_depth_cm

    def set_lung_isolation(
        self,
        mode: str,
        *,
        isolated_lung: str | None = None,
        dlt_size_fr: int | None = None,
    ) -> None:
        """Configure intentional DLT or bronchial-blocker lung isolation."""
        if not isinstance(mode, str) or mode not in LUNG_ISOLATION_MODES:
            choices = ", ".join(LUNG_ISOLATION_MODES)
            raise ValueError(f"lung_isolation_mode must be one of: {choices}")
        if dlt_size_fr is not None:
            if isinstance(dlt_size_fr, bool) or not isinstance(dlt_size_fr, int) or dlt_size_fr not in DLT_SIZES_FR:
                raise ValueError(f"dlt_size_fr must be one of {DLT_SIZES_FR}")
            self.dlt_size_fr = dlt_size_fr
        if isolated_lung is None:
            if mode == "none":
                iso_lung = "none"
            elif mode in ("dlt_left", "blocker_right"):
                iso_lung = "right"
            else:
                iso_lung = "left"
        else:
            if not isinstance(isolated_lung, str) or isolated_lung not in ISOLATED_LUNG_CHOICES:
                choices = ", ".join(ISOLATED_LUNG_CHOICES)
                raise ValueError(f"isolated_lung must be one of: {choices}")
            if mode == "none" and isolated_lung != "none":
                raise ValueError("isolated_lung must be 'none' when lung_isolation_mode is 'none'")
            iso_lung = isolated_lung
        self.lung_isolation_mode = mode
        self.isolated_lung = iso_lung
        if iso_lung == "none":
            self.nondep_cpap_cmh2o = 0.0
        self._update_geometry_outputs()

    def set_nondependent_cpap(
        self,
        cmh2o: float,
        *,
        reinflate: bool = False,
        o2_available: bool = True,
    ) -> None:
        """Set O2 CPAP (0-15 cmH2O) on the isolated non-dependent lung."""
        val = bounded_number("non-dependent CPAP", cmh2o, 0.0, NONDEP_CPAP_MAX_CMH2O, unit="cmH2O")
        self.nondep_cpap_cmh2o = 0.0 if val <= 1e-6 else val
        self._last_o2_available = bool(o2_available)
        if reinflate and self.nondep_cpap_cmh2o > 0.0:
            self.reinflate_nondependent_lung(o2_available=o2_available)

    def reinflate_nondependent_lung(self, *, o2_available: bool = True) -> None:
        """Perform a brief manual recruitment inflation of the isolated non-dependent lung."""
        if not self._ett_in_trachea or self.isolation_strength <= 1e-4:
            return
        self.nondep_open_fraction = 1.0
        self.nondep_gas_fraction = max(self.nondep_gas_fraction, 0.90)
        if o2_available:
            self.nondep_pao2_mmhg = max(self.nondep_pao2_mmhg, 620.0)
            self._nondep_fn2 = 0.05
            self._nondep_fn2o = 0.0
        else:
            self.nondep_pao2_mmhg = max(self.nondep_pao2_mmhg, 100.0)
        self._reinflate_boost_s = 25.0

    def _clear_isolation_outputs(self) -> None:
        self.isolation_strength = 0.0
        self.rul_occlusion = 0.0
        self.active_nonvent_lung = "none"
        self.ventilated_lung = "both"
        self.nondep_gas_fraction = 1.0
        self.nondep_open_fraction = 1.0
        self._reinflate_boost_s = 0.0
        self._hpv_h1 = 0.0
        self._hpv_h2 = 0.0
        self._hpv_exposure_s = 0.0
        self.nonvent_perfusion_fraction = 0.0
        self.olv_shunt_fraction = 0.0
        self.pvr_factor = 1.0
        self.dependent_closing_pressure_add = 0.0

    def reset(self) -> None:
        """Reset all endobronchial/OLV state back to neutral two-lung defaults."""
        self.ett_depth_cm = self.optimal_ett_depth_cm
        self.lung_isolation_mode = "none"
        self.isolated_lung = "none"
        self.dlt_size_fr = self.default_dlt_size_fr
        self.nondep_cpap_cmh2o = 0.0
        self.nondep_cpap_fio2 = 1.0
        self.migration_sensitivity = 1.0
        self.carina_shift_cm = 0.0
        self._last_o2_available = True
        self._clear_isolation_outputs()

    def _update_geometry_outputs(self) -> None:
        """Recompute isolation strength and active non-ventilated lung from geometry/mode."""
        if not self._ett_in_trachea:
            self.isolation_strength = 0.0
            self.rul_occlusion = 0.0
            self.active_nonvent_lung = "none"
            self.ventilated_lung = "both"
            return
        if self.lung_isolation_mode != "none":
            self.rul_occlusion = 0.0
            if self.isolated_lung in ("left", "right"):
                self.isolation_strength = 1.0
                self.active_nonvent_lung = self.isolated_lung
                self.ventilated_lung = "right" if self.isolated_lung == "left" else "left"
            else:
                self.isolation_strength = 0.0
                self.active_nonvent_lung = "none"
                self.ventilated_lung = "both"
            return
        penetration = max(0.0, -self.ett_tip_to_carina_cm)
        if penetration <= 1e-6:
            self.isolation_strength = 0.0
            self.rul_occlusion = 0.0
            self.active_nonvent_lung = "none"
            self.ventilated_lung = "both"
            return
        # Murphy-eye single-lumen ETT partially ventilates the left mainstem over the first
        # ~0-1.5 cm past the carina and seals off the left lung by ~2.0 cm (Ezri 2006).
        self.isolation_strength = _smoothstep01(penetration / 2.0)
        # Right mainstem length averages 15-19 mm (Benumof 1987); deep advancement occludes RUL.
        self.rul_occlusion = clamp01((penetration - 2.5) / 2.0)
        self.active_nonvent_lung = "left"
        self.ventilated_lung = "right"

    def _baseline_nonvent_perfusion(self, position: str) -> float:
        """Pre-HPV anatomical + lateral-gravity share of CO to the non-ventilated lung."""
        if self.active_nonvent_lung == "right":
            anat = 0.55
            if position == "left_lateral":
                grav = -0.10
            elif position == "right_lateral":
                grav = 0.10
            else:
                grav = 0.0
        elif self.active_nonvent_lung == "left":
            anat = 0.45
            if position == "right_lateral":
                grav = -0.10
            elif position == "left_lateral":
                grav = 0.10
            else:
                grav = 0.0
        else:
            return 0.0
        return clamp(anat + grav, 0.25, 0.70)

    def _optimal_dependent_peep(self) -> float:
        """Optimal dependent-lung PEEP (cmH2O) minimizing dependent PVR and atelectasis."""
        return clamp(6.5 + 0.20 * max(0.0, self.bmi - 25.0) - 2.5 * self.copd_severity, 4.0, 12.0)

    def _compute_perfusion_and_shunt(
        self,
        *,
        position: str,
        hpv_keep_factor: float,
        mac_sevo: float,
        ph: float,
        temp_c: float,
        co_ratio: float,
        peep_cmh2o: float,
        auto_peep_cmh2o: float,
        o2_supply_available: bool,
    ) -> None:
        iso = self.isolation_strength
        if not self._ett_in_trachea or iso <= 1e-6 or self.active_nonvent_lung == "none":
            self.nonvent_perfusion_fraction = 0.0
            self.olv_shunt_fraction = 0.0
            self.pvr_factor = 1.0
            self.dependent_closing_pressure_add = 0.0
            return

        q_nv0 = self._baseline_nonvent_perfusion(position)
        q_nv0_eff = q_nv0 * iso

        # Lateral decubitus mediastinal/abdominal compression adds dependent closing pressure
        # during OLV (Klingstedt 1990; Spadaro 2018).
        if position in ("left_lateral", "right_lateral"):
            dep_close = 2.5 * iso
        else:
            dep_close = 1.0 * iso
        self.dependent_closing_pressure_add = dep_close

        # Couple volatile MAC directly to OLV HPV (Benumof 1987; Lumb and Slinger 2015;
        # Cho 2017; Schorer 2023) without double-counting hemo.py's sevo_hpv_inhib term.
        mac_s = clamp_finite(mac_sevo, 0.0, 6.0, 0.0)
        base_keep = clamp_finite(hpv_keep_factor, 0.25, 1.0, 1.0)
        hemo_sevo_keep = max(0.40, 1.0 - (0.60 * hill_function(mac_s, 1.80, 3.0) if mac_s > 0.0 else 0.0))
        non_sevo_keep = clamp(base_keep / hemo_sevo_keep, 0.25, 1.0)
        sevo_olv_inhib = 0.78 * hill_function(mac_s, 1.20, 2.2) if mac_s > 0.0 else 0.0
        olv_hpv_keep = clamp((1.0 - sevo_olv_inhib) * non_sevo_keep, 0.18, 1.0)

        f_ph = clamp(1.0 - 1.5 * clamp01((clamp_finite(ph, 6.8, 7.8, 7.4) - 7.42) / 0.18), 0.55, 1.0)
        f_temp = clamp(1.0 - 0.083 * max(0.0, 37.0 - clamp_finite(temp_c, 24.0, 43.0, 37.0)), 0.45, 1.0)
        f_co = 1.0 / (1.0 + 0.35 * max(0.0, clamp_finite(co_ratio, 0.0, 4.0, 1.0) - 1.0))

        eff_hpv = (0.80 * self._hpv_h1 + 0.20 * self._hpv_h2) * olv_hpv_keep * f_ph * f_temp * f_co
        fd_scale = clamp(1.18 - 0.45 * q_nv0, 0.70, 1.05)

        self._last_o2_available = bool(o2_supply_available)
        cpap_eff = self.nondep_cpap_cmh2o if (self.is_intentional_olv and o2_supply_available) else 0.0
        r_nv_cpap = (
            0.05 * cpap_eff + (0.06 * (max(0.0, cpap_eff - 8.0) ** 1.3) if cpap_eff > 8.0 else 0.0)
        ) if cpap_eff > 0.0 else 0.0
        r_nv_eff = 1.0 + 3.4 * eff_hpv * fd_scale + r_nv_cpap

        # Dependent PEEP U-curve: low PEEP raises extra-alveolar PVR and dependent shunt via
        # lateral mediastinal compression (Spadaro 2018; Fujiwara 2001); excessive total PEEP
        # compresses dependent capillaries and diverts flow back to the collapsed lung
        # (Domino and Pinsky 1990; Slinger 2001; Michelet 2005).
        total_peep = max(0.0, clamp_finite(peep_cmh2o, 0.0, 40.0, 0.0)) + max(
            0.0, clamp_finite(auto_peep_cmh2o, 0.0, 30.0, 0.0),
        )
        peep_opt = self._optimal_dependent_peep()
        low_peep_def = clamp01((peep_opt - total_peep) / peep_opt) if total_peep < peep_opt else 0.0
        r_v_low = 0.25 * (low_peep_def ** 1.5) if low_peep_def > 0.0 else 0.0
        excess_peep = max(0.0, total_peep - (peep_opt + 1.5))
        r_v_high = 0.060 * (excess_peep ** 1.35) if excess_peep > 0.0 else 0.0
        r_v_eff = 1.0 + r_v_low + r_v_high

        g_nv = q_nv0_eff / r_nv_eff
        g_v = (1.0 - q_nv0_eff) / r_v_eff
        g_tot = g_nv + g_v
        q_nv = clamp(g_nv / max(1e-6, g_tot), 0.0, 0.85)
        self.nonvent_perfusion_fraction = q_nv
        self.pvr_factor = clamp(1.0 / max(0.35, g_tot), 1.0, 1.85)

        # Combine residual trapped-O2 reservoir (Ko 2009; Pfitzner 2001) smoothly with
        # active O2 CPAP apneic oxygenation (Alfery 1981) so cpap 0 -> 0+ and O2 loss stay continuous.
        reservoir_eff = clamp01((self.nondep_pao2_mmhg - 55.0) / 160.0) * clamp01(self.nondep_gas_fraction / 0.45)
        if cpap_eff > 0.0:
            cpap_p_eff = 1.0 - math.exp(-cpap_eff / 3.5)
            o2_frac_eff = clamp01((self.nondep_cpap_fio2 - 0.21) / 0.79)
            apneic_o2_eff = 0.68 * self.nondep_open_fraction * cpap_p_eff * o2_frac_eff
        else:
            apneic_o2_eff = 0.0

        reinflate_eff = 0.45 * clamp01(self._reinflate_boost_s / 25.0) if self._reinflate_boost_s > 0.0 else 0.0
        oxygenated_share = clamp01(1.0 - (1.0 - reservoir_eff) * (1.0 - apneic_o2_eff) * (1.0 - reinflate_eff))
        # Dependent-lung low-PEEP compression shunt in lateral OLV (reopened by PEEP 6-8 cmH2O).
        lat_weight = 1.0 if position in ("left_lateral", "right_lateral") else 0.45
        dep_zeep_shunt = (1.0 - q_nv) * 0.11 * lat_weight * (low_peep_def ** 1.25) * iso
        self.olv_shunt_fraction = clamp(q_nv * (1.0 - oxygenated_share) + dep_zeep_shunt, 0.0, 0.80)

    def sync_instant(
        self,
        *,
        iap_mmhg: float = 0.0,
        trendelenburg_level: float = 0.0,
        reverse_trend_level: float = 0.0,
        position: str = "supine",
        hpv_keep_factor: float = 1.0,
        mac_sevo: float = 0.0,
        ph: float = 7.4,
        temp_c: float = 37.0,
        co_ratio: float = 1.0,
        peep_cmh2o: float = 0.0,
        auto_peep_cmh2o: float = 0.0,
        o2_supply_available: bool = True,
    ) -> None:
        """Recompute instantaneous geometry, PVR, and shunt without advancing ODEs."""
        iap = clamp_finite(iap_mmhg, 0.0, 40.0, 0.0)
        trend = clamp_finite(trendelenburg_level, 0.0, 1.0, 0.0)
        rev_t = clamp_finite(reverse_trend_level, 0.0, 1.0, 0.0)
        self.carina_shift_cm = (
            -1.15 * clamp01(iap / 15.0) * self.migration_sensitivity
            - 0.30 * trend
            + 0.15 * rev_t
        )
        self._update_geometry_outputs()
        self._compute_perfusion_and_shunt(
            position=position,
            hpv_keep_factor=hpv_keep_factor,
            mac_sevo=mac_sevo,
            ph=ph,
            temp_c=temp_c,
            co_ratio=co_ratio,
            peep_cmh2o=peep_cmh2o,
            auto_peep_cmh2o=auto_peep_cmh2o,
            o2_supply_available=o2_supply_available,
        )

    def step(
        self,
        dt: float,
        *,
        iap_mmhg: float = 0.0,
        trendelenburg_level: float = 0.0,
        reverse_trend_level: float = 0.0,
        position: str = "supine",
        p_alv_o2_mmhg: float = 100.0,
        pvo2_mmhg: float = 40.0,
        alv_fn2: float = 0.75,
        alv_fn2o: float = 0.0,
        hpv_keep_factor: float = 1.0,
        mac_sevo: float = 0.0,
        ph: float = 7.4,
        temp_c: float = 37.0,
        co_ratio: float = 1.0,
        peep_cmh2o: float = 0.0,
        auto_peep_cmh2o: float = 0.0,
        pulmonary_circulation: float = 1.0,
        o2_supply_available: bool = True,
    ) -> None:
        """Advance non-ventilated gas collapse and biphasic HPV over dt seconds."""
        if not math.isfinite(dt) or dt < 0.0:
            return
        dt = min(dt, 3600.0)
        iap = clamp_finite(iap_mmhg, 0.0, 40.0, 0.0)
        trend = clamp_finite(trendelenburg_level, 0.0, 1.0, 0.0)
        rev_t = clamp_finite(reverse_trend_level, 0.0, 1.0, 0.0)
        self.carina_shift_cm = (
            -1.15 * clamp01(iap / 15.0) * self.migration_sensitivity
            - 0.30 * trend
            + 0.15 * rev_t
        )
        self._update_geometry_outputs()

        # Fast-path zero overhead when standard two-lung ventilation is active and settled.
        if (
            not self._ett_in_trachea
            or (
                self.isolation_strength <= 1e-6
                and self._hpv_h1 <= 1e-6
                and self._hpv_h2 <= 1e-6
                and self.nondep_gas_fraction >= 1.0 - 1e-6
                and self.nondep_open_fraction >= 1.0 - 1e-6
            )
        ):
            self._last_o2_available = bool(o2_supply_available)
            self.nondep_pao2_mmhg = clamp_finite(p_alv_o2_mmhg, 20.0, 700.0, 100.0)
            self._nondep_fn2 = clamp_finite(alv_fn2, 0.0, 1.0, 0.75)
            self._nondep_fn2o = clamp_finite(alv_fn2o, 0.0, 0.85, 0.0)
            self._reinflate_boost_s = 0.0
            self._hpv_exposure_s = 0.0
            self.nonvent_perfusion_fraction = 0.0
            self.olv_shunt_fraction = 0.0
            self.pvr_factor = 1.0
            self.dependent_closing_pressure_add = 0.0
            return

        if dt <= 0.0:
            self._compute_perfusion_and_shunt(
                position=position,
                hpv_keep_factor=hpv_keep_factor,
                mac_sevo=mac_sevo,
                ph=ph,
                temp_c=temp_c,
                co_ratio=co_ratio,
                peep_cmh2o=peep_cmh2o,
                auto_peep_cmh2o=auto_peep_cmh2o,
                o2_supply_available=o2_supply_available,
            )
            return

        pulm_circ = clamp_finite(pulmonary_circulation, 0.0, 1.0, 0.0)
        pao2_v = clamp_finite(p_alv_o2_mmhg, 20.0, 700.0, 100.0)
        pvo2 = clamp_finite(pvo2_mmhg, 10.0, 90.0, 40.0)
        iso = self.isolation_strength

        if self._reinflate_boost_s > 0.0:
            self._reinflate_boost_s = max(0.0, self._reinflate_boost_s - dt)

        if iso <= 1e-6:
            # Re-established two-lung ventilation: non-dependent lung re-aerates and HPV washes out.
            reopen_alpha = -math.expm1(-dt / 8.0)
            self.nondep_gas_fraction += (1.0 - self.nondep_gas_fraction) * reopen_alpha
            self.nondep_open_fraction += (1.0 - self.nondep_open_fraction) * reopen_alpha
            self.nondep_pao2_mmhg += (pao2_v - self.nondep_pao2_mmhg) * reopen_alpha
            self._nondep_fn2 = clamp_finite(alv_fn2, 0.0, 1.0, 0.75)
            self._nondep_fn2o = clamp_finite(alv_fn2o, 0.0, 0.85, 0.0)
            hpv_decay = math.exp(-dt / HPV_PHASE1_TAU_S)
            self._hpv_h1 *= hpv_decay
            self._hpv_h2 *= math.exp(-dt / (3.0 * HPV_PHASE1_TAU_S))
            self._hpv_exposure_s = max(0.0, self._hpv_exposure_s - 2.0 * dt)
            if self._hpv_h1 < 1e-5:
                self._hpv_h1 = 0.0
            if self._hpv_h2 < 1e-5:
                self._hpv_h2 = 0.0
            if 1.0 - self.nondep_gas_fraction < 1e-5:
                self.nondep_gas_fraction = 1.0
            if 1.0 - self.nondep_open_fraction < 1e-5:
                self.nondep_open_fraction = 1.0
            self.nonvent_perfusion_fraction = 0.0
            self.olv_shunt_fraction = 0.0
            self.pvr_factor = 1.0
            self.dependent_closing_pressure_add = 0.0
            return

        self._last_o2_available = bool(o2_supply_available)
        cpap_eff = self.nondep_cpap_cmh2o if (self.is_intentional_olv and o2_supply_available) else 0.0
        substeps = max(1, math.ceil(dt / 2.0))
        sub_dt = dt / substeps
        for _ in range(substeps):
            if cpap_eff > 0.0:
                open_target_full = clamp01(0.35 + 0.65 * (1.0 - math.exp(-cpap_eff / 3.0)))
                if self.nondep_open_fraction >= 0.45 or cpap_eff >= 9.0:
                    open_target = open_target_full
                    open_tau = 20.0 if open_target >= self.nondep_open_fraction else 45.0
                else:
                    # Low CPAP applied after collapse without reinflation recruits poorly (Karzai and Schwarzkopf 2009).
                    open_target = min(open_target_full, 0.24 + 0.035 * cpap_eff)
                    open_tau = 60.0
                self.nondep_open_fraction += (open_target - self.nondep_open_fraction) * (
                    -math.expm1(-sub_dt / open_tau)
                )
                gas_target = max(self.nondep_open_fraction, 0.25)
                self.nondep_gas_fraction += (gas_target - self.nondep_gas_fraction) * (
                    -math.expm1(-sub_dt / 30.0)
                )
                # Static CPAP oxygenates patent alveoli without clearing deep HPV completely (Alfery 1981).
                p_o2_target = pvo2 + 28.0 * self.nondep_open_fraction * clamp01(self.nondep_cpap_fio2)
                self.nondep_pao2_mmhg += (p_o2_target - self.nondep_pao2_mmhg) * (-math.expm1(-sub_dt / 45.0))
            else:
                # Passive recoil (open-chest OLV) + gas-solubility absorption (Ko 2009; Pfitzner 2001).
                if self.is_intentional_olv and self.nondep_gas_fraction > 0.22:
                    recoil_step = (self.nondep_gas_fraction - 0.22) * (-math.expm1(-sub_dt / 45.0))
                    self.nondep_gas_fraction -= recoil_step
                # Blood-borne gas absorption pauses at zero pulmonary flow.
                if pulm_circ > 0.0:
                    fn2 = clamp01(self._nondep_fn2)
                    fn2o = clamp01(self._nondep_fn2o)
                    tau_abs = 210.0 * fn2o + 420.0 * max(0.0, 1.0 - fn2 - fn2o) + 1350.0 * fn2
                    tau_abs = clamp(tau_abs, 180.0, 1400.0)
                    self.nondep_gas_fraction *= math.exp(-sub_dt * pulm_circ / tau_abs)
                    # Alveolar O2 tension equilibrates toward PvO2 faster than total N2 volume collapses.
                    pao2_tau = (115.0 if self.is_intentional_olv else 85.0) * max(0.25, self.nondep_gas_fraction)
                    self.nondep_pao2_mmhg += (pvo2 - self.nondep_pao2_mmhg) * (
                        -math.expm1(-sub_dt * pulm_circ / pao2_tau)
                    )
                open_tau = 60.0 if self.is_intentional_olv else 120.0
                self.nondep_open_fraction += (self.nondep_gas_fraction - self.nondep_open_fraction) * (
                    -math.expm1(-sub_dt / open_tau)
                )

            # Geometric HPV stimulus PsO2 = PAO2^0.62 * PvO2^0.38 (Marshall and Marshall 1983; Lumb and Slinger 2015).
            p_so2 = (max(10.0, self.nondep_pao2_mmhg) ** 0.62) * (max(10.0, pvo2) ** 0.38)
            pvo2_gate = clamp(0.47 + 0.012 * pvo2, 0.55, 1.0)
            s_hpv = (1.0 / (1.0 + (p_so2 / HPV_HUMAN_ED50_MMHG) ** HPV_HUMAN_HILL)) * pvo2_gate * iso

            self._hpv_h1 += (s_hpv - self._hpv_h1) * (-math.expm1(-sub_dt / HPV_PHASE1_TAU_S))
            if s_hpv > 0.30:
                self._hpv_exposure_s += sub_dt
                if self._hpv_exposure_s > HPV_PHASE2_DELAY_S:
                    self._hpv_h2 += (s_hpv - self._hpv_h2) * (-math.expm1(-sub_dt / HPV_PHASE2_TAU_S))
            else:
                self._hpv_exposure_s = max(0.0, self._hpv_exposure_s - 2.0 * sub_dt)
                self._hpv_h2 *= math.exp(-sub_dt / (3.0 * HPV_PHASE1_TAU_S))

        self._compute_perfusion_and_shunt(
            position=position,
            hpv_keep_factor=hpv_keep_factor,
            mac_sevo=mac_sevo,
            ph=ph,
            temp_c=temp_c,
            co_ratio=co_ratio,
            peep_cmh2o=peep_cmh2o,
            auto_peep_cmh2o=auto_peep_cmh2o,
            o2_supply_available=o2_supply_available,
        )
