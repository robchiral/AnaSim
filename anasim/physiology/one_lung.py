"""Endobronchial intubation, one-lung ventilation (OLV), and split-lung HPV.

Models ETT tip-to-carina geometry, laparoscopic/Trendelenburg migration
(Lobato 1998; Kim 2007b; Chang 2010), Murphy-eye partial-to-complete mainstem
exclusion (Ezri 2006; Sitzwohl 2010), double-lumen tube Rohrer resistance
(Spaeth 2016), biphasic hypoxic pulmonary vasoconstriction coupled to volatile
and vasodilator inhibition (isolated rat lung PsO2 in Marshall and Marshall 1983;
Talbot 2005; Lumb and Slinger 2015; Schorer 2023), dependent PEEP flow diversion
(canine Domino and Pinsky 1990; Michelet 2005), and non-dependent CPAP apneic
oxygenation (canine Alfery 1981; Hogue 1994; Kim 2012b).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from anasim.core.utils import clamp, clamp01, clamp_finite, hill_function, smoothstep01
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
    return smoothstep01(x)


@dataclass(slots=True)
class _LungSideState:
    """Per-lung gas collapse, recruitment, and biphasic HPV state."""

    gas_fraction: float = 1.0
    open_fraction: float = 1.0
    pao2_mmhg: float = 100.0
    fn2: float = 0.79
    fn2o: float = 0.0
    reinflate_boost_s: float = 0.0
    hpv_h1: float = 0.0
    hpv_h2: float = 0.0
    hpv_exposure_s: float = 0.0

    @property
    def is_settled(self) -> bool:
        return (
            self.gas_fraction >= 1.0 - 1e-6
            and self.open_fraction >= 1.0 - 1e-6
            and self.hpv_h1 <= 1e-6
            and self.hpv_h2 <= 1e-6
            and self.reinflate_boost_s <= 1e-6
        )

    def sync_ventilated_gas(self, p_alv_o2_mmhg: float, alv_fn2: float, alv_fn2o: float) -> None:
        self.pao2_mmhg = clamp_finite(p_alv_o2_mmhg, 20.0, 700.0, 100.0)
        self.fn2 = clamp_finite(alv_fn2, 0.0, 1.0, 0.75)
        self.fn2o = clamp_finite(alv_fn2o, 0.0, 0.85, 0.0)
        self.reinflate_boost_s = 0.0
        self.hpv_exposure_s = 0.0

    def step_reopen(
        self,
        dt: float,
        p_alv_o2_mmhg: float,
        alv_fn2: float,
        alv_fn2o: float,
        *,
        reopen_drive: float = 1.0,
        max_open: float = 1.0,
    ) -> None:
        if self.reinflate_boost_s > 0.0:
            self.reinflate_boost_s = max(0.0, self.reinflate_boost_s - dt)
        max_open_c = clamp01(max_open)
        if self.is_settled and max_open_c >= 1.0 - 1e-6:
            self.sync_ventilated_gas(p_alv_o2_mmhg, alv_fn2, alv_fn2o)
            return
        drive = clamp01(reopen_drive) * max_open_c
        if drive <= 0.0:
            return
        pao2_v = clamp_finite(p_alv_o2_mmhg, 20.0, 700.0, 100.0)
        fn2_v = clamp_finite(alv_fn2, 0.0, 1.0, 0.75)
        fn2o_v = clamp_finite(alv_fn2o, 0.0, 0.85, 0.0)
        reopen_alpha = -math.expm1(-dt * drive / 8.0)
        target_open = max(self.open_fraction, max_open_c)
        target_gas = max(self.gas_fraction, max_open_c)
        self.gas_fraction += (target_gas - self.gas_fraction) * reopen_alpha
        self.open_fraction += (target_open - self.open_fraction) * reopen_alpha
        self.pao2_mmhg += (pao2_v - self.pao2_mmhg) * reopen_alpha
        self.fn2 += (fn2_v - self.fn2) * reopen_alpha
        self.fn2o += (fn2o_v - self.fn2o) * reopen_alpha
        self.hpv_h1 *= math.exp(-dt * drive / HPV_PHASE1_TAU_S)
        self.hpv_h2 *= math.exp(-dt * drive / (3.0 * HPV_PHASE1_TAU_S))
        self.hpv_exposure_s = max(0.0, self.hpv_exposure_s - 2.0 * dt * drive)
        if self.hpv_h1 < 1e-5:
            self.hpv_h1 = 0.0
        if self.hpv_h2 < 1e-5:
            self.hpv_h2 = 0.0
        if max_open_c >= 1.0 - 1e-6:
            if 1.0 - self.gas_fraction < 1e-5:
                self.gas_fraction = 1.0
            if 1.0 - self.open_fraction < 1e-5:
                self.open_fraction = 1.0

    def reset(self) -> None:
        self.gas_fraction = 1.0
        self.open_fraction = 1.0
        self.pao2_mmhg = 100.0
        self.fn2 = 0.79
        self.fn2o = 0.0
        self.reinflate_boost_s = 0.0
        self.hpv_h1 = 0.0
        self.hpv_h2 = 0.0
        self.hpv_exposure_s = 0.0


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
        self.migration_sensitivity: float = 1.0
        self._ett_in_trachea: bool = False
        self._last_o2_available: bool = True
        self._last_o2_delivery_scale: float = 1.0

        # Dynamic anatomical shift and isolation outputs
        self.carina_shift_cm: float = 0.0
        self.isolation_strength: float = 0.0
        self.rul_occlusion: float = 0.0
        self.blocker_malposition: float = 0.0
        self.active_nonvent_lung: str = "none"
        self.ventilated_lung: str = "both"

        # Independent left/right lung collapse and HPV states
        self._sides: dict[str, _LungSideState] = {
            "left": _LungSideState(),
            "right": _LungSideState(),
        }
        self._last_nonvent_side: str = "right"

        # Perfusion and shunt outputs (neutral when inactive)
        self.nonvent_perfusion_fraction: float = 0.0
        self.olv_shunt_fraction: float = 0.0
        self.right_perfusion_share: float = 0.55
        self.pvr_factor: float = 1.0
        self.dependent_closing_pressure_add: float = 0.0

    def _active_side_state(self) -> _LungSideState:
        if self.active_nonvent_lung in ("left", "right"):
            return self._sides[self.active_nonvent_lung]
        return self._sides[self._last_nonvent_side]

    @property
    def nondep_gas_fraction(self) -> float:
        return self._active_side_state().gas_fraction

    @property
    def nondep_open_fraction(self) -> float:
        return self._active_side_state().open_fraction

    @property
    def nondep_pao2_mmhg(self) -> float:
        return self._active_side_state().pao2_mmhg

    @property
    def _nondep_fn2o(self) -> float:
        return self._active_side_state().fn2o

    @property
    def _reinflate_boost_s(self) -> float:
        return self._active_side_state().reinflate_boost_s

    @property
    def _hpv_h1(self) -> float:
        return self._active_side_state().hpv_h1

    @property
    def has_residual_state(self) -> bool:
        """Whether either lung still has residual collapse, reinflation boost, or HPV."""
        return not (self._sides["left"].is_settled and self._sides["right"].is_settled)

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
            and self.lung_isolation_mode not in ("dlt_left", "dlt_right")
            and self.isolated_lung == "none"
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
    def delivered_nondep_cpap_cmh2o(self) -> float:
        """Actual delivered non-dependent lung CPAP (cmH2O); scales smoothly with O2 supply delivery."""
        if self.is_intentional_olv and self._last_o2_delivery_scale > 0.0 and self.nondep_cpap_cmh2o > 0.0:
            return self.nondep_cpap_cmh2o * self._last_o2_delivery_scale
        return 0.0

    @property
    def nondep_cpap_o2_flow_l_min(self) -> float:
        """Unscaled auxiliary O2 flow demand (L/min) for an active non-dependent lung CPAP system."""
        if not self.is_intentional_olv or self.nondep_cpap_cmh2o <= 0.0:
            return 0.0
        return clamp(2.0 + 0.6 * self.nondep_cpap_cmh2o, 2.0, 8.0)

    @property
    def contralateral_ventilation_fraction(self) -> float:
        """Ventilation fraction reaching the excluded/contralateral lung (0-1)."""
        return clamp01(1.0 - self.isolation_strength)

    def side_exclusions(self, right_ptx_collapse: float = 0.0) -> tuple[float, float]:
        """Return combined (left_excluded, right_excluded) lung fractions in [0, 1].

        Combines active isolation, residual unrecruited collapse, right upper-lobe
        exclusion, and right-sided pneumothorax collapse per lung before bilateral
        aggregation so ipsilateral pathologies do not double-count.
        """
        iso = self.isolation_strength if self._ett_in_trachea else 0.0
        left_unopen = clamp01(1.0 - self._sides["left"].open_fraction) if self.has_residual_state else 0.0
        right_unopen = clamp01(1.0 - self._sides["right"].open_fraction) if self.has_residual_state else 0.0
        if iso > 1e-6 and self.active_nonvent_lung == "left":
            left_excl = max(iso, left_unopen)
            rul_excl = (0.20 / 0.55) * self.rul_occlusion * iso
            right_olv = clamp01(right_unopen + (1.0 - right_unopen) * rul_excl)
        elif iso > 1e-6 and self.active_nonvent_lung == "right":
            left_excl = left_unopen
            right_olv = max(iso, right_unopen)
        else:
            left_excl = left_unopen
            right_olv = right_unopen
        ptx_c = clamp01(clamp_finite(right_ptx_collapse, 0.0, 1.0, 0.0))
        right_excl = max(right_olv, ptx_c)
        return left_excl, right_excl

    def combined_ventilated_fraction(self, right_ptx_collapse: float = 0.0) -> float:
        """Bilateral ventilated anatomical fraction (0.10-1.0) combining OLV, residual collapse, and right PTX."""
        left_excl, right_excl = self.side_exclusions(right_ptx_collapse)
        floor = 0.10 if right_ptx_collapse > 1e-6 else 0.35
        return clamp(1.0 - 0.45 * left_excl - 0.55 * right_excl, floor, 1.0)

    @property
    def ventilated_lung_fraction(self) -> float:
        """Fraction of anatomical bilateral lung volume currently ventilated without PTX (0.35-1.0)."""
        return self.combined_ventilated_fraction(0.0)

    @property
    def is_blocker_malpositioned(self) -> bool:
        """Whether carinal migration pushed the single-lumen ETT against an inflated coaxial blocker."""
        return self._ett_in_trachea and self.blocker_malposition >= 0.20

    @property
    def surgical_exposure_impaired(self) -> bool:
        """Non-dependent CPAP >= 8 cmH2O interferes with thoracic surgical exposure (Kim 2012b)."""
        return (
            self.is_intentional_olv
            and self.delivered_nondep_cpap_cmh2o >= 8.0
            and self.nondep_open_fraction >= 0.45
        )

    def seed_ventilated_gases(
        self,
        p_alv_o2_mmhg: float,
        alv_fn2: float = 0.75,
        alv_fn2o: float = 0.0,
    ) -> None:
        """Sync any settled, currently ventilated lung(s) with live alveolar gas fractions."""
        excluded = self.active_nonvent_lung if self.isolation_strength > 1e-6 else "none"
        for side_name, side in self._sides.items():
            if side_name != excluded and side.is_settled:
                side.sync_ventilated_gas(p_alv_o2_mmhg, alv_fn2, alv_fn2o)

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
            # Cephalad carina shift past an inflated right blocker causes coaxial cuff impingement
            # and partial proximal tracheal/contralateral airway obstruction.
            malpos = self.blocker_malposition
            r_add = 1.1 + 3.2 * iso + 4.5 * self.rul_occlusion + 10.0 * malpos
            k2_mult = 1.35 * (1.0 + 0.60 * malpos)
            return r_add, base_k2_insp * k2_mult, base_k2_exp * k2_mult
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
            self._clear_airway_geometry()
            return
        if reset_depth:
            self.ett_depth_cm = self.optimal_ett_depth_cm
        self._update_geometry_outputs()

    def set_ett_depth(self, depth_cm: float) -> None:
        """Set ETT depth at upper incisors (15-32 cm)."""
        val = bounded_number("ETT depth", depth_cm, ETT_DEPTH_MIN_CM, ETT_DEPTH_MAX_CM, unit="cm")
        if (
            self._ett_in_trachea
            and self.lung_isolation_mode == "blocker_right"
            and self.isolated_lung == "right"
            and (self.carina_effective_cm - val) < -1e-6
            and (self.ett_tip_to_carina_cm >= -1e-6 or val > self.ett_depth_cm + 1e-6)
        ):
            raise ValueError(
                "Cannot advance a single-lumen ETT into the right mainstem while a right bronchial blocker is inflated"
            )
        self.ett_depth_cm = val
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
        p_alv_o2_mmhg: float | None = None,
        alv_fn2: float | None = None,
        alv_fn2o: float | None = None,
    ) -> None:
        """Configure intentional DLT or bronchial-blocker lung isolation atomically."""
        if not isinstance(mode, str) or mode not in LUNG_ISOLATION_MODES:
            choices = ", ".join(LUNG_ISOLATION_MODES)
            raise ValueError(f"lung_isolation_mode must be one of: {choices}")
        validated_dlt = self.dlt_size_fr
        if dlt_size_fr is not None:
            if isinstance(dlt_size_fr, bool) or not isinstance(dlt_size_fr, int) or dlt_size_fr not in DLT_SIZES_FR:
                raise ValueError(f"dlt_size_fr must be one of {DLT_SIZES_FR}")
            validated_dlt = dlt_size_fr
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
            if mode == "blocker_right" and isolated_lung == "left":
                raise ValueError("blocker_right can only isolate the 'right' lung or 'none'")
            if mode == "blocker_left" and isolated_lung == "right":
                raise ValueError("blocker_left can only isolate the 'left' lung or 'none'")
            iso_lung = isolated_lung
        if (
            self._ett_in_trachea
            and mode == "blocker_right"
            and iso_lung == "right"
            and self.ett_tip_to_carina_cm < -1e-6
        ):
            raise ValueError(
                "Withdraw the endobronchial ETT above the carina before isolating the right lung with a right bronchial blocker"
            )

        if p_alv_o2_mmhg is not None:
            self.seed_ventilated_gases(
                p_alv_o2_mmhg,
                0.75 if alv_fn2 is None else alv_fn2,
                0.0 if alv_fn2o is None else alv_fn2o,
            )
        prev_nonvent = self.active_nonvent_lung
        was_dlt = self.lung_isolation_mode in ("dlt_left", "dlt_right")
        is_dlt = mode in ("dlt_left", "dlt_right")
        self.dlt_size_fr = validated_dlt
        self.lung_isolation_mode = mode
        self.isolated_lung = iso_lung
        # Exchanging a deep single-lumen ETT for a DLT seats the new tube cleanly at the carina;
        # coaxial bronchial blockers pass through the existing ETT without changing its depth.
        if is_dlt and not was_dlt and self._ett_in_trachea and self.ett_tip_to_carina_cm < -1e-6:
            self.ett_depth_cm = clamp(
                round(self.carina_effective_cm - 3.0, 1),
                ETT_DEPTH_MIN_CM,
                ETT_DEPTH_MAX_CM,
            )
        self._update_geometry_outputs()
        if iso_lung == "none" or self.active_nonvent_lung != prev_nonvent:
            self.nondep_cpap_cmh2o = 0.0

    def set_nondependent_cpap(
        self,
        cmh2o: float,
        *,
        reinflate: bool = False,
        o2_available: bool = True,
        o2_delivery_scale: float | None = None,
        ipsilateral_ptx_collapse: float = 0.0,
    ) -> bool:
        """Set O2 CPAP (0-15 cmH2O) on the isolated non-dependent lung; returns whether reinflation succeeded."""
        val = bounded_number("non-dependent CPAP", cmh2o, 0.0, NONDEP_CPAP_MAX_CMH2O, unit="cmH2O")
        self.nondep_cpap_cmh2o = 0.0 if val <= 1e-6 else val
        self._last_o2_available = bool(o2_available)
        self._last_o2_delivery_scale = (
            clamp01(o2_delivery_scale)
            if (o2_delivery_scale is not None and math.isfinite(o2_delivery_scale))
            else (1.0 if self._last_o2_available else 0.0)
        )
        if reinflate and self.nondep_cpap_cmh2o > 0.0:
            return self.reinflate_nondependent_lung(
                o2_available=o2_available,
                ipsilateral_ptx_collapse=ipsilateral_ptx_collapse,
            )
        return False

    def reinflate_nondependent_lung(
        self, *, o2_available: bool = True, ipsilateral_ptx_collapse: float = 0.0,
    ) -> bool:
        """Perform a brief manual O2 recruitment inflation of the isolated non-dependent lung.

        Requires pressurized O2 supply and fails if severe ipsilateral pneumothorax prevents expansion.
        """
        self._last_o2_available = bool(o2_available)
        if not self._ett_in_trachea or self.isolation_strength <= 1e-4 or self.active_nonvent_lung not in ("left", "right"):
            return False
        if not o2_available:
            return False
        ptx_c = (
            clamp01(clamp_finite(ipsilateral_ptx_collapse, 0.0, 1.0, 0.0))
            if self.active_nonvent_lung == "right"
            else 0.0
        )
        if ptx_c >= 0.50:
            return False
        max_open = 1.0 - ptx_c
        side = self._sides[self.active_nonvent_lung]
        side.open_fraction = max(side.open_fraction, max_open)
        side.gas_fraction = max(side.gas_fraction, 0.90 * max_open)
        side.pao2_mmhg = max(side.pao2_mmhg, 620.0)
        side.fn2 = 0.05
        side.fn2o = 0.0
        side.reinflate_boost_s = 25.0 * max_open
        return True

    def _clear_airway_geometry(self) -> None:
        """Clear intratracheal isolation geometry while preserving residual per-lung collapse/HPV."""
        self.isolation_strength = 0.0
        self.rul_occlusion = 0.0
        self.blocker_malposition = 0.0
        self.active_nonvent_lung = "none"
        self.ventilated_lung = "both"
        self.dependent_closing_pressure_add = 0.0

    def _clear_isolation_outputs(self) -> None:
        self._clear_airway_geometry()
        for side in self._sides.values():
            side.reset()
        self.nonvent_perfusion_fraction = 0.0
        self.olv_shunt_fraction = 0.0
        self.right_perfusion_share = 0.55
        self.pvr_factor = 1.0

    def reset(self) -> None:
        """Reset all endobronchial/OLV state back to neutral two-lung defaults."""
        self.ett_depth_cm = self.optimal_ett_depth_cm
        self.lung_isolation_mode = "none"
        self.isolated_lung = "none"
        self.dlt_size_fr = self.default_dlt_size_fr
        self.nondep_cpap_cmh2o = 0.0
        self.migration_sensitivity = 1.0
        self.carina_shift_cm = 0.0
        self._last_o2_available = True
        self._last_o2_delivery_scale = 1.0
        self._last_nonvent_side = "right"
        self._clear_isolation_outputs()

    def _update_geometry_outputs(self) -> None:
        """Recompute isolation strength and active non-ventilated lung from geometry/mode."""
        if not self._ett_in_trachea:
            self.isolation_strength = 0.0
            self.rul_occlusion = 0.0
            self.blocker_malposition = 0.0
            self.active_nonvent_lung = "none"
            self.ventilated_lung = "both"
            return
        mode = self.lung_isolation_mode
        if mode in ("dlt_left", "dlt_right"):
            self.rul_occlusion = 0.0
            self.blocker_malposition = 0.0
            if self.isolated_lung in ("left", "right"):
                self.isolation_strength = 1.0
                self.active_nonvent_lung = self.isolated_lung
                self._last_nonvent_side = self.isolated_lung
                self.ventilated_lung = "right" if self.isolated_lung == "left" else "left"
            else:
                self.isolation_strength = 0.0
                self.active_nonvent_lung = "none"
                self.ventilated_lung = "both"
            return
        if mode in ("blocker_left", "blocker_right") and self.isolated_lung in ("left", "right"):
            penetration = max(0.0, -self.ett_tip_to_carina_cm)
            self.rul_occlusion = clamp01((penetration - 2.5) / 2.0) if self.isolated_lung == "left" else 0.0
            if mode == "blocker_right" and self.isolated_lung == "right" and penetration > 1e-6:
                self.blocker_malposition = clamp01(penetration / 1.5)
                self.isolation_strength = clamp(1.0 - 0.55 * self.blocker_malposition, 0.35, 1.0)
            else:
                self.blocker_malposition = 0.0
                self.isolation_strength = 1.0
            self.active_nonvent_lung = self.isolated_lung
            self._last_nonvent_side = self.isolated_lung
            self.ventilated_lung = "right" if self.isolated_lung == "left" else "left"
            return
        # Single-lumen ETT (with no isolation device or with a deflated coaxial blocker):
        # ETT tip-to-carina depth determines accidental right mainstem endobronchial entry.
        self.blocker_malposition = 0.0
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
        self._last_nonvent_side = "left"
        self.ventilated_lung = "right"

    def _optimal_dependent_peep(self) -> float:
        """Optimal dependent-lung PEEP (cmH2O) minimizing dependent PVR and atelectasis."""
        return clamp(6.5 + 0.20 * max(0.0, self.bmi - 25.0) - 2.5 * self.copd_severity, 4.0, 12.0)

    def _compute_perfusion_and_shunt(
        self,
        *,
        position: str,
        hpv_keep_factor: float,
        non_volatile_hpv_keep: float | None = None,
        mac_sevo: float,
        ph: float,
        temp_c: float,
        co_ratio: float,
        peep_cmh2o: float,
        auto_peep_cmh2o: float,
        o2_supply_available: bool,
        ipsilateral_ptx_collapse: float = 0.0,
    ) -> None:
        self._last_o2_available = bool(o2_supply_available)
        active_side_name = self.active_nonvent_lung if self._ett_in_trachea else "none"
        iso = self.isolation_strength if active_side_name in ("left", "right") else 0.0
        if iso <= 1e-6 and not self.has_residual_state:
            self.dependent_closing_pressure_add = 0.0
            self.nonvent_perfusion_fraction = 0.0
            self.olv_shunt_fraction = 0.0
            self.right_perfusion_share = 0.55
            self.pvr_factor = 1.0
            return

        # Lateral decubitus mediastinal/abdominal compression adds dependent closing pressure
        # during OLV (Klingstedt 1990; Spadaro 2018).
        if iso > 1e-6:
            self.dependent_closing_pressure_add = (
                2.5 * iso if position in ("left_lateral", "right_lateral") else 1.0 * iso
            )
        else:
            self.dependent_closing_pressure_add = 0.0

        # Couple volatile MAC directly to OLV HPV (Lumb and Slinger 2015; desflurane Cho 2017;
        # Schorer 2023) without double-counting hemodynamics.py's sevo_hpv_inhib term.
        mac_s = clamp_finite(mac_sevo, 0.0, 6.0, 0.0)
        if non_volatile_hpv_keep is not None:
            non_sevo_keep = clamp_finite(non_volatile_hpv_keep, 0.25, 1.0, 1.0)
        else:
            base_keep = clamp_finite(hpv_keep_factor, 0.25, 1.0, 1.0)
            hemo_sevo_keep = max(0.40, 1.0 - (0.60 * hill_function(mac_s, 1.80, 3.0) if mac_s > 0.0 else 0.0))
            non_sevo_keep = clamp(base_keep / hemo_sevo_keep, 0.25, 1.0)
        sevo_olv_inhib = 0.78 * hill_function(mac_s, 1.20, 2.2) if mac_s > 0.0 else 0.0
        olv_hpv_keep = clamp((1.0 - sevo_olv_inhib) * non_sevo_keep, 0.18, 1.0)

        f_ph = clamp(1.0 - 0.45 * clamp01((clamp_finite(ph, 6.8, 7.8, 7.4) - 7.42) / 0.18), 0.55, 1.0)
        f_temp = clamp(1.0 - 0.083 * max(0.0, 37.0 - clamp_finite(temp_c, 24.0, 43.0, 37.0)), 0.45, 1.0)
        f_co = 1.0 / (1.0 + 0.35 * max(0.0, clamp_finite(co_ratio, 0.0, 4.0, 1.0) - 1.0))
        hpv_env = olv_hpv_keep * f_ph * f_temp * f_co

        if position == "left_lateral":
            q0_l, q0_r = 0.55, 0.45
        elif position == "right_lateral":
            q0_l, q0_r = 0.35, 0.65
        else:
            q0_l, q0_r = 0.45, 0.55

        side_l = self._sides["left"]
        side_r = self._sides["right"]
        eff_hpv_l = (0.80 * side_l.hpv_h1 + 0.20 * side_l.hpv_h2) * hpv_env
        eff_hpv_r = (0.80 * side_r.hpv_h1 + 0.20 * side_r.hpv_h2) * hpv_env
        fd_scale_l = clamp(1.18 - 0.45 * q0_l, 0.70, 1.05)
        fd_scale_r = clamp(1.18 - 0.45 * q0_r, 0.70, 1.05)

        ptx_c = clamp01(clamp_finite(ipsilateral_ptx_collapse, 0.0, 1.0, 0.0))
        right_ptx_keep = 1.0 - ptx_c
        cpap_l = (self.delivered_nondep_cpap_cmh2o * iso) if (iso > 1e-6 and active_side_name == "left") else 0.0
        cpap_r = (
            self.delivered_nondep_cpap_cmh2o * right_ptx_keep * iso
            if (iso > 1e-6 and active_side_name == "right")
            else 0.0
        )

        def _cpap_res(cpap_val: float) -> float:
            if cpap_val <= 0.0:
                return 0.0
            return 0.05 * cpap_val + (0.06 * (max(0.0, cpap_val - 8.0) ** 1.3) if cpap_val > 8.0 else 0.0)

        # Dependent PEEP U-curve: low PEEP raises extra-alveolar PVR and dependent shunt via
        # lateral mediastinal compression (Spadaro 2018; Fujiwara 2001); excessive total PEEP
        # compresses dependent capillaries and diverts flow back to the collapsed lung
        # (canine Domino and Pinsky 1990; Slinger 2001; Michelet 2005).
        total_peep = max(0.0, clamp_finite(peep_cmh2o, 0.0, 40.0, 0.0)) + max(
            0.0, clamp_finite(auto_peep_cmh2o, 0.0, 30.0, 0.0),
        )
        peep_opt = self._optimal_dependent_peep()
        low_peep_def = clamp01((peep_opt - total_peep) / peep_opt) if total_peep < peep_opt else 0.0
        r_dep_low = 0.25 * (low_peep_def ** 1.5) if low_peep_def > 0.0 else 0.0
        excess_peep = max(0.0, total_peep - (peep_opt + 1.5))
        r_dep_high = 0.060 * (excess_peep ** 1.35) if excess_peep > 0.0 else 0.0
        r_dep_peep = (r_dep_low + r_dep_high) * iso
        r_l_dep = r_dep_peep if (iso > 1e-6 and active_side_name == "right") else 0.0
        r_r_dep = r_dep_peep if (iso > 1e-6 and active_side_name == "left") else 0.0

        r_l_eff = 1.0 + 3.4 * eff_hpv_l * fd_scale_l + _cpap_res(cpap_l) + r_l_dep
        r_r_eff = 1.0 + 3.4 * eff_hpv_r * fd_scale_r + _cpap_res(cpap_r) + r_r_dep

        g_l = q0_l / r_l_eff
        g_r = q0_r / r_r_eff
        g_tot = g_l + g_r
        q_l_tot = g_l / max(1e-6, g_tot)
        q_r_tot = g_r / max(1e-6, g_tot)
        self.right_perfusion_share = q_r_tot
        self.pvr_factor = clamp(1.0 / max(0.35, g_tot), 1.0, 1.85)

        left_olv, right_olv = self.side_exclusions(0.0)
        q_nv = clamp(q_l_tot * left_olv + q_r_tot * right_olv, 0.0, 0.85)
        self.nonvent_perfusion_fraction = q_nv

        # Combine residual trapped-O2 reservoir (Ko 2009; ovine Pfitzner 2001) smoothly with
        # active O2 CPAP apneic oxygenation (canine Alfery 1981) per lung for OLV-excluded regions.
        reservoir_l = clamp01((side_l.pao2_mmhg - 55.0) / 160.0) * clamp01(side_l.gas_fraction / 0.45)
        reservoir_r = (
            clamp01((side_r.pao2_mmhg - 55.0) / 160.0)
            * clamp01(side_r.gas_fraction / 0.45)
            * right_ptx_keep
        )
        apneic_l = 0.68 * side_l.open_fraction * (1.0 - math.exp(-cpap_l / 3.5)) if cpap_l > 0.0 else 0.0
        apneic_r = 0.68 * side_r.open_fraction * (1.0 - math.exp(-cpap_r / 3.5)) if cpap_r > 0.0 else 0.0
        reinflate_l = (
            0.45 * clamp01(side_l.reinflate_boost_s / 25.0) * iso
            if (side_l.reinflate_boost_s > 0.0 and iso > 1e-6 and active_side_name == "left")
            else 0.0
        )
        reinflate_r = (
            0.45 * clamp01(side_r.reinflate_boost_s / 25.0) * right_ptx_keep * iso
            if (side_r.reinflate_boost_s > 0.0 and iso > 1e-6 and active_side_name == "right")
            else 0.0
        )
        oxy_l = clamp01(1.0 - (1.0 - reservoir_l) * (1.0 - apneic_l) * (1.0 - reinflate_l))
        oxy_r = clamp01(1.0 - (1.0 - reservoir_r) * (1.0 - apneic_r) * (1.0 - reinflate_r))
        # Dependent-lung low-PEEP compression shunt in lateral OLV (reopened by PEEP 6-8 cmH2O).
        lat_weight = 1.0 if position in ("left_lateral", "right_lateral") else 0.45
        dep_zeep_shunt = (1.0 - q_nv) * 0.11 * lat_weight * (low_peep_def ** 1.25) * iso
        self.olv_shunt_fraction = clamp(
            q_l_tot * left_olv * (1.0 - oxy_l) + q_r_tot * right_olv * (1.0 - oxy_r) + dep_zeep_shunt,
            0.0,
            0.80,
        )

    def _update_position_and_o2_scale(
        self,
        iap_mmhg: float,
        trendelenburg_level: float,
        reverse_trend_level: float,
        o2_supply_available: bool,
        o2_delivery_scale: float | None,
    ) -> None:
        iap = clamp_finite(iap_mmhg, 0.0, 40.0, 0.0)
        trend = clamp_finite(trendelenburg_level, 0.0, 1.0, 0.0)
        rev_t = clamp_finite(reverse_trend_level, 0.0, 1.0, 0.0)
        self.carina_shift_cm = (
            -1.15 * clamp01(iap / 15.0) * self.migration_sensitivity
            - 0.30 * trend
            + 0.15 * rev_t
        )
        self._update_geometry_outputs()
        self._last_o2_delivery_scale = (
            clamp01(o2_delivery_scale)
            if (o2_delivery_scale is not None and math.isfinite(o2_delivery_scale))
            else (1.0 if o2_supply_available else 0.0)
        )

    def sync_instant(
        self,
        *,
        iap_mmhg: float = 0.0,
        trendelenburg_level: float = 0.0,
        reverse_trend_level: float = 0.0,
        position: str = "supine",
        p_alv_o2_mmhg: float | None = None,
        alv_fn2: float | None = None,
        alv_fn2o: float | None = None,
        hpv_keep_factor: float = 1.0,
        non_volatile_hpv_keep: float | None = None,
        mac_sevo: float = 0.0,
        ph: float = 7.4,
        temp_c: float = 37.0,
        co_ratio: float = 1.0,
        peep_cmh2o: float = 0.0,
        auto_peep_cmh2o: float = 0.0,
        o2_supply_available: bool = True,
        o2_delivery_scale: float | None = None,
        ipsilateral_ptx_collapse: float = 0.0,
    ) -> None:
        """Recompute instantaneous geometry, PVR, and shunt without advancing ODEs."""
        self._update_position_and_o2_scale(
            iap_mmhg, trendelenburg_level, reverse_trend_level, o2_supply_available, o2_delivery_scale,
        )
        if p_alv_o2_mmhg is not None:
            self.seed_ventilated_gases(
                p_alv_o2_mmhg,
                0.75 if alv_fn2 is None else alv_fn2,
                0.0 if alv_fn2o is None else alv_fn2o,
            )
        self._compute_perfusion_and_shunt(
            position=position,
            hpv_keep_factor=hpv_keep_factor,
            non_volatile_hpv_keep=non_volatile_hpv_keep,
            mac_sevo=mac_sevo,
            ph=ph,
            temp_c=temp_c,
            co_ratio=co_ratio,
            peep_cmh2o=peep_cmh2o,
            auto_peep_cmh2o=auto_peep_cmh2o,
            o2_supply_available=o2_supply_available,
            ipsilateral_ptx_collapse=ipsilateral_ptx_collapse,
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
        non_volatile_hpv_keep: float | None = None,
        mac_sevo: float = 0.0,
        ph: float = 7.4,
        temp_c: float = 37.0,
        co_ratio: float = 1.0,
        peep_cmh2o: float = 0.0,
        auto_peep_cmh2o: float = 0.0,
        pulmonary_circulation: float = 1.0,
        o2_supply_available: bool = True,
        o2_delivery_scale: float | None = None,
        ipsilateral_ptx_collapse: float = 0.0,
        reopen_drive: float = 1.0,
    ) -> None:
        """Advance non-ventilated gas collapse and biphasic HPV over dt seconds."""
        if not math.isfinite(dt) or dt < 0.0:
            return
        dt = min(dt, 3600.0)
        self._update_position_and_o2_scale(
            iap_mmhg, trendelenburg_level, reverse_trend_level, o2_supply_available, o2_delivery_scale,
        )

        # Fast-path zero overhead when standard two-lung ventilation is active and settled.
        if self.isolation_strength <= 1e-6 and not self.has_residual_state:
            self._last_o2_available = bool(o2_supply_available)
            for side in self._sides.values():
                side.sync_ventilated_gas(p_alv_o2_mmhg, alv_fn2, alv_fn2o)
            self.nonvent_perfusion_fraction = 0.0
            self.olv_shunt_fraction = 0.0
            self.right_perfusion_share = 0.55
            self.pvr_factor = 1.0
            self.dependent_closing_pressure_add = 0.0
            return

        if dt <= 0.0:
            self.seed_ventilated_gases(p_alv_o2_mmhg, alv_fn2, alv_fn2o)
            self._compute_perfusion_and_shunt(
                position=position,
                hpv_keep_factor=hpv_keep_factor,
                non_volatile_hpv_keep=non_volatile_hpv_keep,
                mac_sevo=mac_sevo,
                ph=ph,
                temp_c=temp_c,
                co_ratio=co_ratio,
                peep_cmh2o=peep_cmh2o,
                auto_peep_cmh2o=auto_peep_cmh2o,
                o2_supply_available=o2_supply_available,
                ipsilateral_ptx_collapse=ipsilateral_ptx_collapse,
            )
            return

        drive = clamp01(clamp_finite(reopen_drive, 0.0, 1.0, 0.0))
        right_ptx_keep = 1.0 - clamp01(clamp_finite(ipsilateral_ptx_collapse, 0.0, 1.0, 0.0))
        iso = self.isolation_strength
        if iso <= 1e-6 or self.active_nonvent_lung not in ("left", "right"):
            # Re-established two-lung ventilation: both sides re-aerate and wash out HPV
            # only when ventilation or recruiting distending pressure is delivered, with
            # right-sided pneumothorax capping ipsilateral re-expansion until vented.
            self._sides["left"].step_reopen(dt, p_alv_o2_mmhg, alv_fn2, alv_fn2o, reopen_drive=drive)
            self._sides["right"].step_reopen(
                dt, p_alv_o2_mmhg, alv_fn2, alv_fn2o, reopen_drive=drive, max_open=right_ptx_keep,
            )
            self._compute_perfusion_and_shunt(
                position=position,
                hpv_keep_factor=hpv_keep_factor,
                non_volatile_hpv_keep=non_volatile_hpv_keep,
                mac_sevo=mac_sevo,
                ph=ph,
                temp_c=temp_c,
                co_ratio=co_ratio,
                peep_cmh2o=peep_cmh2o,
                auto_peep_cmh2o=auto_peep_cmh2o,
                o2_supply_available=o2_supply_available,
                ipsilateral_ptx_collapse=ipsilateral_ptx_collapse,
            )
            return

        # Re-aerate / track the ventilated lung independently while advancing the excluded lung.
        vent_side_name = "left" if self.active_nonvent_lung == "right" else "right"
        self._sides[vent_side_name].step_reopen(
            dt,
            p_alv_o2_mmhg,
            alv_fn2,
            alv_fn2o,
            reopen_drive=drive,
            max_open=(right_ptx_keep if vent_side_name == "right" else 1.0),
        )

        side = self._sides[self.active_nonvent_lung]
        pulm_circ = clamp_finite(pulmonary_circulation, 0.0, 1.0, 0.0)
        pvo2 = clamp_finite(pvo2_mmhg, 10.0, 90.0, 40.0)
        if side.reinflate_boost_s > 0.0:
            side.reinflate_boost_s = max(0.0, side.reinflate_boost_s - dt)

        self._last_o2_available = bool(o2_supply_available)
        ptx_keep = right_ptx_keep if self.active_nonvent_lung == "right" else 1.0
        cpap_eff = self.delivered_nondep_cpap_cmh2o * ptx_keep
        cpap_gate = _smoothstep01(cpap_eff / 1.0)
        pao2_vent = clamp_finite(p_alv_o2_mmhg, 20.0, 700.0, 100.0)
        fn2_vent = clamp_finite(alv_fn2, 0.0, 1.0, 0.75)
        fn2o_vent = clamp_finite(alv_fn2o, 0.0, 0.85, 0.0)
        hpv_circ = clamp01(pulm_circ / 0.10)
        substeps = max(1, math.ceil(dt / 2.0))
        sub_dt = dt / substeps
        for _ in range(substeps):
            gas0 = side.gas_fraction
            open0 = side.open_fraction
            pao20 = side.pao2_mmhg

            gas_c, open_c, pao2_c = gas0, open0, pao20
            if cpap_gate > 0.0:
                open_target_full = clamp01(0.35 + 0.65 * (1.0 - math.exp(-cpap_eff / 3.0)))
                # Low CPAP applied after collapse without reinflation recruits poorly (Karzai and Schwarzkopf 2009);
                # keep open_target_low below the 0.35 recruitment gate across low CPAP (<= 7.5 cmH2O)
                # so collapsed-lung recruitment requires reinflation or high CPAP without a 3->4 cmH2O cliff.
                open_target_low = min(open_target_full, 0.20 + 0.016 * min(cpap_eff, 7.5))
                recruit_blend = max(
                    _smoothstep01((open0 - 0.35) / 0.10),
                    _smoothstep01((cpap_eff - 7.5) / 2.0),
                )
                open_target = open_target_low + recruit_blend * (open_target_full - open_target_low)
                open_tau_full = 20.0 if open_target_full >= open0 else 45.0
                open_tau = 60.0 + recruit_blend * (open_tau_full - 60.0)
                open_c = open0 + (open_target - open0) * (-math.expm1(-sub_dt / open_tau))
                gas_target = max(open_c, 0.25)
                gas_c = gas0 + (gas_target - gas0) * (-math.expm1(-sub_dt / 30.0))
                # Static O2 CPAP oxygenates patent alveoli without clearing deep HPV completely
                # (canine Alfery 1981), while continuous O2 CPAP flow washes resident N2 and N2O out.
                p_o2_target = pvo2 + 28.0 * open_c
                pao2_c = pao20 + (p_o2_target - pao20) * (-math.expm1(-sub_dt / 45.0))
                cpap_wash = -math.expm1(-sub_dt * cpap_gate / 45.0)
                side.fn2 *= 1.0 - cpap_wash
                side.fn2o *= 1.0 - cpap_wash

            gas_p, open_p, pao2_p = gas0, open0, pao20
            if cpap_gate < 1.0:
                # Passive recoil (open-chest OLV) + gas-solubility absorption (Ko 2009; ovine Pfitzner 2001),
                # blended smoothly from two-lung ventilation over iso in [0, 0.5] so partial
                # mainstem entry has no step cliff while occluded lungs (>= 0.5) desaturate fully.
                iso_eff = _smoothstep01(iso / 0.50)
                if self.is_intentional_olv and gas_p > 0.22:
                    gas_p -= (gas_p - 0.22) * (-math.expm1(-sub_dt * iso_eff / 45.0))
                # Blood-borne gas absorption pauses at zero pulmonary flow.
                if pulm_circ > 0.0:
                    fn2 = clamp01(side.fn2)
                    fn2o = clamp01(side.fn2o)
                    tau_abs = 210.0 * fn2o + 420.0 * max(0.0, 1.0 - fn2 - fn2o) + 1350.0 * fn2
                    tau_abs = clamp(tau_abs, 180.0, 1400.0)
                    gas_p *= math.exp(-sub_dt * pulm_circ * iso_eff / tau_abs)
                    # Alveolar O2 tension equilibrates toward PvO2 faster than total N2 volume collapses.
                    pao2_tau = (115.0 if self.is_intentional_olv else 85.0) * max(0.25, gas_p)
                    pao2_p += (pvo2 - pao2_p) * (-math.expm1(-sub_dt * pulm_circ * iso_eff / pao2_tau))
                open_tau_p = 60.0 if self.is_intentional_olv else 120.0
                open_p += (gas_p - open_p) * (-math.expm1(-sub_dt * iso_eff / open_tau_p))
                if iso_eff < 1.0 and drive > 0.0:
                    vent_alpha = -math.expm1(-sub_dt * (1.0 - iso_eff) * drive / 8.0)
                    gas_p += (1.0 - gas_p) * vent_alpha
                    open_p += (1.0 - open_p) * vent_alpha
                    pao2_p += (pao2_vent - pao2_p) * vent_alpha
                    side.fn2 += (fn2_vent - side.fn2) * vent_alpha
                    side.fn2o += (fn2o_vent - side.fn2o) * vent_alpha

            side.gas_fraction = gas_p + cpap_gate * (gas_c - gas_p)
            side.open_fraction = open_p + cpap_gate * (open_c - open_p)
            side.pao2_mmhg = pao2_p + cpap_gate * (pao2_c - pao2_p)

            # Geometric HPV stimulus PsO2 = PAO2^0.62 * PvO2^0.38 (isolated rat lung in Marshall and Marshall 1983; Lumb and Slinger 2015).
            if hpv_circ > 0.0:
                hpv_dt = sub_dt * hpv_circ
                p_so2 = (max(10.0, side.pao2_mmhg) ** 0.62) * (max(10.0, pvo2) ** 0.38)
                pvo2_gate = clamp(0.47 + 0.012 * pvo2, 0.55, 1.0)
                s_hpv = (1.0 / (1.0 + (p_so2 / HPV_HUMAN_ED50_MMHG) ** HPV_HUMAN_HILL)) * pvo2_gate * iso

                side.hpv_h1 += (s_hpv - side.hpv_h1) * (-math.expm1(-hpv_dt / HPV_PHASE1_TAU_S))
                if s_hpv > 0.30:
                    side.hpv_exposure_s += hpv_dt
                    if side.hpv_exposure_s > HPV_PHASE2_DELAY_S:
                        side.hpv_h2 += (s_hpv - side.hpv_h2) * (-math.expm1(-hpv_dt / HPV_PHASE2_TAU_S))
                else:
                    side.hpv_exposure_s = max(0.0, side.hpv_exposure_s - 2.0 * hpv_dt)
                    side.hpv_h2 *= math.exp(-hpv_dt / (3.0 * HPV_PHASE1_TAU_S))

        self._compute_perfusion_and_shunt(
            position=position,
            hpv_keep_factor=hpv_keep_factor,
            non_volatile_hpv_keep=non_volatile_hpv_keep,
            mac_sevo=mac_sevo,
            ph=ph,
            temp_c=temp_c,
            co_ratio=co_ratio,
            peep_cmh2o=peep_cmh2o,
            auto_peep_cmh2o=auto_peep_cmh2o,
            o2_supply_available=o2_supply_available,
            ipsilateral_ptx_collapse=ipsilateral_ptx_collapse,
        )
