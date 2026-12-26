"""Mammillary pharmacokinetic models, nonlinear HeparinPK, and inhaled AlbuterolPK.

Sources are cited on each model and in docs/REFERENCES.md.

Units: volumes L, clearances L/min, ke0 1/min, inputs in model units per
second. Concentrations are µg/mL (mg/L) for propofol, remimazolam, etomidate,
ketamine, lidocaine, bupivacaine, ropivacaine, amiodarone, dantrolene,
rocuronium, succinylcholine, esmolol, protamine, methylene blue, tranexamic
acid, furosemide, and adenosine, ng/mL for opioids, midazolam, dexmedetomidine,
naloxone, flumazenil, vasoactive drugs other than vasopressin (including
nitroglycerin, nicardipine, and clevidipine), atropine, labetalol,
glycopyrrolate, and neostigmine, mU/L for vasopressin and insulin, U/L for
saturable HeparinPK, and effective delivered MDI puffs for airway-depot
AlbuterolPK.
"""

import math
from dataclasses import dataclass
from operator import attrgetter
from typing import TypedDict

import numpy as np

from anasim.core.numerics import expm
from anasim.core.utils import (
    clamp,
    clamp01,
    clamp_finite,
    fill_response_rows,
    hill_function,
)

from .patient import Patient


@dataclass(slots=True)
class PKState:
    """Compartment concentrations. Unused peripheral compartments stay at zero."""

    c1: float = 0.0  # Central (plasma)
    c2: float = 0.0  # Fast peripheral
    c3: float = 0.0  # Slow peripheral
    ce: float = 0.0  # Effect site
    ce_bis: float = 0.0  # Separate BIS effect site (remimazolam)
    ce_response: float = 0.0  # Clinical response / sedation (propofol, dexmedetomidine)
    ce_resp: float = 0.0  # Respiratory depression
    ce_rr: float = 0.0  # Morphine/hydromorphone respiratory rate
    ce_cv: float = 0.0  # Cardiovascular effect
    ce_hr: float = 0.0  # Chronotropy (atropine, ketamine, dexmedetomidine, amiodarone)
    ce_transit: float = 0.0  # Transit before the primary effect site
    ce_neuro: float = 0.0  # Local anesthetic CNS exposure
    ce_central: float = 0.0  # Faster central/laryngeal effect site (succinylcholine)
    ce_nmj: float = 0.0  # Neuromuscular junction effect site (neostigmine)
    ce_vasc: float = 0.0  # Peripheral vascular alpha-2B effect site (dexmedetomidine)


_MAX_PK_STEP_SEC = 86400.0


def _pow(base: float, exp: float) -> float:
    if exp == 0.0:
        return 1.0
    if exp == 1.0:
        return base
    if exp == 2.0:
        return base * base
    return base ** exp


class MammillaryPK:
    """Central compartment with up to two peripheral compartments and effect sites.

    Mass is V1*c1 + V2*c2 + V3*c3. Hemodynamic scaling changes the vascular
    part of the central volume with blood volume, renal clearance with renal
    perfusion, and other clearances with cardiac output using per-model
    exponents. Peripheral volumes stay fixed so redistribution conserves mass.
    Below 30% of resting output, transport to organs, peripheral compartments,
    and effect sites slows with flow. Intravascular esterase clearance continues.
    """

    def __init__(
        self,
        v1: float,
        cl1: float,
        ke0: float,
        v2: float = 0.0,
        cl2: float = 0.0,
        v3: float = 0.0,
        cl3: float = 0.0,
        cl1_co_exponent: float = 1.0,
        distribution_co_exponent: float = 1.0,
        additional_effect_sites: tuple[tuple[str, float], ...] = (),
        basal_input_rate: float = 0.0,
        renal_fraction: float = 0.0,
        cl1_deficit_exponent: float = 0.0,
        distribution_deficit_exponent: float = 0.0,
        effect_site_transit_rate: float | None = None,
        intravascular_clearance: bool = False,
    ):
        self.v1_base = v1
        self._v1 = v1
        self.cl1_base = cl1
        self._cl1 = cl1
        self.cl1_scale = 1.0
        self.v1_scale = 1.0
        self.cl2_scale = self.cl3_scale = 1.0
        self.basal_input_rate = basal_input_rate  # Model mass units per second.
        self.cl2_base = cl2
        self.cl3_base = cl3
        self._cl2 = cl2
        self._cl3 = cl3
        self.v2 = v2
        self.v3 = v3
        self.ke0 = ke0
        self.cl1_co_exponent = cl1_co_exponent
        self.renal_fraction = renal_fraction
        self.intravascular_clearance = intravascular_clearance
        self.effect_input_fraction = 1.0  # Fraction of plasma exposure reaching effect sites
        # Exponents on the blood-volume ratio, applied only below baseline volume.
        self.cl1_deficit_exponent = cl1_deficit_exponent
        self.distribution_deficit_exponent = distribution_deficit_exponent
        self.distribution_co_exponent = distribution_co_exponent
        self.ce_input = "ce_transit" if effect_site_transit_rate is not None else "c1"
        self._has_transit = effect_site_transit_rate is not None
        transit = (("ce_transit", effect_site_transit_rate),) if effect_site_transit_rate is not None else ()
        # The primary site is last so TCI and decay predictions target it.
        self.effect_sites = (*transit, *additional_effect_sites, ("ce", ke0))
        self._single_site = len(self.effect_sites) == 1
        self._primary_ke0 = self.effect_sites[0][1]
        self._site_names = tuple(name for name, _ in self.effect_sites)
        self._site_rates = tuple(rate for _, rate in self.effect_sites)
        self._site_getter = attrgetter(*self._site_names) if not self._single_site else None
        self._inv_v2 = 1.0 / v2 if v2 > 0 else 0.0
        self._inv_v3 = 1.0 / v3 if v3 > 0 else 0.0
        self._extra_site_names = tuple(name for name, _ in self.effect_sites[:-1])
        n_extra = len(self._extra_site_names)
        self._extra_site_0 = attrgetter(self._extra_site_names[0]) if n_extra == 1 else None
        self._extra_getter = attrgetter(*self._extra_site_names) if n_extra > 1 else None
        self._extra_0 = attrgetter(self._extra_site_names[0]) if n_extra == 2 else None
        self._extra_1 = attrgetter(self._extra_site_names[1]) if n_extra == 2 else None
        self._has_peripheral_cl = bool(cl2 or cl3)
        self._uses_deficit = bool(
            cl1_deficit_exponent != 0.0
            or (self._has_peripheral_cl and distribution_deficit_exponent != 0.0)
        )
        self._max_effect_rate = max(rate for _, rate in self.effect_sites)
        self.state_fields = (
            ("c1",) + (("c2",) if v2 > 0 else ()) + (("c3",) if v3 > 0 else ())
            + tuple(name for name, _ in self.effect_sites)
        )
        self._ce_source_idx = self.state_fields.index(self.ce_input)
        self._site_setters = tuple(getattr(PKState, name).__set__ for name in self._site_names)
        self._state_values = attrgetter(*self.state_fields)
        self.state = PKState()
        self.circulation = 1.0  # Share of normal transport
        self._temp_met_scale = 1.0
        self._temp_dist_scale = 1.0
        self._pending_hemo: tuple[float, float, float, float | None, float, float | None, float | None] | None = None
        self._last_hemo_args: tuple[float, float, float, float | None, float, float | None, float | None] | None = None
        self._apply_hemodynamics(1.0, 1.0)

    def _has_active_hemo_state(self) -> bool:
        return self.basal_input_rate > 0.0 or self.has_mass()

    def _flush_hemodynamics(self) -> None:
        pending = self._pending_hemo
        if pending is not None:
            self._pending_hemo = None
            v_ratio, co_ratio, renal_perfusion, blood_volume_l, temp_c, temp_met, temp_dist = pending
            self._apply_hemodynamics(
                v_ratio, co_ratio, renal_perfusion,
                blood_volume_l=blood_volume_l, temp_c=temp_c,
                temp_met=temp_met, temp_dist=temp_dist,
                rescale_c1=False,
            )

    @property
    def v1(self) -> float:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        return self._v1

    @v1.setter
    def v1(self, value: float) -> None:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        self._last_hemo_args = None
        self._v1 = value

    @property
    def cl1(self) -> float:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        return self._cl1

    @cl1.setter
    def cl1(self, value: float) -> None:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        self._last_hemo_args = None
        self._cl1 = value

    @property
    def cl2(self) -> float:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        return self._cl2

    @cl2.setter
    def cl2(self, value: float) -> None:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        self._last_hemo_args = None
        self._cl2 = value

    @property
    def cl3(self) -> float:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        return self._cl3

    @cl3.setter
    def cl3(self, value: float) -> None:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        self._last_hemo_args = None
        self._cl3 = value

    @property
    def temp_dist_scale(self) -> float:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        return self._temp_dist_scale

    @temp_dist_scale.setter
    def temp_dist_scale(self, value: float) -> None:
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        self._last_hemo_args = None
        self._temp_dist_scale = value

    def has_mass(self) -> bool:
        """Whether any compartment or effect site holds a nonzero concentration."""
        s = self.state
        if s.c1 or s.ce or s.c2 or s.c3:
            return True
        if self._single_site:
            return False
        if self._extra_site_0 is not None:
            return bool(self._extra_site_0(s))
        if self._extra_0 is not None and self._extra_1 is not None:
            return bool(self._extra_0(s) or self._extra_1(s))
        if self._extra_getter is not None:
            return any(self._extra_getter(s))
        return False

    @property
    def k10(self) -> float:
        return self.elimination_clearance / self.v1

    @property
    def elimination_clearance(self) -> float:
        transport = 1.0 if self.intravascular_clearance else self.circulation
        return self.cl1 * self.cl1_scale * transport

    @property
    def effective_basal_input_rate(self) -> float:
        transport = 1.0 if self.intravascular_clearance else self.circulation
        return self.basal_input_rate * transport

    @property
    def k12(self) -> float:
        return self.cl2 * self.circulation / self.v1

    @property
    def k13(self) -> float:
        return self.cl3 * self.circulation / self.v1

    def _blood_loss_keep_fraction(self, volume_l: float, baseline_blood_volume_l: float) -> float:
        if (
            not math.isfinite(volume_l)
            or volume_l <= 0.0
            or not math.isfinite(baseline_blood_volume_l)
            or baseline_blood_volume_l <= 0.0
        ):
            return 1.0
        vascular_share = min(self.v1_base, baseline_blood_volume_l) / baseline_blood_volume_l
        removed_volume = volume_l * vascular_share * self.v1_scale
        return clamp01(1.0 - removed_volume / self.v1)

    def remove_blood(self, volume_l: float, baseline_blood_volume_l: float) -> None:
        """Remove drug with shed blood from the vascular share of V1, at unit blood:plasma partitioning."""
        if self.state.c1 <= 0.0:
            return
        self.state.c1 *= self._blood_loss_keep_fraction(volume_l, baseline_blood_volume_l)

    def update_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
    ) -> None:
        """Rescale effective V1 without creating or removing central drug mass.

        Only the part of V1 up to the baseline blood volume changes with blood
        volume; the rest is tissue. Without blood_volume_l, all of V1 does.
        Core temperature scales non-renal metabolic and intercompartmental
        clearances (Leslie 1995; rocuronium override extrapolated from Caldwell 2000
        and Smeulers 1995).
        """
        if not self._has_active_hemo_state():
            self._pending_hemo = (
                v_ratio, co_ratio, renal_perfusion, blood_volume_l, temp_c, temp_met, temp_dist,
            )
            return
        self._pending_hemo = None
        self._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=temp_met, temp_dist=temp_dist,
        )

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        if math.isfinite(v_ratio + co_ratio + renal_perfusion + temp_c):
            v_r = 0.1 if v_ratio < 0.1 else (10.0 if v_ratio > 10.0 else v_ratio)
            co_r = 0.0 if co_ratio < 0.0 else (10.0 if co_ratio > 10.0 else co_ratio)
            renal_p = 0.0 if renal_perfusion < 0.0 else (5.0 if renal_perfusion > 5.0 else renal_perfusion)
            t_c = temp_c
        else:
            v_r = clamp_finite(v_ratio, 0.1, 10.0, 1.0)
            co_r = clamp_finite(co_ratio, 0.0, 10.0, 1.0)
            renal_p = clamp_finite(renal_perfusion, 0.0, 5.0, 1.0)
            t_c = clamp_finite(temp_c, 18.0, 45.0, 37.0)
        bv_l = (
            None
            if blood_volume_l is None or not math.isfinite(blood_volume_l) or blood_volume_l <= 0.0
            else blood_volume_l
        )
        hemo_key = (v_r, co_r, renal_p, bv_l, t_c, temp_met, temp_dist)
        if self._last_hemo_args == hemo_key:
            return
        self._last_hemo_args = hemo_key
        vascular = self.v1_base if bv_l is None else min(self.v1_base, bv_l)
        new_v1 = max(1e-3, (self.v1_base + vascular * (v_r - 1.0)) * self.v1_scale)
        if rescale_c1 and self.state.c1:
            self.state.c1 *= self._v1 / new_v1
        self._v1 = new_v1

        deficit = (v_r if v_r < 1.0 else 1.0) if self._uses_deficit else 1.0

        if temp_met is None or not math.isfinite(temp_met) or temp_dist is None or not math.isfinite(temp_dist):
            clamped_t = 18.0 if t_c < 18.0 else (38.5 if t_c > 38.5 else t_c)
            if temp_met is None or math.isnan(temp_met):
                temp_met = 2.0 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
            if temp_dist is None or math.isnan(temp_dist):
                temp_dist = 1.6 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
        temp_met = 0.05 if temp_met < 0.05 else (5.0 if temp_met > 5.0 else temp_met)
        temp_dist = 0.05 if temp_dist < 0.05 else (5.0 if temp_dist > 5.0 else temp_dist)
        self._temp_met_scale = temp_met
        self._temp_dist_scale = temp_dist
        cl1_co_scale = _pow(co_r, self.cl1_co_exponent) if self.cl1_co_exponent != 0.0 else 1.0
        nonrenal = (1.0 - self.renal_fraction) * cl1_co_scale * temp_met
        self._cl1 = self.cl1_base * (nonrenal + self.renal_fraction * renal_p)
        if deficit < 1.0 and self.cl1_deficit_exponent:
            self._cl1 *= _pow(deficit, self.cl1_deficit_exponent)
        if self._has_peripheral_cl:
            dist_co_scale = _pow(co_r, self.distribution_co_exponent) if self.distribution_co_exponent != 0.0 else 1.0
            distribution_scale = dist_co_scale * temp_dist
            if deficit < 1.0 and self.distribution_deficit_exponent:
                distribution_scale *= _pow(deficit, self.distribution_deficit_exponent)
            self._cl2 = self.cl2_base * distribution_scale * self.cl2_scale
            self._cl3 = self.cl3_base * distribution_scale * self.cl3_scale
        else:
            self._cl2 = self._cl3 = 0.0

    def _set_interaction_scales(
        self, *, v1: float = 1.0, cl1: float = 1.0, cl2: float = 1.0, cl3: float = 1.0,
    ) -> bool:
        """Apply drug covariates without changing central mass or losing flow scaling."""
        scales = (v1, cl1, cl2, cl3)
        old = (self.v1_scale, self.cl1_scale, self.cl2_scale, self.cl3_scale)
        resetting_to_unity = scales == (1.0, 1.0, 1.0, 1.0) and old != scales
        if scales == old or (
            not resetting_to_unity
            and all(math.isclose(a, b, rel_tol=1e-3) for a, b in zip(scales, old, strict=True))
        ):
            return False
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        self._last_hemo_args = None
        self.state.c1 *= self.v1_scale / v1
        self._v1 *= v1 / self.v1_scale
        self._cl2 *= cl2 / self.cl2_scale
        self._cl3 *= cl3 / self.cl3_scale
        self.v1_scale, self.cl1_scale, self.cl2_scale, self.cl3_scale = scales
        return True

    def step(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        """Advance with conserved midpoint steps across central, peripheral, and effect compartments."""
        s = self.state
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return s
        if input_rate_per_sec < 0.0:
            input_rate_per_sec = 0.0
        elif input_rate_per_sec > 1e12:
            input_rate_per_sec = 1e12
        if self.basal_input_rate > 0.0:
            input_rate_per_sec += self.effective_basal_input_rate
        if not (input_rate_per_sec or s.c1 or s.ce or s.c2 or s.c3 or (not self._single_site and self.has_mass())):
            return s  # Skip drugs with no input or residual concentration.
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        v1, v2, v3 = self._v1, self.v2, self.v3
        circulation = self.circulation
        effect_transport = circulation * self._temp_dist_scale
        inv_v1, inv_v2, inv_v3 = 1.0 / v1, self._inv_v2, self._inv_v3
        cl2 = self._cl2 * circulation if v2 > 0 else 0.0
        cl3 = self._cl3 * circulation if v3 > 0 else 0.0
        elimination_cl = self._cl1 * self.cl1_scale * (1.0 if self.intravascular_clearance else circulation)
        fastest_rate = max(
            (elimination_cl + cl2 + cl3) * inv_v1,
            cl2 * inv_v2,
            cl3 * inv_v3,
            self._max_effect_rate * effect_transport,
        )
        # Cap standalone huge steps to 24 h so callers get finite decayed or steady-state
        # concentrations without OverflowError or unbounded substep loops.
        dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
        # At most 0.25 s and 2% turnover per midpoint step, including after
        # blood-volume scaling. Equal flux terms preserve compartment mass.
        if dt_eff <= 0.25 and fastest_rate <= 4.8:
            substeps = 1
            dt_min = dt_eff / 60.0
        else:
            raw_steps = dt_eff * max(4.0, fastest_rate / 1.2)
            if raw_steps <= 512.0:
                substeps = max(1, math.ceil(raw_steps))
                dt_min = dt_eff / (60.0 * substeps)
            else:
                dt_eff_min = dt_eff / 60.0
                input_per_min = input_rate_per_sec * 60.0
                a_mat, b_mat = self.get_ss_matrices()
                x = self.state_vector()
                if input_per_min > 0.0 and math.isfinite(input_per_min):
                    n_dim = a_mat.shape[0]
                    aug = np.zeros((n_dim + 1, n_dim + 1), dtype=float)
                    aug[:n_dim, :n_dim] = a_mat * dt_eff_min
                    aug[:n_dim, n_dim:] = b_mat * dt_eff_min
                    x_aug = np.empty(n_dim + 1, dtype=float)
                    x_aug[:n_dim] = x
                    x_aug[n_dim] = input_per_min
                    x_new = (expm(aug) @ x_aug)[:n_dim]
                else:
                    x_new = expm(a_mat * dt_eff_min) @ x
                if np.all(np.isfinite(x_new)):
                    self.set_state_vector(x_new)
                return s
        half_dt_min = 0.5 * dt_min
        inv_v1_h = inv_v1 * half_dt_min
        inv_v1_f = inv_v1 * dt_min
        inv_v2_h = inv_v2 * half_dt_min
        inv_v2_f = inv_v2 * dt_min
        inv_v3_h = inv_v3 * half_dt_min
        inv_v3_f = inv_v3 * dt_min
        input_per_min = input_rate_per_sec * 60.0
        effect_frac = self.effect_input_fraction
        c1, c2, c3 = s.c1, s.c2, s.c3
        if self._single_site:
            ce = s.ce
            rc_half = self._primary_ke0 * effect_transport * half_dt_min
            rc_full = self._primary_ke0 * effect_transport * dt_min
            if v2 > 0 and v3 > 0:
                for _ in range(substeps):
                    flux2_0 = cl2 * (c1 - c2)
                    flux3_0 = cl3 * (c1 - c3)
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0 - flux2_0 - flux3_0) * inv_v1_h
                    c2_mid = c2 + flux2_0 * inv_v2_h
                    c3_mid = c3 + flux3_0 * inv_v3_h
                    ce_mid = ce + rc_half * (c1 * effect_frac - ce)
                    ce = ce + rc_full * (c1_mid * effect_frac - ce_mid)
                    flux2_mid = cl2 * (c1_mid - c2_mid)
                    flux3_mid = cl3 * (c1_mid - c3_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid - flux2_mid - flux3_mid) * inv_v1_f
                    c2 = c2 + flux2_mid * inv_v2_f
                    c3 = c3 + flux3_mid * inv_v3_f
            elif v2 > 0 and v3 <= 0:
                for _ in range(substeps):
                    flux2_0 = cl2 * (c1 - c2)
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0 - flux2_0) * inv_v1_h
                    c2_mid = c2 + flux2_0 * inv_v2_h
                    ce_mid = ce + rc_half * (c1 * effect_frac - ce)
                    ce = ce + rc_full * (c1_mid * effect_frac - ce_mid)
                    flux2_mid = cl2 * (c1_mid - c2_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid - flux2_mid) * inv_v1_f
                    c2 = c2 + flux2_mid * inv_v2_f
            elif v2 <= 0 and v3 <= 0:
                for _ in range(substeps):
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0) * inv_v1_h
                    ce_mid = ce + rc_half * (c1 * effect_frac - ce)
                    ce = ce + rc_full * (c1_mid * effect_frac - ce_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid) * inv_v1_f
            else:
                for _ in range(substeps):
                    flux3_0 = cl3 * (c1 - c3)
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0 - flux3_0) * inv_v1_h
                    c3_mid = c3 + flux3_0 * inv_v3_h
                    ce_mid = ce + rc_half * (c1 * effect_frac - ce)
                    ce = ce + rc_full * (c1_mid * effect_frac - ce_mid)
                    flux3_mid = cl3 * (c1_mid - c3_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid - flux3_mid) * inv_v1_f
                    c3 = c3 + flux3_mid * inv_v3_f
            s.ce = ce
        elif not self._has_transit and len(self._site_names) == 3 and self._site_getter is not None and v2 > 0:
            set0, set1, _ = self._site_setters
            r0, r1, r2 = self._site_rates
            ce0, ce1, ce2 = self._site_getter(s)
            et_half = effect_transport * half_dt_min
            et_full = effect_transport * dt_min
            rc0_h, rc1_h, rc2_h = r0 * et_half, r1 * et_half, r2 * et_half
            rc0_f, rc1_f, rc2_f = r0 * et_full, r1 * et_full, r2 * et_full
            if v3 > 0:
                for _ in range(substeps):
                    flux2_0 = cl2 * (c1 - c2)
                    flux3_0 = cl3 * (c1 - c3)
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0 - flux2_0 - flux3_0) * inv_v1_h
                    c2_mid = c2 + flux2_0 * inv_v2_h
                    c3_mid = c3 + flux3_0 * inv_v3_h
                    c1_eff_0 = c1 * effect_frac
                    c1_eff_mid = c1_mid * effect_frac
                    ce0 = ce0 + rc0_f * (c1_eff_mid - (ce0 + rc0_h * (c1_eff_0 - ce0)))
                    ce1 = ce1 + rc1_f * (c1_eff_mid - (ce1 + rc1_h * (c1_eff_0 - ce1)))
                    ce2 = ce2 + rc2_f * (c1_eff_mid - (ce2 + rc2_h * (c1_eff_0 - ce2)))
                    flux2_mid = cl2 * (c1_mid - c2_mid)
                    flux3_mid = cl3 * (c1_mid - c3_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid - flux2_mid - flux3_mid) * inv_v1_f
                    c2 = c2 + flux2_mid * inv_v2_f
                    c3 = c3 + flux3_mid * inv_v3_f
            else:
                for _ in range(substeps):
                    flux2_0 = cl2 * (c1 - c2)
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0 - flux2_0) * inv_v1_h
                    c2_mid = c2 + flux2_0 * inv_v2_h
                    c1_eff_0 = c1 * effect_frac
                    c1_eff_mid = c1_mid * effect_frac
                    ce0 = ce0 + rc0_f * (c1_eff_mid - (ce0 + rc0_h * (c1_eff_0 - ce0)))
                    ce1 = ce1 + rc1_f * (c1_eff_mid - (ce1 + rc1_h * (c1_eff_0 - ce1)))
                    ce2 = ce2 + rc2_f * (c1_eff_mid - (ce2 + rc2_h * (c1_eff_0 - ce2)))
                    flux2_mid = cl2 * (c1_mid - c2_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid - flux2_mid) * inv_v1_f
                    c2 = c2 + flux2_mid * inv_v2_f
            set0(s, ce0)
            set1(s, ce1)
            s.ce = ce2
        elif not self._has_transit and len(self._site_names) == 2 and self._site_getter is not None and v2 > 0:
            set0, _ = self._site_setters
            r0, r1 = self._site_rates
            ce0, ce1 = self._site_getter(s)
            et_half = effect_transport * half_dt_min
            et_full = effect_transport * dt_min
            rc0_h, rc1_h = r0 * et_half, r1 * et_half
            rc0_f, rc1_f = r0 * et_full, r1 * et_full
            if v3 > 0:
                for _ in range(substeps):
                    flux2_0 = cl2 * (c1 - c2)
                    flux3_0 = cl3 * (c1 - c3)
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0 - flux2_0 - flux3_0) * inv_v1_h
                    c2_mid = c2 + flux2_0 * inv_v2_h
                    c3_mid = c3 + flux3_0 * inv_v3_h
                    c1_eff_0 = c1 * effect_frac
                    c1_eff_mid = c1_mid * effect_frac
                    ce0 = ce0 + rc0_f * (c1_eff_mid - (ce0 + rc0_h * (c1_eff_0 - ce0)))
                    ce1 = ce1 + rc1_f * (c1_eff_mid - (ce1 + rc1_h * (c1_eff_0 - ce1)))
                    flux2_mid = cl2 * (c1_mid - c2_mid)
                    flux3_mid = cl3 * (c1_mid - c3_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid - flux2_mid - flux3_mid) * inv_v1_f
                    c2 = c2 + flux2_mid * inv_v2_f
                    c3 = c3 + flux3_mid * inv_v3_f
            else:
                for _ in range(substeps):
                    flux2_0 = cl2 * (c1 - c2)
                    elim_0 = elimination_cl * c1
                    c1_mid = c1 + (input_per_min - elim_0 - flux2_0) * inv_v1_h
                    c2_mid = c2 + flux2_0 * inv_v2_h
                    c1_eff_0 = c1 * effect_frac
                    c1_eff_mid = c1_mid * effect_frac
                    ce0 = ce0 + rc0_f * (c1_eff_mid - (ce0 + rc0_h * (c1_eff_0 - ce0)))
                    ce1 = ce1 + rc1_f * (c1_eff_mid - (ce1 + rc1_h * (c1_eff_0 - ce1)))
                    flux2_mid = cl2 * (c1_mid - c2_mid)
                    elim_mid = elimination_cl * c1_mid
                    c1 = c1 + (input_per_min - elim_mid - flux2_mid) * inv_v1_f
                    c2 = c2 + flux2_mid * inv_v2_f
            set0(s, ce0)
            s.ce = ce1
        else:
            site_names = self._site_names
            site_vals = [getattr(s, name) for name in site_names]
            site_rc_half = [rate * effect_transport * half_dt_min for rate in self._site_rates]
            site_rc_full = [rate * effect_transport * dt_min for rate in self._site_rates]
            n_sites = len(site_names)
            last_idx = n_sites - 1
            has_transit = self._has_transit
            for _ in range(substeps):
                flux2_0 = cl2 * (c1 - c2)
                flux3_0 = cl3 * (c1 - c3)
                elim_0 = elimination_cl * c1
                c1_mid = c1 + (input_per_min - elim_0 - flux2_0 - flux3_0) * inv_v1_h
                c2_mid = c2 + flux2_0 * inv_v2_h if v2 > 0 else 0.0
                c3_mid = c3 + flux3_0 * inv_v3_h if v3 > 0 else 0.0
                c1_eff_0 = c1 * effect_frac
                c1_eff_mid = c1_mid * effect_frac
                if not has_transit:
                    for i in range(n_sites):
                        ce_i = site_vals[i]
                        ce_mid = ce_i + site_rc_half[i] * (c1_eff_0 - ce_i)
                        site_vals[i] = ce_i + site_rc_full[i] * (c1_eff_mid - ce_mid)
                else:
                    transit_0 = site_vals[0]
                    transit_mid = transit_0 + site_rc_half[0] * (c1_eff_0 - transit_0)
                    site_vals[0] = transit_0 + site_rc_full[0] * (c1_eff_mid - transit_mid)
                    for i in range(1, last_idx):
                        ce_i = site_vals[i]
                        ce_mid = ce_i + site_rc_half[i] * (c1_eff_0 - ce_i)
                        site_vals[i] = ce_i + site_rc_full[i] * (c1_eff_mid - ce_mid)
                    ce_last = site_vals[last_idx]
                    ce_mid = ce_last + site_rc_half[last_idx] * (transit_0 - ce_last)
                    site_vals[last_idx] = ce_last + site_rc_full[last_idx] * (transit_mid - ce_mid)
                flux2_mid = cl2 * (c1_mid - c2_mid)
                flux3_mid = cl3 * (c1_mid - c3_mid)
                elim_mid = elimination_cl * c1_mid
                c1 = c1 + (input_per_min - elim_mid - flux2_mid - flux3_mid) * inv_v1_f
                if v2 > 0:
                    c2 = c2 + flux2_mid * inv_v2_f
                if v3 > 0:
                    c3 = c3 + flux3_mid * inv_v3_f
            for name, val in zip(site_names, site_vals, strict=True):
                setattr(s, name, val)
        s.c1 = c1
        if v2 > 0:
            s.c2 = c2
        if v3 > 0:
            s.c3 = c3
        return s

    def get_ss_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return continuous A (1/min) and B for the state order in `state_fields`."""
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        v1 = self._v1
        inv_v1 = 1.0 / v1
        circ = self.circulation
        has_v2 = self.v2 > 0.0
        has_v3 = self.v3 > 0.0
        n_periph = (1 if has_v2 else 0) + (1 if has_v3 else 0)
        n = n_periph + 1 + len(self.effect_sites)
        A = np.zeros((n, n))
        B = np.zeros((n, 1))
        elim = self._cl1 * self.cl1_scale * (1.0 if self.intravascular_clearance else circ)
        cl_periph_sum = 0.0
        row = 1
        if has_v2:
            cl2 = self._cl2 * circ
            cl_periph_sum += cl2
            A[0, row] = cl2 * inv_v1
            k21 = cl2 * self._inv_v2
            A[row, 0] = k21
            A[row, row] = -k21
            row += 1
        if has_v3:
            cl3 = self._cl3 * circ
            cl_periph_sum += cl3
            A[0, row] = cl3 * inv_v1
            k31 = cl3 * self._inv_v3
            A[row, 0] = k31
            A[row, row] = -k31
            row += 1
        A[0, 0] = -(elim + cl_periph_sum) * inv_v1
        eff_scale = circ * self._temp_dist_scale
        ce_src = self._ce_source_idx
        eff_frac = self.effect_input_fraction
        for name, base_rate in self.effect_sites:
            rate = base_rate * eff_scale
            source = ce_src if name == "ce" else 0
            A[row, source] = rate * (eff_frac if source == 0 else 1.0)
            A[row, row] = -rate
            row += 1
        B[0, 0] = inv_v1
        return A, B

    def state_vector(self) -> np.ndarray:
        return np.array(self._state_values(self.state))

    def set_state_vector(self, values) -> None:
        self._flush_hemodynamics()
        for name, value in zip(self.state_fields, values, strict=True):
            setattr(self.state, name, max(0.0, float(value)))

    def reset(self) -> None:
        self.state = PKState()
        self._pending_hemo = None
        self._last_hemo_args = None
        self._v1 = self.v1_base
        self._cl1 = self.cl1_base
        self._cl2 = self.cl2_base
        self._cl3 = self.cl3_base
        self.v1_scale = 1.0
        self.cl1_scale = 1.0
        self.cl2_scale = 1.0
        self.cl3_scale = 1.0
        self.effect_input_fraction = 1.0
        self.circulation = 1.0
        self._temp_met_scale = 1.0
        self._temp_dist_scale = 1.0
        self._apply_hemodynamics(1.0, 1.0)

    def _simulate_decay_stepping(self, target_fraction: float, max_seconds: int) -> float:
        """Step a detached copy at 1 s intervals until Ce reaches `target_fraction`."""
        import copy

        ce_target = self.state.ce * target_fraction
        if ce_target <= 0.0:
            return 0.0
        if self.circulation == 0.0 or max_seconds <= 0:
            return max_seconds / 60.0
        clone = copy.deepcopy(self)
        for second in range(1, max_seconds + 1):
            clone.step(1.0, 0.0)
            if clone.state.ce <= ce_target:
                return second / 60.0
        return max_seconds / 60.0

    def simulate_decay(self, target_fraction: float = 0.5, max_seconds: int = 3600) -> float:
        """Return minutes for Ce to fall to `target_fraction` with no further input."""
        ce_target = self.state.ce * target_fraction
        if ce_target <= 0.0:
            return 0.0
        if self.circulation == 0.0 or max_seconds <= 0:
            return max_seconds / 60.0
        A, B = self.get_ss_matrices()
        transition = expm(A / 60.0)
        basal_rate = self.effective_basal_input_rate
        if basal_rate:
            try:
                equilibrium = np.linalg.solve(-A, B[:, 0] * basal_rate * 60.0)
            except np.linalg.LinAlgError:
                return self._simulate_decay_stepping(target_fraction, max_seconds)
        else:
            equilibrium = np.zeros(A.shape[0])
        x = self.state_vector() - equilibrium
        # Check every second in each block, including when Ce initially rises.
        block = min(128, max_seconds)
        response = np.empty((block, len(x)))
        fill_response_rows(response, transition, -1)
        advance = np.linalg.matrix_power(transition, block)
        for start in range(0, max_seconds, block):
            count = min(block, max_seconds - start)
            crossed = np.flatnonzero(response[:count] @ x + equilibrium[-1] <= ce_target)
            if crossed.size:
                return (start + int(crossed[0]) + 1) / 60.0
            x = advance @ x
        return max_seconds / 60.0


class _CompartmentParams(TypedDict):
    v1: float
    cl1: float
    v2: float
    cl2: float
    v3: float
    cl3: float


def _from_rate_constants(
    v1: float, k10: float, k12: float, k21: float, k13: float, k31: float,
) -> _CompartmentParams:
    """Convert published micro-rate constants to volumes and clearances."""
    cl2 = k12 * v1
    cl3 = k13 * v1
    return {
        "v1": v1,
        "cl1": k10 * v1,
        "v2": cl2 / k21 if k21 > 0 else 0.0,
        "cl2": cl2,
        "v3": cl3 / k31 if k31 > 0 else 0.0,
        "cl3": cl3,
    }


def organ_clearance_scaler(patient: Patient, hepatic_fraction: float = 0.0, renal_fraction: float = 0.0) -> float:
    """Weighted clearance scaler; clearance outside the named fractions is unaffected."""
    hepatic = patient.hepatic_function
    renal = patient.renal_clearance_factor
    other = max(0.0, 1.0 - hepatic_fraction - renal_fraction)
    return hepatic_fraction * hepatic + renal_fraction * renal + other


def renal_capacity_scaling(
    patient: Patient, renal_fraction: float, hepatic_fraction: float = 0.0,
) -> tuple[float, float]:
    """Clearance scale for organ capacity, and the renal share of the scaled clearance.

    Renal perfusion acts only on the renal share left after the capacity change.
    """
    scale = organ_clearance_scaler(patient, hepatic_fraction=hepatic_fraction, renal_fraction=renal_fraction)
    return scale, renal_fraction * patient.renal_clearance_factor / scale


def hepatic_vd_multiplier(patient: Patient, severe_multiplier: float) -> float:
    """Scale volumes with hepatic impairment; severe impairment is hepatic_function 0.5."""
    severity = (1.0 - patient.hepatic_function) / 0.5
    return 1.0 + (severe_multiplier - 1.0) * severity


def _scale_volumes(params: dict, factor: float) -> dict:
    """Expand distribution volumes while preserving clearances."""
    return {key: value * factor if key.startswith("v") else value for key, value in params.items()}


class _CoExponents(TypedDict):
    cl1_co_exponent: float
    distribution_co_exponent: float


# Population parameters without an additional cardiac-output covariate.
_NO_CO_COVARIATE: _CoExponents = {"cl1_co_exponent": 0.0, "distribution_co_exponent": 0.0}
# Cardiac output during surgery under anesthesia, as a fraction of awake output
# (0.82 with TIVA, 0.85 with sevoflurane). Clearances from studies in
# anesthetized patients apply at this output.
ANESTHETIZED_OUTPUT = 0.82


def janmahasatian_ffm(weight: float, height: float, male: bool) -> float:
    """Adult fat-free mass, kg; height is in cm."""
    if not (math.isfinite(weight) and math.isfinite(height)) or weight <= 0.0 or height <= 0.0:
        raise ValueError("weight and height must be positive and finite")
    bmi = weight / (height / 100.0) ** 2
    denominator = 6680.0 + 216.0 * bmi if male else 8780.0 + 244.0 * bmi
    return 9270.0 * weight / denominator


def _eleveld_ffm(age: float, weight: float, height: float, male: bool) -> float:
    """Al-Sallami maturation of adult fat-free mass for both Eleveld models."""
    if male:
        maturation = 0.88 + 0.12 / (1.0 + (age / 13.4) ** -12.7)
    else:
        maturation = 1.11 - 0.11 / (1.0 + (age / 7.1) ** -1.1)
    return maturation * janmahasatian_ffm(weight, height, male)


def _lean_weight_kg(patient: Patient) -> float:
    """Lean-scaled equivalent body weight (kg) from Janmahasatian FFM (obesity LBW principle: Ingrande and Lemmens 2010).

    Equals actual weight in non-obese adults (BMI <= 27 kg/m^2) so published
    normal-weight PK parameters match their source cohorts; above BMI 27 it adds
    only the extra Janmahasatian fat-free mass so central volume and organ
    clearances do not scale with excess adipose tissue.
    """
    ref_w = 27.0 * (patient.height / 100.0) ** 2
    if patient.weight <= ref_w:
        return patient.weight
    male = patient.sex == "male"
    ref_ffm = janmahasatian_ffm(ref_w, patient.height, male)
    actual_ffm = janmahasatian_ffm(patient.weight, patient.height, male)
    return ref_w + max(0.0, actual_ffm - ref_ffm)


def _pregnancy_v1(patient: Patient, v1: float) -> float:
    """Expand central volume V1 for gestational blood-volume and ECF expansion (Dallmann 2017)."""
    bv = patient.pregnancy.blood_volume
    ecf = patient.pregnancy.extracellular_water
    if bv == 1.0 and ecf == 1.0:
        return v1
    nonpreg_bv_l = (patient.estimate_blood_volume() / 1000.0) / bv
    vascular_share = min(1.0, nonpreg_bv_l / max(0.5, v1))
    return v1 * (vascular_share * bv + (1.0 - vascular_share) * ecf)


# Propofol ---------------------------------------------------------------------

class PropofolPKEleveld(MammillaryPK):
    """Eleveld 2018 arterial PK and BIS effect site, with separate clinical PD sites."""

    def __init__(self, patient: Patient, concomitant_opioids: bool = True):
        age, w = patient.age, patient.weight
        male = patient.sex == "male"
        age_ref, w_ref = 35.0, 70.0
        eta = patient.variability.propofol

        pma, pma_ref = age * 52 + 40, age_ref * 52 + 40
        cl_maturation = hill_function(pma, 42.2760190602615, 9.0548452392807) / hill_function(pma_ref, 42.2760190602615, 9.0548452392807)
        q3_maturation = hill_function(pma, 68.2767978846832, 1) / hill_function(pma_ref, 68.2767978846832, 1)
        v2_ref, v3_ref = 25.5013145036879, 272.8166615043603

        v1 = 6.2830780766822 * hill_function(w, 33.5531248778544, 1) / hill_function(w_ref, 33.5531248778544, 1) * eta.v1
        v2 = v2_ref * (w / w_ref) * math.exp(-0.015633 * (age - age_ref)) * eta.v2
        v3 = v3_ref * _eleveld_ffm(age, w, patient.height, male) / _eleveld_ffm(35.0, 70.0, 170.0, True) * eta.v3
        if concomitant_opioids:
            v3 *= math.exp(-0.0138166 * age)
        cl_ref = 1.7895836588902 if male else 2.1002218877899
        if concomitant_opioids:
            cl_ref *= math.exp(-0.00285709 * age)
        params = {
            "v1": _pregnancy_v1(patient, v1),
            "cl1": cl_ref * (w / w_ref) ** 0.75 * cl_maturation * eta.cl,
            "v2": v2,
            "cl2": 1.7500983738779 * (v2 / v2_ref) ** 0.75 * (1.0 + 1.3042680471360 * (1.0 - hill_function(pma, 68.2767978846832, 1)))
            * eta.q2,
            "v3": v3,
            "cl3": 1.1085424008536 * (v3 / v3_ref) ** 0.75 * q3_maturation * eta.q3,
        }
        params = _scale_volumes(params, hepatic_vd_multiplier(patient, severe_multiplier=1.6))
        # Calibrated clinical-responsiveness equilibration (0.28/min at 70 kg,
        # t1/2 2.5 min, t_peak 2.2 min with Eleveld PK), informed by propofol BIS
        # infusion-to-bolus equilibration ranges (t1/2 2.0-3.1 min in Struys 2007;
        # t_peak 2.7 min in Doufas 2004). Respiratory equilibration half-time is
        # 2.6 min (Bouillon 2004b).
        # Eleveld's anesthetized cohort already reflects propofol's fall in cardiac
        # output (around 0.75-0.82 of awake baseline), so update_hemodynamics
        # scales downward only below 0.75 while keeping swine hemorrhagic deficit
        # scaling (Johnson 2003, 2004) intact.
        ke0_scale = (w / 70.0) ** -0.25 * eta.ke0
        super().__init__(
            ke0=0.14636965112551278 * ke0_scale,
            additional_effect_sites=(
                ("ce_response", 0.28 * ke0_scale),
                ("ce_resp", math.log(2.0) / 2.6),
            ),
            cl1_co_exponent=0.65,
            distribution_co_exponent=0.35,
            cl1_deficit_exponent=0.45,
            distribution_deficit_exponent=1.65,
            **params,
        )

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        # Eleveld parameters apply at anesthetized output (including opioid-TIVA
        # CO ~0.75-0.82); scale downward for normovolemic low-CO states (HFrEF,
        # cardiogenic shock) without shifting normodynamic TIVA clearance.
        low_co_ratio = min(1.0, clamp_finite(co_ratio, 0.0, 10.0, 1.0) / 0.75)
        super()._apply_hemodynamics(
            v_ratio, low_co_ratio, renal_perfusion, blood_volume_l=blood_volume_l,
            temp_c=temp_c, temp_met=temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )

    def update_midazolam(self, concentration_ng_ml: float) -> bool:
        """Vuyk 2009 Table 2, midazolam-only clearance covariates.

        Apply relative changes to Eleveld, centered on no midazolam, and bound
        the covariate at the studied 225 ng/mL. This transfer is an assumption.
        """
        if math.isnan(concentration_ng_ml):
            return False
        cp = clamp_finite(concentration_ng_ml, 0.0, 225.0, 0.0)
        if cp == 0.0 and self.cl1_scale == 1.0 and self.cl2_scale == 1.0 and self.cl3_scale == 1.0:
            return False
        return self._set_interaction_scales(
            cl1=math.exp(-0.000820 * cp),
            cl2=math.exp(-0.00274 * cp),
            cl3=math.exp(-0.00142 * cp),
        )


# Remifentanil -----------------------------------------------------------------

class RemifentanilPKEleveld(MammillaryPK):
    """Eleveld 2017 arterial PK, SEF effect site, and Olofsen 2010 respiratory site."""

    def __init__(self, patient: Patient):
        age, weight = patient.age, patient.weight
        eta = patient.variability.remifentanil
        size = _eleveld_ffm(age, weight, patient.height, patient.sex == "male") / _eleveld_ffm(35.0, 70.0, 170.0, True)
        aging_fast = math.exp(-0.00554 * (age - 35.0))
        aging_slow = math.exp(-0.00327 * (age - 35.0))
        sex_factor = 1.0
        if patient.sex == "female":
            sex_factor += 0.470 * hill_function(age, 12.0, 6.0) * (1.0 - hill_function(age, 45.0, 6.0))
        v2 = 8.82 * size * aging_slow * sex_factor * eta.v2
        # Cap weight in Eleveld's V3 negative exponential at its adult training ceiling
        # (106 kg) so extreme obesity retains lean/FFM-scaled peripheral volume (Egan 1998).
        v3 = 5.03 * size * math.exp(-0.0315 * (age - 35.0) - 0.0260 * (min(weight, 106.0) - 70.0)) * eta.v3
        super().__init__(
            v1=_pregnancy_v1(patient, 5.81 * size * aging_fast * eta.v1),
            v2=v2,
            v3=v3,
            cl1=2.58 * size**0.75 * hill_function(weight, 2.88, 2.0) / hill_function(70.0, 2.88, 2.0) * sex_factor * aging_slow
            * eta.cl,
            cl2=1.72 * (v2 / 8.82)**0.75 * aging_fast * sex_factor * eta.q2,
            cl3=0.124 * (v3 / 5.03)**0.75 * aging_fast * eta.q3,
            ke0=1.09 * math.exp(-0.0289 * (age - 35.0)) * eta.ke0,
            additional_effect_sites=(("ce_resp", math.log(2.0) / 0.53),),
            # Swine bled 48 mL/kg had 58% lower central clearance, half the V1,
            # and 62% lower V2, with unchanged distribution clearances (Johnson 2001).
            cl1_deficit_exponent=0.8,
            intravascular_clearance=True,
            **_NO_CO_COVARIATE,
        )


# Opioids (fentanyl, morphine, hydromorphone) ----------------------------------

def _fentanyl_pk_mass(weight_kg: float) -> float:
    """Shibutani 2004 pharmacokinetic mass (kg) for fentanyl in lean and obese adults."""
    return 52.0 / (1.0 + (196.4 * math.exp(-0.025 * weight_kg) - 53.66) / 100.0)


class FentanylPK(MammillaryPK):
    """Bae 2020 allometric three-compartment model (ng/mL).

    Volumes scale with (weight/70)^1.23 up to 70 kg and Shibutani 2004
    pharmacokinetic mass above 70 kg; clearances scale with (weight/70)^0.313
    up to 70 kg, pharmacokinetic mass in overweight/obesity (Shibutani 2004),
    and hepatic function. ke0 0.147 min^-1 is from Scott and Stanski 1987.
    """

    def __init__(self, patient: Patient):
        if patient.weight > 70.0:
            pk_size = _fentanyl_pk_mass(patient.weight) / _fentanyl_pk_mass(70.0)
            volume = pk_size ** 1.23
            flow = pk_size / ANESTHETIZED_OUTPUT
        else:
            volume = (patient.weight / 70.0) ** 1.23
            flow = (patient.weight / 70.0) ** 0.313 / ANESTHETIZED_OUTPUT
        hepatic_scale = organ_clearance_scaler(patient, hepatic_fraction=0.75)
        eta = patient.variability.fentanyl
        super().__init__(
            v1=_pregnancy_v1(patient, 10.1 * volume * eta.v1),
            cl1=0.704 * flow * hepatic_scale * eta.cl,
            v2=26.5 * volume * eta.v2,
            cl2=2.38 * flow * eta.q2,
            v3=206.0 * volume * eta.v3,
            cl3=1.49 * flow * eta.q3,
            ke0=0.147,
        )


def _meissner_opioid_params(
    patient: Patient,
    v1_ref: float,
    k10: float,
    k12: float,
    k21: float,
    k13: float,
    k31: float,
    *,
    hepatic_fraction: float,
    renal_fraction: float,
) -> tuple[_CompartmentParams, float]:
    male = patient.sex == "male"
    size = janmahasatian_ffm(patient.weight, patient.height, male) / janmahasatian_ffm(70.0, 170.0, male)
    rate_scale = size ** -0.25
    age_scale = max(0.5, 1.0 - 0.006 * max(0.0, patient.age - 40.0))
    organ_scale, active_renal = renal_capacity_scaling(
        patient, renal_fraction, hepatic_fraction=hepatic_fraction
    )
    params = _from_rate_constants(
        v1_ref * size,
        k10 / 60 * rate_scale,
        k12 / 60 * rate_scale,
        k21 / 60 * rate_scale,
        k13 / 60 * rate_scale,
        k31 / 60 * rate_scale,
    )
    params["v1"] = _pregnancy_v1(patient, params["v1"])
    params["cl1"] *= age_scale * organ_scale
    return params, active_renal


class MorphinePK(MammillaryPK):
    """Meissner 2025 Table 1 PK and Olofsen 2026 effect sites, ng/mL (input mcg).

    Olofsen's shared parameters are divided by each drug factor for morphine
    and multiplied by it for hydromorphone. Volumes scale with Janmahasatian
    fat-free mass and rate constants with FFM**-0.25 around a 70 kg, 170 cm
    reference (Meissner 2025), with age and hepatic/renal clearance scaling.
    Active morphine-6-glucuronide (M6G) accumulates in renal impairment
    (Osborne 1993: M6G AUC(0-12) ~5x normal in nondialysis kidney failure),
    adding excess CNS/respiratory activity above the normal-GFR baseline
    already folded into Olofsen's morphine PD.
    """

    def __init__(self, patient: Patient):
        params, renal_fraction = _meissner_opioid_params(
            patient, 20.0, 5.1, 4.3, 1.3, 1.2, 0.306,
            hepatic_fraction=0.65, renal_fraction=0.35,
        )
        super().__init__(
            **params,
            cl1_co_exponent=0.7,
            distribution_co_exponent=0.0,
            renal_fraction=renal_fraction,
            ke0=math.log(2.0) / (0.73 / 1.02 * 60.0),
            additional_effect_sites=(
                ("ce_resp", math.log(2.0) / (3.3 / 0.694 * 60.0)),
                ("ce_rr", math.log(2.0) / (2.2 / 0.736 * patient.variability.opioid_rate.half_time * 60.0)),
            ),
        )
        self._hepatic_function = patient.hepatic_function
        self._renal_capacity = patient.renal_clearance_factor
        self._renal_perfusion = 1.0
        self._baseline_temp = patient.baseline_temp
        self._temp_c = patient.baseline_temp
        self._m6g_actual = 0.0
        self._m6g_normal = 0.0
        self._m6g_ce_actual = 0.0
        self._m6g_ce_normal = 0.0
        self._histamine_adapted = 0.0
        self._histamine_level = 0.0

    @property
    def m6g_excess_ce(self) -> float:
        """Excess active M6G effect-site concentration (morphine ng/mL equiv) in renal failure."""
        return max(0.0, self._m6g_ce_actual - self._m6g_ce_normal)

    @property
    def histamine_level(self) -> float:
        """Normalized (0-1) rapid-bolus mast-cell histamine vasodilator mediator pool (Rosow 1982; Philbin 1981)."""
        return self._histamine_level

    def has_mass(self) -> bool:
        s = self.state
        return bool(
            s.c1 or s.ce or s.c2 or s.c3 or s.ce_resp or s.ce_rr
            or self._m6g_actual > 0.0
            or self._m6g_normal > 0.0
            or self._m6g_ce_actual > 0.0
            or self._m6g_ce_normal > 0.0
            or self._histamine_adapted > 0.0
            or self._histamine_level > 0.0
        )

    def remove_blood(self, volume_l: float, baseline_blood_volume_l: float) -> None:
        if self.state.c1 <= 0.0 and self._m6g_actual <= 0.0 and self._m6g_normal <= 0.0:
            return
        keep = self._blood_loss_keep_fraction(volume_l, baseline_blood_volume_l)
        self.state.c1 *= keep
        if self._m6g_actual > 0.0 or self._m6g_normal > 0.0:
            self._m6g_actual *= keep
            self._m6g_normal *= keep

    def _has_active_hemo_state(self) -> bool:
        return super()._has_active_hemo_state() or self._m6g_actual > 0.0 or self._m6g_normal > 0.0

    def reset(self) -> None:
        super().reset()
        self._renal_perfusion = 1.0
        self._temp_c = self._baseline_temp
        self._m6g_actual = 0.0
        self._m6g_normal = 0.0
        self._m6g_ce_actual = 0.0
        self._m6g_ce_normal = 0.0
        self._histamine_adapted = 0.0
        self._histamine_level = 0.0

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        old_v1 = self._v1
        self._renal_perfusion = clamp_finite(renal_perfusion, 0.0, 5.0, 1.0)
        self._temp_c = clamp_finite(temp_c, 18.0, 45.0, 37.0)
        super()._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )
        if rescale_c1 and self._v1 != old_v1 and self._v1 > 0.0 and (self._m6g_actual > 0.0 or self._m6g_normal > 0.0):
            scale = old_v1 / self._v1
            self._m6g_actual *= scale
            self._m6g_normal *= scale

    _M6G_K_FORM_BASE = 0.011
    _M6G_POTENCY_WEIGHT = 0.28
    _M6G_ELIM_T_HALF_MIN = 120.0
    _M6G_CE_T_HALF_MIN = 210.0
    _M6G_NONRENAL_SHARE = 0.18

    def _m6g_step_factors(self, dt_min: float) -> tuple[float, float, float, float, float, float]:
        """Return (k_form, k_elim_norm, k_elim_act, decay_norm, decay_act, alpha_ce) for dt_min."""
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        circ = self.circulation
        clamped_t = clamp(self._temp_c, 18.0, 38.5)
        # Favié 2019 (human neonatal HIE hypothermia, extrapolated to adults): parent morphine
        # glucuronidation falls ~6.9%/°C (Q10 ~2.0) and M6G clearance falls ~4.9%/°C (Q10 ~1.65).
        temp_form = 2.0 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
        temp_elim = 1.65 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
        k_form = self._M6G_K_FORM_BASE * self._hepatic_function * temp_form * circ
        k_elim_ref = (math.log(2.0) / self._M6G_ELIM_T_HALF_MIN) * temp_elim * circ
        eff_gfr = self._M6G_NONRENAL_SHARE + (1.0 - self._M6G_NONRENAL_SHARE) * clamp(
            self._renal_capacity * self._renal_perfusion, 0.0, 1.0,
        )
        k_elim_act = k_elim_ref * eff_gfr
        decay_norm = math.exp(-k_elim_ref * dt_min)
        decay_act = math.exp(-k_elim_act * dt_min)
        ke0_m6g = (math.log(2.0) / self._M6G_CE_T_HALF_MIN) * circ * self.temp_dist_scale
        alpha_ce = -math.expm1(-ke0_m6g * dt_min)
        return k_form, k_elim_ref, k_elim_act, decay_norm, decay_act, alpha_ce

    @classmethod
    def _advance_m6g(
        cls,
        c1: float,
        m6g_n: float,
        m6g_a: float,
        m6g_ce_n: float,
        m6g_ce_a: float,
        factors: tuple[float, float, float, float, float, float],
    ) -> tuple[float, float, float, float]:
        k_form, k_elim_norm, k_elim_act, decay_norm, decay_act, alpha_ce = factors
        inflow = cls._M6G_POTENCY_WEIGHT * k_form * c1
        if k_elim_norm > 0.0:
            target_n = inflow / k_elim_norm
            m6g_n = target_n + (m6g_n - target_n) * decay_norm
        if k_elim_act > 0.0:
            target_a = inflow / k_elim_act
            m6g_a = target_a + (m6g_a - target_a) * decay_act
        m6g_ce_n += (m6g_n - m6g_ce_n) * alpha_ce
        m6g_ce_a += (m6g_a - m6g_ce_a) * alpha_ce
        return m6g_n, m6g_a, m6g_ce_n, m6g_ce_a

    def step(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return self.state
        if dt_sec > 5.0 and (
            input_rate_per_sec > 0.0 or self.has_mass()
        ):
            dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
            n_sub = max(1, min(720, math.ceil(dt_eff / 5.0)))
            h = dt_eff / n_sub
            for _ in range(n_sub):
                self._step_single(h, input_rate_per_sec)
            return self.state
        return self._step_single(dt_sec, input_rate_per_sec)

    def _step_single(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        state = super().step(dt_sec, input_rate_per_sec)
        if dt_sec > 0.0 and (state.c1 > 0.0 or self._m6g_actual > 0.0 or self._m6g_normal > 0.0
                             or self._m6g_ce_actual > 0.0 or self._m6g_ce_normal > 0.0):
            # Hepatic glucuronidation produces M6G proportional to hepatic clearance;
            # M6G clears almost entirely by GFR (Osborne 1993: normal t1/2 2.6 ± 0.7 h SD;
            # modeled with a calibrated 2 h reference half-life and ~3.5 h BBB t1/2).
            factors = self._m6g_step_factors(dt_sec / 60.0)
            self._m6g_normal, self._m6g_actual, self._m6g_ce_normal, self._m6g_ce_actual = self._advance_m6g(
                state.c1, self._m6g_normal, self._m6g_actual, self._m6g_ce_normal, self._m6g_ce_actual, factors,
            )
            if state.c1 <= 1e-12:
                if self._m6g_normal < 1e-12:
                    self._m6g_normal = 0.0
                if self._m6g_actual < 1e-12:
                    self._m6g_actual = 0.0
                if self._m6g_ce_normal < 1e-12:
                    self._m6g_ce_normal = 0.0
                if self._m6g_ce_actual < 1e-12:
                    self._m6g_ce_actual = 0.0
        if dt_sec > 0.0 and (state.c1 > 0.0 or self._histamine_adapted > 0.0 or self._histamine_level > 0.0):
            # Rate- and dose-dependent mast-cell histamine release (Rosow 1982; Philbin 1981):
            # rapid high-dose IV boluses or 1 mg/kg over 10 min surge above the adapted level,
            # whereas routine 2-4 mg analgesic pushes or slow infusions release negligible histamine.
            eff_dt = dt_sec * self.circulation
            if eff_dt > 0.0:
                c1 = max(0.0, state.c1)
                self._histamine_adapted += (c1 - self._histamine_adapted) * -math.expm1(-eff_dt / 900.0)
                surge = max(0.0, c1 - self._histamine_adapted)
                if surge > 0.0:
                    h_target = hill_function(surge, 750.0, 2.5)
                else:
                    h_target = 0.0
                h_tau = 60.0 if h_target > self._histamine_level else 240.0
                self._histamine_level += (h_target - self._histamine_level) * -math.expm1(-eff_dt / h_tau)
                if c1 <= 1e-12:
                    if self._histamine_adapted < 1e-12:
                        self._histamine_adapted = 0.0
                    if self._histamine_level < 1e-12:
                        self._histamine_level = 0.0
        return state

    def simulate_decay(self, target_fraction: float = 0.5, max_seconds: int = 3600) -> float:
        """Return minutes for total active morphine + excess M6G effect-site concentration to decay."""
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        if (
            self._m6g_actual <= 1e-12
            and self._m6g_normal <= 1e-12
            and self._m6g_ce_actual <= 1e-12
            and self._m6g_ce_normal <= 1e-12
            and self._renal_capacity * self._renal_perfusion >= 0.999
        ):
            return super().simulate_decay(target_fraction=target_fraction, max_seconds=max_seconds)
        total_ce = self.state.ce + self.m6g_excess_ce
        ce_target = total_ce * target_fraction
        if ce_target <= 0.0:
            return 0.0
        if self.circulation == 0.0 or max_seconds <= 0:
            return max_seconds / 60.0
        A, _ = self.get_ss_matrices()
        transition = expm(A / 60.0)
        x = self.state_vector()
        factors = self._m6g_step_factors(1.0 / 60.0)
        m6g_n = self._m6g_normal
        m6g_a = self._m6g_actual
        m6g_ce_n = self._m6g_ce_normal
        m6g_ce_a = self._m6g_ce_actual
        ce_idx = self.state_fields.index("ce")
        for sec in range(1, max_seconds + 1):
            x = transition @ x
            m6g_n, m6g_a, m6g_ce_n, m6g_ce_a = self._advance_m6g(
                max(0.0, float(x[0])), m6g_n, m6g_a, m6g_ce_n, m6g_ce_a, factors,
            )
            if float(x[ce_idx]) + max(0.0, m6g_ce_a - m6g_ce_n) <= ce_target:
                return sec / 60.0
        return max_seconds / 60.0


class HydromorphonePK(MammillaryPK):
    """Meissner 2025 Table 1 PK with its sex factor and Olofsen 2026 sites, ng/mL."""

    def __init__(self, patient: Patient):
        v1_ref = 13.6 / 0.908 if patient.sex == "male" else 13.6 * 0.908
        params, renal_fraction = _meissner_opioid_params(
            patient, v1_ref, 6.1, 6.6, 1.6, 1.6, 0.41,
            hepatic_fraction=0.85, renal_fraction=0.15,
        )
        super().__init__(
            **params,
            cl1_co_exponent=0.7,
            distribution_co_exponent=0.0,
            renal_fraction=renal_fraction,
            ke0=math.log(2.0) / (0.73 * 1.02 * 60.0),
            additional_effect_sites=(
                ("ce_resp", math.log(2.0) / (3.3 * 0.694 * 60.0)),
                ("ce_rr", math.log(2.0) / (2.2 * 0.736 * patient.variability.opioid_rate.half_time * 60.0)),
            ),
        )


# Autonomic adjuncts and succinylcholine ---------------------------------------

class AtropinePK(MammillaryPK):
    """Hinderling 1985 I Table I plasma PK (CL 1.175 L/min, V1 19.1 L, k12 0.56 and
    k21 0.0557 /min), in ng/mL, with two-phase SA-node bolus equilibration.

    ke0 = k21 links the sustained vagolytic compartment (`ce == c2`) to Hinderling's
    peripheral tissue site (part II), while a fast arterial-access cardiac site
    (`ce_hr`, 0.90 /min) reproduces the rapid 2-2.5 min IV bolus HR peak ahead of
    glycopyrrolate (Mirakhur 1981; Ostheimer 1977) without losing 10-30 min vagal
    blockade (Weissler 1957; Poterman 2017). Lean-weight scaling from the cohort's
    72.3 kg mean and proportional renal-capacity scaling of the 56.8% renal
    fraction are simulator assumptions.
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 72.3
        params = _from_rate_constants(19.1 * lean_size, 1.175 / 19.1, 0.56, 0.0557, 0.0, 0.0)
        params["v1"] = _pregnancy_v1(patient, params["v1"])
        clearance_scale, renal_fraction = renal_capacity_scaling(patient, 0.568)
        params["cl1"] = 1.175 * lean_size**0.75 * clearance_scale
        super().__init__(
            **params,
            ke0=0.0557,
            additional_effect_sites=(("ce_hr", 0.90),),
            renal_fraction=renal_fraction,
            **_NO_CO_COVARIATE,
        )


class EphedrinePK(MammillaryPK):
    """Calibrated two-compartment IV ephedrine model (ng/mL) preserving Persky 2004
    oral Vss (4.0 L/kg) and CL while matching IV bolus onset and 60-min duration
    (Rådström 1995; Michelsen 1998).

    V1 1.15 L/kg and V2 2.85 L/kg preserve Vss 4.0 L/kg (terminal t1/2 ~6.3 h)
    with a ~9 min alpha distribution phase so a single 5-10 mg IV bolus peaks early
    and declines over 15-30 min while retaining pressor effect at 60 min.
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_size = lean_w / 70.0
        clearance_scale, renal_fraction = renal_capacity_scaling(patient, 0.70)
        super().__init__(
            v1=_pregnancy_v1(patient, 1.15 * lean_w),
            cl1=0.47 * 70.0 / 60.0 * lean_size**0.75 * clearance_scale,
            v2=2.85 * lean_w,
            cl2=4.0 * lean_size**0.75,
            ke0=0.9,
            renal_fraction=renal_fraction,
            **_NO_CO_COVARIATE,
        )


class SuccinylcholinePK(MammillaryPK):
    """Roy 2002 plasma PK with effect-site timing calibrated to Kopman 2003.

    Transit and effect-site rates (1/min) fit Table 2 twitch time courses at
    0.4-1 mg/kg. Concentrations are mcg/mL; baseline hydrolysis has no hepatic or
    flow covariate, with mild uremic BChE reduction in renal impairment (Ryan 1977).
    Neostigmine inhibits plasma butyrylcholinesterase (BChE) and
    slows junctional Phase I washout (Sunew and Hicks 1978; Fleming 1996;
    Bishop and Hornbein 1983). A faster central/laryngeal site (`ce_central`,
    Dhonneur 1999; Chung and Rowbottom 1993) mediates rapid glottic/diaphragmatic
    onset, and cumulative effect-site exposure tracks Phase II desensitization
    (Lee 1975).
    """

    NEOSTIGMINE_BCHE_IC50_NG_ML = 20.0
    NEOSTIGMINE_BCHE_IMAX = 0.95
    NEOSTIGMINE_WASHOUT_C50_NG_ML = 13.0
    NEOSTIGMINE_WASHOUT_MAX_REDUCTION = 0.85

    def __init__(self, patient: Patient):
        params = _from_rate_constants(0.009 * patient.weight, 5.0, 2.9, 1.6, 0.0, 0.0)
        params["v1"] = _pregnancy_v1(patient, params["v1"])
        # Mild uremic reduction in plasma BChE activity (Ryan 1977: ~77-84% of normal in CKD/ESRD).
        self._base_bche = 0.82 + 0.18 * clamp01(patient.renal_function)
        params["cl1"] *= self._base_bche
        super().__init__(
            **params, ke0=0.4, effect_site_transit_rate=1.3,
            additional_effect_sites=(("ce_central", 0.50),),
            intravascular_clearance=True, **_NO_CO_COVARIATE,
        )
        self.phase2_exposure = 0.0  # Cumulative mcg*min/mL exposure driving Phase II fade
        self.bche_activity = self._base_bche  # Fractional plasma BChE activity (0.05-1.0)
        self._ce_washout_scale = 1.0  # Junctional Phase I efflux multiplier under AChE inhibition

    def reset(self) -> None:
        super().reset()
        self.phase2_exposure = 0.0
        self.bche_activity = self._base_bche
        self._ce_washout_scale = 1.0

    def has_mass(self) -> bool:
        s = self.state
        return bool(
            s.c1 or s.ce or s.c2 or s.c3 or s.ce_transit or s.ce_central
            or self.phase2_exposure > 1e-9
        )

    def update_neostigmine(self, cp_ng_ml: float, ce_nmj_ng_ml: float = 0.0) -> bool:
        """Apply neostigmine plasma BChE inhibition and junctional Phase I washout slowing."""
        cp_raw = float(cp_ng_ml)
        ce_raw = float(ce_nmj_ng_ml)
        cp = 0.0 if (math.isnan(cp_raw) or cp_raw <= 0.0) else (1e6 if math.isinf(cp_raw) else cp_raw)
        ce_nmj = 0.0 if (math.isnan(ce_raw) or ce_raw <= 0.0) else (1e6 if math.isinf(ce_raw) else ce_raw)
        if (
            cp == 0.0
            and ce_nmj == 0.0
            and self.bche_activity == self._base_bche
            and self._ce_washout_scale == 1.0
            and self.cl1_scale == 1.0
        ):
            return False
        neo_bche = (
            1.0 - (self.NEOSTIGMINE_BCHE_IMAX * cp) / (self.NEOSTIGMINE_BCHE_IC50_NG_ML + cp)
            if cp > 0.0
            else 1.0
        )
        bche = self._base_bche * neo_bche
        occ_nmj = ce_nmj / (self.NEOSTIGMINE_WASHOUT_C50_NG_ML + ce_nmj) if ce_nmj > 0.0 else 0.0
        washout = 1.0 - self.NEOSTIGMINE_WASHOUT_MAX_REDUCTION * occ_nmj
        changed = (
            abs(bche - self.bche_activity) > 1e-6
            or abs(washout - self._ce_washout_scale) > 1e-6
        )
        self.bche_activity = bche
        self._ce_washout_scale = washout
        if cp == 0.0:
            if self.cl1_scale != 1.0:
                self.cl1_scale = 1.0
                changed = True
        else:
            changed = self._set_interaction_scales(cl1=neo_bche) or changed
        return changed

    def _step_asymmetric_washout(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        """Conserved midpoint integration with slowed NMJ Phase I efflux during AChE inhibition."""
        s = self.state
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return s
        if input_rate_per_sec < 0.0:
            input_rate_per_sec = 0.0
        if not (input_rate_per_sec or super().has_mass()):
            return s
        v1, v2 = self.v1, self.v2
        inv_v1, inv_v2 = 1.0 / v1, self._inv_v2
        circulation = self.circulation
        effect_transport = circulation * self.temp_dist_scale
        cl2 = self.cl2 * circulation if v2 > 0 else 0.0
        elimination_cl = self.elimination_clearance
        fastest_rate = max(
            (elimination_cl + cl2) * inv_v1,
            cl2 * inv_v2,
            self._max_effect_rate * effect_transport,
        )
        dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
        raw_steps = dt_eff * max(4.0, fastest_rate / 1.2)
        if input_rate_per_sec > 1e12:
            input_rate_per_sec = 1e12
        input_per_min = input_rate_per_sec * 60.0
        effect_frac = self.effect_input_fraction
        washout = self._ce_washout_scale

        # Effect sites order: ("ce_transit", 1.3), ("ce_central", 0.50), ("ce", 0.40)
        r_tr = self._site_rates[0] * effect_transport
        r_cen_in = self._site_rates[1] * effect_transport
        r_cen_out = r_cen_in * washout
        r_ce_in = self._site_rates[2] * effect_transport
        r_ce_out = r_ce_in * washout

        c1, c2 = s.c1, s.c2
        tr, cen, ce = s.ce_transit, s.ce_central, s.ce
        if raw_steps <= 4096.0:
            substeps = max(1, math.ceil(raw_steps))
            dt_min = dt_eff / (60.0 * substeps)
            half_dt_min = 0.5 * dt_min
            for _ in range(substeps):
                flux2_0 = cl2 * (c1 - c2)
                elim_0 = elimination_cl * c1
                c1_mid = c1 + (input_per_min - elim_0 - flux2_0) * inv_v1 * half_dt_min
                c2_mid = c2 + flux2_0 * inv_v2 * half_dt_min if v2 > 0 else 0.0
                c1_eff_0 = c1 * effect_frac
                c1_eff_mid = c1_mid * effect_frac

                tr_mid = tr + r_tr * half_dt_min * (c1_eff_0 - tr)
                tr = tr + r_tr * dt_min * (c1_eff_mid - tr_mid)

                k_cen_0 = r_cen_in if c1_eff_0 >= cen else r_cen_out
                cen_mid = cen + k_cen_0 * half_dt_min * (c1_eff_0 - cen)
                k_cen_m = r_cen_in if c1_eff_mid >= cen_mid else r_cen_out
                cen = cen + k_cen_m * dt_min * (c1_eff_mid - cen_mid)

                k_ce_0 = r_ce_in if tr >= ce else r_ce_out
                ce_mid = ce + k_ce_0 * half_dt_min * (tr - ce)
                k_ce_m = r_ce_in if tr_mid >= ce_mid else r_ce_out
                ce = ce + k_ce_m * dt_min * (tr_mid - ce_mid)

                flux2_mid = cl2 * (c1_mid - c2_mid)
                elim_mid = elimination_cl * c1_mid
                c1 = c1 + (input_per_min - elim_mid - flux2_mid) * inv_v1 * dt_min
                if v2 > 0:
                    c2 = c2 + flux2_mid * inv_v2 * dt_min
        else:
            # Unconditionally stable coarse exponential stepping for huge standalone dt.
            n_coarse = 256
            h_min = dt_eff / (60.0 * n_coarse)
            n_comp = 2 if v2 > 0 else 1
            aug = np.zeros((n_comp + 1, n_comp + 1), dtype=float)
            aug[0, 0] = -(elimination_cl + cl2) * inv_v1 * h_min
            if v2 > 0:
                aug[0, 1] = cl2 * inv_v1 * h_min
                k21 = cl2 * inv_v2 * h_min
                aug[1, 0] = k21
                aug[1, 1] = -k21
            aug[0, n_comp] = inv_v1 * h_min
            trans = expm(aug)
            u_in = input_per_min if math.isfinite(input_per_min) else 0.0
            a_tr = -math.expm1(-r_tr * h_min)
            a_cen_in = -math.expm1(-r_cen_in * h_min)
            a_cen_out = -math.expm1(-r_cen_out * h_min)
            a_ce_in = -math.expm1(-r_ce_in * h_min)
            a_ce_out = -math.expm1(-r_ce_out * h_min)
            t00 = float(trans[0, 0])
            t01 = float(trans[0, 1]) if v2 > 0 else 0.0
            t0u = float(trans[0, n_comp])
            t10 = float(trans[1, 0]) if v2 > 0 else 0.0
            t11 = float(trans[1, 1]) if v2 > 0 else 0.0
            t1u = float(trans[1, n_comp]) if v2 > 0 else 0.0
            for _ in range(n_coarse):
                c1_new = max(0.0, t00 * c1 + t01 * c2 + t0u * u_in)
                c2_new = max(0.0, t10 * c1 + t11 * c2 + t1u * u_in) if v2 > 0 else 0.0
                c1_eff = 0.5 * (c1 + c1_new) * effect_frac
                tr_prev = tr
                tr += (c1_eff - tr) * a_tr
                tr_mid = 0.5 * (tr_prev + tr)
                cen += (c1_eff - cen) * (a_cen_in if c1_eff >= cen else a_cen_out)
                ce += (tr_mid - ce) * (a_ce_in if tr_mid >= ce else a_ce_out)
                c1, c2 = c1_new, c2_new

        s.c1 = c1
        if v2 > 0:
            s.c2 = c2
        s.ce_transit = tr
        s.ce_central = cen
        s.ce = ce
        return s

    def step(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return self.state
        if input_rate_per_sec < 0.0:
            input_rate_per_sec = 0.0
        dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
        if dt_eff > 5.0 and (
            input_rate_per_sec > 0.0 or self.has_mass() or self.phase2_exposure > 0.0
        ):
            n_sub = max(1, min(720, math.ceil(dt_eff / 5.0)))
            h = dt_eff / n_sub
            for _ in range(n_sub):
                self._step_single(h, input_rate_per_sec)
            return self.state
        return self._step_single(dt_eff, input_rate_per_sec)

    def _step_single(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        ce_prev = self.state.ce
        if self._ce_washout_scale >= 1.0 - 1e-9:
            state = super().step(dt_sec, input_rate_per_sec)
        else:
            state = self._step_asymmetric_washout(dt_sec, input_rate_per_sec)
        if self.circulation > 0.0 and (ce_prev > 0.0 or state.ce > 0.0 or self.phase2_exposure > 0.0):
            dt_eff_min = (min(dt_sec, _MAX_PK_STEP_SEC) / 60.0) * self.circulation
            k_p2 = math.log(2.0) / 30.0
            decay = math.exp(-k_p2 * dt_eff_min)
            p2_scale = math.sqrt(self.cl1_scale) * self._ce_washout_scale
            ce_mid = 0.5 * (ce_prev + state.ce)
            eff_dt_p2 = -math.expm1(-k_p2 * dt_eff_min) / k_p2 if k_p2 * dt_eff_min > 1e-3 else dt_eff_min
            self.phase2_exposure = self.phase2_exposure * decay + ce_mid * p2_scale * eff_dt_p2
            if ce_mid <= 0.0 and self.phase2_exposure < 1e-12:
                self.phase2_exposure = 0.0
        return state

    def simulate_decay(self, target_fraction: float = 0.5, max_seconds: int = 3600) -> float:
        """Return minutes for Ce to fall to `target_fraction`, accounting for neostigmine washout slowing."""
        if self._ce_washout_scale >= 1.0 - 1e-9:
            return super().simulate_decay(target_fraction=target_fraction, max_seconds=max_seconds)
        return self._simulate_decay_stepping(target_fraction, max_seconds)


# Sedatives and non-propofol hypnotics -----------------------------------------

class MidazolamPK(MammillaryPK):
    """Albrecht 1999 three-compartment model (ng/mL).

    Young volunteers (24-28 y, 66-89 kg) gave Vc 7.9 L and CL 399 mL/min;
    k12 fell from 0.19 to 0.10 min^-1 by 71 years, and ke0 from 0.11 to 0.08
    min^-1. Central volume and clearances scale with lean weight from 78 kg,
    while the lipophilic slow depot V3 scales with total weight.
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 78.0
        tbw_size = patient.weight / 78.0
        years = clamp((patient.age - 26.0) / 45.0, 0.0, 1.0)
        v1_lean = 7.9 * lean_size
        k12 = 0.19 - 0.09 * years
        super().__init__(
            v1=_pregnancy_v1(patient, v1_lean),
            cl1=0.399 * lean_size**0.75 * organ_clearance_scaler(patient, hepatic_fraction=0.9),
            v2=v1_lean * k12 / 0.060,
            cl2=7.9 * k12 * lean_size**0.75,
            v3=7.9 * tbw_size * 0.065 / 0.0083,
            cl3=7.9 * 0.065 * lean_size**0.75,
            ke0=0.11 - 0.03 * years,
            cl1_co_exponent=0.2,
        )
        self._propofol_cp_ng_ml = 0.0

    def reset(self) -> None:
        super().reset()
        self._propofol_cp_ng_ml = 0.0

    def update_propofol(self, concentration_ug_ml: float) -> bool:
        """Lichtenbelt 2010 Table 2, propofol-only covariates on V1, CL and Q2.

        Apply relative changes to Albrecht, centered on no propofol, and bound
        the covariate at the studied 1.2 mcg/mL. This transfer is an assumption.
        """
        if math.isnan(concentration_ug_ml):
            return False
        cp_ng_ml = 1000.0 * clamp_finite(concentration_ug_ml, 0.0, 1.2, 0.0)
        if cp_ng_ml == self._propofol_cp_ng_ml:
            return False
        changed = self._set_interaction_scales(
            v1=math.exp(-0.000453 * cp_ng_ml),
            cl1=math.exp(-0.000205 * cp_ng_ml),
            cl2=math.exp(-0.000232 * cp_ng_ml),
        )
        if changed:
            self._propofol_cp_ng_ml = cp_ng_ml
        return changed


class RemimazolamPK(MammillaryPK):
    """Eleveld 2025 arterial three-compartment remimazolam PK (mcg/mL, input mg)
    with CNS7054 metabolite accumulation for acute tolerance and dual effect sites.

    Parent PK follows Eleveld 2025 Table 1 (n=933, 6-93 yr, 21-171 kg): linear weight
    scaling for V1/V2/V3, allometric clearance with sex (+17.7% female) and opioid
    (-13.0%) covariates, age and sex scaling on V3, renal independence for parent drug,
    and severe hepatic impairment scaling (-38.1% CL in Stöhr 2021; V3 x 2.28 in
    Eleveld 2025). Primary `ce` tracks MOAA/S clinical hypnosis and TCI targeting
    (ke0 = 0.298 min^-1), while `ce_bis` tracks slower age-dependent BIS equilibration
    (ke0 = 0.145 * exp(-0.0106 * (age - 35)) min^-1). CNS7054 tracks a depot plus
    two-compartment metabolite (Eleveld 2025; renal clearance reduction -88.7% in
    ESRD per Stöhr 2021; remifentanil inhibition C50 = 8.0 ng/mL per Vellinga 2025)
    driving competitive acute tolerance (Ca50_BIS = 8.41, Ca50_MOAAS = 11.9 mcg/mL).
    Low cardiac output (CI < 2.4 L/min/m^2) modestly lowers hepatic CES1 clearance
    (Inoue 2026; Ohno 2026).
    """

    CNS7054_CA50_BIS = 8.41  # mcg/mL (Eleveld 2025 Table 1)
    CNS7054_CA50_MOAAS = 11.9  # mcg/mL (Eleveld 2025 Table 1)
    _CNS7054_K_DEPOT = 0.215  # 1/min (Eleveld 2025 Table 1)
    _CNS7054_NONRENAL_SHARE = 0.113  # Stöhr 2021 / Eleveld 2025: ESRD -88.7% CL

    def __init__(self, patient: Patient, concomitant_opioids: bool = True):
        age = patient.age
        w = patient.weight
        is_female = 1.0 if patient.sex == "female" else 0.0
        has_opioids = 1.0 if concomitant_opioids else 0.0
        f_size = w / 70.0
        sev_hep = clamp01((0.75 - patient.hepatic_function) / 0.25)
        mild_mod_hep = clamp01((1.0 - patient.hepatic_function) / 0.25)
        f_hep_cl = (1.0 - 0.08 * mild_mod_hep) * ((0.619 / 0.92) ** sev_hep)
        f_hep_v3 = math.exp(0.824 * sev_hep)

        v1 = _pregnancy_v1(patient, 4.30730 * f_size)
        v2 = 12.2994 * f_size
        v3 = 18.6411 * f_size * math.exp(0.00730817 * (age - 35.0) + 0.287037 * is_female) * f_hep_v3
        cl1 = (
            1.11977
            * (f_size ** 0.75)
            * math.exp(0.162802 * is_female - 0.139340 * has_opioids)
            * f_hep_cl
        )
        cl2 = 1.45260 * ((v2 / 12.2994) ** 0.75)
        cl3 = 0.297838 * ((v3 / 18.6411) ** 0.75)
        ke0_bis = clamp(0.145 * math.exp(-0.0106 * (age - 35.0)), 0.04, 0.35)

        f_size_m = f_size ** 0.518
        self._m_v1_base = _pregnancy_v1(patient, 6.85 * f_size_m)
        self._m_v1 = self._m_v1_base
        self._m_v2 = 5.12 * f_size_m
        self._m_cl_base = 0.0665 * (f_size_m ** 0.75)
        self._m_q2_base = (
            0.141
            * ((self._m_v2 / 5.12) ** 0.75)
            * math.exp(0.0157 * (age - 35.0) + 1.88 * sev_hep)
        )
        self._m_renal_capacity = clamp01(patient.renal_clearance_factor)
        self._m_renal_perfusion = 1.0
        self._m_remi_cp = 0.0
        self._cns7054_depot = 0.0  # mg in metabolic transit depot
        self._cns7054_c1 = 0.0  # mcg/mL (mg/L) central metabolite
        self._cns7054_c2 = 0.0  # mcg/mL (mg/L) peripheral metabolite
        super().__init__(
            v1=v1,
            cl1=cl1,
            v2=v2,
            cl2=cl2,
            v3=v3,
            cl3=cl3,
            ke0=0.298,
            additional_effect_sites=(("ce_bis", ke0_bis),),
            cl1_co_exponent=0.45,
            distribution_co_exponent=0.25,
            renal_fraction=0.0,
        )

    @property
    def bis_tolerance_factor(self) -> float:
        """Competitive CNS7054 BIS Ce50 multiplier (>= 1.0; Eleveld 2025)."""
        return 1.0 + self._cns7054_c1 / self.CNS7054_CA50_BIS if self._cns7054_c1 > 0.0 else 1.0

    @property
    def moaas_tolerance_factor(self) -> float:
        """Competitive CNS7054 MOAA/S Ce50 multiplier (>= 1.0; Eleveld 2025)."""
        return 1.0 + self._cns7054_c1 / self.CNS7054_CA50_MOAAS if self._cns7054_c1 > 0.0 else 1.0

    def reset(self) -> None:
        super().reset()
        self._m_v1 = self._m_v1_base
        self._m_renal_perfusion = 1.0
        self._m_remi_cp = 0.0
        self._cns7054_depot = 0.0
        self._cns7054_c1 = 0.0
        self._cns7054_c2 = 0.0

    def has_mass(self) -> bool:
        return (
            super().has_mass()
            or self._cns7054_depot > 1e-12
            or self._cns7054_c1 > 1e-12
            or self._cns7054_c2 > 1e-12
        )

    def remove_blood(self, volume_l: float, baseline_blood_volume_l: float) -> None:
        super().remove_blood(volume_l, baseline_blood_volume_l)
        if (
            self._cns7054_c1 > 0.0
            and math.isfinite(volume_l)
            and volume_l > 0.0
            and math.isfinite(baseline_blood_volume_l)
            and baseline_blood_volume_l > 0.0
        ):
            m_vasc = min(self._m_v1, baseline_blood_volume_l) / baseline_blood_volume_l
            self._cns7054_c1 *= clamp01(1.0 - volume_l * m_vasc / self._m_v1)

    def update_remifentanil(self, remi_cp_ng_ml: float) -> None:
        """Vellinga 2025: remifentanil inhibits CNS7054 elimination (C50 = 8.0 ng/mL)."""
        if math.isnan(remi_cp_ng_ml):
            return
        self._m_remi_cp = clamp_finite(remi_cp_ng_ml, 0.0, 200.0, 0.0)

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        self._m_renal_perfusion = clamp_finite(renal_perfusion, 0.0, 5.0, 1.0)
        v_r = clamp_finite(v_ratio, 0.1, 10.0, 1.0)
        bv_l = (
            None
            if blood_volume_l is None or not math.isfinite(blood_volume_l) or blood_volume_l <= 0.0
            else blood_volume_l
        )
        m_vasc = self._m_v1_base if bv_l is None else min(self._m_v1_base, bv_l)
        new_m_v1 = max(1e-3, self._m_v1_base + m_vasc * (v_r - 1.0))
        if abs(new_m_v1 - self._m_v1) > 1e-12:
            if rescale_c1 and self._cns7054_c1:
                self._cns7054_c1 *= self._m_v1 / new_m_v1
            self._m_v1 = new_m_v1
        # Eleveld 2025 clearances apply at normal/anesthetized output; low CI (<2.4 L/min/m^2,
        # co_ratio < 0.80) slows hepatic CES1 clearance (Inoue 2026; Ohno 2026).
        low_co_ratio = min(1.0, clamp_finite(co_ratio, 0.0, 10.0, 1.0) / 0.80)
        super()._apply_hemodynamics(
            v_ratio, low_co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )

    @staticmethod
    def _phi1(x: float) -> float:
        """Return (exp(x) - 1) / x accurately for all x <= 0."""
        if abs(x) < 1e-5:
            return 1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0))
        return math.expm1(x) / x

    @staticmethod
    def _simplex_phi2(a: float, b: float) -> float:
        """Return integral_{x,y>=0, x+y<=1} exp(a*x + b*y) dx dy for a, b <= 0."""
        if a < b:
            a, b = b, a
        if b > -1e-3:
            s = a + b
            a2 = a * a
            b2 = b * b
            ab = a * b
            return (
                0.5
                + s / 6.0
                + (a2 + ab + b2) / 24.0
                + s * (a2 + b2) / 120.0
                + (a2 * a2 + a2 * ab + a2 * b2 + ab * b2 + b2 * b2) / 720.0
            )
        phi_a = RemimazolamPK._phi1(a)
        exp_a = math.exp(a)
        phi_ba = RemimazolamPK._phi1(b - a)
        return (phi_a - exp_a * phi_ba) / (-b)

    def _step_cns7054(self, dt_min: float, parent_elim_mg_min: float) -> None:
        if dt_min <= 0.0:
            return
        d0 = self._cns7054_depot
        c1_0 = self._cns7054_c1
        c2_0 = self._cns7054_c2
        circ = self.circulation
        if circ <= 0.0:
            self._cns7054_depot = max(0.0, d0 + parent_elim_mg_min * dt_min)
            if parent_elim_mg_min <= 1e-12:
                if self._cns7054_depot < 1e-12:
                    self._cns7054_depot = 0.0
                if self._cns7054_c1 < 1e-12:
                    self._cns7054_c1 = 0.0
                if self._cns7054_c2 < 1e-12:
                    self._cns7054_c2 = 0.0
            return
        k_dep = self._CNS7054_K_DEPOT * circ * self._temp_met_scale
        eff_renal = self._CNS7054_NONRENAL_SHARE + (1.0 - self._CNS7054_NONRENAL_SHARE) * clamp(
            self._m_renal_capacity * self._m_renal_perfusion, 0.0, 2.0,
        )
        remi_keep = 1.0 / (1.0 + self._m_remi_cp / 8.0) if self._m_remi_cp > 0.0 else 1.0
        cl_m = self._m_cl_base * eff_renal * remi_keep * circ
        q2_m = self._m_q2_base * circ * self._temp_dist_scale
        v1_m = self._m_v1
        v2_m = self._m_v2

        # Exact closed-form integration of the linear 3-state block-triangular CNS7054 ODE
        # (depot_mg, c1_m, c2_m) with constant parent elimination input: step-size invariant
        # and non-negative across all dt without per-step 4x4 matrix exponentials.
        phi1 = self._phi1
        simplex_phi2 = self._simplex_phi2
        kd_t = k_dep * dt_min
        d_next = d0 * math.exp(-kd_t) + parent_elim_mg_min * dt_min * phi1(-kd_t)
        k10 = cl_m / v1_m
        k12 = q2_m / v1_m
        k21 = q2_m / v2_m
        scale_in = k_dep / v1_m
        dt2 = dt_min * dt_min

        if q2_m <= 1e-15:
            e10 = math.exp(-k10 * dt_min)
            m_min = k10 if k10 < k_dep else k_dep
            e1_10 = math.exp(-m_min * dt_min) * dt_min * phi1(-abs(k10 - k_dep) * dt_min)
            i_10 = d0 * e1_10 + parent_elim_mg_min * dt2 * simplex_phi2(-k10 * dt_min, -kd_t)
            c1_next = c1_0 * e10 + scale_in * i_10
            c2_next = c2_0
        else:
            s_tr = k10 + k12 + k21
            p_det = k10 * k21
            diff_k = k10 + k12 - k21
            root_disc = math.sqrt(diff_k * diff_k + 4.0 * k12 * k21)
            alpha = 0.5 * (s_tr + root_disc)
            beta = (p_det / alpha) if alpha > 0.0 else 0.0
            # Homogeneous 2-compartment step: exp(M*t) = exp(-beta*t)*I + E1(alpha,beta,t)*(M + beta*I).
            exp_b = math.exp(-beta * dt_min)
            e1_ab = exp_b * dt_min * phi1(-root_disc * dt_min)
            m11_b = -(k10 + k12) + beta
            m22_b = -k21 + beta
            c1_hom = exp_b * c1_0 + e1_ab * (m11_b * c1_0 + k12 * c2_0)
            c2_hom = exp_b * c2_0 + e1_ab * (k21 * c1_0 + m22_b * c2_0)
            # Forced depot -> central/peripheral step via exact simplex integrals I(alpha), I(beta).
            m_a = alpha if alpha < k_dep else k_dep
            m_b = beta if beta < k_dep else k_dep
            e1_a = math.exp(-m_a * dt_min) * dt_min * phi1(-abs(alpha - k_dep) * dt_min)
            e1_b = math.exp(-m_b * dt_min) * dt_min * phi1(-abs(beta - k_dep) * dt_min)
            i_a = d0 * e1_a + parent_elim_mg_min * dt2 * simplex_phi2(-alpha * dt_min, -kd_t)
            i_b = d0 * e1_b + parent_elim_mg_min * dt2 * simplex_phi2(-beta * dt_min, -kd_t)
            inv_diff = 1.0 / root_disc
            c1_next = c1_hom + scale_in * ((k21 - beta) * i_b + (alpha - k21) * i_a) * inv_diff
            c2_next = c2_hom + scale_in * k21 * (i_b - i_a) * inv_diff

        self._cns7054_depot = max(0.0, d_next)
        self._cns7054_c1 = max(0.0, c1_next)
        self._cns7054_c2 = max(0.0, c2_next)
        if parent_elim_mg_min <= 1e-12:
            if self._cns7054_depot < 1e-12:
                self._cns7054_depot = 0.0
            if self._cns7054_c1 < 1e-12:
                self._cns7054_c1 = 0.0
            if self._cns7054_c2 < 1e-12:
                self._cns7054_c2 = 0.0

    def step(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return self.state
        if dt_sec > 5.0 and (input_rate_per_sec > 0.0 or self.has_mass()):
            dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
            n_sub = max(1, min(720, math.ceil(dt_eff / 5.0)))
            h = dt_eff / n_sub
            for _ in range(n_sub):
                self._step_single(h, input_rate_per_sec)
            return self.state
        return self._step_single(dt_sec, input_rate_per_sec)

    def _step_single(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
        mass_before = (
            self.v1 * max(0.0, self.state.c1)
            + self.v2 * max(0.0, self.state.c2)
            + self.v3 * max(0.0, self.state.c3)
        )
        state = super().step(dt_sec, input_rate_per_sec)
        if dt_eff > 0.0 and (
            mass_before > 0.0
            or state.c1 > 0.0
            or input_rate_per_sec > 0.0
            or self._cns7054_depot > 0.0
            or self._cns7054_c1 > 0.0
            or self._cns7054_c2 > 0.0
        ):
            mass_after = (
                self.v1 * max(0.0, state.c1)
                + self.v2 * max(0.0, state.c2)
                + self.v3 * max(0.0, state.c3)
            )
            dt_min = dt_eff / 60.0
            parent_elim = max(0.0, mass_before + max(0.0, input_rate_per_sec) * dt_eff - mass_after) / dt_min
            self._step_cns7054(dt_min, parent_elim)
        return state


class EtomidatePK(MammillaryPK):
    """Arden 1986 three-compartment whole-blood model (mcg/mL).

    At age 57: V1 0.090 L/kg, CL 20.3, Q2 25.5, and Q3 18.8 mL/kg/min. V1
    falls 42% from 22 to 80 years and CL about 2 mL/kg/min per decade.
    Peripheral volumes 0.259 and 4.36 L/kg reproduce the reported Vss (4.7
    L/kg) and half-lives (0.93, 12.1, and 324 min). t1/2 ke0 1.6 min.
    Clearance is mostly hepatic (Van Hamme 1978); central volume and clearances
    scale with lean weight, while deep lipophilic V3 scales
    with total weight. Arden gave etomidate before surgery, so its clearances
    apply at awake cardiac output.
    """

    def __init__(self, patient: Patient):
        w, age = patient.weight, patient.age
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        cl_ml_kg_min = max(8.0, 20.3 - 0.2 * (age - 56.7))
        super().__init__(
            v1=_pregnancy_v1(patient, 0.120 * (1.0 - 0.00724 * (age - 22.0)) * lean_w),
            cl1=cl_ml_kg_min / 1000.0 * 70.0 * lean_flow * organ_clearance_scaler(patient, hepatic_fraction=0.9),
            v2=0.259 * lean_w,
            cl2=0.0255 * 70.0 * lean_flow,
            v3=4.36 * w,
            cl3=0.0188 * 70.0 * lean_flow,
            ke0=0.433,
        )


class KetaminePK(MammillaryPK):
    """Kamp 2020 meta-analytical three-compartment model (mcg/mL).

    CL 84, Q2 161, and Q3 79 L/h and V1 25, V2 56, and V3 157 L at 70 kg;
    clearance is hepatic. Central volume and clearances scale with lean weight,
    while lipophilic V3 scales with total weight. AnaSim sets
    ke0 for loss of consciousness within about a minute. The cardiac-output site
    uses Kamp 2021's S-ketamine equilibration half-time of 2.28 min; its transfer
    to total racemic ketamine concentrations is an assumption. The separate HR
    half-time of 0.7 min is calibrated to peak HR within the first 3 min
    (Bovill and Dundee 1972). Most
    source studies were in awake volunteers, so its clearances apply at awake
    cardiac output.
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        tbw_size = patient.weight / 70.0
        cl1 = 84.0 / 60.0 * lean_size**0.75 * organ_clearance_scaler(patient, hepatic_fraction=0.9)
        super().__init__(
            v1=_pregnancy_v1(patient, 25.0 * lean_size),
            cl1=cl1,
            v2=56.0 * lean_size,
            cl2=161.0 / 60.0 * lean_size**0.75,
            v3=157.0 * tbw_size,
            cl3=79.0 / 60.0 * lean_size**0.75,
            ke0=0.5,
            additional_effect_sites=(("ce_cv", math.log(2.0) / 2.28), ("ce_hr", math.log(2.0) / 0.7)),
        )


class DexmedetomidinePK(MammillaryPK):
    """Hannivoort 2015 arterial three-compartment model (ng/mL) with Morse 2020 obesity scaling.

    At 70 kg: V1 1.78, V2 30.3, V3 52.0 L; CL 0.686, Q2 2.98, Q3 0.602 L/min.
    Non-obese adults (BMI <= 27) follow Hannivoort's allometric total-weight
    equations verbatim; above BMI 27 clearances scale with lean weight
    (F_fat,CL = 0) and volumes add adipose fraction F_fat,V = 0.293 (Morse 2020).
    Clearance is ~95% hepatic with extraction ratio ~0.6-0.7 (cl1_co_exponent
    0.65 matches Dutta 2000's 12% CL drop at 19% CO fall), preserved in renal
    failure (De Wolf 2001), and reduced to ~53% in severe hepatic impairment
    (Weerink 2017). Primary ce tracks BIS (Colin 2017a ke0 0.120 min^-1, t_peak
    98 s); auxiliary sites track clinical sedation/MOAA/S (ce_response, 0.0428;
    Colin 2017a), rapid chronotropy/vagal tone (ce_hr, 0.396; Colin 2017b), and
    calibrated sites for central alpha-2A sympatholysis (ce_cv, 0.032) and
    peripheral alpha-2B vasoconstriction (ce_vasc, 0.22; mechanism/time course:
    Bloor 1992; Talke 2003).
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        vol_w = lean_w + 0.293 * max(0.0, patient.weight - lean_w)
        lean_size = lean_w / 70.0
        vol_size = vol_w / 70.0
        vd_hep = hepatic_vd_multiplier(patient, 1.25)
        cl1 = (
            0.686
            * lean_size**0.75
            * organ_clearance_scaler(patient, hepatic_fraction=0.95, renal_fraction=0.0)
        )
        super().__init__(
            v1=_pregnancy_v1(patient, 1.78 * vol_size),
            cl1=cl1,
            v2=30.3 * vol_size * vd_hep,
            cl2=2.98 * lean_size**0.75,
            v3=52.0 * vol_size * vd_hep,
            cl3=0.602 * lean_size**0.75,
            ke0=0.120,
            cl1_co_exponent=0.65,
            renal_fraction=0.0,
            additional_effect_sites=(
                ("ce_response", 0.0428),
                ("ce_cv", 0.032),
                ("ce_hr", 0.396),
                ("ce_vasc", 0.22),
            ),
        )


# Emergency and antiarrhythmic agents ------------------------------------------

class DantrolenePK(MammillaryPK):
    """Two-compartment model from the Ryanodex label (DailyMed 2024; mcg/mL).

    At 70 kg, CL is 2.5 L/h and total volume is 36.4 L; V1 gives the label's
    9 mcg/mL peak after 2.5 mg/kg. Q and the 45 s effect-site half-time are
    assumed.
    """

    def __init__(self, patient: Patient):
        size = patient.weight / 70.0
        super().__init__(
            v1=_pregnancy_v1(patient, 19.45 * size), v2=16.95 * size,
            cl1=2.5 / 60.0 * size**0.75 * organ_clearance_scaler(patient, hepatic_fraction=1.0),
            cl2=0.4 * size**0.75, ke0=math.log(2.0) / 0.75,
            cl1_co_exponent=0.2,
        )


class AmiodaronePK(MammillaryPK):
    """Korth-Bradley 1996 two-compartment IV model (245 VT/VF patients), mcg/mL.

    CL 0.22 and Q 0.71 L/h/kg and V1 0.30 L/kg scale with lean weight,
    while lipophilic V2 (10 L/kg) scales with total weight. Calibrated effect
    half-times are 15 s for solvent-mediated bolus vasodilation and 18 min for
    sinus slowing (reproducing the time courses in Munoz 1988), plus 2.5 min
    for contractility and antiarrhythmic action.
    """

    def __init__(self, patient: Patient):
        w = patient.weight
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        super().__init__(
            v1=_pregnancy_v1(patient, 0.30 * lean_w), v2=10.0 * w,
            cl1=0.22 * 70.0 / 60.0 * lean_flow * organ_clearance_scaler(patient, hepatic_fraction=1.0),
            cl2=0.71 * 70.0 / 60.0 * lean_flow, ke0=math.log(2.0) / 2.5,
            additional_effect_sites=(("ce_cv", math.log(2.0) / 0.25), ("ce_hr", math.log(2.0) / 18.0)),
            cl1_co_exponent=0.2,
        )


# Local anesthetics ------------------------------------------------------------

class _EpiduralAbsorptionPK(MammillaryPK):
    """Mammillary local anesthetic PK with dual fast/slow extravascular epidural depots.

    Parallel biphasic epidural absorption follows Burm 1987, Emanuelsson 1997,
    and Olofsen 2008. Absorption requires systemic perfusion (`circulation`) so
    zero-flow arrest halts extravascular wash-in while conserving total drug mass.
    """

    _EPI_F_FAST: float = 0.30
    _EPI_F_SLOW: float = 0.65
    _EPI_T_HALF_FAST_MIN: float = 8.0
    _EPI_T_HALF_SLOW_MIN: float = 240.0
    _EPI_VASOCONSTRICTOR_SCALE: float = 0.65

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._epi_fast_mg = 0.0
        self._epi_fast_epi_mg = 0.0  # Fast-pool fraction co-administered with epinephrine
        self._epi_slow_mg = 0.0

    @property
    def epidural_depot_mg(self) -> float:
        """Unabsorbed epidural local anesthetic mass remaining in mg."""
        return self._epi_fast_mg + self._epi_fast_epi_mg + self._epi_slow_mg

    def add_epidural_dose(self, dose_mg: float, *, with_epinephrine: bool = False) -> None:
        """Deposit an extravascular epidural dose (mg) into the biphasic absorption pools."""
        if not math.isfinite(dose_mg) or dose_mg <= 0.0:
            return
        fast = dose_mg * self._EPI_F_FAST
        slow = dose_mg * self._EPI_F_SLOW
        if with_epinephrine:
            self._epi_fast_epi_mg += fast
        else:
            self._epi_fast_mg += fast
        self._epi_slow_mg += slow

    def has_mass(self) -> bool:
        return (
            super().has_mass()
            or self._epi_fast_mg > 1e-12
            or self._epi_fast_epi_mg > 1e-12
            or self._epi_slow_mg > 1e-12
        )

    def clear_epidural_depot(self) -> None:
        """Clear unabsorbed epidural local anesthetic pools without disturbing plasma drug."""
        self._epi_fast_mg = 0.0
        self._epi_fast_epi_mg = 0.0
        self._epi_slow_mg = 0.0

    def reset(self) -> None:
        super().reset()
        self.clear_epidural_depot()

    def step(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return self.state
        if input_rate_per_sec < 0.0:
            input_rate_per_sec = 0.0
        absorbed_rate = 0.0
        dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
        if self.circulation > 0.0 and (
            self._epi_fast_mg > 0.0 or self._epi_fast_epi_mg > 0.0 or self._epi_slow_mg > 0.0
        ):
            dt_eff_min = (dt_eff / 60.0) * self.circulation
            k_fast = math.log(2.0) / self._EPI_T_HALF_FAST_MIN
            k_slow = math.log(2.0) / self._EPI_T_HALF_SLOW_MIN
            absorbed_mg = 0.0
            for attr, rate in (
                ("_epi_fast_mg", k_fast),
                ("_epi_fast_epi_mg", k_fast * self._EPI_VASOCONSTRICTOR_SCALE),
                ("_epi_slow_mg", k_slow),
            ):
                rem = getattr(self, attr)
                if rem > 0.0:
                    dm = rem * -math.expm1(-rate * dt_eff_min)
                    rem = max(0.0, rem - dm)
                    setattr(self, attr, 0.0 if rem < 1e-12 else rem)
                    absorbed_mg += dm
            absorbed_rate = absorbed_mg / dt_eff
        return super().step(dt_eff, input_rate_per_sec + absorbed_rate)

    def simulate_decay(self, target_fraction: float = 0.5, max_seconds: int = 3600) -> float:
        """Return minutes for Ce to fall to `target_fraction`, accounting for epidural depot absorption."""
        if self.epidural_depot_mg <= 1e-12:
            return super().simulate_decay(target_fraction=target_fraction, max_seconds=max_seconds)
        return self._simulate_decay_stepping(target_fraction, max_seconds)


class LidocainePK(_EpiduralAbsorptionPK):
    """Foong 2025 three-compartment model from surgical patients (mcg/mL).

    CL 45.9, Q2 142, and Q3 5.81 L/h and V1 25.2, V2 44.4, and V3 29.3 L for
    70 kg total and 56.1 kg fat-free mass (Table IV). Fat-free mass scales V1
    and the clearances, and total mass scales V2 and V3. Clearance is hepatic
    and was measured during surgery. Flow scaling lowers clearance and slows
    distribution in heart failure (Stenson 1971; Thomson 1973); peripheral
    volumes remain fixed as a model approximation. Renal impairment leaves
    parent-drug disposition unchanged (Thomson 1973). Cirrhosis expands
    steady-state volume by ~75% and lowers plasma clearance (Thomson 1973).
    Awake clearance and post-distribution concentrations match Rowland 1971
    and Tucker and Boas 1971, and V1 includes first-pass lung uptake. Foong's
    fluid effect on V2, postoperative clearance change, and metabolites are
    omitted. AnaSim sets ke0 so the analgesic site peaks 3 min after a bolus,
    the best time to give it before intubation (Tam 1987). Biphasic epidural
    absorption parameters follow Burm 1987 (F1 0.38, t1/2 9.3 min; F2 0.58,
    t1/2 82 min).
    """

    _EPI_F_FAST = 0.38
    _EPI_F_SLOW = 0.58
    _EPI_T_HALF_FAST_MIN = 9.3
    _EPI_T_HALF_SLOW_MIN = 82.0
    _EPI_VASOCONSTRICTOR_SCALE = 0.60

    def __init__(self, patient: Patient):
        size = patient.weight / 70.0
        lean_size = janmahasatian_ffm(patient.weight, patient.height, patient.sex == "male") / 56.1
        flow = lean_size**0.75 / ANESTHETIZED_OUTPUT
        peripheral_vd = hepatic_vd_multiplier(patient, 1.95)
        super().__init__(
            v1=_pregnancy_v1(patient, 25.2 * lean_size * hepatic_vd_multiplier(patient, 1.16)),
            cl1=45.9 / 60.0 * flow * organ_clearance_scaler(patient, hepatic_fraction=0.9),
            v2=44.4 * size * peripheral_vd,
            cl2=142.0 / 60.0 * flow,
            v3=29.3 * size * peripheral_vd,
            cl3=5.81 / 60.0 * flow,
            ke0=0.6,
            # Cardiac and CNS sites with calibrated 30 s half-times.
            additional_effect_sites=(("ce_cv", math.log(2.0) / 0.5), ("ce_neuro", math.log(2.0) / 0.5)),
        )


def _olofsen_la_params(patient: Patient, k31: float) -> _CompartmentParams:
    """Olofsen 2008 arterial levobupivacaine/ropivacaine parameters (applied to bupivacaine and ropivacaine) with cirrhosis Vd scaling."""
    size = patient.weight / 70.0
    lean_size = janmahasatian_ffm(patient.weight, patient.height, patient.sex == "male") / 56.1
    age_ratio = clamp(patient.age, 20.0, 85.0) / 50.0
    v1_age = age_ratio ** -0.193
    k12_age = age_ratio ** 0.579
    v1_ref = 6.85 * lean_size * v1_age
    # Jokinen 2007 (n=13 ESLD vs n=8 healthy): central Vc unchanged, peripheral Vt +55%, Vdss +59%
    # (extended from ropivacaine to structurally homologous bupivacaine per Jokinen 2007 Discussion).
    peripheral_vd = hepatic_vd_multiplier(patient, 1.55)
    lean_flow = lean_size ** 0.75
    return {
        "v1": _pregnancy_v1(patient, v1_ref),
        "cl1": 0.358 * v1_age * lean_flow * organ_clearance_scaler(patient, hepatic_fraction=0.90),
        "v2": (6.85 * 0.152 / 0.0884) * v1_age * k12_age * lean_size * peripheral_vd,
        "cl2": 6.85 * 0.152 * v1_age * k12_age * lean_flow,
        "v3": (6.85 * 0.0519 / k31) * v1_age * size * peripheral_vd,
        "cl3": 6.85 * 0.0519 * v1_age * lean_flow,
    }


class BupivacainePK(_EpiduralAbsorptionPK):
    """Olofsen 2008 arterial three-compartment bupivacaine PK (mcg/mL, input mg).

    Anchored to the Olofsen 2008 arterial levobupivacaine/ropivacaine joint model
    at age 50 (V1 6.85 L, CL 0.358 L/min, V2 11.8 L, Q2 1.04 L/min, V3 48.6 L,
    Q3 0.356 L/min, Vdss 67.2 L, age exponents -0.193 on V1 and +0.579 on k12),
    consistent with racemic bupivacaine disposition in Burm 1987 and Burm 1994
    (Vdss 68-70 L, CL 0.36-0.52 L/min) and volunteer arterial peaks in Knudsen 1997.
    Intermediate hepatic extraction scales with hepatic function and cardiac output
    (cl1_co_exponent 0.45). Biphasic epidural absorption follows Burm 1987
    (F1 0.28, t1/2 7.0 min; F2 0.66, t1/2 362 min).
    """

    _EPI_F_FAST = 0.28
    _EPI_F_SLOW = 0.66
    _EPI_T_HALF_FAST_MIN = 7.0
    _EPI_T_HALF_SLOW_MIN = 362.0
    _EPI_VASOCONSTRICTOR_SCALE = 0.68

    def __init__(self, patient: Patient):
        super().__init__(
            **_olofsen_la_params(patient, 0.00732),
            ke0=math.log(2.0) / 0.5,
            cl1_co_exponent=0.45,
            additional_effect_sites=(("ce_cv", math.log(2.0) / 0.5), ("ce_neuro", math.log(2.0) / 0.5)),
        )


class RopivacainePK(_EpiduralAbsorptionPK):
    """Olofsen 2008 arterial three-compartment ropivacaine PK (mcg/mL, input mg).

    Uses the Olofsen 2008 arterial joint model at age 50 (V1 6.85 L, CL 0.358 L/min,
    V2 11.8 L, Q2 1.04 L/min, V3 26.0 L, Q3 0.356 L/min, Vdss 44.6 L), matching
    Lee 1989 (Vss 42 L) and Emanuelsson 1997 (arterial CL 0.338 L/min, Vss 36 L)
    and Knudsen 1997 arterial concentrations. Biphasic epidural absorption is
    calibrated between Emanuelsson 1997 (f1 0.52, t1/2 14 min; f2 0.48, t1/2 252 min)
    and Olofsen 2008 (t1/2,a1 9.7 min, t1/2,a2 237 min).
    """

    _EPI_F_FAST = 0.44
    _EPI_F_SLOW = 0.50
    _EPI_T_HALF_FAST_MIN = 12.0
    _EPI_T_HALF_SLOW_MIN = 240.0
    _EPI_VASOCONSTRICTOR_SCALE = 0.72

    def __init__(self, patient: Patient):
        super().__init__(
            **_olofsen_la_params(patient, 0.0137),
            ke0=math.log(2.0) / 0.5,
            cl1_co_exponent=0.45,
            additional_effect_sites=(("ce_cv", math.log(2.0) / 0.5), ("ce_neuro", math.log(2.0) / 0.5)),
        )


# Reversal agents and crisis adjuncts ------------------------------------------

class NaloxonePK(MammillaryPK):
    """Yassen 2007b arterial two-compartment naloxone PK (ng/mL, input mcg).

    From 44 healthy volunteers (Table III): V1 12.1 L, V2 102 L (Vdss 114.1 L),
    CL 3.45 L/min, Q2 4.74 L/min (elimination t1/2 ~33 min), and biophase ke0
    0.106 min^-1 (t1/2,ke0 6.5 min). Rapid brain entry and short plasma half-life
    match Ngai 1976 and Dowling 2008, producing fast opioid reversal with risk
    of renarcotization after long-acting agonists. Clearance is predominantly
    hepatic glucuronidation and high-extraction flow-dependent.
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        super().__init__(
            v1=_pregnancy_v1(patient, 12.1 * lean_size),
            v2=102.0 * lean_size,
            cl1=3.45 * (lean_size ** 0.75) * organ_clearance_scaler(patient, hepatic_fraction=0.95),
            cl2=4.74 * (lean_size ** 0.75),
            ke0=0.106,
            cl1_co_exponent=0.7,
        )


class FlumazenilPK(MammillaryPK):
    """Two-compartment IV flumazenil PK grounded in Roncari 1986 and Klotz and Kanto 1988 (ng/mL, input mcg).

    Matches Roncari 1986 pooled IV estimates in healthy men (CLp 15.5 mL/min/kg =
    1.085 L/min at 70 kg, Vss 1.06 L/kg = 74 L, t1/2,z 53 min, <0.1% unchanged
    renal excretion) with rapid central equilibration (ke0 1.4 min^-1, t1/2 ~30 s)
    reproducing the 30-48 s clinical arousal and 1-2 h duration of 2.5 mg IV
    reported in Klotz and Kanto 1988.
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        super().__init__(
            v1=_pregnancy_v1(patient, 22.0 * lean_size),
            v2=52.0 * lean_size,
            cl1=1.085 * (lean_size ** 0.75) * organ_clearance_scaler(patient, hepatic_fraction=0.98),
            cl2=2.0 * (lean_size ** 0.75),
            ke0=1.4,
            cl1_co_exponent=0.7,
        )


class MethyleneBluePK(MammillaryPK):
    """Calibrated two-compartment IV methylene blue PK (mcg/mL, input mg).

    Calibrated to Guay 2009 (1-2 mg/kg IV reducing methemoglobin over 1-2 h),
    Peter 2000 (whole-blood multi-hour terminal elimination t1/2 ~5.25 h), and
    Kirov 2001 (1 h plasma 1.18 ± 0.68 mcg/mL, mean ± SD, after 2 mg/kg IV). Effect-site
    equilibration (ke0 = 0.06 /min, t1/2 ~11.5 min) reflects tissue guanylate-
    cyclase/CNS uptake across 15-60 min (Leyh 2003; Licker 2008).
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        clearance_scale, renal_fraction = renal_capacity_scaling(
            patient, 0.35, hepatic_fraction=0.65,
        )
        super().__init__(
            v1=_pregnancy_v1(patient, 18.0 * lean_size),
            v2=90.0 * lean_size,
            cl1=0.35 * (lean_size ** 0.75) * clearance_scale,
            cl2=1.1 * (lean_size ** 0.75),
            ke0=0.06,
            renal_fraction=renal_fraction,
            cl1_co_exponent=0.4,
        )


class TranexamicAcidPK(MammillaryPK):
    """Two-compartment IV tranexamic acid PK (mg/L, input mg).

    Anchored to Dowd 2002 Table 4 (80 kg adult V1 = 10.3 L, V2 = 8.5 L,
    CL1 = 0.15 L/min, CL2 = 0.18 L/min; abstract misprints L/min as l/s) with
    allometric exponents from Grassin-Delyle 2013 (volumes scale linearly,
    clearances with size^0.75; published with total bodyweight, applied to lean
    bodyweight here to avoid obesity inflation for this hydrophilic, ~95% renally
    cleared antifibrinolytic).
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        v1_base = 9.0 * lean_size
        v1 = _pregnancy_v1(patient, v1_base)
        v2 = v1_base * (0.018 / 0.021)
        clearance_scale, renal_fraction = renal_capacity_scaling(
            patient, 0.95, hepatic_fraction=0.05,
        )
        super().__init__(
            v1=v1,
            v2=v2,
            cl1=0.126 * (lean_size ** 0.75) * clearance_scale,
            cl2=0.162 * (lean_size ** 0.75),
            ke0=0.50,
            renal_fraction=renal_fraction,
            cl1_co_exponent=0.2,
        )


# Rocuronium -------------------------------------------------------------------

def rocuronium_adjusted_weight(patient: Patient) -> float:
    """Adjusted dosing/distribution weight (kg) for rocuronium in obesity (Meyhoff 2009)."""
    pbw = patient.predicted_body_weight()
    threshold = max(pbw, 28.0 * (patient.height / 100.0) ** 2)
    return threshold + 0.30 * (patient.weight - threshold) if patient.weight > threshold else patient.weight


class RocuroniumPK(MammillaryPK):
    """Kleijn 2011 two-compartment population PK (446 subjects, 1-91 years).

    Clearance falls 0.68% per year of age from 43, V1 falls with creatinine
    clearance, and V2 rises with age. Of six rocuronium models, this one and
    Magorian's predicted measured concentrations within accepted limits
    (Sasakawa 2016); clearance at 65-88 years was 25% lower (Varrique 2016).
    Clearance is mainly hepatic uptake and biliary excretion: 12-22% of 0.6
    mg/kg appears unchanged in urine, renal failure changes clearance little,
    and cirrhosis enlarges the volumes 30-40% (Khuenl-Brady and Sparr 1996). Obesity
    scaling follows ideal/adjusted body weight (Meyhoff 2009). The effect site
    is Kleijn's, without sevoflurane.
    """

    RENAL_FRACTION = 0.2

    def __init__(self, patient: Patient):
        size = rocuronium_adjusted_weight(patient) / 70.0
        age = patient.age
        crcl = patient.creatinine_clearance()
        params = {
            "v1": _pregnancy_v1(patient, 4.73 * size * math.exp(-0.00143 * (crcl - 119.0))),
            "cl1": 0.269 * size**0.75 * (1.0 - 0.00678 * (age - 43.0)),
            "v2": 6.76 * size * math.exp(0.00613 * (age - 43.0)),
            "cl2": 0.279 * size**0.75,
        }
        # Cirrhosis enlarges distribution volumes (Khuenl-Brady and Sparr 1996;
        # Magorian 1995) and prolongs elimination and recovery with lower clearance
        # (~28% in van Miert 1997); V1/V2 multipliers and hepatic scaling are calibrated.
        params["v1"] *= hepatic_vd_multiplier(patient, severe_multiplier=1.18)
        params["v2"] *= hepatic_vd_multiplier(patient, severe_multiplier=1.35)
        clearance_scale, renal_fraction = renal_capacity_scaling(
            patient, self.RENAL_FRACTION, hepatic_fraction=0.7
        )
        params["cl1"] *= clearance_scale
        # Kleijn's patients were anesthetized, so his parameters already reflect
        # anesthetic cardiac output.
        self._last_roc_temp = 37.0
        self._last_roc_temp_met = 1.0
        super().__init__(
            ke0=0.134 * size**-0.25, renal_fraction=renal_fraction, **_NO_CO_COVARIATE, **params,
        )

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        # Extrapolated from vecuronium in Caldwell 2000: clearance falls 11.3%/°C
        # during hypothermia (Q10 ~3.0), steeper than general hepatic Q10 = 2.0.
        if temp_c != self._last_roc_temp:
            if math.isfinite(temp_c):
                clamped_t = 18.0 if temp_c < 18.0 else (38.5 if temp_c > 38.5 else temp_c)
                self._last_roc_temp_met = 3.0 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
                self._last_roc_temp = temp_c
                nmba_temp_met = self._last_roc_temp_met
            else:
                nmba_temp_met = 1.0
        else:
            nmba_temp_met = self._last_roc_temp_met
        super()._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=nmba_temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )


# Vasoactive drugs -------------------------------------------------------------

class NorepinephrinePK(MammillaryPK):
    """Li 2024 arterial PK with secretion and propofol-dependent clearance.

    The clinical effect-site rate (0.72 min^-1) reflects peripheral transit and
    pressor onset across Joachim 2024 (median 74 s, IQR 53-94 s) and Kindermans
    2023 (median 52 s, IQR 47-55 s).
    """

    # Li 2024: clearance multiplier exp(theta * Cp / 100), about 12% lower at 3.5 µg/mL.
    PROPOFOL_CL_THETA = -3.57

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        age = patient.age
        self.endogenous_ug_min = 0.4977 * lean_size**0.75
        super().__init__(
            v1=_pregnancy_v1(patient, 2.4 * lean_size),
            # Li 2024 Eq. 2: the age covariate is centered on 35 years.
            cl1=2.1 * math.exp(-0.344 / 100 * (age - 35)) * lean_size**0.75,
            v2=3.6 * lean_size,
            cl2=0.6 * lean_size**0.75,
            ke0=0.72,
            basal_input_rate=self.endogenous_ug_min / 60.0,
            **_NO_CO_COVARIATE,
        )
        self._last_propofol_cp = 0.0
        self._last_propofol_scale = 1.0
        self.equilibrate_endogenous()

    @staticmethod
    def resting_concentration(age: float) -> float:
        """Resting endogenous arterial concentration (ng/mL) before drug covariates."""
        return 0.4977 / (2.1 * math.exp(-0.344 / 100 * (age - 35)))

    def equilibrate_endogenous(self) -> None:
        """Seed secretion without an exogenous infusion at the current clearance."""
        endogenous_conc = self.endogenous_ug_min / (self.cl1_base * self.cl1_scale)
        self.set_state_vector([endogenous_conc] * len(self.state_fields))

    def reset(self) -> None:
        super().reset()
        self._last_propofol_cp = 0.0
        self._last_propofol_scale = 1.0
        self.basal_input_rate = self.endogenous_ug_min / 60.0
        self.equilibrate_endogenous()

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        super()._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )
        # Keep resting endogenous NE invariant to hypothermic/hemodynamic clearance
        # scaling while preserving Li 2024 propofol clearance attenuation (cl1_scale).
        cl_ratio = self._cl1 / self.cl1_base if self.cl1_base > 0.0 else 1.0
        self.basal_input_rate = (self.endogenous_ug_min / 60.0) * cl_ratio

    def update_propofol(self, propofol_conc_ug_ml: float) -> None:
        """Set the clearance covariate, capping bolus peaks at 8 µg/mL."""
        if math.isnan(propofol_conc_ug_ml):
            return
        cp = clamp_finite(propofol_conc_ug_ml, 0.0, 8.0, 0.0)
        if cp == self._last_propofol_cp:
            self.cl1_scale = self._last_propofol_scale
            return
        self._last_propofol_cp = cp
        scale = 1.0 if cp == 0.0 else math.exp(self.PROPOFOL_CL_THETA * cp / 100.0)
        self._last_propofol_scale = scale
        self.cl1_scale = scale


class EpinephrinePK(MammillaryPK):
    """Exogenous epinephrine, in ng/mL above the patient's endogenous baseline.

    Young-adult arterial clearance is calibrated between Esler 1995 and
    Ensinger 1992a, and its decline with age is from Esler 1995. Mixing volume
    and effect-site timing are calibrated against adult infusion and bolus data.
    """

    AGE_CL_SLOPE = -0.0053  # Esler 1995: 2.24 vs 2.80 L/min from 20-30 to 60-75 yr.

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        # Esler: 2.80 L/min (~40 mL/kg/min at 70 kg); Ensinger 1992a Table 2: 51 mL/kg/min.
        # Keep linear per-kg scaling up to 70 kg (matching Takahashi 2002a) and
        # allometric lean scaling above 70 kg to prevent supraphysiologic obesity CL.
        cl_mass = lean_w if lean_w <= 70.0 else 70.0 * (lean_w / 70.0) ** 0.75
        cl1 = 0.046 * cl_mass * math.exp(self.AGE_CL_SLOPE * (patient.age - 25.0))
        super().__init__(
            v1=_pregnancy_v1(patient, 0.021055536419796666 * lean_w), cl1=cl1, ke0=2.2, **_NO_CO_COVARIATE,
        )


class PhenylephrinePK(MammillaryPK):
    """Three-compartment arterial-mixing IV phenylephrine PK (ng/mL, input mcg).

    Calibrated to Hengstmann and Goronzy 1982 (842 mcg IV over 15 min, mean ± SD:
    CL 2.10 ± 0.81 L/min, Vdss 340 ± 174 L, t1/2_beta 157 ± 40 min) and Martinsson
    1986 (0.5-4.0 mcg/kg/min graded 6-min infusions: 4.0-62.7 ng/mL HCl-eq),
    with V1 4.8 L at 70 kg (Vdss 300 L, CL 2.10 L/min) and vascular equilibration
    (ke0 1.05 min^-1) so bolus arterial peaks occur near 60-80 s and retain ~35%
    at 3 min (Sjøen 2026) while staying above routine steady infusions.
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        lean_flow = lean_size**0.75
        super().__init__(
            v1=_pregnancy_v1(patient, 4.8 * lean_size),
            cl1=2.10 * lean_flow,
            v2=25.0 * lean_size,
            cl2=3.30 * lean_flow,
            v3=270.0 * lean_size,
            cl3=2.40 * lean_flow,
            ke0=1.05,
        )


class VasopressinPK(MammillaryPK):
    """DailyMed 2025 vasopressin label: Vd 0.14 L/kg, CL 9-25 mL/min/kg (midpoint 17)."""

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        super().__init__(
            v1=_pregnancy_v1(patient, 0.14 * lean_w), cl1=0.017 * 70.0 * lean_flow, ke0=0.25, cl1_co_exponent=0.5,
        )


class DobutaminePK(MammillaryPK):
    """Kates and Leier 1978: CL 2.35 L/min/m², Vd 0.20 L/kg, t1/2 about 2 min."""

    def __init__(self, patient: Patient):
        super().__init__(
            v1=_pregnancy_v1(patient, 0.20 * _lean_weight_kg(patient)),
            cl1=2.35 * patient.bsa,
            ke0=0.7,
            cl1_co_exponent=0.3,
        )


class MilrinonePK(MammillaryPK):
    """Calibrated two-compartment IV milrinone PK (ng/mL) matching DailyMed 2026
    Vdss (0.45 L/kg) and CL (0.13 L/kg/h) and Baim 1983 bolus levels (mean ± SEM:
    392 ± 23 ng/mL at 5 min, 180 ± 19 ng/mL at 30 min; reported t1/2 136 min).
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        clearance_scale, renal_fraction = renal_capacity_scaling(patient, 0.9)
        super().__init__(
            v1=_pregnancy_v1(patient, 0.155 * lean_w),
            cl1=0.13 * 70.0 / 60.0 * lean_flow * clearance_scale,
            v2=0.295 * lean_w,
            cl2=0.28 * lean_flow,
            ke0=0.25,
            renal_fraction=renal_fraction,
        )


class NitroglycerinPK(MammillaryPK):
    """Two-compartment arterial IV nitroglycerin PK (ng/mL, input mcg).

    Extrahepatic vascular denitration produces high arterial clearance (6.2 L/min
    at 21 mcg/min in Armstrong 1983; 12.0 L/min in Armstrong 1982a; short parent
    half-life 1.4-2.8 min in McNiff 1981 and Noonan 1985), while the peripheral
    compartment (model t1/2_beta ~12 min) captures the slower active dinitrate
    hemodynamic offset (Armstrong 1982a, 1983). Calibrated ke0 (0.80 min^-1)
    gives ~1.5 min bolus peak and 2-5 min infusion onset. Hypothermia slows
    clearance through MammillaryPK temperature scaling.
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_size = lean_w / 70.0
        lean_flow = lean_size ** 0.75
        super().__init__(
            v1=_pregnancy_v1(patient, 15.0 * lean_size),
            cl1=7.0 * lean_flow * organ_clearance_scaler(patient, hepatic_fraction=0.05),
            v2=22.0 * lean_size,
            cl2=1.6 * lean_flow,
            ke0=0.80,
            intravascular_clearance=True,
            **_NO_CO_COVARIATE,
        )


class NicardipinePK(MammillaryPK):
    """Three-compartment IV nicardipine PK (ng/mL, input mcg).

    Anchored to Cook 1990 (t1/2_alpha 2.7 min, t1/2_beta 45 min, t1/2_gamma
    14.4 h, CL ~0.49-0.58 L/min, Varea 8.4 L/kg, Css ~30-35 ng/mL per mg/h)
    and Cheung 1999 anesthetized bolus kinetics (peak MAP drop at 56-101 s,
    50% recovery in 3-7 min). Predominantly hepatic CYP3A4 elimination slows
    markedly in cirrhosis (Razak 1990); uremia also modestly reduces hepatic
    clearance (Ahmed 1991), approximated here with a 10% renal-function
    clearance share. Lipophilic deep volume V3 (scaling with total weight;
    model t1/2_gamma ~13.7 h at 70 kg / ~14.4 h at 84.5 kg) reproduces
    multi-hour infusion offset (Wallin 1989; Bernard 1992; Cook 1990).
    """

    def __init__(self, patient: Patient):
        w = patient.weight
        lean_w = _lean_weight_kg(patient)
        lean_size = lean_w / 70.0
        lean_flow = lean_size ** 0.75
        clearance_scale, renal_fraction = renal_capacity_scaling(
            patient, 0.10, hepatic_fraction=0.90,
        )
        super().__init__(
            v1=_pregnancy_v1(patient, 8.5 * lean_size),
            cl1=0.52 * lean_flow * clearance_scale,
            v2=45.0 * lean_size,
            cl2=1.60 * lean_flow,
            v3=250.0 * (w / 70.0),
            cl3=0.38 * (w / 70.0) ** 0.75,
            ke0=1.0,
            cl1_co_exponent=0.50,
            renal_fraction=renal_fraction,
        )


class ClevidipinePK(MammillaryPK):
    """Three-compartment arterial IV clevidipine PK (ng/mL, input mcg).

    Anchored to Bailey 2002 Table 6 (post-CABG ICU arterial blood, n=61:
    CL 4.3 L/min, V1 6.08 L, V2 8.91 L, V3 17.4 L, Q2 1.62 L/min, Q3 0.678 L/min;
    t1/2 alpha 0.61, beta 5.21, gamma 21.0 min; CSHT < 2 min) and Ericsson 2000
    Table 1 (healthy arterial CL 0.069 L/kg/min, CSHT < 1 min). Blood and tissue
    esterase hydrolysis is independent of renal and hepatic function (Ericsson 1999a, 2000)
    and hemodilution, but slows steeply with hypothermia (Ericsson 1999a whole-blood
    t1/2: 5.8 min at 37.0 °C, 10.7 min at 30.5 °C, 40.1 min at 18.0 °C;
    k(T) = k37 * exp(-0.102 * (37 - T))) and hypothermic CPB (Vuylsteke 2000:
    CL -48% at 30.8 °C, 0% CPB circuit extraction). Vascular effect-site ke0
    (0.90 min^-1, t1/2 0.77 min) matches 2-3 min onset and 5-10 min offset
    (Ericsson 1999b, 2000).
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        lean_flow = lean_size ** 0.75
        self._last_clev_temp = 37.0
        self._last_clev_temp_met = 1.0
        super().__init__(
            v1=_pregnancy_v1(patient, 5.5 * lean_size),
            cl1=4.50 * lean_flow,
            v2=8.0 * lean_size,
            cl2=1.45 * lean_flow,
            v3=15.5 * lean_size,
            cl3=0.61 * lean_flow,
            ke0=0.90,
            cl1_co_exponent=0.20,
            distribution_co_exponent=0.35,
            renal_fraction=0.0,
            intravascular_clearance=True,
        )

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        # Ericsson 1999a Table 1: whole-blood esterase hydrolysis follows
        # k(T) = k37 * exp(0.102 * (T - 37)) (Q10 ~2.77) down to 18 °C.
        if temp_c != self._last_clev_temp:
            if math.isfinite(temp_c):
                clamped_t = 18.0 if temp_c < 18.0 else (38.5 if temp_c > 38.5 else temp_c)
                self._last_clev_temp_met = math.exp(0.102 * (clamped_t - 37.0)) if clamped_t != 37.0 else 1.0
                self._last_clev_temp = temp_c
                clev_temp_met = self._last_clev_temp_met
            else:
                clev_temp_met = 1.0
        else:
            clev_temp_met = self._last_clev_temp_met
        super()._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=clev_temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )


class FurosemidePK(MammillaryPK):
    """Two-compartment IV furosemide PK (mcg/mL, input mg) with urinary excretion tracking.

    Anchored to Hammarlund 1984, Andreasen 1983, Beermann 1977, Kerremans 1983,
    Mühlberg 1986, and Van Wart 2014 (Vdss ~9.2 L, CL ~0.162 L/min at age 40 /
    70 kg lean with 70% active proximal tubular secretion scaling linearly with
    patient.creatinine_clearance() and 30% age-invariant nonrenal clearance;
    model t1/2_beta ~57-60 min in young/middle-aged adults, ~70-89 min in
    elderly or moderate CKD, and ~2.2 h at minimum renal_function 0.05). Primary
    ``ce`` tracks luminal transit equilibration (ke0 0.22 min^-1, peaking near
    9 min) so ``urinary_excretion_rate_mcg_min`` drives loop diuresis directly,
    while ``ce_cv`` (ke0 0.35 min^-1, peaking near 6 min) drives early extrarenal
    prostaglandin venodilation (Dikshit 1973; Pickkers 1997).
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_size = lean_w / 70.0
        lean_flow = lean_size ** 0.75
        # Active proximal tubular secretion scales linearly with creatinine clearance
        # (normalized to 40-yr healthy adult reference 183 - 1.34*40 = 129.4 mL/min),
        # while nonrenal clearance stays flat with age (Andreasen 1983; Van Wart 2014).
        crcl_scale = patient.creatinine_clearance() / 129.4
        cl_renal = 0.1134 * crcl_scale
        cl_nonrenal = 0.0486 * lean_flow * patient.hepatic_function
        cl1_total = max(1e-6, cl_renal + cl_nonrenal)
        renal_fraction = cl_renal / cl1_total
        self._renal_perfusion = 1.0
        super().__init__(
            v1=_pregnancy_v1(patient, 5.6 * lean_size),
            cl1=cl1_total,
            v2=3.6 * lean_size,
            cl2=0.075 * lean_flow,
            ke0=0.22,
            additional_effect_sites=(("ce_cv", 0.35),),
            cl1_co_exponent=0.35,
            renal_fraction=renal_fraction,
        )

    def reset(self) -> None:
        super().reset()
        self._renal_perfusion = 1.0

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        self._renal_perfusion = clamp_finite(renal_perfusion, 0.0, 5.0, 1.0)
        super()._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )

    @property
    def renal_clearance_l_min(self) -> float:
        """Active tubular secretion clearance (L/min) scaled by CKD, perfusion, and circulation."""
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        return (
            self.cl1_base
            * self.renal_fraction
            * self._renal_perfusion
            * self.circulation
            * self.cl1_scale
        )

    @property
    def urinary_excretion_rate_mcg_min(self) -> float:
        """Lagged luminal furosemide delivery rate (mcg/min) driving loop diuresis."""
        if self.state.ce <= 0.0:
            return 0.0
        return self.renal_clearance_l_min * self.state.ce * 1000.0


class AdenosinePK(MammillaryPK):
    """Ultra-rapid IV bolus adenosine PK (mcg/mL, input mg) with circulation-gated cardiac transit.

    Whole-blood erythrocyte nucleoside uptake and deamination clear plasma adenosine
    independently of hepatic/renal function (t1/2 ~1.2 s; Möser 1989; Klabunde 1983).
    A 9-stage circulation-gated transit chain (6 peripheral venous + 3 distal
    cardiac stages) reproduces peripheral IV arrival (~10-11 s peak, ~7 s pause at
    6 mg; Rankin 1989), while central venous injection enters the 3 cardiac stages
    directly for ~5 s peak and ~2.1x effective cardiac potency (McIntosh-Yellin 1993).
    """

    _PERIPH_STAGES = 6
    _CARDIAC_STAGES = 3
    _TRANSIT_STAGES = _PERIPH_STAGES + _CARDIAC_STAGES
    _CENTRAL_ENTRY_STAGE = _PERIPH_STAGES
    _K_PERIPH_PER_SEC = 1.25
    _F_PERIPH_RBC = 0.18
    _K_CARDIAC_PER_SEC = 0.43
    _F_CARDIAC_RBC = 0.17
    _KE0_PER_SEC = 0.85
    _PLUG_GAIN = 2.80
    _CENTRAL_SURVIVAL_GAIN = 1.0
    _K_RBC_BASE_PER_SEC = math.log(2.0) / 1.2

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 70.0
        v1 = _pregnancy_v1(patient, 4.5 * lean_size)
        k10_per_min = self._K_RBC_BASE_PER_SEC * 60.0
        self._transit = [0.0] * self._TRANSIT_STAGES
        self._pre_pause_circ = 0.0
        self.av_block_pause = False
        super().__init__(
            v1=v1,
            cl1=k10_per_min * v1,
            ke0=self._KE0_PER_SEC * 60.0,
            intravascular_clearance=True,
            **_NO_CO_COVARIATE,
        )

    def reset(self) -> None:
        super().reset()
        self._transit = [0.0] * self._TRANSIT_STAGES
        self._pre_pause_circ = 0.0
        self.av_block_pause = False

    def has_mass(self) -> bool:
        s = self.state
        if s.c1 > 1e-12 or s.ce > 1e-12:
            return True
        return any(val > 1e-12 for val in self._transit)

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        old_v1 = self._v1
        super()._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )
        if rescale_c1 and self._v1 > 0.0 and self._v1 != old_v1:
            scale = old_v1 / self._v1
            for idx in range(self._TRANSIT_STAGES):
                self._transit[idx] *= scale

    def give_central_bolus(self, dose_mg: float) -> None:
        """Inject a central-line bolus directly into the distal cardiac transit pool."""
        if not math.isfinite(dose_mg) or dose_mg <= 0.0:
            return
        self._transit[self._CENTRAL_ENTRY_STAGE] += self._CENTRAL_SURVIVAL_GAIN * dose_mg / max(1e-6, self.v1)

    @property
    def total_bolus_concentration(self) -> float:
        """Combined plasma and venous-transit bolus load (mg/L = mcg/mL) across routes."""
        return max(0.0, float(self.state.c1)) + sum(max(0.0, val) for val in self._transit)

    def projected_bolus_concentration(self, dose_mg: float, *, central: bool = False) -> float:
        """Projected combined bolus load after an additional peripheral or central dose."""
        gain = self._CENTRAL_SURVIVAL_GAIN if central else 1.0
        return self.total_bolus_concentration + gain * max(0.0, float(dose_mg)) / max(1e-6, float(self.v1))

    def remove_blood(self, volume_l: float, baseline_blood_volume_l: float) -> None:
        if not self.has_mass():
            return
        keep = self._blood_loss_keep_fraction(volume_l, baseline_blood_volume_l)
        self.state.c1 *= keep
        for idx in range(self._TRANSIT_STAGES):
            self._transit[idx] *= keep

    def step(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        s = self.state
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return s
        if input_rate_per_sec < 0.0:
            input_rate_per_sec = 0.0
        if input_rate_per_sec <= 0.0 and not self.has_mass():
            return s
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
        dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
        v1 = max(1e-6, self.v1)
        k_rbc = self._K_RBC_BASE_PER_SEC * self._temp_met_scale
        circ = clamp01(self.circulation)
        if circ > 0.0:
            self._pre_pause_circ = circ
        # During an explicit adenosine AV-nodal pause (not cardiac arrest), keep the
        # local central wave advancing smoothly at pre-pause flow so the bolus does not
        # chatter across the pause threshold; true zero-flow arrest blocks delivery.
        flow_circ = (
            self._pre_pause_circ
            if (circ == 0.0 and self.av_block_pause and self._pre_pause_circ > 0.0)
            else circ
        )
        k_p = self._K_PERIPH_PER_SEC * flow_circ
        k_c = self._K_CARDIAC_PER_SEC * flow_circ
        loss_p = self._F_PERIPH_RBC * k_rbc + 0.55 * k_rbc * (1.0 - flow_circ)
        loss_c = self._F_CARDIAC_RBC * k_rbc + 0.55 * k_rbc * (1.0 - flow_circ)
        r_p = k_p + loss_p
        r_c = k_c + loss_c
        u_conc_s = input_rate_per_sec / v1
        n_sub = max(1, min(4000, math.ceil(dt_eff / 0.02)))
        h = dt_eff / n_sub
        e_p = math.exp(-r_p * h) if r_p > 0.0 else 1.0
        e_c = math.exp(-r_c * h) if r_c > 0.0 else 1.0
        om_e_p = -math.expm1(-r_p * h) if r_p > 0.0 else 0.0
        om_e_c = -math.expm1(-r_c * h) if r_c > 0.0 else 0.0
        u_step = (u_conc_s / r_p) * om_e_p if r_p > 1e-12 else (u_conc_s * h)
        g_p = (k_p / r_p) * om_e_p if r_p > 1e-12 else 0.0
        g_p_to_c = (k_p / r_c) * om_e_c if r_c > 1e-12 else 0.0
        g_c = (k_c / r_c) * om_e_c if r_c > 1e-12 else 0.0
        k_e0_in = self._KE0_PER_SEC * flow_circ
        # Local endothelial/erythrocyte uptake and A1 dissociation clear the AV-node
        # biophase even during transient zero-flow ventricular pauses (Möser 1989;
        # Belardinelli 1989), preventing arrest deadlock.
        k_e0_out = self._KE0_PER_SEC
        e_ce = math.exp(-k_e0_out * h)
        in_ce_gain = (k_e0_in / k_e0_out) * (1.0 - e_ce) * self._PLUG_GAIN
        c1 = s.c1
        ce = s.ce
        tr = self._transit
        n_periph = self._PERIPH_STAGES
        n_stages = self._TRANSIT_STAGES
        for _ in range(n_sub):
            c1_next = c1 * e_p + u_step
            if flow_circ > 0.0:
                src = 0.5 * (c1 + c1_next)
                for j in range(n_periph):
                    prev = tr[j]
                    nxt = prev * e_p + src * g_p
                    tr[j] = nxt
                    src = 0.5 * (prev + nxt)
                prev = tr[n_periph]
                nxt = prev * e_c + src * g_p_to_c
                tr[n_periph] = nxt
                src = 0.5 * (prev + nxt)
                for j in range(n_periph + 1, n_stages):
                    prev = tr[j]
                    nxt = prev * e_c + src * g_c
                    tr[j] = nxt
                    src = 0.5 * (prev + nxt)
                ce = ce * e_ce + src * in_ce_gain
            else:
                for j in range(n_periph):
                    tr[j] *= e_p
                for j in range(n_periph, n_stages):
                    tr[j] *= e_c
                ce = ce * e_ce
            c1 = c1_next
        if c1 <= 1e-12 and ce <= 1e-12 and max(tr) <= 1e-12:
            s.c1 = 0.0
            s.ce = 0.0
            for j in range(n_stages):
                tr[j] = 0.0
            self._pre_pause_circ = 0.0
            self.av_block_pause = False
        else:
            s.c1 = c1
            s.ce = ce
        return s

    def simulate_decay(self, target_fraction: float = 0.5, max_seconds: int = 3600) -> float:
        import copy

        ce_target = self.state.ce * target_fraction
        if ce_target <= 0.0:
            return 0.0
        horizon = min(max_seconds, 120)
        if horizon <= 0:
            return 0.0
        clone = copy.deepcopy(self)
        step_s = 0.25
        n_steps = round(horizon / step_s)
        for idx in range(1, n_steps + 1):
            clone.step(step_s, 0.0)
            if clone.state.ce <= ce_target:
                return (idx * step_s) / 60.0
        return horizon / 60.0


# Adrenergic and muscarinic antagonists ----------------------------------------

class EsmololPK(MammillaryPK):
    """Two-compartment esmolol PK (concentrations in mcg/mL).

    Anesthetized central volume and distribution half-life (Vc 0.413 L/kg,
    t1/2_alpha 1.34 min; de Bruijn 1987) combined with steady-state clearance
    and terminal elimination (CL 163 mL/min/kg, t1/2_beta 7.2 min; Flaherty
    1989 Table II in Wiest 1995 Table I; Css ~0.9-1.1 mcg/mL at 150 mcg/kg/min). Fast
    effect-site equilibration (ke0 0.7 min^-1) matches 45-75 s intraoperative
    tachycardia onset (Gold 1989). Blood esterases clear esmolol independently
    of cardiac output and organ function, scaling with lean body mass in obesity.
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        vc = 0.413
        cl = 0.163
        alpha = math.log(2.0) / 1.34
        beta = math.log(2.0) / 7.2
        k10 = cl / vc
        k21 = alpha * beta / k10
        k12 = alpha + beta - k10 - k21
        params = _from_rate_constants(vc * lean_w, k10, k12, k21, 0.0, 0.0)
        params["v1"] = _pregnancy_v1(patient, params["v1"])
        super().__init__(ke0=0.7, cl1_co_exponent=0.0, intravascular_clearance=True, **params)


class LabetalolPK(MammillaryPK):
    """Two-compartment labetalol PK (concentrations in ng/mL).

    Clearance declines with age (19.4 mL/min/kg at age 32 to 13.9 at 67;
    Abernethy 1987) and is mainly hepatic glucuronidation (organ-impairment
    kinetics informed by PBPK simulations in Hafsa 2022). Central distribution (V1 1.5 L/kg lean,
    V2 4.5 L/kg, CL2 7.0 L/min scaled allometrically) matches IV bolus and
    short-infusion plasma profiles across McNeil and Louis 1984 Fig. 3 (100 mg
    IV: ~890 -> 345 -> 210 -> 160 ng/mL at 0/15/30/60 min), Daneshmend and
    Roberts 1982 Fig. 1 (0.5 mg/kg IV: ~125-145 -> 75-90 -> 56-65 ng/mL at
    15/30/60 min), and Abernethy 1987 Fig. 4 (50 mg over 10 min: ~270 -> 110
    -> 67 ng/mL at 10/30/60 min).
    """

    def __init__(self, patient: Patient):
        w = patient.weight
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        cl_ml_min_kg = max(8.0, 19.4 - 0.157 * (patient.age - 32.0))
        cl1 = cl_ml_min_kg / 1000.0 * 70.0 * lean_flow * organ_clearance_scaler(patient, hepatic_fraction=0.9)
        super().__init__(
            v1=_pregnancy_v1(patient, 1.5 * lean_w), cl1=cl1, v2=4.5 * w, cl2=0.1 * 70.0 * lean_flow, ke0=0.3,
        )


class GlycopyrrolatePK(MammillaryPK):
    """Du 2025 three-compartment model at 61.3 kg (concentrations in ng/mL).

    About 70% of a dose is excreted unchanged in urine (Ali-Melkkilä 1993).
    The published ke0 had 98.5% shrinkage; AnaSim uses 0.30 min^-1 so direct
    cardioacceleration builds gradually over 1-3 min and peaks near 4-5 min
    (Ostheimer 1977 Group I; Mirakhur 1981 3.7 min mean peak), trailing atropine
    while preceding neostigmine's indirect muscarinic slowing.
    """

    def __init__(self, patient: Patient):
        lean_size = _lean_weight_kg(patient) / 61.3
        clearance_scale, renal_fraction = renal_capacity_scaling(patient, 0.7)
        super().__init__(
            v1=_pregnancy_v1(patient, 10.38 * lean_size),
            cl1=49.76 / 60.0 * lean_size**0.75 * clearance_scale,
            renal_fraction=renal_fraction,
            v2=21.41 * lean_size,
            cl2=6.54 / 60.0 * lean_size**0.75,
            v3=11.0 * lean_size,
            cl3=31.62 / 60.0 * lean_size**0.75,
            ke0=0.30,
        )


class NeostigminePK(MammillaryPK):
    """Cronnelly 1979 two-compartment model (concentrations in ng/mL).

    Normal-renal Table 1 means: V1 0.37 L/kg, Vdss 1.40 L/kg (V2 1.03 L/kg),
    CL 16.7 mL/kg/min, t1/2_alpha 3.5 min, t1/2_beta 79.8 min. Anephric CL
    fell to 7.8 mL/kg/min (53% renal elimination; t1/2_beta 181 min).
    Indirect cardiac muscarinic slowing (ke0 0.115 min^-1) lags direct M2
    blockade by glycopyrrolate, producing the brief 1-3 min HR rise followed
    by return toward baseline during 5:1 co-administration (Ostheimer 1977;
    Cozanitis 1980; Mirakhur 1977), while slower ce_nmj 0.085 min^-1 governs
    neuromuscular reversal (cisatracurium reversal in Kirkegaard 2002, extended to rocuronium).
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        clearance_scale, renal_fraction = renal_capacity_scaling(patient, 0.53)
        super().__init__(
            v1=_pregnancy_v1(patient, 0.37 * lean_w),
            cl1=0.0167 * 70.0 * lean_flow * clearance_scale,
            renal_fraction=renal_fraction,
            v2=1.03 * lean_w,
            cl2=0.03924 * 70.0 * lean_flow,
            ke0=0.115,
            additional_effect_sites=(("ce_nmj", 0.085),),
            **_NO_CO_COVARIATE,
        )


# Anticoagulation and reversal -------------------------------------------------

class HeparinPK(MammillaryPK):
    """Two-compartment unfractionated heparin PK (concentrations in U/L; 1000 U/L = 1 U/mL).

    Two-compartment structure follows Delavenne 2017 (linear CPB model, Vc = 3.1 L),
    with central volume calibrated to ~62 mL/kg lean mass and expanding dynamically
    with blood-volume hemodilution via update_hemodynamics(). A reversible peripheral
    compartment (V2) stores endothelial/protein-bound heparin and drives post-reversal
    heparin rebound (Teoh 2004). Saturable endothelial/reticuloendothelial clearance
    (demonstrated across 25-75 U/kg in healthy adults in Bjornsson 1982) combined with
    linear renal elimination is calibrated so apparent half-life lengthens from ~30 min
    at 25 U/kg to ~60 min at 100 U/kg and ~105-150 min at 300 U/kg.
    """

    KM_SAT_U_L = 160.0  # 0.16 U/mL Michaelis-Menten constant for saturable clearance

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        lin_scale, self._lin_renal_frac = renal_capacity_scaling(patient, 0.7)
        self._cl_linear_base = 0.006 * lean_flow * lin_scale
        self._vmax_sat_u_min = 30.0 * lean_flow
        self._cl_zero_base = self._cl_linear_base + self._vmax_sat_u_min / self.KM_SAT_U_L
        self._co_scale = 1.0
        self._temp_met = 1.0
        self._renal_perf = 1.0
        self._deficit_scale = 1.0
        super().__init__(
            v1=_pregnancy_v1(patient, 0.062 * lean_w),
            cl1=self._cl_zero_base,
            v2=0.032 * lean_w,
            cl2=0.036 * lean_flow,
            ke0=1.2,
            renal_fraction=0.0,
            cl1_co_exponent=0.4,
            distribution_co_exponent=0.5,
        )

    def reset(self) -> None:
        super().reset()
        self._co_scale = 1.0
        self._temp_met = 1.0
        self._renal_perf = 1.0
        self._deficit_scale = 1.0
        self.update_nonlinear_clearance()

    def _apply_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float = 1.0,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
        *, temp_met: float | None = None, temp_dist: float | None = None,
        rescale_c1: bool = True,
    ) -> None:
        prev_hemo = self._last_hemo_args
        super()._apply_hemodynamics(
            v_ratio, co_ratio, renal_perfusion,
            blood_volume_l=blood_volume_l, temp_c=temp_c,
            temp_met=temp_met, temp_dist=temp_dist,
            rescale_c1=rescale_c1,
        )
        hemo = self._last_hemo_args
        assert hemo is not None
        co_r, renal_p = hemo[1], hemo[2]
        if hemo != prev_hemo:
            self._temp_met = self._temp_met_scale
            self._co_scale = _pow(co_r, self.cl1_co_exponent)
            self._deficit_scale = 1.0
        self._renal_perf = renal_p
        self.update_nonlinear_clearance()

    def step(self, dt_sec: float, input_rate_per_sec: float) -> PKState:
        """Advance with saturable endothelial/RES clearance updated dynamically."""
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not math.isfinite(input_rate_per_sec):
            return self.state
        if input_rate_per_sec < 0.0:
            input_rate_per_sec = 0.0
        elif input_rate_per_sec > 1e12:
            input_rate_per_sec = 1e12
        if not (input_rate_per_sec or self.has_mass()):
            return self.state
        dt_eff = min(dt_sec, _MAX_PK_STEP_SEC)
        if dt_eff <= 10.0:
            self.update_nonlinear_clearance()
            return super().step(dt_eff, input_rate_per_sec)
        n_steps = min(240, max(1, math.ceil(dt_eff / 10.0)))
        sub_dt = dt_eff / n_steps
        for _ in range(n_steps):
            self.update_nonlinear_clearance()
            super().step(sub_dt, input_rate_per_sec)
        return self.state

    def update_nonlinear_clearance(self) -> None:
        """Apply temperature-sensitive (hypothermic CPB in Cohen 1977) saturable
        endothelial/RES clearance (Bjornsson 1982) separately from linear predominantly renal elimination."""
        if self._pending_hemo is not None:
            self._flush_hemodynamics()
            return
        c1 = max(0.0, self.state.c1)
        sat_cl = (self._vmax_sat_u_min / (self.KM_SAT_U_L + c1)) * self._co_scale * self._temp_met
        lin_nonrenal = (1.0 - self._lin_renal_frac) * self._co_scale * self._temp_met
        lin_cl = self._cl_linear_base * (lin_nonrenal + self._lin_renal_frac * self._renal_perf)
        self._cl1 = (sat_cl + lin_cl) * self._deficit_scale
        self.cl1_scale = 1.0

    def simulate_decay(self, target_fraction: float = 0.5, max_seconds: int = 3600) -> float:
        """Return minutes for Ce to fall to `target_fraction` under saturable clearance."""
        return self._simulate_decay_stepping(target_fraction, max_seconds)


class ProtaminePK(MammillaryPK):
    """One-compartment protamine sulfate PK (concentrations in mg/L = mcg/mL).

    One-compartment approximation calibrated to Butterworth 2002 post-CPB
    median Vd (5.4 L, ~77 mL/kg lean mass) and rapid elimination (median t1/2
    4.5 min post-CPB), clearing >95% within 20 minutes and exposing late
    peripheral heparin rebound.
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        lean_flow = (lean_w / 70.0) ** 0.75
        v1 = _pregnancy_v1(patient, 0.077 * lean_w)
        # 0.693 * 5.4 / 0.83 ~= 4.5 min elimination half-life at 70 kg.
        cl1 = 0.83 * lean_flow
        super().__init__(
            v1=v1,
            cl1=cl1,
            ke0=1.4,
            cl1_co_exponent=0.0,
            distribution_co_exponent=0.0,
        )


# Endocrine and metabolic ------------------------------------------------------

class InsulinPK(MammillaryPK):
    """Three-compartment regular IV insulin PK (concentrations in mU/L = µU/mL).

    Adapts Sherwin 1974 Fig. 1 Model A (porcine insulin in healthy adults,
    total-body-weight volumes V1 = 45, V2 = 17, V3 = 95 mL/kg; L01 = 0.251,
    L21 = 0.142, L31 = 0.042, L13 = 0.020 min^-1; MCR ~11.3 mL/kg/min) to lean
    body mass (keeping exogenous MCR per BSA roughly steady in obesity,
    Polonsky 1988) and scales clearance across pregnancy (Catalano 1998).
    Total clearance uses a calibrated 55% hepatic, 27% renal, and 18%
    peripheral split informed by Rabkin 1970 and Letiexhe 1993. Tracks exogenous
    regular insulin only; endogenous pancreatic secretion is integrated in
    GlucoseModel.
    """

    def __init__(self, patient: Patient):
        lean_w = _lean_weight_kg(patient)
        v1_base = 0.045 * lean_w
        v2 = 0.017 * lean_w
        v3 = 0.095 * lean_w
        cl2 = 0.142 * v1_base
        cl3 = 0.042 * v1_base
        # Catalano 1998 pregnancy insulin_clearance captures total gestational MCR expansion,
        # so the organ-capacity split uses non-pregnant renal_function to avoid double-counting GFR.
        clearance_scale = 0.55 * patient.hepatic_function + 0.27 * patient.renal_function + 0.18
        renal_fraction = (0.27 * patient.renal_function) / clearance_scale
        cl1 = 0.251 * v1_base * clearance_scale * patient.pregnancy.insulin_clearance
        super().__init__(
            v1=_pregnancy_v1(patient, v1_base),
            cl1=cl1,
            v2=v2,
            cl2=cl2,
            v3=v3,
            cl3=cl3,
            ke0=0.020,
            renal_fraction=renal_fraction,
            cl1_co_exponent=0.5,
            distribution_co_exponent=0.5,
        )


# Inhaled bronchodilators ------------------------------------------------------

class AlbuterolPK:
    """Inhaled MDI albuterol airway-depot and systemic spillover kinetics (Dhand 1996).

    Units are effective delivered MDI puffs (1 puff = 90 mcg). Airway smooth-muscle
    biophase (`ce`) reaches >90% of peak by 4-5 min (peaking near 8.5 min) and
    persists >60 min (depot half-life 90 min), while slower pulmonary-to-systemic absorption (`systemic_ce`,
    perfusion-gated) produces beta-2 chronotropy, vasodilation, and mild hypokalemia
    predominantly after high cumulative dosing (>=12-28 puffs).
    """

    _K_DEPOT_CLEAR_PER_MIN = math.log(2.0) / 90.0
    _K_AIRWAY_EQ_PER_MIN = math.log(2.0) / 1.4
    _K_SYS_ABSORB_PER_MIN = math.log(2.0) / 10.0
    _K_SYS_ELIM_PER_MIN = math.log(2.0) / 180.0

    def __init__(self, patient: Patient):
        self._size_scale = 70.0 / max(30.0, _lean_weight_kg(patient))
        self.lung_depot: float = 0.0
        self._sys_depot: float = 0.0
        self.ce: float = 0.0
        self.systemic_ce: float = 0.0
        self.circulation: float = 1.0
        self.pulmonary_circulation: float = 1.0
        self._v_scale: float = 1.0

    def reset(self) -> None:
        self.lung_depot = 0.0
        self._sys_depot = 0.0
        self.ce = 0.0
        self.systemic_ce = 0.0
        self.circulation = 1.0
        self.pulmonary_circulation = 1.0
        self._v_scale = 1.0

    def remove_blood(self, lost_l: float, base_bv_l: float) -> None:
        """Remove systemic albuterol proportionally during blood loss or circuit discard."""
        if (
            self.systemic_ce <= 0.0
            or not math.isfinite(lost_l)
            or lost_l <= 0.0
            or not math.isfinite(base_bv_l)
            or base_bv_l <= 0.0
        ):
            return
        frac = clamp01(lost_l / max(1e-3, base_bv_l * self._v_scale))
        self.systemic_ce *= 1.0 - frac
        if self.systemic_ce < 1e-9:
            self.systemic_ce = 0.0

    def update_blood_volume(self, v_ratio: float) -> None:
        """Dilute or concentrate systemic albuterol across blood-volume changes."""
        new_v = clamp_finite(v_ratio, 0.1, 2.5, self._v_scale)
        old_v = self._v_scale
        if abs(new_v - old_v) > 1e-9:
            self.systemic_ce *= old_v / new_v
            self._v_scale = new_v
        if self.systemic_ce < 1e-9:
            self.systemic_ce = 0.0

    def has_mass(self) -> bool:
        return (
            self.lung_depot > 1e-9
            or self._sys_depot > 1e-9
            or self.ce > 1e-9
            or self.systemic_ce > 1e-9
        )

    def deliver_puffs(self, puffs: float, *, delivery_efficiency: float = 1.0) -> float:
        """Deposit MDI puffs into the bronchial depot; return effective puffs delivered."""
        if not math.isfinite(puffs) or puffs <= 0.0 or not math.isfinite(delivery_efficiency):
            return 0.0
        eff = clamp01(delivery_efficiency)
        delivered = puffs * eff
        if delivered > 0.0:
            self.lung_depot += delivered
            self._sys_depot += delivered * self._size_scale
        return delivered

    def step(self, dt_sec: float) -> float:
        """Advance airway biophase and systemic spillover by dt_sec; return airway Ce."""
        if not math.isfinite(dt_sec) or dt_sec <= 0.0 or not self.has_mass():
            return self.ce
        dt_min = min(dt_sec, _MAX_PK_STEP_SEC) / 60.0
        sys_circ = clamp01(self.circulation)
        pulm_circ = clamp01(self.pulmonary_circulation)
        # Local airway equilibration proceeds via mucosal diffusion; bronchial depot
        # clearance and systemic absorption require pulmonary capillary perfusion,
        # while systemic clearance scales with systemic perfusion. Exact Bateman
        # integration preserves dt-invariance for arbitrary step sizes.
        k_clear = self._K_DEPOT_CLEAR_PER_MIN * (0.20 + 0.80 * pulm_circ)
        k_eq = self._K_AIRWAY_EQ_PER_MIN
        d0 = self.lung_depot
        e_clear = math.exp(-k_clear * dt_min)
        e_eq = math.exp(-k_eq * dt_min)
        self.lung_depot = d0 * e_clear
        if abs(k_eq - k_clear) > 1e-6:
            self.ce = self.ce * e_eq + d0 * (k_eq / (k_eq - k_clear)) * (e_clear - e_eq)
        else:
            self.ce = (self.ce + d0 * k_eq * dt_min) * e_eq

        k_abs = self._K_SYS_ABSORB_PER_MIN * pulm_circ
        k_elim = self._K_SYS_ELIM_PER_MIN * sys_circ
        s0 = self._sys_depot
        if k_abs > 0.0 or k_elim > 0.0:
            e_abs = math.exp(-k_abs * dt_min) if k_abs > 0.0 else 1.0
            e_elim = math.exp(-k_elim * dt_min) if k_elim > 0.0 else 1.0
            self._sys_depot = s0 * e_abs
            if k_abs > 0.0:
                s0_eff = s0 / self._v_scale
                if abs(k_abs - k_elim) > 1e-6:
                    self.systemic_ce = (
                        self.systemic_ce * e_elim
                        + s0_eff * (k_abs / (k_abs - k_elim)) * (e_elim - e_abs)
                    )
                else:
                    self.systemic_ce = (self.systemic_ce + s0_eff * k_abs * dt_min) * e_elim
            else:
                self.systemic_ce *= e_elim
        if self.lung_depot < 1e-9:
            self.lung_depot = 0.0
        if self._sys_depot < 1e-9:
            self._sys_depot = 0.0
        if self.ce < 1e-9:
            self.ce = 0.0
        if self.systemic_ce < 1e-9:
            self.systemic_ce = 0.0
        return self.ce
