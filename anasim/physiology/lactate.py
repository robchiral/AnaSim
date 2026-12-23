"""Whole-body lactate kinetics and the associated acid load.

Lactate has a distribution volume anchored to 0.26 L/kg (stable septic ICU
patients in Levraut 1998, scaled to lean mass here) and a resting
clearance of 12 mL/kg/min. With a resting concentration of 0.9 mmol/L, basal
production is 10.8 umol/kg/min (Revelly 2005; Grip 2015). Elimination follows
Michaelis-Menten kinetics, so apparent clearance falls as lactate rises.
Hepatic elimination capacity is proportional to liver function and to the
fraction of oxygen demand that is met.

Each mmol of endogenous lactate above the resting amount removes 1 mmol of
buffer base. Infused sodium L-lactate raises lactate without adding acid and
returns base when it is metabolized. Blood gas analyzers measure only this
isomer; the fluid balance model handles D-lactate and the other ions.
"""

import math

from anasim.core.utils import (
    advance_arterial_lag,
    clamp,
    clamp01,
    clamp_finite,
    commit_arterial_step,
)

from .blood_chemistry import MOLAR_GAS_VOLUME_STPD_L_MMOL

O2_L_PER_MMOL = MOLAR_GAS_VOLUME_STPD_L_MMOL
DISTRIBUTION_L_PER_KG = 0.26
CLEARANCE_L_KG_MIN = 0.012
RESTING_MMOL_L = 0.9
CLEARANCE_KM_MMOL_L = 3.0  # Approximates the fall in apparent clearance in Grip 2015.
HEPATIC_SHARE = 0.6  # Assumed hepatic share of elimination capacity; the rest is extrahepatic.
# Lactate produced per mmol of unmet O2 demand, fitted to the relation between
# oxygen debt and lactate in canine hemorrhage (Dunham 1991).
ANAEROBIC_PER_O2 = 0.56
# Aerobic production rises with exogenous plasma epinephrine. The Hill curve
# is assumed; it gives threefold production at 1.9 ng/mL (Grip 2015) and a
# threshold near 0.2 ng/mL (Clutter 1980).
EPINEPHRINE_EMAX = 2.4
EPINEPHRINE_EC50_NG_ML = 0.6
# Sepsis raises production 2.4-fold (Revelly 2005). At the resulting
# concentration, saturable elimination alone lowers apparent clearance to the
# value in hyperlactatemic septic patients (Levraut 1998), so sepsis does not
# change elimination capacity.
SEPSIS_PRODUCTION = 1.4
# Convulsive skeletal-muscle anaerobic glycolysis during full generalized
# convulsions (Orringer 1977), attenuated as muscle acidifies during sustained status.
SEIZURE_LACTATE_MMOL_KG_MIN = 0.15
# Skeletal-muscle anaerobic glycolysis during fulminant malignant hyperthermia.
MH_LACTATE_MMOL_KG_MIN = 0.14


class LactateModel:
    """Endogenous and infused lactate in one volume, with associated buffer base."""

    def __init__(
        self,
        weight_kg: float,
        hepatic_function: float = 1.0,
        *,
        lean_mass_kg: float | None = None,
        volume_l: float | None = None,
    ):
        for name, val in (
            ("weight_kg", weight_kg),
            ("hepatic_function", hepatic_function),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite")
        if lean_mass_kg is not None and (isinstance(lean_mass_kg, bool) or not math.isfinite(float(lean_mass_kg)) or float(lean_mass_kg) <= 0.0):
            raise ValueError("lean_mass_kg must be finite and positive")
        if volume_l is not None and (isinstance(volume_l, bool) or not math.isfinite(float(volume_l)) or float(volume_l) <= 0.0):
            raise ValueError("volume_l must be finite and positive")
        weight_kg = float(weight_kg)
        hepatic_function = float(hepatic_function)
        if weight_kg <= 0.0 or not (0.0 <= hepatic_function <= 2.0):
            raise ValueError("weight_kg must be positive and hepatic_function must be between 0 and 2")
        self._lean_mass_kg = weight_kg if lean_mass_kg is None else float(lean_mass_kg)
        self.volume_l = DISTRIBUTION_L_PER_KG * self._lean_mass_kg if volume_l is None else float(volume_l)
        self._base_volume_l = self.volume_l
        self.hepatic_function = hepatic_function
        self.km_mmol = CLEARANCE_KM_MMOL_L * self.volume_l
        self._base_km_mmol = self.km_mmol
        self.vmax_mmol_min = CLEARANCE_L_KG_MIN * self._lean_mass_kg * (CLEARANCE_KM_MMOL_L + RESTING_MMOL_L)
        self.basal_mmol_min = CLEARANCE_L_KG_MIN * self._lean_mass_kg * RESTING_MMOL_L
        capacity = self.vmax_mmol_min * (1.0 - HEPATIC_SHARE + HEPATIC_SHARE * hepatic_function)
        if not (
            math.isfinite(self.km_mmol)
            and math.isfinite(self.vmax_mmol_min)
            and math.isfinite(self.basal_mmol_min)
            and math.isfinite(capacity)
            and capacity > self.basal_mmol_min
        ):
            raise ValueError("LactateModel kinetic parameters must be finite with capacity exceeding basal production")
        self._normoxic_capacity = capacity
        self.resting_mmol = self.basal_mmol_min * self.km_mmol / (capacity - self.basal_mmol_min)
        self._resting_conc = self.resting_mmol / self.volume_l
        if not (
            math.isfinite(self.resting_mmol)
            and self.resting_mmol > 0.0
            and math.isfinite(self._resting_conc)
            and self._resting_conc > 0.0
        ):
            raise ValueError("LactateModel resting lactate pool must be finite and positive")
        self._arterial_conc = self._resting_conc
        self._circulation = 1.0
        self._resting_pool_mmol = self.resting_mmol
        self.endogenous_mmol = self.resting_mmol
        self.infused_mmol = 0.0
        self.cleared_infused_mmol = 0.0
        self.last_cleared_infused_mmol = 0.0
        self._delivered_mmol = 0.0
        self._base_removed_mmol = 0.0
        self._parked_vol_l = 0.0
        self._parked_endo = 0.0
        self._parked_infused = 0.0
        self._parked_resting_pool = 0.0
        self._parked_base_removed = 0.0

    @property
    def concentration(self) -> float:
        """Whole-body plasma lactate, mmol/L."""
        return (self.endogenous_mmol + self.infused_mmol) / self.volume_l

    @property
    def arterial_concentration(self) -> float:
        """Arterial-sample lactate, mmol/L; frozen during zero-flow arrest and lags tissue/venous accumulation during low flow."""
        return self._arterial_conc

    @property
    def excess_endogenous_mmol_l(self) -> float:
        """Endogenous lactate concentration above resting baseline, mmol/L."""
        return max(0.0, (self.endogenous_mmol - self._resting_pool_mmol) / max(1e-6, self.volume_l))

    @property
    def total_organic_lactate_meq_l(self) -> float:
        """Excess endogenous plus un-metabolized infused L-lactate concentration, mEq/L."""
        return self.excess_endogenous_mmol_l + max(0.0, self.infused_mmol) / max(1e-6, self.volume_l)

    def reset(self, *, delivered_mmol: float = 0.0) -> None:
        """Reset lactate pools and cumulative acid load back to resting baseline."""
        self.volume_l = self._base_volume_l
        self.km_mmol = self._base_km_mmol
        self.resting_mmol = self._resting_conc * self.volume_l
        self._resting_pool_mmol = self.resting_mmol
        self.endogenous_mmol = self.resting_mmol
        self.infused_mmol = 0.0
        self.cleared_infused_mmol = 0.0
        self.last_cleared_infused_mmol = 0.0
        self._delivered_mmol = max(0.0, float(delivered_mmol))
        self._base_removed_mmol = 0.0
        self._arterial_conc = self._resting_conc
        self._circulation = 1.0
        self._parked_vol_l = 0.0
        self._parked_endo = 0.0
        self._parked_infused = 0.0
        self._parked_resting_pool = 0.0
        self._parked_base_removed = 0.0

    def park_circuit_plasma(self, parked_plasma_l: float) -> None:
        """Isolate clamped CPB circuit plasma lactate out of active patient lactate distribution."""
        if not math.isfinite(parked_plasma_l) or parked_plasma_l <= 1e-9 or self._parked_vol_l > 1e-9:
            return
        vol_p = clamp(float(parked_plasma_l), 0.0, max(0.0, self.volume_l - 0.1))
        if vol_p <= 1e-9:
            return
        frac = clamp01(vol_p / self.volume_l)
        self._parked_vol_l = vol_p
        self._parked_endo = self.endogenous_mmol * frac
        self._parked_infused = self.infused_mmol * frac
        self._parked_resting_pool = self._resting_pool_mmol * frac
        self._parked_base_removed = self._base_removed_mmol * frac
        self.endogenous_mmol -= self._parked_endo
        self.infused_mmol -= self._parked_infused
        self._resting_pool_mmol -= self._parked_resting_pool
        self._base_removed_mmol -= self._parked_base_removed
        self.volume_l = max(0.1, self.volume_l - vol_p)
        self.km_mmol = CLEARANCE_KM_MMOL_L * self.volume_l
        self.resting_mmol = self._resting_conc * self.volume_l

    def discard_parked_circuit(self, discard_plasma_l: float) -> None:
        """Discard parked clamped-CPB lactate share without disturbing active patient lactate."""
        if not math.isfinite(discard_plasma_l) or discard_plasma_l <= 1e-9 or self._parked_vol_l <= 1e-9:
            return
        d_vol = min(self._parked_vol_l, float(discard_plasma_l))
        keep = clamp01(1.0 - d_vol / self._parked_vol_l)
        self._parked_vol_l = max(0.0, self._parked_vol_l - d_vol)
        self._parked_endo *= keep
        self._parked_infused *= keep
        self._parked_resting_pool *= keep
        self._parked_base_removed *= keep
        if self._parked_vol_l <= 1e-9:
            self._parked_vol_l = self._parked_endo = self._parked_infused = 0.0
            self._parked_resting_pool = self._parked_base_removed = 0.0

    def unpark_circuit_plasma(self) -> None:
        """Merge remaining parked clamped-CPB lactate back into the active patient pool."""
        if self._parked_vol_l <= 1e-9:
            self._parked_vol_l = self._parked_endo = self._parked_infused = 0.0
            self._parked_resting_pool = self._parked_base_removed = 0.0
            return
        c_before = self.concentration
        self.volume_l += self._parked_vol_l
        self.km_mmol = CLEARANCE_KM_MMOL_L * self.volume_l
        self.resting_mmol = self._resting_conc * self.volume_l
        self.endogenous_mmol += self._parked_endo
        self.infused_mmol += self._parked_infused
        self._resting_pool_mmol += self._parked_resting_pool
        self._base_removed_mmol += self._parked_base_removed
        self._parked_vol_l = self._parked_endo = self._parked_infused = 0.0
        self._parked_resting_pool = self._parked_base_removed = 0.0
        self._arterial_conc = max(
            0.0,
            commit_arterial_step(self._arterial_conc, c_before, self.concentration, self._circulation),
        )

    def sync_circulation(
        self,
        circulation: float,
        *,
        volume_l: float | None = None,
        lost_plasma_l: float = 0.0,
        infused_lactate_mmol: float | None = None,
    ) -> None:
        """Commit pending fluid volume/infusion deltas under prior circulation, then update circulation."""
        if volume_l is not None:
            if infused_lactate_mmol is not None:
                self.sync_volume_and_infusion(volume_l, lost_plasma_l, infused_lactate_mmol)
            else:
                self.update_fluid_volume(volume_l, lost_plasma_l)
        elif infused_lactate_mmol is not None and math.isfinite(infused_lactate_mmol):
            inf_in = float(infused_lactate_mmol)
            infused = max(0.0, inf_in - self._delivered_mmol)
            self._delivered_mmol = max(self._delivered_mmol, inf_in)
            if infused > 0.0:
                c_before = self.concentration
                self.infused_mmol += infused
                self._arterial_conc = max(
                    0.0,
                    commit_arterial_step(self._arterial_conc, c_before, self.concentration, self._circulation),
                )
        if math.isnan(circulation):
            return
        self._circulation = clamp_finite(circulation, 0.0, 1.0, self._circulation)

    def sync_volume_and_infusion(
        self, volume_l: float, lost_plasma_l: float, infused_lactate_mmol: float,
    ) -> None:
        """Synchronize immediate distribution-volume and infused L-lactate changes while paused."""
        self.update_fluid_volume(volume_l, lost_plasma_l)
        if not math.isfinite(infused_lactate_mmol):
            return
        inf_in = float(infused_lactate_mmol)
        infused = max(0.0, inf_in - self._delivered_mmol)
        self._delivered_mmol = max(self._delivered_mmol, inf_in)
        if infused > 0.0:
            c_before = self.concentration
            self.infused_mmol += infused
            self._arterial_conc = max(
                0.0,
                commit_arterial_step(self._arterial_conc, c_before, self.concentration, self._circulation),
            )

    def update_fluid_volume(self, volume_l: float, lost_plasma_l: float) -> None:
        if not math.isfinite(volume_l) or not math.isfinite(lost_plasma_l) or volume_l <= 0.0:
            return
        c_before = self.concentration
        remaining = clamp01(1.0 - max(0.0, lost_plasma_l) / self.volume_l)
        self.endogenous_mmol *= remaining
        self.infused_mmol *= remaining
        self._resting_pool_mmol *= remaining
        self._base_removed_mmol *= remaining
        self.volume_l = volume_l
        self.km_mmol = CLEARANCE_KM_MMOL_L * volume_l
        self.resting_mmol = self._resting_conc * volume_l
        c_after = self.concentration
        if self._circulation >= 1.0 and self._arterial_conc == c_before and math.isfinite(c_after):
            self._arterial_conc = c_after if c_after > 0.0 else 0.0
        else:
            self._arterial_conc = max(
                0.0,
                commit_arterial_step(self._arterial_conc, c_before, c_after, self._circulation),
            )

    @property
    def base_removed_mmol(self) -> float:
        """Metabolic buffer base removed since rest, mmol."""
        return self._base_removed_mmol

    @staticmethod
    def _midpoint_factors(
        amount: float, source: float, capacity: float, km: float, minutes: float
    ) -> tuple[float, float]:
        if capacity <= 1e-12:
            return 1.0, minutes
        rate = capacity / (km + amount)
        half_loss = -math.expm1(-rate * minutes / 2.0)
        midpoint = amount * (1.0 - half_loss) + source * (half_loss / rate)
        rate = capacity / (km + midpoint)
        loss = -math.expm1(-rate * minutes)
        return 1.0 - loss, loss / rate

    def step(self, dt: float, oxygen_deficit_l: float, supply_fraction: float,
             epinephrine_ng_ml: float = 0.0, sepsis_severity: float = 0.0,
             infused_lactate_mmol: float = 0.0, *,
             convulsion_intensity: float = 0.0,
             mh_severity: float = 0.0,
             extra_rate_mmol_kg_min: float = 0.0,
             circulation: float = 1.0,
             temp_c: float = 37.0) -> float:
        """Advance dt seconds and return net buffer base removed, mmol.

        Args:
            oxygen_deficit_l: Unmet O2 demand over the step, STPD L.
            supply_fraction: Share of O2 demand met, 0-1.
            epinephrine_ng_ml: Beta-2-effective epinephrine concentration.
            sepsis_severity: 0-1.
            infused_lactate_mmol: Cumulative L-lactate delivered in IV fluids.
            convulsion_intensity: Active skeletal-muscle convulsion intensity, 0-1.
            mh_severity: Active malignant hyperthermia severity, 0-1.
            extra_rate_mmol_kg_min: Additional non-hypoxic lactate generation rate (mmol/kg/min).
            circulation: Systemic perfusion fraction (0-1) governing arterial wash-in.
            temp_c: Core temperature (°C) scaling basal production and enzymatic clearance (Q10 = 2).
        """
        if not math.isfinite(dt) or dt <= 0.0:
            return 0.0
        minutes = dt / 60.0
        if minutes <= 0.0:
            return 0.0
        circ = clamp01(circulation)
        self._circulation = circ
        c_before = self.concentration
        if math.isfinite(
            infused_lactate_mmol + temp_c + epinephrine_ng_ml + oxygen_deficit_l + extra_rate_mmol_kg_min
        ):
            inf_in = float(infused_lactate_mmol)
            clamped_t = clamp(temp_c, 18.0, 42.0)
            epi_safe = clamp(epinephrine_ng_ml, 0.0, 1e6)
            o2_def = clamp(oxygen_deficit_l, 0.0, 1e4)
            extra_safe = clamp(extra_rate_mmol_kg_min, 0.0, 1e3)
        else:
            inf_in = float(infused_lactate_mmol) if math.isfinite(infused_lactate_mmol) else self._delivered_mmol
            clamped_t = clamp_finite(temp_c, 18.0, 42.0, 37.0)
            epi_safe = clamp_finite(epinephrine_ng_ml, 0.0, 1e6, 0.0)
            o2_def = clamp_finite(oxygen_deficit_l, 0.0, 1e4, 0.0)
            extra_safe = clamp_finite(extra_rate_mmol_kg_min, 0.0, 1e3, 0.0)
        infused = max(0.0, inf_in - self._delivered_mmol)
        self._delivered_mmol = max(self._delivered_mmol, inf_in)
        temp_q10 = 2.0 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
        basal_now = self.basal_mmol_min * temp_q10
        if epi_safe > 0.0:
            epi_sq = epi_safe * epi_safe
            epi_term = EPINEPHRINE_EMAX * epi_sq / (EPINEPHRINE_EC50_NG_ML ** 2 + epi_sq)
        else:
            epi_term = 0.0
        sepsis = clamp01(sepsis_severity)
        aerobic = basal_now * (1.0 + epi_term + SEPSIS_PRODUCTION * sepsis) * circ
        anaerobic = ANAEROBIC_PER_O2 * o2_def / O2_L_PER_MMOL
        convulsion = clamp01(convulsion_intensity)
        excess_conc = max(0.0, c_before - self._resting_conc)
        seizure_rate = 0.0
        if convulsion > 0.0 and circ > 0.0:
            seizure_rate = (
                SEIZURE_LACTATE_MMOL_KG_MIN
                * self._lean_mass_kg
                * (convulsion * convulsion)
                / (1.0 + excess_conc / 6.0)
                * circ
            )
        mh = clamp01(mh_severity)
        mh_rate = (
            MH_LACTATE_MMOL_KG_MIN
            * self._lean_mass_kg
            * (mh * mh)
            / (1.0 + excess_conc / 10.0)
            if mh > 0.0
            else 0.0
        )
        extra_rate = (
            extra_safe * self._lean_mass_kg * circ
            if extra_safe > 0.0 and circ > 0.0
            else 0.0
        )
        supply = clamp01(supply_fraction)
        extrahepatic = (1.0 - HEPATIC_SHARE) * clamp01(supply / 0.15)
        # Scale hepatic and extrahepatic clearance symmetrically with systemic perfusion
        # so low-flow states neither over-clear resting lactate nor create a hidden acid sink.
        capacity = self.vmax_mmol_min * temp_q10 * (extrahepatic + HEPATIC_SHARE * self.hepatic_function * supply) * circ
        endogenous_source = aerobic + anaerobic / minutes + seizure_rate + mh_rate + extra_rate
        infused_source = infused / minutes
        total = self.endogenous_mmol + self.infused_mmol
        # Predict the midpoint amount, then freeze Michaelis-Menten clearance
        # there. Exponential updates preserve positive amounts and source balance.
        decay, retained = self._midpoint_factors(
            total, endogenous_source + infused_source, capacity, self.km_mmol, minutes
        )
        before = self.endogenous_mmol
        infused_before = self.infused_mmol
        self.endogenous_mmol = before * decay + endogenous_source * retained
        self.infused_mmol = infused_before * decay + infused_source * retained
        cleared_infused = infused_before + infused - self.infused_mmol
        self.cleared_infused_mmol += cleared_infused
        self.last_cleared_infused_mmol = cleared_infused
        rest_minutes = minutes * clamp01(capacity / max(1e-12, self._normoxic_capacity * temp_q10))
        resting_before = self._resting_pool_mmol
        if rest_minutes > 0.0:
            rest_decay, rest_retained = self._midpoint_factors(
                resting_before, basal_now, self._normoxic_capacity * temp_q10, self.km_mmol, rest_minutes
            )
            self._resting_pool_mmol = resting_before * rest_decay + basal_now * rest_retained
        excess_before = max(0.0, before - resting_before)
        excess_after = max(0.0, self.endogenous_mmol - self._resting_pool_mmol)
        removed = (excess_after - excess_before) - cleared_infused
        self._base_removed_mmol += removed
        c_after = self.concentration
        if circ >= 1.0 and self._arterial_conc == c_before and math.isfinite(c_after):
            self._arterial_conc = c_after if c_after > 0.0 else 0.0
        else:
            self._arterial_conc = max(
                0.0,
                advance_arterial_lag(self._arterial_conc, c_before, c_after, dt, circ, 20.0),
            )
        return removed
