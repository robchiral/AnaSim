"""Blood buffering at 37 °C from Rees 2010, Fig. 1 and Table 2.

Oxygen saturation is supplied independently. Oxygen affinity, gas transport,
and electrolyte exchange with other body fluids belong to the coupled model.
"""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

from anasim.patient.domain import bounded_number, finite_number

from .plasma_buffers import PlasmaBuffers, buffer_bases, get_hermite_table

_MMHG_PER_KPA = 7.5006168270417
MOLAR_GAS_VOLUME_STPD_L_MMOL = 0.022414
_PLASMA_CO2_SOLUBILITY = 0.230 / _MMHG_PER_KPA  # mmol/L/mmHg
_RBC_CO2_SOLUBILITY = 0.195 / _MMHG_PER_KPA  # mmol/L/mmHg
_PH_RANGE = (5.0, 10.0)  # Numerical limits, wide enough for severe arrest acidemia and CO2 washout.
_LN_10 = math.log(10.0)
# mmol/L or mEq/L; leaves pH within about 1e-9 and PCO2 within 1e-7 mmHg.
_CONTENT_TOLERANCE = 1e-8
# Reaction ratios relative to the bicarbonate pK 6.1 (Rees Fig. 1).
_PLASMA_BUFFER_RATIO = 10.0**(6.96 - 6.1)
_OXY_AMINO_RATIO = 10.0**(7.14 - 6.1)
_DEOXY_AMINO_RATIO = 10.0**(7.32 - 6.1)
_OXY_CARBAMINO_RATIO = 10.0**(6.1 - 5.46)
_DEOXY_CARBAMINO_RATIO = 10.0**(6.1 - 4.80)
_RBC_PH_GRADIENT = 0.77 * _LN_10  # d(rbc pH)/d(plasma pH) times ln 10 (Rees Eq. 24r).
_HERMITE_TABLE = get_hermite_table()
_EXP = math.exp
# Precomputed fixed-pH 9.90 (non-bicarbonate ceiling) and pH 9.95 (oxygenator domain) factors.
_ALB_990, _PI_990 = buffer_bases(9.90)
_PLASMA_RATIO_990 = _EXP(_LN_10 * (9.90 - 6.1))
_WEAK_FRAC_990 = 1.0 / (1.0 + _PLASMA_BUFFER_RATIO / _PLASMA_RATIO_990)
_BICARB_PLASMA_990_1E6 = _PLASMA_CO2_SOLUBILITY * 1e-6 * _PLASMA_RATIO_990
_RBC_PH_990_SAT0 = 7.19 + 0.77 * (9.90 - 7.4) + 0.031
_RBC_RATIO_990_SAT0 = _EXP(_LN_10 * (_RBC_PH_990_SAT0 - 6.1))
_BICARB_RBC_990_1E6 = _RBC_CO2_SOLUBILITY * 1e-6 * _RBC_RATIO_990_SAT0
_DEOXY_P_990 = _DEOXY_AMINO_RATIO / _RBC_RATIO_990_SAT0
_DEOXY_CARB_990 = (_RBC_CO2_SOLUBILITY * 1e-6 * 0.001 * _RBC_RATIO_990_SAT0) * _DEOXY_CARBAMINO_RATIO
_HB_BASE_PER_MMOL_990_1E6 = (
    4.27 / (1.0 + _DEOXY_P_990)
    + (1.0 + 2.0 * _DEOXY_CARB_990) / (1.0 + _DEOXY_P_990 + _DEOXY_CARB_990)
)
_ALB_995, _PI_995 = buffer_bases(9.95)
_PLASMA_RATIO_995 = _EXP(_LN_10 * (9.95 - 6.1))
_WEAK_FRAC_995 = 1.0 / (1.0 + _PLASMA_BUFFER_RATIO / _PLASMA_RATIO_995)
_PLASMA_BICARB_COEFF_995 = _PLASMA_CO2_SOLUBILITY * _PLASMA_RATIO_995
_RBC_PH_995_BASE = 7.19 + 0.77 * (9.95 - 7.4)


def plasma_bicarbonate(ph: float, pco2: float) -> float:
    if not (math.isfinite(ph) and math.isfinite(pco2)) or pco2 < 0.0:
        raise ValueError("ph and pco2 must be finite with non-negative pco2")
    arg = _LN_10 * (ph - 6.1)
    if arg > 600.0:
        arg = 600.0
    elif arg < -600.0:
        arg = -600.0
    return _PLASMA_CO2_SOLUBILITY * pco2 * _EXP(arg)


def plasma_ph(bicarbonate: float, pco2: float) -> float:
    if not (math.isfinite(bicarbonate) and math.isfinite(pco2)) or bicarbonate <= 0.0 or pco2 <= 0.0:
        raise ValueError("bicarbonate and pco2 must be positive and finite")
    return 6.1 + math.log10(bicarbonate / (_PLASMA_CO2_SOLUBILITY * pco2))


def standard_base_excess(ph: float, bicarbonate: float) -> float:
    if not math.isfinite(ph + bicarbonate):
        if not (math.isfinite(ph) and math.isfinite(bicarbonate)):
            raise ValueError("ph and bicarbonate must be finite")
    return 0.93 * (bicarbonate - 24.4 + 14.83 * (ph - 7.4))


@dataclass(frozen=True, slots=True)
class BloodChemistryState:
    """Equilibrium concentrations per liter of the named fluid or whole blood.

    Oxygen saturation is a fraction. Buffer base is in mEq/L; bicarbonate and
    total CO2 are in mmol/L. Buffer base is distinct from standard base excess.
    """

    ph: float
    rbc_ph: float
    pco2_mmhg: float
    oxygen_saturation: float
    plasma_bicarbonate_mmol_l: float
    rbc_bicarbonate_mmol_l: float
    plasma_buffer_base_meq_l: float
    rbc_buffer_base_meq_l: float
    buffer_base_meq_l: float
    total_co2_mmol_l: float


class Equilibrium(NamedTuple):
    """Concentrations and analytic pH and PCO2 derivatives at one equilibrium."""

    ph: float
    rbc_ph: float
    plasma_bicarbonate: float
    rbc_bicarbonate: float
    plasma_base: float
    rbc_base: float
    buffer_base: float
    total_co2: float
    base_ph: float
    base_co2: float
    content_ph: float
    content_co2: float

    @property
    def co2_capacity(self) -> float:
        """d(total CO2)/dPCO2 at fixed buffer base, mmol/L/mmHg."""
        return self.content_co2 - self.content_ph * self.base_co2 / self.base_ph

    def state(self, pco2: float, saturation: float) -> BloodChemistryState:
        return BloodChemistryState(
            self.ph, self.rbc_ph, pco2, saturation, self.plasma_bicarbonate,
            self.rbc_bicarbonate, self.plasma_base, self.rbc_base,
            self.buffer_base, self.total_co2,
        )


class FluidEquilibrium(NamedTuple):
    """Blood and adjacent extracellular fluid at a common pH and PCO2.

    The adjacent fluid uses the plasma-equivalent extracellular_contents model.
    """

    blood: Equilibrium
    pco2: float


class ContentIterate(NamedTuple):
    """Equilibrium at one iterate and the next damped Newton iterate."""

    blood: Equilibrium
    converged: bool
    ph: float
    pco2: float


def step_fraction(ph: float, ph_change: float, pco2: float, pressure_change: float) -> float:
    """Halve a Newton step until pH stays in the solver range and PCO2 stays positive."""
    fraction = 1.0
    while not (_PH_RANGE[0] <= ph - fraction * ph_change <= _PH_RANGE[1]
               and pco2 - fraction * pressure_change > 0.0):
        fraction *= 0.5
        if fraction < 1e-8:
            raise ValueError("Blood gas contents require pH outside the chemistry range")
    return fraction


def extracellular_contents(ph: float, pco2: float,
                           buffers: PlasmaBuffers | None = None) -> tuple[float, float, float, float]:
    """CO2, buffer base, and base derivatives with respect to pH and PCO2."""
    if not (pco2 > 0.0 and math.isfinite(ph + pco2)):
        if not (math.isfinite(ph) and math.isfinite(pco2) and pco2 > 0.0):
            raise ValueError("ph must be finite and pco2 must be positive and finite")
    dissolved = _PLASMA_CO2_SOLUBILITY * pco2
    p_arg = _LN_10 * (ph - 6.1)
    if p_arg > 600.0:
        p_arg = 600.0
    elif p_arg < -600.0:
        p_arg = -600.0
    plasma_ratio = _EXP(p_arg)
    bicarbonate = dissolved * plasma_ratio
    if buffers is None:
        ratio = _PLASMA_BUFFER_RATIO / plasma_ratio
        inv_weak = 1.0 / (1.0 + ratio)
        weak_base = 23.5 * inv_weak
        weak_ph = _LN_10 * weak_base * ratio * inv_weak
    else:
        weak_base, weak_ph = buffers.contents(ph)
    base_ph = _LN_10 * bicarbonate + weak_ph
    return dissolved + bicarbonate, bicarbonate + weak_base, base_ph, bicarbonate / pco2


def extracellular_nonbicarbonate_ceiling(buffers: PlasmaBuffers | None = None) -> float:
    """Exact extracellular buffer base at the fixed (pH 9.90, PCO2 1e-6) ceiling."""
    if buffers is None:
        weak_base = 23.5 * _WEAK_FRAC_990
    else:
        weak_base = (
            buffers.albumin_g_l * _ALB_990
            + buffers.phosphate_mmol_l * _PI_990
            + buffers.cellular_mmol_l * _WEAK_FRAC_990
        )
    return _BICARB_PLASMA_990_1E6 + weak_base


@dataclass(frozen=True, slots=True)
class BloodChemistry:
    """Plasma and red-cell equilibrium for a fixed blood composition.

    Hemoglobin is in mmol heme equivalents/L whole blood, hematocrit is a
    fraction, and plasma_buffer_mmol_l is the lumped non-bicarbonate buffer.
    The source uses 9.3 mmol/L hemoglobin, hematocrit 9.3/21, and 23.5 mmol/L
    plasma buffer. Other hemoglobin/hematocrit ratios are an extension of its
    fixed red-cell hemoglobin concentration and need separate validation.
    """

    hemoglobin_mmol_l: float
    hematocrit: float
    plasma_buffer_mmol_l: float = 23.5
    plasma_buffers: PlasmaBuffers | None = None
    extracellular_buffers: PlasmaBuffers | None = None
    _hb_rbc: float = field(init=False, repr=False, compare=False)
    _plasma: float = field(init=False, repr=False, compare=False)
    _pb_fast: bool = field(init=False, repr=False, compare=False)
    _pb_alb: float = field(init=False, repr=False, compare=False)
    _pb_phos: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        hb = finite_number("hemoglobin_mmol_l", self.hemoglobin_mmol_l)
        hct = finite_number("hematocrit", self.hematocrit)
        buffer = bounded_number("plasma_buffer_mmol_l", self.plasma_buffer_mmol_l, 0.0)
        if hb <= 0.0:
            raise ValueError("hemoglobin_mmol_l must be greater than zero")
        if not 0.0 < hct < 1.0:
            raise ValueError("hematocrit must be greater than zero and less than one")
        object.__setattr__(self, "hemoglobin_mmol_l", hb)
        object.__setattr__(self, "hematocrit", hct)
        object.__setattr__(self, "plasma_buffer_mmol_l", buffer)
        object.__setattr__(self, "_hb_rbc", hb / hct)
        object.__setattr__(self, "_plasma", 1.0 - hct)
        pb = self.plasma_buffers
        if pb is not None and pb.cellular_mmol_l == 0.0:
            object.__setattr__(self, "_pb_fast", True)
            object.__setattr__(self, "_pb_alb", pb.albumin_g_l)
            object.__setattr__(self, "_pb_phos", pb.phosphate_mmol_l)
        else:
            object.__setattr__(self, "_pb_fast", False)
            object.__setattr__(self, "_pb_alb", 0.0)
            object.__setattr__(self, "_pb_phos", 0.0)

    def equilibrate(
        self, *, ph: float, pco2_mmhg: float, oxygen_saturation: float,
    ) -> BloodChemistryState:
        """Calculate contents and buffer base from plasma pH, PCO2, and saturation."""
        ph = bounded_number("ph", ph, *_PH_RANGE)
        pco2, saturation = self._gas_inputs(pco2_mmhg, oxygen_saturation)
        return self.evaluate(ph, pco2, saturation).state(pco2, saturation)

    def solve_ph(
        self, *, pco2_mmhg: float, oxygen_saturation: float, buffer_base_meq_l: float,
        initial_ph: float = 7.4,
    ) -> BloodChemistryState:
        """Solve pH at a specified whole-blood buffer base and gas state.

        Holding buffer base constant describes an acute respiratory disturbance
        for this fixed composition. Strong-acid addition reduces buffer base.
        initial_ph is a numerical starting point and does not change the result.
        """
        pco2, saturation = self._gas_inputs(pco2_mmhg, oxygen_saturation)
        target = finite_number("buffer_base_meq_l", buffer_base_meq_l)
        ph = bounded_number("initial_ph", initial_ph, *_PH_RANGE)
        return self.solve(pco2, saturation, target, ph).state(pco2, saturation)

    def solve(self, pco2_mmhg: float, oxygen_saturation: float, buffer_base_meq_l: float,
              initial_ph: float = 7.4) -> Equilibrium:
        """solve_ph without input checks or public state, for inner loops.

        PCO2 must be positive, saturation a fraction, and initial_ph within 5.0 to 10.0.
        """
        ph = initial_ph
        low, high = _PH_RANGE
        for _ in range(32):
            equilibrium = self.evaluate(ph, pco2_mmhg, oxygen_saturation)
            residual = equilibrium.buffer_base - buffer_base_meq_l
            if abs(residual) < _CONTENT_TOLERANCE:
                return equilibrium
            if residual > 0.0:
                high = ph
            else:
                low = ph
            candidate = ph - residual / equilibrium.base_ph
            # Evaluate a numerical search boundary when Newton reaches it, so
            # inclusive endpoint solutions do not approach it by bisection.
            candidate = max(_PH_RANGE[0], min(_PH_RANGE[1], candidate))
            if candidate == ph:
                break
            ph = candidate if low <= candidate <= high else (low + high) / 2.0
        raise ValueError("buffer_base_meq_l requires a pH outside the solver range 5.0 to 10.0")

    def solve_contents(self, co2: float, base: float, saturation: float,
                       pco2: float, ph: float, extracellular_ratio: float = 0.0) -> FluidEquilibrium:
        """Invert conserved CO2 and base per liter of blood plus adjacent fluid.

        Contacted extracellular fluid shares the aliquot's pH and PCO2 at equilibrium.
        """
        if not (
            math.isfinite(co2)
            and math.isfinite(base)
            and math.isfinite(saturation)
            and math.isfinite(pco2)
            and math.isfinite(ph)
            and math.isfinite(extracellular_ratio)
        ):
            raise ValueError("solve_contents inputs must be finite")
        if pco2 <= 0.0 or extracellular_ratio < 0.0:
            raise ValueError("pco2 must be positive and extracellular_ratio non-negative")
        sat = max(0.0, min(1.0, saturation))
        ph = max(_PH_RANGE[0], min(_PH_RANGE[1], ph))
        for _ in range(24):
            iterate = self.iterate_contents(co2, base, sat, pco2, ph, extracellular_ratio)
            if iterate.converged:
                return FluidEquilibrium(iterate.blood, iterate.pco2)
            ph, pco2 = iterate.ph, iterate.pco2
        raise RuntimeError("Blood gas content solve did not converge")

    def iterate_contents(self, co2: float, base: float, saturation: float,
                         pco2: float, ph: float, extracellular_ratio: float = 0.0) -> ContentIterate:
        """One damped Newton step of solve_contents, for solves coupled to saturation."""
        blood = self.evaluate(ph, pco2, saturation)
        if not extracellular_ratio:
            carbon_residual = blood.total_co2 - co2
            base_residual = blood.buffer_base - base
            if max(abs(carbon_residual), abs(base_residual)) < _CONTENT_TOLERANCE:
                return ContentIterate(blood, True, ph, pco2)
            b_ph, b_p, c_ph, c_p = blood.base_ph, blood.base_co2, blood.content_ph, blood.content_co2
        else:
            fluid_co2, fluid_base, fluid_ph, fluid_pco2 = extracellular_contents(
                ph, pco2, self.extracellular_buffers,
            )
            # Residuals per liter of blood plus fluid keep the tolerance independent of aliquot size.
            blood_weight = 1.0 / (1.0 + extracellular_ratio)
            fluid_weight = extracellular_ratio * blood_weight
            carbon_residual = blood_weight * (blood.total_co2 - co2) + fluid_weight * fluid_co2
            base_residual = blood_weight * (blood.buffer_base - base) + fluid_weight * fluid_base
            if max(abs(carbon_residual), abs(base_residual)) < _CONTENT_TOLERANCE:
                return ContentIterate(blood, True, ph, pco2)
            b_ph = blood_weight * blood.base_ph + fluid_weight * fluid_ph
            b_p = blood_weight * blood.base_co2 + fluid_weight * fluid_pco2
            c_ph = blood_weight * blood.content_ph + fluid_weight * _LN_10 * fluid_pco2 * pco2
            c_p = blood_weight * blood.content_co2 + fluid_weight * fluid_co2 / pco2
        determinant = b_ph * c_p - b_p * c_ph
        ph_change = (base_residual * c_p - carbon_residual * b_p) / determinant
        pressure_change = (carbon_residual * b_ph - base_residual * c_ph) / determinant
        fraction = step_fraction(ph, ph_change, pco2, pressure_change)
        new_ph = ph - fraction * ph_change
        new_pco2 = pco2 - fraction * pressure_change
        if fraction == 1.0 and abs(ph_change) < 2e-6 and abs(pressure_change) < 2e-4:
            # Quadratic Newton error and Bohr-Haldane shift are below _CONTENT_TOLERANCE;
            # evaluate at (new_ph, new_pco2) so all compartment bases and bicarbonates stay exact.
            return ContentIterate(self.evaluate(new_ph, new_pco2, saturation), True, new_ph, new_pco2)
        return ContentIterate(blood, False, new_ph, new_pco2)

    def iterate_contents_fast(
        self, co2: float, base: float, saturation: float, pco2: float, ph: float,
    ) -> tuple[bool, float, float, float]:
        """Lightweight single-compartment Newton step returning (converged, ph, pco2, plasma_hco3)."""
        total_co2, buffer_base, b_ph, b_p, c_ph, c_p, bicarb_p = self._evaluate_newton(ph, pco2, saturation)
        carbon_residual = total_co2 - co2
        base_residual = buffer_base - base
        if -_CONTENT_TOLERANCE < carbon_residual < _CONTENT_TOLERANCE and -_CONTENT_TOLERANCE < base_residual < _CONTENT_TOLERANCE:
            return True, ph, pco2, bicarb_p
        determinant = b_ph * c_p - b_p * c_ph
        ph_change = (base_residual * c_p - carbon_residual * b_p) / determinant
        pressure_change = (carbon_residual * b_ph - base_residual * c_ph) / determinant
        new_ph = ph - ph_change
        new_pco2 = pco2 - pressure_change
        if 5.0 <= new_ph <= 10.0 and new_pco2 > 0.0:
            if -2e-6 < ph_change < 2e-6 and -2e-4 < pressure_change < 2e-4:
                new_hco3 = _PLASMA_CO2_SOLUBILITY * new_pco2 * _EXP(_LN_10 * (new_ph - 6.1))
                return True, new_ph, new_pco2, new_hco3
            return False, new_ph, new_pco2, bicarb_p
        fraction = step_fraction(ph, ph_change, pco2, pressure_change)
        return False, ph - fraction * ph_change, pco2 - fraction * pressure_change, bicarb_p

    def solve_contents_fast(
        self, co2: float, base: float, saturation: float,
        pco2: float, ph: float, extracellular_ratio: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Fast solve_contents returning (ph, pco2, total_co2, buffer_base) without wrapper allocations."""
        sat = 0.0 if saturation <= 0.0 else (1.0 if saturation >= 1.0 else saturation)
        ph = _PH_RANGE[0] if ph < _PH_RANGE[0] else (_PH_RANGE[1] if ph > _PH_RANGE[1] else ph)
        ext_bufs = self.extracellular_buffers
        eval_newton = self._evaluate_newton
        if not extracellular_ratio:
            for _ in range(24):
                total_co2, buffer_base, b_ph, b_p, c_ph, c_p, _ = eval_newton(ph, pco2, sat)
                carbon_residual = total_co2 - co2
                base_residual = buffer_base - base
                if -_CONTENT_TOLERANCE < carbon_residual < _CONTENT_TOLERANCE and -_CONTENT_TOLERANCE < base_residual < _CONTENT_TOLERANCE:
                    return ph, pco2, total_co2, buffer_base
                determinant = b_ph * c_p - b_p * c_ph
                ph_change = (base_residual * c_p - carbon_residual * b_p) / determinant
                pressure_change = (carbon_residual * b_ph - base_residual * c_ph) / determinant
                new_ph = ph - ph_change
                new_pco2 = pco2 - pressure_change
                if 5.0 <= new_ph <= 10.0 and new_pco2 > 0.0:
                    if -2e-6 < ph_change < 2e-6 and -2e-4 < pressure_change < 2e-4:
                        fin_co2, fin_base, _, _, _, _, _ = eval_newton(new_ph, new_pco2, sat)
                        return new_ph, new_pco2, fin_co2, fin_base
                    ph, pco2 = new_ph, new_pco2
                else:
                    fraction = step_fraction(ph, ph_change, pco2, pressure_change)
                    ph -= fraction * ph_change
                    pco2 -= fraction * pressure_change
            raise RuntimeError("Blood gas content solve did not converge")
        blood_weight = 1.0 / (1.0 + extracellular_ratio)
        fluid_weight = extracellular_ratio * blood_weight
        for _ in range(24):
            total_co2, buffer_base, bb_ph, bb_p, cc_ph, cc_p, _ = eval_newton(ph, pco2, sat)
            fluid_co2, fluid_base, fluid_ph, fluid_pco2 = extracellular_contents(ph, pco2, ext_bufs)
            carbon_residual = blood_weight * (total_co2 - co2) + fluid_weight * fluid_co2
            base_residual = blood_weight * (buffer_base - base) + fluid_weight * fluid_base
            if -_CONTENT_TOLERANCE < carbon_residual < _CONTENT_TOLERANCE and -_CONTENT_TOLERANCE < base_residual < _CONTENT_TOLERANCE:
                return ph, pco2, total_co2, buffer_base
            b_ph = blood_weight * bb_ph + fluid_weight * fluid_ph
            b_p = blood_weight * bb_p + fluid_weight * fluid_pco2
            c_ph = blood_weight * cc_ph + fluid_weight * _LN_10 * fluid_pco2 * pco2
            c_p = blood_weight * cc_p + fluid_weight * fluid_co2 / pco2
            determinant = b_ph * c_p - b_p * c_ph
            ph_change = (base_residual * c_p - carbon_residual * b_p) / determinant
            pressure_change = (carbon_residual * b_ph - base_residual * c_ph) / determinant
            new_ph = ph - ph_change
            new_pco2 = pco2 - pressure_change
            if 5.0 <= new_ph <= 10.0 and new_pco2 > 0.0:
                if -2e-6 < ph_change < 2e-6 and -2e-4 < pressure_change < 2e-4:
                    fin_co2, fin_base, _, _, _, _, _ = eval_newton(new_ph, new_pco2, sat)
                    return new_ph, new_pco2, fin_co2, fin_base
                ph, pco2 = new_ph, new_pco2
            else:
                fraction = step_fraction(ph, ph_change, pco2, pressure_change)
                ph -= fraction * ph_change
                pco2 -= fraction * pressure_change
        raise RuntimeError("Blood gas content solve did not converge")

    def _evaluate_newton(
        self, ph: float, pco2: float, saturation: float,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Core Rees 2010 evaluation returning (total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, bicarb_plasma)."""
        rbc_ph = 7.19 + 0.77 * (ph - 7.4) + 0.031 * (1.0 - saturation)
        co2_plasma = _PLASMA_CO2_SOLUBILITY * pco2
        co2_rbc = _RBC_CO2_SOLUBILITY * pco2
        exp_fn = _EXP
        if -200.0 <= ph <= 200.0:
            plasma_ratio = exp_fn(_LN_10 * (ph - 6.1))
            rbc_ratio = exp_fn(_LN_10 * (rbc_ph - 6.1))
        else:
            p_arg = _LN_10 * (ph - 6.1)
            r_arg = _LN_10 * (rbc_ph - 6.1)
            plasma_ratio = exp_fn(-600.0 if p_arg < -600.0 else (600.0 if p_arg > 600.0 else p_arg))
            rbc_ratio = exp_fn(-600.0 if r_arg < -600.0 else (600.0 if r_arg > 600.0 else r_arg))
        bicarbonate_plasma = co2_plasma * plasma_ratio
        bicarbonate_rbc = co2_rbc * rbc_ratio
        if self._pb_fast and 5.0 <= ph < 10.0:
            scaled = (ph - 5.0) * 250.0
            idx = int(scaled)
            t = scaled - idx
            a0, a1, a2, a3, p0, p1, p2, p3 = _HERMITE_TABLE[idx]
            alb = ((a3 * t + a2) * t + a1) * t + a0
            alb_ph = ((3.0 * a3 * t + 2.0 * a2) * t + a1) * 250.0
            pi = ((p3 * t + p2) * t + p1) * t + p0
            pi_ph = ((3.0 * p3 * t + 2.0 * p2) * t + p1) * 250.0
            pb_alb = self._pb_alb
            pb_phos = self._pb_phos
            weak_base = pb_alb * alb + pb_phos * pi
            weak_ph = pb_alb * alb_ph + pb_phos * pi_ph
        elif self.plasma_buffers is not None:
            weak_base, weak_ph = self.plasma_buffers.contents(ph)
        else:
            weak_ratio = _PLASMA_BUFFER_RATIO / plasma_ratio
            inv_weak = 1.0 / (1.0 + weak_ratio)
            weak_base = self.plasma_buffer_mmol_l * inv_weak
            weak_ph = _LN_10 * weak_base * weak_ratio * inv_weak
        hb_rbc = self._hb_rbc
        dissolved_rbc = co2_rbc * 0.001 * rbc_ratio
        inv_rbc_ratio = 1.0 / rbc_ratio
        oxy_hb = hb_rbc * saturation
        oxy_proton = _OXY_AMINO_RATIO * inv_rbc_ratio
        oxy_carbamino = dissolved_rbc * _OXY_CARBAMINO_RATIO
        inv_oxy_den = 1.0 / (1.0 + oxy_proton + oxy_carbamino)
        oxy_amino = oxy_hb * inv_oxy_den
        oxy_carb = oxy_amino * oxy_carbamino
        inv_oxy_p = 1.0 / (1.0 + oxy_proton)
        oxy_side = oxy_hb * inv_oxy_p
        deoxy_hb = hb_rbc * (1.0 - saturation)
        deoxy_proton = _DEOXY_AMINO_RATIO * inv_rbc_ratio
        deoxy_carbamino = dissolved_rbc * _DEOXY_CARBAMINO_RATIO
        inv_deoxy_den = 1.0 / (1.0 + deoxy_proton + deoxy_carbamino)
        deoxy_amino = deoxy_hb * inv_deoxy_den
        deoxy_carb = deoxy_amino * deoxy_carbamino
        inv_deoxy_p = 1.0 / (1.0 + deoxy_proton)
        deoxy_side = deoxy_hb * inv_deoxy_p
        amino_base = oxy_amino + deoxy_amino
        carbamino = oxy_carb + deoxy_carb
        side_chain_base = oxy_side + deoxy_side
        oxy_carb_den = oxy_carb * inv_oxy_den
        deoxy_carb_den = deoxy_carb * inv_deoxy_den
        amino_ph = _RBC_PH_GRADIENT * (
            oxy_amino * (oxy_proton - oxy_carbamino) * inv_oxy_den
            + deoxy_amino * (deoxy_proton - deoxy_carbamino) * inv_deoxy_den
        )
        carb_base_term = oxy_carb_den * (1.0 + 2.0 * oxy_proton) + deoxy_carb_den * (1.0 + 2.0 * deoxy_proton)
        carbamino_ph = _RBC_PH_GRADIENT * carb_base_term
        side_chain_ph = _RBC_PH_GRADIENT * (
            oxy_side * oxy_proton * inv_oxy_p + deoxy_side * deoxy_proton * inv_deoxy_p
        )
        inv_pco2 = 1.0 / pco2
        carbamino_co2 = (
            oxy_carb_den * (1.0 + oxy_proton) + deoxy_carb_den * (1.0 + deoxy_proton)
        ) * inv_pco2
        hct = self.hematocrit
        plasma = self._plasma
        buffer_base = (
            plasma * (bicarbonate_plasma + weak_base)
            + hct * (bicarbonate_rbc + 4.27 * side_chain_base + amino_base + 2.0 * carbamino)
        )
        total_co2 = (
            plasma * (co2_plasma + bicarbonate_plasma)
            + hct * (co2_rbc + bicarbonate_rbc + carbamino)
        )
        bicarb_p_ph = _LN_10 * bicarbonate_plasma
        bicarb_r_ph = _RBC_PH_GRADIENT * bicarbonate_rbc
        base_ph = (
            plasma * (bicarb_p_ph + weak_ph)
            + hct * (bicarb_r_ph + 4.27 * side_chain_ph + amino_ph + 2.0 * carbamino_ph)
        )
        base_co2 = (
            plasma * (_PLASMA_CO2_SOLUBILITY * plasma_ratio)
            + hct * (_RBC_CO2_SOLUBILITY * rbc_ratio + carb_base_term * inv_pco2)
        )
        content_ph = plasma * bicarb_p_ph + hct * (bicarb_r_ph + carbamino_ph)
        content_co2 = (
            plasma * (_PLASMA_CO2_SOLUBILITY * (1.0 + plasma_ratio))
            + hct * (_RBC_CO2_SOLUBILITY * (1.0 + rbc_ratio) + carbamino_co2)
        )
        return total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, bicarbonate_plasma

    @staticmethod
    def _gas_inputs(pco2_mmhg: float, oxygen_saturation: float) -> tuple[float, float]:
        pco2 = finite_number("pco2_mmhg", pco2_mmhg)
        if pco2 <= 0.0:
            raise ValueError("pco2_mmhg must be greater than zero")
        saturation = bounded_number("oxygen_saturation", oxygen_saturation, 0.0, 1.0)
        return pco2, saturation

    def evaluate(self, ph: float, pco2: float, saturation: float) -> Equilibrium:
        """Concentrations and pH and PCO2 derivatives at a given pH, without input checks."""
        # Fig. 1, Eq. 24r: desaturation shifts the plasma/red-cell pH relation.
        rbc_ph = 7.19 + 0.77 * (ph - 7.4) + 0.031 * (1.0 - saturation)
        co2_plasma = _PLASMA_CO2_SOLUBILITY * pco2
        co2_rbc = _RBC_CO2_SOLUBILITY * pco2
        exp_fn = _EXP
        if -200.0 <= ph <= 200.0:
            plasma_ratio = exp_fn(_LN_10 * (ph - 6.1))
            rbc_ratio = exp_fn(_LN_10 * (rbc_ph - 6.1))
        else:
            p_arg = _LN_10 * (ph - 6.1)
            r_arg = _LN_10 * (rbc_ph - 6.1)
            plasma_ratio = exp_fn(-600.0 if p_arg < -600.0 else (600.0 if p_arg > 600.0 else p_arg))
            rbc_ratio = exp_fn(-600.0 if r_arg < -600.0 else (600.0 if r_arg > 600.0 else r_arg))
        bicarbonate_plasma = co2_plasma * plasma_ratio
        bicarbonate_rbc = co2_rbc * rbc_ratio
        if self._pb_fast and 5.0 <= ph < 10.0:
            scaled = (ph - 5.0) * 250.0
            idx = int(scaled)
            t = scaled - idx
            a0, a1, a2, a3, p0, p1, p2, p3 = _HERMITE_TABLE[idx]
            alb = ((a3 * t + a2) * t + a1) * t + a0
            alb_ph = ((3.0 * a3 * t + 2.0 * a2) * t + a1) * 250.0
            pi = ((p3 * t + p2) * t + p1) * t + p0
            pi_ph = ((3.0 * p3 * t + 2.0 * p2) * t + p1) * 250.0
            pb_alb = self._pb_alb
            pb_phos = self._pb_phos
            weak_base = pb_alb * alb + pb_phos * pi
            weak_ph = pb_alb * alb_ph + pb_phos * pi_ph
        elif self.plasma_buffers is not None:
            weak_base, weak_ph = self.plasma_buffers.contents(ph)
        else:
            weak_ratio = _PLASMA_BUFFER_RATIO / plasma_ratio
            inv_weak = 1.0 / (1.0 + weak_ratio)
            weak_base = self.plasma_buffer_mmol_l * inv_weak
            weak_ph = _LN_10 * weak_base * weak_ratio * inv_weak

        hb_rbc = self._hb_rbc
        # Oxygenated and deoxygenated Hb have different H+ and CO2 affinities.
        # The carbamino equilibrium uses dissolved CO2 in mol/L.
        dissolved_rbc = co2_rbc * 0.001 * rbc_ratio
        inv_rbc_ratio = 1.0 / rbc_ratio
        oxy_hb = hb_rbc * saturation
        oxy_proton = _OXY_AMINO_RATIO * inv_rbc_ratio
        oxy_carbamino = dissolved_rbc * _OXY_CARBAMINO_RATIO
        inv_oxy_den = 1.0 / (1.0 + oxy_proton + oxy_carbamino)
        oxy_amino = oxy_hb * inv_oxy_den
        oxy_carb = oxy_amino * oxy_carbamino
        inv_oxy_p = 1.0 / (1.0 + oxy_proton)
        oxy_side = oxy_hb * inv_oxy_p
        deoxy_hb = hb_rbc * (1.0 - saturation)
        deoxy_proton = _DEOXY_AMINO_RATIO * inv_rbc_ratio
        deoxy_carbamino = dissolved_rbc * _DEOXY_CARBAMINO_RATIO
        inv_deoxy_den = 1.0 / (1.0 + deoxy_proton + deoxy_carbamino)
        deoxy_amino = deoxy_hb * inv_deoxy_den
        deoxy_carb = deoxy_amino * deoxy_carbamino
        inv_deoxy_p = 1.0 / (1.0 + deoxy_proton)
        deoxy_side = deoxy_hb * inv_deoxy_p

        amino_base = oxy_amino + deoxy_amino
        carbamino = oxy_carb + deoxy_carb
        side_chain_base = oxy_side + deoxy_side
        oxy_carb_den = oxy_carb * inv_oxy_den
        deoxy_carb_den = deoxy_carb * inv_deoxy_den
        amino_ph = _RBC_PH_GRADIENT * (
            oxy_amino * (oxy_proton - oxy_carbamino) * inv_oxy_den
            + deoxy_amino * (deoxy_proton - deoxy_carbamino) * inv_deoxy_den
        )
        carb_base_term = oxy_carb_den * (1.0 + 2.0 * oxy_proton) + deoxy_carb_den * (1.0 + 2.0 * deoxy_proton)
        carbamino_ph = _RBC_PH_GRADIENT * carb_base_term
        side_chain_ph = _RBC_PH_GRADIENT * (
            oxy_side * oxy_proton * inv_oxy_p + deoxy_side * deoxy_proton * inv_deoxy_p
        )
        inv_pco2 = 1.0 / pco2
        carbamino_co2 = (
            oxy_carb_den * (1.0 + oxy_proton) + deoxy_carb_den * (1.0 + deoxy_proton)
        ) * inv_pco2

        plasma_base = bicarbonate_plasma + weak_base
        # Eq. 4br: each carbamino group contributes two buffer-base equivalents.
        rbc_base = bicarbonate_rbc + 4.27 * side_chain_base + amino_base + 2.0 * carbamino
        hct = self.hematocrit
        plasma = self._plasma
        buffer_base = plasma * plasma_base + hct * rbc_base
        total_co2 = (
            plasma * (co2_plasma + bicarbonate_plasma)
            + hct * (co2_rbc + bicarbonate_rbc + carbamino)
        )
        bicarb_p_ph = _LN_10 * bicarbonate_plasma
        bicarb_r_ph = _RBC_PH_GRADIENT * bicarbonate_rbc
        base_ph = (
            plasma * (bicarb_p_ph + weak_ph)
            + hct * (bicarb_r_ph + 4.27 * side_chain_ph + amino_ph + 2.0 * carbamino_ph)
        )
        base_co2 = (
            plasma * (_PLASMA_CO2_SOLUBILITY * plasma_ratio)
            + hct * (_RBC_CO2_SOLUBILITY * rbc_ratio + carb_base_term * inv_pco2)
        )
        content_ph = plasma * bicarb_p_ph + hct * (bicarb_r_ph + carbamino_ph)
        content_co2 = (
            plasma * (_PLASMA_CO2_SOLUBILITY * (1.0 + plasma_ratio))
            + hct * (_RBC_CO2_SOLUBILITY * (1.0 + rbc_ratio) + carbamino_co2)
        )
        return Equilibrium(
            ph, rbc_ph, bicarbonate_plasma, bicarbonate_rbc, plasma_base, rbc_base,
            buffer_base, total_co2, base_ph, base_co2, content_ph, content_co2,
        )

    def nonbicarbonate_ceiling(self) -> float:
        """Exact whole-blood buffer base at the fixed (pH 9.90, PCO2 1e-6, sat 0.0) ceiling."""
        if self._pb_fast:
            weak_base = self._pb_alb * _ALB_990 + self._pb_phos * _PI_990
        elif self.plasma_buffers is not None:
            pb = self.plasma_buffers
            weak_base = (
                pb.albumin_g_l * _ALB_990
                + pb.phosphate_mmol_l * _PI_990
                + pb.cellular_mmol_l * _WEAK_FRAC_990
            )
        else:
            weak_base = self.plasma_buffer_mmol_l * _WEAK_FRAC_990
        return (
            self._plasma * (_BICARB_PLASMA_990_1E6 + weak_base)
            + self.hematocrit * _BICARB_RBC_990_1E6
            + self.hemoglobin_mmol_l * _HB_BASE_PER_MMOL_990_1E6
        )

    def buffer_base_at_ph995(self, pco2: float, saturation: float) -> float:
        """Whole-blood buffer base at pH 9.95 for oxygenator domain checks."""
        if self._pb_fast:
            weak_base = self._pb_alb * _ALB_995 + self._pb_phos * _PI_995
        elif self.plasma_buffers is not None:
            pb = self.plasma_buffers
            weak_base = (
                pb.albumin_g_l * _ALB_995
                + pb.phosphate_mmol_l * _PI_995
                + pb.cellular_mmol_l * _WEAK_FRAC_995
            )
        else:
            weak_base = self.plasma_buffer_mmol_l * _WEAK_FRAC_995
        plasma_base = _PLASMA_BICARB_COEFF_995 * pco2 + weak_base
        rbc_ph = _RBC_PH_995_BASE + 0.031 * (1.0 - saturation)
        rbc_ratio = _EXP(_LN_10 * (rbc_ph - 6.1))
        co2_rbc = _RBC_CO2_SOLUBILITY * pco2
        bicarbonate_rbc = co2_rbc * rbc_ratio
        dissolved_rbc = co2_rbc * 0.001 * rbc_ratio
        inv_rbc_ratio = 1.0 / rbc_ratio
        hb_rbc = self._hb_rbc
        oxy_hb = hb_rbc * saturation
        oxy_proton = _OXY_AMINO_RATIO * inv_rbc_ratio
        oxy_carbamino = dissolved_rbc * _OXY_CARBAMINO_RATIO
        oxy_amino = oxy_hb / (1.0 + oxy_proton + oxy_carbamino)
        oxy_side = oxy_hb / (1.0 + oxy_proton)
        deoxy_hb = hb_rbc * (1.0 - saturation)
        deoxy_proton = _DEOXY_AMINO_RATIO * inv_rbc_ratio
        deoxy_carbamino = dissolved_rbc * _DEOXY_CARBAMINO_RATIO
        deoxy_amino = deoxy_hb / (1.0 + deoxy_proton + deoxy_carbamino)
        deoxy_side = deoxy_hb / (1.0 + deoxy_proton)
        rbc_base = (
            bicarbonate_rbc
            + 4.27 * (oxy_side + deoxy_side)
            + (oxy_amino + deoxy_amino)
            + 2.0 * (oxy_amino * oxy_carbamino + deoxy_amino * deoxy_carbamino)
        )
        return self._plasma * plasma_base + self.hematocrit * rbc_base
