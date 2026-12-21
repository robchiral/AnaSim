"""Body water, electrolytes, protein, calcium binding, and renal net acid balance."""

import math
from dataclasses import dataclass

from anasim.core.utils import (
    advance_arterial_lag,
    clamp,
    clamp01,
    clamp_finite,
    commit_arterial_step,
    hill_function,
)
from anasim.patient.domain import finite_number

from .blood_chemistry import (
    _MMHG_PER_KPA,
    plasma_bicarbonate,
    plasma_ph,
    standard_base_excess,
)
from .plasma_buffers import PlasmaBuffers


@dataclass(frozen=True, slots=True)
class FluidComposition:
    """Concentrations per liter of fluid or packed-cell supernatant."""

    sodium: float
    potassium: float
    chloride: float
    calcium: float = 0.0
    magnesium: float = 0.0
    phosphate: float = 0.0
    albumin: float = 0.0  # g/L
    lactate: float = 0.0
    citrate: float = 0.0
    acetate: float = 0.0
    gluconate: float = 0.0
    l_lactate_fraction: float = 1.0
    carbon: float = 0.0  # Bicarbonate plus dissolved CO2
    glucose: float = 0.0  # mmol/L

    @property
    def sid(self) -> float:
        return (self.sodium + self.potassium + 2.0 * (self.calcium + self.magnesium)
                - self.chloride - self.lactate - 3.0 * self.citrate
                - self.acetate - self.gluconate)


@dataclass(slots=True)
class PendingBloodSync:
    """Accumulated vascular, carbon, and buffer transfers awaiting respiratory sync."""

    retention_factor: float = 1.0
    transfused_cells_l: float = 0.0
    retained_cells_l: float = 0.0
    transfused_rbc_co2_mmol: float = 0.0
    retained_rbc_co2_mmol: float = 0.0
    carbon_mmol: float = 0.0
    blood_carbon_in_mmol: float = 0.0
    blood_carbon_retained_mmol: float = 0.0
    blood_base_in_meq: float = 0.0
    blood_base_retained_meq: float = 0.0
    infuse_base_meq: float = 0.0
    water_shift_total_l: float = 0.0
    water_shift_retained_l: float = 0.0
    albumin_shift_total_g: float = 0.0
    albumin_shift_retained_g: float = 0.0
    blood_urine_l: float = 0.0
    bled_base_est_meq: float = 0.0

    def bleed(self, keep: float, bled_base_est: float) -> None:
        self.bled_base_est_meq += bled_base_est
        self.retention_factor *= keep
        self.retained_cells_l *= keep
        self.retained_rbc_co2_mmol *= keep
        self.blood_carbon_retained_mmol *= keep
        self.blood_base_retained_meq *= keep
        self.water_shift_retained_l *= keep
        self.albumin_shift_retained_g *= keep
        self.blood_urine_l *= keep

    def is_empty(self) -> bool:
        return (
            self.retention_factor == 1.0
            and self.transfused_cells_l == 0.0
            and self.retained_cells_l == 0.0
            and self.transfused_rbc_co2_mmol == 0.0
            and self.retained_rbc_co2_mmol == 0.0
            and self.carbon_mmol == 0.0
            and self.blood_carbon_in_mmol == 0.0
            and self.blood_carbon_retained_mmol == 0.0
            and self.blood_base_in_meq == 0.0
            and self.blood_base_retained_meq == 0.0
            and self.infuse_base_meq == 0.0
            and self.water_shift_total_l == 0.0
            and self.water_shift_retained_l == 0.0
            and self.albumin_shift_total_g == 0.0
            and self.albumin_shift_retained_g == 0.0
            and self.blood_urine_l == 0.0
            and self.bled_base_est_meq == 0.0
        )

    def reset(self) -> None:
        self.retention_factor = 1.0
        self.transfused_cells_l = 0.0
        self.retained_cells_l = 0.0
        self.transfused_rbc_co2_mmol = 0.0
        self.retained_rbc_co2_mmol = 0.0
        self.carbon_mmol = 0.0
        self.blood_carbon_in_mmol = 0.0
        self.blood_carbon_retained_mmol = 0.0
        self.blood_base_in_meq = 0.0
        self.blood_base_retained_meq = 0.0
        self.infuse_base_meq = 0.0
        self.water_shift_total_l = 0.0
        self.water_shift_retained_l = 0.0
        self.albumin_shift_total_g = 0.0
        self.albumin_shift_retained_g = 0.0
        self.blood_urine_l = 0.0
        self.bled_base_est_meq = 0.0


# A 3-week-old SAGM unit (Rabcuka 2025, Table 3): pH 6.5 and CO2 13.0 kPa, with
# supernatant potassium 38, lactate 22.5, and glucose 21.8 mmol/L. Sodium is the
# additive's 150 mmol/L less the potassium gained, and chloride balances bicarbonate.
# Citrate is 1.32 mmol per 300 mL unit.
STORED_BLOOD_PH = 6.5
STORED_BLOOD_PCO2 = 13.0 * _MMHG_PER_KPA
STORED_BLOOD_SO2 = 0.60
DEFAULT_PRBC_STORAGE_DAYS = 21.0
PRBC_STORAGE_DAYS_RANGE = (1.0, 42.0)
_STORED_BICARBONATE = plasma_bicarbonate(STORED_BLOOD_PH, STORED_BLOOD_PCO2)
_STORED_CITRATE = 1.32 / 0.135
_STORED_BLOOD_CL = 116.0 + 38.0 + 1.0 - 22.5 - 3.0 * _STORED_CITRATE - _STORED_BICARBONATE
_GLUCOSE_MMOL_PER_G = 1000.0 / 180.16

# Rabcuka 2025 Table 3 SAGM PRBC storage lesion trajectory (Days 2, 7, 21, 35, 42):
# K+, glucose, lactate, and Day 21 pH/PCO2 match Table 3 directly; off-Day-21 pH and
# PCO2 follow a smooth monotonic calibration across the 2-42 day window.
_PRBC_STORAGE_GRID = (
    # (days, K mmol/L, glucose mmol/L, lactate mmol/L, pH, PCO2 kPa)
    (2.0, 4.4, 29.9, 7.0, 6.98, 7.8),
    (7.0, 17.2, 26.7, 13.0, 6.79, 10.6),
    (21.0, 38.0, 21.8, 22.5, 6.50, 13.0),
    (35.0, 50.5, 18.5, 28.3, 6.39, 15.0),
    (42.0, 55.0, 17.1, 30.3, 6.35, 15.6),
)


def prbc_storage_dpg_fraction(storage_days: float) -> float:
    """Remaining RBC 2,3-DPG fraction (0-1) vs storage age (Bennett-Guerrero 2007)."""
    days = clamp(finite_number("storage_days", storage_days), PRBC_STORAGE_DAYS_RANGE[0], PRBC_STORAGE_DAYS_RANGE[1])
    return math.exp(-0.28 * max(0.0, days - 1.0))


def prbc_composition(storage_days: float = DEFAULT_PRBC_STORAGE_DAYS) -> tuple[FluidComposition, float, float, float]:
    """Return (supernatant FluidComposition, pH, PCO2 mmHg, 2,3-DPG fraction) for SAGM PRBCs."""
    days = clamp(finite_number("storage_days", storage_days), PRBC_STORAGE_DAYS_RANGE[0], PRBC_STORAGE_DAYS_RANGE[1])
    dpg = prbc_storage_dpg_fraction(days)
    if abs(days - DEFAULT_PRBC_STORAGE_DAYS) <= 1e-6:
        return FLUID_COMPOSITIONS["blood"], STORED_BLOOD_PH, STORED_BLOOD_PCO2, dpg
    if days <= _PRBC_STORAGE_GRID[0][0]:
        _, k, gluc, lac, ph, pco2_kpa = _PRBC_STORAGE_GRID[0]
    elif days >= _PRBC_STORAGE_GRID[-1][0]:
        _, k, gluc, lac, ph, pco2_kpa = _PRBC_STORAGE_GRID[-1]
    else:
        for idx in range(len(_PRBC_STORAGE_GRID) - 1):
            d0, k0, g0, l0, ph0, p0 = _PRBC_STORAGE_GRID[idx]
            d1, k1, g1, l1, ph1, p1 = _PRBC_STORAGE_GRID[idx + 1]
            if d0 <= days <= d1:
                t = (days - d0) / (d1 - d0)
                k = k0 + t * (k1 - k0)
                gluc = g0 + t * (g1 - g0)
                lac = l0 + t * (l1 - l0)
                ph = ph0 + t * (ph1 - ph0)
                pco2_kpa = p0 + t * (p1 - p0)
                break
    pco2_mmhg = pco2_kpa * _MMHG_PER_KPA
    hco3 = plasma_bicarbonate(ph, pco2_mmhg)
    na = 154.0 - k
    # Total bag Cl- (supernatant + RBC) is conserved across storage age in a sealed SAGM unit:
    # Band-3 Cl-/HCO3- exchange rapidly returns intracellular RBC Cl- to plasma upon in-vivo
    # pH 7.4 re-equilibration, so net Cl- and post-metabolism BE stay invariant across storage age.
    cl = _STORED_BLOOD_CL
    comp = FluidComposition(
        na,
        k,
        cl,
        magnesium=0.5,
        phosphate=1.0,
        lactate=lac,
        citrate=_STORED_CITRATE,
        carbon=hco3 * (1.0 + 10.0 ** (6.1 - ph)),
        glucose=gluc,
    )
    return comp, ph, pco2_mmhg, dpg


FLUID_COMPOSITIONS = {
    "crystalloid": FluidComposition(130.0, 4.0, 109.0, calcium=1.5, lactate=28.0, l_lactate_fraction=0.5),
    # Plasma-Lyte A / 148 (Chowdhury 2012; Davies 2011; Weinberg 2018):
    # Na 140, K 5, Mg 1.5 mmol/L (3 mEq/L), Cl 98, acetate 27, gluconate 23 mmol/L; in-bag SID = 0.
    "plasmalyte": FluidComposition(
        140.0, 5.0, 98.0, calcium=0.0, magnesium=1.5, acetate=27.0, gluconate=23.0,
    ),
    "saline": FluidComposition(154.0, 0.0, 154.0),
    "colloid": FluidComposition(145.0, 0.0, 132.0, albumin=50.0),
    "blood": FluidComposition(
        116.0, 38.0, _STORED_BLOOD_CL,
        magnesium=0.5, phosphate=1.0, lactate=22.5, citrate=_STORED_CITRATE,
        carbon=_STORED_BICARBONATE * (1.0 + 10.0**(6.1 - STORED_BLOOD_PH)),
        glucose=21.8,
    ),
    # Citrate-anticoagulated plasma products (Ewalenko 1986; Dzik and Kirkley 1988):
    # ~19-20 mmol/L citrate (~5 mmol per 250 mL FFP/platelet unit, ~4x SAGM PRBC citrate),
    # elevated sodium from trisodium citrate, and ~33 g/L diluted donor albumin.
    "ffp": FluidComposition(
        168.0, 3.5, 84.0, calcium=1.85, magnesium=0.7, phosphate=3.0,
        albumin=33.0, lactate=2.0, citrate=20.3, carbon=18.0, glucose=29.7,
    ),
    "platelets": FluidComposition(
        168.0, 3.6, 85.0, calcium=1.85, magnesium=0.7, phosphate=3.0,
        albumin=33.0, lactate=4.0, citrate=19.0, carbon=16.0, glucose=25.0,
    ),
    "cryoprecipitate": FluidComposition(
        168.0, 3.5, 84.0, calcium=1.85, magnesium=0.7, phosphate=3.0,
        albumin=33.0, lactate=2.0, citrate=20.0, carbon=17.0, glucose=25.0,
    ),
    "d5w": FluidComposition(0.0, 0.0, 0.0, glucose=50.0 * _GLUCOSE_MMOL_PER_G),
    "d10w": FluidComposition(0.0, 0.0, 0.0, glucose=100.0 * _GLUCOSE_MMOL_PER_G),
    "d50w": FluidComposition(0.0, 0.0, 0.0, glucose=500.0 * _GLUCOSE_MMOL_PER_G),
    # 8.4% NaHCO3 (1.0 M = 1 mEq/mL Na+ and HCO3-, 2000 mOsm/L); extracellular
    # buffer-base distribution grounded in 7.5% human data (Singer 1955).
    "bicarbonate": FluidComposition(1000.0, 0.0, 0.0, carbon=1000.0),
    "lipid": FluidComposition(0.0, 0.0, 0.0),
    # Calcium-free, lactate-free cardioplegia crystalloid carriers; net KCl and MgSO4
    # are supplied separately from CardioplegiaController without double-counting.
    "cardioplegia_buckberg": FluidComposition(140.0, 0.0, 116.0, carbon=24.0),
    "cardioplegia_del_nido": FluidComposition(140.0, 0.0, 122.0, carbon=18.0),
}
_IONS = ("sodium", "potassium", "chloride", "calcium", "magnesium", "phosphate")
_STRONG_UNMIXED_IONS = ("sodium", "potassium", "chloride")
_PARKED_SOLUTE_ATTRS = (
    ("glucose_mmol", "ecf"),
    ("citrate_mmol", "cit"),
    ("d_lactate_mmol", "lac"),
    ("acetate_mmol", "ecf"),
    ("gluconate_mmol", "ecf"),
    ("calcium_unmixed_mmol", "central_ca"),
    ("_mgso4_ecf_mmol", "ecf"),
    ("exogenous_calcium_mmol", "ecf"),
    ("_lysed_k_mmol", "ecf"),
    ("_exo_k_load_mmol", "ecf"),
    ("_sux_k_efflux_mmol", "ecf"),
    ("stored_rbc_acid_mmol", "rbc"),
)
_STRONG_ION_MIXING_TAU_S = 90.0  # Intravascular-to-interstitial strong-ion equilibration (Liskaser 2000, 2009)
_IONIZED_CALCIUM = 1.2  # mmol/L at pH 7.4
# Fitted to serum citrate against ionized calcium in Bolan 2001 (Fig. 2A); the
# effective constant includes magnesium competition for citrate.
_CITRATE_KD = 1.74  # mmol/L
# Ansari 2025: V1 10.9 L, V2 16.5 L, distribution 1.25 L/min, clearance 0.183 L/min.
# Their fractions and rate constants are applied to the model's extracellular volume.
_CALCIUM_CENTRAL_FRACTION = 10.9 / (10.9 + 16.5)
_CALCIUM_MIXING_PER_MIN = 1.25 * (1.0 / 10.9 + 1.0 / 16.5)
_CALCIUM_CLEARANCE_PER_MIN = 0.183 / (10.9 + 16.5)

# Lu and Nightingale 2000, Brookfield 2016, and Du 2019: IV MgSO4 2-cpt disposition
# (Vc ~0.22 L/kg, Vdss ~0.37-0.44 L/kg, 100% renal elimination). Anchored so non-pregnant
# CL ~4.8 L/h (70 kg lean), healthy term pregnancy hyperfiltration (1.327x) gives ~5.9 L/h
# (Css ~2.1-2.2 mmol/L at 2 g/h; Brookfield 2016: 5.88 L/h, 5.1 mg/dL), and preeclamptic
# renal impairment (rf ~0.65 -> CL ~3.8 L/h, Css ~2.9 mmol/L; Brookfield 2016: 3.98 L/h,
# Du 2019: 3.72 L/h at 85 kg/SCr 0.8) accumulates sharply at rf <= 0.50 (SCr >= 1.2).
_MAGNESIUM_RESTING = 0.8  # mmol/L
_MAGNESIUM_CENTRAL_FRACTION = 0.72
_MAGNESIUM_MIXING_PER_MIN = 0.08
_MAGNESIUM_PERI_EXCHANGE_PER_MIN = 0.010  # Q ~3.9-4.6 L/h (Du 2019: 3.66 L/h at 85 kg)
_MAGNESIUM_CLEARANCE_L_MIN_70KG = 0.080  # 4.8 L/h non-pregnant -> 5.9-6.4 L/h healthy pregnancy

# Plasma-Lyte organic anion disposition (Davies 2011; Weinberg 2018; Chaussard 2020; Hadimioglu 2008):
# Acetate oxidizes rapidly (~300 mmol/h healthy capacity, predominantly extrahepatic/muscle),
# while gluconate is ~80% excreted unchanged in urine (electroneutral anion loss, zero alkalinization)
# and ~20% slowly metabolized (t1/2 ~2.0-2.4 h in normal renal function) with weak 1:1 Ca2+ binding.
_ACETATE_CENTRAL_FRACTION = 0.52
_ACETATE_MIXING_PER_MIN = 0.22
_GLUCONATE_CENTRAL_FRACTION = 0.40
_GLUCONATE_MIXING_PER_MIN = 0.055
_GLUCONATE_CA_KD = 38.0  # mmol/L effective weak Ca2+-gluconate binding constant
_LN10_044 = 0.44 * math.log(10.0)
_EXP = math.exp


def _albumin_binding(albumin_g_l: float, ph: float) -> float:
    """Albumin-bound per free calcium; Thode 1983 bounds the pH dependence."""
    if ph == 7.4:
        return albumin_g_l / 42.0
    safe_ph = clamp_finite(ph, 5.0, 9.5, 7.4)
    return albumin_g_l / 42.0 * _EXP(_LN10_044 * (safe_ph - 7.4))


def _solve_citrate_ca_free(total: float, a: float, cit_conc: float) -> float:
    """Solve a * x^2 + (Kd * a + cit_conc - total) * x - Kd * total = 0 without overflow."""
    if total <= 0.0:
        return 0.0
    if cit_conc <= 0.0:
        return total / a
    b = _CITRATE_KD * a + cit_conc - total
    if abs(b) > 1e100 or total > 1e100:
        scale = max(abs(b), total)
        bs = b / scale
        ts = total / scale
        rad = math.sqrt(bs * bs + 4.0 * a * (_CITRATE_KD / scale) * ts)
        if bs >= 0.0:
            return 2.0 * _CITRATE_KD * ts / (bs + rad)
        return scale * (rad - bs) / (2.0 * a)
    rad = math.sqrt(b * b + 4.0 * a * _CITRATE_KD * total)
    if b >= 0.0:
        return 2.0 * _CITRATE_KD * total / (b + rad)
    return (rad - b) / (2.0 * a)


class FluidBalance:
    """Well-mixed extracellular solutes, with albumin tracked separately in plasma and interstitium.

    Buffer base is the conserved charge budget shared with gas transport. Cells
    exchange water to match tonicity and exchange potassium for an equal amount
    of sodium.
    """

    def __init__(self, weight: float, blood_volume_ml: float, red_cell_volume_ml: float,
                 resting_ph: float = 7.4, extracellular_water: float = 1.0,
                 excess_fat_kg: float = 0.0, baseline_glucose_mg_dl: float = 90.0):
        for name, val in (
            ("weight", weight),
            ("blood_volume_ml", blood_volume_ml),
            ("red_cell_volume_ml", red_cell_volume_ml),
            ("resting_ph", resting_ph),
            ("extracellular_water", extracellular_water),
            ("excess_fat_kg", excess_fat_kg),
            ("baseline_glucose_mg_dl", baseline_glucose_mg_dl),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite")
        weight = float(weight)
        blood_volume_ml = float(blood_volume_ml)
        red_cell_volume_ml = float(red_cell_volume_ml)
        resting_ph = float(resting_ph)
        extracellular_water = float(extracellular_water)
        excess_fat_kg = float(excess_fat_kg)
        baseline_glucose_mg_dl = float(baseline_glucose_mg_dl)
        if weight <= 0.0 or blood_volume_ml <= 0.0 or extracellular_water <= 0.0 or baseline_glucose_mg_dl <= 0.0:
            raise ValueError("weight, blood_volume_ml, extracellular_water, and baseline_glucose_mg_dl must be positive")
        if red_cell_volume_ml < 0.0 or red_cell_volume_ml >= blood_volume_ml:
            raise ValueError("red_cell_volume_ml must satisfy 0 <= red_cell_volume_ml < blood_volume_ml")
        if excess_fat_kg < 0.0 or not (5.0 <= resting_ph <= 9.0):
            raise ValueError("excess_fat_kg must be non-negative and resting_ph must be between 5 and 9")
        self.weight = weight
        self.plasma_l = (blood_volume_ml - red_cell_volume_ml) / 1000.0
        self.initial_plasma_l = self.plasma_l
        self.red_cells_l = red_cell_volume_ml / 1000.0
        # Adipose tissue has a much higher ECW/ICW ratio and lower total water
        # than lean mass (Waki 1991); parameterize excess adipose above BMI 25 at
        # 11% ECW and 3% ICW so normal-BMI patients (excess_fat_kg = 0) are unchanged.
        fat_kg = max(0.0, min(weight * 0.75, excess_fat_kg))
        base_mass = weight - fat_kg
        self.lean_mass_kg = base_mass
        base_ecf = (0.2 * base_mass + 0.11 * fat_kg) * extracellular_water
        self.ecf_l = max(base_ecf, self.plasma_l + 0.1 * base_mass + 0.05 * fat_kg)
        self.initial_ecf_l = self.ecf_l
        self._ca_central_ratio = _CALCIUM_CENTRAL_FRACTION * self.initial_ecf_l / max(1e-3, self.initial_plasma_l)
        self._lactate_extra_l = 0.3 * self.initial_ecf_l
        self.amounts = {"sodium": 140.0 * self.ecf_l, "potassium": 4.0 * self.ecf_l,
                        "chloride": 104.0 * self.ecf_l, "calcium": 0.0,
                        "magnesium": 0.8 * self.ecf_l, "phosphate": self.ecf_l}
        self.glucose_mmol = (baseline_glucose_mg_dl / 18.016) * self.ecf_l
        self.plasma_albumin_g = 42.0 * self.plasma_l
        self.interstitial_albumin_g = 14.0 * self.interstitial_l
        # Plasma-equivalent buffer (23.5 mmol/L, Rees 2010) across twice the blood
        # volume (Wooten 2010) stays as a fixed cellular pool; interstitial protein
        # alone is too weak for the whole-body CO2 responses of Brackett 1965 and Arbus 1969.
        self.cell_buffer_mmol = 23.5 * 2.0 * blood_volume_ml / 1000.0
        self.citrate_mmol = 0.0
        self.acetate_mmol = 0.0
        self.acetate_unmixed_mmol = 0.0
        self.gluconate_mmol = 0.0
        self.gluconate_unmixed_mmol = 0.0
        self._mgso4_ecf_mmol = 0.0
        self._mgso4_peri_mmol = 0.0
        self.calcium_unmixed_mmol = 0.0
        self._parked_plasma_l: float = 0.0
        self._parked_rbc_l: float = 0.0
        self._parked_alb_g: float = 0.0
        self._parked_dpg: float = 1.0
        self._parked_solutes: dict[str, float] = {}
        self._parked_snapshot: tuple[float, ...] | None = None
        self._parked_base_meq: float = 0.0
        self._discarded_parked_base_est_meq: float = 0.0
        self._strong_ion_unmixed: dict[str, float] = {ion: 0.0 for ion in _STRONG_UNMIXED_IONS}
        self.amounts["calcium"] = self.ecf_l * self._total_calcium(_IONIZED_CALCIUM, 7.4)
        self.ph = self.resting_ph = resting_ph
        self._ica_cache_key: tuple[float, ...] | None = None
        self._ica_cache_val: float = 0.0
        self._ica_prev_key: tuple[float, ...] | None = None
        self._ica_prev_val: float = 0.0
        self.calcium_set_point = self.ionized_calcium(resting_ph)
        self.icf_l = 0.4 * base_mass + 0.03 * fat_kg
        self.cell_k_mmol = 140.0 * self.icf_l
        self.cell_na_mmol = 10.0 * self.icf_l
        self.exogenous_calcium_mmol = 0.0
        self.pending_calcium_mmol = 0.0
        self.magnesium_unmixed_mmol = 0.0
        self.magnesium_peripheral_mmol = 0.0
        self.pending_magnesium_mmol = 0.0
        self._mg_push_tau_s = 60.0
        self._circulation = 1.0
        self._arterial_synced = True
        self._arterial_na = self._last_central_na = 140.0
        self._arterial_k = self._last_central_k = 4.0
        self._arterial_cl = self._last_central_cl = 104.0
        self._arterial_mg = self._last_central_mg = _MAGNESIUM_RESTING
        self._arterial_acetate = self._last_central_acetate = 0.0
        self._arterial_gluconate = self._last_central_gluconate = 0.0
        self._arterial_citrate = self._last_central_citrate = 0.0
        self._arterial_ica = self._last_central_ica = self.calcium_set_point
        self._arterial_ica_ph = resting_ph
        init_ecf_alb = (self.plasma_albumin_g + self.interstitial_albumin_g) / self.ecf_l
        self._arterial_alb = self._last_central_alb = init_ecf_alb
        self._arterial_plasma_alb = self._last_central_plasma_alb = 42.0
        self._arterial_phosphate = self._last_central_phosphate = 1.0
        self._arterial_dpg = self._last_central_dpg = 1.0
        self._pre_partitioned_free_water_l = 0.0
        self._cell_solute = self.icf_l * self._extracellular_solute() / self.ecf_l
        self.d_lactate_mmol = 0.0
        self.infused_l_lactate_mmol = 0.0
        self.stored_rbc_acid_mmol = 0.0
        self.rbc_23dpg_fraction = 1.0
        self.metabolized_organic_carbon_mmol = 0.0
        self.base_meq = 0.0
        self.donor_rbc_base_meq_l = 0.0
        self.donor_rbc_normal_base_meq_l = 0.0
        self._donor_rbc_co2_default = 0.0
        self._donor_chem = None
        self.blood_base_meq_l = 0.0
        self.renal_base_meq = 0.0
        self.net_acid_excretion_mmol = 0.0
        self.fixed_acid_mmol = 0.0
        self.bicarbonate_excreted_mmol = 0.0
        self.urine_pending_l = 0.0
        self._blood_sync = PendingBloodSync()
        self._spare_blood_sync = PendingBloodSync()
        self._running_blood_base_meq: float | None = None
        self.lactate_loss_pending_l = 0.0
        self._lysed_k_mmol = 0.0
        self._exo_k_load_mmol = 0.0
        self._sux_k_efflux_mmol = 0.0
        self._ca_push_tau_s = 5.0
        self._resting_hco3_key: tuple[float, float] | None = None
        self._resting_hco3: float = 0.0

    @property
    def active_ecf_l(self) -> float:
        """Active patient extracellular fluid volume excluding isolated CPB circuit plasma (L)."""
        v = self.ecf_l - self._parked_plasma_l
        return v if v > 1e-3 else 1e-3

    @property
    def _central_strong_ion_vol_l(self) -> float:
        """Acute central distribution volume for strong-ion mixing (~blood volume, Liskaser 2000)."""
        ecf = self.active_ecf_l
        bv = self.active_plasma_l + self.active_red_cells_l
        return ecf if ecf < bv else bv

    @property
    def interstitial_l(self) -> float:
        return self.ecf_l - self.plasma_l

    @property
    def citrate_volume_l(self) -> float:
        return self.active_ecf_l + 0.1 * self.lean_mass_kg

    @property
    def lactate_volume_l(self) -> float:
        return self.active_ecf_l + self._lactate_extra_l

    def concentration(self, ion: str) -> float:
        ecf = self.ecf_l - self._parked_plasma_l
        if ecf < 1e-3:
            ecf = 1e-3
        base = self.amounts[ion] / ecf
        if ion in _STRONG_UNMIXED_IONS:
            unmixed = self._strong_ion_unmixed[ion]
            if unmixed != 0.0:
                p = self.plasma_l - self._parked_plasma_l
                if p < 1e-3:
                    p = 1e-3
                r = self.red_cells_l - self._parked_rbc_l
                bv = p + (r if r > 0.0 else 0.0)
                vc = ecf if ecf < bv else bv
                val = base + unmixed / vc
                return val if val > 0.0 else 0.0
        return base

    @staticmethod
    def _rescale_ica(
        val: float, from_ph: float, to_ph: float, alb: float, glu: float, cit_conc: float = 0.0,
    ) -> float:
        if abs(to_ph - from_ph) < 1e-9 or val <= 0.0:
            return val
        glu_bind = glu / _GLUCONATE_CA_KD
        a_from = 1.0 + _albumin_binding(alb, from_ph) + glu_bind
        a_to = 1.0 + _albumin_binding(alb, to_ph) + glu_bind
        if cit_conc <= 0.0:
            return val * (a_from / a_to)
        total = val * a_from + cit_conc * val / (_CITRATE_KD + val)
        return _solve_citrate_ca_free(total, a_to, cit_conc)

    @property
    def arterial_sodium(self) -> float:
        """Arterial-sample sodium (mmol/L); frozen during zero-flow arrest."""
        if self._arterial_synced:
            val = self.concentration("sodium")
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_na, self._last_central_na, self.concentration("sodium"), self._circulation,
            ),
        )

    @property
    def arterial_potassium(self) -> float:
        """Arterial-sample potassium (mmol/L); frozen during zero-flow arrest and lags tissue efflux during low flow."""
        if self._arterial_synced:
            val = self.concentration("potassium")
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_k, self._last_central_k, self.concentration("potassium"), self._circulation,
            ),
        )

    @property
    def arterial_chloride(self) -> float:
        """Arterial-sample chloride (mmol/L); frozen during zero-flow arrest."""
        if self._arterial_synced:
            val = self.concentration("chloride")
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_cl, self._last_central_cl, self.concentration("chloride"), self._circulation,
            ),
        )

    def serum_magnesium(self) -> float:
        """Serum magnesium (mmol/L), including central bolus pass not yet mixed across ECF."""
        ecf = self.active_ecf_l
        base = self.amounts["magnesium"] / ecf
        if self.magnesium_unmixed_mmol <= 0.0:
            return base
        return base + self.magnesium_unmixed_mmol / (_MAGNESIUM_CENTRAL_FRACTION * ecf)

    @property
    def arterial_magnesium(self) -> float:
        """Arterial-sample magnesium (mmol/L); frozen during zero-flow arrest."""
        if self._arterial_synced:
            val = self.serum_magnesium()
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_mg, self._last_central_mg, self.serum_magnesium(), self._circulation,
            ),
        )

    @property
    def plasma_acetate(self) -> float:
        """Plasma acetate (mmol/L), including central pass not yet mixed across ECF."""
        if self.acetate_mmol <= 0.0 and self.acetate_unmixed_mmol <= 0.0:
            return 0.0
        ecf = self.active_ecf_l
        if ecf <= 0.0:
            return 0.0
        return (
            self.acetate_mmol / ecf
            + self.acetate_unmixed_mmol / (_ACETATE_CENTRAL_FRACTION * ecf)
        )

    @property
    def arterial_acetate(self) -> float:
        """Arterial-sample acetate (mmol/L); frozen during zero-flow arrest."""
        if self._arterial_synced:
            val = self.plasma_acetate
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_acetate, self._last_central_acetate, self.plasma_acetate, self._circulation,
            ),
        )

    @property
    def plasma_gluconate(self) -> float:
        """Plasma gluconate (mmol/L), including central pass not yet mixed across ECF."""
        if self.gluconate_mmol <= 0.0 and self.gluconate_unmixed_mmol <= 0.0:
            return 0.0
        ecf = self.active_ecf_l
        if ecf <= 0.0:
            return 0.0
        return (
            self.gluconate_mmol / ecf
            + self.gluconate_unmixed_mmol / (_GLUCONATE_CENTRAL_FRACTION * ecf)
        )

    @property
    def arterial_gluconate(self) -> float:
        """Arterial-sample gluconate (mmol/L); frozen during zero-flow arrest."""
        if self._arterial_synced:
            val = self.plasma_gluconate
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_gluconate, self._last_central_gluconate, self.plasma_gluconate, self._circulation,
            ),
        )

    @property
    def arterial_rbc_23dpg_fraction(self) -> float:
        """Arterial-sample RBC 2,3-DPG fraction (0-1); frozen during zero-flow arrest."""
        if self._arterial_synced:
            return clamp01(self.rbc_23dpg_fraction)
        return clamp01(
            commit_arterial_step(
                self._arterial_dpg, self._last_central_dpg, self.rbc_23dpg_fraction, self._circulation,
            ),
        )

    @property
    def arterial_plasma_albumin_g_l(self) -> float:
        """Arterial-sample plasma albumin (g/L); frozen during zero-flow arrest."""
        if self._arterial_synced:
            val = self.plasma_albumin_g_l
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_plasma_alb,
                self._last_central_plasma_alb,
                self.plasma_albumin_g_l,
                self._circulation,
            ),
        )

    @property
    def arterial_phosphate(self) -> float:
        """Arterial-sample phosphate (mmol/L); frozen during zero-flow arrest."""
        if self._arterial_synced:
            val = self.amounts["phosphate"] / self.active_ecf_l
            return val if val > 0.0 else 0.0
        return max(
            0.0,
            commit_arterial_step(
                self._arterial_phosphate,
                self._last_central_phosphate,
                self.concentration("phosphate"),
                self._circulation,
            ),
        )

    def arterial_ionized_calcium(self, ph: float) -> float:
        """Arterial-sample ionized calcium (mmol/L); frozen during zero-flow arrest and lags peripheral infusion during low flow."""
        eff_ph = ph if math.isfinite(ph) else self.ph
        if self._arterial_synced:
            val = self.ionized_calcium(eff_ph)
            return val if val > 0.0 else 0.0
        art_base = self._rescale_ica(
            self._arterial_ica, self._arterial_ica_ph, eff_ph, self._arterial_alb, self._arterial_gluconate,
            self._arterial_citrate,
        )
        last_base = self._rescale_ica(
            self._last_central_ica, self._arterial_ica_ph, eff_ph, self._last_central_alb, self._last_central_gluconate,
            self._last_central_citrate,
        )
        return max(0.0, commit_arterial_step(art_base, last_base, self.ionized_calcium(eff_ph), self._circulation))

    def arterial_ionized_calcium_pair(self, ph: float) -> tuple[float, float]:
        """Return (arterial_ionized_calcium(ph), arterial_ionized_calcium(resting_ph)) sharing cache."""
        eff_ph = clamp_finite(ph, 5.0, 9.5, self.ph)
        if self._arterial_synced:
            ica = self.ionized_calcium(eff_ph)
            ica_pos = ica if ica > 0.0 else 0.0
            if abs(eff_ph - self.resting_ph) < 1e-9:
                return ica_pos, ica_pos
            ica_rest = self.ionized_calcium(self.resting_ph)
            return ica_pos, (ica_rest if ica_rest > 0.0 else 0.0)
        return self.arterial_ionized_calcium(eff_ph), self.arterial_ionized_calcium(self.resting_ph)

    def _extracellular_solute(self) -> float:
        return 2.0 * (self.amounts["sodium"] + self.amounts["potassium"]) + self.glucose_mmol

    @property
    def _central_ca_vol_l(self) -> float:
        ecf = self.active_ecf_l
        v_ca = self.active_plasma_l * self._ca_central_ratio
        if v_ca < 1e-3:
            v_ca = 1e-3
        return ecf if ecf < v_ca else v_ca

    def _equilibrate_cell_water(self, fraction: float = 1.0) -> float:
        # Water crosses cell membranes until tonicity matches; return the
        # intravascular plasma share (mL) for hemodynamic volume synchronization.
        frac = clamp01(fraction)
        if frac <= 0.0:
            return 0.0
        active_ecf = self.active_ecf_l
        solute = self._extracellular_solute()
        water = active_ecf + self.icf_l
        moved = (water * solute / (solute + self._cell_solute) - active_ecf) * frac
        if moved == 0.0:
            return 0.0
        u_map = self._strong_ion_unmixed
        has_unm = bool(u_map["sodium"] or u_map["potassium"] or u_map["chloride"])
        vc0 = self._central_strong_ion_vol_l if has_unm else 0.0
        vca0 = self._central_ca_vol_l if self.calcium_unmixed_mmol > 0.0 else 0.0
        plasma_share = self.active_plasma_l / active_ecf if active_ecf > 0.0 else 0.0
        self.ecf_l += moved
        self.icf_l -= moved
        e1 = self.active_ecf_l
        if has_unm and active_ecf > 0.0 and e1 > 0.0 and vc0 > 0.0:
            vc1 = self._central_strong_ion_vol_l
            scale_u = (vc1 / vc0) * (active_ecf / e1)
            for ion in _STRONG_UNMIXED_IONS:
                u_val = u_map[ion]
                if abs(u_val) > 1e-9:
                    u_map[ion] = u_val * scale_u
        if self.calcium_unmixed_mmol > 0.0 and active_ecf > 0.0 and e1 > 0.0 and vca0 > 0.0:
            self.calcium_unmixed_mmol *= (self._central_ca_vol_l / vca0) * (active_ecf / e1)
        plasma_moved = moved
        if moved < 0.0 and self._pre_partitioned_free_water_l > 0.0:
            # Pre-partitioned extravascular free water (e.g. 20% lipid emulsion ICF share)
            # feeds ICF uptake directly without double-draining plasma.
            from_isf = min(-moved, self._pre_partitioned_free_water_l)
            self._pre_partitioned_free_water_l -= from_isf
            plasma_moved = moved + from_isf
        elif moved > 0.0 and self._pre_partitioned_free_water_l > 0.0:
            self._pre_partitioned_free_water_l = 0.0
        return plasma_moved * plasma_share * 1000.0

    @property
    def active_plasma_l(self) -> float:
        v = self.plasma_l - self._parked_plasma_l
        return v if v > 1e-3 else 1e-3

    @property
    def active_red_cells_l(self) -> float:
        v = self.red_cells_l - self._parked_rbc_l
        return v if v > 0.0 else 0.0

    @property
    def active_plasma_albumin_g(self) -> float:
        v = self.plasma_albumin_g - self._parked_alb_g
        return v if v > 0.0 else 0.0

    @property
    def plasma_albumin_g_l(self) -> float:
        return self.active_plasma_albumin_g / self.active_plasma_l

    def consume_parked_base_est_meq(self) -> float:
        """Return and clear the estimated base removed during parked CPB circuit discard."""
        val = self._discarded_parked_base_est_meq
        self._discarded_parked_base_est_meq = 0.0
        return val

    def park_isolated_circuit(self, vol_ml: float, rbc_ml: float) -> None:
        """Isolate clamped CPB circuit plasma, RBCs, albumin, and ECF solutes from patient pools."""
        if not (math.isfinite(vol_ml) and math.isfinite(rbc_ml)) or vol_ml <= 1e-6:
            return
        if self._parked_plasma_l > 1e-9 or self._parked_rbc_l > 1e-9:
            return
        rbc_l = clamp(rbc_ml / 1000.0, 0.0, self.red_cells_l)
        plasma_l = clamp(max(0.0, vol_ml - rbc_ml) / 1000.0, 0.0, max(0.0, self.plasma_l - 1e-3))
        if plasma_l <= 1e-9 and rbc_l <= 1e-9:
            return
        ecf_before = self.active_ecf_l
        ecf_after = max(1e-3, ecf_before - plasma_l)
        active_plasma_after = max(1e-3, self.active_plasma_l - plasma_l)
        active_rbc_after = max(0.0, self.active_red_cells_l - rbc_l)
        vc_before = self._central_strong_ion_vol_l
        vc_after = min(ecf_after, max(active_plasma_after, active_plasma_after + active_rbc_after))
        park_blood_l = plasma_l + rbc_l
        alb_conc = self.plasma_albumin_g / self.plasma_l if self.plasma_l > 0.0 else 42.0
        ecf_frac = clamp01(plasma_l / ecf_before) if ecf_before > 0.0 else 0.0
        rbc_frac = clamp01(rbc_l / self.red_cells_l) if self.red_cells_l > 1e-9 else 0.0
        cit_frac = clamp01(plasma_l / self.citrate_volume_l) if self.citrate_volume_l > 0.0 else 0.0
        lac_frac = clamp01(plasma_l / self.lactate_volume_l) if self.lactate_volume_l > 0.0 else 0.0
        snap_ph = self.ph
        snap_ecf_alb = (self.active_plasma_albumin_g + self.interstitial_albumin_g) / max(1e-3, ecf_before)
        snap_gl = self.plasma_gluconate
        snap_cit = self.citrate_mmol / self.citrate_volume_l if self.citrate_mmol > 0.0 else 0.0
        snap_na = float(self.concentration("sodium"))
        snap_k = float(self.concentration("potassium"))
        snap_cl = float(self.concentration("chloride"))
        parked_snapshot = (
            float(self.ionized_calcium(snap_ph)),
            float(snap_ph),
            float(snap_ecf_alb),
            float(snap_gl),
            float(snap_cit),
            float(self.serum_magnesium()),
            float((self.glucose_mmol / max(1e-3, ecf_before)) * 18.016),
            float(self.rbc_23dpg_fraction),
            snap_na,
            snap_k,
            snap_cl,
        )
        mixed_free = self._ionized_calcium_mixed(self.ph)
        mixed_plasma_ca = (
            mixed_free * (1.0 + _albumin_binding(alb_conc, self.ph) + self._gluconate_binding())
            + self._citrate_calcium(mixed_free)
        )
        parked_ca = min(self.amounts["calcium"], plasma_l * mixed_plasma_ca)
        v_ca0 = self._central_ca_vol_l
        v_ca1 = min(ecf_after, max(1e-3, active_plasma_after * self._ca_central_ratio))
        central_ca_frac = min(1.0, max(0.0, plasma_l / v_ca0)) if v_ca0 > 0.0 else 1.0
        extra_unmixed_ca = 0.0
        parked_u_ca = 0.0
        if self.calcium_unmixed_mmol > 0.0 and v_ca0 > 0.0:
            extra_unmixed_ca = min(
                plasma_l * (self.calcium_unmixed_mmol / v_ca0),
                max(0.0, self.amounts["calcium"] - parked_ca),
            )
            parked_u_ca = extra_unmixed_ca
            ca_after = max(0.0, self.amounts["calcium"] - parked_ca - extra_unmixed_ca)
            u_ca_after = (
                0.0
                if ca_after <= 1e-9
                else min(
                    self.calcium_unmixed_mmol,
                    max(0.0, v_ca1 * (self.calcium_unmixed_mmol / v_ca0 + extra_unmixed_ca / ecf_after)),
                )
            )
        else:
            u_ca_after = 0.0
        c_mg = self.serum_magnesium()
        park_mg = min(self.amounts["magnesium"], plasma_l * c_mg)
        mg_after = max(0.0, self.amounts["magnesium"] - park_mg)
        u_mg_before = self.magnesium_unmixed_mmol
        extra_unmixed_mg = max(0.0, park_mg - self.amounts["magnesium"] * ecf_frac)
        u_mg_after = (
            0.0
            if (u_mg_before <= 1e-9 or mg_after <= 1e-9)
            else min(
                u_mg_before,
                max(0.0, _MAGNESIUM_CENTRAL_FRACTION * ecf_after * (c_mg - mg_after / ecf_after)),
            )
        )
        c_ac = self.plasma_acetate
        park_ac = min(self.acetate_mmol, plasma_l * c_ac)
        ac_after = max(0.0, self.acetate_mmol - park_ac)
        u_ac_before = self.acetate_unmixed_mmol
        u_ac_after = (
            0.0
            if (u_ac_before <= 1e-9 or ac_after <= 1e-9)
            else min(
                u_ac_before,
                max(0.0, _ACETATE_CENTRAL_FRACTION * ecf_after * (c_ac - ac_after / ecf_after)),
            )
        )
        c_gl = self.plasma_gluconate
        park_gl = min(self.gluconate_mmol, plasma_l * c_gl)
        gl_after = max(0.0, self.gluconate_mmol - park_gl)
        u_gl_before = self.gluconate_unmixed_mmol
        u_gl_after = (
            0.0
            if (u_gl_before <= 1e-9 or gl_after <= 1e-9)
            else min(
                u_gl_before,
                max(0.0, _GLUCONATE_CENTRAL_FRACTION * ecf_after * (c_gl - gl_after / ecf_after)),
            )
        )
        parked: dict[str, float] = {}
        for ion in _IONS:
            if ion == "calcium":
                park_amt = parked_ca + extra_unmixed_ca
            elif ion == "magnesium":
                park_amt = park_mg
            elif ion in _STRONG_UNMIXED_IONS:
                c_ecf = self.amounts[ion] / ecf_before
                u_before = self._strong_ion_unmixed[ion]
                c_p = c_ecf + (u_before / vc_before if (u_before != 0.0 and vc_before > 0.0) else 0.0)
                park_u = (
                    clamp01(park_blood_l / vc_before) * u_before
                    if (u_before != 0.0 and vc_before > 0.0)
                    else 0.0
                )
                park_mixed = plasma_l * c_ecf
                park_amt = clamp(park_mixed + park_u, 0.0, self.amounts[ion])
                amt_after = max(0.0, self.amounts[ion] - park_amt)
                if abs(u_before) > 1e-9:
                    u_after = vc_after * (c_p - amt_after / ecf_after)
                    if abs(u_after) < 1e-9:
                        u_after = 0.0
                else:
                    u_after = 0.0
                self._strong_ion_unmixed[ion] = u_after
                parked[f"u_ion_{ion}"] = park_amt - park_mixed
                parked[f"ion_{ion}"] = park_mixed
                self.amounts[ion] = amt_after
                continue
            else:
                park_amt = self.amounts[ion] * ecf_frac
            parked[f"ion_{ion}"] = park_amt
            self.amounts[ion] = max(0.0, self.amounts[ion] - park_amt)
        self.magnesium_unmixed_mmol = u_mg_after
        self.acetate_unmixed_mmol = u_ac_after
        self.gluconate_unmixed_mmol = u_gl_after
        park_fracs = {
            "ecf": ecf_frac,
            "cit": cit_frac,
            "lac": lac_frac,
            "central_ca": central_ca_frac,
            "rbc": rbc_frac,
        }
        for attr, frac_key in _PARKED_SOLUTE_ATTRS:
            cur_val = float(getattr(self, attr))
            if attr == "calcium_unmixed_mmol":
                parked[attr] = parked_u_ca
                self.calcium_unmixed_mmol = u_ca_after
                continue
            if attr == "_mgso4_ecf_mmol":
                p_val = min(cur_val, cur_val * ecf_frac + extra_unmixed_mg)
                parked[attr] = p_val
                setattr(self, attr, max(0.0, cur_val - p_val))
                continue
            if attr == "acetate_mmol":
                parked[attr] = park_ac
                self.acetate_mmol = ac_after
                continue
            if attr == "gluconate_mmol":
                parked[attr] = park_gl
                self.gluconate_mmol = gl_after
                continue
            p_val = cur_val * park_fracs[frac_key]
            if attr == "exogenous_calcium_mmol" and extra_unmixed_ca > 0.0:
                p_val = min(cur_val, p_val + extra_unmixed_ca)
            parked[attr] = p_val
            setattr(self, attr, max(0.0, cur_val - p_val))
        self._parked_solutes = parked
        self._parked_snapshot = parked_snapshot
        self._parked_rbc_l = rbc_l
        self._parked_plasma_l = plasma_l
        self._parked_alb_g = min(self.plasma_albumin_g, plasma_l * alb_conc)
        self._parked_dpg = float(self.rbc_23dpg_fraction)
        self._parked_base_meq = (plasma_l + rbc_l) * self.blood_base_meq_l
        self._running_blood_base_meq = None

    def parked_circuit_chemistry(self, ph: float) -> tuple[float, float, float, float, float, float, float] | None:
        """Return (na, k, cl, ica, mg, glucose_mg_dl, dpg) for isolated parked CPB plasma."""
        if self._parked_plasma_l <= 1e-9 or self._parked_snapshot is None:
            return None
        eff_ph = ph if math.isfinite(ph) else self.ph
        ica0, ph0, alb0, gl0, cit0, mg0, gluc0, dpg0, na0, k0, cl0 = self._parked_snapshot
        ica = max(0.0, self._rescale_ica(ica0, ph0, eff_ph, alb0, gl0, cit0))
        return max(0.0, na0), max(0.0, k0), max(0.0, cl0), ica, max(0.0, mg0), max(0.0, gluc0), clamp01(dpg0)

    def unpark_isolated_circuit(self) -> None:
        """Re-blend parked isolated CPB blood and solutes back into active patient pools."""
        if self._parked_rbc_l > 1e-9 or self._parked_plasma_l > 1e-9 or self._parked_solutes:
            active_rbc = self.active_red_cells_l
            active_plasma = self.active_plasma_l
            active_ecf = self.active_ecf_l
            parked_plasma = self._parked_plasma_l
            total_rbc = active_rbc + self._parked_rbc_l
            if total_rbc > 1e-9:
                self.rbc_23dpg_fraction = clamp01(
                    (active_rbc * self.rbc_23dpg_fraction + self._parked_rbc_l * self._parked_dpg)
                    / total_rbc,
                )
            active_strong_c = {ion: self.concentration(ion) for ion in _STRONG_UNMIXED_IONS}
            snap = self._parked_snapshot
            parked_strong_c = (
                {"sodium": snap[8], "potassium": snap[9], "chloride": snap[10]}
                if snap is not None
                else None
            )
            active_mg_c = self.serum_magnesium()
            active_ac_c = self.plasma_acetate
            active_gl_c = self.plasma_gluconate
            active_v_ca = self._central_ca_vol_l
            active_ca_excess = (
                self.calcium_unmixed_mmol / active_v_ca
                if (self.calcium_unmixed_mmol > 0.0 and active_v_ca > 0.0)
                else 0.0
            )
            ecf_after = max(1e-3, self.ecf_l)
            vc_after = min(ecf_after, max(self.plasma_l, self.plasma_l + self.red_cells_l))
            v_ca_after = min(ecf_after, max(1e-3, self.plasma_l * self._ca_central_ratio))
            total_plasma = active_plasma + parked_plasma
            for ion in _IONS:
                park_amt = self._parked_solutes.get(f"ion_{ion}", 0.0)
                if ion in _STRONG_UNMIXED_IONS:
                    park_amt += self._parked_solutes.get(f"u_ion_{ion}", 0.0)
                self.amounts[ion] += park_amt
                if ion in _STRONG_UNMIXED_IONS:
                    if total_plasma > 1e-9 and parked_plasma > 1e-9:
                        c_park = (
                            parked_strong_c[ion]
                            if parked_strong_c is not None
                            else park_amt / parked_plasma
                        )
                        c_act = active_strong_c[ion]
                        c_new = (active_plasma * c_act + parked_plasma * c_park) / total_plasma
                        u_new = vc_after * (c_new - self.amounts[ion] / ecf_after)
                        self._strong_ion_unmixed[ion] = 0.0 if abs(u_new) < 1e-9 else u_new
                    elif abs(self._strong_ion_unmixed[ion]) < 1e-9:
                        self._strong_ion_unmixed[ion] = 0.0
            for attr, _ in _PARKED_SOLUTE_ATTRS:
                if attr == "calcium_unmixed_mmol":
                    continue
                p_val = self._parked_solutes.get(attr, 0.0)
                if p_val != 0.0:
                    setattr(self, attr, float(getattr(self, attr)) + p_val)
            if total_plasma > 1e-9 and parked_plasma > 1e-9:
                p_u_ca = self._parked_solutes.get("calcium_unmixed_mmol", 0.0)
                if active_ca_excess > 0.0 or p_u_ca > 0.0:
                    blended_ca_excess = (
                        active_plasma * active_ca_excess
                        + p_u_ca * (1.0 - min(1.0, active_plasma / active_ecf))
                    ) / total_plasma
                    u_ca_new = v_ca_after * blended_ca_excess
                    self.calcium_unmixed_mmol = 0.0 if u_ca_new < 1e-9 else u_ca_new
                else:
                    self.calcium_unmixed_mmol = 0.0
                c_mg_park = self._parked_solutes.get("ion_magnesium", 0.0) / parked_plasma
                c_mg_new = (active_plasma * active_mg_c + parked_plasma * c_mg_park) / total_plasma
                u_mg_new = _MAGNESIUM_CENTRAL_FRACTION * ecf_after * (c_mg_new - self.amounts["magnesium"] / ecf_after)
                self.magnesium_unmixed_mmol = 0.0 if u_mg_new < 1e-9 else u_mg_new
                c_ac_park = self._parked_solutes.get("acetate_mmol", 0.0) / parked_plasma
                c_ac_new = (active_plasma * active_ac_c + parked_plasma * c_ac_park) / total_plasma
                u_ac_new = _ACETATE_CENTRAL_FRACTION * ecf_after * (c_ac_new - self.acetate_mmol / ecf_after)
                self.acetate_unmixed_mmol = 0.0 if u_ac_new < 1e-9 else u_ac_new
                c_gl_park = self._parked_solutes.get("gluconate_mmol", 0.0) / parked_plasma
                c_gl_new = (active_plasma * active_gl_c + parked_plasma * c_gl_park) / total_plasma
                u_gl_new = _GLUCONATE_CENTRAL_FRACTION * ecf_after * (c_gl_new - self.gluconate_mmol / ecf_after)
                self.gluconate_unmixed_mmol = 0.0 if u_gl_new < 1e-9 else u_gl_new
        self._parked_solutes.clear()
        self._parked_snapshot = None
        self._parked_plasma_l = 0.0
        self._parked_rbc_l = 0.0
        self._parked_alb_g = 0.0
        self._parked_dpg = 1.0
        self._parked_base_meq = 0.0
        self._running_blood_base_meq = None

    def discard_parked_circuit(self, discard_vol_ml: float, discard_rbc_ml: float) -> None:
        """Discard isolated CPB circuit blood and its parked solutes without disturbing active patient pools."""
        if (
            not math.isfinite(discard_vol_ml)
            or not math.isfinite(discard_rbc_ml)
            or discard_vol_ml <= 1e-6
        ):
            return
        cells = min(max(0.0, discard_rbc_ml / 1000.0), self._parked_rbc_l, self.red_cells_l)
        water = min(
            max(0.0, (discard_vol_ml - discard_rbc_ml) / 1000.0),
            self._parked_plasma_l,
            max(0.0, self.plasma_l - 1e-3),
            max(0.0, self.ecf_l - 1e-3),
        )
        actual_volume = cells + water
        if actual_volume <= 0.0:
            return
        parked_blood_l = self._parked_plasma_l + self._parked_rbc_l
        blood_frac = clamp01(actual_volume / parked_blood_l) if parked_blood_l > 1e-9 else 0.0
        water_frac = clamp01(water / self._parked_plasma_l) if self._parked_plasma_l > 1e-9 else 0.0
        rbc_frac = clamp01(cells / self._parked_rbc_l) if self._parked_rbc_l > 1e-9 else 0.0
        d_alb = self._parked_alb_g * water_frac
        d_base_est = self._parked_base_meq * blood_frac
        self._parked_base_meq = max(0.0, self._parked_base_meq - d_base_est)
        self.base_meq -= d_base_est
        self._discarded_parked_base_est_meq += d_base_est
        if self._parked_solutes:
            keep_w = 1.0 - water_frac
            keep_r = 1.0 - rbc_frac
            keep_b = 1.0 - blood_frac
            for key in list(self._parked_solutes):
                if key == "stored_rbc_acid_mmol":
                    self._parked_solutes[key] *= keep_r
                elif key.startswith("u_ion_"):
                    self._parked_solutes[key] *= keep_b
                else:
                    self._parked_solutes[key] *= keep_w
        self.plasma_albumin_g = max(0.0, self.plasma_albumin_g - d_alb)
        self.ecf_l = max(1e-3, self.ecf_l - water)
        self.plasma_l = max(1e-3, self.plasma_l - water)
        self.red_cells_l = max(0.0, self.red_cells_l - cells)
        self._parked_plasma_l = max(0.0, self._parked_plasma_l - water)
        self._parked_rbc_l = max(0.0, self._parked_rbc_l - cells)
        self._parked_alb_g = max(0.0, self._parked_alb_g - d_alb)
        if self._parked_plasma_l <= 1e-9 and self._parked_rbc_l <= 1e-9:
            self._parked_plasma_l = self._parked_rbc_l = self._parked_alb_g = 0.0
            self._parked_dpg = 1.0
            self._parked_base_meq = 0.0
            self._parked_solutes.clear()
            self._parked_snapshot = None

    @property
    def plasma_buffers(self) -> PlasmaBuffers:
        return PlasmaBuffers(self.plasma_albumin_g_l, self.concentration("phosphate"))

    @property
    def interstitial_buffers(self) -> PlasmaBuffers:
        return PlasmaBuffers(self.interstitial_albumin_g / self.interstitial_l,
                             self.concentration("phosphate"), self.cell_buffer_mmol / self.interstitial_l)

    def adjust_running_blood_base(self, delta_meq: float) -> None:
        """Apply an external correction to the running blood base estimate if initialized."""
        if self._running_blood_base_meq is not None:
            self._running_blood_base_meq += delta_meq

    def _ensure_running_blood_base(self) -> float:
        if self._running_blood_base_meq is None:
            self._running_blood_base_meq = (self.active_plasma_l + self.active_red_cells_l) * self.blood_base_meq_l
        return self._running_blood_base_meq

    def seed_base(
        self,
        base_meq: float,
        donor_rbc_base_meq_l: float,
        blood_base_meq_l: float,
        donor_rbc_normal_base_meq_l: float | None = None,
        *,
        donor_chem=None,
        donor_rbc_co2_default: float = 0.0,
    ) -> None:
        self.base_meq = base_meq
        self.donor_rbc_base_meq_l = donor_rbc_base_meq_l
        self.donor_rbc_normal_base_meq_l = (
            donor_rbc_base_meq_l if donor_rbc_normal_base_meq_l is None else donor_rbc_normal_base_meq_l
        )
        self._donor_chem = donor_chem
        self._donor_rbc_co2_default = float(donor_rbc_co2_default)
        self.blood_base_meq_l = blood_base_meq_l
        self._running_blood_base_meq = None

    def _donor_rbc_state_for(
        self, storage_ph: float, storage_pco2: float, storage_days: float,
    ) -> tuple[float, float]:
        """Return (rbc_co2_mmol_l, rbc_base_meq_l) for donor red cells at the given storage state."""
        if self._donor_chem is None or abs(storage_days - DEFAULT_PRBC_STORAGE_DAYS) <= 1e-6:
            return self._donor_rbc_co2_default, self.donor_rbc_base_meq_l
        donor = self._donor_chem.evaluate(storage_ph, storage_pco2, STORED_BLOOD_SO2)
        plasma_carbon = donor.plasma_bicarbonate * (1.0 + 10.0 ** (6.1 - storage_ph))
        rbc_co2 = max(0.0, (donor.total_co2 - 0.45 * plasma_carbon) / 0.55)
        return rbc_co2, float(donor.rbc_base)

    def consume_blood_sync(self) -> PendingBloodSync:
        """Return and reset accumulated vascular transfers for respiratory synchronization."""
        sync = self._blood_sync
        spare = self._spare_blood_sync
        spare.reset()
        self._blood_sync = spare
        self._spare_blood_sync = sync
        self._running_blood_base_meq = None
        return sync

    def consume_lactate_loss_l(self) -> float:
        """Return and clear shed plasma water (L) for lactate pool adjustment."""
        lost = self.lactate_loss_pending_l
        self.lactate_loss_pending_l = 0.0
        return lost

    def infuse(
        self,
        amount_ml: float,
        retained_ml: float,
        hematocrit: float,
        label: str,
        *,
        storage_days: float = DEFAULT_PRBC_STORAGE_DAYS,
    ) -> None:
        if (
            not math.isfinite(amount_ml)
            or not math.isfinite(retained_ml)
            or not math.isfinite(hematocrit)
            or not math.isfinite(storage_days)
            or amount_ml <= 0.0
            or retained_ml < 0.0
        ):
            return
        hematocrit = clamp01(hematocrit)
        running_blood_base = self._ensure_running_blood_base()
        sync = self._blood_sync
        if hematocrit > 0.0:
            fluid, storage_ph, storage_pco2, donor_dpg = prbc_composition(storage_days)
        else:
            fluid = FLUID_COMPOSITIONS[label]
            storage_ph = STORED_BLOOD_PH
            storage_pco2 = STORED_BLOOD_PCO2
            donor_dpg = 1.0
        volume = amount_ml / 1000.0
        cells = min(retained_ml, amount_ml * hematocrit) / 1000.0
        water = volume - cells
        plasma_water = max(0.0, retained_ml / 1000.0 - cells)
        e0 = self.active_ecf_l
        p0 = self.active_plasma_l
        u_map = self._strong_ion_unmixed
        has_unm = bool(u_map["sodium"] or u_map["potassium"] or u_map["chloride"])
        v_c0 = self._central_strong_ion_vol_l
        need_diseq = (
            water > 0.0
            and hematocrit == 0.0
            and plasma_water > water * (v_c0 / max(1e-6, e0))
        )
        amounts = self.amounts
        if need_diseq:
            inv_e0 = 1.0 / e0
            prev_na_ecf = amounts["sodium"] * inv_e0
            prev_k_ecf = amounts["potassium"] * inv_e0
            prev_cl_ecf = amounts["chloride"] * inv_e0
            inv_vc0 = 1.0 / v_c0 if v_c0 > 0.0 else 0.0
            u_na0 = u_map["sodium"]
            u_k0 = u_map["potassium"]
            u_cl0 = u_map["chloride"]
            prev_na_c = max(0.0, prev_na_ecf + u_na0 * inv_vc0) if u_na0 != 0.0 else prev_na_ecf
            prev_k_c = max(0.0, prev_k_ecf + u_k0 * inv_vc0) if u_k0 != 0.0 else prev_k_ecf
            prev_cl_c = max(0.0, prev_cl_ecf + u_cl0 * inv_vc0) if u_cl0 != 0.0 else prev_cl_ecf
        amounts["sodium"] += water * fluid.sodium
        amounts["potassium"] += water * fluid.potassium
        amounts["chloride"] += water * fluid.chloride
        amounts["calcium"] += water * fluid.calcium
        amounts["magnesium"] += water * fluid.magnesium
        amounts["phosphate"] += water * fluid.phosphate
        if fluid.potassium > 4.0 and water > 0.0:
            self._exo_k_load_mmol += water * (fluid.potassium - 4.0)
        self.glucose_mmol += water * fluid.glucose
        self.ecf_l += water
        prev_rbc_l = self.active_red_cells_l
        self.red_cells_l += cells
        if cells > 0.0 and prev_rbc_l + cells > 0.0:
            self.rbc_23dpg_fraction = (
                prev_rbc_l * self.rbc_23dpg_fraction + cells * donor_dpg
            ) / (prev_rbc_l + cells)
        sync.transfused_cells_l += cells
        sync.retained_cells_l += cells
        if cells > 0.0:
            rbc_co2_per_l, eff_donor_rbc_base = self._donor_rbc_state_for(storage_ph, storage_pco2, storage_days)
            rbc_co2_mmol = cells * rbc_co2_per_l
            sync.transfused_rbc_co2_mmol += rbc_co2_mmol
            sync.retained_rbc_co2_mmol += rbc_co2_mmol
            rbc_deficit_l = max(0.0, self.donor_rbc_normal_base_meq_l - eff_donor_rbc_base)
        else:
            eff_donor_rbc_base = self.donor_rbc_base_meq_l
            rbc_deficit_l = 0.0
        sync.carbon_mmol += water * fluid.carbon
        total_base_in = water * fluid.sid + cells * eff_donor_rbc_base
        self.base_meq += total_base_in
        sync.infuse_base_meq += total_base_in
        self.citrate_mmol += water * fluid.citrate
        if fluid.acetate > 0.0:
            acet_in = water * fluid.acetate
            self.acetate_mmol += acet_in
            self.acetate_unmixed_mmol += acet_in * (1.0 - _ACETATE_CENTRAL_FRACTION)
        if fluid.gluconate > 0.0:
            gluc_in = water * fluid.gluconate
            self.gluconate_mmol += gluc_in
            self.gluconate_unmixed_mmol += gluc_in * (1.0 - _GLUCONATE_CENTRAL_FRACTION)
        self.infused_l_lactate_mmol += water * fluid.lactate * fluid.l_lactate_fraction
        if cells > 0.0:
            # Stored RBCs carry intracellular L-lactate equilibrated with supernatant
            # plus a reversible storage-acid deficit relative to pH 7.4 RBCs; clearing
            # these with citrate restores Stewart electroneutrality and reproduces
            # post-transfusion metabolic alkalosis (Kahn 1979) without losing the
            # immediate Rabcuka 2025 acid load.
            rbc_l_lactate = cells * fluid.lactate * fluid.l_lactate_fraction
            self.infused_l_lactate_mmol += rbc_l_lactate
            self.stored_rbc_acid_mmol += max(0.0, cells * rbc_deficit_l - rbc_l_lactate)
        self.d_lactate_mmol += water * fluid.lactate * (1.0 - fluid.l_lactate_fraction)
        plasma_carbon = plasma_water * fluid.carbon
        sync.blood_carbon_in_mmol += plasma_carbon
        sync.blood_carbon_retained_mmol += plasma_carbon
        blood_inc = plasma_water * fluid.sid + cells * eff_donor_rbc_base
        sync.blood_base_in_meq += blood_inc
        sync.blood_base_retained_meq += blood_inc
        self._running_blood_base_meq = running_blood_base + blood_inc
        self.plasma_l += plasma_water
        e1 = self.active_ecf_l
        if need_diseq and e1 > 0.0:
            v_c1 = self._central_strong_ion_vol_l
            if v_c1 > 0.0:
                # Track intravascular-vs-interstitial strong-ion disequilibrium when a vascular
                # bolus or circuit prime retains a higher share in blood than the central:ECF ratio
                # (Liskaser 2000, 2009: acute Vd ~5-7 L equilibrating across ECF over minutes).
                dw_eq = v_c1 - v_c0 - plasma_water
                inv_e1 = 1.0 / e1
                for ion, c_f, c_ecf0, c_c0 in (
                    ("sodium", fluid.sodium, prev_na_ecf, prev_na_c),
                    ("potassium", fluid.potassium, prev_k_ecf, prev_k_c),
                    ("chloride", fluid.chloride, prev_cl_ecf, prev_cl_c),
                ):
                    amt_c1 = v_c0 * c_c0 + plasma_water * c_f + dw_eq * c_ecf0
                    unm = amt_c1 - v_c1 * (amounts[ion] * inv_e1)
                    u_map[ion] = 0.0 if abs(unm) < 1e-9 else unm
        elif has_unm and e1 > 0.0 and v_c0 > 0.0:
            v_c1 = self._central_strong_ion_vol_l
            if v_c1 > 0.0:
                # Preserve existing strong-ion disequilibrium without attributing red-cell volume
                # expansion or non-bolus supernatant ions to new central disequilibrium.
                scale_u = (v_c1 / v_c0) * (p0 / max(1e-6, p0 + plasma_water))
                for ion in _STRONG_UNMIXED_IONS:
                    u_val = u_map[ion]
                    if abs(u_val) > 1e-9:
                        unm = u_val * scale_u
                        u_map[ion] = 0.0 if abs(unm) < 1e-9 else unm
        if label == "lipid" and water > plasma_water:
            total_w = self.active_ecf_l + self.icf_l
            icf_share = water * (self.icf_l / total_w) if total_w > 0.0 else 0.0
            self._pre_partitioned_free_water_l += min(water - plasma_water, icf_share)
        self.plasma_albumin_g += plasma_water * fluid.albumin
        self.interstitial_albumin_g += (water - plasma_water) * fluid.albumin

    def bleed(self, amount_ml: float, hematocrit: float) -> None:
        if (
            not math.isfinite(amount_ml)
            or not math.isfinite(hematocrit)
            or amount_ml <= 0.0
        ):
            return
        hematocrit = clamp01(hematocrit)
        running_blood_base = self._ensure_running_blood_base()
        curr_blood_l = self.active_plasma_l + self.active_red_cells_l
        active_ecf_before = self.active_ecf_l
        volume = amount_ml / 1000.0
        cells = min(volume * hematocrit, self.active_red_cells_l)
        water = min(volume - cells, max(0.0, self.active_plasma_l - 1e-3), max(0.0, active_ecf_before - 1e-3))
        actual_volume = cells + water
        if actual_volume <= 0.0:
            return
        ecf_after = max(1e-3, active_ecf_before - water)
        active_plasma_after = max(1e-3, self.active_plasma_l - water)
        active_rbc_after = max(0.0, self.active_red_cells_l - cells)
        vc_after = min(ecf_after, max(active_plasma_after, active_plasma_after + active_rbc_after))
        fraction = min(1.0, water / active_ecf_before) if active_ecf_before > 0.0 else 0.0
        step_bleed_frac = min(1.0, max(0.0, actual_volume / curr_blood_l)) if curr_blood_l > 0.0 else 0.0
        keep = 1.0 - step_bleed_frac
        bled_base_est = step_bleed_frac * running_blood_base
        self._running_blood_base_meq = running_blood_base - bled_base_est
        self.base_meq -= bled_base_est
        self._blood_sync.bleed(keep, bled_base_est)
        keep_ecf = max(0.0, 1.0 - fraction)
        # Mixed plasma calcium reflects higher plasma albumin binding than average ECF,
        # so whole-blood hemorrhage removes albumin-bound Ca2+ with lost plasma albumin.
        # Unmixed central Ca2+ bolus mass sheds proportionally from the central calcium
        # volume, while chloride sheds via strong-ion tracking to preserve charge balance.
        mixed_free = self._ionized_calcium_mixed(self.ph)
        plasma_albumin = self.plasma_albumin_g_l
        mixed_plasma_ca = (
            mixed_free * (1.0 + _albumin_binding(plasma_albumin, self.ph) + self._gluconate_binding())
            + self._citrate_calcium(mixed_free)
        )
        shed_mixed_ca = min(self.amounts["calcium"], water * mixed_plasma_ca)
        v_ca0 = self._central_ca_vol_l
        v_ca1 = min(ecf_after, max(1e-3, active_plasma_after * self._ca_central_ratio))
        extra_unmixed_ca = 0.0
        u_ca_after = self.calcium_unmixed_mmol
        if self.calcium_unmixed_mmol > 0.0 and v_ca0 > 0.0:
            extra_unmixed_ca = min(
                water * (self.calcium_unmixed_mmol / v_ca0),
                max(0.0, self.amounts["calcium"] - shed_mixed_ca),
            )
            u_ca_after = min(
                self.calcium_unmixed_mmol,
                max(0.0, v_ca1 * (self.calcium_unmixed_mmol / v_ca0 + extra_unmixed_ca / ecf_after)),
            )
        vc_before = self._central_strong_ion_vol_l
        c_mg = self.serum_magnesium()
        shed_mg = min(self.amounts["magnesium"], water * c_mg)
        extra_unmixed_mg = max(0.0, shed_mg - self.amounts["magnesium"] * fraction)
        c_ac = self.plasma_acetate
        shed_ac = min(self.acetate_mmol, water * c_ac)
        c_gl = self.plasma_gluconate
        shed_gl = min(self.gluconate_mmol, water * c_gl)
        for ion in _IONS:
            if ion == "calcium":
                ca_after = max(0.0, self.amounts[ion] - shed_mixed_ca - extra_unmixed_ca)
                self.amounts[ion] = ca_after
                if ca_after <= 1e-9:
                    u_ca_after = 0.0
            elif ion == "magnesium":
                amt_after = max(0.0, self.amounts[ion] - shed_mg)
                self.amounts[ion] = amt_after
                if amt_after <= 1e-9:
                    self.magnesium_unmixed_mmol = 0.0
                elif self.magnesium_unmixed_mmol > 1e-9:
                    u_mg = _MAGNESIUM_CENTRAL_FRACTION * ecf_after * (c_mg - amt_after / ecf_after)
                    self.magnesium_unmixed_mmol = 0.0 if u_mg < 1e-9 else min(self.magnesium_unmixed_mmol, u_mg)
            elif ion in _STRONG_UNMIXED_IONS:
                c_ecf = self.amounts[ion] / active_ecf_before
                u_before = self._strong_ion_unmixed[ion]
                c_p = c_ecf + (u_before / vc_before if (u_before != 0.0 and vc_before > 0.0) else 0.0)
                shed_u = (
                    min(1.0, actual_volume / vc_before) * u_before
                    if (u_before != 0.0 and vc_before > 0.0)
                    else 0.0
                )
                shed_amt = clamp(water * c_ecf + shed_u, 0.0, self.amounts[ion])
                amt_after = max(0.0, self.amounts[ion] - shed_amt)
                self.amounts[ion] = amt_after
                if abs(u_before) > 1e-9:
                    u_after = vc_after * (c_p - amt_after / ecf_after)
                    self._strong_ion_unmixed[ion] = 0.0 if abs(u_after) < 1e-9 else u_after
            else:
                self.amounts[ion] *= keep_ecf
        self.calcium_unmixed_mmol = u_ca_after
        self._mgso4_ecf_mmol = max(0.0, self._mgso4_ecf_mmol * keep_ecf - extra_unmixed_mg)
        if self.acetate_mmol > 0.0 or self.acetate_unmixed_mmol > 0.0:
            ac_after = max(0.0, self.acetate_mmol - shed_ac)
            self.acetate_mmol = ac_after
            if ac_after <= 1e-9:
                self.acetate_unmixed_mmol = 0.0
            elif self.acetate_unmixed_mmol > 1e-9:
                u_ac = _ACETATE_CENTRAL_FRACTION * ecf_after * (c_ac - ac_after / ecf_after)
                self.acetate_unmixed_mmol = 0.0 if u_ac < 1e-9 else min(self.acetate_unmixed_mmol, u_ac)
        if self.gluconate_mmol > 0.0 or self.gluconate_unmixed_mmol > 0.0:
            gl_after = max(0.0, self.gluconate_mmol - shed_gl)
            self.gluconate_mmol = gl_after
            if gl_after <= 1e-9:
                self.gluconate_unmixed_mmol = 0.0
            elif self.gluconate_unmixed_mmol > 1e-9:
                u_gl = _GLUCONATE_CENTRAL_FRACTION * ecf_after * (c_gl - gl_after / ecf_after)
                self.gluconate_unmixed_mmol = 0.0 if u_gl < 1e-9 else min(self.gluconate_unmixed_mmol, u_gl)
        self.exogenous_calcium_mmol = max(0.0, self.exogenous_calcium_mmol * keep_ecf - extra_unmixed_ca)
        self.citrate_mmol *= max(0.0, 1.0 - water / self.citrate_volume_l)
        self.d_lactate_mmol *= max(0.0, 1.0 - water / self.lactate_volume_l)
        self.glucose_mmol *= keep_ecf
        self.stored_rbc_acid_mmol *= keep
        self._lysed_k_mmol *= keep_ecf
        self._exo_k_load_mmol *= keep_ecf
        self._sux_k_efflux_mmol *= keep_ecf
        self.plasma_albumin_g = max(self._parked_alb_g, self.plasma_albumin_g - water * plasma_albumin)
        self.ecf_l = max(self._parked_plasma_l + 1e-3, self.ecf_l - water)
        self.plasma_l = max(self._parked_plasma_l + 1e-3, self.plasma_l - water)
        self.red_cells_l = max(self._parked_rbc_l, self.red_cells_l - cells)
        self.lactate_loss_pending_l += water

    def _cached_resting_hco3(self, resting_paco2: float) -> float:
        key = (self.resting_ph, resting_paco2)
        if self._resting_hco3_key != key:
            self._resting_hco3 = plasma_bicarbonate(self.resting_ph, resting_paco2)
            self._resting_hco3_key = key
        return self._resting_hco3

    def shift_osmotic_plasma_water(self, vascular_change_ml: float) -> None:
        """Apply pure free-water osmotic movement between ICF and plasma without adding interstitial solutes."""
        if not math.isfinite(vascular_change_ml) or vascular_change_ml == 0.0:
            return
        u_map = self._strong_ion_unmixed
        has_unm = bool(u_map["sodium"] or u_map["potassium"] or u_map["chloride"])
        vc0 = self._central_strong_ion_vol_l if has_unm else 0.0
        vca0 = self._central_ca_vol_l if self.calcium_unmixed_mmol > 0.0 else 0.0
        max_plasma = max(self._parked_plasma_l + 1e-3, self.ecf_l - 1e-3)
        self.plasma_l = clamp(self.plasma_l + vascular_change_ml / 1000.0, self._parked_plasma_l + 1e-3, max_plasma)
        if has_unm and vc0 > 0.0:
            vc1 = self._central_strong_ion_vol_l
            if vc1 != vc0:
                scale_u = vc1 / vc0
                for ion in _STRONG_UNMIXED_IONS:
                    u_val = u_map[ion]
                    if abs(u_val) > 1e-9:
                        u_map[ion] = u_val * scale_u
        if self.calcium_unmixed_mmol > 0.0 and vca0 > 0.0:
            vca1 = self._central_ca_vol_l
            if vca1 != vca0:
                self.calcium_unmixed_mmol *= vca1 / vca0

    def shift_water(self, vascular_change_ml: float, protein_fraction: float = 0.0) -> None:
        if not math.isfinite(vascular_change_ml) or vascular_change_ml == 0.0:
            return
        running_blood_base = self._ensure_running_blood_base()
        sync = self._blood_sync
        volume = vascular_change_ml / 1000.0
        if volume < 0.0:
            volume = max(volume, -(max(0.0, self.active_plasma_l - 1e-3)))
        else:
            volume = min(volume, max(0.0, self.interstitial_l - 1e-3))
        if volume == 0.0:
            return
        ecf = self.active_ecf_l
        u_map = self._strong_ion_unmixed
        has_unm = bool(u_map["sodium"] or u_map["potassium"] or u_map["chloride"])
        vc0 = self._central_strong_ion_vol_l if has_unm else 0.0
        vca0 = self._central_ca_vol_l if self.calcium_unmixed_mmol > 0.0 else 0.0
        frac = clamp01(protein_fraction)
        if volume < 0.0:
            protein = min(self.active_plasma_albumin_g, -volume * self.plasma_albumin_g_l * frac)
        else:
            protein = -min(self.interstitial_albumin_g, volume * self.interstitial_albumin_g / self.interstitial_l * frac)
        self.plasma_albumin_g = max(self._parked_alb_g, self.plasma_albumin_g - protein)
        self.interstitial_albumin_g = max(0.0, self.interstitial_albumin_g + protein)
        self.plasma_l = max(self._parked_plasma_l + 1e-3, self.plasma_l + volume)
        if has_unm and vc0 > 0.0:
            vc1 = self._central_strong_ion_vol_l
            if vc1 != vc0:
                if vc1 < vc0:
                    scale_u = vc1 / vc0
                else:
                    scale_u = max(0.0, (ecf - vc1) / max(1e-6, ecf - vc0))
                for ion in _STRONG_UNMIXED_IONS:
                    u_val = u_map[ion]
                    if abs(u_val) > 1e-9:
                        u_new = u_val * scale_u
                        u_map[ion] = 0.0 if abs(u_new) < 1e-9 else u_new
        if self.calcium_unmixed_mmol > 0.0 and vca0 > 0.0:
            vca1 = self._central_ca_vol_l
            if vca1 < vca0:
                self.calcium_unmixed_mmol *= vca1 / vca0
            elif vca1 > vca0:
                self.calcium_unmixed_mmol *= max(0.0, (ecf - vca1) / max(1e-6, ecf - vca0))
        sync.water_shift_total_l += volume
        sync.water_shift_retained_l += volume
        sync.albumin_shift_total_g -= protein
        sync.albumin_shift_retained_g -= protein
        self._running_blood_base_meq = running_blood_base + volume * self.blood_base_meq_l

    def lose_urine(self, amount_ml: float) -> None:
        self.lose_free_water_urine(amount_ml, solute_fraction=1.0)

    def lose_free_water_urine(self, amount_ml: float, *, solute_fraction: float = 0.20) -> None:
        """Lose dilute hypotonic urine (e.g. brain-death central diabetes insipidus), raising Na+."""
        if not math.isfinite(amount_ml) or amount_ml <= 0.0:
            return
        self._ensure_running_blood_base()
        volume = min(amount_ml / 1000.0, max(0.0, self.active_plasma_l - 1e-3), max(0.0, self.ecf_l - 1e-3))
        if volume <= 0.0:
            return
        u_map = self._strong_ion_unmixed
        has_unm = bool(u_map["sodium"] or u_map["potassium"] or u_map["chloride"])
        vc0 = self._central_strong_ion_vol_l if has_unm else 0.0
        vca0 = self._central_ca_vol_l if self.calcium_unmixed_mmol > 0.0 else 0.0
        self.ecf_l -= volume
        self.plasma_l -= volume
        if has_unm and vc0 > 0.0:
            vc1 = self._central_strong_ion_vol_l
            if vc1 < vc0:
                scale_u = vc1 / vc0
                for ion in _STRONG_UNMIXED_IONS:
                    u_val = u_map[ion]
                    if abs(u_val) > 1e-9:
                        u_map[ion] = u_val * scale_u
        if self.calcium_unmixed_mmol > 0.0 and vca0 > 0.0:
            vca1 = self._central_ca_vol_l
            if vca1 < vca0:
                self.calcium_unmixed_mmol *= vca1 / vca0
        self.urine_pending_l += volume * clamp01(solute_fraction)
        self._blood_sync.blood_urine_l += volume

    def _commit_arterial_deltas(self, ph: float | None = None) -> None:
        """Commit any unstepped central concentration changes under the current circulation."""
        circ = self._circulation
        ecf_l = self.active_ecf_l
        inv_ecf = 1.0 / ecf_l
        amounts = self.amounts
        na = self.concentration("sodium")
        k = self.concentration("potassium")
        cl = self.concentration("chloride")
        mg = self.serum_magnesium()
        ac = self.plasma_acetate
        gl = self.plasma_gluconate
        cit = self.citrate_mmol / self.citrate_volume_l if self.citrate_mmol > 0.0 else 0.0
        snap_ph = self.ph if ph is None else ph
        ecf_alb = (self.active_plasma_albumin_g + self.interstitial_albumin_g) * inv_ecf
        ica, _ = self._ionized_calcium_pair(snap_ph, ecf_alb, gl, active_ecf=ecf_l)
        plasma_alb = self.plasma_albumin_g_l
        phos = amounts["phosphate"] * inv_ecf
        dpg = self.rbc_23dpg_fraction

        art_ica_base = self._rescale_ica(
            self._arterial_ica, self._arterial_ica_ph, snap_ph, self._arterial_alb, self._arterial_gluconate,
            self._arterial_citrate,
        )
        last_ica_base = self._rescale_ica(
            self._last_central_ica, self._arterial_ica_ph, snap_ph, self._last_central_alb, self._last_central_gluconate,
            self._last_central_citrate,
        )
        if circ > 0.0:
            self._arterial_na = max(0.0, commit_arterial_step(self._arterial_na, self._last_central_na, na, circ))
            self._arterial_k = max(0.0, commit_arterial_step(self._arterial_k, self._last_central_k, k, circ))
            self._arterial_cl = max(0.0, commit_arterial_step(self._arterial_cl, self._last_central_cl, cl, circ))
            self._arterial_mg = max(0.0, commit_arterial_step(self._arterial_mg, self._last_central_mg, mg, circ))
            self._arterial_acetate = max(
                0.0, commit_arterial_step(self._arterial_acetate, self._last_central_acetate, ac, circ),
            )
            self._arterial_gluconate = max(
                0.0, commit_arterial_step(self._arterial_gluconate, self._last_central_gluconate, gl, circ),
            )
            self._arterial_citrate = max(
                0.0, commit_arterial_step(self._arterial_citrate, self._last_central_citrate, cit, circ),
            )
            self._arterial_ica = max(0.0, commit_arterial_step(art_ica_base, last_ica_base, ica, circ))
            self._arterial_alb = max(
                0.0, commit_arterial_step(self._arterial_alb, self._last_central_alb, ecf_alb, circ),
            )
            self._arterial_plasma_alb = max(
                0.0, commit_arterial_step(self._arterial_plasma_alb, self._last_central_plasma_alb, plasma_alb, circ),
            )
            self._arterial_phosphate = max(
                0.0, commit_arterial_step(self._arterial_phosphate, self._last_central_phosphate, phos, circ),
            )
            self._arterial_dpg = clamp01(
                commit_arterial_step(self._arterial_dpg, self._last_central_dpg, dpg, circ),
            )
        else:
            self._arterial_ica = max(0.0, art_ica_base)
        self._arterial_ica_ph = snap_ph

        self._last_central_na = na
        self._last_central_k = k
        self._last_central_cl = cl
        self._last_central_mg = mg
        self._last_central_acetate = ac
        self._last_central_gluconate = gl
        self._last_central_citrate = cit
        self._last_central_ica = ica
        self._last_central_alb = ecf_alb
        self._last_central_plasma_alb = plasma_alb
        self._last_central_phosphate = phos
        self._last_central_dpg = dpg

    def _snapshot_central_to_arterial(self, ph: float | None = None) -> None:
        """Capture current central concentrations into arterial/last-central fields when leaving circ == 1."""
        ecf_l = self.active_ecf_l
        inv_ecf = 1.0 / ecf_l
        amounts = self.amounts
        na = max(0.0, self.concentration("sodium"))
        k = max(0.0, self.concentration("potassium"))
        cl = max(0.0, self.concentration("chloride"))
        mg = max(0.0, self.serum_magnesium())
        ac = max(0.0, self.plasma_acetate)
        gl = max(0.0, self.plasma_gluconate)
        cit = max(0.0, self.citrate_mmol / (ecf_l + 0.1 * self.lean_mass_kg) if self.citrate_mmol > 0.0 else 0.0)
        snap_ph = self.ph if ph is None else ph
        ecf_alb = max(0.0, (self.active_plasma_albumin_g + self.interstitial_albumin_g) * inv_ecf)
        ica, _ = self._ionized_calcium_pair(snap_ph, ecf_alb, gl, active_ecf=ecf_l)
        ica = max(0.0, ica)
        plasma_alb = max(0.0, self.plasma_albumin_g_l)
        phos = max(0.0, amounts["phosphate"] * inv_ecf)
        dpg = clamp01(self.rbc_23dpg_fraction)
        self._arterial_na = self._last_central_na = na
        self._arterial_k = self._last_central_k = k
        self._arterial_cl = self._last_central_cl = cl
        self._arterial_mg = self._last_central_mg = mg
        self._arterial_acetate = self._last_central_acetate = ac
        self._arterial_gluconate = self._last_central_gluconate = gl
        self._arterial_citrate = self._last_central_citrate = cit
        self._arterial_ica = self._last_central_ica = ica
        self._arterial_ica_ph = snap_ph
        self._arterial_alb = self._last_central_alb = ecf_alb
        self._arterial_plasma_alb = self._last_central_plasma_alb = plasma_alb
        self._arterial_phosphate = self._last_central_phosphate = phos
        self._arterial_dpg = self._last_central_dpg = dpg

    def sync_circulation(self, circulation: float, ph: float | None = None) -> None:
        """Commit unstepped central changes under the prior circulation before updating circulation."""
        if math.isnan(circulation):
            return
        eff_ph = None if ph is None else (None if math.isnan(ph) else clamp_finite(ph, 5.0, 9.5, self.ph))
        new_circ = clamp_finite(circulation, 0.0, 1.0, self._circulation)
        if self._arterial_synced:
            if new_circ == 1.0:
                return
            self._snapshot_central_to_arterial(ph=eff_ph)
            self._circulation = new_circ
            self._arterial_synced = False
            return
        self._commit_arterial_deltas(ph=eff_ph)
        self._circulation = new_circ

    def step(self, dt: float, *, ph: float, paco2: float, resting_paco2: float,
             renal_function: float, renal_perfusion: float, hepatic_function: float,
             oxygen_supply: float, epinephrine: float,
             succinylcholine_ce: float = 0.0, mh_severity: float = 0.0,
             circulation: float = 1.0, lactate_acid_meq_l: float = 0.0,
             temp_c: float = 37.0, insulin_k_uptake: float = 0.0,
             renal_clearance_factor: float | None = None,
             renal_ph: float | None = None,
             renal_paco2: float | None = None,
             enforce_urine_gate: bool = False) -> float:
        if not math.isfinite(dt) or dt < 0.0:
            return 0.0
        if math.isfinite(
            ph + paco2 + resting_paco2 + renal_function + renal_perfusion + hepatic_function
            + oxygen_supply + epinephrine + succinylcholine_ce + mh_severity + circulation
            + lactate_acid_meq_l + temp_c + insulin_k_uptake
        ):
            paco2 = max(1.0, paco2)
            resting_paco2 = max(1.0, resting_paco2)
            renal_function = clamp01(renal_function)
            renal_perfusion = clamp01(renal_perfusion)
            hepatic_function = clamp01(hepatic_function)
            oxygen_supply = clamp01(oxygen_supply)
            if epinephrine < 0.0:
                epinephrine = 0.0
            if succinylcholine_ce < 0.0:
                succinylcholine_ce = 0.0
            mh_severity = clamp01(mh_severity)
            circulation = clamp01(circulation)
            if lactate_acid_meq_l < 0.0:
                lactate_acid_meq_l = 0.0
            temp_c = clamp(temp_c, 15.0, 44.0)
            if insulin_k_uptake < 0.0:
                insulin_k_uptake = 0.0
        else:
            ph = clamp_finite(ph, 5.0, 9.5, self.ph)
            paco2 = clamp_finite(paco2, 1.0, 500.0, 40.0)
            resting_paco2 = clamp_finite(resting_paco2, 1.0, 500.0, 40.0)
            renal_function = clamp_finite(renal_function, 0.0, 1.0, 0.0)
            renal_perfusion = clamp_finite(renal_perfusion, 0.0, 1.0, 0.0)
            hepatic_function = clamp_finite(hepatic_function, 0.0, 1.0, 0.0)
            oxygen_supply = clamp_finite(oxygen_supply, 0.0, 1.0, 0.0)
            epinephrine = clamp_finite(epinephrine, 0.0, 1e6, 0.0)
            succinylcholine_ce = clamp_finite(succinylcholine_ce, 0.0, 1e6, 0.0)
            mh_severity = clamp_finite(mh_severity, 0.0, 1.0, 0.0)
            circulation = clamp_finite(circulation, 0.0, 1.0, 0.0)
            lactate_acid_meq_l = clamp_finite(lactate_acid_meq_l, 0.0, 1e6, 0.0)
            temp_c = clamp_finite(temp_c, 15.0, 44.0, 37.0)
            insulin_k_uptake = clamp_finite(insulin_k_uptake, 0.0, 5.0, 0.0)
        eff_renal_ph = ph if (renal_ph is None or math.isnan(renal_ph)) else clamp_finite(renal_ph, 5.0, 9.5, ph)
        eff_renal_paco2 = (
            paco2
            if (renal_paco2 is None or math.isnan(renal_paco2))
            else clamp_finite(renal_paco2, 1.0, 500.0, paco2)
        )
        if renal_clearance_factor is not None:
            renal_clearance_factor = clamp_finite(renal_clearance_factor, 0.0, 10.0, renal_function)
        self.ph = ph
        self.sync_circulation(circulation, ph=ph)
        if dt == 0.0:
            return 0.0
        circ = self._circulation
        synced = self._arterial_synced
        if not synced:
            before_na = self._last_central_na
            before_k = self._last_central_k
            before_cl = self._last_central_cl
            before_mg = self._last_central_mg
            before_ac = self._last_central_acetate
            before_gl = self._last_central_gluconate
            before_cit = self._last_central_citrate
            before_ica = self._last_central_ica
            before_alb = self._last_central_alb
            before_plasma_alb = self._last_central_plasma_alb
            before_phos = self._last_central_phosphate
            before_dpg = self._last_central_dpg

        if circ > 0.0:
            unm_map = self._strong_ion_unmixed
            if unm_map["sodium"] != 0.0 or unm_map["potassium"] != 0.0 or unm_map["chloride"] != 0.0:
                mix_decay = math.exp(-dt * circ / _STRONG_ION_MIXING_TAU_S)
                for ion in _STRONG_UNMIXED_IONS:
                    unm = unm_map[ion]
                    if unm != 0.0:
                        unm *= mix_decay
                        unm_map[ion] = 0.0 if abs(unm) < 1e-9 else unm
        if self.pending_calcium_mmol > 0.0 and circ > 0.0:
            delivered = self.pending_calcium_mmol * -math.expm1(-circ * dt / self._ca_push_tau_s)
            self.pending_calcium_mmol -= delivered
            self._deliver_calcium(delivered)
        if self.pending_magnesium_mmol > 0.0 and circ > 0.0:
            delivered_mg = self.pending_magnesium_mmol * -math.expm1(-circ * dt / self._mg_push_tau_s)
            self.pending_magnesium_mmol -= delivered_mg
            self._deliver_magnesium(delivered_mg)
        minutes = dt / 60.0
        step_urine_l = self.urine_pending_l
        if enforce_urine_gate:
            renal_urine_gate = (
                clamp01(step_urine_l / (0.15 * self.lean_mass_kg / 1000.0 / 60.0 * minutes))
                if minutes > 0.0
                else 0.0
            )
            max_mg_urine_mmol: float | None = step_urine_l * 100.0
        else:
            renal_urine_gate = 1.0
            max_mg_urine_mmol = None
        renal_eff = renal_function if renal_clearance_factor is None else renal_clearance_factor
        self._clear_calcium(
            minutes * circ,
            renal_function=renal_eff,
            renal_perfusion=renal_perfusion * renal_urine_gate,
        )
        self._step_magnesium(
            minutes * circ,
            renal_clearance_factor=renal_eff,
            renal_perfusion=renal_perfusion * renal_urine_gate,
            max_urine_mmol=max_mg_urine_mmol,
        )
        temp_q10 = 2.0 ** ((clamp(temp_c, 18.0, 42.0) - 37.0) / 10.0) if temp_c != 37.0 else 1.0
        self._metabolize_buffers(minutes, hepatic_function, oxygen_supply, temp_c=temp_c, temp_q10=temp_q10)
        if self.rbc_23dpg_fraction < 1.0 and circ > 0.0:
            # In-vivo regeneration of transfused RBC 2,3-DPG over ~12-24 h (tau ~14 h;
            # Valeri and Collins 1971 human 24-h 2,3-DPG and P50 recovery).
            self.rbc_23dpg_fraction = min(
                1.0,
                1.0 - (1.0 - self.rbc_23dpg_fraction) * math.exp(-minutes * oxygen_supply * circ / 840.0),
            )
        self._renal_balance(
            minutes, eff_renal_ph, eff_renal_paco2, resting_paco2, renal_function, renal_perfusion,
            renal_clearance_factor=renal_clearance_factor,
            oxygen_supply=oxygen_supply,
            temp_c=temp_c,
            temp_q10=temp_q10,
        )
        osm_frac = -math.expm1(-dt * circ / 2.0) if circ > 0.0 else 0.0
        osmotic_plasma_ml = self._equilibrate_cell_water(osm_frac)
        self._exchange_potassium(
            minutes, epinephrine, ph=ph, paco2=paco2, resting_paco2=resting_paco2,
            succinylcholine_ce=succinylcholine_ce, mh_severity=mh_severity,
            oxygen_supply=oxygen_supply, lactate_acid_meq_l=lactate_acid_meq_l,
            insulin_k_uptake=insulin_k_uptake,
            renal_function=renal_function,
        )
        if synced:
            return osmotic_plasma_ml
        ecf_l = self.active_ecf_l
        inv_ecf = 1.0 / ecf_l
        amounts = self.amounts
        after_na = self.concentration("sodium")
        after_k = self.concentration("potassium")
        after_cl = self.concentration("chloride")
        after_mg = self.serum_magnesium()
        after_ac = self.plasma_acetate
        after_gl = self.plasma_gluconate
        after_cit = self.citrate_mmol / (ecf_l + 0.1 * self.lean_mass_kg) if self.citrate_mmol > 0.0 else 0.0
        after_alb = (self.active_plasma_albumin_g + self.interstitial_albumin_g) * inv_ecf
        after_ica, _ = self._ionized_calcium_pair(ph, after_alb, after_gl, active_ecf=ecf_l, ph_validated=True)
        after_plasma_alb = self.plasma_albumin_g_l
        after_phos = amounts["phosphate"] * inv_ecf
        after_dpg = self.rbc_23dpg_fraction

        if circ > 0.0:
            self._arterial_na = max(0.0, advance_arterial_lag(self._arterial_na, before_na, after_na, dt, circ, 8.0))
            self._arterial_k = max(0.0, advance_arterial_lag(self._arterial_k, before_k, after_k, dt, circ, 8.0))
            self._arterial_cl = max(0.0, advance_arterial_lag(self._arterial_cl, before_cl, after_cl, dt, circ, 8.0))
            self._arterial_mg = max(0.0, advance_arterial_lag(self._arterial_mg, before_mg, after_mg, dt, circ, 8.0))
            self._arterial_acetate = max(
                0.0, advance_arterial_lag(self._arterial_acetate, before_ac, after_ac, dt, circ, 8.0),
            )
            self._arterial_gluconate = max(
                0.0, advance_arterial_lag(self._arterial_gluconate, before_gl, after_gl, dt, circ, 8.0),
            )
            self._arterial_citrate = max(
                0.0, advance_arterial_lag(self._arterial_citrate, before_cit, after_cit, dt, circ, 8.0),
            )
            self._arterial_ica = max(
                0.0, advance_arterial_lag(self._arterial_ica, before_ica, after_ica, dt, circ, 8.0),
            )
            self._arterial_alb = max(
                0.0, advance_arterial_lag(self._arterial_alb, before_alb, after_alb, dt, circ, 8.0),
            )
            self._arterial_plasma_alb = max(
                0.0, advance_arterial_lag(self._arterial_plasma_alb, before_plasma_alb, after_plasma_alb, dt, circ, 8.0),
            )
            self._arterial_phosphate = max(
                0.0, advance_arterial_lag(self._arterial_phosphate, before_phos, after_phos, dt, circ, 8.0),
            )
            self._arterial_dpg = clamp01(
                advance_arterial_lag(self._arterial_dpg, before_dpg, after_dpg, dt, circ, 8.0),
            )
        self._arterial_ica_ph = ph

        self._last_central_na = after_na
        self._last_central_k = after_k
        self._last_central_cl = after_cl
        self._last_central_mg = after_mg
        self._last_central_acetate = after_ac
        self._last_central_gluconate = after_gl
        self._last_central_citrate = after_cit
        self._last_central_ica = after_ica
        self._last_central_alb = after_alb
        self._last_central_plasma_alb = after_plasma_alb
        self._last_central_phosphate = after_phos
        self._last_central_dpg = after_dpg
        if (
            circ == 1.0
            and self._arterial_na == after_na
            and self._arterial_k == after_k
            and self._arterial_cl == after_cl
            and self._arterial_mg == after_mg
            and self._arterial_acetate == after_ac
            and self._arterial_gluconate == after_gl
            and self._arterial_citrate == after_cit
            and self._arterial_ica == after_ica
            and self._arterial_alb == after_alb
            and self._arterial_plasma_alb == after_plasma_alb
            and self._arterial_phosphate == after_phos
            and self._arterial_dpg == after_dpg
        ):
            self._arterial_synced = True
        self._ica_cache_key = None
        self._ica_cache_val = 0.0
        return osmotic_plasma_ml

    def _metabolize_buffers(
        self,
        minutes: float,
        hepatic_function: float,
        oxygen_supply: float,
        *,
        temp_c: float = 37.0,
        temp_q10: float | None = None,
    ) -> None:
        if (
            self.citrate_mmol <= 0.0
            and self.d_lactate_mmol <= 0.0
            and self.stored_rbc_acid_mmol <= 0.0
            and self.acetate_mmol <= 0.0
            and self.acetate_unmixed_mmol <= 0.0
            and self.gluconate_mmol <= 0.0
            and self.gluconate_unmixed_mmol <= 0.0
        ):
            return
        # Kramer 2003: control Vdss 21 L and clearance 710 mL/min, with cirrhotic
        # clearance ~48% of control (matched at hepatic_function = 0.5).
        # Ludbrook and Wynn 1958: 28-29 °C hypothermia lowers citrate clearance to ~65%
        # of normothermic (Q10 ~2.0 on the ~80% hepatic fraction, 20% renal).
        oxy = clamp01(oxygen_supply)
        circ = self._circulation
        if circ <= 0.0:
            return
        if temp_q10 is None:
            temp_q10 = 2.0 ** ((clamp(temp_c, 18.0, 42.0) - 37.0) / 10.0) if temp_c != 37.0 else 1.0
        citrate_removed = d_removed = rbc_acid_removed = acet_removed = gluc_met = 0.0
        if self.citrate_mmol > 0.0:
            citrate_temp = 0.20 + 0.80 * temp_q10
            hepatic_citrate = 0.05 + 0.95 * (max(0.0, hepatic_function) ** 1.15)
            citrate_rate = (
                0.710 * self.lean_mass_kg / 70.0 / self.citrate_volume_l * hepatic_citrate * citrate_temp * oxy * circ
            )
            citrate_removed = self.citrate_mmol * -math.expm1(-citrate_rate * minutes)
            self.citrate_mmol -= citrate_removed
        if self.d_lactate_mmol > 0.0:
            d_removed = self.d_lactate_mmol * -math.expm1(
                -0.012 * self.lean_mass_kg / self.lactate_volume_l * hepatic_function * temp_q10 * oxy * circ * minutes,
            )
            self.d_lactate_mmol -= d_removed
        if self.stored_rbc_acid_mmol > 0.0:
            rbc_acid_rate = 0.045 * (0.25 + 0.75 * hepatic_function) * temp_q10 * oxy * circ
            rbc_acid_removed = self.stored_rbc_acid_mmol * -math.expm1(-rbc_acid_rate * minutes)
            self.stored_rbc_acid_mmol -= rbc_acid_removed
        if self.acetate_unmixed_mmol > 0.0:
            self.acetate_unmixed_mmol *= math.exp(-_ACETATE_MIXING_PER_MIN * minutes * circ)
            if self.acetate_unmixed_mmol < 1e-9:
                self.acetate_unmixed_mmol = 0.0
        if self.acetate_mmol > 0.0 and self.active_ecf_l > 0.0:
            # Davies 2011; Weinberg 2018: rapid aerobic acetate clearance (~300 mmol/h healthy
            # capacity, 60% extrahepatic/muscle preserved in hepatic impairment). In profound
            # canine hemorrhagic shock (MAP 30 mmHg; Kveim and Nesbakken 1979), steady-state
            # plasma acetate rises markedly under constant loading, indicating reduced effective
            # clearance capacity at very low O2 delivery while net oxidation still outpaces lactate.
            extrahepatic_oxy = oxy ** 0.55 if oxy > 0.0 else 0.0
            acet_vmax = (
                5.0 * (self.lean_mass_kg / 70.0)
                * (0.60 * extrahepatic_oxy + 0.40 * max(0.0, hepatic_function) * oxy)
                * temp_q10
                * circ
            )
            if acet_vmax > 0.0:
                ecf = self.active_ecf_l
                prev_acet = self.acetate_mmol
                c_acet = prev_acet / ecf
                k_acet = acet_vmax / (ecf * (2.0 + c_acet))
                acet_removed = prev_acet * -math.expm1(-k_acet * minutes)
                self.acetate_mmol = max(0.0, prev_acet - acet_removed)
                if self.acetate_mmol < 1e-9:
                    self.acetate_mmol = 0.0
                    self.acetate_unmixed_mmol = 0.0
                elif prev_acet > 0.0:
                    self.acetate_unmixed_mmol *= self.acetate_mmol / prev_acet
        if self.gluconate_unmixed_mmol > 0.0:
            self.gluconate_unmixed_mmol *= math.exp(-_GLUCONATE_MIXING_PER_MIN * minutes * circ)
            if self.gluconate_unmixed_mmol < 1e-9:
                self.gluconate_unmixed_mmol = 0.0
        if self.gluconate_mmol > 0.0 and self.active_ecf_l > 0.0:
            # Davies 2011; Weinberg 2018; Chaussard 2020: ~20% slow metabolic clearance
            # alongside ~80% unchanged renal excretion in _renal_balance.
            cl_gluc_met = (
                0.017 * (self.lean_mass_kg / 70.0)
                * (0.35 + 0.65 * max(0.0, hepatic_function))
                * temp_q10 * oxy * circ
            )
            if cl_gluc_met > 0.0:
                prev_gluc = self.gluconate_mmol
                gluc_met = prev_gluc * -math.expm1(-(cl_gluc_met / self.active_ecf_l) * minutes)
                self.gluconate_mmol = max(0.0, prev_gluc - gluc_met)
                if self.gluconate_mmol < 1e-9:
                    self.gluconate_mmol = 0.0
                    self.gluconate_unmixed_mmol = 0.0
                elif prev_gluc > 0.0:
                    self.gluconate_unmixed_mmol *= self.gluconate_mmol / prev_gluc
        organic_base = 3.0 * citrate_removed + d_removed + acet_removed + gluc_met
        self.base_meq += organic_base + rbc_acid_removed
        # Chioléro 1993: aerobic oxidation of exogenous sodium lactate lowers RER
        # (0.85 -> 0.75) and pulmonary VCO2 (-5.3%) as bicarbonate is retained; extended
        # here to citrate, acetate, and gluconate oxidation rather than scavenging 1 mmol
        # endogenous CO2 per mEq base.
        self.metabolized_organic_carbon_mmol += 0.85 * organic_base

    def _renal_balance(self, minutes: float, ph: float, paco2: float, resting_paco2: float,
                       renal_function: float, renal_perfusion: float, *,
                       renal_clearance_factor: float | None = None,
                       oxygen_supply: float = 1.0,
                       temp_c: float = 37.0,
                       temp_q10: float | None = None) -> None:
        if temp_q10 is None:
            temp_q10 = 2.0 ** ((clamp(temp_c, 18.0, 42.0) - 37.0) / 10.0) if temp_c != 37.0 else 1.0
        basal_max = 0.7 * self.lean_mass_kg / 1440.0
        basal = basal_max * temp_q10 * clamp01(oxygen_supply) * self._circulation
        urine = self.urine_pending_l
        renal_eff = renal_function if renal_clearance_factor is None else renal_clearance_factor
        capacity = clamp01(
            min(
                max(0.0, renal_eff) * clamp01(renal_perfusion),
                urine / (0.5 * self.lean_mass_kg / 1000.0 / 60.0 * minutes),
            )
        )
        active_ecf = self.active_ecf_l
        if capacity > 0.0:
            paco2 = max(1.0, paco2)
            resting_paco2 = max(1.0, resting_paco2)
            target_pco2 = max(15.0, min(70.0, paco2))
            delta = target_pco2 - resting_paco2
            resting_hco3 = self._cached_resting_hco3(resting_paco2)
            target_hco3 = max(1.0, resting_hco3 + (0.48 if delta >= 0.0 else 0.40) * delta)
            target_ph = plasma_ph(target_hco3, target_pco2)
            target_be = standard_base_excess(target_ph, target_hco3)
            current_be = standard_base_excess(ph, plasma_bicarbonate(ph, paco2))
            # Endpoints follow González 2018 and Krapf 1991, which measured steady
            # states; the 24 and 12 h adaptation times are teaching values.
            tau = 1440.0 if delta >= 0.0 else 720.0
            extra = (target_be - current_be) * active_ecf / tau
            net_acid = max(-10.0 * basal_max, min(4.0 * basal_max, basal + extra)) * capacity * minutes
        else:
            net_acid = 0.0
        ecf_before = active_ecf + urine
        if urine > 0.0 and ecf_before > 0.0:
            conc_na = self.amounts["sodium"] / ecf_before
            conc_k = self.amounts["potassium"] / ecf_before
            conc_cl = self.amounts["chloride"] / ecf_before
            conc_mg = self.amounts["magnesium"] / ecf_before
            conc_pi = self.amounts["phosphate"] / ecf_before
            max_na = min(self.amounts["sodium"], urine * conc_na)
            # Human maximal urinary [K+] saturates near ~150 mmol/L even in severe hyperkalemia.
            potassium = min(self.amounts["potassium"], urine * min(150.0, 25.0 * (conc_k / 4.0) ** 2))
            # Exogenous MgSO4 clears electroneutrally with SO4^2- in _step_magnesium;
            # keep urine SID balance anchored to resting Mg so MgSO4 does not shift base_meq.
            # If Mg-free dilution brings total [Mg2+] below resting while exogenous MgSO4 remains,
            # clear its proportional share electroneutrally rather than trapping _mgso4_ecf_mmol.
            magnesium = min(self.amounts["magnesium"], urine * min(conc_mg, _MAGNESIUM_RESTING))
            if self._mgso4_ecf_mmol > 0.0 and self.amounts["magnesium"] > 0.0:
                so4_urine_mg = min(
                    self._mgso4_ecf_mmol,
                    magnesium * clamp01(self._mgso4_ecf_mmol / self.amounts["magnesium"]),
                )
            else:
                so4_urine_mg = 0.0
            calcium = min(self.amounts["calcium"], urine * 0.5)
            phosphate = min(self.amounts["phosphate"], urine * conc_pi)
        else:
            conc_na = conc_cl = max_na = potassium = magnesium = so4_urine_mg = calcium = phosphate = 0.0
        non_na_cations = potassium + 2.0 * (calcium + max(0.0, magnesium - so4_urine_mg))
        basal_cap = basal * capacity * minutes
        if urine > 0.0:
            # Cap urinary HCO3- (~150 mM) and NH4+ (~200 mM) concentrations before osmolar scaling.
            net_acid = clamp(net_acid, basal_cap - urine * 150.0, basal_cap + urine * 200.0)
        net_acid = max(-max_na - non_na_cations, net_acid)
        compensation = net_acid - basal_cap
        hypo_conserve = clamp01((138.0 - conc_na) / 6.0) if urine > 0.0 else 0.0
        gluconate_urine = 0.0
        prev_gluc = self.gluconate_mmol
        if prev_gluc > 0.0 and urine > 0.0 and ecf_before > 0.0 and minutes > 0.0:
            gluc_rf = renal_function if renal_clearance_factor is None else max(0.0, renal_clearance_factor)
            urine_gate = clamp01(urine / (0.15 * self.lean_mass_kg / 1000.0 / 60.0 * minutes))
            cl_gluc_ren = (
                0.068 * (self.lean_mass_kg / 70.0)
                * gluc_rf * clamp01(renal_perfusion) * urine_gate * self._circulation
            )
            if cl_gluc_ren > 0.0:
                raw_gluc_urine = prev_gluc * -math.expm1(-(cl_gluc_ren / ecf_before) * minutes)
                # Respect renal medullary concentrating limit and ADH-suppressed dilute urine
                # during hyponatremia so obligate gluconate does not force supraphysiologic
                # urine osmolarity or waste sodium.
                max_gluc_conc = 300.0 * (1.0 - 0.85 * hypo_conserve)
                gluconate_urine = min(raw_gluc_urine, urine * max_gluc_conc)
        self.urine_pending_l = 0.0
        # Fixed acid leaves with its own unmeasured anions. Compensation excretes
        # ammonium chloride or retains chloride, while volume-expansion natriuresis
        # excretes additional isotonic NaCl (Reid 2003; Chowdhury 2012) so urine SID
        # remains -compensation without causing hypernatremia. During hypotonic
        # hyponatremia (e.g. D5W free-water loading), ADH suppression spares NaCl and
        # excretes dilute electrolyte-free water instead of wasting sodium.
        # Unmetabolized gluconate leaves as an obligate strong anion in urine,
        # displacing urinary Cl- first so renal gluconate loss adds zero base.
        salt_scale = 1.0 - 0.85 * hypo_conserve
        natriuresis_share = (
            clamp01((ecf_before - self.initial_ecf_l) / 1.5) * (1.0 - hypo_conserve)
            if urine > 0.0 and ecf_before > self.initial_ecf_l
            else 0.0
        )
        base_na_conc = max(0.0, conc_cl * salt_scale - non_na_cations / urine) if urine > 0.0 else 0.0
        extra_nacl = (
            urine * min(max(0.0, conc_na - base_na_conc), 45.0) * natriuresis_share
            if natriuresis_share > 0.0
            else 0.0
        )
        raw_chloride = max(0.0, urine * conc_cl * salt_scale + compensation + extra_nacl)
        chloride = min(self.amounts["chloride"], max(0.0, raw_chloride - gluconate_urine))
        target_na = chloride + gluconate_urine - compensation - non_na_cations
        if target_na >= 0.0:
            sodium = min(self.amounts["sodium"], target_na)
            if sodium < target_na:
                chloride = max(0.0, chloride - (target_na - sodium))
        else:
            sodium = 0.0
            chloride = min(self.amounts["chloride"], max(0.0, non_na_cations + compensation - gluconate_urine))
        if urine > 0.0:
            # Enforce a joint medullary concentrating ceiling (~800 mOsm/L electrolyte osmolarity
            # leaving headroom for urea within the ~1200 mOsm/L human medullary maximum) and
            # <= 300 mmol/L urinary [Na+], scaling all urinary ions and compensation uniformly
            # to preserve exact Stewart electroneutrality.
            max_elec_osm = 800.0 * (1.0 - 0.65 * hypo_conserve)
            max_u_na = 300.0 * (1.0 - 0.70 * hypo_conserve)
            elec_osm = (
                sodium + potassium + calcium + magnesium
                + chloride + gluconate_urine + phosphate + abs(compensation)
            ) / urine
            osm_scale = 1.0
            if elec_osm > max_elec_osm and elec_osm > 0.0:
                osm_scale = min(osm_scale, max_elec_osm / elec_osm)
            if sodium > urine * max_u_na and sodium > 0.0:
                osm_scale = min(osm_scale, (urine * max_u_na) / sodium)
            if osm_scale < 1.0:
                sodium *= osm_scale
                potassium *= osm_scale
                chloride *= osm_scale
                calcium *= osm_scale
                magnesium *= osm_scale
                so4_urine_mg *= osm_scale
                phosphate *= osm_scale
                gluconate_urine *= osm_scale
                compensation *= osm_scale
                non_na_cations *= osm_scale
                net_acid = basal_cap + compensation
        if gluconate_urine > 0.0 and prev_gluc > 0.0:
            self.gluconate_mmol = max(0.0, prev_gluc - gluconate_urine)
            if self.gluconate_mmol < 1e-9:
                self.gluconate_mmol = 0.0
                self.gluconate_unmixed_mmol = 0.0
            else:
                self.gluconate_unmixed_mmol *= self.gluconate_mmol / prev_gluc
        self.renal_base_meq += compensation
        self.net_acid_excretion_mmol += net_acid
        self.fixed_acid_mmol += basal * minutes
        sid_excreted = sodium + non_na_cations - chloride - gluconate_urine
        self.base_meq += -sid_excreted - basal * (1.0 - capacity) * minutes
        bicarbonate = max(0.0, -net_acid)
        self.bicarbonate_excreted_mmol += bicarbonate
        amounts = self.amounts
        amounts["sodium"] -= sodium
        amounts["potassium"] -= potassium
        amounts["chloride"] -= chloride
        amounts["calcium"] -= calcium
        amounts["magnesium"] -= magnesium
        amounts["phosphate"] -= phosphate
        if so4_urine_mg > 0.0:
            self._mgso4_ecf_mmol = max(0.0, self._mgso4_ecf_mmol - so4_urine_mg)
        if potassium > 0.0 and (self._lysed_k_mmol > 0.0 or self._exo_k_load_mmol > 0.0):
            basal_k_urine = urine * 25.0
            excess_k_urine = max(0.0, potassium - basal_k_urine)
            pool_k = self._lysed_k_mmol + self._exo_k_load_mmol
            if excess_k_urine > 0.0 and pool_k > 0.0:
                clear_frac = min(1.0, excess_k_urine / pool_k)
                self._lysed_k_mmol = max(0.0, self._lysed_k_mmol * (1.0 - clear_frac))
                self._exo_k_load_mmol = max(0.0, self._exo_k_load_mmol * (1.0 - clear_frac))

    def _exchange_potassium(
        self, minutes: float, epinephrine: float, *, ph: float = 7.4,
        paco2: float = 40.0, resting_paco2: float = 40.0,
        succinylcholine_ce: float = 0.0, mh_severity: float = 0.0,
        oxygen_supply: float = 1.0, lactate_acid_meq_l: float = 0.0,
        insulin_k_uptake: float = 0.0, renal_function: float = 1.0,
    ) -> None:
        # Reversible transcellular K+ shifts (beta-2, insulin, succinylcholine, bidirectional pH),
        # saturable acute exogenous K+ extrarenal buffering impaired in ESRD (Allon 1993),
        # and cumulative rhabdomyolytic (MH) and severe hypoxic cellular K+ leak.
        if mh_severity > 0.0:
            rhabdo_ceiling = max(1.0, 9.5 * self.initial_ecf_l)
            rhabdo_headroom = clamp01(1.0 - self._lysed_k_mmol / rhabdo_ceiling)
            self._lysed_k_mmol += 0.075 * self.lean_mass_kg * (mh_severity ** 2) * rhabdo_headroom * minutes
        if oxygen_supply < 0.50:
            hypox = clamp01((0.50 - oxygen_supply) / 0.50)
            self._lysed_k_mmol += 0.015 * self.lean_mass_kg * hypox * minutes
        # Slow passive redistribution/cellular recovery over hours once lysis stops.
        if self._lysed_k_mmol > 0.0:
            recovery_gate = (
                clamp01((0.10 - mh_severity) / 0.10)
                * clamp01((oxygen_supply - 0.45) / 0.15)
                * self._circulation
            )
            if recovery_gate > 0.0:
                self._lysed_k_mmol *= math.exp(-minutes * recovery_gate / 240.0)
        self._lysed_k_mmol = min(self._lysed_k_mmol, 0.5 * self.cell_k_mmol)

        total = self.cell_k_mmol + self.amounts["potassium"]
        atp_gate = clamp01(oxygen_supply / 0.25)
        uremia = clamp01((0.35 - clamp01(renal_function)) / 0.30)
        if self._exo_k_load_mmol > 0.0 and self._circulation > 0.0:
            # Acute exogenous K+ loads assimilate slowly into ICF (Allon 1993: impaired
            # in ESRD, where ~65-70% stays in ECF through 180 min absent insulin/dialysis).
            exo_tau_min = 180.0 + 720.0 * uremia
            self._exo_k_load_mmol *= math.exp(-minutes * atp_gate * self._circulation / exo_tau_min)
            if self._exo_k_load_mmol < 1e-6:
                self._exo_k_load_mmol = 0.0
        # Allon and Shanklin 1991: enhanced alpha-adrenergic K+ efflux in ESRD blunts
        # net epinephrine hypokalemia while leaving insulin-mediated K+ uptake intact.
        epi_beta_scale = 1.0 - 0.50 * uremia
        beta = (
            0.20 * hill_function(epinephrine, 0.6, 2.0) * epi_beta_scale
            if epinephrine > 0.0
            else 0.0
        ) * atp_gate
        sux_ce = max(0.0, succinylcholine_ce)
        active_ecf = self.active_ecf_l
        if sux_ce > 0.0 or self._sux_k_efflux_mmol > 0.0:
            # Martyn and Richtsfeld 2006: depolarizing nicotinic K+ efflux rises +0.5 mEq/L, peaking at 2-5 min
            # faster than slower metabolic/beta-2 transcellular equilibration.
            sux_target_mmol = 0.22 * hill_function(sux_ce, 1.5, 2.0) * (0.65 * active_ecf * 4.0) if sux_ce > 0.0 else 0.0
            sux_tau = 1.2 if sux_target_mmol > self._sux_k_efflux_mmol else 3.5
            sux_delta = (sux_target_mmol - self._sux_k_efflux_mmol) * -math.expm1(-minutes / sux_tau)
            if sux_delta < 0.0:
                sux_delta *= self._circulation
            sux_delta = min(self.cell_k_mmol, max(-self.cell_na_mmol, sux_delta))
            self._sux_k_efflux_mmol = max(0.0, self._sux_k_efflux_mmol + sux_delta)
            self.amounts["potassium"] += sux_delta
            self.cell_k_mmol -= sux_delta
            self.amounts["sodium"] -= sux_delta
            self.cell_na_mmol += sux_delta

        delta_ph = ph - self.resting_ph
        if delta_ph < 0.0:
            # Adrogué and Madias 1981; Orringer 1977: mineral metabolic acidemia
            # drives substantial K+ efflux (~0.40 mEq/L per 0.1 pH), acute
            # respiratory acidemia causes a modest shift (~0.10-0.13 mEq/L per
            # 0.1 pH), and organic/lactic acidemia causes negligible direct shift.
            eff_paco2 = max(10.0, paco2)
            ref_paco2 = max(10.0, resting_paco2)
            resting_hco3 = self._cached_resting_hco3(ref_paco2)
            acute_hco3 = max(1.0, resting_hco3 + 0.10 * max(0.0, eff_paco2 - ref_paco2))
            resp_ph = plasma_ph(acute_hco3, eff_paco2)
            resp_drop = min(-delta_ph, max(0.0, self.resting_ph - resp_ph))
            metab_drop = max(0.0, -delta_ph - resp_drop)
            if metab_drop > 0.0:
                organic_meq_l = max(0.0, lactate_acid_meq_l)
                if active_ecf > 0.0 and (self.acetate_mmol > 0.0 or self.gluconate_mmol > 0.0):
                    organic_meq_l += (self.acetate_mmol + self.gluconate_mmol) / active_ecf
                if self.d_lactate_mmol > 0.0 and self.lactate_volume_l > 0.0:
                    organic_meq_l += self.d_lactate_mmol / self.lactate_volume_l
                if self.citrate_mmol > 0.0 and self.citrate_volume_l > 0.0:
                    organic_meq_l += 3.0 * self.citrate_mmol / self.citrate_volume_l
                if organic_meq_l > 0.0:
                    # Partition metabolic acidemia in SBE space (mEq/L of total ECF buffer base)
                    # so organic anions (lactic, canine Oster 1978; Adrogué and Madias 1981) do
                    # not erase coexisting mineral acidosis under respiratory compensation.
                    curr_hco3 = plasma_bicarbonate(ph, eff_paco2)
                    curr_sbe = standard_base_excess(ph, curr_hco3)
                    base_sbe = standard_base_excess(self.resting_ph, resting_hco3)
                    total_metab_deficit = max(0.0, base_sbe - curr_sbe)
                    if total_metab_deficit > 1e-6:
                        mineral_share = clamp01(1.0 - organic_meq_l / total_metab_deficit)
                        mineral_drop = metab_drop * mineral_share
                    else:
                        mineral_drop = 0.0
                else:
                    mineral_drop = metab_drop
            else:
                mineral_drop = 0.0
            ph_efflux = (
                1.05 * mineral_drop
                + 0.45 * max(0.0, mineral_drop - 0.25)
                + 0.28 * resp_drop
            )
            ph_uptake = 0.0
        else:
            ph_efflux = 0.0
            ph_uptake = 0.50 * delta_ph
        efflux = 1.0 + ph_efflux
        uptake_drive = 1.0 + beta + ph_uptake
        partition = 35.0 * uptake_drive / efflux
        exo_k = min(self._exo_k_load_mmol, max(0.0, total - self._lysed_k_mmol - self._sux_k_efflux_mmol))
        intact_total = max(0.0, total - self._lysed_k_mmol - self._sux_k_efflux_mmol - exo_k)
        lysed_ecf_share = self._lysed_k_mmol / uptake_drive
        exo_ecf_share = exo_k * (0.38 + 0.32 * uremia) / uptake_drive
        base_target_k = (
            intact_total * active_ecf / (active_ecf + self.icf_l * partition)
            + lysed_ecf_share
            + exo_ecf_share
            + self._sux_k_efflux_mmol
        )
        # Insulin-mediated Na+/K+-ATPase shift (DeFronzo 1980; Alvestrand 1984;
        # Allon and Copkney 1990; Chothia 2014): plasma ΔK (mmol/L) is largely
        # independent of baseline K+ and preserved in uremia, but requires aerobic ATP.
        ins_shift_mmol = max(0.0, insulin_k_uptake) * active_ecf * atp_gate
        target_k = max(min(base_target_k, 1.8 * active_ecf), base_target_k - ins_shift_mmol)
        moved = (self.amounts["potassium"] - target_k) * -math.expm1(-minutes / 5.0)
        if moved > 0.0:
            moved *= self._circulation
        moved = min(self.cell_na_mmol, max(-self.cell_k_mmol, moved))
        self.amounts["potassium"] -= moved
        self.cell_k_mmol += moved
        self.amounts["sodium"] += moved
        self.cell_na_mmol -= moved

    def _clear_calcium(
        self, minutes: float, *, renal_function: float = 1.0, renal_perfusion: float = 1.0,
    ) -> None:
        if self.calcium_unmixed_mmol > 0.0:
            self.calcium_unmixed_mmol *= math.exp(-_CALCIUM_MIXING_PER_MIN * minutes)
        # Bolan 2001: elevated PTH did not restore citrate-induced calcium loss
        # within 90 min; Ansari 2025 2-cpt clearance operates on central plasma excess
        # gated on positive whole-body calcium excess so hypocalcemic boluses never clear into deficit.
        active_ecf = self.active_ecf_l
        resting_ca = active_ecf * self._total_calcium(self.calcium_set_point, self.resting_ph, active_ecf=active_ecf)
        body_excess = self.amounts["calcium"] - resting_ca
        if body_excess > 0.0:
            central_excess = body_excess + self.calcium_unmixed_mmol * (active_ecf / self._central_ca_vol_l)
            clearance_rate = _CALCIUM_CLEARANCE_PER_MIN * (
                0.25 + 0.75 * clamp(renal_function, 0.0, 2.0) * clamp01(renal_perfusion)
            )
            cleared = min(body_excess, central_excess * -math.expm1(-clearance_rate * minutes))
            self.amounts["calcium"] -= cleared
            exo_cleared = min(cleared, self.exogenous_calcium_mmol)
            self.exogenous_calcium_mmol -= exo_cleared
            self.base_meq -= 2.0 * exo_cleared
            endo_cleared = cleared - exo_cleared
            if endo_cleared > 0.0:
                self.amounts["chloride"] = max(0.0, self.amounts["chloride"] - 2.0 * endo_cleared)

    def _citrate_calcium(self, free: float, *, active_ecf: float | None = None) -> float:
        if self.citrate_mmol == 0.0:
            return 0.0
        cit_vol = self.citrate_volume_l if active_ecf is None else (active_ecf + 0.1 * self.lean_mass_kg)
        return self.citrate_mmol / cit_vol * free / (_CITRATE_KD + free)

    def _gluconate_binding(self) -> float:
        if self.gluconate_mmol <= 0.0 and self.gluconate_unmixed_mmol <= 0.0:
            return 0.0
        return self.plasma_gluconate / _GLUCONATE_CA_KD

    def _total_calcium(self, free: float, ph: float, *, active_ecf: float | None = None) -> float:
        ecf = self.active_ecf_l if active_ecf is None else active_ecf
        ecf_alb = (self.active_plasma_albumin_g + self.interstitial_albumin_g) / ecf
        return (
            free * (1.0 + _albumin_binding(ecf_alb, ph) + self._gluconate_binding())
            + self._citrate_calcium(free, active_ecf=ecf)
        )

    def _ionized_calcium_from_total(
        self,
        total: float,
        ph: float,
        *,
        ecf_alb: float | None = None,
        glu_bind: float | None = None,
        active_ecf: float | None = None,
        ph_validated: bool = False,
    ) -> float:
        eff_ph = ph if (ph_validated or math.isfinite(ph)) else self.ph
        if ecf_alb is None:
            ecf = self.active_ecf_l if active_ecf is None else active_ecf
            alb = (self.active_plasma_albumin_g + self.interstitial_albumin_g) / ecf
        else:
            alb = ecf_alb
        gbind = self._gluconate_binding() if glu_bind is None else glu_bind
        a = 1.0 + _albumin_binding(alb, eff_ph) + gbind
        if self.citrate_mmol == 0.0:
            return total / a
        cit_vol = self.citrate_volume_l if active_ecf is None else (active_ecf + 0.1 * self.lean_mass_kg)
        return _solve_citrate_ca_free(total, a, self.citrate_mmol / cit_vol)

    def _ionized_calcium_pair(
        self,
        ph: float,
        ecf_alb: float,
        plasma_glu: float,
        *,
        active_ecf: float | None = None,
        ph_validated: bool = False,
    ) -> tuple[float, float]:
        """Compute (ionized_calcium(ph), ionized_calcium(resting_ph)) sharing total Ca, albumin, and gluconate."""
        eff_ph = ph if (ph_validated or math.isfinite(ph)) else self.ph
        ecf = self.active_ecf_l if active_ecf is None else active_ecf
        total = (
            self.amounts["calcium"] / ecf
            + self.calcium_unmixed_mmol / self._central_ca_vol_l
        )
        glu_bind = plasma_glu / _GLUCONATE_CA_KD if plasma_glu > 0.0 else 0.0
        ica = self._ionized_calcium_from_total(
            total, eff_ph, ecf_alb=ecf_alb, glu_bind=glu_bind, active_ecf=ecf, ph_validated=True,
        )
        if abs(eff_ph - self.resting_ph) < 1e-9:
            return ica, ica
        ica_rest = self._ionized_calcium_from_total(
            total, self.resting_ph, ecf_alb=ecf_alb, glu_bind=glu_bind, active_ecf=ecf, ph_validated=True,
        )
        return ica, ica_rest

    def _ionized_calcium_mixed(self, ph: float) -> float:
        eff_ph = ph if math.isfinite(ph) else self.ph
        ecf = self.active_ecf_l
        return self._ionized_calcium_from_total(
            self.amounts["calcium"] / ecf, eff_ph, active_ecf=ecf, ph_validated=True,
        )

    def ionized_calcium(self, ph: float) -> float:
        """Plasma ionized calcium, including injected calcium not yet mixed through extracellular fluid."""
        eff_ph = clamp_finite(ph, 5.0, 9.5, self.ph)
        ecf = self.active_ecf_l
        ca_amt = self.amounts["calcium"]
        ca_unmixed = self.calcium_unmixed_mmol
        p_alb = self.active_plasma_albumin_g
        i_alb = self.interstitial_albumin_g
        cit = self.citrate_mmol
        gluc = self.gluconate_mmol
        gluc_u = self.gluconate_unmixed_mmol
        p_vol = self.active_plasma_l
        key = (eff_ph, ca_amt, ca_unmixed, ecf, p_vol, p_alb, i_alb, cit, gluc, gluc_u)
        if key == self._ica_cache_key:
            return self._ica_cache_val
        if key == self._ica_prev_key:
            return self._ica_prev_val
        total = (
            ca_amt / ecf
            + (ca_unmixed / self._central_ca_vol_l if ca_unmixed != 0.0 else 0.0)
        )
        alb = (p_alb + i_alb) / ecf
        gbind = (
            0.0
            if (gluc <= 0.0 and gluc_u <= 0.0)
            else self.plasma_gluconate / _GLUCONATE_CA_KD
        )
        a = 1.0 + _albumin_binding(alb, eff_ph) + gbind
        if cit == 0.0:
            val = total / a
        else:
            cit_vol = ecf + 0.1 * self.lean_mass_kg
            val = _solve_citrate_ca_free(total, a, cit / cit_vol)
        self._ica_prev_key = self._ica_cache_key
        self._ica_prev_val = self._ica_cache_val
        self._ica_cache_key = key
        self._ica_cache_val = val
        return val

    def _deliver_calcium(self, mmol: float) -> None:
        ecf = self.active_ecf_l
        ca_frac = self._central_ca_vol_l / max(1e-3, ecf)
        vc_frac = self._central_strong_ion_vol_l / max(1e-3, ecf)
        self.amounts["calcium"] += mmol
        self.amounts["chloride"] += 2.0 * mmol
        self.exogenous_calcium_mmol += mmol
        self.calcium_unmixed_mmol += mmol * max(0.0, 1.0 - ca_frac)
        self._strong_ion_unmixed["chloride"] += 2.0 * mmol * max(0.0, 1.0 - vc_frac)

    def give_calcium_chloride(
        self, mmol: float, circulation: float | None = None, *, bolus_push_s: float = 0.0,
    ) -> None:
        if not math.isfinite(mmol) or mmol <= 0.0:
            return
        circ = self._circulation if circulation is None else clamp01(circulation)
        push_s = max(0.0, float(bolus_push_s)) if math.isfinite(bolus_push_s) else 0.0
        if circ >= 1.0 and push_s <= 0.0:
            self._deliver_calcium(mmol)
            return
        # Smooth immediate central pass (100% when push_s == 0, tapering continuously
        # toward 40% for slower pushes) scaled by circulation squared (zero in arrest).
        push_frac = 0.40 + 0.60 * math.exp(-push_s / 5.0)
        immediate = push_frac * (circ * circ) * mmol
        if immediate > 0.0:
            self._deliver_calcium(immediate)
        added = mmol - immediate
        if added <= 1e-12:
            return
        tau = max(5.0, push_s)
        prev = self.pending_calcium_mmol
        if prev + added > 0.0:
            self._ca_push_tau_s = (prev * self._ca_push_tau_s + added * tau) / (prev + added)
        else:
            self._ca_push_tau_s = tau
        self.pending_calcium_mmol = prev + added

    def _deliver_magnesium(self, mmol: float) -> None:
        if mmol <= 0.0:
            return
        self.amounts["magnesium"] += mmol
        self._mgso4_ecf_mmol += mmol
        self.magnesium_unmixed_mmol += mmol * (1.0 - _MAGNESIUM_CENTRAL_FRACTION)

    def _step_magnesium(
        self,
        minutes: float,
        *,
        renal_clearance_factor: float = 1.0,
        renal_perfusion: float = 1.0,
        max_urine_mmol: float | None = None,
    ) -> None:
        if minutes <= 0.0:
            return
        if self.magnesium_unmixed_mmol > 0.0:
            self.magnesium_unmixed_mmol *= math.exp(-_MAGNESIUM_MIXING_PER_MIN * minutes)
            if self.magnesium_unmixed_mmol < 1e-9:
                self.magnesium_unmixed_mmol = 0.0
        active_ecf = self.active_ecf_l
        resting_amount = _MAGNESIUM_RESTING * active_ecf
        excess_ecf = max(0.0, self.amounts["magnesium"] - resting_amount)
        if excess_ecf <= 0.0 and self.magnesium_peripheral_mmol <= 0.0:
            return
        # 2-compartment equilibration of exogenous MgSO4 between ECF and peripheral tissue/bone
        # store (Vdss ~0.37-0.44 L/kg; Lu and Nightingale 2000; Du 2019). Restricting peripheral
        # sequestration to electroneutral MgSO4 preserves exact ECF Stewart charge balance for
        # non-SO4 crystalloid Mg2+ (e.g. Plasma-Lyte), which clears renally paired with 2 Cl-.
        peri_vol = 0.85 * active_ecf
        so4_excess_ecf = min(excess_ecf, max(0.0, self._mgso4_ecf_mmol))
        if peri_vol > 0.0 and active_ecf > 0.0 and (so4_excess_ecf > 0.0 or self.magnesium_peripheral_mmol > 0.0):
            total_so4_excess = so4_excess_ecf + self.magnesium_peripheral_mmol
            target_ecf = total_so4_excess * active_ecf / (active_ecf + peri_vol)
            transfer = (so4_excess_ecf - target_ecf) * -math.expm1(-_MAGNESIUM_PERI_EXCHANGE_PER_MIN * minutes)
            transfer = clamp(transfer, -self.magnesium_peripheral_mmol, so4_excess_ecf)
            if transfer > 0.0:
                self._mgso4_ecf_mmol = max(0.0, self._mgso4_ecf_mmol - transfer)
                self._mgso4_peri_mmol += transfer
            elif transfer < 0.0:
                ret = min(self._mgso4_peri_mmol, -transfer)
                self._mgso4_peri_mmol = max(0.0, self._mgso4_peri_mmol - ret)
                self._mgso4_ecf_mmol += ret
            self.amounts["magnesium"] -= transfer
            self.magnesium_peripheral_mmol += transfer
            excess_ecf = max(0.0, self.amounts["magnesium"] - resting_amount)
        # 100% renal elimination of excess exogenous MgSO4 (electroneutral with SO4^2-);
        # uncapped renal_clearance_factor captures pregnancy hyperfiltration (Brookfield 2016).
        if excess_ecf > 0.0:
            cl_l_min = (
                _MAGNESIUM_CLEARANCE_L_MIN_70KG
                * (self.lean_mass_kg / 70.0)
                * max(0.0, renal_clearance_factor)
                * clamp01(renal_perfusion)
            )
            if cl_l_min > 0.0 and active_ecf > 0.0:
                k_el = cl_l_min / active_ecf
                cleared = excess_ecf * -math.expm1(-k_el * minutes)
                if max_urine_mmol is not None:
                    cleared = min(cleared, max(0.0, max_urine_mmol))
                if cleared <= 0.0:
                    return
                so4_cleared = min(self._mgso4_ecf_mmol, cleared * clamp01(self._mgso4_ecf_mmol / excess_ecf))
                self.amounts["magnesium"] -= cleared
                self._mgso4_ecf_mmol = max(0.0, self._mgso4_ecf_mmol - so4_cleared)
                non_so4_cleared = cleared - so4_cleared
                if non_so4_cleared > 0.0:
                    # Non-MgSO4 magnesium (e.g. Plasma-Lyte) entered base_meq via fluid.sid;
                    # pair its renal elimination with 2 Cl- to preserve Stewart charge balance.
                    self.amounts["chloride"] = max(0.0, self.amounts["chloride"] - 2.0 * non_so4_cleared)

    def give_magnesium_sulfate(
        self, mmol: float, circulation: float | None = None, *, bolus_push_s: float = 60.0,
    ) -> None:
        """Administer IV magnesium sulfate (mmol of Mg2+; 1 g MgSO4·7H2O = 4.057 mmol)."""
        if not math.isfinite(mmol) or mmol <= 0.0:
            return
        circ = self._circulation if circulation is None else clamp01(circulation)
        push_s = max(0.0, float(bolus_push_s)) if math.isfinite(bolus_push_s) else 60.0
        if circ >= 1.0 and push_s <= 0.0:
            self._deliver_magnesium(mmol)
            return
        push_frac = math.exp(-push_s / 6.0)
        immediate = push_frac * (circ * circ) * mmol
        if immediate > 0.0:
            self._deliver_magnesium(immediate)
        added = mmol - immediate
        if added <= 1e-12:
            return
        tau = max(5.0, push_s)
        prev = self.pending_magnesium_mmol
        if prev + added > 0.0:
            self._mg_push_tau_s = (prev * self._mg_push_tau_s + added * tau) / (prev + added)
        else:
            self._mg_push_tau_s = tau
        self.pending_magnesium_mmol = prev + added

    def add_kcl(self, k_meq: float) -> None:
        """Add electroneutral KCl (mEq) to extracellular fluid with central-pass strong-ion mixing."""
        if not math.isfinite(k_meq) or k_meq <= 0.0:
            return
        vc_frac = self._central_strong_ion_vol_l / max(1e-3, self.active_ecf_l)
        self.amounts["potassium"] += k_meq
        self.amounts["chloride"] += k_meq
        unmixed_add = k_meq * max(0.0, 1.0 - vc_frac)
        self._strong_ion_unmixed["potassium"] += unmixed_add
        self._strong_ion_unmixed["chloride"] += unmixed_add
        self._exo_k_load_mmol += k_meq
