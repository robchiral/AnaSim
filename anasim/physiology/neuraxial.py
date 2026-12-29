"""Spinal and epidural neuraxial anesthesia model, including high and total spinal block.

Age-related cephalad spread of 0.5% hyperbaric bupivacaine follows Veering 1988.
Dose-dependent spinal duration and regression kinetics follow Liu 1996 (hyperbaric
bupivacaine 3.75-11.25 mg) and Langesæter 2008. Sensory-motor dissociation
(2.8 segments spinal, 4.6 epidural) and diaphragmatic sparing up to T1 motor block
follow Freund 1967 (lidocaine extended to bupivacaine). Hemodynamic responses for
spinal, plain epidural, and epinephrine-containing epidural follow Ward 1965 and
Rooke 1997 (lidocaine extended to bupivacaine), with term-pregnancy spinal
sympathectomy SVR drop calibrated to Langesæter 2008 and Dyer 2009. High-spinal
cardioaccelerator blockade, preload-sensitive Bezold-Jarisch vagal bradycardia,
and arrest follow Pollard 2001 and Caplan 1988.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from anasim.core.utils import clamp, clamp01, hill_function
from anasim.patient.domain import bounded_number, finite_number


@dataclass(frozen=True, slots=True)
class _NeuraxialDrugSpec:
    bolus_max_conc_pct: float
    infusion_max_conc_pct: float
    spinal_equiv: float
    epidural_equiv: float
    spinal_tau_on: float
    spinal_tau_off: float
    epidural_tau_on: float
    epidural_tau_off: float
    epidural_reserve_tau: float
    epidural_epi_mult: float


_NEURAXIAL_DRUG_SPECS: dict[str, _NeuraxialDrugSpec] = {
    "bupivacaine": _NeuraxialDrugSpec(0.5, 0.5, 1.0, 1.0, 200.0, 8200.0, 360.0, 6000.0, 8200.0, 1.18),
    "ropivacaine": _NeuraxialDrugSpec(0.75, 0.5, 0.75, 0.75, 210.0, 6600.0, 390.0, 5200.0, 7200.0, 1.15),
    "lidocaine": _NeuraxialDrugSpec(2.0, 2.0, 1.0 / 4.5, 0.25, 140.0, 3400.0, 240.0, 3200.0, 5800.0, 1.30),
}
NEURAXIAL_DRUGS = tuple(_NEURAXIAL_DRUG_SPECS)
SPINAL_BARICITIES = ("hyperbaric", "isobaric")


def _normalize_drug(drug: object) -> str:
    if not isinstance(drug, str):
        raise ValueError(
            f"Unsupported neuraxial drug {drug!r}; choose bupivacaine, ropivacaine, or lidocaine"
        )
    drug_norm = drug.strip().lower()
    if drug_norm not in _NEURAXIAL_DRUG_SPECS:
        raise ValueError(
            f"Unsupported neuraxial drug {drug!r}; choose bupivacaine, ropivacaine, or lidocaine"
        )
    return drug_norm


def _bisect_increasing(fn, target: float, hi: float) -> float:
    lo = 0.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _weighted_envelope_density(
    weights: dict[str, float], densities: dict[str, float], total: float, cap: float,
) -> float:
    weighted_d = sum(weights[d] * densities[d] for d in NEURAXIAL_DRUGS) / total
    # Cross-drug surgical top-ups (e.g. 2% lidocaine over 0.1% bupivacaine)
    # bathe surgical roots at least at the denser drug's coverage envelope.
    env_ref = max(1e-6, min(14.0, cap))
    env_d = max(densities[d] * clamp01(weights[d] / env_ref) for d in NEURAXIAL_DRUGS)
    return max(weighted_d, env_d)

# Continuous dermatome scale: 0 = None, 1..5 = S5..S1, 6..10 = L5..L1,
# 11..22 = T12..T1, 23..29 = C8..C2, 30 = Brainstem (total spinal).
_DERMATOME_NAMES = (
    "None",
    "S5", "S4", "S3", "S2", "S1",
    "L5", "L4", "L3", "L2", "L1",
    "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
    "C8", "C7", "C6", "C5", "C4", "C3", "C2",
    "Brainstem",
)

_SITE_REQUIRED_LEVEL = {
    "other": 13.0,            # T10 (lower extremity / pelvic / transurethral)
    "lower_abdominal": 17.0,  # T6 (non-obstetric lower abdominal; cesarean requires T4)
    "upper_abdominal": 19.0,  # T4 (upper abdominal)
}
_SPINAL_DEPOT_CEILING = 54.0
# Hyperbaric spinal gravitational cephalad migration under early Trendelenburg
# tilt and CSF fixation taper (Sinclair 1982; Kim 2007a; Ariyama 2009; Veering 1988).
_SPINAL_TREND_MAX_SHIFT = 2.8
_SPINAL_FIXATION_TAU_S = 660.0
_SPINAL_TREND_MIGRATION_TAU_S = 180.0


def dermatome_label(level: float) -> str:
    """Return clinical dermatome label for a continuous block height (0-30)."""
    if math.isnan(level) or level < 0.5:
        return "None"
    if not math.isfinite(level):
        return _DERMATOME_NAMES[-1]
    idx = int(clamp(round(level), 1, len(_DERMATOME_NAMES) - 1))
    return _DERMATOME_NAMES[idx]


@dataclass(frozen=True, slots=True)
class NeuraxialLevelCheck:
    """Bedside sensory (cold/pinprick) and modified Bromage motor assessment."""

    time: float
    sensory_level: float
    sensory_label: str
    motor_level: float
    motor_label: str
    bromage: int
    mode: str


class NeuraxialModel:
    """Spinal bolus, epidural catheter bolus/infusion, and high/total spinal physiology."""

    def __init__(
        self,
        age: float = 40.0,
        *,
        pregnant: bool = False,
        gestational_age_weeks: float = 0.0,
        height_cm: float = 170.0,
        weight_kg: float = 70.0,
    ) -> None:
        for name, val in (("age", age), ("height_cm", height_cm), ("weight_kg", weight_kg)):
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(gestational_age_weeks, bool) or not math.isfinite(float(gestational_age_weeks)) or float(gestational_age_weeks) < 0.0:
            raise ValueError("gestational_age_weeks must be finite and non-negative")
        self.age = float(age)
        ga = float(gestational_age_weeks)
        if ga <= 0.0 and pregnant:
            ga = 39.0
        self.gestational_age_weeks = clamp(ga, 0.0, 42.0)
        self.pregnant = self.gestational_age_weeks > 0.0
        self.height_cm = float(height_cm)
        self.weight_kg = float(weight_kg)
        # Epidural catheter persists across clear(); all drug pools and kinetics reset there.
        self.epidural_catheter: bool = False
        self.last_procedure_time_s: float | None = None
        self.clear()

    def clear(self) -> None:
        self.epidural_infusion_ml_hr: float = 0.0
        self.epidural_infusion_conc_pct: float = 0.125
        self.epidural_infusion_drug: str = "bupivacaine"
        # Per-drug subarachnoid and epidural pools keep independent onset and
        # regression kinetics when local anesthetics are combined (Seow 1982).
        self._spinal_depots: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_levels: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_eq_masses: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_bar_shifts: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_morph_shifts: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_standalone_depots: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_standalone_levels: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_hyperbaric_avail: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._spinal_taus_on: dict[str, float] = {d: s.spinal_tau_on for d, s in _NEURAXIAL_DRUG_SPECS.items()}
        self._spinal_taus_off: dict[str, float] = {d: s.spinal_tau_off for d, s in _NEURAXIAL_DRUG_SPECS.items()}
        self._epidural_depots: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._epidural_levels: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._epidural_depot_densities: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._epidural_densities: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._epidural_reserves: dict[str, float] = {d: 0.0 for d in NEURAXIAL_DRUGS}
        self._epidural_taus_on: dict[str, float] = {d: s.epidural_tau_on for d, s in _NEURAXIAL_DRUG_SPECS.items()}
        self._epidural_taus_off: dict[str, float] = {d: s.epidural_tau_off for d, s in _NEURAXIAL_DRUG_SPECS.items()}
        self._epidural_reserve_taus: dict[str, float] = {d: s.epidural_reserve_tau for d, s in _NEURAXIAL_DRUG_SPECS.items()}
        self._spinal_depot: float = 0.0
        self._spinal_level: float = 0.0
        self._epidural_depot: float = 0.0
        self._epidural_level: float = 0.0
        self._epidural_density: float = 0.0
        self._epi_depot_ng_ml: float = 0.0
        self.absorbed_epi_ng_ml: float = 0.0
        self.last_mode: str = "none"
        self.last_drug: str = ""
        self._spinal_drug: str = ""
        self._epidural_drug: str = ""
        self._dex_spinal_effect: float = 0.0
        self.last_check: NeuraxialLevelCheck | None = None

    @property
    def active(self) -> bool:
        return (
            self.sensory_level >= 0.5
            or self._spinal_depot > 1e-4
            or self._epidural_depot > 1e-4
        )

    @property
    def sensory_level(self) -> float:
        if self._spinal_level <= 0.0 and self._epidural_level <= 0.0:
            return 0.0
        s = self._spinal_level if self._spinal_level >= self._epidural_level else self._epidural_level
        return 30.0 if s > 30.0 else s

    def _pool_levels(self) -> tuple[float, float, float, float]:
        """Return (s_sp, d_sp, s_ep, d_ep) for independent spinal and epidural pools."""
        s_sp = min(30.0, self._spinal_level) if self._spinal_level > 0.0 else 0.0
        s_ep = min(30.0, self._epidural_level) if self._epidural_level > 0.0 else 0.0
        d_sp = clamp01(s_sp / 0.5) if s_sp > 0.0 else 0.0
        d_ep = clamp01(s_ep / 0.5) * clamp(self._epidural_density, 0.20, 0.70) if s_ep > 0.0 else 0.0
        return s_sp, d_sp, s_ep, d_ep

    @staticmethod
    def _symp_from_sensory(s: float) -> float:
        return min(30.0, s + 2.0 * clamp01(s / 0.5)) if s > 0.0 else 0.0

    @staticmethod
    def _vaso_from_symp(symp: float) -> float:
        return clamp01((symp - 8.0) / 11.0) if symp > 8.0 else 0.0

    @property
    def density(self) -> float:
        s_sp, d_sp, s_ep, d_ep = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 0.0
        return max(d_sp, d_ep)

    @property
    def motor_level(self) -> float:
        """Motor block lags sensory by 2.8 segments for spinal and 4.6 for dense
        surgical epidural (Freund 1967), widening for dilute labor-analgesia
        epidurals (COMET Study Group UK 2001). CSE uses pointwise-envelope superposition."""
        s_sp, _, s_ep, _ = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 0.0
        m_sp = 0.0
        if s_sp > 0.0:
            # Calibrated additional ropivacaine sensory-motor separation relative
            # to racemic bupivacaine, and modest preferential sensory over motor
            # prolongation under IV dexmedetomidine (Abdallah 2013: +38% sensory
            # vs +21% motor; Kaya 2010), both tapering away at total-spinal levels.
            total_taper = clamp01((27.5 - s_sp) / 4.5)
            sp_sum = sum(self._spinal_levels.values())
            if sp_sum > 1e-6:
                sp_ropi_frac = clamp01(self._spinal_levels["ropivacaine"] / sp_sum)
            else:
                sp_ropi_frac = 1.0 if (self._spinal_drug or self.last_drug) == "ropivacaine" else 0.0
            sp_lag = 2.8 + total_taper * (0.72 * sp_ropi_frac + 0.90 * self._dex_spinal_effect)
            m_sp = clamp01(s_sp / 0.5) * max(0.0, s_sp - sp_lag)
        m_ep = 0.0
        if s_ep > 0.0:
            dilute_lag = 8.5 * clamp01((0.42 - self._epidural_density) / 0.15)
            ep_sum = sum(self._epidural_levels.values())
            if ep_sum > 1e-6:
                ep_ropi_frac = clamp01(self._epidural_levels["ropivacaine"] / ep_sum)
            else:
                ep_ropi_frac = 1.0 if (self._epidural_drug or self.last_drug) == "ropivacaine" else 0.0
            ep_lag = 4.6 + dilute_lag + 1.2 * ep_ropi_frac
            m_ep = clamp01(s_ep / 0.5) * max(0.0, s_ep - ep_lag)
        return max(m_sp, m_ep)

    @property
    def bromage_score(self) -> int:
        m = self.motor_level
        if m < 6.0:
            return 0
        if m < 8.5:
            return 1
        if m < 10.5:
            return 2
        return 3

    @property
    def sensory_label(self) -> str:
        return dermatome_label(self.sensory_level)

    @property
    def motor_label(self) -> str:
        return dermatome_label(self.motor_level)

    @property
    def effective_vasomotor_fraction(self) -> float:
        """Density-weighted vasomotor sympathetic block via spinal/epidural envelope (0-1)."""
        s_sp, d_sp, s_ep, d_ep = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 0.0
        v_sp = self._vaso_from_symp(self._symp_from_sensory(s_sp)) * d_sp if s_sp > 0.0 else 0.0
        v_ep = self._vaso_from_symp(self._symp_from_sensory(s_ep)) * d_ep if s_ep > 0.0 else 0.0
        return max(v_sp, v_ep)

    @property
    def cardioaccelerator_block(self) -> float:
        """Fraction of T1-T4 cardiac sympathetic accelerator fibers blocked (T4-T1, 0-1)."""
        s_sp, d_sp, s_ep, d_ep = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 0.0
        symp_sp = self._symp_from_sensory(s_sp)
        symp_ep = self._symp_from_sensory(s_ep)
        c_sp = clamp01((symp_sp - 19.5) / 4.0) * d_sp if symp_sp > 19.5 else 0.0
        c_ep = clamp01((symp_ep - 19.5) / 4.0) * d_ep if symp_ep > 19.5 else 0.0
        return max(c_sp, c_ep)

    @property
    def venous_pool_fraction(self) -> float:
        """Blood volume fraction pooled into unstressed capacitance (Ward 1965; Pollard 2001)."""
        eff_vaso = self.effective_vasomotor_fraction
        return 0.115 * eff_vaso if eff_vaso > 0.0 else 0.0

    @property
    def svr_factor(self) -> float:
        """Direct arteriolar resistance multiplier from sympathectomy (Ward 1965; Rooke 1997; Langesæter 2008; Dyer 2009)."""
        s_sp, d_sp, s_ep, d_ep = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 1.0
        # Young non-pregnant adults largely preserve resting SVR via upper-body
        # vasoconstriction (Ward 1965: TPR -5% at T5), whereas elderly men lose ~26%
        # SVR (Rooke 1997) and term parturients lose ~32-35% SVR under high thoracic
        # (T3-T4) spinal sympathectomy (Langesæter 2008; Dyer 2009).
        age_drop = 0.08 + 0.20 * clamp01((self.age - 30.0) / 45.0)
        preg_symp = clamp01((self.gestational_age_weeks - 12.0) / 24.0) if self.gestational_age_weeks > 12.0 else 0.0
        base_drop = max(age_drop, 0.08 + 0.27 * preg_symp)
        drop = 0.0
        for s_pool, d_pool in ((s_sp, d_sp), (s_ep, d_ep)):
            if s_pool <= 0.0:
                continue
            symp = self._symp_from_sensory(s_pool)
            vaso = self._vaso_from_symp(symp)
            if vaso <= 0.0:
                continue
            # High/total spinal above T1 (index 22) blocks upper-body compensatory vasoconstriction too.
            high_symp = clamp01((symp - 22.0) / 5.0)
            drop = max(drop, (base_drop * vaso + 0.26 * high_symp) * d_pool)
        return clamp(1.0 - drop, 0.42, 1.0)

    @property
    def symp_vasc_block(self) -> float:
        """Attenuation of endogenous reflex vasoconstriction (0-0.80); exogenous pressors preserved."""
        eff_vaso = self.effective_vasomotor_fraction
        return clamp(0.80 * eff_vaso, 0.0, 0.85) if eff_vaso > 0.0 else 0.0

    @property
    def respiratory_muscle_strength(self) -> float:
        """Inspiratory muscle strength fraction (1.0 normal; >=0.86 at T1; 0.0 across C5-C3 phrenic block)."""
        if self._spinal_level <= 0.0 and self._epidural_level <= 0.0:
            return 1.0
        m = self.motor_level
        if m <= 11.0:
            return 1.0
        # Freund 1967: thoracic motor block spares the diaphragm (mean IC -8% spinal, -19% at T1).
        thoracic_loss = 0.14 * clamp01((m - 11.0) / 11.0)
        base = 1.0 - thoracic_loss
        if m <= 23.5:
            return base
        # Phrenic nerve paralysis (C3-C5) develops as cervical motor block ascends from C7 to C5/C4
        # (sensory ~C5 through C3), preceding medullary loss of consciousness.
        phrenic_loss = clamp01((m - 23.5) / 2.5)
        return clamp(base * (1.0 - phrenic_loss), 0.0, 1.0)

    @property
    def unconsciousness(self) -> float:
        """High/total spinal loss of consciousness fraction (0-1 across C4 through C2/brainstem)."""
        if self._spinal_level <= 27.0 and self._epidural_level <= 27.0:
            return 0.0
        return clamp01((self.sensory_level - 27.0) / 2.0)

    @property
    def thermal_redistribution_depth(self) -> float:
        """Effective lower-body vasodilation depth for core-to-peripheral heat
        redistribution (Matsukawa 1995b: ~0.8 °C 1-h core drop at T10 epidural)."""
        s_sp, d_sp, s_ep, d_ep = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 0.0
        best = 0.0
        for s_pool, d_pool in ((s_sp, d_sp), (s_ep, d_ep)):
            if s_pool <= 0.0:
                continue
            vaso = self._vaso_from_symp(self._symp_from_sensory(s_pool))
            if vaso > 0.0:
                best = max(best, clamp01(0.95 * vaso * (0.45 + 0.55 * d_pool)))
        return best

    @property
    def _afferent_thermal_scale(self) -> float:
        s_sp, d_sp, s_ep, d_ep = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 0.0
        # Ozaki 1994: dense surgical epidurals and spinals at the same sensory level
        # produce comparable afferent cold-block threshold shifts.
        best = 0.0
        for s_pool, d_pool in ((s_sp, d_sp), (s_ep, d_ep)):
            if s_pool <= 0.0:
                continue
            afferent = 0.55 + 0.45 * clamp01(d_pool / 0.60)
            best = max(best, clamp01(s_pool / 15.0) * afferent)
        return best

    @property
    def vasoconst_threshold_shift_c(self) -> float:
        """Lowered central vasoconstriction threshold (°C) under neuraxial block (Kurz 1993)."""
        if self._spinal_level <= 0.0 and self._epidural_level <= 0.0:
            return 0.0
        return 0.55 * self._afferent_thermal_scale

    @property
    def sweat_threshold_shift_c(self) -> float:
        """Raised central sweating threshold (°C) under neuraxial block (Ozaki 1994; calibrated)."""
        if self._spinal_level <= 0.0 and self._epidural_level <= 0.0:
            return 0.0
        return 0.35 * self._afferent_thermal_scale

    @property
    def shiver_threshold_shift_c(self) -> float:
        """Lowered central shivering threshold (°C) under neuraxial block (Kurz 1993; Ozaki 1994)."""
        if self._spinal_level <= 0.0 and self._epidural_level <= 0.0:
            return 0.0
        return 0.65 * self._afferent_thermal_scale

    @property
    def blocked_vasoconst_fraction(self) -> float:
        """Fraction of total cutaneous vasoconstrictor capacity blocked below the sympathectomy level (Kurz 1993)."""
        return 0.55 * self.effective_vasomotor_fraction

    @property
    def shiver_muscle_keep(self) -> float:
        """Unblocked shivering muscle fraction; leg/pelvic motor paralysis across S2-T12
        removes lower-body heat production (~43% of body mass, Matsukawa 1995b; Ozaki 1994)."""
        if self._spinal_level <= 0.0 and self._epidural_level <= 0.0:
            return 1.0
        return 1.0 - 0.43 * clamp01((self.motor_level - 4.0) / 7.0)

    def surgical_analgesia(self, surgical_site: str = "other") -> float:
        """Fraction of surgical nociception blocked by the neuraxial sensory level (0-0.95)."""
        s_sp, d_sp, s_ep, d_ep = self._pool_levels()
        if s_sp <= 0.0 and s_ep <= 0.0:
            return 0.0
        req = _SITE_REQUIRED_LEVEL.get(surgical_site, 13.0)
        # Peritoneal traction and uterine exteriorization during cesarean delivery require T4 coverage;
        # ramp smoothly from T6 (17) to T4 (19) across uterine enlargement (16-28 weeks).
        if surgical_site == "lower_abdominal" and self.gestational_age_weeks > 16.0:
            req = 17.0 + 2.0 * clamp01((self.gestational_age_weeks - 16.0) / 12.0)
        best = 0.0
        for s_pool, d_pool in ((s_sp, d_sp), (s_ep, d_ep)):
            if s_pool < req - 2.0:
                continue
            coverage = clamp01((s_pool - (req - 2.0)) / 2.5)
            # Dense 0.5% surgical epidural (d_pool ~0.60) achieves near-complete somatic analgesia,
            # while dilute labor analgesia (d_pool ~0.25-0.32) leaves breakthrough surgical pain.
            eff_density = clamp01(d_pool / 0.60)
            best = max(best, clamp(coverage * (0.35 + 0.60 * eff_density), 0.0, 0.95))
        return best

    def _epidural_pregnancy_factor(self) -> float:
        # Epidural spread enhancement appears in the first trimester (Fagraeus 1983: 8-12 wk)
        # and continues smoothly to term.
        if self.gestational_age_weeks <= 2.0:
            return 0.0
        return (
            0.80 * clamp01((self.gestational_age_weeks - 2.0) / 10.0)
            + 0.20 * clamp01((self.gestational_age_weeks - 12.0) / 24.0)
        )

    def give_spinal(
        self,
        drug: str = "bupivacaine",
        dose_mg: float = 12.5,
        baricity: str = "hyperbaric",
        *,
        high_spinal: bool = False,
    ) -> None:
        """Administer a subarachnoid (spinal) local anesthetic bolus."""
        drug_norm = _normalize_drug(drug)
        spec = _NEURAXIAL_DRUG_SPECS[drug_norm]
        bar_norm = str(baricity).strip().lower()
        if bar_norm not in SPINAL_BARICITIES:
            raise ValueError(f"Unsupported baricity {baricity!r}; choose hyperbaric or isobaric")
        raw_dose = finite_number("spinal dose", dose_mg)
        if raw_dose <= 0.0:
            raise ValueError("spinal dose must be positive")
        # Convert to bupivacaine-equivalent mass (~0.75:1 ropivacaine, ~4.5:1 lidocaine)
        # before applying the upper overdose ceiling so accidental intrathecal lidocaine
        # (e.g. 300-600 mg) reaches full high/total spinal levels.
        bupi_eq = clamp(raw_dose * spec.spinal_equiv, 0.0, 150.0)
        age_shift = 0.06 * (self.age - 40.0)  # Veering 1988: ~2.4 segments higher at 73 vs 33 yr
        # Spinal spread enhancement develops from second trimester to term
        # (Hirabayashi 1995: 1st trim NS, 2nd +1.3, 3rd +1.7, term +2.1 derm; Lee 2009b: 15.7 wk +3 derm).
        spinal_preg = clamp01((self.gestational_age_weeks - 8.0) / 28.0) ** 0.75 if self.gestational_age_weeks > 8.0 else 0.0
        preg_shift = 3.0 * spinal_preg
        bar_shift = 0.0 if bar_norm == "hyperbaric" else -1.5
        # Hyperbaric spinal spread is unaffected by adult height/weight (Norris 1990),
        # whereas plain/isobaric spinal spread varies modestly with height and weight
        # (Schnider 1996: -1.1 derm/10 cm height, +0.6 derm/10 kg weight; slower onset in taller patients).
        if bar_norm == "isobaric":
            morph_shift = clamp(
                -0.11 * (self.height_cm - 170.0) + 0.06 * (self.weight_kg - 70.0),
                -4.0,
                4.0,
            )
            morph_onset_scale = clamp(
                1.0 + 0.019 * (self.height_cm - 170.0) - 0.0076 * (self.weight_kg - 70.0),
                0.70,
                1.35,
            )
        else:
            morph_shift = 0.0
            morph_onset_scale = 1.0
        def _spinal_target(
            dose_bupi_eq: float, *, b_shift: float = bar_shift, m_shift: float = morph_shift,
        ) -> float:
            ramp = clamp01(dose_bupi_eq / 3.0)
            raw = (
                clamp(17.0 + 0.40 * (dose_bupi_eq - 12.5) + age_shift + preg_shift + b_shift + m_shift, 8.0, 48.0)
                * ramp
            )
            return min(_SPINAL_DEPOT_CEILING, raw * 1.07)

        old_total = sum(self._spinal_depots.values())
        prev_drug_depot = self._spinal_depots[drug_norm]
        prev_drug_eq = self._spinal_eq_masses[drug_norm]
        new_drug_eq = prev_drug_eq + bupi_eq
        if new_drug_eq > 0.0:
            self._spinal_bar_shifts[drug_norm] = (
                prev_drug_eq * self._spinal_bar_shifts[drug_norm] + bupi_eq * bar_shift
            ) / new_drug_eq
            self._spinal_morph_shifts[drug_norm] = (
                prev_drug_eq * self._spinal_morph_shifts[drug_norm] + bupi_eq * morph_shift
            ) / new_drug_eq
        self._spinal_eq_masses[drug_norm] = new_drug_eq
        cum_eq_mass = sum(self._spinal_eq_masses.values())
        if cum_eq_mass > 1e-9:
            eff_bar_shift = sum(self._spinal_eq_masses[d] * self._spinal_bar_shifts[d] for d in NEURAXIAL_DRUGS) / cum_eq_mass
            eff_morph_shift = sum(self._spinal_eq_masses[d] * self._spinal_morph_shifts[d] for d in NEURAXIAL_DRUGS) / cum_eq_mass
        else:
            eff_bar_shift, eff_morph_shift = bar_shift, morph_shift
        target_at_ramp = _spinal_target(3.0, b_shift=eff_bar_shift, m_shift=eff_morph_shift)
        if old_total <= 0.05:
            prior_eq = 0.0
        elif cum_eq_mass > bupi_eq + 1e-9:
            prior_eq = cum_eq_mass - bupi_eq
        elif old_total < target_at_ramp:
            prior_eq = _bisect_increasing(
                lambda m: _spinal_target(m, b_shift=eff_bar_shift, m_shift=eff_morph_shift),
                old_total,
                3.0,
            )
        else:
            prior_eq = max(
                3.0,
                12.5 + (old_total / 1.07 - (17.0 + age_shift + preg_shift + eff_bar_shift + eff_morph_shift)) / 0.40,
            )
        cum_eq = prior_eq + bupi_eq

        if high_spinal:
            target = 48.0
            tau_on = 120.0
        else:
            # 12.5 mg hyperbaric bupivacaine -> ~T6 (17.0) in 40 yo, ~T4 in 73 yo, ~T3 in pregnancy;
            # 15 mg -> ~T5; >=38-45 mg intrathecal overdose -> high/total spinal (C4-Brainstem) with
            # supra-ceiling CSF depot so massive overdoses sustain apnea/coma for ~1.5-2 h without
            # accelerating initial ascent beyond ~90-120 s.
            target = _spinal_target(bupi_eq)
            overdose = clamp01((cum_eq - 25.0) / 20.0)
            base_tau_on = spec.spinal_tau_on * (1.0 if bar_norm == "hyperbaric" else 1.2 * morph_onset_scale)
            overdose_tau_on = 65.0 * (
                1.0
                + 0.93
                * max(0.0, min(_SPINAL_DEPOT_CEILING, _spinal_target(cum_eq, b_shift=eff_bar_shift, m_shift=eff_morph_shift)) - 26.0)
                / 28.0
            )
            tau_on = base_tau_on + (overdose_tau_on - base_tau_on) * overdose
        age_dur = 1.0 + 0.20 * clamp01((self.age - 40.0) / 35.0)
        # Dose-dependent spinal regression calibrated to Liu 1996 (hyperbaric bupivacaine
        # 3.75 / 7.5 / 11.25 mg: S2 pinprick recovery 74 / 133 / 220 min, quadriceps motor
        # recovery 30 / 120 / 174 min) and Langesæter 2008 (7 vs 10 mg: 99 vs 140 min).
        dose_dur = clamp(0.32 + 0.68 * (new_drug_eq / 11.25), 0.32, 1.25)
        tau_off = spec.spinal_tau_off * dose_dur * age_dur
        standalone_target = (
            48.0
            if high_spinal
            else _spinal_target(
                new_drug_eq,
                b_shift=self._spinal_bar_shifts[drug_norm],
                m_shift=self._spinal_morph_shifts[drug_norm],
            )
        )
        self._spinal_standalone_depots[drug_norm] = max(
            self._spinal_standalone_depots[drug_norm], standalone_target,
        )
        if old_total <= 0.05 or high_spinal:
            if high_spinal:
                other_total = old_total - self._spinal_depots[drug_norm]
                self._spinal_depots[drug_norm] = max(
                    self._spinal_depots[drug_norm], max(0.0, target - other_total),
                )
            else:
                self._spinal_depots[drug_norm] = max(self._spinal_depots[drug_norm], target)
        else:
            # Repeated intrathecal doses accumulate smoothly through the low-dose ramp
            # (fractionated spinal spread in Badheka 2017) and rebalance across active
            # drugs proportionally by potency-weighted CSF mass so A+B == B+A.
            increment = 0.40 * bupi_eq * 1.07
            cum_target = _spinal_target(cum_eq, b_shift=eff_bar_shift, m_shift=eff_morph_shift)
            if old_total < target_at_ramp:
                raw_new = min(_SPINAL_DEPOT_CEILING, max(cum_target, old_total + increment))
            else:
                raw_new = min(_SPINAL_DEPOT_CEILING, max(target, cum_target, old_total + increment))
            active_other = any(d != drug_norm and self._spinal_eq_masses[d] > 1e-9 for d in NEURAXIAL_DRUGS)
            if active_other and cum_eq_mass > 1e-9:
                for d in NEURAXIAL_DRUGS:
                    self._spinal_depots[d] = raw_new * (self._spinal_eq_masses[d] / cum_eq_mass)
            else:
                self._spinal_depots[drug_norm] = raw_new
        if high_spinal or sum(self._spinal_depots.values()) >= 26.0:
            for d in NEURAXIAL_DRUGS:
                self._spinal_hyperbaric_avail[d] = 0.0
        elif bar_norm == "hyperbaric":
            shift_cap = _SPINAL_TREND_MAX_SHIFT * clamp01(bupi_eq / 5.0)
            other_avail = sum(v for k, v in self._spinal_hyperbaric_avail.items() if k != drug_norm)
            self._spinal_hyperbaric_avail[drug_norm] = max(
                self._spinal_hyperbaric_avail[drug_norm], max(0.0, shift_cap - other_avail),
            )
        if prev_drug_depot > 0.05:
            self._spinal_taus_on[drug_norm] = min(self._spinal_taus_on[drug_norm], tau_on)
        else:
            self._spinal_taus_on[drug_norm] = tau_on
        self._spinal_taus_off[drug_norm] = tau_off
        self._sync_aggregate_levels()
        self._spinal_drug = drug_norm
        self.last_drug = drug_norm
        self.last_mode = (
            "high_spinal"
            if (
                high_spinal
                or self._spinal_depot >= 26.0
                or (self.last_mode == "high_spinal" and self.sensory_level >= 15.0)
            )
            else "spinal"
        )

    def place_epidural(self, placed: bool = True) -> None:
        self.epidural_catheter = bool(placed)
        if not self.epidural_catheter:
            self.epidural_infusion_ml_hr = 0.0

    def give_epidural_bolus(
        self,
        drug: str = "bupivacaine",
        volume_ml: float = 10.0,
        concentration_pct: float = 0.5,
        *,
        with_epinephrine: bool = False,
        accidental_intrathecal: bool = False,
        accidental_intravascular: bool = False,
    ) -> None:
        """Administer an epidural bolus, or accidental intrathecal/intravascular injection."""
        drug_norm = _normalize_drug(drug)
        spec = _NEURAXIAL_DRUG_SPECS[drug_norm]
        vol = bounded_number("epidural bolus volume", volume_ml, 1.0, 30.0, unit="mL")
        conc = bounded_number("epidural concentration", concentration_pct, 0.05, spec.bolus_max_conc_pct, unit="%")
        if accidental_intrathecal and accidental_intravascular:
            raise ValueError("Cannot trigger both accidental intrathecal and intravascular injection")
        self.epidural_catheter = True
        dose_mg = vol * conc * 10.0  # 1% = 10 mg/mL
        if accidental_intravascular:
            # Catheter migrated into an epidural vein: no neuraxial block forms;
            # the engine delivers the full mass directly into systemic venous blood.
            return
        if accidental_intrathecal:
            bupi_eq = dose_mg * spec.spinal_equiv
            # Smoothly transition accidental intrathecal epidural doses into high/total spinal
            # across 12-20 mg bupivacaine-equivalent without a step cliff at 15 mg.
            high_ramp = clamp01((bupi_eq - 12.0) / 8.0)
            eff_dose = dose_mg + (25.0 / spec.spinal_equiv) * high_ramp
            self.give_spinal(
                drug=drug_norm,
                dose_mg=eff_dose,
                baricity="isobaric",
                high_spinal=False,
            )
            return
        age_shift = 0.05 * (self.age - 40.0)
        preg_shift = 2.5 * self._epidural_pregnancy_factor()
        bupi_conc_eq = conc * spec.epidural_equiv
        # Calibrated volume-spread curve (0.5% surgical: 10 mL -> ~T8, 15 mL -> ~T5, 20 mL -> ~T3;
        # dilute 0.1% labor boluses produce narrower analgesia around T10-T8, COMET Study Group UK 2001).
        conc_scale = clamp(0.65 + 0.70 * bupi_conc_eq, 0.70, 1.0)

        def _epidural_target(v: float) -> float:
            ramp = clamp01((v * bupi_conc_eq) / 0.5)
            raw = clamp((10.0 + 0.55 * v + age_shift + preg_shift) * conc_scale, 8.0, 23.0) * ramp
            return min(26.5, raw * 1.10)

        target = _epidural_target(vol)
        density = clamp(0.25 + 0.70 * bupi_conc_eq, 0.25, 0.65)
        old_total = sum(self._epidural_depots.values())
        old_drug_depot = self._epidural_depots[drug_norm]
        old_drug_level = self._epidural_levels[drug_norm]
        if old_total <= 0.05:
            self._epidural_depots[drug_norm] = target
            self._epidural_depot_densities[drug_norm] = density
            self._epidural_densities[drug_norm] = density
        else:
            # Repeated epidural boluses accumulate smoothly through the low-dose ramp,
            # displace proportionally at the 27.5 ceiling so top-up drugs enter the pool,
            # and blend depot density while neural effect-site density equilibrates at tau_on
            # (labor-to-cesarean top-up kinetics in Allam 2008; mixed-drug kinetics in Seow 1982).
            vol_ramp = 0.5 / max(1e-6, bupi_conc_eq)
            target_at_ramp = _epidural_target(vol_ramp)
            increment = 0.55 * vol * conc_scale * 1.10
            if old_total < target_at_ramp:
                prior_vol = _bisect_increasing(_epidural_target, old_total, vol_ramp)
                cum_vol = prior_vol + vol
                raw_new = _epidural_target(cum_vol)
                raw_added = max(increment, raw_new - old_total) if raw_new >= 26.5 - 1e-6 else max(0.0, raw_new - old_total)
            else:
                raw_new = max(target, old_total + increment)
                raw_added = max(increment, raw_new - old_total)
            if old_total + raw_added > 27.5:
                scale = 27.5 / (old_total + raw_added)
                for d in NEURAXIAL_DRUGS:
                    self._epidural_depots[d] *= scale
                scaled_old = old_drug_depot * scale
                added_depot = raw_added * scale
                self._epidural_depots[drug_norm] = scaled_old + added_depot
            else:
                scaled_old = old_drug_depot
                added_depot = max(0.0, raw_new - old_total)
                self._epidural_depots[drug_norm] = old_drug_depot + added_depot
            # Cross-drug surgical top-up (e.g. 2% lidocaine over dilute 0.1% bupivacaine):
            # displace lower-density other-drug depot share so the concentrated bolus achieves
            # at least its standalone surgical coverage without losing total sensory height.
            new_tot = sum(self._epidural_depots.values())
            need_share = max(0.0, min(new_tot, target) - self._epidural_depots[drug_norm])
            if need_share > 1e-6:
                dilute_others = [
                    d for d in NEURAXIAL_DRUGS
                    if d != drug_norm
                    and self._epidural_depots[d] > 1e-6
                    and self._epidural_depot_densities[d] < density - 1e-6
                ]
                dilute_sum = sum(self._epidural_depots[d] for d in dilute_others)
                if dilute_sum > 1e-6:
                    shift = min(need_share, dilute_sum)
                    keep_frac = (dilute_sum - shift) / dilute_sum
                    for d in dilute_others:
                        self._epidural_depots[d] *= keep_frac
                    self._epidural_depots[drug_norm] += shift
                    added_depot += shift
            added_weight = max(increment if old_total + raw_added <= 27.5 else added_depot, added_depot)
            if scaled_old <= 1e-6:
                self._epidural_depot_densities[drug_norm] = density
            else:
                old_dep_d = self._epidural_depot_densities[drug_norm]
                blended = (scaled_old * old_dep_d + added_weight * density) / (scaled_old + added_weight)
                if density > old_dep_d:
                    # A concentrated surgical top-up over a dilute labor block must never
                    # produce weaker block density than the same bolus given de novo.
                    cov = clamp01(target / max(1.0, old_total, target))
                    floor_d = old_dep_d + cov * (density - old_dep_d)
                    self._epidural_depot_densities[drug_norm] = max(blended, floor_d)
                else:
                    self._epidural_depot_densities[drug_norm] = blended
            if old_drug_level <= 1e-6:
                self._epidural_densities[drug_norm] = self._epidural_depot_densities[drug_norm]
        # Epidural plateau and 2-segment regression calibrated to Seow 1982 (lidocaine + epi 84 min,
        # bupivacaine + epi 138 min post-peak) and Burm 1987 (plain lidocaine vs bupivacaine),
        # with epinephrine vasoconstriction prolonging lidocaine more than bupivacaine (Burm 1986; Abboud 1989).
        epi_mult = spec.epidural_epi_mult if with_epinephrine else 1.0
        self._epidural_taus_on[drug_norm] = spec.epidural_tau_on
        self._epidural_taus_off[drug_norm] = spec.epidural_tau_off * epi_mult
        self._epidural_reserve_taus[drug_norm] = spec.epidural_reserve_tau * epi_mult
        self._epidural_reserves[drug_norm] = max(
            self._epidural_reserves[drug_norm], clamp01(bupi_conc_eq / 0.25),
        )
        self._sync_aggregate_levels()
        self._epidural_drug = drug_norm
        self.last_drug = drug_norm
        if (
            self.last_mode != "high_spinal"
            or (self.sensory_level < 15.0 and self._spinal_depot < 26.0)
        ) and not (self.last_mode == "spinal" and self._spinal_depot >= self._epidural_depot):
            self.last_mode = "epidural"
        if with_epinephrine:
            # 1:200,000 = 5 mcg/mL -> systemic beta-2/beta-1 absorption (Ward 1965).
            self._epi_depot_ng_ml = clamp(self._epi_depot_ng_ml + 0.055 * vol, 0.0, 1.35)

    def set_epidural_infusion(
        self,
        ml_hr: float,
        *,
        drug: str = "bupivacaine",
        concentration_pct: float = 0.125,
    ) -> None:
        """Start or adjust continuous epidural infusion (mL/hr)."""
        drug_norm = _normalize_drug(drug)
        spec = _NEURAXIAL_DRUG_SPECS[drug_norm]
        rate = bounded_number("epidural infusion rate", ml_hr, 0.0, 25.0, unit="mL/hr")
        if rate < 1e-9:
            rate = 0.0
        conc = bounded_number("epidural concentration", concentration_pct, 0.05, spec.infusion_max_conc_pct, unit="%")
        if rate > 0.0:
            self.epidural_catheter = True
            self._epidural_taus_on[drug_norm] = spec.epidural_tau_on
            self._epidural_taus_off[drug_norm] = max(self._epidural_taus_off[drug_norm], spec.epidural_tau_off)
        self.epidural_infusion_ml_hr = rate
        self.epidural_infusion_drug = drug_norm
        self.epidural_infusion_conc_pct = conc
        if rate > 0.0:
            self._epidural_drug = drug_norm
            self.last_drug = drug_norm
            if self.last_mode == "none":
                self.last_mode = "epidural"

    def check_level(self, sim_time: float) -> NeuraxialLevelCheck:
        """Perform a bedside cold/pinprick dermatome & Bromage motor assessment."""
        s_lvl = self.sensory_level
        m_lvl = self.motor_level
        check = NeuraxialLevelCheck(
            time=float(sim_time),
            sensory_level=s_lvl,
            sensory_label=dermatome_label(s_lvl),
            motor_level=m_lvl,
            motor_label=dermatome_label(m_lvl),
            bromage=self.bromage_score,
            mode=self.last_mode,
        )
        self.last_check = check
        return check

    def _sync_aggregate_levels(self) -> None:
        """Synchronize aggregate compartment depot, sensory height, and density from per-drug pools."""
        self._spinal_depot = min(
            _SPINAL_DEPOT_CEILING,
            max(sum(self._spinal_depots.values()), max(self._spinal_standalone_depots.values())),
        )
        self._spinal_level = min(
            _SPINAL_DEPOT_CEILING,
            max(sum(self._spinal_levels.values()), max(self._spinal_standalone_levels.values())),
        )
        dep_w = sum(self._epidural_depots.values())
        lvl_w = sum(self._epidural_levels.values())
        self._epidural_depot = min(27.5, dep_w)
        self._epidural_level = min(27.5, lvl_w)
        if lvl_w > 1e-6:
            self._epidural_density = _weighted_envelope_density(
                self._epidural_levels, self._epidural_densities, lvl_w, self._epidural_level,
            )
        elif self._epidural_depot > 1e-6:
            self._epidural_density = _weighted_envelope_density(
                self._epidural_depots, self._epidural_depot_densities, dep_w, self._epidural_depot,
            )
        else:
            self._epidural_density = 0.0

    @staticmethod
    def _relax_and_trim_pools(
        depots: dict[str, float],
        levels: dict[str, float],
        incoming_pre: float,
        total_rise: float,
        *,
        protected_drug: str | None = None,
        extra_zero_maps: tuple[dict[str, float], ...] = (),
    ) -> None:
        handoff_frac = clamp01(total_rise / incoming_pre) if incoming_pre > 1e-9 else 1.0
        for d in NEURAXIAL_DRUGS:
            depot = depots[d]
            level = levels[d]
            if level > depot:
                level = level - (level - depot) * handoff_frac if incoming_pre > 1e-9 else depot
            if d != protected_drug and level < 0.05 and depot < 0.05:
                level = depot = 0.0
                for mapping in extra_zero_maps:
                    mapping[d] = 0.0
            depots[d] = depot
            levels[d] = level
        tot_depot = sum(depots.values())
        tot_level = sum(levels.values())
        if tot_level > tot_depot + 1e-12:
            excess = sum(max(0.0, levels[d] - depots[d]) for d in NEURAXIAL_DRUGS)
            if excess > 1e-12:
                cut_frac = min(1.0, (tot_level - tot_depot) / excess)
                for d in NEURAXIAL_DRUGS:
                    ex = levels[d] - depots[d]
                    if ex > 0.0:
                        levels[d] -= ex * cut_frac

    def step(
        self,
        dt: float,
        *,
        circulation: float = 1.0,
        trendelenburg_level: float = 0.0,
        reverse_trend_level: float = 0.0,
        sitting_level: float = 0.0,
        ce_dex: float = 0.0,
    ) -> None:
        """Advance spinal/epidural onset, regression, infusion maintenance, and epi absorption."""
        dex_val = float(ce_dex) if (math.isfinite(ce_dex) and ce_dex > 0.0) else 0.0
        # IV dexmedetomidine prolongs spinal bupivacaine sensory block (~+38% pooled RoM,
        # Abdallah 2013; ~+50% at 0.5-1.0 mcg/kg in Kaya 2010 and Lee 2014) with smaller
        # motor prolongation (~+21%) and unchanged peak height or onset.
        self._dex_spinal_effect = hill_function(dex_val, 0.25, 1.3) if dex_val > 0.0 else 0.0
        if (
            self._spinal_depot == 0.0
            and self._spinal_level == 0.0
            and self._epidural_depot == 0.0
            and self._epidural_level == 0.0
            and self.epidural_infusion_ml_hr == 0.0
            and self._epi_depot_ng_ml == 0.0
            and self.absorbed_epi_ng_ml == 0.0
            and self.last_mode == "none"
        ):
            return
        if not math.isfinite(dt) or dt <= 0.0:
            return
        circ = clamp01(circulation)
        # Early head-down Trendelenburg shifts unfixed hyperbaric spinal local anesthetic
        # cephalad (Sinclair 1982), whereas head-up reverse Trendelenburg (Loke 2002) or
        # upright sitting restricts cephalad spread progressively as CSF fixation completes
        # (Alston 1988: ~1-2 seg lower at 2 min seated; Hajian 2017; sustained sitting -> saddle).
        trend = clamp01(trendelenburg_level) if math.isfinite(trendelenburg_level) else 0.0
        rt = clamp01(reverse_trend_level) if math.isfinite(reverse_trend_level) else 0.0
        sit = clamp01(sitting_level) if math.isfinite(sitting_level) else 0.0
        k_fix = 1.0 / _SPINAL_FIXATION_TAU_S
        k_mig_up = trend / _SPINAL_TREND_MIGRATION_TAU_S
        k_mig_dn_rt = 0.45 * rt / _SPINAL_TREND_MIGRATION_TAU_S
        k_mig_dn_sit = 0.75 * sit / _SPINAL_TREND_MIGRATION_TAU_S
        k_mig_dn = k_mig_dn_rt + k_mig_dn_sit
        k_tot = k_fix + k_mig_up + k_mig_dn
        net_mig = k_mig_up - k_mig_dn
        mig_decay = -math.expm1(-k_tot * dt)
        headroom = (
            max(0.0, _SPINAL_DEPOT_CEILING - sum(self._spinal_depots.values()))
            if net_mig > 0.0
            else 0.0
        )
        for d in NEURAXIAL_DRUGS:
            avail = self._spinal_hyperbaric_avail[d]
            if avail > 0.0:
                da = avail * mig_decay
                if net_mig > 0.0 and self._spinal_depots[d] > 0.05:
                    if headroom > 0.0:
                        shift_up = min(headroom, da * (net_mig / k_tot))
                        self._spinal_depots[d] += shift_up
                        headroom -= shift_up
                        if self._spinal_standalone_depots[d] > 0.05:
                            self._spinal_standalone_depots[d] = min(
                                _SPINAL_DEPOT_CEILING, self._spinal_standalone_depots[d] + shift_up,
                            )
                elif net_mig < 0.0 and self._spinal_depots[d] > 2.0:
                    sit_boost = 1.0 + 1.1 * (k_mig_dn_sit / max(1e-12, k_mig_dn))
                    caudad_shift = min(self._spinal_depots[d] - 2.0, da * (-net_mig / k_tot) * sit_boost)
                    self._spinal_depots[d] -= caudad_shift
                    if self._spinal_standalone_depots[d] > 2.0:
                        self._spinal_standalone_depots[d] = max(2.0, self._spinal_standalone_depots[d] - caudad_shift)
                rem = avail - da
                self._spinal_hyperbaric_avail[d] = rem if rem > 1e-6 else 0.0
        # Spinal compartment: each drug evolves with its own onset and regression time constants.
        # When a top-up drug displaces an established drug's ceiling depot, relax the displaced
        # excess in proportion to incoming onset rather than collapsing total sensory height.
        sp_incoming_pre = sum(max(0.0, self._spinal_depots[d] - self._spinal_levels[d]) for d in NEURAXIAL_DRUGS)
        sp_total_rise = 0.0
        dex_sp_tau_mult = 1.0 + 0.65 * self._dex_spinal_effect
        for d in NEURAXIAL_DRUGS:
            depot = self._spinal_depots[d]
            level = self._spinal_levels[d]
            sa_dep = self._spinal_standalone_depots[d]
            sa_lvl = self._spinal_standalone_levels[d]
            if depot == 0.0 and level == 0.0 and sa_dep == 0.0 and sa_lvl == 0.0:
                continue
            tau_on_s = max(10.0, self._spinal_taus_on[d])
            tau_off_s = max(300.0, self._spinal_taus_off[d]) * dex_sp_tau_mult
            alpha_on_s = -math.expm1(-dt / tau_on_s)
            decay_s = math.exp(-dt * circ / tau_off_s) if circ > 0.0 else 1.0
            if depot > level:
                rise = (depot - level) * alpha_on_s
                self._spinal_levels[d] = level + rise
                sp_total_rise += rise
            if depot > 0.0 and circ > 0.0:
                self._spinal_depots[d] = depot * decay_s
                self._spinal_eq_masses[d] *= decay_s
            if sa_dep > sa_lvl:
                sa_lvl += (sa_dep - sa_lvl) * alpha_on_s
            if sa_dep > 0.0 and circ > 0.0:
                sa_dep *= decay_s
            if sa_lvl > sa_dep:
                sa_lvl = sa_dep
            if sa_lvl < 0.05 and sa_dep < 0.05:
                sa_lvl = sa_dep = 0.0
            self._spinal_standalone_depots[d] = sa_dep
            self._spinal_standalone_levels[d] = sa_lvl
        self._relax_and_trim_pools(
            self._spinal_depots,
            self._spinal_levels,
            sp_incoming_pre,
            sp_total_rise,
            extra_zero_maps=(self._spinal_eq_masses, self._spinal_hyperbaric_avail),
        )

        # Epidural compartment: infusion sustains its equilibrium target while prior higher
        # boluses gradually regress at their own drug-specific kinetics.
        inf_target = 0.0
        inf_density = 0.0
        pool_inf_target = 0.0
        inf_drug = self.epidural_infusion_drug
        if self.epidural_infusion_ml_hr > 0.0:
            bupi_inf_conc = self.epidural_infusion_conc_pct * _NEURAXIAL_DRUG_SPECS[inf_drug].epidural_equiv
            potency_scale = clamp(0.65 + 2.8 * bupi_inf_conc, 0.70, 1.05)
            rate_ramp = clamp01(self.epidural_infusion_ml_hr / 2.0)
            inf_target = (
                clamp(
                    (
                        9.5
                        + 0.55 * self.epidural_infusion_ml_hr
                        + 0.04 * (self.age - 40.0)
                        + 2.0 * self._epidural_pregnancy_factor()
                    )
                    * potency_scale,
                    8.0,
                    18.5,
                )
                * rate_ramp
            )
            inf_density = clamp(0.20 + 0.70 * bupi_inf_conc, 0.20, 0.55)
            other_depots = sum(self._epidural_depots[d] for d in NEURAXIAL_DRUGS if d != inf_drug)
            pool_inf_target = max(0.0, inf_target - other_depots)
            old_depot = self._epidural_depots[inf_drug]
            if old_depot < pool_inf_target:
                # Continuous epidural infusion builds the epidural pool smoothly over
                # minutes rather than jumping instantaneously on the first step.
                tau_charge = 540.0 / max(0.35, self.epidural_infusion_ml_hr / 10.0)
                alpha_charge = -math.expm1(-dt / tau_charge)
                new_depot = old_depot + (pool_inf_target - old_depot) * alpha_charge
                added = max(0.0, new_depot - old_depot)
                if new_depot > 0.0:
                    self._epidural_depot_densities[inf_drug] = (
                        old_depot * self._epidural_depot_densities[inf_drug] + added * inf_density
                    ) / new_depot
                    if old_depot <= 1e-6 and self._epidural_levels[inf_drug] <= 1e-6:
                        self._epidural_densities[inf_drug] = self._epidural_depot_densities[inf_drug]
                self._epidural_depots[inf_drug] = new_depot
        if any(
            self._epidural_depots[d] > 0.0 or self._epidural_levels[d] > 0.0
            for d in NEURAXIAL_DRUGS
        ):
            ep_incoming_pre = sum(
                max(0.0, self._epidural_depots[d] - self._epidural_levels[d])
                for d in NEURAXIAL_DRUGS
            )
            ep_total_rise = 0.0
            for d in NEURAXIAL_DRUGS:
                depot = self._epidural_depots[d]
                level = self._epidural_levels[d]
                if depot > 0.0 or level > 0.0:
                    tau_on_d = max(20.0, self._epidural_taus_on[d])
                    if depot > level:
                        rise = (depot - level) * (-math.expm1(-dt / tau_on_d))
                        level += rise
                        ep_total_rise += rise
                    if circ > 0.0:
                        res = self._epidural_reserves[d]
                        if res > 1e-5:
                            tau_res = max(300.0, self._epidural_reserve_taus[d])
                            res_next = res * math.exp(-dt * circ / tau_res)
                            r0_2 = res * res
                            r0_4 = r0_2 * r0_2
                            r1_2 = res_next * res_next
                            r1_4 = r1_2 * r1_2
                            c4 = 0.36 ** 4
                            # Exact integral of circ * 0.92 * r(t)^4 / (r(t)^4 + 0.36^4) over [0, dt]
                            # for exponential reserve decay r(t) = r0 * exp(-circ * t / tau_res).
                            hold_int = 0.23 * tau_res * math.log1p(max(0.0, r0_4 - r1_4) / (r1_4 + c4))
                            self._epidural_reserves[d] = res_next if res_next >= 1e-4 else 0.0
                        else:
                            hold_int = 0.0
                        decay_e = math.exp(-max(0.0, dt * circ - hold_int) / max(300.0, self._epidural_taus_off[d]))
                        if d == inf_drug and self.epidural_infusion_ml_hr > 0.0:
                            if depot > pool_inf_target:
                                depot = pool_inf_target + (depot - pool_inf_target) * decay_e
                            if inf_density > 0.0 and self._epidural_depot_densities[d] != inf_density:
                                tau_dens = min(3600.0, max(300.0, self._epidural_taus_off[d])) / max(
                                    0.5, self.epidural_infusion_ml_hr / 10.0,
                                )
                                decay_dens = math.exp(-dt * circ / tau_dens)
                                self._epidural_depot_densities[d] = (
                                    inf_density + (self._epidural_depot_densities[d] - inf_density) * decay_dens
                                )
                        else:
                            depot *= decay_e
                    depot_dens = self._epidural_depot_densities[d]
                    if depot_dens > 0.0 and self._epidural_densities[d] != depot_dens:
                        if depot_dens > self._epidural_densities[d]:
                            self._epidural_densities[d] += (
                                depot_dens - self._epidural_densities[d]
                            ) * (-math.expm1(-dt / tau_on_d))
                        elif circ > 0.0:
                            self._epidural_densities[d] += (
                                depot_dens - self._epidural_densities[d]
                            ) * (-math.expm1(-dt * circ / tau_on_d))
                    self._epidural_depots[d] = depot
                    self._epidural_levels[d] = level
            self._relax_and_trim_pools(
                self._epidural_depots,
                self._epidural_levels,
                ep_incoming_pre,
                ep_total_rise,
                protected_drug=inf_drug if self.epidural_infusion_ml_hr > 0.0 else None,
                extra_zero_maps=(self._epidural_depot_densities, self._epidural_densities, self._epidural_reserves),
            )
        self._sync_aggregate_levels()
        if self._spinal_depot >= 26.0 or self._spinal_level >= 24.0:
            self.last_mode = "high_spinal"

        # Systemic absorption of epidural epinephrine (1:200,000; Ward 1965); requires perfusion.
        if circ > 0.0 and (self._epi_depot_ng_ml > 0.0 or self.absorbed_epi_ng_ml > 0.0):
            alpha_in = -math.expm1(-dt * circ / 220.0)
            self.absorbed_epi_ng_ml += (self._epi_depot_ng_ml - self.absorbed_epi_ng_ml) * alpha_in
            self._epi_depot_ng_ml *= math.exp(-dt * circ / 1400.0)
            if self._epi_depot_ng_ml < 1e-4 and self.absorbed_epi_ng_ml < 1e-4:
                self._epi_depot_ng_ml = self.absorbed_epi_ng_ml = 0.0

        if (
            self.last_mode == "high_spinal"
            and self.sensory_level < 15.0
            and self._spinal_depot < 26.0
        ):
            self.last_mode = "spinal" if (self._spinal_depot > 0.0 or self.sensory_level >= 0.5) else "none"
        if (
            not self.active
            and self._spinal_depot <= 0.0
            and self._epidural_depot <= 0.0
            and self.epidural_infusion_ml_hr <= 0.0
        ):
            self.last_mode = "none"
