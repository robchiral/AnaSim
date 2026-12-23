"""Local-anesthetic methemoglobinemia and methylene blue reduction kinetics.

Grounded in:
- Guay 2009 (Anesth Analg 108:837-845; 242 clinical episodes): benzocaine
  accounts for 65.7% of LA-related episodes (single 20% topical spray can reach
  29-40% MetHb; rebound can occur 2.5-18 h post-methylene blue), prilocaine
  28.1% (peak up to 42%), and lidocaine 5.0%. Recommended methylene blue dosing
  is 1-2 mg/kg IV (maximum cumulative dose 7 mg/kg; excess paradoxically
  oxidizes hemoglobin; contraindicated/ineffective in G6PD deficiency; transient
  false SpO2 dip noted in 5 patients), clearing MetHb to <= 2% in 0.33-36.2 h
  vs 15-36 h untreated.
- Barker 1989 (Anesthesiology 70:112-117; n=5 dogs): two-wavelength
  pulse oximetry optical bias plateauing near 85% (82-86%) at MetHb >= 30-35%
  despite normal PaO2, with linearly falling fractional SaO2 = FSaO2 * (1 - MetHb).
- Peter 2000 (Eur J Clin Pharmacol 56:247-250; n=7): IV methylene blue PK
  (triexponential blood clearance, terminal t1/2 ~5.25-6.6 h).
- Leyh 2003 (J Thorac Cardiovasc Surg 125:1426-1431; n=54): IV methylene blue
  2 mg/kg raises SVR ~40% (547 -> 766 dyn*s*cm^-5 at 1 h) in post-CPB vasoplegia.
- Licker 2008 (Anaesthesia 63:352-357; n=11 vs 11): IV methylene blue 5 mg/kg
  lowers propofol induction and maintenance requirements ~50% (~31-33% lower Ce
  at matched BIS, ~14-20 pt BIS drop at matched propofol Ce).
"""

from __future__ import annotations

import math

from anasim.core.utils import (
    advance_arterial_lag,
    clamp,
    clamp01,
    clamp_finite,
    commit_arterial_step,
    hill_function,
    saturate_nonneg,
)
from anasim.patient.domain import finite_number

METHEMOGLOBIN_AGENTS = ("benzocaine", "prilocaine", "lidocaine")

# Agent oxidative parameters: (default_load_units, depot_tau_s, conversion_rate_per_min)
# Calibrated so severity=1.0 produces ~34% peak MetHb in ~15-20 min for benzocaine
# and ~26% peak MetHb over ~30-40 min for prilocaine (Guay 2009).
_AGENT_PARAMS: dict[str, tuple[float, float, float]] = {
    "benzocaine": (0.40, 720.0, 0.115),
    "prilocaine": (0.30, 1500.0, 0.055),
    "lidocaine": (0.14, 1800.0, 0.040),
}

# Endogenous NADH-cytochrome b5 reductase reduction rate (t1/2 ~9.5 h -> resolves
# over 15-36 h untreated per Guay 2009).
_ENDOGENOUS_REDUCTASE_PER_MIN = 0.0012
# Maximum methylene-blue-driven NADPH-methemoglobin reductase rate (calibrated
# t1/2 ~16.5 min at therapeutic 1-2 mg/kg so severe MetHb clears substantially
# over 1-2 h, consistent with Guay 2009 clinical reversal timelines).
_MB_REDUCTASE_MAX_PER_MIN = 0.042
_MB_EC50_UG_ML = 0.25
MAX_METHYLENE_BLUE_MG_KG = 7.0
_MAX_CUMULATIVE_MB_MG = 1e9
_MAX_OPTICAL_LOAD_MG_KG = 1e6


def methylene_blue_vasoplegia_svr_factor(methylene_blue_ce: float, vasoplegia_severity: float = 1.0) -> float:
    """Guanylate-cyclase inhibition SVR rescue multiplier from IV methylene blue (Leyh 2003; Kirov 2001).

    In post-CPB / nitric-oxide vasoplegia, 2 mg/kg IV methylene blue (~1.0-1.9 mcg/mL
    modeled effect-site concentration; Kirov 2001 1 h plasma 1.18 +/- 0.68 mcg/mL SD)
    raises vasoplegic SVR by ~35-40% (Leyh 2003: 547 -> 766 dyn*s*cm^-5 at 1 h).
    The 10% non-vasoplegic floor is a simulator calibration.
    """
    mb = saturate_nonneg(float(methylene_blue_ce), 1e6)
    if mb <= 0.0:
        return 1.0
    vaso = clamp_finite(float(vasoplegia_severity), 0.0, 1.0, 0.0)
    effect = hill_function(mb, 0.70, 1.5)
    return 1.0 + (0.10 + 0.38 * vaso) * effect


def methylene_blue_propofol_ec50_scale(methylene_blue_ce: float) -> float:
    """Propofol effect-site EC50 multiplier from NO-cGMP inhibition by methylene blue (Licker 2008).

    Licker 2008 gave 5 mg/kg IV pre-induction (without measuring plasma MB levels)
    and observed ~50% lower propofol induction/maintenance doses and ~31-33% lower
    predicted maintenance Ce at matched BIS (30-60). AnaSim maps this onto modeled
    MB effect-site concentration (~2.5-3.5 mcg/mL at 5 mg/kg) with a calibrated
    Hill curve yielding smaller sparing at 1-2 mg/kg.
    """
    mb = saturate_nonneg(float(methylene_blue_ce), 1e6)
    if mb <= 0.0:
        return 1.0
    return clamp(1.0 - 0.38 * hill_function(mb, 1.20, 1.4), 0.62, 1.0)


class MethemoglobinModel:
    """Tracks arterial and systemic methemoglobin fraction and methylene blue rescue."""

    def __init__(self, weight_kg: float = 70.0) -> None:
        self.weight_kg = clamp(finite_number("weight_kg", weight_kg), 1.0, 400.0)
        self._max_mb_mg = MAX_METHYLENE_BLUE_MG_KG * self.weight_kg
        self.methb_fraction = 0.0  # 0.0 at rest (zero perturbation unless triggered); up to 0.85
        self._arterial_methb = 0.0
        self._last_central_methb = 0.0
        self._circulation = 1.0
        self.oxidizer_load = 0.0
        self._rebound_load = 0.0  # Secondary lipophilic mucosal/metabolite depot (Guay 2009: 2.5-18 h rebound)
        self._depot_tau_s = 1800.0
        self._conv_rate_per_min = 0.090
        self.trigger_agent = "none"
        self.cumulative_mb_mg = 0.0
        self._mb_optical_load_mg_kg = 0.0
        self._arterial_mb_optical_load = 0.0
        self._pending_mb_optical_load_mg_kg = 0.0
        self.mb_optical_dip = 0.0  # Transient post-IV methylene blue pulse-ox dip (%)
        self._pending_mb_optical_dip = 0.0
        self._parked_rbc_ml = 0.0
        self._parked_plasma_ml = 0.0
        self._parked_methb_fraction = 0.0
        self._parked_mb_optical_load = 0.0

    @property
    def active(self) -> bool:
        return self.methb_fraction >= 0.05 or self.oxidizer_load > 0.02 or self._rebound_load > 0.02

    @property
    def arterial_methb_fraction(self) -> float:
        """Arterial-sample MetHb fraction (0-0.85); frozen during zero-flow arrest."""
        return self._arterial_methb

    @property
    def cumulative_mb_mg_kg(self) -> float:
        return self.cumulative_mb_mg / self.weight_kg

    def reset(self, *, preserve_parked: bool = False) -> None:
        self.methb_fraction = 0.0
        self._arterial_methb = 0.0
        self._last_central_methb = 0.0
        self._circulation = 1.0
        self.oxidizer_load = 0.0
        self._rebound_load = 0.0
        self._depot_tau_s = 1800.0
        self._conv_rate_per_min = 0.090
        self.trigger_agent = "none"
        self.cumulative_mb_mg = 0.0
        self._mb_optical_load_mg_kg = 0.0
        self._arterial_mb_optical_load = 0.0
        self._pending_mb_optical_load_mg_kg = 0.0
        self.mb_optical_dip = 0.0
        self._pending_mb_optical_dip = 0.0
        if not preserve_parked:
            self._parked_rbc_ml = 0.0
            self._parked_plasma_ml = 0.0
        self._parked_methb_fraction = 0.0
        self._parked_mb_optical_load = 0.0

    @staticmethod
    def _optical_dip_for_load(load_mg_kg: float) -> float:
        load = saturate_nonneg(load_mg_kg, _MAX_OPTICAL_LOAD_MG_KG)
        if load <= 0.0:
            return 0.0
        return clamp(60.0 * (load / (load + 0.75)), 0.0, 65.0)

    def dilute_red_cells(
        self, prev_rbc_ml: float, added_donor_rbc_ml: float, *, circulation: float | None = None,
    ) -> None:
        """Dilute methemoglobin fraction when MetHb-free donor red cells are transfused."""
        if (
            not math.isfinite(prev_rbc_ml)
            or not math.isfinite(added_donor_rbc_ml)
            or added_donor_rbc_ml <= 0.0
            or prev_rbc_ml < 0.0
            or self.methb_fraction <= 0.0
        ):
            return
        total_rbc = prev_rbc_ml + added_donor_rbc_ml
        if total_rbc <= 0.0:
            return
        circ = self._circulation if circulation is None else (clamp01(circulation) if math.isfinite(circulation) else self._circulation)
        prev_central = self.methb_fraction
        self.methb_fraction = clamp(self.methb_fraction * (prev_rbc_ml / total_rbc), 0.0, 0.85)
        self._arterial_methb = clamp(
            commit_arterial_step(self._arterial_methb, prev_central, self.methb_fraction, circ),
            0.0,
            0.85,
        )
        self._last_central_methb = self.methb_fraction

    def park_circuit_blood(self, parked_rbc_ml: float, parked_plasma_ml: float) -> None:
        """Isolate clamped CPB circuit MetHb RBCs and intensive optical methylene blue concentration."""
        if self._parked_rbc_ml > 1e-9 or self._parked_plasma_ml > 1e-9:
            return
        if not (math.isfinite(parked_rbc_ml) and math.isfinite(parked_plasma_ml)):
            return
        self._parked_rbc_ml = max(0.0, float(parked_rbc_ml))
        self._parked_plasma_ml = max(0.0, float(parked_plasma_ml))
        self._parked_methb_fraction = float(self.methb_fraction)
        self._parked_mb_optical_load = float(self._mb_optical_load_mg_kg)

    def discard_parked_circuit(self, discard_frac: float) -> None:
        """Discard a fraction of parked clamped-CPB MetHb RBCs and plasma optical dye volume."""
        if not math.isfinite(discard_frac) or discard_frac <= 0.0:
            return
        keep = clamp01(1.0 - discard_frac)
        self._parked_rbc_ml *= keep
        self._parked_plasma_ml *= keep

    def unpark_circuit_blood(self, active_rbc_ml: float, active_plasma_ml: float = 0.0) -> None:
        """Re-blend remaining parked CPB circuit MetHb RBCs and optical dye concentration into active blood."""
        parked_rbc = max(0.0, self._parked_rbc_ml)
        active_rbc = saturate_nonneg(float(active_rbc_ml), 1e7)
        total_rbc = active_rbc + parked_rbc
        if parked_rbc > 1e-6 and total_rbc > 1e-6:
            prev_central = self.methb_fraction
            self.methb_fraction = clamp(
                (active_rbc * self.methb_fraction + parked_rbc * self._parked_methb_fraction) / total_rbc,
                0.0,
                0.85,
            )
            self._arterial_methb = clamp(
                commit_arterial_step(self._arterial_methb, prev_central, self.methb_fraction, self._circulation),
                0.0,
                0.85,
            )
            self._last_central_methb = self.methb_fraction
        parked_plasma = max(0.0, self._parked_plasma_ml)
        active_plasma = saturate_nonneg(float(active_plasma_ml), 1e7)
        total_plasma = active_plasma + parked_plasma
        if parked_plasma > 1e-6 and total_plasma > 1e-6:
            prev_load = self._mb_optical_load_mg_kg
            new_load = max(
                0.0,
                (active_plasma * prev_load + parked_plasma * self._parked_mb_optical_load) / total_plasma,
            )
            self._mb_optical_load_mg_kg = new_load
            self._arterial_mb_optical_load = max(
                0.0,
                commit_arterial_step(self._arterial_mb_optical_load, prev_load, new_load, self._circulation),
            )
            self.mb_optical_dip = self._optical_dip_for_load(self._arterial_mb_optical_load)
        self._parked_rbc_ml = 0.0
        self._parked_plasma_ml = 0.0
        self._parked_methb_fraction = 0.0
        self._parked_mb_optical_load = 0.0

    def trigger(
        self,
        agent: str = "benzocaine",
        *,
        severity: float = 1.0,
        initial_fraction: float | None = None,
        circulation: float | None = None,
    ) -> None:
        """Expose patient to a methemoglobinemia-inducing local anesthetic."""
        agent_norm = str(agent).strip().lower()
        if agent_norm not in _AGENT_PARAMS:
            raise ValueError(
                f"Unsupported methemoglobinemia agent {agent!r}; choose benzocaine, prilocaine, or lidocaine"
            )
        sev = clamp(finite_number("severity", severity), 0.1, 2.5)
        if initial_fraction is not None:
            raw_frac = finite_number("initial_fraction", initial_fraction)
            if raw_frac <= 0.0:
                raise ValueError("initial_fraction must be positive")
            frac: float | None = clamp(raw_frac, 0.0, 0.80)
        else:
            frac = None
        base_load, tau_s, conv_rate = _AGENT_PARAMS[agent_norm]
        if circulation is not None:
            self.sync_circulation(circulation)
        self.trigger_agent = agent_norm
        if frac is not None:
            if self.oxidizer_load <= 0.0:
                self._depot_tau_s = tau_s
                self._conv_rate_per_min = conv_rate
            prev_central = self.methb_fraction
            self.methb_fraction = max(self.methb_fraction, frac)
            delta = self.methb_fraction - prev_central
            if delta > 0.0:
                self._arterial_methb = clamp(
                    commit_arterial_step(self._arterial_methb, prev_central, self.methb_fraction, self._circulation),
                    0.0,
                    0.85,
                )
            self._last_central_methb = self.methb_fraction
        else:
            # Add mucosal/systemic oxidizer depot; preserve existing load kinetics via load-weighting.
            added_load = base_load * sev
            old_load = self.oxidizer_load
            new_load = clamp(old_load + added_load, 0.0, 1.8)
            if old_load > 1e-6 and added_load > 0.0:
                total_w = old_load + added_load
                self._depot_tau_s = (old_load * self._depot_tau_s + added_load * tau_s) / total_w
                self._conv_rate_per_min = (old_load * self._conv_rate_per_min + added_load * conv_rate) / total_w
            else:
                self._depot_tau_s = tau_s
                self._conv_rate_per_min = conv_rate
            self.oxidizer_load = new_load
            # Secondary slow lipophilic/o-toluidine depot reproduces 2.5-18 h rebound MetHb
            # after benzocaine or prilocaine once initial methylene blue clears (Guay 2009).
            if agent_norm in ("benzocaine", "prilocaine"):
                rebound_add = (0.14 if agent_norm == "benzocaine" else 0.18) * sev
                self._rebound_load = clamp(self._rebound_load + rebound_add, 0.0, 0.9)
            # Immediate small mucosal absorption seed for topical benzocaine spray (perfusing only).
            if agent_norm == "benzocaine" and self._circulation > 0.0:
                prev_central = self.methb_fraction
                self.methb_fraction = clamp(
                    self.methb_fraction + 0.04 * sev * self._circulation, 0.0, 0.85,
                )
                self._arterial_methb = clamp(
                    commit_arterial_step(self._arterial_methb, prev_central, self.methb_fraction, self._circulation),
                    0.0,
                    0.85,
                )
                self._last_central_methb = self.methb_fraction

    def record_methylene_blue_dose(self, dose_mg: float, *, circulation: float | None = None) -> None:
        """Record IV methylene blue dose for cumulative toxicity tracking and optical dip."""
        dose_val = finite_number("methylene blue dose", dose_mg)
        if dose_val <= 0.0:
            return
        self.cumulative_mb_mg = min(
            _MAX_CUMULATIVE_MB_MG,
            self.cumulative_mb_mg + min(dose_val, _MAX_CUMULATIVE_MB_MG),
        )
        # IV methylene blue causes a large transient optical SpO2 dip lasting ~4-5 min
        # (Kessler 1986: 99% -> 65% after 100 mg IV in 91 kg, 5 min recovery; Rong 2019:
        # n=103, 100 mg IV, median nadir 51%, median 49% relative drop [IQR 37-81%], duration 285 s).
        circ = (
            self._circulation
            if circulation is None or not math.isfinite(circulation)
            else clamp01(circulation)
        )
        dose_mg_kg = min(dose_val / self.weight_kg, _MAX_OPTICAL_LOAD_MG_KG)
        prev_load = self._mb_optical_load_mg_kg
        self._mb_optical_load_mg_kg = min(
            _MAX_OPTICAL_LOAD_MG_KG, self._mb_optical_load_mg_kg + dose_mg_kg * circ,
        )
        self._pending_mb_optical_load_mg_kg = min(
            _MAX_OPTICAL_LOAD_MG_KG, self._pending_mb_optical_load_mg_kg + dose_mg_kg * (1.0 - circ),
        )
        self._arterial_mb_optical_load = max(
            0.0,
            commit_arterial_step(self._arterial_mb_optical_load, prev_load, self._mb_optical_load_mg_kg, circ),
        )
        self.mb_optical_dip = self._optical_dip_for_load(self._arterial_mb_optical_load)
        self._pending_mb_optical_dip = self._optical_dip_for_load(self._pending_mb_optical_load_mg_kg)

    def sync_circulation(self, circulation: float) -> None:
        if circulation == self._circulation:
            return
        if not math.isfinite(circulation):
            return
        self._circulation = clamp01(circulation)

    def step(
        self,
        dt: float,
        *,
        methylene_blue_ce: float = 0.0,
        circulation: float = 1.0,
    ) -> None:
        """Advance methemoglobin oxidation, endogenous reduction, and methylene blue rescue."""
        if not math.isfinite(dt) or dt <= 0.0:
            return
        if circulation != self._circulation:
            self.sync_circulation(circulation)
        if (
            self.methb_fraction <= 0.0
            and self._arterial_methb <= 0.0
            and self.oxidizer_load <= 0.0
            and self._rebound_load <= 0.0
            and self._mb_optical_load_mg_kg <= 0.0
            and self._arterial_mb_optical_load <= 0.0
            and self._pending_mb_optical_load_mg_kg <= 0.0
            and self.mb_optical_dip <= 0.0
            and self._pending_mb_optical_dip <= 0.0
            and self.cumulative_mb_mg <= self._max_mb_mg
        ):
            self._last_central_methb = 0.0
            return
        circ = self._circulation
        dt_min = dt / 60.0
        central_before = self._last_central_methb
        mb_before = self._mb_optical_load_mg_kg
        # Optical dye bolus flushes in with circulation and clears linearly from central arterial pass
        # (~100 s tau) before mapping through the saturating pulse-ox optical curve so split boluses add.
        if self._pending_mb_optical_load_mg_kg > 0.0 and circ > 0.0:
            flush = self._pending_mb_optical_load_mg_kg * -math.expm1(-dt * circ / 15.0)
            self._pending_mb_optical_load_mg_kg = max(0.0, self._pending_mb_optical_load_mg_kg - flush)
            if self._pending_mb_optical_load_mg_kg < 1e-4:
                flush += self._pending_mb_optical_load_mg_kg
                self._pending_mb_optical_load_mg_kg = 0.0
            self._mb_optical_load_mg_kg += flush
        if self._mb_optical_load_mg_kg > 0.0 and circ > 0.0:
            self._mb_optical_load_mg_kg *= math.exp(-dt * circ / 100.0)
            if self._mb_optical_load_mg_kg < 2e-4 and self._pending_mb_optical_load_mg_kg <= 0.0:
                self._mb_optical_load_mg_kg = 0.0
        self._arterial_mb_optical_load = max(
            0.0,
            advance_arterial_lag(
                self._arterial_mb_optical_load, mb_before, self._mb_optical_load_mg_kg, dt, circ, 15.0,
            ),
        )
        if self._arterial_mb_optical_load < 2e-4 and self._mb_optical_load_mg_kg <= 0.0:
            self._arterial_mb_optical_load = 0.0
        self.mb_optical_dip = self._optical_dip_for_load(self._arterial_mb_optical_load)
        self._pending_mb_optical_dip = self._optical_dip_for_load(self._pending_mb_optical_load_mg_kg)

        # Oxidizer depot absorption/conversion requires systemic perfusion.
        oxidation_rate = 0.0
        if self.oxidizer_load > 0.0 and circ > 0.0:
            oxidation_rate += self._conv_rate_per_min * self.oxidizer_load * circ
            self.oxidizer_load *= math.exp(-dt * circ / self._depot_tau_s)
            if self.oxidizer_load < 1e-4:
                self.oxidizer_load = 0.0
        if self._rebound_load > 0.0 and circ > 0.0:
            # Slow secondary absorption/o-toluidine oxidation (tau ~2.5 h) drives rebound MetHb (Guay 2009).
            oxidation_rate += 0.0085 * self._rebound_load * circ
            self._rebound_load *= math.exp(-dt * circ / 9000.0)
            if self._rebound_load < 1e-4:
                self._rebound_load = 0.0

        # Paradoxical oxidation when cumulative methylene blue exceeds 7 mg/kg (Guay 2009).
        mb_ce = saturate_nonneg(float(methylene_blue_ce), 1e6)
        excess_mb_mg_kg = max(0.0, self.cumulative_mb_mg_kg - MAX_METHYLENE_BLUE_MG_KG)
        if excess_mb_mg_kg > 0.0 and mb_ce > 0.2:
            oxidation_rate += 0.022 * clamp(excess_mb_mg_kg / 1.5, 0.0, 2.5) * hill_function(
                mb_ce - 0.2, 0.6, 1.5,
            ) * circ

        # Taper NADPH-reductase benefit smoothly over 7.0 -> 8.0 mg/kg so paradoxical oxidation
        # dominates immediately above the 7 mg/kg clinical ceiling without a step cliff.
        reductase_keep = 1.0 - clamp01(excess_mb_mg_kg / 1.0)
        mb_red = (
            _MB_REDUCTASE_MAX_PER_MIN
            * hill_function(max(0.0, mb_ce), _MB_EC50_UG_ML, 1.4)
            * reductase_keep
            if mb_ce > 0.0 and reductase_keep > 0.0
            else 0.0
        )
        reduction_rate = _ENDOGENOUS_REDUCTASE_PER_MIN + mb_red * circ

        # Exact linear step for dm/dt = oxidation_rate * (0.85 - m) - reduction_rate * m.
        max_m = 0.85
        total_rate = oxidation_rate + reduction_rate
        if total_rate > 0.0:
            steady = (oxidation_rate * max_m) / total_rate
            self.methb_fraction = clamp(
                steady + (self.methb_fraction - steady) * math.exp(-total_rate * dt_min),
                0.0,
                max_m,
            )
        if self.methb_fraction < 1e-5 and self.oxidizer_load <= 0.0 and self._rebound_load <= 0.0 and oxidation_rate <= 0.0:
            self.methb_fraction = 0.0
            self.trigger_agent = "none"

        self._arterial_methb = clamp(
            advance_arterial_lag(
                self._arterial_methb, central_before, self.methb_fraction, dt, circ, 20.0,
            ),
            0.0,
            max_m,
        )
        self._last_central_methb = self.methb_fraction
