"""Saturable extracorporeal circuit drug sequestration (adsorption).

Parameterized against:
- Shekar 2012: 24 h ex-vivo whole-blood ECMO recovery (fentanyl 3%,
  midazolam 13%, morphine 103%).
- Khurana 2023: saturable ex-vivo ECMO circuit adsorption of propofol
  (bolus depletion followed by >80% recovery during and after continuous infusion).
- Morales Castro 2025: in-vivo adult VV ECMO (n = 11) propofol and fentanyl
  clearance increases on ECMO initiation and plateaus after ~8 hours as binding
  sites saturate.
- Dallefeld 2020: 24 h ex-vivo PMP ECMO recovery for dexmedetomidine (34%).
- Nørholt 2026: 24 h ex-vivo whole-blood ECMO recovery for remimazolam (15 ± 2%
  vs midazolam 52 ± 13%).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from anasim.core.utils import clamp01, clamp_finite


@dataclass(frozen=True, slots=True)
class SequestrationSpec:
    """First-order saturable circuit adsorption parameters for one IV drug.

    adsorption_cl_l_min: initial adsorption clearance (L/min) at 4 L/min circuit flow
        on a fresh adult circuit (scales sublinearly with blood flow).
    capacity_mass: finite mass binding capacity in the drug's PK model mass units
        (c1 * L: mg for mcg/mL drugs; mcg for ng/mL drugs) so adsorption saturates
        naturally during sustained infusions.
    coat_tau_s: time constant (s) over which plasma proteins/lipids passivate
        circuit surfaces even without drug exposure (~8 h plateau per Morales Castro 2025).
    """

    adsorption_cl_l_min: float
    capacity_mass: float
    coat_tau_s: float = 14400.0  # 4 h tau -> ~86% passivated by 8 h


# Model mass units (c1 * V1):
# - mcg/mL * L = mg (propofol, remimazolam, amiodarone, ketamine, etomidate, lidocaine, bupivacaine, ropivacaine)
# - ng/mL * L = mcg (fentanyl, midazolam, dexmedetomidine)
SEQUESTRATION_SPECS: dict[str, SequestrationSpec] = {
    # Khurana 2023: rapid ex-vivo propofol adsorption;
    # Morales Castro 2025: transient in-vivo clearance surge plateauing ~8 h.
    "propofol": SequestrationSpec(adsorption_cl_l_min=0.42, capacity_mass=180.0, coat_tau_s=12000.0),
    # Shekar 2012: fentanyl 3% recovery at 24 h ex vivo; Morales Castro 2025 in-vivo surge.
    "fentanyl": SequestrationSpec(adsorption_cl_l_min=0.48, capacity_mass=350.0, coat_tau_s=14400.0),
    # Shekar 2012: strong ex-vivo midazolam sequestration (13% recovery at 24 h).
    "midazolam": SequestrationSpec(adsorption_cl_l_min=0.28, capacity_mass=18000.0, coat_tau_s=14400.0),
    # Nørholt 2026: 24 h ex-vivo whole-blood ECMO recovery 15 ± 2% for remimazolam
    # (greater circuit adsorption than midazolam's 52 ± 13% in the same model; mg mass units).
    "remimazolam": SequestrationSpec(adsorption_cl_l_min=0.36, capacity_mass=45.0, coat_tau_s=14400.0),
    # Dallefeld 2020: Maquet Quadrox iD 1.8 m^2 PMP circuit 34% recovery at 24 h (66% extraction),
    # non-saturating after a single 600 pg/mL bolus; scaled proportionally to Shekar 2012 benchmarks.
    "dexmedetomidine": SequestrationSpec(adsorption_cl_l_min=0.15, capacity_mass=250.0, coat_tau_s=14400.0),
    # Lipophilic cardiac/anesthetic agents: calibrated extrapolations for PVC/PMP binding.
    "amiodarone": SequestrationSpec(adsorption_cl_l_min=0.18, capacity_mass=120.0, coat_tau_s=14400.0),
    "ketamine": SequestrationSpec(adsorption_cl_l_min=0.10, capacity_mass=60.0, coat_tau_s=14400.0),
    "etomidate": SequestrationSpec(adsorption_cl_l_min=0.08, capacity_mass=15.0, coat_tau_s=14400.0),
    "lidocaine": SequestrationSpec(adsorption_cl_l_min=0.06, capacity_mass=80.0, coat_tau_s=14400.0),
    "bupivacaine": SequestrationSpec(adsorption_cl_l_min=0.14, capacity_mass=40.0, coat_tau_s=14400.0),
    "ropivacaine": SequestrationSpec(adsorption_cl_l_min=0.10, capacity_mass=50.0, coat_tau_s=14400.0),
    # Morphine (Shekar 2012: 103% recovery), remifentanil (hydrophilic ester), NMBAs, pressors:
    # negligible circuit sequestration (omitted -> 0.0).
    # Nitroglycerin, nicardipine, and clevidipine are omitted: large nitroglycerin losses occurred on
    # obsolete polyurethane bubble-oxygenator defoamers (Dasta 1983, 1986; Booth 1991), whereas
    # modern hollow-fiber polypropylene/PMP membranes show minimal binding relative to NTG's
    # ~7 L/min arterial clearance; nicardipine lacks circuit extraction data; and clevidipine
    # had zero measured CPB circuit extraction across oxygenator ports (Vuylsteke 2000).
}


class CircuitSequestration:
    """Tracks adsorbed drug mass per fresh extracorporeal circuit."""

    def __init__(self) -> None:
        self.adsorbed_mass: dict[str, float] = {}
        self.circuit_age_s: float = 0.0

    def reset(self) -> None:
        """Reset binding state for a newly primed circuit."""
        self.adsorbed_mass.clear()
        self.circuit_age_s = 0.0

    def step(
        self,
        dt: float,
        blood_flow_l_min: float,
        pk_models: dict,
        *,
        membrane_area_m2: float = 1.8,
        active: bool = True,
    ) -> None:
        """Remove adsorbed drug from central PK compartments while conserving circuit mass."""
        if not active or not math.isfinite(dt) or dt <= 0.0 or math.isnan(blood_flow_l_min):
            return
        q_flow = clamp_finite(blood_flow_l_min, 0.0, 100.0, 0.0)
        if q_flow <= 0.0:
            return
        self.circuit_age_s += dt * clamp01(q_flow / 0.25)
        area_m2 = clamp_finite(float(membrane_area_m2), 0.0, 20.0, 1.8)
        area_scale = clamp01(area_m2 / 1.8) if area_m2 < 1.8 else (area_m2 / 1.8) ** 0.7
        flow_scale = (min(q_flow, 7.0) / 4.0) ** 0.35
        dt_min = dt / 60.0
        for key, spec in SEQUESTRATION_SPECS.items():
            model = pk_models.get(key)
            if model is None:
                continue
            c1 = model.state.c1
            if not math.isfinite(c1) or c1 <= 0.0:
                continue
            v1 = model.v1
            if not math.isfinite(v1) or v1 <= 0.0:
                continue
            bound = self.adsorbed_mass.get(key, 0.0)
            cap = spec.capacity_mass * max(0.3, area_scale)
            headroom = clamp01(1.0 - bound / cap)
            if headroom <= 1e-6:
                continue
            passivation = math.exp(-self.circuit_age_s / spec.coat_tau_s)
            # Single-pass adsorption clearance cannot exceed circuit blood flow (<=100% extraction).
            eff_cl = min(
                q_flow,
                spec.adsorption_cl_l_min * area_scale * flow_scale * headroom * passivation,
            )
            if eff_cl <= 1e-9:
                continue
            # Exact exponential step on C1 so sequestration is step-size invariant and never negative.
            removed_frac = -math.expm1(-eff_cl * dt_min / v1)
            mass_c1 = c1 * v1
            removed_mass = min(mass_c1 * removed_frac, cap - bound)
            if removed_mass > 0.0:
                model.state.c1 = max(0.0, c1 - removed_mass / v1)
                self.adsorbed_mass[key] = bound + removed_mass
