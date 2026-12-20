"""Two-compartment buffered crystalloid kinetics (Hahn 2017, Table 3; Hahn 2021)."""

import math
from dataclasses import dataclass, field

from anasim.core.utils import clamp, clamp01

# Saline's urinary elimination relative to Ringer's, fitted to Reid 2003: 2 L over 1 h gave
# median 6 h urine of 450 mL after saline and 1000 mL after Hartmann's.
SALINE_ELIMINATION = 0.25
# Renal autoregulation limits glomerular filtration pressure above normotension;
# cap Hahn's power laws near the upper end of the fitted perioperative range.
_HAHN_MAP_MAX_MMHG = 105.0
_MAX_CRYSTALLOID_K10_PER_MIN = 0.025


def _decay_and_integral(rate: float, minutes: float) -> tuple[float, float]:
    """Return (exp(-rate * minutes), (1 - exp(-rate * minutes)) / rate) with one transcendental call."""
    rm = rate * minutes
    if rm <= 1.0:
        om_e = -math.expm1(-rm)
        return 1.0 - om_e, (minutes if rate <= 1e-12 else om_e / rate)
    decay = math.exp(-rm)
    return decay, (minutes if rate <= 1e-12 else (1.0 - decay) / rate)


@dataclass(slots=True)
class CrystalloidKinetics:
    """Infused volume in plasma and exchanging interstitium (mL)."""

    central_ml: float = 0.0
    interstitial_ml: float = 0.0
    saline_fraction: float = 0.0
    dextrose_fraction: float = 0.0
    _cached_age: float = field(default=-1.0, init=False, repr=False, compare=False)
    _cached_age_factor: float = field(default=1.0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("central_ml", "interstitial_ml"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, float(val))
        for name in ("saline_fraction", "dextrose_fraction"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{name} must be finite and between 0 and 1")
            setattr(self, name, float(val))

    def infuse(self, volume_ml: float, saline: bool, *, dextrose: bool = False) -> None:
        if not math.isfinite(volume_ml) or volume_ml <= 0.0:
            return
        total = self.central_ml + self.interstitial_ml + volume_ml
        if total > 0.0:
            self.saline_fraction += (float(saline) - self.saline_fraction) * volume_ml / total
            self.dextrose_fraction += (float(dextrose) - self.dextrose_fraction) * volume_ml / total
        self.central_ml += volume_ml

    def step(
        self, dt_s: float, map_mmHg: float, age: float, elimination_scale: float,
        available_ml: float, *, urinary_elimination: bool = True,
        circulation: float = 1.0, mcfp_mmHg: float = 0.0,
        baseline_map_mmHg: float = 81.3,
    ) -> tuple[float, float, float]:
        """Advance exact kinetics; return vascular change, urine, and sequestration (mL)."""
        if not math.isfinite(dt_s) or dt_s <= 0.0 or self.central_ml + self.interstitial_ml == 0.0:
            return 0.0, 0.0, 0.0
        # Distribution slows with arterial pressure, as at anesthesia induction
        # (Hahn 2021: exponent 2.34), around Hahn 2017's reference pressure.
        # During low-flow/arrest states with elevated venous filling pressure (MCFP),
        # venous/capillary hydrostatic filtration continues to extravasate crystalloid.
        flow_scale = clamp01(circulation)
        if math.isfinite(map_mmHg + mcfp_mmHg + age + elimination_scale + available_ml):
            eff_map = clamp(map_mmHg, 0.0, _HAHN_MAP_MAX_MMHG)
            safe_mcfp = clamp(mcfp_mmHg, 0.0, 100.0)
            safe_age = clamp(age, 1.0, 120.0)
            safe_elim = clamp(elimination_scale, 0.0, 20.0)
            safe_avail = clamp(available_ml, 0.0, 1e6)
        else:
            eff_map = clamp(map_mmHg, 0.0, _HAHN_MAP_MAX_MMHG) if math.isfinite(map_mmHg) else 0.0
            safe_mcfp = clamp(mcfp_mmHg, 0.0, 100.0) if math.isfinite(mcfp_mmHg) else 0.0
            safe_age = clamp(age, 1.0, 120.0) if math.isfinite(age) else 40.0
            safe_elim = clamp(elimination_scale, 0.0, 20.0) if math.isfinite(elimination_scale) else 1.0
            safe_avail = clamp(available_ml, 0.0, 1e6) if math.isfinite(available_ml) else 0.0
        k12_venous = (
            0.018 * clamp01((safe_mcfp - 8.0) / 10.0) * clamp01((60.0 - eff_map) / 40.0)
            if safe_mcfp > 8.0 and eff_map < 60.0
            else 0.0
        )
        # Dextrose free-water ICF shift is handled thermodynamically by FluidBalance
        # osmotic equilibration as glucose clears (Sjöstrand 2001; Sjöstrand and Hahn 2004); hypotonic
        # free water adds ADH-suppressed water diuresis above balanced crystalloid.
        dex = self.dextrose_fraction
        map_ratio = eff_map / 81.3
        # Ewaldsson and Hahn 2001 / Hahn 2021: capillary distribution (k12) falls
        # with relative MAP below the patient's awake baseline during anesthesia,
        # while urinary elimination (k10) stays anchored to Hahn 2017's 81.3 mmHg.
        k12_ref = (
            max(81.3, clamp(baseline_map_mmHg, 60.0, _HAHN_MAP_MAX_MMHG))
            if math.isfinite(baseline_map_mmHg)
            else 81.3
        )
        k12_map_ratio = eff_map / k12_ref
        k12 = 0.0956 * (k12_map_ratio ** 2.34) * flow_scale + k12_venous
        k21 = 0.0506 * flow_scale
        kb = 0.0052 * flow_scale
        if urinary_elimination:
            if safe_age != self._cached_age:
                self._cached_age = safe_age
                self._cached_age_factor = (safe_age / 40.0) ** -1.5
            raw_k10 = (
                0.0065 * (map_ratio ** 5.2) * self._cached_age_factor * safe_elim * flow_scale
                * (1.0 - (1.0 - SALINE_ELIMINATION) * self.saline_fraction)
                * (1.0 + 0.55 * dex)
            )
        else:
            raw_k10 = 0.0
        k10 = min(raw_k10, _MAX_CRYSTALLOID_K10_PER_MIN)
        central = min(self.central_ml, safe_avail)
        # Preserve the minimum blood volume and remaining red cells.
        protected = self.central_ml - central
        peripheral = self.interstitial_ml
        a, d = k12 + k10 + kb, k21
        if a + d <= 1e-15:
            return 0.0, 0.0, 0.0
        minutes = dt_s / 60.0
        if abs(a - d) < 1e-9 and k12 * k21 == 0.0:
            decay, int_exp = _decay_and_integral(a, minutes)
            if k21 > 0.0:
                c_new = (central + d * peripheral * minutes) * decay
                ramp_int = (
                    0.5 * minutes * minutes
                    if a <= 1e-6
                    else (1.0 - (1.0 + a * minutes) * decay) / (a * a)
                )
                c_int = central * int_exp + d * peripheral * ramp_int
                p_new = peripheral * math.exp(-d * minutes)
            else:
                c_new = central * decay
                c_int = central * int_exp
                p_new = peripheral + k12 * c_int
            self.central_ml = protected + c_new
            self.interstitial_ml = p_new
            return c_new - central, k10 * c_int, kb * c_int
        discriminant = math.sqrt((a - d)**2 + 4.0 * k12 * k21)
        fast = (a + d + discriminant) / 2.0
        slow = (k10 + kb) * k21 / fast
        gap = fast - slow
        central_fast = ((a - slow) * central - k21 * peripheral) / gap
        central_slow = central - central_fast
        peripheral_fast = ((d - slow) * peripheral - k12 * central) / gap
        peripheral_slow = peripheral - peripheral_fast
        fast_decay, fast_int = _decay_and_integral(fast, minutes)
        slow_decay, slow_int = _decay_and_integral(slow, minutes)
        self.central_ml = protected + central_slow * slow_decay + central_fast * fast_decay
        self.interstitial_ml = peripheral_slow * slow_decay + peripheral_fast * fast_decay
        central_integral = central_slow * slow_int + central_fast * fast_int
        urine, sequestration = k10 * central_integral, kb * central_integral
        return self.central_ml - protected - central, urine, sequestration
