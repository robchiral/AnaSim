"""Tension pneumothorax with positive-pressure progression and N2O cavity expansion.

Intrapleural air-to-pressure and hemodynamic collapse kinetics are calibrated to
ventilated porcine data (Nelson 2013) and the human systematic review of
spontaneous vs positive-pressure tension pneumothorax (Roberts 2015). Nitrous
oxide diffusion into the closed pleural gas space follows canine pleural cavity
kinetics (Eger and Saidman 1965): volume doubles by ~10 min and approaches
1 / (1 - F_A_N2O) over 1-2 h.
"""

from __future__ import annotations

import math

from anasim.core.constants import CMH2O_TO_MMHG
from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.domain import finite_number

# Eger and Saidman 1965 (canine pleural cavity, 68-78% N2O): 50% end-tidal N2O
# reached in ~5 min, volume doubled at 10 min, tripled at 45 min, ~4x at 2 h.
N2O_PLEURAL_TAU_S = 1300.0
DECOMPRESSION_TAU_S = 8.0  # Calibrated chest-tube venting time constant
MAX_PLEURAL_PRESSURE_MMHG = 24.0
MAX_PLEURAL_VOLUME_L = 4.5
MED_TRANSMISSION_FRACTION = 0.90


class PneumothoraxModel:
    """Unilateral tension pneumothorax state, N2O diffusion, and chest decompression."""

    def __init__(self, reference_frc_l: float = 2.4) -> None:
        reference_frc_l = finite_number("reference_frc_l", reference_frc_l)
        if reference_frc_l <= 0.0:
            raise ValueError("reference_frc_l must be greater than zero")
        self.reference_hemithorax_l = clamp(2.0 * (reference_frc_l / 2.4), 1.2, 3.0)
        self.active: bool = False
        self.decompressed: bool = False
        self.air_volume_l: float = 0.0
        self.n2o_volume_l: float = 0.0
        self.severity_scale: float = 1.0
        self.last_airway_leak_l: float = 0.0
        self.last_airway_air_l: float = 0.0
        self.last_airway_n2o_l: float = 0.0

    @property
    def total_volume_l(self) -> float:
        return self.air_volume_l + self.n2o_volume_l

    @property
    def collapse_fraction(self) -> float:
        """Ipsilateral lung collapse fraction (0-1)."""
        total = self.air_volume_l + self.n2o_volume_l
        if total <= 0.0:
            return 0.0
        return clamp01(total / max(0.5, 0.85 * self.reference_hemithorax_l))

    @property
    def pleural_pressure_mmhg(self) -> float:
        """Intrapleural pressure above resting baseline (mmHg, 0-24).

        Low-pressure lung collapse phase (<45% hemithorax volume) transitions to
        steep mediastinal shift and vena caval compression above 45% (Nelson
        2013 ventilated swine: CO -67% near 10 mmHg, PEA near mean 20 mmHg).
        """
        total = self.air_volume_l + self.n2o_volume_l
        if total <= 0.0:
            return 0.0
        vol_ratio = total / max(0.5, self.reference_hemithorax_l)
        if vol_ratio <= 0.45:
            return 10.0 * vol_ratio  # 0 to 4.5 mmHg during initial ipsilateral collapse
        return min(MAX_PLEURAL_PRESSURE_MMHG, 4.5 + 22.0 * ((vol_ratio - 0.45) ** 1.35))

    @property
    def mediastinal_pit_mmhg(self) -> float:
        """Additional intrathoracic pressure transmitted to the venae cavae and heart (mmHg)."""
        if self.air_volume_l + self.n2o_volume_l <= 0.0:
            return 0.0
        return MED_TRANSMISSION_FRACTION * self.pleural_pressure_mmhg

    @property
    def lung_collapse_fraction(self) -> float:
        """Fraction of total bilateral lung volume lost to unilateral collapse (0-0.50)."""
        if self.air_volume_l + self.n2o_volume_l <= 0.0:
            return 0.0
        return 0.50 * self.collapse_fraction

    @property
    def chest_wall_stiffness_add(self) -> float:
        """Extra effective thoracic elastance under high pleural tension (collapses PCV VT)."""
        if self.air_volume_l + self.n2o_volume_l <= 0.0:
            return 0.0
        return 1.45 * clamp01((self.pleural_pressure_mmhg - 2.0) / 13.0)

    @property
    def shunt_fraction(self) -> float:
        """Calibrated ipsilateral unventilated perfusion shunt (0-0.38)."""
        if self.air_volume_l + self.n2o_volume_l <= 0.0:
            return 0.0
        return 0.38 * self.collapse_fraction

    def start(self, *, severity: float = 1.0, initial_volume_l: float = 0.25) -> None:
        """Start an active one-way pleural air leak."""
        sev = clamp(finite_number("pneumothorax severity", severity), 0.2, 3.0)
        init_vol = clamp(finite_number("initial pneumothorax volume", initial_volume_l), 0.0, MAX_PLEURAL_VOLUME_L)
        self.active = True
        self.decompressed = False
        self.severity_scale = sev
        target_air = min(init_vol, max(0.0, MAX_PLEURAL_VOLUME_L - self.n2o_volume_l))
        if self.air_volume_l < target_air:
            self.air_volume_l = target_air

    def set_closed_volume(self, air_volume_l: float) -> None:
        """Seed a closed (non-leaking) pneumothorax volume (e.g., to test N2O expansion)."""
        vol = clamp(finite_number("closed pneumothorax volume", air_volume_l), 0.0, MAX_PLEURAL_VOLUME_L)
        self.active = False
        self.decompressed = False
        self.air_volume_l = vol
        self.n2o_volume_l = 0.0

    def stop(self) -> None:
        """Seal the active pleural leak without venting trapped gas."""
        self.active = False

    def decompress(self) -> None:
        """Perform chest decompression, venting trapped pleural gas and halting tension buildup."""
        self.decompressed = True
        self.active = False

    def reset(self) -> None:
        self.active = False
        self.decompressed = False
        self.air_volume_l = 0.0
        self.n2o_volume_l = 0.0
        self.severity_scale = 1.0
        self.last_airway_leak_l = 0.0
        self.last_airway_air_l = 0.0
        self.last_airway_n2o_l = 0.0

    def rollback_airway_leak(self, unbilled_fraction: float) -> None:
        """Remove the unbilled fraction of the most recent airway-driven pleural leak."""
        frac = clamp01(clamp_finite(float(unbilled_fraction), 0.0, 1.0, 0.0))
        if frac <= 0.0 or self.last_airway_leak_l <= 0.0:
            return
        self.air_volume_l = max(0.0, self.air_volume_l - self.last_airway_air_l * frac)
        self.n2o_volume_l = max(0.0, self.n2o_volume_l - self.last_airway_n2o_l * frac)
        keep = 1.0 - frac
        self.last_airway_air_l *= keep
        self.last_airway_n2o_l *= keep
        self.last_airway_leak_l = self.last_airway_air_l + self.last_airway_n2o_l

    def step_n2o_diffusion(
        self,
        dt: float,
        *,
        p_art_n2o: float = 0.0,
        circulation: float = 1.0,
    ) -> None:
        """Advance blood-borne pleural N2O diffusion independently of airway gas transfer."""
        if self.decompressed or not math.isfinite(dt) or dt <= 0.0:
            return
        if self.air_volume_l <= 1e-5 and self.n2o_volume_l <= 1e-5:
            return
        dt = min(dt, 3600.0)
        circ = clamp_finite(float(circulation), 0.0, 1.0, 0.0)
        if circ <= 0.0:
            return
        f_n2o_blood = clamp_finite(float(p_art_n2o), 0.0, 0.85, 0.0)
        n2o_ratio = f_n2o_blood / max(0.15, 1.0 - f_n2o_blood)
        self._step_n2o_diffusion(-math.expm1(-dt * circ / N2O_PLEURAL_TAU_S), n2o_ratio, f_n2o_blood)

    def _step_n2o_diffusion(self, alpha: float, n2o_ratio: float, f_n2o_blood: float) -> None:
        """Equilibrate closed-space N2O toward Dalton equilibrium V_n2o_eq = V_air * F_N2O / (1 - F_N2O)."""
        if alpha <= 0.0 or (self.air_volume_l <= 1e-5 and self.n2o_volume_l <= 1e-5):
            return
        target_n2o = self.air_volume_l * n2o_ratio
        self.n2o_volume_l = clamp(
            self.n2o_volume_l + (target_n2o - self.n2o_volume_l) * alpha,
            0.0,
            max(0.0, MAX_PLEURAL_VOLUME_L - self.air_volume_l),
        )
        if self.n2o_volume_l < 1e-5 and f_n2o_blood <= 1e-4:
            self.n2o_volume_l = 0.0

    def step(
        self,
        dt: float,
        *,
        ppv_active: bool = False,
        spontaneous_vent_active: bool = True,
        mean_paw_cmh2o: float = 0.0,
        peep_cmh2o: float = 0.0,
        peak_paw_cmh2o: float | None = None,
        airway_patency: float = 1.0,
        p_alv_n2o: float = 0.0,
        p_art_n2o: float | None = None,
        circulation: float = 1.0,
        max_airway_leak_l: float | None = None,
        include_n2o: bool = True,
    ) -> None:
        """Advance pleural gas volume and (optionally) blood-borne N2O diffusion over dt seconds."""
        self.last_airway_leak_l = 0.0
        self.last_airway_air_l = 0.0
        self.last_airway_n2o_l = 0.0
        if not self.active and self.air_volume_l <= 1e-5 and self.n2o_volume_l <= 1e-5:
            if not self.decompressed or (self.air_volume_l == 0.0 and self.n2o_volume_l == 0.0):
                return
        if not math.isfinite(dt) or dt <= 0.0:
            return
        dt = min(dt, 3600.0)
        if self.decompressed:
            decay = math.exp(-dt / DECOMPRESSION_TAU_S)
            self.air_volume_l *= decay
            self.n2o_volume_l *= decay
            if self.air_volume_l < 1e-4:
                self.air_volume_l = 0.0
            if self.n2o_volume_l < 1e-4:
                self.n2o_volume_l = 0.0
            return

        mean_paw = clamp_finite(float(mean_paw_cmh2o), -50.0, 150.0, 0.0)
        peep = clamp_finite(float(peep_cmh2o), 0.0, 80.0, 0.0)
        peak_paw = (
            None
            if peak_paw_cmh2o is None
            else clamp_finite(float(peak_paw_cmh2o), 0.0, 150.0, 0.0)
        )
        patency = clamp_finite(float(airway_patency), 0.0, 1.0, 0.0)
        pat_gate = clamp01(patency / 0.15)
        f_n2o_alv = clamp_finite(float(p_alv_n2o), 0.0, 0.85, 0.0)
        raw_blood_n2o = p_alv_n2o if p_art_n2o is None else p_art_n2o
        f_n2o_blood = clamp_finite(float(raw_blood_n2o), 0.0, 0.85, 0.0)
        circ = clamp_finite(float(circulation), 0.0, 1.0, 0.0)
        n2o_ratio = f_n2o_blood / max(0.15, 1.0 - f_n2o_blood)
        airway_budget = (
            None
            if max_airway_leak_l is None
            else max(0.0, clamp_finite(float(max_airway_leak_l), 0.0, MAX_PLEURAL_VOLUME_L, 0.0))
        )
        if self.active:
            substeps = max(1, math.ceil(dt / 0.5))
            sub_dt = dt / substeps
            # Passive positive-pressure entry cannot pressurize the pleural space above
            # alveolar/peak airway pressure (converted to mmHg) and halts behind occluded airways.
            ppv_ceiling_mmhg = (
                MAX_PLEURAL_PRESSURE_MMHG
                if peak_paw is None
                else min(MAX_PLEURAL_PRESSURE_MMHG, max(0.0, peak_paw) * CMH2O_TO_MMHG)
            )
            n2o_alpha_sub = (
                -math.expm1(-sub_dt * circ / N2O_PLEURAL_TAU_S)
                if (include_n2o and circ > 0.0)
                else 0.0
            )
            airway_added_total = 0.0
            airway_added_air = 0.0
            airway_added_n2o = 0.0
            for _ in range(substeps):
                p_now = self.pleural_pressure_mmhg
                driving = max(0.0, mean_paw + 0.5 * max(0.0, peep))
                leak_l = 0.0
                ppv_gate = clamp01((driving - 0.5) / 1.5) * pat_gate
                if ppv_active and ppv_gate > 0.0 and p_now < ppv_ceiling_mmhg:
                    if peak_paw is None:
                        pressure_head = max(0.06, 1.0 - p_now / MAX_PLEURAL_PRESSURE_MMHG)
                    else:
                        pressure_head = clamp01((ppv_ceiling_mmhg - p_now) / max(1.0, ppv_ceiling_mmhg))
                    leak_l = self.severity_scale * 0.011 * (driving / 10.0) * ppv_gate * pressure_head * sub_dt
                if spontaneous_vent_active and pat_gate > 0.0 and p_now < 9.0:
                    # Spontaneous negative-pressure breathing progresses slowly and rarely
                    # reaches lethal tension alone (Roberts 2015).
                    spont_head = max(0.0, 1.0 - p_now / 9.0)
                    leak_l = max(leak_l, self.severity_scale * 0.0012 * pat_gate * spont_head * sub_dt)
                if leak_l > 0.0:
                    headroom = max(0.0, MAX_PLEURAL_VOLUME_L - (self.air_volume_l + self.n2o_volume_l))
                    if airway_budget is not None:
                        headroom = min(headroom, max(0.0, airway_budget - airway_added_total))
                    added = min(leak_l, headroom)
                    if added > 0.0:
                        add_air = added * (1.0 - f_n2o_alv)
                        add_n2o = added * f_n2o_alv
                        self.air_volume_l += add_air
                        self.n2o_volume_l += add_n2o
                        airway_added_air += add_air
                        airway_added_n2o += add_n2o
                        airway_added_total += added
                if n2o_alpha_sub > 0.0:
                    self._step_n2o_diffusion(n2o_alpha_sub, n2o_ratio, f_n2o_blood)
            self.last_airway_air_l = airway_added_air
            self.last_airway_n2o_l = airway_added_n2o
            self.last_airway_leak_l = airway_added_total
        elif include_n2o and circ > 0.0:
            # Blood-borne N2O diffuses into or out of closed pleural spaces (canine data in Eger and Saidman 1965).
            self._step_n2o_diffusion(-math.expm1(-dt * circ / N2O_PLEURAL_TAU_S), n2o_ratio, f_n2o_blood)
