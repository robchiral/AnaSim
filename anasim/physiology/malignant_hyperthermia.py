"""Triggered skeletal muscle hypermetabolism and its suppression by dantrolene.

Clinical presentation and dantrolene dosing follow Larach 2010 (n=286 NAMHR
cohort) and Glahn 2025; succinylcholine onset acceleration follows Visoiu 2014.
Dantrolene skeletal muscle twitch depression without respiratory impairment
follows Flewellen 1983.
"""

import math

from anasim.core.utils import clamp, clamp01, clamp_finite, hill_function


def dantrolene_twitch_fraction(concentration: float) -> float:
    """Remaining twitch height fraction (0.25-1.0) without TOF fade; concentration in mcg/mL.

    Flewellen 1983: twitch depression in volunteers reached a 75% plateau at
    about 2.4 mg/kg, while ventilation was unchanged, so respiratory muscles
    are spared.
    """
    return 1.0 - 0.75 * hill_function(concentration, 1.0, 2.0)


SUCCINYLCHOLINE_TRIGGER_WINDOW_S = 3600.0


def triggering_exposure(
    sevo_mac: float, succinylcholine_cp: float, *, recent_succinylcholine: bool = False,
) -> bool:
    sevo = clamp_finite(sevo_mac, 0.0, 1e6, 0.0)
    sux = clamp_finite(succinylcholine_cp, 0.0, 1e6, 0.0)
    return sevo > 0.001 or sux > 0.01 or recent_succinylcholine


def dantrolene_inhibition(sevo_mac: float, succinylcholine_cp: float, dantrolene_ce: float) -> float:
    """Fractional RyR1 suppression by dantrolene under competitive volatile/succinylcholine opposition."""
    sevo = clamp_finite(sevo_mac, 0.0, 1e6, 0.0)
    sux = clamp_finite(succinylcholine_cp, 0.0, 1e6, 0.0)
    dant = clamp_finite(dantrolene_ce, 0.0, 1e6, 0.0)
    active_sevo = max(0.0, sevo - 0.25)
    trigger_drive = clamp(active_sevo / 0.55, 0.0, 2.5) + clamp(sux / 0.4, 0.0, 2.0)
    return hill_function(dant, 1.5 * (1.0 + 4.5 * trigger_drive), 3.0)


class MalignantHyperthermia:
    """Crisis severity, 0-1."""

    def __init__(self):
        self._active = False
        self._susceptible = False
        self.severity = 0.0
        self._controlled = False
        self._suppression_dwell_s = 0.0
        self._anoxic_reserve = 1.0

    @property
    def active(self) -> bool:
        return self._active

    @active.setter
    def active(self, value: bool) -> None:
        self._active = bool(value)
        self._susceptible = self._active
        self._controlled = False
        self._suppression_dwell_s = 0.0
        if not self._active and self.severity <= 0.0:
            self._anoxic_reserve = 1.0

    @property
    def susceptible(self) -> bool:
        return self._susceptible

    def step(self, dt: float, *, sevo_mac: float, succinylcholine_cp: float,
             dantrolene_ce: float, oxygen_supply: float = 1.0,
             muscle_sevo_mac: float | None = None) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            return
        if not self._active and not self._susceptible and self.severity == 0.0:
            self._controlled = False
            if self._anoxic_reserve < 1.0:
                oxy = clamp01(oxygen_supply)
                if oxy > 0.15:
                    recover_frac = clamp01((oxy - 0.15) / 0.15)
                    self._anoxic_reserve += (1.0 - self._anoxic_reserve) * -math.expm1(-dt * recover_frac / 120.0)
                    if self._anoxic_reserve > 1.0 - 1e-4:
                        self._anoxic_reserve = 1.0
            return
        sevo_mac = clamp_finite(sevo_mac, 0.0, 1e6, 0.0)
        mus_mac = sevo_mac if muscle_sevo_mac is None else clamp_finite(muscle_sevo_mac, 0.0, 1e6, 0.0)
        eff_sevo_mac = max(sevo_mac, mus_mac)
        succinylcholine_cp = clamp_finite(succinylcholine_cp, 0.0, 1e6, 0.0)
        dantrolene_ce = clamp_finite(dantrolene_ce, 0.0, 1e6, 0.0)
        if not self._active and self._susceptible:
            if sevo_mac > 0.05 or succinylcholine_cp > 0.01:
                self._active = True
                self._controlled = False
        oxy = clamp01(oxygen_supply)
        if oxy < 0.15 and (self._active or self.severity > 0.0):
            # Finite skeletal-muscle anaerobic glycogen/ATP budget during complete zero-flow anoxia.
            anoxic_frac = 1.0 - oxy / 0.15
            self._anoxic_reserve *= math.exp(-dt * max(0.2, self.severity) * anoxic_frac / 180.0)
            if self._anoxic_reserve < 1e-4:
                self._anoxic_reserve = 0.0
        elif oxy > 0.15 and self._anoxic_reserve < 1.0:
            recover_frac = clamp01((oxy - 0.15) / 0.15)
            self._anoxic_reserve += (1.0 - self._anoxic_reserve) * -math.expm1(-dt * recover_frac / 120.0)
            if self._anoxic_reserve > 1.0 - 1e-4:
                self._anoxic_reserve = 1.0
        if self._active:
            # Active delivered/alveolar volatile anesthetic (>0.25 MAC) and succinylcholine
            # competitively oppose dantrolene at RyR1 while ongoing trigger delivery continues;
            # slow-washout residual muscle compartment vapor does not block dantrolene rescue
            # once the vaporizer is off and alveolar/arterial vapor clears (Glahn 2025).
            inhibition = dantrolene_inhibition(sevo_mac, succinylcholine_cp, dantrolene_ce)
            if (
                inhibition > 0.70
                and self.severity < 0.02
                and sevo_mac <= 0.05
                and succinylcholine_cp <= 0.01
            ):
                self._suppression_dwell_s += dt
                if self._suppression_dwell_s + 1e-9 >= 360.0:
                    self._controlled = True
            else:
                self._suppression_dwell_s = 0.0
            # Trigger removal alone does not abort an established crisis, whereas
            # sustained full suppression after trigger elimination resolves without
            # relapse despite trace post-washout adipose/muscle sevoflurane.
            sevo_threshold = 0.05 if self._controlled else 0.001
            exposed = sevo_mac > sevo_threshold or succinylcholine_cp > 0.01
            if exposed:
                self._controlled = False
            recovery = inhibition / 42.0
            if self._controlled:
                growth = 0.0
                recovery = max(recovery, 1.0 / 180.0)
            else:
                # Succinylcholine accelerates fulminant onset compared with volatile alone (Visoiu 2014).
                sux_boost = 1.0 + 0.35 * clamp01(succinylcholine_cp / 0.02)
                trigger_drive = clamp01(max(eff_sevo_mac / 0.05, succinylcholine_cp / 0.05))
                tau_on = (600.0 - 420.0 * trigger_drive) / sux_boost
                anoxic_gate = self._anoxic_reserve + (1.0 - self._anoxic_reserve) * clamp01((oxy - 0.15) / 0.15)
                growth = (1.0 / tau_on) * (1.0 - inhibition) * anoxic_gate
        else:
            self._controlled = False
            growth, recovery = 0.0, 1.0 / 90.0
        rate = growth + recovery
        if rate > 0.0:
            self.severity += (growth / rate - self.severity) * -math.expm1(-dt * rate)
        if self._active and self._controlled and self.severity < 1e-3:
            self.severity = 0.0
            self._active = False
            self._controlled = False
        elif not self._active and self.severity < 1e-6:
            self.severity = 0.0

    @property
    def anoxic_reserve(self) -> float:
        return self._anoxic_reserve

    @property
    def excess_metabolism(self) -> float:
        return 4.0 * self.severity * self._anoxic_reserve

    @property
    def extra_heat_w_per_kg(self) -> float:
        """Anaerobic glycolysis and SR calcium-cycling heat beyond aerobic metabolism."""
        return 6.5 * (self.severity ** 2) * self._anoxic_reserve

    @property
    def chest_wall_stiffness(self) -> float:
        """Chest-wall elastance multiplier from generalized skeletal muscle contracture."""
        return 1.0 + 0.90 * self.severity

    @property
    def respiratory_excursion_fraction(self) -> float:
        """Remaining spontaneous tidal excursion against generalized muscle rigidity."""
        return max(0.35, 1.0 - 0.62 * self.severity)

    @property
    def heart_rate_increase(self) -> float:
        return 55.0 * self.severity * self._anoxic_reserve

    @property
    def rigidity(self) -> bool:
        # Sarcoplasmic calcium release persists despite neuromuscular block.
        return self.severity > 0.15
