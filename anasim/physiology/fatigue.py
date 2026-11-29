"""Inspiratory muscle fatigue from sustained pressure generation.

Mean muscle pressure as a fraction of maximum approximates the diaphragm
tension-time index. Loads up to about 0.15 are sustainable, and endurance falls
steeply above that (Bellemare and Grassino 1982). High-frequency fatigue
(Aubier 1981) and repeat endurance time (Rohrbach 2003) recover within minutes,
whereas low-frequency contractile depression recovers more slowly and persists
up to 24 hours after heavy loading (Laghi 1995; Travaline 1997). Baseline
unfatigued capacity scales with age, sex, and HFrEF (García-Río 2007; Evans and
Whitelaw 2009; Lista-Paz 2023; Hughes 1999), while the course of fatigue during
loading and the oxygen scaling are calibrations.
"""

import math

from anasim.core.utils import clamp01


class RespiratoryFatigue:
    MAX_PRESSURE = 100.0  # cmH2O, reference unfatigued inspiratory capacity (40-yr male, FRC)
    SUSTAINABLE_LOAD = 0.15
    LOAD_TAU_S = 15.0
    LOSS_TIME_S = 960.0
    EXCESS_EXPONENT = 1.35
    FAST_RECOVERY_S = 300.0
    SLOW_RECOVERY_S = 18.0 * 3600.0
    PERSISTENT_SHARE = 0.35

    def __init__(self, max_pressure: float = MAX_PRESSURE):
        self.max_pressure = max(1.0, float(max_pressure))
        self.fast_fatigue = 0.0
        self.slow_fatigue = 0.0
        self.load = 0.0
        self.muscle_strength = 1.0  # Available motor units after neuromuscular block
        self.oxygen_fraction = 1.0

    @property
    def fatigue(self) -> float:
        persistent = self.PERSISTENT_SHARE * self.slow_fatigue
        return 1.0 - (1.0 - self.fast_fatigue) * (1.0 - persistent)

    @property
    def available_pressure(self) -> float:
        return self.max_pressure * self.muscle_strength * (1.0 - self.fatigue)

    def step(self, dt: float, pressure_area: float, *, load_scale: float = 1.0) -> None:
        """Integrate actual positive muscle pressure, including isometric effort."""
        if dt <= 0.0:  # Mechanics also advances zero-duration boundary events.
            return
        if (
            pressure_area <= 0.0
            and self.load == 0.0
            and self.fast_fatigue == 0.0
            and self.slow_fatigue == 0.0
        ):
            return
        reference = self.max_pressure * self.muscle_strength
        load = (
            max(0.0, pressure_area) * max(1.0, load_scale) / (dt * reference)
            if reference > 0.0
            else 0.0
        )
        self.load += (load - self.load) * -math.expm1(-dt / self.LOAD_TAU_S)
        oxygen = clamp01(self.oxygen_fraction)
        sustainable = self.SUSTAINABLE_LOAD * oxygen
        excess = max(0.0, self.load - sustainable) / self.SUSTAINABLE_LOAD
        loss = excess ** self.EXCESS_EXPONENT / self.LOSS_TIME_S if excess > 0.0 else 0.0
        rest = clamp01(1.0 - self.load / self.SUSTAINABLE_LOAD)
        self.fast_fatigue = self._advance(self.fast_fatigue, dt, loss, oxygen * rest / self.FAST_RECOVERY_S)
        self.slow_fatigue = self._advance(self.slow_fatigue, dt, loss, oxygen * rest / self.SLOW_RECOVERY_S)

    @staticmethod
    def _advance(fatigue: float, dt: float, loss: float, recovery: float) -> float:
        rate = loss + recovery
        if rate > 0.0:
            target = loss / rate
            if target != fatigue:
                return fatigue + (target - fatigue) * -math.expm1(-dt * rate)
        return fatigue
