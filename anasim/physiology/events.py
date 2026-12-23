"""Clinical events whose severity develops and resolves over minutes."""

import math
from dataclasses import dataclass

from anasim.core.utils import clamp01


@dataclass(slots=True)
class SeverityRamp:
    """Severity (0-1) that rises while the event is active and falls after it stops.

    Rates are per second.
    """

    onset_rate: float
    decay_rate: float
    active: bool = False
    severity: float = 0.0

    def __post_init__(self) -> None:
        for name in ("onset_rate", "decay_rate"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, float(val))
        if (
            isinstance(self.severity, bool)
            or not math.isfinite(float(self.severity))
            or not (0.0 <= float(self.severity) <= 1.0)
        ):
            raise ValueError("severity must be finite and between 0 and 1")
        self.severity = float(self.severity)
        self.active = bool(self.active)

    def step(self, dt: float, *, circulation: float = 1.0) -> float:
        if not self.active and self.severity == 0.0:
            return 0.0
        if not math.isfinite(dt) or dt <= 0.0:
            return self.severity
        eff_dt = dt * clamp01(circulation)
        if self.active:
            self.severity = min(1.0, self.severity + self.onset_rate * eff_dt)
        else:
            self.severity = max(0.0, self.severity - self.decay_rate * eff_dt)
        return self.severity
