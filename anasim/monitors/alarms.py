import math

from anasim.patient.domain import bounded_number

THRESHOLDS = {
    "BIS_min": 20, "BIS_max": 70,
    "MAP_min": 60, "MAP_max": 110,
    "HR_min": 45, "HR_max": 120,
    "ST_max": 0.10,  # mV ST depression (1.0 mm at 10 mm/mV; Sandau 2017)
    "SpO2_min": 90, "SpO2_max": 100,
    "EtCO2_min": 30, "EtCO2_max": 45,
    "RR_min": 5,
    "Temp_min": 35.5, "Temp_max": 38.0,
    # Ventilator and gas monitor: cmH2O, L/min, and %.
    "Ppeak_max": 40,
    "MV_min": 2.0,
    "VTe_min": 90,  # % of the set VT in volume-targeted modes
    "FiO2_min": 25,
    "Apnea_max": 20,  # Seconds without a detected breath
}

# Extreme alarms follow the adjustable low limit by a fixed offset down to 40 (20 /min and
# 40 /min on Philips IntelliVue HR; 50 mmHg MAP at default limits, calibrated near the
# <50-55 mmHg acute organ-risk range reviewed in Wesselink 2018).
EXTREME_LOW_OFFSETS = {"HR": 20.0, "MAP": 10.0}
EXTREME_LOW_FLOOR = 40.0


def extreme_low_limit(name: str, low_limit: float) -> float:
    """Return the high-priority limit below a low HR (/min) or MAP (mmHg) limit."""
    return min(low_limit, max(low_limit - EXTREME_LOW_OFFSETS[name], EXTREME_LOW_FLOOR))


# Bounds for limits adjusted on the monitor.
LIMIT_RANGES = {
    "BIS_min": (0.0, 100.0), "BIS_max": (0.0, 100.0),
    "MAP_min": (20.0, 200.0), "MAP_max": (30.0, 250.0),
    "HR_min": (15.0, 250.0), "HR_max": (20.0, 300.0),
    "ST_max": (0.05, 0.50),
    "SpO2_min": (50.0, 99.0), "SpO2_max": (51.0, 100.0),
    "EtCO2_min": (5.0, 95.0), "EtCO2_max": (10.0, 150.0),
    "RR_min": (0.0, 60.0),
    "Temp_min": (30.0, 41.0), "Temp_max": (31.0, 43.0),
    "Ppeak_max": (10.0, 80.0),
    "MV_min": (0.0, 20.0),
    "VTe_min": (10.0, 100.0),
    "FiO2_min": (18.0, 100.0),
    "Apnea_max": (10.0, 60.0),
}

# Seconds a limit must stay violated before the alarm sounds. The MV delay
# covers the first breath after the ventilator starts; the VTe delay spans
# a few breaths.
DEFAULT_DELAYS = {
    "BIS": 0,
    "MAP": 0,
    "HR": 0,
    "ST": 60,  # Sustained > 1.0 mm ST depression for >= 60 s (Sandau 2017: 1-2 mm for >= 1 min)
    "SpO2": 5,
    "EtCO2": 0,
    "RR": 15,
    "Temp": 0,
    "Ppeak": 0,
    "MV": 15,
    "VTe": 10,
    "FiO2": 0,
    "Apnea": 0,
}


_KEY_CACHE: dict[str, tuple[str, str, tuple[str, str], tuple[str, str]]] = {
    name: (f"{name}_min", f"{name}_max", (name, "low"), (name, "high"))
    for name in DEFAULT_DELAYS
}


_INF = math.inf


class _TrackedDict(dict):
    """Dict subclass that bumps an integer version on any in-place mutation."""

    __slots__ = ("_version",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._version = 0

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._version += 1

    def __delitem__(self, key):
        super().__delitem__(key)
        self._version += 1

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        self._version += 1

    def pop(self, *args):
        res = super().pop(*args)
        self._version += 1
        return res

    def popitem(self):
        res = super().popitem()
        self._version += 1
        return res

    def clear(self):
        super().clear()
        self._version += 1

    def setdefault(self, key, default=None):
        if key not in self:
            self._version += 1
        return super().setdefault(key, default)

    def __ior__(self, other):  # type: ignore[misc]
        super().__ior__(other)
        self._version += 1
        return self


class AlarmSystem:
    """Threshold alarms that sound once a limit violation persists for its delay."""

    def __init__(self, delays: dict | None = None, thresholds: dict | None = None):
        self.delays: dict[str, float] = _TrackedDict(delays if delays is not None else DEFAULT_DELAYS)
        self.thresholds: dict[str, float] = _TrackedDict({**THRESHOLDS, **(thresholds or {})})
        self._violation_s: dict[tuple[str, str], float] = {}
        self._rules_delays_obj: dict[str, float] | None = None
        self._rules_delays_ver: int = -1
        self._rules_thresholds_obj: dict[str, float] | None = None
        self._rules_thresholds_ver: int = -1
        self._rules_delays_snapshot: dict[str, float] | None = None
        self._rules_thresholds_snapshot: dict[str, float] | None = None
        self._rules: list[
            tuple[str, float, float | None, float | None, tuple[str, str], tuple[str, str]]
        ] = []

    def set_limits(self, limits: dict) -> dict:
        """Validate and apply adjusted alarm limits; return the full threshold table."""
        if not isinstance(limits, dict) or not limits:
            raise ValueError("Alarm limits must be a non-empty dict")
        updated = dict(self.thresholds)
        for key, raw in limits.items():
            bounds = LIMIT_RANGES.get(key)
            if bounds is None:
                raise ValueError(f"Unknown alarm limit: {key!r}")
            updated[key] = bounded_number(key, raw, bounds[0], bounds[1])
        for name in {key.rsplit("_", 1)[0] for key in limits}:
            low, high = updated.get(f"{name}_min"), updated.get(f"{name}_max")
            if low is not None and high is not None and low >= high:
                raise ValueError(f"The {name} low limit must be below the high limit")
        self.thresholds = _TrackedDict(updated)
        return dict(updated)

    def update(self, values: dict, dt: float) -> dict:
        """Update with values held for dt seconds, e.g. {'HR': 60, 'MAP': 80}; return active alarms."""
        step_dt = float(dt) if (isinstance(dt, (int, float)) and not isinstance(dt, bool) and -_INF < dt < _INF and dt >= 0.0) else 0.0
        alarms = {}
        thresholds = self.thresholds
        violations = self._violation_s
        delays = self.delays
        if (
            delays is self._rules_delays_obj
            and type(delays) is _TrackedDict
            and delays._version == self._rules_delays_ver
            and thresholds is self._rules_thresholds_obj
            and type(thresholds) is _TrackedDict
            and thresholds._version == self._rules_thresholds_ver
        ):
            pass
        elif (
            type(delays) is _TrackedDict
            or type(thresholds) is _TrackedDict
            or delays != self._rules_delays_snapshot
            or thresholds != self._rules_thresholds_snapshot
        ):
            rules = []
            for name, delay_s in delays.items():
                keys = _KEY_CACHE.get(name)
                if keys is None:
                    keys = (f"{name}_min", f"{name}_max", (name, "low"), (name, "high"))
                    _KEY_CACHE[name] = keys
                rules.append((
                    name,
                    delay_s,
                    thresholds.get(keys[0]),
                    thresholds.get(keys[1]),
                    keys[2],
                    keys[3],
                ))
            self._rules = rules
            self._rules_delays_obj = delays
            self._rules_delays_ver = delays._version if type(delays) is _TrackedDict else -1
            self._rules_thresholds_obj = thresholds
            self._rules_thresholds_ver = thresholds._version if type(thresholds) is _TrackedDict else -1
            if type(delays) is not _TrackedDict:
                self._rules_delays_snapshot = dict(delays)
            if type(thresholds) is not _TrackedDict:
                self._rules_thresholds_snapshot = dict(thresholds)
        for name, delay_s, limit_low, limit_high, low_key, high_key in self._rules:
            value = values.get(name)
            if value is None or not (-_INF < value < _INF):
                if step_dt > 0.0 and violations:
                    violations.pop(low_key, None)
                    violations.pop(high_key, None)
                continue
            if limit_low is not None and value < limit_low:
                low_elapsed = violations.get(low_key, 0.0) + step_dt
                if step_dt > 0.0:
                    violations[low_key] = low_elapsed
                low_active = low_elapsed >= delay_s - 1e-9
            else:
                if step_dt > 0.0 and violations and low_key in violations:
                    del violations[low_key]
                low_active = False
            if limit_high is not None and value > limit_high:
                high_elapsed = violations.get(high_key, 0.0) + step_dt
                if step_dt > 0.0:
                    violations[high_key] = high_elapsed
                high_active = high_elapsed >= delay_s - 1e-9
            else:
                if step_dt > 0.0 and violations and high_key in violations:
                    del violations[high_key]
                high_active = False
            if low_active or high_active:
                alarms[name] = {"low": low_active, "high": high_active}
        return alarms
