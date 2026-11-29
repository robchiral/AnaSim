"""Infusion rate unit conversion.

Model units: mg/sec for propofol, ketamine, lidocaine, rocuronium, amiodarone,
esmolol, and protamine, mU/sec for vasopressin and insulin, U/sec for heparin,
and ug/sec for the other drugs.
"""

from functools import lru_cache

from anasim.patient.domain import finite_number

_RATE_UNIT_ALIASES: dict[str, str] = {
    "mg/s": "mg/sec",
    "mg/second": "mg/sec",
    "mg/m": "mg/min",
    "mg/minute": "mg/min",
    "mg/h": "mg/hr",
    "mg/hour": "mg/hr",
    "ug/s": "ug/sec",
    "ug/second": "ug/sec",
    "ug/m": "ug/min",
    "ug/minute": "ug/min",
    "ug/h": "ug/hr",
    "ug/hour": "ug/hr",
    "u/s": "u/sec",
    "u/second": "u/sec",
    "u/m": "u/min",
    "u/minute": "u/min",
    "u/h": "u/hr",
    "u/hour": "u/hr",
    "mu/s": "mu/sec",
    "mu/second": "mu/sec",
    "mu/m": "mu/min",
    "mu/minute": "mu/min",
    "mu/h": "mu/hr",
    "mu/hour": "mu/hr",
}

_RATE_CONVERSIONS: dict[tuple[str, str], float] = {
    ("mg/hr", "mg/sec"): 1.0 / 3600.0,
    ("mg/min", "mg/sec"): 1.0 / 60.0,
    ("mg/hr", "ug/sec"): 1000.0 / 3600.0,
    ("mg/min", "ug/sec"): 1000.0 / 60.0,
    ("mg/sec", "ug/sec"): 1000.0,
    ("ug/hr", "ug/sec"): 1.0 / 3600.0,
    ("ug/min", "ug/sec"): 1.0 / 60.0,
    ("ug/hr", "mg/sec"): 1.0 / 3600000.0,
    ("ug/min", "mg/sec"): 1.0 / 60000.0,
    ("u/hr", "mu/sec"): 1000.0 / 3600.0,
    ("u/min", "mu/sec"): 1000.0 / 60.0,
    ("u/sec", "mu/sec"): 1000.0,
    ("u/hr", "u/sec"): 1.0 / 3600.0,
    ("u/min", "u/sec"): 1.0 / 60.0,
    ("mu/hr", "mu/sec"): 1.0 / 3600.0,
    ("mu/min", "mu/sec"): 1.0 / 60.0,
}


_RATE_TO_CANONICAL: dict[str, tuple[str, float]] = {
    "mg/sec": ("mass", 1000.0),
    "mg/min": ("mass", 1000.0 / 60.0),
    "mg/hr": ("mass", 1000.0 / 3600.0),
    "ug/sec": ("mass", 1.0),
    "ug/min": ("mass", 1.0 / 60.0),
    "ug/hr": ("mass", 1.0 / 3600.0),
    "u/sec": ("units", 1000.0),
    "u/min": ("units", 1000.0 / 60.0),
    "u/hr": ("units", 1000.0 / 3600.0),
    "mu/sec": ("units", 1.0),
    "mu/min": ("units", 1.0 / 60.0),
    "mu/hr": ("units", 1.0 / 3600.0),
}


@lru_cache(maxsize=64)
def _normalize_rate_unit_cached(unit: str) -> str:
    if not unit:
        return ""
    u = unit.strip().lower()
    u = u.replace("µ", "u").replace("μ", "u")
    u = u.replace("mcg", "ug")
    u = u.replace("per", "/")
    u = u.replace(" ", "")
    if "/kg/" in u:
        base = u.replace("/kg/", "/")
        norm_base = _RATE_UNIT_ALIASES.get(base, base)
        if "/" in norm_base:
            num, den = norm_base.split("/", 1)
            return f"{num}/kg/{den}"
    return _RATE_UNIT_ALIASES.get(u, u)


def normalize_rate_unit(unit: str) -> str:
    """Normalize a rate unit string, e.g. "mcg/min" to "ug/min"."""
    if not isinstance(unit, str):
        raise ValueError("Rate unit must be a string")
    return _normalize_rate_unit_cached(unit)


def _is_known_rate_unit(unit: str) -> bool:
    base = unit.replace("/kg/", "/") if "/kg/" in unit else unit
    return base in _RATE_TO_CANONICAL


def convert_rate(
    value: float, from_unit: str, to_unit: str, *, weight_kg: float | None = None,
) -> float:
    """Convert rate units using patient weight for per-kg rates."""
    val = finite_number("value", value)
    from_norm = normalize_rate_unit(from_unit)
    to_norm = normalize_rate_unit(to_unit)
    if not _is_known_rate_unit(from_norm) or not _is_known_rate_unit(to_norm):
        raise ValueError(f"Unsupported rate conversion: '{from_unit}' -> '{to_unit}'")
    if weight_kg is not None:
        weight = finite_number("weight_kg", weight_kg)
        if weight <= 0.0:
            raise ValueError("Weight-based rate conversion requires a positive finite weight_kg")
    else:
        weight = None
    if from_norm == to_norm:
        return val
    if "/kg/" in from_norm or "/kg/" in to_norm:
        if weight is None:
            raise ValueError("Weight-based rate conversion requires a positive finite weight_kg")
        if "/kg/" in from_norm:
            val *= weight
            from_norm = from_norm.replace("/kg/", "/")
        if "/kg/" in to_norm:
            val /= weight
            to_norm = to_norm.replace("/kg/", "/")
        if from_norm == to_norm:
            return val
    key = (from_norm, to_norm)
    if key in _RATE_CONVERSIONS:
        return val * _RATE_CONVERSIONS[key]
    reverse = (to_norm, from_norm)
    if reverse in _RATE_CONVERSIONS:
        return val / _RATE_CONVERSIONS[reverse]
    src = _RATE_TO_CANONICAL.get(from_norm)
    dst = _RATE_TO_CANONICAL.get(to_norm)
    if src is not None and dst is not None and src[0] == dst[0]:
        return val * (src[1] / dst[1])
    raise ValueError(f"Unsupported rate conversion: {from_unit} -> {to_unit}")
