"""Supported input domain for the integrated patient model."""

import math
from typing import Any

AGE_RANGE_YEARS = (18.0, 85.0)
WEIGHT_RANGE_KG = (50.0, 200.0)
HEIGHT_RANGE_CM = (150.0, 200.0)
BMI_RANGE_KG_M2 = (18.0, 60.0)
HEMOGLOBIN_RANGE_G_DL = (6.0, 20.0)
HEMATOCRIT_RANGE = (0.18, 0.60)
BASELINE_GLUCOSE_RANGE_MG_DL = (40.0, 400.0)
RENAL_FUNCTION_RANGE = (0.05, 1.0)
CREATININE_CLEARANCE_RANGE_ML_MIN = (4.3, 221.0)  # Kleijn 2011 source cohort.
HEPATIC_FUNCTION_RANGE = (0.5, 1.0)
CORONARY_FLOW_RESERVE_RANGE = (1.0, 5.0)
COPD_SEVERITY_RANGE = (0.0, 1.0)
GESTATIONAL_AGE_RANGE_WEEKS = (4.0, 40.0)  # 0 means no pregnancy


def require_bool(name: str, value: Any) -> bool:
    """Return a strict bool or reject non-boolean values."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def finite_number(name: str, value: Any) -> float:
    """Return a finite float or reject the input with a field-specific error."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def bounded_number(
    name: str,
    value: Any,
    minimum: float,
    maximum: float | None = None,
    *,
    unit: str = "",
) -> float:
    """Return a finite number inside an inclusive supported range."""
    number = finite_number(name, value)
    unit_suffix = f" {unit}" if unit else ""
    if maximum is None:
        if number < minimum:
            raise ValueError(f"{name} must be at least {minimum:g}{unit_suffix}")
    elif not minimum <= number <= maximum:
        raise ValueError(
            f"{name} must be between {minimum:g} and {maximum:g}{unit_suffix}"
        )
    return number


def janmahasatian_ffm(weight: float, height: float, male: bool) -> float:
    """Adult fat-free mass, kg; height is in cm (Janmahasatian formula)."""
    if not (math.isfinite(weight) and math.isfinite(height)) or weight <= 0.0 or height <= 0.0:
        raise ValueError("weight and height must be positive and finite")
    bmi = weight / (height / 100.0) ** 2
    denominator = 6680.0 + 216.0 * bmi if male else 8780.0 + 244.0 * bmi
    return 9270.0 * weight / denominator
