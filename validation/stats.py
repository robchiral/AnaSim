"""Shared statistical, formatting, domain-check, and result-export helpers for validation suites."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from anasim.patient.domain import (
    AGE_RANGE_YEARS,
    BMI_RANGE_KG_M2,
    HEIGHT_RANGE_CM,
    WEIGHT_RANGE_KG,
)


def demographics_in_domain(age: float, weight_kg: float, height_cm: float) -> bool:
    """Check AnaSim adult patient demographic bounds."""
    if not (AGE_RANGE_YEARS[0] <= age <= AGE_RANGE_YEARS[1]):
        return False
    if not (WEIGHT_RANGE_KG[0] <= weight_kg <= WEIGHT_RANGE_KG[1]):
        return False
    if not (HEIGHT_RANGE_CM[0] <= height_cm <= HEIGHT_RANGE_CM[1]):
        return False
    bmi = weight_kg / (height_cm / 100.0) ** 2
    return BMI_RANGE_KG_M2[0] <= bmi <= BMI_RANGE_KG_M2[1]


def mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap 95% CI."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (math.nan, math.nan, math.nan)
    mean = float(arr.mean())
    if len(arr) == 1:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (mean, float(lo), float(hi))


def median_iqr(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Median and interquartile range (25th, 75th percentiles)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (math.nan, math.nan, math.nan)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return (float(q50), float(q25), float(q75))


def fmt_mean_ci(triple: tuple[float, float, float], digits: int = 1) -> str:
    m, lo, hi = triple
    if not math.isfinite(m):
        return "-"
    return f"{m:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def fmt_med_iqr(triple: tuple[float, float, float], digits: int = 1, suffix: str = "") -> str:
    m, q25, q75 = triple
    if not math.isfinite(m):
        return "-"
    return f"{m:.{digits}f}{suffix} ({q25:.{digits}f} to {q75:.{digits}f})"


def sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats with None so emitted JSON is strict RFC 8259."""
    if isinstance(obj, float | np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [sanitize_json(v) for v in obj]
    return obj


def write_results(
    stem: str,
    lines: Iterable[str],
    payload: dict[str, Any],
    *,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write a Markdown report and strict RFC 8259 JSON summary to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{stem}.md"
    json_path = output_dir / f"{stem}.json"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(sanitize_json(payload), indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return md_path, json_path


def utc_date() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")
