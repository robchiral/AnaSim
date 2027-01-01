"""Shared statistical, formatting, domain-check, and result-export helpers for validation suites."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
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
    rng: np.random.Generator | None = None,
    stat: str = "mean",
) -> tuple[float, float, float]:
    """Point estimate (mean or median) and percentile bootstrap 95% CI."""
    if stat not in ("mean", "median"):
        raise ValueError(f"stat must be 'mean' or 'median', got {stat!r}")
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (math.nan, math.nan, math.nan)
    pt = float(np.mean(arr)) if stat == "mean" else float(np.median(arr))
    if len(arr) == 1:
        return (pt, pt, pt)
    gen = np.random.default_rng(seed) if rng is None else rng
    idx = gen.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.mean(arr[idx], axis=1) if stat == "mean" else np.median(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (pt, float(lo), float(hi))


def simulate_thermal_response(
    patient: Any,
    *,
    t0: float,
    elapsed_since_ind_s: float,
    fluid_ml_hr: float,
    active_warming: bool,
    warmer_target_c: float = 43.0,
    fluid_temp_c: float = 22.0,
    horizons_min: Sequence[int] = (30, 60),
) -> tuple[float, ...]:
    """Advance ThermalModel from induction through t_eq and return temperature deltas at each horizon."""
    from anasim.physiology.thermal import ThermalModel

    sim_patient = copy.copy(patient)
    sim_patient.baseline_temp = t0
    model = ThermalModel(sim_patient)
    warmer_target = float(warmer_target_c) if active_warming else 0.0
    dt = 10.0
    temp = t0
    for _ in range(max(0, round(elapsed_since_ind_s / dt))):
        model.update_depth(temp, prop_ce=0.0, mac=1.0)
        if fluid_ml_hr > 0.0:
            model.add_fluid_heat_j(fluid_ml_hr * dt / 3600.0, fluid_temp_c, temp)
        temp = model.step_temperature(dt, temp, warmer_target, perfusing=True)

    # Re-anchor at recorded equilibrated probe temperature while retaining redistribution state.
    temp = t0
    step_targets = {int(h * 6): idx for idx, h in enumerate(horizons_min)}
    max_step = max(step_targets, default=0)
    deltas = [0.0] * len(horizons_min)
    for step in range(1, max_step + 1):
        model.update_depth(temp, prop_ce=0.0, mac=1.0)
        if fluid_ml_hr > 0.0:
            model.add_fluid_heat_j(fluid_ml_hr * dt / 3600.0, fluid_temp_c, temp)
        temp = model.step_temperature(dt, temp, warmer_target, perfusing=True)
        out_idx = step_targets.get(step)
        if out_idx is not None:
            deltas[out_idx] = float(temp - t0)
    return tuple(deltas)


def median_iqr(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Median and interquartile range (25th, 75th percentiles)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (math.nan, math.nan, math.nan)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return (float(q50), float(q25), float(q75))


def fmt_mean_ci(triple: tuple[float, float, float], digits: int = 1, *, signed: bool = False) -> str:
    m, lo, hi = triple
    if not math.isfinite(m):
        return "-"
    sign = "+" if signed else ""
    return f"{m:{sign}.{digits}f} ({lo:{sign}.{digits}f} to {hi:{sign}.{digits}f})"


def fmt_med_iqr(triple: tuple[float, float, float], digits: int = 1, suffix: str = "") -> str:
    m, q25, q75 = triple
    if not math.isfinite(m):
        return "-"
    return f"{m:.{digits}f}{suffix} ({q25:.{digits}f} to {q75:.{digits}f})"


def sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats with None and normalize NumPy scalars/arrays for strict RFC 8259 JSON."""
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [sanitize_json(v) for v in obj]
    return obj


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2, default: Any = None) -> None:
    """Atomically write strict RFC 8259 JSON using a PID-scoped temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(sanitize_json(payload), indent=indent, default=default, allow_nan=False) + "\n"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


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
    write_json_atomic(json_path, payload, default=str)
    return md_path, json_path


def utc_date() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


_STATS_REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_hpc_scripts_dir(repo_root: Path) -> Path | None:
    """Locate hpc_scripts in either local (repo/hpc/hpc_scripts) or deployed Minerva (../hpc_scripts) layout."""
    local_dir = repo_root / "hpc" / "hpc_scripts"
    if local_dir.is_dir():
        return local_dir
    deployed_dir = repo_root.parent / "hpc_scripts"
    if deployed_dir.is_dir() and (deployed_dir / "verify_phase8_provenance.py").is_file():
        return deployed_dir
    return None


def compute_phase8_execution_fingerprint(repo_root: Path | None = None) -> str:
    """Hash all deployed simulation, validation, literature-replay, manuscript, HPC scripts, and frozen calibration artifacts."""
    root = (_STATS_REPO_ROOT if repo_root is None else Path(repo_root)).resolve()
    entries: dict[str, str] = {}

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _walk_py(sub: str, *, skip_results: bool = False) -> None:
        base = root / sub
        if not base.is_dir():
            return
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d != "__pycache__"
                and not d.startswith(".")
                and not (skip_results and d == "results")
            )
            cur = Path(dirpath)
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                fpath = cur / fname
                if fpath.is_file():
                    entries[fpath.relative_to(root).as_posix()] = _sha(fpath)

    _walk_py("anasim", skip_results=False)
    _walk_py("validation", skip_results=True)

    intub_replays = root / "tests" / "intubation_replays.py"
    if intub_replays.is_file():
        entries["tests/intubation_replays.py"] = _sha(intub_replays)

    ms_scripts = root / "manuscript" / "scripts"
    if ms_scripts.is_dir():
        for fpath in sorted(ms_scripts.glob("*.py")):
            if fpath.is_file():
                entries[fpath.relative_to(root).as_posix()] = _sha(fpath)

    hpc_scripts_dir = _find_hpc_scripts_dir(root)
    if hpc_scripts_dir is not None:
        for pat in ("*.py", "*.sh"):
            for fpath in sorted(hpc_scripts_dir.glob(pat)):
                if fpath.is_file():
                    entries[f"hpc/hpc_scripts/{fpath.name}"] = _sha(fpath)

    cal_dir = root / "validation" / "calibration" / "results"
    for frozen_name in (
        "calibration_reference.json",
        "vitaldb_bp_noise.json",
        "vitaldb_art_sbp_residuals.npz",
    ):
        fpath = cal_dir / frozen_name
        if fpath.is_file():
            entries[f"validation/calibration/results/{frozen_name}"] = _sha(fpath)

    digest = hashlib.sha256()
    for rel in sorted(entries):
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(entries[rel].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()[:20]
