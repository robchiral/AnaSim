"""Compare fixed AnaSim sevoflurane uptake model with VitalDB.

Replays recorded inspired sevoflurane and ventilation tracks across VitalDB
patients inside AnaSim's supported domain, passing available preop hemoglobin,
creatinine clearance, and type 2 diabetes status into ``Patient``. No parameters, offsets, or time
shifts are fitted. Only deidentified case summaries are saved in Git.
"""

from __future__ import annotations

import argparse
import csv
import functools
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anasim.patient.volatile_pk import VolatilePK  # noqa: E402
from anasim.physiology.respiration import RespiratoryModel  # noqa: E402
from validation.stats import write_json_atomic  # noqa: E402
from validation.vitaldb import vitaldb_data  # noqa: E402
from validation.vitaldb.vitaldb_data import (  # noqa: E402
    CACHE,
    DEFAULT_WORKERS,
    SOURCE,
    Excluded,
    covered,
    domain_cases,
    has_plausible_creatinine,
    held,
    is_legacy_core,
    numeric_track,
    optional_float,
    patient_from_case,
    time_grid,
)
from validation.vitaldb.vitaldb_replay import (  # noqa: E402
    PHASE_MIN_SECONDS,
    SAMPLE_SECONDS,
    has_desflurane,
)
from validation.vitaldb.vitaldb_replay import mean_ci as _replay_mean_ci  # noqa: E402

SEVO_TRACKS = [
    "Primus/INSP_SEVO", "Primus/EXP_SEVO", "Primus/TV",
    "Primus/RR_CO2", "Primus/ETCO2", "Primus/FIN2O",
]

__all__ = [
    "SEVO_TRACKS",
    "Excluded",
    "covered",
    "evaluate_sevo",
    "held",
    "numeric_track",
    "patient_for",
    "replay_sevo",
    "time_grid",
]


def patient_for(case: dict[str, Any]):
    return patient_from_case(case)


def replay_sevo(
    patient,
    grid: np.ndarray,
    inspired: np.ndarray,
    tidal_volume: np.ndarray,
    rr: np.ndarray,
    cardiac_output: float,
    *,
    resp: RespiratoryModel | None = None,
    va: np.ndarray | None = None,
    alv_ds: float | None = None,
) -> np.ndarray:
    """Use production uptake parameters, patient FRC, and ETT/PBW-based plus PPV alveolar dead space."""
    if resp is None:
        resp = RespiratoryModel(patient)
        resp.set_airway_mode("ETT")
    pk = VolatilePK(
        patient,
        "Sevoflurane",
        lambda_b_g=0.686,
        lambda_t_b_vrg=1.70,
        mac_40=1.80,
        lambda_t_b_mus=3.13,
        lambda_t_b_fat=47.5,
        hepatic_clearance_l_min=0.055,
    )
    pk.frc = resp.gas_volume_l
    if alv_ds is None:
        alv_ds = 1.0 - (1.0 - resp.copd_alveolar_deadspace) * (1.0 - resp.ppv_alveolar_deadspace)
    if va is None:
        dead_space = 1000.0 * resp.vd_deadspace  # mL.
        va = rr * np.maximum(0.0, tidal_volume - dead_space) / 1000.0 * (1.0 - alv_ds)
    predicted = np.zeros(len(grid))
    for i, dt in enumerate(np.diff(grid), start=1):
        pk.step(float(dt), float(inspired[i - 1] / 100.0), float(va[i - 1]), cardiac_output, alveolar_deadspace=alv_ds)
        predicted[i] = 100.0 * pk.state.p_et
    return predicted


def phase_metrics(time, observed, predicted, baseline, valid, intervals):
    out = {}
    for phase, (start, end) in {"all": (time[0], time[-1] + SAMPLE_SECONDS), **intervals}.items():
        mask = valid & (time >= start) & (time < end)
        if mask.sum() * SAMPLE_SECONDS < PHASE_MIN_SECONDS:
            continue
        difference = predicted[mask] - observed[mask]
        out[phase] = dict(
            n=int(mask.sum()),
            minutes=float(mask.sum() * SAMPLE_SECONDS / 60.0),
            bias=float(np.mean(difference)),
            mae=float(np.mean(np.abs(difference))),
            rmse=float(np.sqrt(np.mean(difference**2))),
            baseline_mae=float(np.mean(np.abs(baseline[mask] - observed[mask]))),
        )
    if "all" not in out or out["all"]["minutes"] < 10.0:
        raise Excluded("less than ten minutes of usable endpoint measurements")
    return out


def evaluate_sevo(case: dict[str, Any], tracks: dict[str, str], dt: float) -> dict[str, Any]:
    load = functools.cache(numeric_track)
    series = {"Primus/INSP_SEVO": load(tracks["Primus/INSP_SEVO"])}
    fi = series["Primus/INSP_SEVO"]
    if fi[1][0] > 0.1 or np.max(fi[1]) < 1:
        raise Excluded("sevoflurane exposure already present or insufficient exposure")
    if np.any((fi[1] < 0) | (fi[1] > 8)):
        raise Excluded("inspired sevoflurane outside zero to eight percent")
    for name in SEVO_TRACKS[1:]:
        series[name] = load(tracks[name])
    if series["Primus/EXP_SEVO"][1][0] > 0.1:
        raise Excluded("expired sevoflurane already present at recording start")
    if np.max(series["Primus/FIN2O"][1]) > 1:
        raise Excluded("recorded nitrous oxide exposure")
    start = max(s[0][0] for s in series.values())
    end = min(s[0][-1] for s in series.values())
    if has_desflurane(tracks, start, end, track_loader=load):
        raise Excluded("recorded desflurane exposure")
    exposed = np.flatnonzero((fi[1] >= 0.5) & (fi[0] >= start) & (fi[0] <= end))
    if len(exposed) < 2:
        raise Excluded("insufficient sevoflurane exposure in common interval")
    onset, stop = float(fi[0][exposed[0]]), float(fi[0][exposed[-1]])
    if onset - start < 30 or stop - onset < 900:
        raise Excluded("short zero-agent baseline or exposure interval")
    if np.any(fi[1][fi[0] < start] > 0.1):
        raise Excluded("ventilation recording began after sevoflurane exposure")
    for name in ("Primus/INSP_SEVO", "Primus/TV", "Primus/RR_CO2", "Primus/FIN2O"):
        covered(series[name], start, end, 30.0)
    grid = time_grid(start, end, dt)
    inputs = [held(series[name], grid, 30.0) for name in ("Primus/INSP_SEVO", "Primus/TV", "Primus/RR_CO2")]
    if not all(np.all(np.isfinite(v)) for v in inputs):
        raise Excluded("incomplete input history")
    inspired, vt, rr = inputs
    if np.any((vt < 0) | (vt > 1500) | (rr < 0) | (rr > 50)):
        raise Excluded("ventilation inputs outside comparison range")
    sample = np.arange(onset, end, SAMPLE_SECONDS)
    observed = held(series["Primus/EXP_SEVO"], sample, 15.0)
    co2 = held(series["Primus/ETCO2"], sample, 15.0)
    measured_vt = held(series["Primus/TV"], sample, 15.0)
    measured_rr = held(series["Primus/RR_CO2"], sample, 15.0)
    valid = (
        np.isfinite(observed) & (observed >= 0) & (observed <= 8)
        & (co2 >= 15) & (co2 <= 60) & (measured_vt >= 200) & (measured_rr >= 5)
    )
    intervals = dict(washin=(onset, onset + 600), maintenance=(onset + 600, stop), washout=(stop, end))
    baseline = held(fi, sample, 15.0)
    valid &= np.isfinite(baseline)
    patient = patient_for(case)
    resp = RespiratoryModel(patient)
    resp.set_airway_mode("ETT")
    dead_space = 1000.0 * resp.vd_deadspace  # mL.
    alv_ds = 1.0 - (1.0 - resp.copd_alveolar_deadspace) * (1.0 - resp.ppv_alveolar_deadspace)
    va = rr * np.maximum(0.0, vt - dead_space) / 1000.0 * (1.0 - alv_ds)
    co_bsa = max(2.5, 2.6 * patient.bsa)
    predicted = np.interp(
        sample,
        grid,
        replay_sevo(patient, grid, inspired, vt, rr, co_bsa, resp=resp, va=va, alv_ds=alv_ds),
    )
    metrics = phase_metrics(sample, observed, predicted, baseline, valid, intervals)
    return dict(
        metrics=metrics,
        valid_fraction=float(np.mean(valid)),
        replay_start=float(start),
        replay_end=float(end),
        onset=onset,
        stop=stop,
    )


def evaluate(candidate, dt: float) -> dict[str, Any]:
    case, tracks = candidate
    try:
        result = evaluate_sevo(case, tracks, dt)
    except Excluded as error:
        return dict(caseid=int(case["caseid"]), subjectid=int(case["subjectid"]), exclusion=str(error))
    weight, height = float(case["weight"]), float(case["height"])
    result.update(
        caseid=int(case["caseid"]),
        subjectid=int(case["subjectid"]),
        age=float(case["age"]),
        weight=weight,
        height=height,
        bmi=round(weight / (height / 100.0) ** 2, 2),
        sex=case["sex"],
        legacy_core=is_legacy_core(case),
        has_preop_hb=optional_float(case, "preop_hb") is not None,
        has_preop_cr=has_plausible_creatinine(case),
        tracks={name: tracks[name] for name in SEVO_TRACKS},
    )
    return result


def _worker_init(cache: Path) -> None:
    vitaldb_data.CACHE = cache


def _evaluate_task(args: tuple[tuple[dict[str, Any], dict[str, str]], float]) -> dict[str, Any]:
    candidate, dt = args
    return evaluate(candidate, dt)


def cohort(requested: int, seed: int, workers: int, dt: float) -> dict[str, Any]:
    candidates = domain_cases(SEVO_TRACKS, open_supine_only=False)
    initial = len(candidates)
    random.Random(seed).shuffle(candidates)
    selected: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    target = str(requested) if requested else "all"

    def _consume(results: list[dict[str, Any]]) -> None:
        for result in results:
            if requested and len(selected) >= requested:
                break
            if "exclusion" in result:
                exclusions.append(result)
            else:
                selected.append(result)

    pool_ctx = (
        ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(vitaldb_data.CACHE,))
        if workers > 1
        else nullcontext(None)
    )
    with pool_ctx as pool:
        if not requested and pool is not None:
            tasks = [(candidate, dt) for candidate in candidates]
            chunksize = max(1, min(4, len(tasks) // (workers * 2) or 1))
            report_every = max(workers * 4, 64)
            for idx, result in enumerate(pool.map(_evaluate_task, tasks, chunksize=chunksize), 1):
                if "exclusion" in result:
                    exclusions.append(result)
                else:
                    selected.append(result)
                if idx % report_every == 0 or idx == len(tasks):
                    print(f"sevo: retained {len(selected)}/{target}; screened {idx}", flush=True)
        else:
            batch_size = 32 if pool is None else max(workers * 2, 16)
            for offset in range(0, len(candidates), batch_size):
                if requested and len(selected) >= requested:
                    break
                batch = candidates[offset:offset + batch_size]
                if pool is None:
                    results = [evaluate(candidate, dt) for candidate in batch]
                else:
                    results = list(pool.map(_evaluate_task, [(c, dt) for c in batch], chunksize=1))
                _consume(results)
                print(
                    f"sevo: retained {len(selected)}/{target}; screened {len(selected) + len(exclusions)}",
                    flush=True,
                )
    return dict(
        requested=requested,
        track_eligible=initial,
        metadata_eligible=len(candidates),
        rows=selected,
        exclusions=exclusions,
    )


def mean_ci(values, rng) -> str:
    return _replay_mean_ci(values, rng, n_boot=2000, digits=2, include_n=False)


def _subgroup_table(rows: list[dict[str, Any]], rng, *, unit: str = "") -> list[str]:
    groups = [
        ("Legacy core (open supine, age ≤ 70, weight ≤ 100 kg, BMI ≤ 32)", [r for r in rows if r.get("legacy_core")]),
        ("Age under 45", [r for r in rows if r["age"] < 45]),
        ("Age 45-59", [r for r in rows if 45 <= r["age"] < 60]),
        ("Age 60-69", [r for r in rows if 60 <= r["age"] < 70]),
        ("Age 70 and over", [r for r in rows if r["age"] >= 70]),
        ("BMI under 30", [r for r in rows if r["bmi"] < 30.0]),
        ("BMI 30 and over", [r for r in rows if r["bmi"] >= 30.0]),
    ]
    u = f"{unit}, " if unit else ""
    lines = [
        "",
        f"| Subgroup (all phases) | Patients | Bias ({u}95% CI) | MAE ({u}95% CI) | RMSE ({u}95% CI) |",
        "|---|---:|---|---|---|",
    ]
    added = 0
    for label, group in groups:
        if len(group) < 5:
            continue
        added += 1
        metrics = [r["metrics"]["all"] for r in group]
        lines.append(
            f"| {label} | {len(group)} | {mean_ci([m['bias'] for m in metrics], rng)} "
            f"| {mean_ci([m['mae'] for m in metrics], rng)} | {mean_ci([m['rmse'] for m in metrics], rng)} |"
        )
    return lines if added else []


def report(data: dict[str, Any], settings: dict[str, Any], seed: int) -> str:
    lines = [
        "# VitalDB sevoflurane uptake comparison",
        "",
        f"Generated {settings['generated']}. Unfitted isolated replays at {settings['dt']:g}-s steps sampled every {SAMPLE_SECONDS:g} s, requiring at least 10 usable minutes per case with seed {seed}. Errors are predicted minus measured with 2,000-resample patient bootstrap 95% CIs.",
    ]
    rng = np.random.default_rng(seed)
    group = data.get("sevo")
    if group:
        rows = group["rows"]
        lines += [
            "",
            "## Sevoflurane uptake",
            "",
            "Recorded inspired sevoflurane, tidal volume, and respiratory rate drive `VolatilePK` with ETT-adjusted "
            "anatomic dead space, age-dependent PPV alveolar dead space, BSA-scaled cardiac output (`max(2.5, 2.6 * BSA)` L/min), "
            "and fixed patient FRC. The comparator sets end-tidal concentration equal to recorded inspired concentration.",
            "",
        ]
        target = f"of {group['requested']} requested" if group["requested"] else "(all eligible)"
        lines += [
            f"Cases with the required tracks: {group['track_eligible']}. After metadata rules: {group['metadata_eligible']}.",
            f"Screened: {len(rows) + len(group['exclusions'])}. Retained: {len(rows)} {target}.",
            "",
        ]
        if rows:
            lines += [
                "| Phase | Patients | Usable minutes | Bias (vol%, 95% CI) | MAE (vol%, 95% CI) | RMSE (vol%, 95% CI) | Comparator MAE (vol%, 95% CI) |",
                "|---|---:|---:|---|---|---|---|",
            ]
            for phase in ("all", "washin", "maintenance", "washout"):
                phase_rows = [r["metrics"][phase] for r in rows if phase in r["metrics"]]
                if not phase_rows:
                    continue
                minutes = sum(m["minutes"] for m in phase_rows)
                lines.append(
                    f"| {phase} | {len(phase_rows)} | {minutes:.1f} "
                    f"| {mean_ci([m['bias'] for m in phase_rows], rng)} "
                    f"| {mean_ci([m['mae'] for m in phase_rows], rng)} "
                    f"| {mean_ci([m['rmse'] for m in phase_rows], rng)} "
                    f"| {mean_ci([m['baseline_mae'] for m in phase_rows], rng)} |"
                )
            diff = [r["metrics"]["all"]["mae"] - r["metrics"]["all"]["baseline_mae"] for r in rows]
            better = sum(d < 0 for d in diff)
            cov = np.percentile([100.0 * r["valid_fraction"] for r in rows], [25, 50, 75])
            lines += [
                "",
                f"Paired all-phase MAE difference, AnaSim minus comparator: {mean_ci(diff, rng)}.",
                f"AnaSim has lower MAE in {better} of {len(rows)} patients.",
                f"Usable endpoint coverage: median {cov[1]:.1f}% (IQR {cov[0]:.1f}% to {cov[2]:.1f}%) of the replay sampling interval.",
            ]
            lines += _subgroup_table(rows, rng, unit="vol%")
        if group["exclusions"]:
            counts = sorted(Counter(r["exclusion"] for r in group["exclusions"]).items())
            lines += ["", "Exclusions: " + "; ".join(f"{reason}: {count}" for reason, count in counts) + "."]
        if group["requested"] and len(rows) < group["requested"]:
            lines += ["", "The requested sample was not reached, so the table reports all eligible patients found."]

    lines += [
        "",
        "Per-patient outputs: `vitaldb_anesthetics.json`, `vitaldb_anesthetics_cases.csv`. "
        f"Source: [VitalDB]({SOURCE}), Lee et al., *Scientific Data* 2022, CC BY 4.0.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sevo-cases", type=int, default=0, help="Max sevoflurane patients (0 = all eligible)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.sevo_cases < 0 or args.workers < 1 or not 0 < args.dt <= 1:
        parser.error("request non-negative case limits, positive workers, and a replay step in (0, 1] seconds")
    vitaldb_data.CACHE = args.cache
    args.cache.mkdir(parents=True, exist_ok=True)
    data = {"sevo": cohort(args.sevo_cases, args.seed, args.workers, args.dt)}
    settings = dict(generated=datetime.now(UTC).date().isoformat(), dt=args.dt, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "vitaldb_anesthetics.md").write_text(report(data, settings, args.seed))
    write_json_atomic(args.output / "vitaldb_anesthetics.json", dict(settings=settings, **data))
    with (args.output / "vitaldb_anesthetics_cases.csv").open("w", newline="") as handle:
        fields = ["cohort", "caseid", "subjectid", "phase", "n", "minutes", "bias", "mae", "rmse", "baseline_mae"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for kind, group in data.items():
            for row in group["rows"]:
                for phase, metrics in row["metrics"].items():
                    writer.writerow(dict(cohort=kind, caseid=row["caseid"], subjectid=row["subjectid"], phase=phase, **metrics))
    print(f"Report: {args.output / 'vitaldb_anesthetics.md'}", flush=True)


if __name__ == "__main__":
    main()
