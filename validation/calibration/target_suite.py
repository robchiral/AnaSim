"""Internal hemodynamic calibration target suite.

Evaluates all calibration targets and no-regression guardrails against either existing
result JSONs (default) or freshly run replays (--run), computes combined J_TIVA and
J_sevo composite scores, and optionally records/checks a frozen baseline snapshot.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.calibration.literature_runner import evaluate_anasim_literature  # noqa: E402
from validation.stats import sanitize_json, utc_date  # noqa: E402
from validation.vitaldb.vitaldb_replay import estimate  # noqa: E402
from validation.vitaldb.vitaldb_replay import fit as fit_mixed  # noqa: E402

TIVA_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_tiva.json"
SEVO_JSON = REPO_ROOT / "validation" / "vitaldb" / "results" / "vitaldb_sevo.json"
CMP_VDB_JSON = REPO_ROOT / "validation" / "comparison" / "results" / "compare_vitaldb_tiva.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
INTUB_FIT_DIR = RESULTS_DIR / "vitaldb_fit"
INTUB_CV_JSON = RESULTS_DIR / "vitaldb_intubation_cv.json"
BASELINE_JSON = RESULTS_DIR / "target_suite_baseline.json"

TAU_V = 2.0  # Discrepancy term for VitalDB targets (mmHg or bpm)


def _mean_se(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return (math.nan, math.nan)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, se


def _estimate_mean_se(
    rows: list[dict[str, Any]],
    rule: str = "primary",
    by_period: bool = False,
    *,
    fixed_ses: list[float] | None = None,
) -> list[tuple[float, float]]:
    if fixed_ses is not None:
        stats = np.array([row[rule]["stats"] for row in rows], dtype=float)
        if not by_period:
            stats = stats.sum(axis=1, keepdims=True)
        means, _, _ = fit_mixed(stats)
        return [(float(m), float(se)) for m, se in zip(means, fixed_ses, strict=True)]
    rng = np.random.default_rng(20261024)
    triples, _, _, _ = estimate(rows, rule, by_period, rng)
    out: list[tuple[float, float]] = []
    for m, lo, hi in triples:
        se = max(0.05, (hi - lo) / (2.0 * 1.96))
        out.append((float(m), float(se)))
    return out


def extract_vitaldb_tiva_metrics(
    tiva_data: dict[str, Any], *, fast_se_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = tiva_data["rows"]
    untreated = [r for r in rows if not r["treated"]]

    overall_m, overall_se = _estimate_mean_se(
        rows, fixed_ses=[fast_se_from["overall_map"][1]] if fast_se_from else None,
    )[0]
    untreated_m, untreated_se = _estimate_mean_se(
        untreated, fixed_ses=[fast_se_from["untreated_map"][1]] if fast_se_from else None,
    )[0]
    by_p = _estimate_mean_se(
        rows, by_period=True,
        fixed_ses=[0.5, fast_se_from["period_map"]["from 10 min"][1]] if fast_se_from else None,
    )
    from10_m, from10_se = by_p[1]

    # Stop-rule course window errors (1-2, 2-5, 5-10 min)
    period_errs: dict[str, tuple[float, float]] = {}
    for w_label in ("1-2 min", "2-5 min", "5-10 min"):
        vals = [r["window_err_stopped"][w_label] for r in rows if w_label in r.get("window_err_stopped", {})]
        period_errs[w_label] = _mean_se(vals)
    period_errs["from 10 min"] = (from10_m, from10_se)

    # Subgroups: age and hypertension
    subgroups: dict[str, tuple[float, float]] = {}
    for sg_key, sg_rows in (
        ("normotensive", [r for r in rows if not r["hypertensive"]]),
        ("hypertensive", [r for r in rows if r["hypertensive"]]),
        ("age_lt_45", [r for r in rows if r["age"] < 45]),
        ("age_45_59", [r for r in rows if 45 <= r["age"] < 60]),
        ("age_60_69", [r for r in rows if 60 <= r["age"] < 70]),
        ("age_ge_70", [r for r in rows if r["age"] >= 70]),
    ):
        subgroups[sg_key] = _estimate_mean_se(
            sg_rows, fixed_ses=[fast_se_from["subgroups"][sg_key][1]] if fast_se_from else None,
        )[0]

    # HR 3-10 min untreated + pre-intubation (60 s to intub) HR untreated
    hr_med_m, hr_med_se = _mean_se([r["hr"]["median_error"] for r in untreated if "hr" in r])
    hr_peak_m, hr_peak_se = _mean_se([r["hr"]["peak_error"] for r in untreated if "hr" in r])
    pre_hr_m, pre_hr_se = _mean_se([r["pre_intub_hr_error"] for r in untreated if r.get("pre_intub_hr_error") is not None])

    # Surgery: untreated open supine (n=91) & laparoscopic rise (known miss)
    paired_open = [
        r for r in untreated
        if r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Open, supine"
    ]
    open_map_m, open_map_se = _mean_se([
        r["maintenance"]["map"]["predicted"] - r["maintenance"]["map"]["observed"] for r in paired_open
    ])
    open_rise_err_m, open_rise_err_se = _mean_se([
        (r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"])
        - (r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"])
        for r in paired_open
    ])
    open_rec_rise = float(np.mean([
        r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"] for r in paired_open
    ])) if paired_open else math.nan
    open_mod_rise = float(np.mean([
        r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"] for r in paired_open
    ])) if paired_open else math.nan

    paired_lap = [
        r for r in untreated
        if r.get("maintenance") and r.get("before_incision") and r.get("procedure") == "Laparoscopic or robotic, supine"
    ]
    lap_rec_rise = float(np.mean([
        r["maintenance"]["map"]["observed"] - r["before_incision"]["map"]["observed"] for r in paired_lap
    ])) if paired_lap else math.nan
    lap_mod_rise = float(np.mean([
        r["maintenance"]["map"]["predicted"] - r["before_incision"]["map"]["predicted"] for r in paired_lap
    ])) if paired_lap else math.nan

    # J_TIVA VitalDB component (7 MAP and HR targets)
    j_targets = {
        "period_1_2m": period_errs["1-2 min"],
        "period_2_5m": period_errs["2-5 min"],
        "period_5_10m": period_errs["5-10 min"],
        "period_from_10m": period_errs["from 10 min"],
        "open_supine_maint_map": (open_map_m, open_map_se),
        "open_supine_surg_rise": (open_rise_err_m, open_rise_err_se),
        "hr_3_10m_untreated": (hr_med_m, hr_med_se),
    }
    j_vdb = float(sum((m**2) / (se**2 + TAU_V**2) for m, se in j_targets.values() if math.isfinite(m)))

    return {
        "n_retained": len(rows),
        "overall_map": [overall_m, overall_se],
        "untreated_map": [untreated_m, untreated_se],
        "subgroups": {k: [v[0], v[1]] for k, v in subgroups.items()},
        "period_map": {k: [v[0], v[1]] for k, v in period_errs.items()},
        "hr_3_10m_median": [hr_med_m, hr_med_se],
        "hr_3_10m_peak30s": [hr_peak_m, hr_peak_se],
        "hr_pre_intub": [pre_hr_m, pre_hr_se],
        "open_supine_n": len(paired_open),
        "open_supine_maint_map": [open_map_m, open_map_se],
        "open_supine_surg_rise_err": [open_rise_err_m, open_rise_err_se],
        "open_supine_rise_mod_rec": [open_mod_rise, open_rec_rise],
        "lap_rise_mod_rec": [lap_mod_rise, lap_rec_rise],
        "J_TIVA_vitaldb": j_vdb,
        "J_TIVA_vitaldb_terms": {
            k: round((m**2) / (se**2 + TAU_V**2), 4) for k, (m, se) in j_targets.items() if math.isfinite(m)
        },
    }


def extract_vitaldb_sevo_metrics(
    sevo_data: dict[str, Any], *, fast_se_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = sevo_data["rows"]
    untreated = [r for r in rows if not r["treated"]]

    ind_m, ind_se = _estimate_mean_se(
        rows, fixed_ses=[fast_se_from["induction_map"][1]] if fast_se_from else None,
    )[0]
    untreated_m, untreated_se = _estimate_mean_se(
        untreated, fixed_ses=[fast_se_from["untreated_induction_map"][1]] if fast_se_from else None,
    )[0]

    # Extended untreated surgery cohort (BIS-timed untreated + maintenance_no_bis in exclusions)
    ext_rows: list[dict[str, Any]] = []
    for r in untreated:
        if r.get("maintenance"):
            m_val = r["maintenance"]["map"]
            if isinstance(m_val, dict):
                err = float(m_val["predicted"] - m_val["observed"])
            else:
                err = float(m_val)
            ext_rows.append({"procedure": r["procedure"], "map_err": err})
    for r in sevo_data.get("exclusions", []):
        mnb = r.get("maintenance_no_bis")
        if mnb and mnb.get("maintenance"):
            ext_rows.append({"procedure": mnb["procedure"], "map_err": float(mnb["maintenance"]["map"])})

    ext_all_m, ext_all_se = _mean_se([r["map_err"] for r in ext_rows])
    ext_open_m, ext_open_se = _mean_se([r["map_err"] for r in ext_rows if r["procedure"] == "Open, supine"])
    ext_other_m, ext_other_se = _mean_se([r["map_err"] for r in ext_rows if r["procedure"] == "Other positions"])
    sevo_pre_hr_m, sevo_pre_hr_se = _mean_se([r["pre_intub_hr_error"] for r in untreated if r.get("pre_intub_hr_error") is not None])
    sevo_hr_0_5_m, sevo_hr_0_5_se = _mean_se([r["hr_errors"][0] for r in untreated if r.get("hr_errors") and r["hr_errors"][0] is not None])
    sevo_hr_5_10_m, sevo_hr_5_10_se = _mean_se([r["hr_errors"][1] for r in untreated if r.get("hr_errors") and len(r["hr_errors"]) > 1 and r["hr_errors"][1] is not None])

    j_vdb = float(
        (ind_m**2) / (ind_se**2 + TAU_V**2) + (ext_all_m**2) / (ext_all_se**2 + TAU_V**2)
    )
    return {
        "n_retained": len(rows),
        "induction_map": [ind_m, ind_se],
        "untreated_induction_map": [untreated_m, untreated_se],
        "ext_maint_n": len(ext_rows),
        "ext_maint_all_map": [ext_all_m, ext_all_se],
        "ext_maint_open_map": [ext_open_m, ext_open_se],
        "ext_maint_other_map": [ext_other_m, ext_other_se],
        "hr_pre_intub": [sevo_pre_hr_m, sevo_pre_hr_se],
        "hr_0_5m": [sevo_hr_0_5_m, sevo_hr_0_5_se],
        "hr_5_10m": [sevo_hr_5_10_m, sevo_hr_5_10_se],
        "J_sevo_vitaldb": j_vdb,
    }


def extract_intubation_metrics(intub_path: Path) -> dict[str, Any] | None:
    if not intub_path.exists():
        return None
    data = json.loads(intub_path.read_text(encoding="utf-8"))
    if "rows" in data:
        from validation.calibration import vitaldb_intubation_fit as vif

        rows = data["rows"]
        obj = float(vif.objective(rows))
        summ = vif.summarize(rows)
        return {
            "source": str(intub_path.name),
            "n_cases": len(rows),
            "objective": round(obj, 3),
            "tiva_hr_min0": summ["tiva"]["hr_by_min_from_intubation_untreated"][0][0],
            "tiva_map_min1": summ["tiva"]["map_by_min_from_intubation"][1][0],
            "sevo_map_min1": summ["sevo"]["map_by_min_from_intubation"][1][0],
        }
    if "oof_selected_objective" in data and "oof_selected_summary" in data:
        summ = data["oof_selected_summary"]
        return {
            "source": str(intub_path.name),
            "n_cases": int(data.get("n_cases", 0)),
            "objective": round(float(data["oof_selected_objective"]), 3),
            "tiva_hr_min0": float(summ["tiva"]["hr_by_min_from_intubation_untreated"]["0"][0]),
            "tiva_map_min1": float(summ["tiva"]["map_by_min_from_intubation"]["1"][0]),
            "sevo_map_min1": float(summ["sevo"]["map_by_min_from_intubation"]["1"][0]),
        }
    return None


def evaluate_suite(
    *,
    tiva_json: Path = TIVA_JSON,
    sevo_json: Path = SEVO_JSON,
    cmp_vdb_json: Path = CMP_VDB_JSON,
    intub_json: Path | None = None,
    hemo_overrides: dict[str, Any] | None = None,
    workers: int = 12,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tiva_m = extract_vitaldb_tiva_metrics(json.loads(tiva_json.read_text(encoding="utf-8")))
    sevo_m = extract_vitaldb_sevo_metrics(json.loads(sevo_json.read_text(encoding="utf-8")))
    cmp_data = json.loads(cmp_vdb_json.read_text(encoding="utf-8"))
    cmp_m = cmp_data["models"]["anasim_default"]
    cmp_bias = float(cmp_m["ind_map_err"]["pt"])
    cmp_read_sd = float(cmp_m.get("read_sd", float("nan")))
    lit = evaluate_anasim_literature(hemo_overrides=hemo_overrides, workers=workers, include_sevo=True)
    intub_m = extract_intubation_metrics(intub_json) if intub_json is not None else None

    j_tiva = float(lit["tiva_summary"]["J_lit"] + tiva_m["J_TIVA_vitaldb"])
    j_sevo = float(lit["sevo_summary"]["J_lit"] + sevo_m["J_sevo_vitaldb"])

    # Evaluate target-suite guardrails
    checks: list[dict[str, Any]] = []
    def _add(name: str, val: float, ok: bool, tol: str) -> None:
        checks.append({"target": name, "value": round(val, 3), "pass": bool(ok), "tolerance": tol})

    _add("VitalDB TIVA overall MAP", tiva_m["overall_map"][0], abs(tiva_m["overall_map"][0]) <= 2.0, "±2 mmHg")
    max_sub = max(abs(v[0]) for v in tiva_m["subgroups"].values())
    _add("VitalDB TIVA max |subgroup MAP|", max_sub, max_sub <= 2.0, "±2 mmHg")

    base_untreated_tiva = baseline["vitaldb_tiva"]["untreated_map"][0] if baseline else tiva_m["untreated_map"][0]
    _add(
        "VitalDB TIVA untreated MAP",
        tiva_m["untreated_map"][0],
        abs(tiva_m["untreated_map"][0]) <= abs(base_untreated_tiva) + 0.15,
        f"no regression vs {base_untreated_tiva:+.2f}",
    )
    max_per = max(abs(v[0]) for v in tiva_m["period_map"].values())
    _add("VitalDB TIVA max |period MAP|", max_per, max_per <= 3.0, "±3 mmHg")
    _add("VitalDB TIVA open-supine maint MAP", tiva_m["open_supine_maint_map"][0], abs(tiva_m["open_supine_maint_map"][0]) <= 3.0, "±3 mmHg")
    _add("VitalDB TIVA open-supine rise err", tiva_m["open_supine_surg_rise_err"][0], abs(tiva_m["open_supine_surg_rise_err"][0]) <= 3.0, "±3 mmHg")
    _add("VitalDB TIVA HR 3-10m untreated", tiva_m["hr_3_10m_median"][0], abs(tiva_m["hr_3_10m_median"][0]) <= 2.0, "±2 bpm")
    if math.isfinite(tiva_m["hr_pre_intub"][0]):
        _add("VitalDB TIVA pre-intub HR (60s-int)", tiva_m["hr_pre_intub"][0], abs(tiva_m["hr_pre_intub"][0]) <= 2.5, "±2.5 bpm")
    _add("VitalDB Sevo induction MAP", sevo_m["induction_map"][0], abs(sevo_m["induction_map"][0]) <= 2.5, "±2.5 mmHg")
    _add("VitalDB Sevo ext-maint MAP", sevo_m["ext_maint_all_map"][0], abs(sevo_m["ext_maint_all_map"][0]) <= 3.0, "±3 mmHg")
    if math.isfinite(sevo_m["hr_pre_intub"][0]):
        _add("VitalDB Sevo pre-intub HR (60s-int)", sevo_m["hr_pre_intub"][0], abs(sevo_m["hr_pre_intub"][0]) <= 3.0, "±3.0 bpm")

    base_untreated_sevo = baseline["vitaldb_sevo"]["untreated_induction_map"][0] if baseline else sevo_m["untreated_induction_map"][0]
    _add(
        "VitalDB Sevo untreated induction MAP",
        sevo_m["untreated_induction_map"][0],
        abs(sevo_m["untreated_induction_map"][0]) <= abs(base_untreated_sevo) + 0.15,
        f"no regression vs {base_untreated_sevo:+.2f}",
    )
    _add("compare_vitaldb_tiva AnaSim bias", cmp_bias, abs(cmp_bias) <= 3.0, "±3 mmHg")
    if intub_m is not None:
        base_iobj = baseline["intubation"]["objective"] if (baseline and baseline.get("intubation")) else intub_m["objective"]
        _add("Post-intubation objective", intub_m["objective"], intub_m["objective"] <= base_iobj * 1.10, f"<= {base_iobj * 1.10:.2f}")
    base_tiva_z = (
        float(baseline["literature_tiva_summary"]["max_abs_z"])
        if baseline and "literature_tiva_summary" in baseline
        else None
    )
    tiva_z_lim = max(3.0, base_tiva_z) + 0.05 if (base_tiva_z is not None and base_tiva_z > 3.0) else 3.0
    tiva_z_tol = (
        f"<= {tiva_z_lim:.2f} (no reg vs {base_tiva_z:.2f}; aim <=2)"
        if tiva_z_lim > 3.0
        else "<= 3.0 (aim <=2)"
    )
    _add("Literature TIVA max |z| (tau=3)", lit["tiva_summary"]["max_abs_z"], lit["tiva_summary"]["max_abs_z"] <= tiva_z_lim, tiva_z_tol)
    _add("Literature Sevo max |z| (tau=3)", lit["sevo_summary"]["max_abs_z"], lit["sevo_summary"]["max_abs_z"] <= 3.0, "<= 3.0 (aim <=2)")

    return sanitize_json({
        "generated": utc_date(),
        "J_TIVA": round(j_tiva, 3),
        "J_sevo": round(j_sevo, 3),
        "vitaldb_tiva": tiva_m,
        "vitaldb_sevo": sevo_m,
        "compare_vitaldb_tiva_bias": round(cmp_bias, 3),
        "compare_vitaldb_tiva_read_sd": round(cmp_read_sd, 3),
        "intubation": intub_m,
        "literature_tiva_summary": lit["tiva_summary"],
        "literature_sevo_summary": lit["sevo_summary"],
        "co_sv_hr_summary": lit.get("co_sv_hr_summary"),
        "checks": checks,
        "known_misses": {
            "tiva_peak_30s_hr_err_bpm": round(tiva_m["hr_3_10m_peak30s"][0], 2),
            "lap_surg_rise_mod_vs_rec_mmhg": [round(x, 2) for x in tiva_m["lap_rise_mod_rec"]],
            "sevo_ext_maint_other_pos_mmhg": round(sevo_m["ext_maint_other_map"][0], 2),
        },
    })


def format_suite(res: dict[str, Any]) -> str:
    lines = [
        f"=== AnaSim Internal Target Suite ({res['generated']}) ===",
        f"J_TIVA = {res['J_TIVA']:.2f}  (lit {res['literature_tiva_summary']['J_lit']:.2f} + VitalDB {res['vitaldb_tiva']['J_TIVA_vitaldb']:.2f})",
        f"J_sevo = {res['J_sevo']:.2f}  (lit {res['literature_sevo_summary']['J_lit']:.2f} + VitalDB {res['vitaldb_sevo']['J_sevo_vitaldb']:.2f})",
        "",
        f"{'Target':<38s} {'Value':>9s} {'Status':>7s}  Tolerance",
    ]
    for c in res["checks"]:
        st = "PASS" if c["pass"] else "FAIL"
        lines.append(f"{c['target']:<38s} {c['value']:+9.2f} {st:>7s}  {c['tolerance']}")
    km = res["known_misses"]
    read_sd = res.get("compare_vitaldb_tiva_read_sd")
    if read_sd is not None and math.isfinite(read_sd):
        lines.append(f"\nVPC residual SD check (compare_vitaldb_tiva read_sd): {read_sd:.2f} mmHg")
    lines += [
        "",
        "Known misses (tracked, not gated):",
        f"  TIVA highest 30-s HR err (3-10 min): {km['tiva_peak_30s_hr_err_bpm']:+.2f} bpm",
        f"  Laparoscopic surgical rise (mod vs rec): {km['lap_surg_rise_mod_vs_rec_mmhg'][0]:.1f} vs {km['lap_surg_rise_mod_vs_rec_mmhg'][1]:.1f} mmHg",
        f"  Sevo extended surgery other positions: {km['sevo_ext_maint_other_pos_mmhg']:+.2f} mmHg",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="Re-run VitalDB TIVA, Sevo, compare_vitaldb_tiva, and intubation fit first.")
    ap.add_argument("--intub-name", default="current", help="Run name under validation/calibration/results/vitaldb_fit/ (falls back to vitaldb_intubation_cv.json).")
    ap.add_argument("--intub-json", type=Path, default=None, help="Explicit intubation fit or CV JSON path.")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--save-baseline", action="store_true", help="Write frozen baseline JSON.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.run:
        py = sys.executable
        cmp_py = str(REPO_ROOT / "validation" / "comparison" / ".venv" / "bin" / "python")
        subprocess.run([py, "-m", "validation.vitaldb.vitaldb_tiva", "--workers", str(args.workers)], check=True)
        subprocess.run([py, "-m", "validation.vitaldb.vitaldb_sevo", "--workers", str(args.workers)], check=True)
        subprocess.run([cmp_py, "validation/comparison/compare_vitaldb_tiva.py", "--workers", str(args.workers)], check=True)
        from anasim.physiology import disturbances as _dist
        mech_json = json.dumps({"pulse": {"stretch": _dist.CLINICAL_STRETCH, "intensity": _dist.CLINICAL_INTENSITY}})
        subprocess.run(
            [
                py, "-m", "validation.calibration.vitaldb_intubation_fit", "run",
                "--name", args.intub_name, "--mech", mech_json, "--workers", str(args.workers),
            ],
            check=True,
        )

    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8")) if (BASELINE_JSON.exists() and not args.save_baseline) else None
    if args.intub_json is not None:
        intub_path = args.intub_json
    else:
        cand_path = INTUB_FIT_DIR / f"{args.intub_name}.json"
        intub_path = cand_path if cand_path.exists() else INTUB_CV_JSON
    res = evaluate_suite(intub_json=intub_path, workers=args.workers, baseline=baseline)
    print(format_suite(res))

    if args.save_baseline:
        BASELINE_JSON.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_JSON.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nSaved frozen baseline to {BASELINE_JSON}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
