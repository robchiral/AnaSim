"""Unit tests for calibration target suite, sensitivity screening, Gauss-Newton calibration,
VitalDB intubation fitting, archive provenance verification, and shared validation stats."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tarfile
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from anasim.patient.patient import Patient
from validation import stats as val_stats
from validation.calibration import calibrate_gn as cgn
from validation.calibration import literature_runner as lr
from validation.calibration import sensitivity as sens
from validation.calibration import target_suite as ts
from validation.calibration import vitaldb_intubation_fit as vif

# Shared mock builders ---------------------------------------------------------


def _make_tiva_vdb(**overrides: Any) -> dict[str, Any]:
    """Return a passing synthetic VitalDB TIVA metrics dict."""
    base: dict[str, Any] = {
        "overall_map": [0.4, 0.4],
        "untreated_map": [-1.1, 0.5],
        "subgroups": {k: [0.3, 0.6] for k in cgn._SUBGROUP_KEYS},
        "period_map": {k: [0.2, 0.5] for k in cgn._PERIOD_KEYS},
        "open_supine_maint_map": [0.7, 0.7],
        "open_supine_surg_rise_err": [-0.8, 0.8],
        "hr_3_10m_median": [-0.4, 0.4],
        "hr_3_10m_peak30s": [-7.4, 0.7],
        "hr_pre_intub": [0.8, 0.6],
    }
    base.update(overrides)
    return base


def _make_sevo_vdb(**overrides: Any) -> dict[str, Any]:
    """Return a passing synthetic VitalDB sevoflurane metrics dict."""
    base: dict[str, Any] = {
        "induction_map": [-0.7, 0.6],
        "untreated_induction_map": [-1.2, 0.7],
        "ext_maint_all_map": [0.8, 0.8],
        "hr_pre_intub": [1.0, 0.8],
    }
    base.update(overrides)
    return base


def _make_prop_hr_summary(offset: float = 0.4, omit: set[str] | None = None) -> dict[str, Any]:
    """Build a synthetic opioid-free propofol HR benchmark summary."""
    omit_set = omit or set()
    rows = [
        {"arm_id": aid, "study": aid.split("_")[0], "hr_delta_bpm": float(obs) + offset}
        for aid, (obs, _) in lr.PROP_ONLY_HR_BENCHMARKS.items()
        if aid not in omit_set
    ]
    benchmarks = {k: v for k, v in lr.PROP_ONLY_HR_BENCHMARKS.items() if k not in omit_set}
    return lr.summarize_prop_only_hr(rows, benchmarks=benchmarks)


def _make_sensitivity_and_base_eval(
    *,
    param_key: str = "emax_prop_tpr",
    final_mode_base_eval: bool = True,
    populate_shifts: bool = True,
    tiva_vdb_overrides: dict[str, Any] | None = None,
    sevo_vdb_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build paired synthetic sensitivity JSON and calibrate_gn base_eval fixtures."""
    tiva_vdb = _make_tiva_vdb(**(tiva_vdb_overrides or {}))
    sevo_vdb = _make_sevo_vdb(**(sevo_vdb_overrides or {}))
    mock_arm = {"model_pct": -15.0, "obs_pct": -15.0, "se_pct": 2.0, "weight": 1.0, "z3": 0.5}
    tiva_lit_rows = {a: dict(mock_arm) for a in cgn._TRACKED_Z_ARMS}
    sevo_lit_rows = {a: dict(mock_arm) for a in cgn._SEVO_Z_ARMS}

    tiva_res_base: dict[str, Any] = {
        "tiva_vdb": tiva_vdb,
        "sevo_ind_vdb": None if final_mode_base_eval else sevo_vdb,
        "lit_rows": tiva_lit_rows,
        "prop_only_hr_summary": {"weighted_mean_hr_err_bpm": 1.0, "weighted_hr_mae_bpm": 4.5},
    }
    sevo_res_base: dict[str, Any] = {
        "sevo_vdb": sevo_vdb,
        "lit_rows": sevo_lit_rows,
    }
    sens_tiva_base: dict[str, Any] = {
        **tiva_res_base,
        "sevo_ind_vdb": sevo_vdb,
        "sevo_lit_rows": sevo_lit_rows,
    }

    if populate_shifts:
        all_tiva_keys = list(sens._tiva_target_vector(sens_tiva_base).keys())
        hi_shifts = {k: 0.1 for k in all_tiva_keys}
        for a in cgn._TRACKED_Z_ARMS:
            hi_shifts[f"lit:{a}"] = 0.05
        for a in cgn._SEVO_Z_ARMS:
            hi_shifts[f"sevo_lit:{a}"] = 0.05
        lo_shifts = {k: -v for k, v in hi_shifts.items()}
        lo_obj = {"vdb:overall": -0.1, "vdb:1-2m": -0.05}
        hi_obj = {"vdb:overall": 0.1, "vdb:1-2m": 0.05}
        lo_cross = {"vdb:sevo_ext_maint": -0.1}
        hi_cross = {"vdb:sevo_ext_maint": 0.1}
    else:
        lo_shifts = {}
        hi_shifts = {}
        lo_obj = {}
        hi_obj = {}
        lo_cross = {}
        hi_cross = {}

    v0 = cgn.get_param_scalar(param_key, {})
    sens_data: dict[str, Any] = {
        "mode": "final",
        "base_override": {},
        "tiva": {
            "baseline": sens_tiva_base,
            "baseline_obj_residuals": {"vdb:1-2m": 0.1},
            "baseline_cross_sevo_obj_residuals": {"vdb:sevo_ext_maint": -0.6},
            "parameters": [
                {
                    "key": param_key,
                    "low": {
                        "override": {param_key: v0 - 0.05},
                        "shifts": lo_shifts,
                        "obj_shifts": lo_obj,
                        "cross_sevo_obj_shifts": lo_cross,
                    },
                    "high": {
                        "override": {param_key: v0 + 0.05},
                        "shifts": hi_shifts,
                        "obj_shifts": hi_obj,
                        "cross_sevo_obj_shifts": hi_cross,
                    },
                }
            ],
        },
        "sevo": {
            "baseline": sevo_res_base,
            "baseline_obj_residuals": {"vdb:sevo_ext_maint": -0.6},
            "parameters": [],
        },
    }
    base_eval: dict[str, Any] = {
        "joint_residuals": {"TIVA/vdb:overall": 0.0, "SEVO/vdb:sevo_ext_maint": -0.6},
        "guardrail_values": {
            "tiva_overall_map": tiva_vdb["overall_map"][0],
            "tiva_untreated_map": tiva_vdb["untreated_map"][0],
            "tiva_hr_3_10m": tiva_vdb["hr_3_10m_median"][0],
            "tiva_peak_hr": tiva_vdb["hr_3_10m_peak30s"][0],
            "tiva_pre_intub_hr": tiva_vdb["hr_pre_intub"][0],
            "prop_hr_bias": 1.0,
            "sevo_ind_map": sevo_vdb["induction_map"][0],
            "sevo_untreated_map": sevo_vdb["untreated_induction_map"][0],
            "sevo_pre_intub_hr": sevo_vdb["hr_pre_intub"][0],
            "tiva_maint_map": tiva_vdb["open_supine_maint_map"][0],
            "tiva_surg_rise": tiva_vdb["open_supine_surg_rise_err"][0],
            "sevo_ext_maint": sevo_vdb["ext_maint_all_map"][0],
        },
        "tiva_res": tiva_res_base,
        "sevo_res": sevo_res_base,
    }
    return sens_data, base_eval


def _make_nonlinear_cv_fold(
    tmp_path: Path,
    fk: int,
    *,
    tag: str = "fold",
    feasible: bool = True,
    drop_tiva: bool = False,
    move_sevo_to_excl: bool = False,
    full_tiva_ids: list[int] | None = None,
    full_sevo_ids: list[int] | None = None,
    ho_tiva_ids: list[int] | None = None,
    ho_sevo_ids: list[int] | None = None,
    fingerprint: str = "fp123",
) -> Path:
    """Write a synthetic nonlinear CV fold artifact JSON to `tmp_path`."""
    t_cids = ho_tiva_ids if ho_tiva_ids is not None else [10 * fk + 1, 10 * fk + 2]
    s_cids = ho_sevo_ids if ho_sevo_ids is not None else [100 + 10 * fk + 1]
    all_t = full_tiva_ids if full_tiva_ids is not None else [1, 2, 11, 12]
    all_s = full_sevo_ids if full_sevo_ids is not None else [101, 111]
    t_rows = [{"caseid": c, "subjectid": c, "treated": False} for c in (t_cids[:-1] if drop_tiva else t_cids)]
    s_rows = [] if move_sevo_to_excl else [{"caseid": c, "subjectid": c, "treated": False} for c in s_cids]
    s_excls = [{"caseid": c, "subjectid": c, "exclusion": "lost_bis"} for c in s_cids] if move_sevo_to_excl else []
    p = tmp_path / f"{tag}_{fk}_{feasible}_{drop_tiva}_{move_sevo_to_excl}.json"
    p.write_text(
        json.dumps(
            {
                "param_keys": ["ec50_prop_sv"],
                "reg_lambda": 0.5,
                "eval_mode": "final",
                "base_override": {},
                "frozen_peak_hr": -9.95,
                "reference_file_sha256": "deadbeef",
                "feasible": feasible,
                "winner_params": {"ec50_prop_sv": 2.5} if feasible else None,
                "best_infeasible_params": None if feasible else {"ec50_prop_sv": 2.6},
                "sigma": {"ec50_prop_sv": 0.4},
                "nonlinear_cv_holdout": {
                    "type": "vitaldb_fold",
                    "fold": fk,
                    "n_folds": 2,
                    "full_cohort_fingerprint": fingerprint,
                    "full_tiva_caseids": all_t,
                    "full_sevo_caseids": all_s,
                    "full_sevo_ind_caseids": all_s,
                    "ho_tiva_caseids": t_cids,
                    "ho_sevo_caseids": s_cids,
                    "ho_sevo_ind_caseids": s_cids,
                    "ho_tiva_maint_caseids": [],
                    "ho_sevo_maint_caseids": [],
                    "ho_subjectids": [str(c) for c in t_cids + s_cids],
                    "oof_tiva_metrics": {
                        "overall_map": [0.0, 0.5],
                        "untreated_map": [0.0, 0.5],
                        "hr_3_10m_median": [0.0, 0.5],
                        "open_supine_maint_map": [0.0, 0.5],
                    },
                    "oof_sevo_metrics": {
                        "induction_map": [0.0, 0.5],
                        "untreated_induction_map": [0.0, 0.5],
                        "ext_maint_all_map": [0.0, 0.5],
                    },
                    "oof_tiva_rows": t_rows,
                    "oof_sevo_rows": s_rows,
                    "oof_sevo_excls": s_excls,
                },
            }
        ),
        encoding="utf-8",
    )
    return p


def _make_intubation_row(
    cohort: str,
    cid: int,
    *,
    hr_t: list[float] | None = None,
    hr_rec: list[float] | None = None,
    hr_pred: list[float] | None = None,
    cuff_map: list[float] | None = None,
    sex: str | None = None,
    has_art_mbp: bool | None = None,
    art_mbp_first_sustained_rel: float | None = None,
    intub_rel: float = 200.0,
    ett_rel: float = 200.0,
    ett_source: str = "primus_set",
) -> dict[str, Any]:
    """Return a synthetic vitaldb_intubation_fit candidate row."""
    eff_hr_t = hr_t if hr_t is not None else [60.0, 90.0, 120.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0, 360.0]
    eff_hr_rec = hr_rec if hr_rec is not None else [70.0] * len(eff_hr_t)
    eff_hr_pred = hr_pred if hr_pred is not None else [68.0] * len(eff_hr_t)
    eff_art = (cid % 2 == 0) if has_art_mbp is None else has_art_mbp
    eff_art_rel = (100.0 if eff_art else None) if art_mbp_first_sustained_rel is None else art_mbp_first_sustained_rel
    return {
        "cohort": cohort,
        "anchored": False,
        "caseid": cid,
        "subjectid": cid + (1000 if cohort == "sevo" else 0),
        "sex": sex if sex is not None else ("F" if cid % 2 == 0 else "M"),
        "treated": False,
        "age": 50.0,
        "has_art_mbp": eff_art,
        "art_mbp_first_sustained_rel": eff_art_rel,
        "intub_rel": intub_rel,
        "ett_rel": ett_rel,
        "ett_source": ett_source,
        "t": [260.0, 320.0, 380.0],
        "cuff_map": cuff_map if cuff_map is not None else [80.0, 82.0, 79.0],
        "cuff_sbp": [110.0, 112.0, 108.0],
        "cuff_hr": [72.0, 75.0, 70.0],
        "pred": [81.0, 81.0, 80.0],
        "hr_t": eff_hr_t,
        "hr_rec": eff_hr_rec,
        "hr_pred": eff_hr_pred,
    }


# Target suite tests -----------------------------------------------------------


@pytest.mark.invariant
def test_target_suite_guardrails_fail_closed() -> None:
    """Shared TIVA/Sevo guardrails reject NaN, incomplete HR panels, and bound regressions."""
    good_tiva = _make_tiva_vdb(overall_map=[0.5, 0.4], untreated_map=[-1.2, 0.5], hr_3_10m_peak30s=[-7.5, 0.7])
    good_sevo = _make_sevo_vdb(induction_map=[-0.8, 0.6], untreated_induction_map=[-1.5, 0.7])
    good_hr = _make_prop_hr_summary(offset=0.4)
    assert good_hr["complete"] is True

    ok_t, _ = ts.evaluate_tiva_guardrails(
        good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=good_hr, sevo_ind_m=good_sevo, baseline_peak_30s_hr=-7.7,
    )
    assert ok_t
    ok_s, _ = ts.evaluate_sevo_guardrails(good_sevo, lit_max_abs_z=1.9)
    assert ok_s

    # NaN in any subgroup, missing/incomplete HR panel, or non-finite HR MAE fails closed.
    bad_nan = {**good_tiva, "subgroups": {**good_tiva["subgroups"], "hypertensive": [float("nan"), 0.6]}}
    assert not ts.evaluate_tiva_guardrails(bad_nan, lit_max_abs_z=2.4, prop_only_hr_summary=good_hr)[0]
    assert not ts.evaluate_tiva_guardrails(good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=None)[0]
    partial_hr = lr.summarize_prop_only_hr(
        [
            {"arm_id": aid, "study": aid.split("_")[0], "hr_delta_bpm": obs + 0.4}
            for aid, (obs, _) in list(lr.PROP_ONLY_HR_BENCHMARKS.items())[:-1]
        ]
    )
    assert partial_hr["complete"] is False
    assert not ts.evaluate_tiva_guardrails(good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=partial_hr)[0]
    nan_mae_hr = {**good_hr, "weighted_hr_mae_bpm": float("nan")}
    assert not ts.evaluate_tiva_guardrails(good_tiva, lit_max_abs_z=2.4, prop_only_hr_summary=nan_mae_hr)[0]

    # Symmetric untreated MAP bounds, peak-30s HR non-regression, and Sevo NaN fail-closed.
    assert not ts.evaluate_tiva_guardrails({**good_tiva, "untreated_map": [-2.05, 0.5]}, lit_max_abs_z=2.4, prop_only_hr_summary=good_hr)[0]
    assert not ts.evaluate_tiva_guardrails(
        {**good_tiva, "hr_3_10m_peak30s": [-8.3, 0.7]},
        lit_max_abs_z=2.4,
        prop_only_hr_summary=good_hr,
        baseline_peak_30s_hr=-7.7,
    )[0]
    assert not ts.evaluate_sevo_guardrails({**good_sevo, "untreated_induction_map": [-2.6, 0.7]}, lit_max_abs_z=1.9)[0]
    assert not ts.evaluate_sevo_guardrails({**good_sevo, "induction_map": [float("nan"), 0.6]}, lit_max_abs_z=1.9)[0]


@pytest.mark.invariant
def test_target_suite_prop_hr_omission() -> None:
    """Omitting Billard/Ebert or all HR-panel arms produces finite summaries without NaN failures."""
    tiva_m_ok = _make_tiva_vdb(hr_3_10m_peak30s=[-7.0, 0.5])
    for omit_set in ({"billard_1994_2.0", "billard_1994_2.5", "billard_1994_3.0", "billard_1994_3.5"}, {"ebert_1992"}):
        retained = {k: v for k, v in lr.PROP_ONLY_HR_BENCHMARKS.items() if k not in omit_set}
        hr_sum = _make_prop_hr_summary(offset=0.5, omit=omit_set)
        assert math.isfinite(hr_sum["weighted_mean_hr_err_bpm"])
        assert hr_sum["complete"] is True
        assert hr_sum["n_arms"] == len(retained)
        ok, checks = ts.evaluate_tiva_guardrails(
            tiva_m_ok,
            lit_max_abs_z=1.0,
            prop_only_hr_summary=hr_sum,
            baseline_peak_30s_hr=-7.72,
            prop_hr_benchmarks=retained,
        )
        assert ok is True
        assert any("opioid-free propofol HR" in c["target"] and c["pass"] for c in checks)

    hr_empty = lr.summarize_prop_only_hr([], benchmarks={})
    assert hr_empty["n_arms"] == 0 and hr_empty["complete"] is False
    ok_empty, checks_empty = ts.evaluate_tiva_guardrails(
        tiva_m_ok, lit_max_abs_z=1.0, prop_only_hr_summary=hr_empty, baseline_peak_30s_hr=-7.72, prop_hr_benchmarks={},
    )
    assert ok_empty is True
    assert not any("opioid-free propofol HR" in c["target"] for c in checks_empty)


@pytest.mark.invariant
def test_target_suite_calibration_reference_no_ratchet(tmp_path: Path) -> None:
    """calibration_reference.json governs active thresholds without baseline ratcheting."""
    missing_ref = tmp_path / "missing_ref.json"
    default_ref = ts.load_calibration_reference(missing_ref)
    assert default_ref["source"] == "historical_default"
    assert default_ref["active_tiva_peak_30s_hr_bias"] == pytest.approx(ts.HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS)

    exp_ref = tmp_path / "calibration_reference.json"
    exp_ref.write_text(
        json.dumps(
            {
                "reference_id": "expanded_v2",
                "active_tiva_peak_30s_hr_bias": -9.95,
                "active_intubation_objective": 6.85,
                "cohort_provenance": {"tiva_n_retained": 945, "tiva_caseids_sha256": "deadbeef"},
            }
        ),
        encoding="utf-8",
    )
    loaded = ts.load_calibration_reference(exp_ref)
    assert loaded["active_tiva_peak_30s_hr_bias"] == pytest.approx(-9.95)
    assert loaded["active_intubation_objective"] == pytest.approx(6.85)
    assert loaded["historical_tiva_peak_30s_hr_bias"] == pytest.approx(ts.HISTORICAL_FROZEN_TIVA_PEAK30S_HR_BIAS)


@pytest.mark.invariant
def test_target_suite_evaluate_suite_records_reference_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """evaluate_suite records exact reference_sha256 for a frozen reference and None for historical fallback."""
    tiva_p = tmp_path / "tiva.json"
    sevo_p = tmp_path / "sevo.json"
    cmp_p = tmp_path / "cmp.json"
    ref_p = tmp_path / "calibration_reference.json"
    tiva_p.write_text(json.dumps({"settings": {"dt": 1.0, "override": {}}, "rows": []}), encoding="utf-8")
    sevo_p.write_text(json.dumps({"settings": {"dt": 1.0, "override": {}}, "rows": [], "exclusions": []}), encoding="utf-8")
    cmp_p.write_text(
        json.dumps({"caseids_sha256": ts.cohort_caseids_sha256([]), "models": {"anasim_default": {"n": 0, "ind_map_err": {"pt": 0.1}, "read_sd": 12.2}}}),
        encoding="utf-8",
    )
    ref_bytes = json.dumps(
        {"reference_id": "test_ref", "active_tiva_peak_30s_hr_bias": -9.90, "active_intubation_objective": 10.25}
    ).encode("utf-8")
    ref_p.write_bytes(ref_bytes)

    good_tiva = {
        **_make_tiva_vdb(),
        "n_retained": 0,
        "lap_rise_mod_rec": [0.0, 0.0],
        "J_TIVA_vitaldb": 1.0,
    }
    good_sevo = {
        **_make_sevo_vdb(),
        "n_retained": 0,
        "ext_maint_other_map": [0.0, 0.5],
        "J_sevo_vitaldb": 1.0,
    }
    monkeypatch.setattr(ts, "extract_vitaldb_tiva_metrics", lambda _d: good_tiva)
    monkeypatch.setattr(ts, "extract_vitaldb_sevo_metrics", lambda _d: good_sevo)
    monkeypatch.setattr(
        ts,
        "evaluate_anasim_literature",
        lambda **_kw: {
            "tiva_summary": {"J_lit": 1.0, "max_abs_z": 1.0},
            "sevo_summary": {"J_lit": 1.0, "max_abs_z": 1.0},
            "prop_only_hr_summary": _make_prop_hr_summary(offset=0.2),
        },
    )

    res_frozen = ts.evaluate_suite(
        tiva_json=tiva_p, sevo_json=sevo_p, cmp_vdb_json=cmp_p, intub_json=None, workers=1, ref_path=ref_p
    )
    assert res_frozen["reference_source"] == ref_p.name
    assert res_frozen["reference_sha256"] == hashlib.sha256(ref_bytes).hexdigest()

    res_hist = ts.evaluate_suite(
        tiva_json=tiva_p,
        sevo_json=sevo_p,
        cmp_vdb_json=cmp_p,
        intub_json=None,
        workers=1,
        ref_path=tmp_path / "missing_ref.json",
    )
    assert res_hist["reference_source"] == "historical_default"
    assert res_hist["reference_sha256"] is None


@pytest.mark.invariant
def test_target_suite_intubation_provenance(tmp_path: Path) -> None:
    """_validate_intubation_mech and extract_intubation_metrics reject tampered hashes, duplicates, and CV fallbacks."""
    assert ts._validate_intubation_mech({"pulse": {"stretch": 3.0, "intensity": 1.64}}) == []
    assert ts._validate_intubation_mech({}) != []
    assert ts._validate_intubation_mech(None) != []
    assert ts._validate_intubation_mech({"pulse": {"stretch": float("nan"), "intensity": 1.64}}) != []
    assert ts._validate_intubation_mech({"pulse": {"stretch": 3.0, "intensity": 1.64, "plateau": 0.22}}) != []
    assert ts._validate_intubation_mech({"pulse": {"stretch": 3.0, "intensity": 1.64}, "hemo": {"ec50_prop_sv": 2.0}}) != []
    assert ts._validate_intubation_mech({"pulse": {"stretch": 1.0, "intensity": 1.64}}) != []

    raw_rows = [_make_intubation_row("tiva", i) for i in range(1, 12)] + [
        _make_intubation_row("sevo", i) for i in range(1, 12)
    ]
    raw_rows.append(_make_intubation_row("tiva", 1))  # intentional duplicate
    raw_intub_path = tmp_path / "raw_intub.json"
    raw_intub_path.write_text(
        json.dumps(
            {
                "name": "current",
                "mech": {"pulse": {"stretch": 3.0, "intensity": 1.64}},
                "anchor_interval": 201.9,
                "caseids_sha256": "0000fabricated",
                "rows": raw_rows,
            }
        ),
        encoding="utf-8",
    )
    im = ts.extract_intubation_metrics(raw_intub_path)
    assert im is not None
    assert im["is_raw_candidate"] is True
    assert im["stored_hash_mismatch"] is True
    assert im["has_duplicate_rows"] is True
    assert im["caseids_sha256"] != "0000fabricated"

    cv_only_path = tmp_path / "cv_only.json"
    cv_only_path.write_text(
        json.dumps(
            {
                "n_cases": 795,
                "oof_selected_objective": 6.39,
                "oof_selected_summary": {
                    "tiva": {
                        "hr_by_min_from_intubation_untreated": {"0": [0.0, 0.5, 100]},
                        "map_by_min_from_intubation": {"1": [0.0, 0.5, 100]},
                    },
                    "sevo": {"map_by_min_from_intubation": {"1": [0.0, 0.5, 100]}},
                },
            }
        ),
        encoding="utf-8",
    )
    im_cv = ts.extract_intubation_metrics(cv_only_path)
    assert im_cv is not None and im_cv["is_raw_candidate"] is False


@pytest.mark.invariant
def test_target_suite_strict_reference_preflight(tmp_path: Path) -> None:
    """Frozen reference fails closed when missing and verify_production_reference catches tampering/drift."""
    missing_ref = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        ts.load_calibration_reference(missing_ref, require_frozen=True)
    with pytest.raises(FileNotFoundError):
        sens._load_frozen_peak_hr(missing_ref, require_frozen=True)

    base_prov = {
        "source_fingerprint": ts.compute_source_fingerprint(),
        "selected_pulse_spec": ts.current_pulse_spec(),
        "tiva_n_retained": 2,
        "tiva_caseids_sha256": ts.cohort_caseids_sha256([1, 2]),
        "tiva_maint_n": 1,
        "tiva_maint_caseids_sha256": ts.cohort_caseids_sha256([1]),
        "sevo_n_retained": 1,
        "sevo_ind_caseids_sha256": ts.cohort_caseids_sha256([10]),
        "sevo_ext_n": 2,
        "sevo_caseids_sha256": ts.cohort_caseids_sha256([10, 11]),
        "sevo_ext_maint_n": 1,
        "sevo_maint_caseids_sha256": ts.cohort_caseids_sha256([11]),
        "intubation_n_cases": 4,
        "intubation_caseids_sha256": "abcd1234abcd1234",
        "intubation_anchor_interval": 201.9,
    }
    ref_ok = tmp_path / "ref_ok.json"
    ref_tampered = tmp_path / "ref_tampered.json"
    ref_ok.write_text(
        json.dumps(
            {
                "reference_id": "test",
                "active_tiva_peak_30s_hr_bias": -9.90,
                "active_intubation_objective": 10.255,
                "cohort_provenance": base_prov,
            }
        ),
        encoding="utf-8",
    )
    ref_tampered.write_text(
        json.dumps(
            {
                "reference_id": "test",
                "active_tiva_peak_30s_hr_bias": -9.90,
                "active_intubation_objective": 10.255,
                "cohort_provenance": {**base_prov, "source_fingerprint": "0000tampered"},
            }
        ),
        encoding="utf-8",
    )
    assert sens.compute_sensitivity_fingerprint(None, [], [], reference_json=ref_ok, require_frozen=True) != (
        sens.compute_sensitivity_fingerprint(None, [], [], reference_json=ref_tampered, require_frozen=True)
    )

    tiva_ok = tmp_path / "tiva.json"
    sevo_ok = tmp_path / "sevo.json"
    tiva_ok.write_text(json.dumps({"settings": {"dt": 1.0, "override": {}}, "rows": []}), encoding="utf-8")
    sevo_ok.write_text(json.dumps({"settings": {"dt": 1.0, "override": {}}, "rows": []}), encoding="utf-8")
    intub_missing = tmp_path / "no_intub.json"
    checked = ts.verify_production_reference(
        ref_ok,
        tiva_ids=[1, 2], tiva_maint_ids=[1],
        sevo_ind_ids=[10], sevo_ext_ids=[10, 11], sevo_maint_ids=[11],
        tiva_json=tiva_ok, sevo_json=sevo_ok, intub_json=intub_missing,
        check_source_fingerprint=True,
    )
    assert checked["reference_file_sha256"] == ts.reference_file_sha256(ref_ok)

    with pytest.raises(ValueError, match="source_fingerprint mismatch"):
        ts.verify_production_reference(
            ref_tampered,
            tiva_ids=[1, 2], tiva_maint_ids=[1],
            sevo_ind_ids=[10], sevo_ext_ids=[10, 11], sevo_maint_ids=[11],
            tiva_json=tiva_ok, sevo_json=sevo_ok, intub_json=intub_missing,
            check_source_fingerprint=True,
        )

    tiva_bad_dt = tmp_path / "tiva_bad_dt.json"
    tiva_bad_dt.write_text(json.dumps({"settings": {"dt": 2.0, "override": {"ec50_prop_sv": 2.0}}, "rows": []}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"settings\.dt"):
        ts.verify_production_reference(
            ref_ok,
            tiva_ids=[1, 2], tiva_maint_ids=[1],
            sevo_ind_ids=[10], sevo_ext_ids=[10, 11], sevo_maint_ids=[11],
            tiva_json=tiva_bad_dt, sevo_json=sevo_ok, intub_json=intub_missing,
        )

    intub_bad_anc = tmp_path / "intub_bad_anc.json"
    intub_bad_anc.write_text(
        json.dumps(
            {
                "mech": {"pulse": {"stretch": 3.0, "intensity": 1.64}},
                "anchor_interval": 310.0,
                "rows": [_make_intubation_row("tiva", i) for i in range(1, 12)]
                + [_make_intubation_row("sevo", i) for i in range(1, 12)],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="anchor_interval"):
        ts.verify_production_reference(
            ref_ok,
            tiva_ids=[1, 2], tiva_maint_ids=[1],
            sevo_ind_ids=[10], sevo_ext_ids=[10, 11], sevo_maint_ids=[11],
            tiva_json=tiva_ok, sevo_json=sevo_ok, intub_json=intub_bad_anc,
        )


# Sensitivity screening tests --------------------------------------------------


@pytest.mark.invariant
def test_sensitivity_fingerprint_and_objective_residuals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sensitivity fingerprint catches protocol/reference edits and residuals reproduce J_TIVA / J_sevo."""
    fp_orig = sens.compute_sensitivity_fingerprint(None, [], [])
    orig_arms = lr.build_tiva_arms()
    mut_arms = list(orig_arms)
    idx_sj = next(i for i, a in enumerate(mut_arms) if a.arm_id == "sjoen_2023_high")
    mut_arms[idx_sj] = dc_replace(mut_arms[idx_sj], u_remi=np.zeros_like(mut_arms[idx_sj].u_remi))
    monkeypatch.setattr(sens, "build_tiva_arms", lambda *a, **kw: mut_arms)
    assert sens.compute_sensitivity_fingerprint(None, [], []) != fp_orig
    monkeypatch.undo()

    ref1 = tmp_path / "ref1.json"
    ref2 = tmp_path / "ref2.json"
    ref1.write_text(json.dumps({"active_tiva_peak_30s_hr_bias": -7.72, "active_intubation_objective": 6.39}), encoding="utf-8")
    ref2.write_text(json.dumps({"active_tiva_peak_30s_hr_bias": -9.95, "active_intubation_objective": 6.80}), encoding="utf-8")
    assert sens.compute_sensitivity_fingerprint(None, [], [], reference_json=ref1) != (
        sens.compute_sensitivity_fingerprint(None, [], [], reference_json=ref2)
    )

    good_tiva = _make_tiva_vdb()
    good_sevo = _make_sevo_vdb()
    lit_rows = {
        "a1": {"model_pct": -15.0, "obs_pct": -20.0, "se_pct": 2.0, "weight": 0.5},
        "a2": {"model_pct": -22.0, "obs_pct": -20.0, "se_pct": 4.0, "weight": 1.0},
    }
    r_vec = sens._tiva_objective_residuals({"lit_rows": lit_rows, "tiva_vdb": good_tiva})
    expected_j_lit = sum(
        v["weight"] * ((v["model_pct"] - v["obs_pct"]) ** 2) / (v["se_pct"] ** 2 + 3.0**2)
        for v in lit_rows.values()
    )
    expected_j_vdb = sum(
        (val**2) / (se**2 + ts.TAU_V**2)
        for val, se in [
            *good_tiva["period_map"].values(),
            good_tiva["hr_3_10m_median"],
            good_tiva["open_supine_maint_map"],
            good_tiva["open_supine_surg_rise_err"],
        ]
    )
    assert sum(v**2 for v in r_vec.values()) == pytest.approx(expected_j_lit + expected_j_vdb, abs=1e-10)

    r_sevo = sens._sevo_objective_residuals({"lit_rows": lit_rows, "sevo_vdb": good_sevo})
    expected_j_sevo_vdb = sum(
        (val**2) / (se**2 + ts.TAU_V**2)
        for val, se in (good_sevo["induction_map"], good_sevo["ext_maint_all_map"])
    )
    assert sum(v**2 for v in r_sevo.values()) == pytest.approx(expected_j_lit + expected_j_sevo_vdb, abs=1e-10)


@pytest.mark.invariant
def test_sensitivity_tiva_cross_domain_guardrail() -> None:
    """Passing TIVA candidate checks full cross-domain Sevo guardrails and respects expanded HR reference."""
    good_tiva = _make_tiva_vdb()
    good_sevo = _make_sevo_vdb()
    base_res = {
        "J_TIVA": 50.0,
        "J_TIVA_lit": 48.0,
        "J_TIVA_vdb": 2.0,
        "max_abs_z": 2.1,
        "lit_rows": {"a1": {"model_pct": -15.0, "obs_pct": -15.0, "se_pct": 2.0, "weight": 1.0, "z3": 0.0}},
        "prop_only_hr_summary": _make_prop_hr_summary(offset=0.3),
        "tiva_vdb": good_tiva,
        "sevo_ind_vdb": good_sevo,
        "sevo_lit_rows": {"s1": {"model_pct": -10.0, "obs_pct": -10.0, "se_pct": 2.0, "weight": 1.0, "z3": 1.5}},
    }
    assert sens._tiva_guardrail_ok(base_res, base_res, frozen_peak_hr=-7.72, require_maint=True) is True
    bad_sevo_maint = {**base_res, "sevo_ind_vdb": {**good_sevo, "ext_maint_all_map": [3.6, 0.8]}}
    assert sens._tiva_guardrail_ok(base_res, bad_sevo_maint, frozen_peak_hr=-7.72, require_maint=True) is False
    expanded_hr = {**base_res, "tiva_vdb": {**good_tiva, "hr_3_10m_peak30s": [-10.1, 0.7]}}
    assert sens._tiva_guardrail_ok(expanded_hr, expanded_hr, frozen_peak_hr=-9.95, require_maint=True) is True


@pytest.mark.invariant
def test_sensitivity_balanced_sharding_and_merge(tmp_path: Path) -> None:
    """Balanced 8-shard partitioning covers all 41 final-mode specs and merge_sensitivity_shards fails closed."""
    all_specs = sens._active_specs_for_mode(sens.build_param_specs(), mode="final", domain="both")
    assert len(all_specs) == 41
    shards = sens.assign_balanced_shards(all_specs, 8)
    assert len(shards) == 8
    flat_keys = [s.key for sh in shards for s in sh]
    assert len(flat_keys) == len(all_specs) and set(flat_keys) == {s.key for s in all_specs}

    good_tiva = _make_tiva_vdb()
    good_sevo = _make_sevo_vdb()
    base_res = {
        "J_TIVA": 50.0, "J_TIVA_lit": 48.0, "J_TIVA_vdb": 2.0, "max_abs_z": 2.1,
        "lit_rows": {"a1": {"model_pct": -15.0, "obs_pct": -15.0, "se_pct": 2.0, "weight": 1.0, "z3": 0.0}},
        "prop_only_hr_summary": _make_prop_hr_summary(offset=0.3),
        "tiva_vdb": good_tiva,
        "sevo_ind_vdb": good_sevo,
        "sevo_lit_rows": {"s1": {"model_pct": -10.0, "obs_pct": -10.0, "se_pct": 2.0, "weight": 1.0, "z3": 1.5}},
    }
    base_sevo = {
        "J_sevo": 12.0, "J_sevo_lit": 11.0, "J_sevo_vdb": 1.0, "max_abs_z": 1.5,
        "lit_rows": {"s1": {"model_pct": -10.0, "obs_pct": -10.0, "se_pct": 2.0, "weight": 1.0, "z3": 1.5}},
        "sevo_vdb": good_sevo,
    }
    mini_specs = [all_specs[0], next(s for s in all_specs if s.domain == "sevo")]
    t_shifts = {k: 0.0 for k in sens._tiva_target_vector(base_res)}
    t_obj = {k: 0.0 for k in sens._tiva_objective_residuals(base_res, include_maint=True)}
    t_cross = {k: 0.0 for k in sens._tiva_cross_sevo_objective_residuals(base_res)}
    s_shifts = {k: 0.0 for k in sens._sevo_target_vector(base_sevo)}
    s_obj = {k: 0.0 for k in sens._sevo_objective_residuals(base_sevo, include_maint=True)}
    manifest = {"tiva_caseids": [1], "tiva_maint_caseids": [1], "sevo_ind_caseids": [2], "sevo_ext_caseids": [2], "sevo_maint_caseids": [2]}

    t_side = {"override": {}, "shifts": t_shifts, "obj_shifts": t_obj, "cross_sevo_obj_shifts": t_cross}
    s_side = {"override": {}, "shifts": s_shifts, "obj_shifts": s_obj}
    sh0 = tmp_path / "sh0.json"
    sh1 = tmp_path / "sh1.json"
    sh0.write_text(
        json.dumps(
            {
                "mode": "final", "fingerprint": "abc123", "frozen_peak_hr": -9.95, "cohort_manifest": manifest,
                "tiva": {
                    "baseline": base_res, "baseline_obj_residuals": t_obj, "baseline_cross_sevo_obj_residuals": t_cross,
                    "parameters": [{"key": mini_specs[0].key, "label": "t", "base": "1", "low": t_side, "high": t_side}],
                },
            }
        ),
        encoding="utf-8",
    )
    sh1.write_text(
        json.dumps(
            {
                "mode": "final", "fingerprint": "abc123", "frozen_peak_hr": -9.95, "cohort_manifest": manifest,
                "sevo": {
                    "baseline": base_sevo, "baseline_obj_residuals": s_obj,
                    "parameters": [{"key": mini_specs[1].key, "label": "s", "base": "1", "low": s_side, "high": s_side}],
                },
            }
        ),
        encoding="utf-8",
    )
    merged = sens.merge_sensitivity_shards([sh0, sh1], expected_specs=mini_specs)
    assert [p["key"] for p in merged["tiva"]["parameters"]] == [mini_specs[0].key]
    assert [p["key"] for p in merged["sevo"]["parameters"]] == [mini_specs[1].key]

    bad_t_side = {**t_side, "cross_sevo_obj_shifts": {}}
    sh0_bad = tmp_path / "sh0_bad.json"
    sh0_bad.write_text(
        json.dumps(
            {
                "mode": "final", "fingerprint": "abc123", "frozen_peak_hr": -9.95, "cohort_manifest": manifest,
                "tiva": {
                    "baseline": base_res, "baseline_obj_residuals": t_obj, "baseline_cross_sevo_obj_residuals": t_cross,
                    "parameters": [{"key": mini_specs[0].key, "label": "t", "base": "1", "low": bad_t_side, "high": t_side}],
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing cross_sevo_obj_shifts"):
        sens.merge_sensitivity_shards([sh0_bad, sh1], expected_specs=mini_specs)


@pytest.mark.invariant
def test_sensitivity_near_zero_int_hr_uses_additive_perturbation_floor() -> None:
    """Near-zero int_hr (-0.0022) uses an additive perturbation floor (span >= 0.015) instead of vanishing ±20%."""
    specs = sens.build_param_specs(base_override={"int_hr": -0.0022})
    int_hr_spec = next(s for s in specs if s.key == "int_hr")
    assert int_hr_spec.low_override is not None and int_hr_spec.high_override is not None
    lo = float(int_hr_spec.low_override["int_hr"])
    hi = float(int_hr_spec.high_override["int_hr"])
    assert lo < -0.0022 <= hi <= 0.0
    assert (hi - lo) >= 0.015


# Gauss-Newton calibration tests -----------------------------------------------


@pytest.mark.invariant
def test_calibrate_gn_jacobian_mode_and_schema_validation() -> None:
    """calibrate_gn enforces base_eval mode, winner feasibility separation, and constraint_names schema."""
    with pytest.raises(ValueError, match="base_eval mode"):
        cgn._compute_local_jacobian(
            ["ec50_prop_sv"],
            np.array([0.56]),
            {"mode": "quick"},
            {},
            np.array([0.15]),
            np.array([2.50]),
            np.array([0.25]),
            tiva_pool=[],
            sevo_ind_pool=[],
            sevo_ext_pool=[],
            tiva_maint_ids=set(),
            sevo_maint_ids=set(),
            workers=1,
            executor=None,  # type: ignore[arg-type]
            frozen_peak_hr=-7.72,
            eval_mode="final",
        )

    x_inf, _, feas_inf = cgn._select_fit_winner(None, (1.2, 80.0, np.array([0.5]), {"all_ok": False}))
    assert feas_inf is False and x_inf[0] == pytest.approx(0.5)
    x_ok, _, feas_ok = cgn._select_fit_winner(
        (72.0, np.array([0.8]), {"all_ok": True}), (0.0, 72.0, np.array([0.8]), {"all_ok": True})
    )
    assert feas_ok is True and x_ok[0] == pytest.approx(0.8)

    old_schema_jac = {"c_win": [0.0] * 31, "J_c": [[0.0] for _ in range(31)]}
    with pytest.raises(ValueError, match="constraint_names"):
        cgn._validate_jacobian_schema(old_schema_jac, has_maint=False)
    valid_names = cgn._linear_constraint_names(has_maint=True)
    assert cgn._validate_jacobian_schema(
        {"constraint_names": valid_names, "c_win": [0.0] * len(valid_names), "J_c": [[0.0] for _ in valid_names]},
        has_maint=True,
    ) == valid_names


@pytest.mark.invariant
def test_calibrate_gn_solver_scaling_large_violation_and_step_improvement() -> None:
    """QP subproblem converges across 1000x scale disparity and large initial violations; step improvement is strict."""
    x0 = np.array([1.0, 0.01])
    sigma_bad = np.array([1.0, 0.001])
    r0 = np.array([2.0, -3.0])
    J_r = np.array([[1.0, 1000.0], [0.5, -500.0]])
    c0 = np.zeros(len(cgn._linear_constraint_names(has_maint=False)))
    J_c = np.zeros((len(c0), 2))
    J_c[0] = np.array([1.0, 500.0])
    x_sol, diag = cgn._solve_gn_subproblem(
        x0, r0, J_r, c0, J_c, x0, sigma_bad, np.array([0.0, 0.0]), np.array([3.0, 0.05]),
        reg_lambda=0.5, damping_mu=0.5, frozen_peak_hr=-7.72, margin_scale=1.0,
    )
    assert diag["success"] is True
    assert diag["slack"] <= 1e-4
    assert diag["max_lin_violation"] <= 1e-4
    assert np.all(np.isfinite(x_sol))

    # Dynamic QP slack upper bound handles initial normalized violation > 10.0 cleanly.
    c_big = np.zeros(72, dtype=float)
    c_big[3] = -20.0
    J_c_big = np.zeros((72, 1), dtype=float)
    J_c_big[3, 0] = 5.0
    _, diag_big = cgn._solve_gn_subproblem(
        np.array([0.0]), np.array([1.0]), np.array([[1.0]]), c_big, J_c_big,
        np.array([0.0]), np.array([1.0]), np.array([-2.0]), np.array([2.0]),
        reg_lambda=0.5, damping_mu=1.0, frozen_peak_hr=-7.0, has_maint=True,
    )
    assert diag_big["success"] is True

    # Relative infeasible violation reduction counts as strict improvement.
    assert cgn._is_step_improvement(False, 0.000412, 75.0, False, 0.000025, 76.0) is True
    assert cgn._is_step_improvement(False, 0.000412, 75.0, False, 0.000412, 74.0) is False
    assert cgn._is_step_improvement(False, 0.000412, 75.0, True, 0.0, 78.0) is True
    assert cgn._is_step_improvement(True, 0.0, 75.0, True, 0.0, 74.90) is True
    assert cgn._is_step_improvement(True, 0.0, 75.0, True, 0.0, 74.98) is False


@pytest.mark.invariant
def test_calibrate_gn_checkpoint_and_cv_artifact_validation(tmp_path: Path) -> None:
    """Checkpoints enforce fingerprint + param_keys; CV artifact validation and group refit summaries fail closed."""
    ckpt = tmp_path / "fit.checkpoint.json"
    cgn._write_json_atomic(
        ckpt,
        {
            "status": "in_progress",
            "fingerprint": "fp_match",
            "param_keys": ["ec50_prop_sv", "int_hr"],
            "current_params": {"ec50_prop_sv": 1.05, "int_hr": -0.02},
        },
    )
    loaded = cgn._load_init_vector(ckpt, ["ec50_prop_sv", "int_hr"], expected_fingerprint="fp_match")
    assert loaded.tolist() == pytest.approx([1.05, -0.02])
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        cgn._load_init_vector(ckpt, ["ec50_prop_sv", "int_hr"], expected_fingerprint="fp_other")
    with pytest.raises(ValueError, match="missing requested parameters"):
        cgn._load_init_vector(ckpt, ["ec50_prop_sv", "ke0_sevo"], expected_fingerprint="fp_match")

    ckpt_no_fp = tmp_path / "fit_no_fp.checkpoint.json"
    cgn._write_json_atomic(
        ckpt_no_fp,
        {"status": "in_progress", "param_keys": ["ec50_prop_sv"], "current_params": {"ec50_prop_sv": 1.0}},
    )
    with pytest.raises(ValueError, match="missing required fingerprint"):
        cgn._load_init_vector(ckpt_no_fp, ["ec50_prop_sv"], expected_fingerprint="fp_match")
    assert json.loads(ckpt.read_text(encoding="utf-8"))["status"] == "in_progress"

    with pytest.raises(ValueError, match="feasible fit winner"):
        cgn._validate_cv_fit_artifact(
            {"feasible": False, "winner_params": None, "winner_jacobian": None},
            expected_fingerprint="fp_a",
            refresh_at_defaults=False,
        )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        cgn._validate_cv_fit_artifact(
            {"feasible": True, "winner_params": {"x": 1.0}, "winner_jacobian": {"mode": "final"}, "fingerprint": "fp_old"},
            expected_fingerprint="fp_new",
            refresh_at_defaults=False,
        )
    assert cgn._validate_cv_fit_artifact(
        {"feasible": False, "winner_params": None, "winner_jacobian": None, "eval_mode": "final"},
        expected_fingerprint="fp_new",
        refresh_at_defaults=True,
    ) == "final"

    disp_bad, valid_f, failed_f = cgn._summarize_group_refits(
        [
            {"group": "g1", "converged_feasible": True, "l2_sigma_shift_vs_full_refit": 0.1},
            {"group": "g2", "converged_feasible": False, "l2_sigma_shift_vs_full_refit": 9.9},
        ],
        [np.array([0.05]), np.array([5.0])],
        np.array([1.0]),
        np.array([1.0]),
        ["p1"],
    )
    assert disp_bad is None and len(valid_f) == 1 and [f["group"] for f in failed_f] == ["g2"]
    disp_ok, valid_ok, failed_ok = cgn._summarize_group_refits(
        [{"group": "g1", "converged_feasible": True}, {"group": "g2", "converged_feasible": True}],
        [np.array([0.1]), np.array([-0.1])],
        np.array([1.0]),
        np.array([1.0]),
        ["p1"],
    )
    assert disp_ok is not None and len(valid_ok) == 2 and failed_ok == []


@pytest.mark.invariant
def test_calibrate_gn_lolo_removes_all_omitted_study_constraints() -> None:
    """Omitting a study/lab drops its BP rows, tracked |z| constraints, and opioid-free HR contribution."""
    row_keys = [
        "TIVA/lit:ebert_1992",
        "TIVA/lit:sjoen_2023_high",
        "TIVA/lit:sjoen_2023_low",
        "TIVA/lit:fairfield_1991",
        "SEVO/lit:ebert_1995_0.41_mac",
        "SEVO/lit:ebert_1995_0.83_mac",
        "TIVA/vdb:1-2m",
    ]
    row_to_cluster = {
        "TIVA/lit:ebert_1992": "milwaukee",
        "SEVO/lit:ebert_1995_0.41_mac": "milwaukee",
        "SEVO/lit:ebert_1995_0.83_mac": "milwaukee",
        "TIVA/lit:sjoen_2023_high": "haugesund",
        "TIVA/lit:sjoen_2023_low": "haugesund",
        "TIVA/lit:fairfield_1991": "london",
    }
    arm_to_cluster = {
        "ebert_1992": "milwaukee",
        "ebert_1995_0.41_mac": "milwaukee",
        "ebert_1995_0.83_mac": "milwaukee",
        "sjoen_2023_high": "haugesund",
        "sjoen_2023_low": "haugesund",
        "fairfield_1991": "london",
    }
    r_win = np.arange(1.0, len(row_keys) + 1.0)
    J_r = np.ones((len(row_keys), 2))
    c_names = cgn._linear_constraint_names(has_maint=True)
    assert len(c_names) == 72
    c_win = np.zeros(len(c_names))
    J_c = np.zeros((len(c_names), 2))
    hr_arm_ids = ["ebert_1992", "fairfield_1991"]
    hr_err_win = np.array([-6.0, 2.0])
    hr_weights = np.array([1.0, 1.0])
    J_prop_hr = np.array([[10.0, 20.0], [2.0, 4.0]])
    c_win[5] = -2.0
    J_c[5] = np.array([6.0, 12.0])

    _, drop_m, r_m, _, c_m, J_c_m, mask_m = cgn._build_group_omission_system(
        "milwaukee", row_keys, r_win, J_r, c_win, J_c, hr_arm_ids, hr_err_win, hr_weights, J_prop_hr,
        row_to_cluster, arm_to_cluster, has_maint=True,
    )
    assert int(np.sum(drop_m)) == 3
    assert len(r_m) == len(row_keys) - 3
    assert c_m[5] == pytest.approx(2.0)
    assert J_c_m[5].tolist() == pytest.approx([2.0, 4.0])
    assert bool(mask_m[c_names.index("tiva_z:ebert_1992")]) is False
    assert bool(mask_m[c_names.index("sevo_z:ebert_1995_0.41_mac")]) is False
    assert bool(mask_m[c_names.index("sevo_z:ebert_1995_0.83_mac")]) is False
    assert bool(mask_m[c_names.index("tiva_z:fairfield_1991")]) is True

    _, drop_h, _, _, _, _, mask_h = cgn._build_group_omission_system(
        "haugesund", row_keys, r_win, J_r, c_win, J_c, hr_arm_ids, hr_err_win, hr_weights, J_prop_hr,
        row_to_cluster, arm_to_cluster, has_maint=True,
    )
    assert int(np.sum(drop_h)) == 2
    assert bool(mask_h[c_names.index("tiva_z:sjoen_2023_high")]) is False
    assert bool(mask_h[c_names.index("tiva_z:sjoen_2023_low")]) is False
    assert bool(mask_h[c_names.index("tiva_z:fairfield_1991")]) is True
    assert bool(mask_h[-3:].all()) is True


@pytest.mark.invariant
def test_calibrate_gn_5fold_stability_excludes_heldout_maintenance_from_train_system() -> None:
    """When has_maint=True, training-fold updates overwrite VitalDB maintenance residuals and constraints."""
    row_keys = [
        "TIVA/vdb:1-2m", "TIVA/vdb:2-5m", "TIVA/vdb:5-10m", "TIVA/vdb:>=10m",
        "TIVA/vdb:hr_3-10m", "TIVA/vdb:maint_open", "TIVA/vdb:surg_rise",
        "SEVO/vdb:sevo_ind", "SEVO/vdb:sevo_ext_maint",
    ]
    r_win = np.zeros(len(row_keys))
    c_win = np.zeros(len(cgn._linear_constraint_names(has_maint=True)))
    tr_tm = _make_tiva_vdb(
        overall_map=[0.4, 0.5],
        untreated_map=[-1.1, 0.6],
        hr_3_10m_median=[-0.8, 0.5],
        hr_3_10m_peak30s=[-7.4, 0.7],
        hr_pre_intub=[0.6, 0.6],
        open_supine_maint_map=[1.8, 0.9],
        open_supine_surg_rise_err=[-1.4, 1.1],
    )
    tr_sm = _make_sevo_vdb(
        induction_map=[-0.6, 0.7],
        untreated_induction_map=[-1.7, 0.8],
        hr_pre_intub=[1.2, 0.9],
        ext_maint_all_map=[2.1, 0.8],
    )

    r_fold, c_fold = cgn._build_training_fold_system(row_keys, r_win, c_win, tr_tm, tr_sm, has_maint=True)
    assert r_fold[5] == pytest.approx(1.8 / math.hypot(0.9, ts.TAU_V))
    assert r_fold[6] == pytest.approx(-1.4 / math.hypot(1.1, ts.TAU_V))
    assert r_fold[8] == pytest.approx(2.1 / math.hypot(0.8, ts.TAU_V))
    assert c_fold[-3] == pytest.approx(1.8)
    assert c_fold[-2] == pytest.approx(-1.4)
    assert c_fold[-1] == pytest.approx(2.1)
    assert c_fold[1] == pytest.approx(-1.1)
    assert c_fold[7] == pytest.approx(-1.7)


@pytest.mark.invariant
def test_calibrate_gn_init_sens_cross_domain_and_missing_keys() -> None:
    """--init-sens preserves all 4 TIVA->Sevo constraint derivatives in final mode and fails closed on missing keys."""
    sens_data, base_eval = _make_sensitivity_and_base_eval(param_key="emax_prop_tpr", final_mode_base_eval=True)
    _, J_c, _ = cgn._jacobian_from_sensitivity_json(sens_data, ["emax_prop_tpr"], base_eval)
    assert J_c.shape == (72, 1)
    for row_idx in (6, 7, 8, 71):
        assert abs(J_c[row_idx, 0]) > 1.0, f"Row {row_idx} unexpectedly zeroed!"

    # Missing cross-domain shift fails closed with KeyError.
    sens_data["tiva"]["parameters"][0]["high"]["shifts"].pop("vdb:sevo_ext_maint")
    with pytest.raises(KeyError, match="vdb:sevo_ext_maint"):
        cgn._jacobian_from_sensitivity_json(sens_data, ["emax_prop_tpr"], base_eval)

    # Missing obj_shifts key fails closed with KeyError rather than defaulting to 0.0.
    empty_sens, empty_base = _make_sensitivity_and_base_eval(param_key="ec50_prop_sv", populate_shifts=False)
    empty_base["joint_residuals"] = {"TIVA/vdb:1-2m": 0.1}
    with pytest.raises(KeyError, match="missing obj_shifts"):
        cgn._jacobian_from_sensitivity_json(empty_sens, ["ec50_prop_sv"], empty_base)


@pytest.mark.invariant
def test_calibrate_gn_load_joint_jacobian_fail_closed() -> None:
    """load_joint_jacobian (SVD) fails closed on missing cross-domain shifts, missing guardrail shifts, and NaNs."""
    sens_data, _ = _make_sensitivity_and_base_eval(param_key="ec50_prop_sv")

    # 1. Missing cross_sevo_obj_shifts
    bad_cross = json.loads(json.dumps(sens_data))
    bad_cross["tiva"]["parameters"][0]["low"]["cross_sevo_obj_shifts"] = {}
    bad_cross["tiva"]["parameters"][0]["high"]["cross_sevo_obj_shifts"] = {}
    with pytest.raises(KeyError, match="missing cross_sevo_obj_shifts"):
        cgn.load_joint_jacobian(bad_cross, param_keys=["ec50_prop_sv"])

    # 2. Missing guardrail shift key (vdb:overall)
    bad_missing = json.loads(json.dumps(sens_data))
    bad_missing["tiva"]["parameters"][0]["low"]["shifts"].pop("vdb:overall")
    bad_missing["tiva"]["parameters"][0]["high"]["shifts"].pop("vdb:overall")
    with pytest.raises(KeyError, match="missing shifts"):
        cgn.load_joint_jacobian(bad_missing, param_keys=["ec50_prop_sv"])

    # 3. Non-finite shift value
    bad_nan = json.loads(json.dumps(sens_data))
    bad_nan["tiva"]["parameters"][0]["low"]["shifts"]["vdb:overall"] = float("nan")
    with pytest.raises(ValueError, match=r"non-finite|Non-finite"):
        cgn.load_joint_jacobian(bad_nan, param_keys=["ec50_prop_sv"])


@pytest.mark.invariant
def test_calibrate_gn_nonlinear_cv_safeguards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nonlinear CV blocks --init-json leakage, reconciles OOF rows/exclusions, and flags infeasible folds."""
    ns_leak = argparse.Namespace(
        params="ec50_prop_sv", center=None, eval_mode="final",
        omit_vitaldb_fold="0/5", omit_study=None, omit_cluster=None,
        init_sens=None, init_json=tmp_path / "winner.json",
    )
    with pytest.raises(ValueError, match="--init-json cannot be combined"):
        cgn.run_fit_cli(ns_leak)

    with pytest.raises(ValueError, match="TIVA OOF replay mismatch"):
        cgn.merge_nonlinear_cv_folds([
            _make_nonlinear_cv_fold(tmp_path, 0, tag="drop_tiva", drop_tiva=True),
            _make_nonlinear_cv_fold(tmp_path, 1, tag="drop_tiva", drop_tiva=False),
        ])

    with pytest.raises(ValueError, match="Sevo induction OOF mismatch"):
        cgn.merge_nonlinear_cv_folds([
            _make_nonlinear_cv_fold(tmp_path, 0, tag="sevo_excl", move_sevo_to_excl=True, fingerprint="fp999"),
            _make_nonlinear_cv_fold(tmp_path, 1, tag="sevo_excl", move_sevo_to_excl=False, fingerprint="fp999"),
        ])

    monkeypatch.setattr(cgn, "extract_vitaldb_tiva_metrics", lambda d: {"n_retained": len(d["rows"])})
    monkeypatch.setattr(cgn, "extract_vitaldb_sevo_metrics", lambda d: {"n_retained": len(d["rows"])})
    merged_infeas = cgn.merge_nonlinear_cv_folds([
        _make_nonlinear_cv_fold(
            tmp_path, 0, tag="feas", feasible=True,
            full_tiva_ids=[1, 11], full_sevo_ids=[101, 111], ho_tiva_ids=[1], ho_sevo_ids=[101], fingerprint="fp_feas",
        ),
        _make_nonlinear_cv_fold(
            tmp_path, 1, tag="feas", feasible=False,
            full_tiva_ids=[1, 11], full_sevo_ids=[101, 111], ho_tiva_ids=[11], ho_sevo_ids=[111], fingerprint="fp_feas",
        ),
    ])
    assert merged_infeas["all_folds_feasible"] is False
    assert merged_infeas["accepted"] is False


# VitalDB intubation fit tests -------------------------------------------------


def test_intubation_fit_anchor_interval_uses_onset_and_confirms_vent(monkeypatch: pytest.MonkeyPatch) -> None:
    """_estimate_anchor_interval computes anchor - onset (not anchor - drop) and _vent_anchor confirms TV/PPLAT."""
    tracks_by_key = {
        "insp_sevo": (np.array([450.0, 480.0, 520.0]), np.array([0.0, 1.5, 2.0])),
        "set_tv": (np.array([150.0, 500.0, 530.0]), np.array([0.5, 0.5, 0.5])),
        "tv": (np.array([150.0, 495.0, 505.0, 515.0]), np.array([40.0, 50.0, 480.0, 490.0])),
        "pplat": (np.array([150.0, 495.0, 505.0, 515.0]), np.array([2.0, 2.0, 14.0, 14.0])),
    }
    tracks = {
        "BIS/BIS": "bis",
        "Primus/INSP_SEVO": "insp_sevo",
        "Primus/SET_TV_L": "set_tv",
        "Primus/TV": "tv",
        "Primus/PPLAT_MBAR": "pplat",
    }
    assert vif._vent_anchor(tracks, tracks_by_key.__getitem__) == pytest.approx(504.0, abs=10.0)

    monkeypatch.setattr(vif, "numeric_track", tracks_by_key.__getitem__)
    monkeypatch.setattr(vif.vs, "bis_drop_time", lambda trk, *, track_loader=None: 380.0)
    monkeypatch.setattr(vif.vs, "bis_latency", lambda case, pat: 110.0)
    case = dict(age="50", weight="70", height="170", sex="M")
    pool = [("sevo", (case, tracks)) for _ in range(12)]
    est = vif._estimate_anchor_interval(pool)
    assert 195.0 <= est <= 210.0


@pytest.mark.invariant
def test_intubation_fit_cv_rejects_discrepancies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """vitaldb_intubation_fit.cv() rejects cohort, anchor, timing, NaN, duplicate, and measured-array mismatches."""
    monkeypatch.setattr(vif, "OUT_DIR", tmp_path)
    rows_a = [_make_intubation_row("tiva", i) for i in range(1, 21)] + [
        _make_intubation_row("sevo", i) for i in range(1, 21)
    ]
    (tmp_path / "cand_a.json").write_text(json.dumps({"anchor_interval": 201.9, "rows": rows_a}), encoding="utf-8")
    (tmp_path / "cand_bad_n.json").write_text(json.dumps({"anchor_interval": 201.9, "rows": rows_a[:-1]}), encoding="utf-8")
    (tmp_path / "cand_bad_anchor.json").write_text(json.dumps({"anchor_interval": 205.0, "rows": rows_a}), encoding="utf-8")

    row_extra_t = _make_intubation_row("tiva", 1, hr_t=[60.0, 90.0, 120.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0, 360.0, 390.0])
    (tmp_path / "cand_bad_mask.json").write_text(
        json.dumps({"anchor_interval": 201.9, "rows": [row_extra_t, *rows_a[1:]]}), encoding="utf-8"
    )
    row_nan = _make_intubation_row("tiva", 1, hr_pred=[float("nan")] + [68.0] * 9)
    (tmp_path / "cand_bad_nan.json").write_text(
        json.dumps({"anchor_interval": 201.9, "rows": [row_nan, *rows_a[1:]]}), encoding="utf-8"
    )
    (tmp_path / "cand_bad_dup.json").write_text(
        json.dumps({"anchor_interval": 201.9, "rows": [*rows_a, rows_a[0]]}), encoding="utf-8"
    )
    row_cuff = _make_intubation_row("tiva", 1, cuff_map=[60.0, 82.0, 79.0])
    (tmp_path / "cand_bad_cuff.json").write_text(
        json.dumps({"anchor_interval": 201.9, "rows": [row_cuff, *rows_a[1:]]}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="cohort mismatch"):
        vif.cv(["cand_a", "cand_bad_n"])
    with pytest.raises(ValueError, match="anchor_interval mismatch"):
        vif.cv(["cand_a", "cand_bad_anchor"])
    with pytest.raises(ValueError, match="observation/timing mismatch"):
        vif.cv(["cand_a", "cand_bad_mask"])
    with pytest.raises(ValueError, match="Non-finite prediction"):
        vif.cv(["cand_bad_nan", "cand_a"])
    with pytest.raises(ValueError, match="Duplicate"):
        vif.cv(["cand_bad_dup", "cand_a"])
    with pytest.raises(ValueError, match=r"stop-rule|measured array"):
        vif.cv(["cand_a", "cand_bad_cuff"])


@pytest.mark.invariant
def test_intubation_fit_stratified_hr_diagnostics() -> None:
    """stratified_hr_diagnostics uses intub_rel cutoff, whitelists primus_set, and emits cross-tabs + denominators."""
    rows_basic = [_make_intubation_row("tiva", i, ett_source="set_peep") for i in range(1, 11)]
    diag = vif.stratified_hr_diagnostics(rows_basic, cohort="tiva", common_ids={1, 2, 3, 4}, counter_glitch_ids={5, 6})
    assert diag["all_untreated"]["n"] == 10
    assert set(diag["by_sex"].keys()) == {"F", "M"}
    assert set(diag["by_recovery_group"].keys()) == {"common", "counter_glitch", "other_added"}

    hr_t = np.arange(60.0, 605.0, 5.0).tolist()
    hr_rec_vals = [70.0 if t < 170.0 else (95.0 if t < 260.0 else 75.0) for t in hr_t]
    hr_pred_vals = [72.0 if t < 170.0 else (85.0 if t < 260.0 else 75.0) for t in hr_t]
    diag_rows = [
        _make_intubation_row(
            "tiva", 1, sex="F", has_art_mbp=True, art_mbp_first_sustained_rel=120.0,
            intub_rel=170.0, ett_rel=200.0, ett_source="primus_set",
            hr_t=hr_t, hr_rec=hr_rec_vals, hr_pred=hr_pred_vals,
        ),
        _make_intubation_row(
            "tiva", 2, sex="M", has_art_mbp=False, art_mbp_first_sustained_rel=None,
            intub_rel=210.0, ett_rel=210.0, ett_source="default",
            hr_t=hr_t, hr_rec=hr_rec_vals, hr_pred=hr_pred_vals,
        ),
    ]
    hd = vif.stratified_hr_diagnostics(diag_rows, cohort="tiva")
    assert hd["confirmed_ett_only"]["n"] == 1
    assert hd["default_timed_only"]["n"] == 1
    assert hd["confirmed_ett_only"]["pre_hr_err_bpm"] == pytest.approx(2.0, abs=0.05)
    assert "F_art_valid_before_10m" in hd["by_sex_x_art_timing"]
    assert "M_no_art_track" in hd["by_sex_x_art_timing"]

    # Endpoint-specific denominators & 3-way sex x ART x recovery cross-tab.
    hr_t_no_pre = np.arange(200.0, 560.0, 5.0).tolist()
    hr_t_full = np.arange(60.0, 560.0, 5.0).tolist()
    rows_denom = [
        _make_intubation_row(
            "tiva", 1, sex="F", has_art_mbp=True, art_mbp_first_sustained_rel=100.0,
            intub_rel=170.0, ett_rel=200.0, ett_source="primus_set",
            hr_t=hr_t_full, hr_rec=[70.0] * len(hr_t_full), hr_pred=[71.0] * len(hr_t_full),
        ),
        _make_intubation_row(
            "tiva", 2, sex="M", has_art_mbp=False, art_mbp_first_sustained_rel=None,
            intub_rel=170.0, ett_rel=200.0, ett_source="primus_set",
            hr_t=hr_t_no_pre, hr_rec=[75.0] * len(hr_t_no_pre), hr_pred=[72.0] * len(hr_t_no_pre),
        ),
    ]
    hd2 = vif.stratified_hr_diagnostics(rows_denom, cohort="tiva", common_ids={1}, counter_glitch_ids={2})
    assert hd2["all_untreated"]["n"] == 2
    assert hd2["all_untreated"]["n_pre_hr"] == 1
    assert hd2["all_untreated"]["n_peak"] == 2
    assert hd2["all_untreated"]["n_increment"] == 1
    assert "F_art_valid_before_10m_common" in hd2["by_sex_x_art_timing_x_recovery"]
    assert "M_no_art_track_counter_glitch" in hd2["by_sex_x_art_timing_x_recovery"]


# Archive provenance verification tests (self-contained synthetic tmp_path fixtures) --


def _make_vpc_window(n: int) -> dict[str, Any]:
    """Return a valid synthetic VPC window summary block with sample count `n`."""
    stats = {"p05": -30.0, "p25": -20.0, "p50": -12.0, "p75": -5.0, "p95": 4.0, "mean": -12.5, "sd": 9.0}
    return {
        "n": n,
        "observed": dict(stats),
        "typical": dict(stats),
        "iiv_pooled": dict(stats),
        "patient_50pi_coverage_pct": 50.0,
        "patient_90pi_coverage_pct": 90.0,
    }


def _synthetic_phase8_fixtures(
    tmp_path: Path, cur_fp: str, vp8: Any, *, exec_fp: str | None = None
) -> dict[str, Any]:
    """Build synthetic calibration_reference.json, baseline, manifest, and archive builder in `tmp_path`."""
    tiva_hash = "0123456789abcdef"
    eff_exec_fp = exec_fp if exec_fp is not None else vp8.compute_phase8_execution_fingerprint()
    cohort_prov = {
        "source_fingerprint": cur_fp,
        "tiva_n_retained": 945,
        "tiva_caseids_sha256": tiva_hash,
        "tiva_maint_n": 310,
        "tiva_maint_caseids_sha256": "1111222233334444",
        "sevo_n_retained": 120,
        "sevo_ind_caseids_sha256": "2222333344445555",
        "sevo_ext_n": 180,
        "sevo_caseids_sha256": "3333444455556666",
        "sevo_ext_maint_n": 95,
        "sevo_maint_caseids_sha256": "4444555566667777",
        "cmp_tiva_n": 945,
        "cmp_tiva_caseids_sha256": tiva_hash,
        "intubation_n_cases": 795,
        "intubation_caseids_sha256": "5555666677778888",
        "intubation_anchor_interval": 201.9,
    }
    ref_obj = {
        "reference_id": "synthetic_phase8_ref",
        "active_tiva_peak_30s_hr_bias": -9.90,
        "active_intubation_objective": 6.85,
        "cohort_provenance": cohort_prov,
    }
    ref_bytes = json.dumps(ref_obj, indent=2).encode("utf-8")
    ref_path = tmp_path / "calibration_reference.json"
    ref_path.write_bytes(ref_bytes)
    ref_sha = hashlib.sha256(ref_bytes).hexdigest()

    good_checks = [{"target": nm, "pass": True} for nm in sorted(vp8.EXPECTED_TARGET_SUITE_CHECKS)]
    good_base = {
        "reference_source": "calibration_reference.json",
        "reference_sha256": ref_sha,
        "active_tiva_peak_30s_hr_bias": -9.90,
        "active_intubation_objective": 6.85,
        "checks": good_checks,
        "stale_inputs": [],
        "intubation_stale": False,
        "provenance_mismatches": [],
        "cohort_provenance": dict(cohort_prov),
    }
    good_base_bytes = json.dumps(good_base).encode("utf-8")
    good_man = {
        "source_fingerprint": cur_fp,
        "phase8_execution_fingerprint": eff_exec_fp,
        "reference_file_sha256": ref_sha,
        "baseline_sha256": hashlib.sha256(good_base_bytes).hexdigest(),
        "core_only": False,
        "allow_target_suite_fail": False,
        "expected_vitaldb_reps": 100,
        "expected_mover_reps": 200,
    }

    def _build_tar(
        tar_name: str,
        baseline_bytes: bytes | None = good_base_bytes,
        manifest_bytes: bytes | None = None,
        *,
        include_outputs: bool = True,
        cmp_override: dict[str, Any] | None = None,
        vpc_override: dict[str, Any] | bytes | None = None,
        nn_override: dict[str, Any] | None = None,
        mover_induction_override: dict[str, Any] | None = None,
        etsevo_override: dict[str, Any] | None = None,
        exec_fp_override: str | None = None,
        core_only: bool = False,
    ) -> Path:
        if manifest_bytes is None:
            man = {
                **good_man,
                "core_only": core_only,
                "phase8_execution_fingerprint": exec_fp_override if exec_fp_override is not None else eff_exec_fp,
            }
            if baseline_bytes is not None:
                man["baseline_sha256"] = hashlib.sha256(baseline_bytes).hexdigest()
            manifest_bytes = json.dumps(man).encode("utf-8")

        st = tmp_path / f"stage_{tar_name}"
        for d in (
            "validation/vitaldb/results", "validation/mover/results", "validation/dose_i/results",
            "validation/comparison/results", "validation/calibration/results/phase6b",
            "validation/calibration/results/vitaldb_fit",
            "manuscript/data", "manuscript/figures", "logs",
        ):
            (st / d).mkdir(parents=True, exist_ok=True)
        (st / "validation/calibration/results/calibration_reference.json").write_text("TAMPERED", encoding="utf-8")
        (st / "validation/calibration/results/phase6b/keep.json").write_text("TAMPERED_P6B", encoding="utf-8")
        (st / "logs/status.txt").write_text("OK\n", encoding="utf-8")

        if include_outputs:
            req_list = list(vp8.REQUIRED_CORE_OUTPUTS) + ([] if core_only else list(vp8.REQUIRED_FULL_EXTRA_OUTPUTS))
            for rel in req_list:
                if rel.endswith(("target_suite_baseline.json", "phase8_manifest.json")):
                    continue
                p = st / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"imported": true}', encoding="utf-8")

            mi_obj = mover_induction_override if mover_induction_override is not None else {
                "counts": {"sevo": 539, "sevo_aline": 52, "tiva": 52, "etomidate": 44},
                "arms": {"tiva": {"n": 52}},
            }
            (st / "validation/mover/results/mover_induction.json").write_text(json.dumps(mi_obj), encoding="utf-8")

            et_obj = etsevo_override if etsevo_override is not None else {
                "generated": "2027-01-01",
                "cohorts": {
                    "mover_sevo_combined": {"n": 6498},
                    "mover_sevo_uptake": {"n": 140},
                    "vitaldb_tiva_induction": {"n": 945},
                    "vitaldb_tiva_open_supine": {"n": 310},
                },
            }
            (st / "manuscript/data/induction_etsevo_and_cohorts.json").write_text(json.dumps(et_obj), encoding="utf-8")

            cmp_obj = cmp_override if cmp_override is not None else {
                "caseids_sha256": tiva_hash,
                "models": {"anasim_default": {"n": 945, "read_sd": 12.32}},
            }
            (st / "validation/comparison/results/compare_vitaldb_tiva.json").write_text(
                json.dumps(cmp_obj), encoding="utf-8"
            )
            vpc_path = st / "validation/comparison/results/iiv_vpc.json"
            if isinstance(vpc_override, bytes):
                vpc_path.write_bytes(vpc_override)
            else:
                eff_tar_exec_fp = exec_fp_override if exec_fp_override is not None else eff_exec_fp
                vdb_wins = {w: _make_vpc_window(900) for w in vp8.EXPECTED_VITALDB_VPC_WINDOWS}
                mover_wins = {w: _make_vpc_window(48) for w in vp8.EXPECTED_MOVER_VPC_WINDOWS}
                vpc_obj = vpc_override if vpc_override is not None else {
                    "status": "complete",
                    "source_fingerprint": cur_fp,
                    "phase8_execution_fingerprint": eff_tar_exec_fp,
                    "residual_sd": 12.32,
                    "vitaldb_reps": 100,
                    "mover_reps": 200,
                    "vitaldb_tiva": {
                        "n_patients": 945,
                        "cohort_caseids_sha256": tiva_hash,
                        "source_fingerprint": cur_fp,
                        "phase8_execution_fingerprint": eff_tar_exec_fp,
                        "residual_sd": 12.32,
                        "reps": 100,
                        "windows": vdb_wins,
                    },
                    "mover_tiva": {
                        "n_patients": 52,
                        "cohort_logids_sha256": "0123456789abcdef",
                        "source_fingerprint": cur_fp,
                        "phase8_execution_fingerprint": eff_tar_exec_fp,
                        "mover_protocol": vp8.EXPECTED_MOVER_VPC_PROTOCOL,
                        "residual_sd": 12.32,
                        "reps": 200,
                        "windows": mover_wins,
                    },
                }
                vpc_path.write_text(json.dumps(vpc_obj), encoding="utf-8")
            nn_mover_wins = {w: _make_vpc_window(48) for w in vp8.EXPECTED_MOVER_VPC_WINDOWS}
            eff_nn_exec_fp = exec_fp_override if exec_fp_override is not None else eff_exec_fp
            nn_obj = nn_override if nn_override is not None else {
                "status": "complete",
                "source_fingerprint": cur_fp,
                "phase8_execution_fingerprint": eff_nn_exec_fp,
                "residual_sd": 0.0,
                "mover_reps": 200,
                "mover_tiva": {
                    "n_patients": 52,
                    "cohort_logids_sha256": "0123456789abcdef",
                    "source_fingerprint": cur_fp,
                    "phase8_execution_fingerprint": eff_nn_exec_fp,
                    "mover_protocol": vp8.EXPECTED_MOVER_VPC_PROTOCOL,
                    "residual_sd": 0.0,
                    "reps": 200,
                    "windows": nn_mover_wins,
                },
            }
            (st / "manuscript/data/iiv_mover_no_noise.json").write_text(json.dumps(nn_obj), encoding="utf-8")
        else:
            (st / "validation/vitaldb/results/vitaldb_tiva.json").write_text('{"imported": true}', encoding="utf-8")

        if baseline_bytes is not None:
            (st / "validation/calibration/results/target_suite_baseline.json").write_bytes(baseline_bytes)
        if manifest_bytes:
            (st / "validation/calibration/results/phase8_manifest.json").write_bytes(manifest_bytes)

        tp = tmp_path / f"{tar_name}.tar.gz"
        with tarfile.open(tp, "w:gz") as tf:
            for sub in ("validation", "manuscript", "logs"):
                tf.add(st / sub, arcname=sub)
        return tp

    return {
        "ref_path": ref_path,
        "ref_bytes": ref_bytes,
        "ref_sha": ref_sha,
        "cohort_prov": cohort_prov,
        "good_checks": good_checks,
        "good_base": good_base,
        "good_base_bytes": good_base_bytes,
        "good_man": good_man,
        "build_tar": _build_tar,
    }


@pytest.mark.invariant
def test_phase8_provenance_verify_archive_rejections_and_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In-process verify_phase8_provenance.verify_archive tests all rejection modes and valid full/core archives."""
    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / "hpc" / "hpc_scripts" / "verify_phase8_provenance.py").is_file():
        pytest.skip("hpc/hpc_scripts/verify_phase8_provenance.py absent")
    monkeypatch.syspath_prepend(str(repo_root / "hpc" / "hpc_scripts"))
    import verify_phase8_provenance as vp8  # type: ignore[import-not-found]

    cur_fp = ts.compute_source_fingerprint()
    fx = _synthetic_phase8_fixtures(tmp_path, cur_fp, vp8)
    ref_path: Path = fx["ref_path"]
    good_base: dict[str, Any] = fx["good_base"]
    good_base_bytes: bytes = fx["good_base_bytes"]
    good_man: dict[str, Any] = fx["good_man"]
    good_checks: list[dict[str, Any]] = fx["good_checks"]
    build_tar = fx["build_tar"]

    # 1. Valid full 100/200 archive passes.
    full_tar = build_tar("ok_full", core_only=False)
    ok_full = vp8.verify_archive(full_tar, ref_path=ref_path)
    assert ok_full["n_checks"] == 19 and ok_full["core_only"] is False

    # 2. Core-only archive fails without allow_core_only=True, and passes with allow_core_only=True.
    core_tar = build_tar("ok_core", core_only=True)
    with pytest.raises(ValueError, match="allow-core-only"):
        vp8.verify_archive(core_tar, ref_path=ref_path, allow_core_only=False)
    ok_core = vp8.verify_archive(core_tar, ref_path=ref_path, allow_core_only=True)
    assert ok_core["n_checks"] == 19 and ok_core["core_only"] is True

    # 3. Wrong source fingerprint -> rejected.
    bad_fp_base = json.dumps({**good_base, "cohort_provenance": {**fx["cohort_prov"], "source_fingerprint": "wrong_fp"}}).encode()
    bad_fp_man = json.dumps({**good_man, "source_fingerprint": "wrong_fp", "baseline_sha256": hashlib.sha256(bad_fp_base).hexdigest()}).encode()
    with pytest.raises(ValueError, match="source_fingerprint"):
        vp8.verify_archive(build_tar("bad_fp", bad_fp_base, bad_fp_man), ref_path=ref_path)

    # 4. Failed baseline (18/19) -> rejected.
    fail_checks = [{**c, "pass": i < 18} for i, c in enumerate(good_checks)]
    fail_base = json.dumps({**good_base, "checks": fail_checks}).encode()
    with pytest.raises(ValueError, match="guardrail"):
        vp8.verify_archive(build_tar("fail_18", fail_base), ref_path=ref_path)

    # 5. Missing baseline -> rejected.
    with pytest.raises(ValueError, match=r"missing .*target_suite_baseline"):
        vp8.verify_archive(build_tar("miss_base", None, json.dumps(good_man).encode()), ref_path=ref_path)

    # 6. 19 duplicate passing guardrails -> rejected.
    dup_base = json.dumps({**good_base, "checks": [{"target": "VitalDB TIVA overall MAP", "pass": True}] * 19}).encode()
    with pytest.raises(ValueError, match="duplicate guardrail"):
        vp8.verify_archive(build_tar("dup_19", dup_base), ref_path=ref_path)

    # 7. JSON null manifest -> rejected.
    with pytest.raises(ValueError, match="must be a JSON object"):
        vp8.verify_archive(build_tar("null_man", good_base_bytes, b"null"), ref_path=ref_path)

    # 8. Partial 511-patient VPC -> rejected.
    with pytest.raises(ValueError, match="status='partial'"):
        vp8.verify_archive(
            build_tar(
                "partial_vpc",
                vpc_override={
                    "status": "partial", "source_fingerprint": cur_fp, "residual_sd": 12.32, "vitaldb_reps": 100,
                    "vitaldb_tiva": {"n_patients": 511, "cohort_caseids_sha256": "oldhash", "source_fingerprint": cur_fp, "reps": 100},
                },
            ),
            ref_path=ref_path,
        )

    # 9. Missing external validation outputs -> rejected.
    with pytest.raises(ValueError, match=r"missing .*required Phase 8 output"):
        vp8.verify_archive(build_tar("no_ext", include_outputs=False), ref_path=ref_path)

    # 10. Mismatched MOVER noisy vs no-noise cohort hash -> rejected.
    with pytest.raises(ValueError, match="cohort_logids_sha256"):
        vp8.verify_archive(
            build_tar(
                "bad_nn",
                nn_override={
                    "status": "complete", "source_fingerprint": cur_fp, "residual_sd": 0.0, "mover_reps": 200,
                    "mover_tiva": {"n_patients": 52, "cohort_logids_sha256": "ffffffffffffffff", "reps": 200},
                },
            ),
            ref_path=ref_path,
        )

    # 11. Smoke 5/5 VPC reps -> rejected (expected 100/200).
    smoke_man = json.dumps({**good_man, "expected_vitaldb_reps": 5, "expected_mover_reps": 5}).encode()
    smoke_vpc = {
        "status": "complete", "source_fingerprint": cur_fp, "residual_sd": 12.32, "vitaldb_reps": 5, "mover_reps": 5,
        "vitaldb_tiva": {"n_patients": 945, "cohort_caseids_sha256": "0123456789abcdef", "source_fingerprint": cur_fp, "reps": 5},
        "mover_tiva": {"n_patients": 52, "cohort_logids_sha256": "0123456789abcdef", "source_fingerprint": cur_fp, "reps": 5},
    }
    with pytest.raises(ValueError, match="reps"):
        vp8.verify_archive(build_tar("smoke_reps", good_base_bytes, smoke_man, vpc_override=smoke_vpc), ref_path=ref_path)

    # 12. Omitted, NaN, and non-numeric string residual_sd -> rejected cleanly via ValueError.
    base_vpc_vdb: dict[str, Any] = {
        "n_patients": 945,
        "cohort_caseids_sha256": "0123456789abcdef",
        "source_fingerprint": cur_fp,
        "reps": 100,
    }
    base_vpc_mover: dict[str, Any] = {
        "n_patients": 52,
        "cohort_logids_sha256": "0123456789abcdef",
        "source_fingerprint": cur_fp,
        "reps": 200,
    }
    base_vpc: dict[str, Any] = {
        "status": "complete",
        "source_fingerprint": cur_fp,
        "vitaldb_reps": 100,
        "mover_reps": 200,
        "vitaldb_tiva": base_vpc_vdb,
        "mover_tiva": base_vpc_mover,
    }
    with pytest.raises(ValueError, match="residual_sd"):
        vp8.verify_archive(build_tar("omit_sd", vpc_override=base_vpc), ref_path=ref_path)
    with pytest.raises(ValueError, match="residual_sd"):
        vp8.verify_archive(build_tar("nan_sd", vpc_override=json.dumps({**base_vpc, "residual_sd": float("nan")}).encode()), ref_path=ref_path)
    with pytest.raises(ValueError, match="residual_sd"):
        vp8.verify_archive(build_tar("str_sd", vpc_override={**base_vpc, "residual_sd": "not_a_float"}), ref_path=ref_path)

    # 13. Non-numeric JSON fields in compare/VPC/manifest fail with Archive verification failed ValueError (no uncaught TypeError).
    bad_types_man = json.dumps({**good_man, "core_only": "false", "expected_vitaldb_reps": "hundred"}).encode()
    bad_types_cmp = {"caseids_sha256": "0123456789abcdef", "models": {"anasim_default": {"n": "many", "read_sd": "bad"}}}
    bad_types_vpc: dict[str, Any] = {
        **base_vpc,
        "residual_sd": 12.32,
        "vitaldb_tiva": {**base_vpc_vdb, "n_patients": "945x", "reps": "bad"},
        "mover_tiva": {**base_vpc_mover, "n_patients": None, "reps": True},
    }
    with pytest.raises(ValueError, match="Archive verification failed"):
        vp8.verify_archive(
            build_tar("bad_types", good_base_bytes, bad_types_man, cmp_override=bad_types_cmp, vpc_override=bad_types_vpc),
            ref_path=ref_path,
        )

    # 14. Inconsistent nested VPC fields (mismatched MOVER n_patients, non-zero nested noise-free residual_sd,
    #     stale nested fingerprints, wrong mover_protocol, or empty/missing windows) are rejected.
    cur_exec_fp = good_man["phase8_execution_fingerprint"]
    good_nn_mt: dict[str, Any] = {
        "n_patients": 52,
        "cohort_logids_sha256": "0123456789abcdef",
        "source_fingerprint": cur_fp,
        "phase8_execution_fingerprint": cur_exec_fp,
        "mover_protocol": vp8.EXPECTED_MOVER_VPC_PROTOCOL,
        "residual_sd": 0.0,
        "reps": 200,
        "windows": {w: _make_vpc_window(48) for w in vp8.EXPECTED_MOVER_VPC_WINDOWS},
    }
    for label, mt_patch, match_pat in (
        ("nn_n_mismatch", {"n_patients": 1}, "n_patients=1"),
        ("nn_nested_sd", {"residual_sd": 12.32}, r"mover_tiva residual_sd=12\.32"),
        ("nn_stale_fp", {"source_fingerprint": "stale_fp"}, "mover_tiva source_fingerprint"),
        ("nn_stale_exec_fp", {"phase8_execution_fingerprint": "stale_exec_fp"}, "mover_tiva phase8_execution_fingerprint"),
        ("nn_bad_proto", {"mover_protocol": "propofol_remi_only"}, "mover_tiva mover_protocol"),
        ("nn_miss_proto", {"mover_protocol": None}, "mover_tiva mover_protocol"),
        ("nn_empty_wins", {"windows": {}}, "missing non-empty windows"),
    ):
        nn_bad = {
            "status": "complete",
            "source_fingerprint": cur_fp,
            "phase8_execution_fingerprint": cur_exec_fp,
            "residual_sd": 0.0,
            "mover_reps": 200,
            "mover_tiva": {**good_nn_mt, **mt_patch},
        }
        with pytest.raises(ValueError, match=match_pat):
            vp8.verify_archive(build_tar(label, nn_override=nn_bad), ref_path=ref_path)

    # Also verify VitalDB nested residual_sd, execution_fingerprint, mover_protocol, and missing window rejections.
    vdb_good_wins = {w: _make_vpc_window(900) for w in vp8.EXPECTED_VITALDB_VPC_WINDOWS}
    vdb_base_vt: dict[str, Any] = {
        "n_patients": 945,
        "cohort_caseids_sha256": fx["cohort_prov"]["tiva_caseids_sha256"],
        "source_fingerprint": cur_fp,
        "phase8_execution_fingerprint": cur_exec_fp,
        "residual_sd": 12.32,
        "reps": 100,
        "windows": vdb_good_wins,
    }
    vdb_good_vpc: dict[str, Any] = {
        "status": "complete",
        "source_fingerprint": cur_fp,
        "phase8_execution_fingerprint": cur_exec_fp,
        "residual_sd": 12.32,
        "vitaldb_reps": 100,
        "mover_reps": 200,
        "vitaldb_tiva": vdb_base_vt,
        "mover_tiva": {**good_nn_mt, "residual_sd": 12.32},
    }
    for label, vpc_patch, match_pat in (
        ("vdb_nested_sd", {"vitaldb_tiva": {**vdb_base_vt, "residual_sd": 0.0}}, "vitaldb_tiva residual_sd"),
        (
            "vdb_bad_proto",
            {"mover_tiva": {**good_nn_mt, "residual_sd": 12.32, "mover_protocol": "propofol_remi_only"}},
            "iiv_vpc mover_tiva mover_protocol",
        ),
        (
            "vdb_bad_efp",
            {"phase8_execution_fingerprint": "0000stale0000exec000"},
            r"iiv_vpc\.json phase8_execution_fingerprint",
        ),
        (
            "vdb_nested_efp",
            {"vitaldb_tiva": {**vdb_base_vt, "phase8_execution_fingerprint": "0000stale0000exec000"}},
            "vitaldb_tiva phase8_execution_fingerprint",
        ),
        (
            "vdb_miss_win",
            {"vitaldb_tiva": {**vdb_base_vt, "windows": {k: v for k, v in vdb_good_wins.items() if k != "1-2 min"}}},
            "missing expected VPC window",
        ),
    ):
        with pytest.raises(ValueError, match=match_pat):
            vp8.verify_archive(build_tar(label, vpc_override={**vdb_good_vpc, **vpc_patch}), ref_path=ref_path)

    # 15. Hardened reference_sha256, active threshold, and intubation_anchor_interval checks.
    bad_ref_sha_base = json.dumps({**good_base, "reference_sha256": "0" * 64}).encode()
    with pytest.raises(ValueError, match="reference_sha256"):
        vp8.verify_archive(build_tar("bad_ref_sha", bad_ref_sha_base), ref_path=ref_path)

    bad_hr_thresh_base = json.dumps({**good_base, "active_tiva_peak_30s_hr_bias": -7.72}).encode()
    with pytest.raises(ValueError, match="active_tiva_peak_30s_hr_bias"):
        vp8.verify_archive(build_tar("bad_hr_thresh", bad_hr_thresh_base), ref_path=ref_path)

    bad_intub_obj_base = json.dumps({**good_base, "active_intubation_objective": 9.999}).encode()
    with pytest.raises(ValueError, match="active_intubation_objective"):
        vp8.verify_archive(build_tar("bad_intub_obj", bad_intub_obj_base), ref_path=ref_path)

    bad_anchor_base = json.dumps(
        {**good_base, "cohort_provenance": {**fx["cohort_prov"], "intubation_anchor_interval": 250.0}}
    ).encode()
    with pytest.raises(ValueError, match="intubation_anchor_interval"):
        vp8.verify_archive(build_tar("bad_anchor", bad_anchor_base), ref_path=ref_path)

    # Direct validate_baseline_dict unit checks for missing/tampered fields.
    ref_obj = json.loads(ref_path.read_text(encoding="utf-8"))
    assert vp8.validate_baseline_dict(
        {**good_base, "reference_sha256": None},
        ref_obj,
        expected_source_fingerprint=cur_fp,
        expected_ref_sha256=fx["ref_sha"],
    )
    assert vp8.validate_baseline_dict(
        {**good_base, "active_tiva_peak_30s_hr_bias": float("nan")},
        ref_obj,
        expected_source_fingerprint=cur_fp,
        expected_ref_sha256=fx["ref_sha"],
    )

    # 16. Missing or tampered phase8_execution_fingerprint in phase8_manifest.json -> rejected.
    bad_exec_man = json.dumps({**good_man, "phase8_execution_fingerprint": "0000tampered00001234"}).encode()
    with pytest.raises(ValueError, match="phase8_execution_fingerprint"):
        vp8.verify_archive(build_tar("bad_exec_fp", good_base_bytes, bad_exec_man), ref_path=ref_path)

    miss_exec_man = json.dumps({k: v for k, v in good_man.items() if k != "phase8_execution_fingerprint"}).encode()
    with pytest.raises(ValueError, match="phase8_execution_fingerprint"):
        vp8.verify_archive(build_tar("miss_exec_fp", good_base_bytes, miss_exec_man), ref_path=ref_path)

    # 17. Unmerged external_cohorts_pending=True or missing external cohorts in induction_etsevo_and_cohorts.json -> rejected.
    with pytest.raises(ValueError, match="external_cohorts_pending"):
        vp8.verify_archive(
            build_tar(
                "pending_etsevo",
                etsevo_override={
                    "external_cohorts_pending": True,
                    "cohorts": {"mover_sevo_combined": {"n": 6498}},
                },
            ),
            ref_path=ref_path,
        )
    with pytest.raises(ValueError, match=r"missing cohorts\.mover_sevo_uptake"):
        vp8.verify_archive(
            build_tar(
                "missing_ext_cohort",
                etsevo_override={
                    "cohorts": {
                        "mover_sevo_combined": {"n": 6498},
                        "vitaldb_tiva_induction": {"n": 945},
                        "vitaldb_tiva_open_supine": {"n": 310},
                    },
                },
            ),
            ref_path=ref_path,
        )

    # 18. Mismatched MOVER VPC n_patients vs mover_induction.json TIVA n -> rejected,
    #     and verify_phase8_provenance delegates execution fingerprinting to validation.stats.
    with pytest.raises(ValueError, match=r"mover_induction\.json TIVA n=49"):
        vp8.verify_archive(
            build_tar(
                "mover_n_mismatch",
                mover_induction_override={"counts": {"tiva": 49}, "arms": {"tiva": {"n": 49}}},
            ),
            ref_path=ref_path,
        )
    assert vp8.compute_phase8_execution_fingerprint(repo_root) == val_stats.compute_phase8_execution_fingerprint(repo_root)


@pytest.mark.invariant
def test_phase8_provenance_importer_shell_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lightweight shell integration checks for hpc/import_minerva_results.sh using synthetic tmp_path fixtures."""
    repo_root = Path(__file__).resolve().parents[1]
    importer_src = repo_root / "hpc" / "import_minerva_results.sh"
    verifier_src = repo_root / "hpc" / "hpc_scripts" / "verify_phase8_provenance.py"
    if not importer_src.is_file():
        pytest.skip("hpc/import_minerva_results.sh absent")

    monkeypatch.syspath_prepend(str(repo_root / "hpc" / "hpc_scripts"))
    import verify_phase8_provenance as vp8

    cur_fp = ts.compute_source_fingerprint()
    fx = _synthetic_phase8_fixtures(tmp_path, cur_fp, vp8)
    ref_bytes: bytes = fx["ref_bytes"]
    build_tar = fx["build_tar"]
    active_venv = Path(sys.executable).parent.parent

    def _setup_sandbox(name: str) -> Path:
        root = tmp_path / name
        (root / "hpc" / "hpc_scripts").mkdir(parents=True)
        shutil.copy2(importer_src, root / "hpc" / "import_minerva_results.sh")
        shutil.copy2(verifier_src, root / "hpc" / "hpc_scripts" / "verify_phase8_provenance.py")
        (root / ".venv").symlink_to(active_venv)
        (root / "anasim").symlink_to(repo_root / "anasim")
        (root / "validation").mkdir()
        (root / "validation" / "__init__.py").write_text("", encoding="utf-8")
        (root / "validation" / "stats.py").symlink_to(repo_root / "validation" / "stats.py")
        for sub in ("calibration", "comparison", "vitaldb", "mover", "dose_i"):
            (root / "validation" / sub / "results").mkdir(parents=True)
        for rel_dir in ("calibration", "comparison", "vitaldb"):
            for pyf in (repo_root / "validation" / rel_dir).glob("*.py"):
                (root / "validation" / rel_dir / pyf.name).symlink_to(pyf)
        cal_res = root / "validation" / "calibration" / "results"
        (cal_res / "calibration_reference.json").write_bytes(ref_bytes)
        (cal_res / "vitaldb_bp_noise.json").write_text('{"synthetic": true}\n', encoding="utf-8")
        (cal_res / "vitaldb_art_sbp_residuals.npz").write_bytes(b"SYNTHETIC_NPZ")
        (cal_res / "phase6b").mkdir()
        (cal_res / "phase6b" / "keep.json").write_text("LOCAL_PHASE6B", encoding="utf-8")
        (cal_res / "target_suite_baseline.json").write_text("LOCAL_BASELINE", encoding="utf-8")
        (root / "manuscript" / "data").mkdir(parents=True)
        (root / "manuscript" / "figures").mkdir(parents=True)
        return root

    # 1. Fail-closed rejection (18/19 baseline -> nonzero exit, nothing extracted).
    sb_fail = _setup_sandbox("sb_fail")
    sb_exec_fp = vp8.compute_phase8_execution_fingerprint(sb_fail)
    fail_checks = [{**c, "pass": i < 18} for i, c in enumerate(fx["good_checks"])]
    fail_base = json.dumps({**fx["good_base"], "checks": fail_checks}).encode()
    fail_tar = build_tar("sh_fail", fail_base, exec_fp_override=sb_exec_fp)
    r_fail = subprocess.run(
        ["bash", str(sb_fail / "hpc/import_minerva_results.sh"), str(fail_tar)],
        capture_output=True, text=True, check=False,
    )
    assert r_fail.returncode != 0
    assert not (sb_fail / "validation/vitaldb/results/vitaldb_tiva.json").exists()

    # 2. --diagnostic mode extracts non-baseline outputs while preserving frozen files + local baseline.
    subprocess.run(
        ["bash", str(sb_fail / "hpc/import_minerva_results.sh"), "--diagnostic", str(fail_tar)],
        capture_output=True, text=True, check=True,
    )
    assert (sb_fail / "validation/vitaldb/results/vitaldb_tiva.json").exists()
    assert (sb_fail / "validation/calibration/results/target_suite_baseline.json").read_text(encoding="utf-8") == "LOCAL_BASELINE"
    assert (sb_fail / "validation/calibration/results/calibration_reference.json").read_bytes() == ref_bytes
    assert (sb_fail / "validation/calibration/results/phase6b/keep.json").read_text(encoding="utf-8") == "LOCAL_PHASE6B"

    # 3. Valid full archive passes and extracts vitaldb_ventilation.md while preserving frozen files.
    sb_full = _setup_sandbox("sb_full")
    ok_full_tar = build_tar("sh_full", core_only=False, exec_fp_override=vp8.compute_phase8_execution_fingerprint(sb_full))
    r_full = subprocess.run(
        ["bash", str(sb_full / "hpc/import_minerva_results.sh"), str(ok_full_tar)],
        capture_output=True, text=True, check=True,
    )
    assert "Verified archive" in r_full.stdout
    assert (sb_full / "validation/vitaldb/results/vitaldb_ventilation.md").exists()
    assert (sb_full / "validation/calibration/results/calibration_reference.json").read_bytes() == ref_bytes
    assert (sb_full / "validation/calibration/results/phase6b/keep.json").read_text(encoding="utf-8") == "LOCAL_PHASE6B"

    # 4. Core-only archive fails without --allow-core-only and passes with --allow-core-only.
    sb_core = _setup_sandbox("sb_core")
    ok_core_tar = build_tar("sh_core", core_only=True, exec_fp_override=vp8.compute_phase8_execution_fingerprint(sb_core))
    r_core_rej = subprocess.run(
        ["bash", str(sb_core / "hpc/import_minerva_results.sh"), str(ok_core_tar)],
        capture_output=True, text=True, check=False,
    )
    assert r_core_rej.returncode != 0
    assert not (sb_core / "validation/vitaldb/results/vitaldb_tiva.json").exists()

    r_core_ok = subprocess.run(
        ["bash", str(sb_core / "hpc/import_minerva_results.sh"), "--allow-core-only", str(ok_core_tar)],
        capture_output=True, text=True, check=True,
    )
    assert "Verified archive" in r_core_ok.stdout
    assert (sb_core / "validation/vitaldb/results/vitaldb_tiva.json").exists()
    assert json.loads((sb_core / "validation/calibration/results/target_suite_baseline.json").read_text(encoding="utf-8"))[
        "reference_source"
    ] == "calibration_reference.json"
    assert (sb_core / "validation/calibration/results/calibration_reference.json").read_bytes() == ref_bytes
    assert (sb_core / "validation/calibration/results/phase6b/keep.json").read_text(encoding="utf-8") == "LOCAL_PHASE6B"


# Shared validation.stats tests ------------------------------------------------


@pytest.mark.invariant
def test_phase8_execution_fingerprint_layout_parity_and_tamper_detection(tmp_path: Path) -> None:
    """compute_phase8_execution_fingerprint matches across local/Minerva layouts, ignores caches, and detects edits."""
    local_root = tmp_path / "fp_local"
    deployed_sim = tmp_path / "fp_deployed"
    deployed_root = deployed_sim / "AnaSim"
    for r_root, hpc_dir in (
        (local_root, local_root / "hpc" / "hpc_scripts"),
        (deployed_root, deployed_sim / "hpc_scripts"),
    ):
        (r_root / "anasim" / "core").mkdir(parents=True)
        (r_root / "anasim" / "core" / "engine.py").write_text("X = 1\n", encoding="utf-8")
        (r_root / "validation" / "comparison").mkdir(parents=True)
        (r_root / "validation" / "comparison" / "iiv_vpc.py").write_text("Y = 2\n", encoding="utf-8")
        (r_root / "manuscript" / "scripts").mkdir(parents=True)
        (r_root / "manuscript" / "scripts" / "build_figures.py").write_text("Z = 3\n", encoding="utf-8")
        (r_root / "tests").mkdir(parents=True)
        (r_root / "tests" / "intubation_replays.py").write_text("S = 4\n", encoding="utf-8")
        hpc_dir.mkdir(parents=True)
        (hpc_dir / "verify_phase8_provenance.py").write_text("# verifier\n", encoding="utf-8")
        (hpc_dir / "run_stage.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        cal_r = r_root / "validation" / "calibration" / "results"
        cal_r.mkdir(parents=True)
        (cal_r / "calibration_reference.json").write_text('{"v": 1}\n', encoding="utf-8")
    for ignored in (
        "validation/comparison/.venv/lib/pkg.py",
        "validation/comparison/.external/PAS/pas.py",
        "validation/vitaldb/.vitaldb_cache/tmp.py",
        "validation/vitaldb/results/gen.py",
    ):
        ip = local_root / ignored
        ip.parent.mkdir(parents=True, exist_ok=True)
        ip.write_text("# ignored\n", encoding="utf-8")

    fp_local = val_stats.compute_phase8_execution_fingerprint(local_root)
    fp_deployed = val_stats.compute_phase8_execution_fingerprint(deployed_root)
    assert len(fp_local) == 20 and fp_local == fp_deployed

    (deployed_sim / "hpc_scripts" / "run_stage.sh").write_text("#!/usr/bin/env bash\necho edited\n", encoding="utf-8")
    assert val_stats.compute_phase8_execution_fingerprint(deployed_root) != fp_local

    (local_root / "tests" / "intubation_replays.py").write_text("S = 99\n", encoding="utf-8")
    assert val_stats.compute_phase8_execution_fingerprint(local_root) != fp_local


@pytest.mark.invariant
def test_validation_stats_json_sanitization_mean_ci_and_thermal_immutability(tmp_path: Path) -> None:
    """validation.stats sanitizes NumPy/NaN values, rejects invalid mean_ci stat, and avoids patient mutation."""
    payload = {
        "flag": np.bool_(True),
        "count": np.int64(7),
        "val": np.float64(3.25),
        "nan_v": float("nan"),
        "inf_v": float("inf"),
        "ninf_v": float("-inf"),
        "arr": np.array([1.0, float("nan"), 2.5]),
        "nested": {"tup": (np.int32(2), np.float32("nan"))},
    }
    clean = val_stats.sanitize_json(payload)
    assert clean == {
        "flag": True,
        "count": 7,
        "val": 3.25,
        "nan_v": None,
        "inf_v": None,
        "ninf_v": None,
        "arr": [1.0, None, 2.5],
        "nested": {"tup": [2, None]},
    }
    out_path = tmp_path / "strict.json"
    val_stats.write_json_atomic(out_path, payload)
    raw = out_path.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    assert json.loads(raw) == clean

    med, lo, hi = val_stats.mean_ci([1.0, 2.0, 3.0, 100.0], n_boot=200, seed=1, stat="median")
    assert med == pytest.approx(2.5) and lo <= med <= hi
    with pytest.raises(ValueError, match="stat must be"):
        val_stats.mean_ci([1.0, 2.0, 3.0], stat="mode")

    patient = Patient(age=50.0, weight=70.0, height=170.0, sex="male", baseline_temp=37.2)
    d30, d60 = val_stats.simulate_thermal_response(
        patient,
        t0=36.1,
        elapsed_since_ind_s=600.0,
        fluid_ml_hr=400.0,
        active_warming=False,
        horizons_min=(30, 60),
    )
    assert patient.baseline_temp == pytest.approx(37.2)
    assert math.isfinite(d30) and math.isfinite(d60) and d60 < d30 < 0.0
