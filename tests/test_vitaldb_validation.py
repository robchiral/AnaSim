"""VitalDB cohort rules, preop-lab mapping, syringe resets, CV splits, ventilation, labs, PEEP, and replay transitions."""

from __future__ import annotations

import gzip
import importlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from anasim.core import engine as engine_mod
from anasim.core import runtime as rt
from anasim.core.constants import MAX_SIMULATION_TIME_S
from anasim.core.state import SimulationConfig
from anasim.monitors.capno import Capnograph
from validation.vitaldb import (
    vitaldb_anesthetics,
    vitaldb_labs,
    vitaldb_peep,
    vitaldb_pulse_pressure,
    vitaldb_sevo,
    vitaldb_sevo_bis,
    vitaldb_temperature,
    vitaldb_tiva,
    vitaldb_ventilation,
)
from validation.vitaldb.vitaldb_data import (
    CM_PER_MBAR,
    WAVE_DT,
    Excluded,
    delivered_volume,
    has_plausible_creatinine,
    is_cached_file,
    is_track_cached,
    kfold_splits,
    load_track,
    numeric_track,
    pack_track_cache,
    patient_from_case,
    time_grid,
)
from validation.vitaldb.vitaldb_replay import (
    TIVA_TRACKS,
    RecordedSevo,
    check_induction_volume_integrity,
    cv_grid_lines,
    cv_hemodynamic_grid,
    cv_stability_lines,
    delivery,
    has_desflurane,
    induction_ventilation_profile,
    pre_anesthetic_baseline,
    readings,
    replay_propofol,
    run_hemodynamic_replay,
    step_headless,
    surgery_subgroup_table_lines,
    unwrap_syringe_volume,
)


@pytest.fixture
def comparison() -> Any:
    return vitaldb_anesthetics


@pytest.fixture
def case() -> dict[str, str]:
    return dict(age="40", weight="70", height="170", sex="M", opstart="600", opend="1500")


def test_patient_from_case_accepts_expanded_domain_and_wires_preop_labs(
    comparison: Any, case: dict[str, str]
) -> None:
    # Obesity and older adults within AnaSim's domain are accepted.
    obese = comparison.patient_for({**case, "weight": "110", "height": "190"})
    assert obese.weight == pytest.approx(110.0)
    obese2 = comparison.patient_for({**case, "weight": "100", "height": "170", "age": "82"})
    assert obese2.age == pytest.approx(82.0)

    # Valid preop Hb and creatinine map to baseline_hb and Cockcroft-Gault CrCl.
    with_labs = comparison.patient_for({**case, "preop_hb": "9.4", "preop_cr": "2.4"})
    assert with_labs.baseline_hb == pytest.approx(9.4)
    assert with_labs.creatinine_clearance_ml_min is not None
    assert with_labs.creatinine_clearance_ml_min < 50.0
    assert with_labs.renal_function < 0.5

    # Implausible creatinine outliers are ignored rather than crashing.
    assert has_plausible_creatinine({**case, "preop_cr": "2.4"})
    assert not has_plausible_creatinine({**case, "preop_cr": "0.05"})
    bad_cr = comparison.patient_for({**case, "preop_cr": "0.05"})
    assert bad_cr.creatinine_clearance_ml_min is None

    # Out-of-domain demographics or hemoglobin are rejected.
    with pytest.raises(comparison.Excluded, match="simulator patient domain"):
        comparison.patient_for({**case, "age": "90"})
    with pytest.raises(comparison.Excluded, match="preop hemoglobin"):
        comparison.patient_for({**case, "preop_hb": "4.5"})


@pytest.mark.invariant
def test_vitaldb_data_time_grid_strict_monotonicity() -> None:
    """time_grid produces strictly increasing endpoints across tricky floating-point spans."""
    for start, end, dt in (
        (0.0, 0.3, 0.1),
        (0.1, 0.7, 0.1),
        (100.0, 100.3, 0.1),
        (100.0, 100.0 + 1e-11, 1.0),
        (1000.0, 1000.0 + 1e-11, 0.1),
        (1234.567, 1235.567, 1.0),
        (1234.567, 1234.967, 0.1),
    ):
        grid = time_grid(start, end, dt)
        assert grid[0] == pytest.approx(start, abs=0.0)
        assert grid[-1] == pytest.approx(end, abs=0.0)
        assert np.all(np.diff(grid) > 0.0)


@pytest.mark.invariant
def test_kfold_splits_preserve_subject_groups_and_stratification() -> None:
    items = [{"id": i, "subjectid": i // 2, "stratum": (i // 2) % 3} for i in range(60)]
    splits = kfold_splits(
        items,
        n_folds=5,
        seed=42,
        group_key=lambda x: x["subjectid"],
        strata=lambda x: x["stratum"],
    )
    assert len(splits) == 5
    seen_val: list[int] = []
    for train_idx, val_idx in splits:
        train_subjs = {items[i]["subjectid"] for i in train_idx}
        val_subjs = {items[i]["subjectid"] for i in val_idx}
        assert train_subjs.isdisjoint(val_subjs)
        assert len(train_idx) + len(val_idx) == len(items)
        # 30 subjects split evenly across 3 strata and 5 folds -> 2 subjects (4 items) per stratum per fold.
        assert Counter(items[i]["stratum"] for i in val_idx) == {0: 4, 1: 4, 2: 4}
        seen_val.extend(val_idx)
    assert sorted(seen_val) == list(range(len(items)))


def test_cv_hemodynamic_grid_selects_best_override_out_of_fold() -> None:
    def make_rows(offset: float, *, spike_subjs: set[int] | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i in range(40):
            subj = i // 2
            err = offset + ((subj % 5) - 2) * 0.4
            if spike_subjs and subj in spike_subjs:
                err += 12.0
            rows.append({
                "caseid": i,
                "subjectid": subj,
                "age": 35.0 + (subj % 4) * 12.0,
                "treated": bool(subj % 2),
                "hypertensive": bool(subj % 3 == 0),
                "primary": {
                    "stopped": False,
                    "stats": [[3, 3.0 * err, 3.0 * (err**2 + 1.0)], [0, 0.0, 0.0]],
                },
            })
        return rows

    res = cv_hemodynamic_grid(
        [
            ({"scale": 0.8}, make_rows(-6.0)),
            ({"scale": 1.0}, make_rows(0.2)),
            ({"scale": 1.1}, make_rows(0.0, spike_subjs={0, 1, 2, 3})),
            ({"scale": 1.2}, make_rows(5.5)),
        ],
        n_folds=5,
        seed=7,
    )
    assert res["n_cases"] == 40
    assert res["best_full"]["override"] == {"scale": 1.0}
    assert all(fc["override"] == {"scale": 1.0} for fc in res["fold_choices"])
    assert abs(res["oof_mean"] - 0.2) < 0.5

    grid_md = "\n".join(cv_grid_lines(res))
    assert "Cross-validated parameter grid" in grid_md
    assert '"scale": 1.0' in grid_md
    assert cv_grid_lines(None) == []
    assert cv_stability_lines(None) == []


@pytest.mark.invariant
def test_ventilation_capnograph_helper_avoids_class_mutation() -> None:
    orig_tau = Capnograph.ANALYZER_TAU
    orig_vol = Capnograph.PHASE_II_VOLUME
    default_capno = Capnograph(0.15)
    calibrated = vitaldb_ventilation._make_capnograph(0.15, {"ANALYZER_TAU": 0.09, "PHASE_II_VOLUME": 0.20})
    assert calibrated.ANALYZER_TAU == pytest.approx(0.09)
    assert calibrated.PHASE_II_VOLUME == pytest.approx(0.20)
    assert Capnograph.ANALYZER_TAU == orig_tau
    assert Capnograph.PHASE_II_VOLUME == orig_vol

    for capno in (default_capno, calibrated):
        capno.step(1.0, 0.50, 38.0)
        for _ in range(5):
            capno.step(0.05, -0.025, 38.0)
    assert calibrated.co2 > default_capno.co2 > 0.0


@pytest.mark.invariant
def test_vitaldb_ventilation_nan_settings_compliance_pcv_and_rise_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify window_settings NaN filtering, simultaneous compliance, pcv_rise_time VCV rejection, and rise_10_90 safety."""
    # 1. window_settings filters NaN so NaN cannot bypass np.ptp setting-constancy checks.
    t_s = np.array([100.0, 110.0, 120.0])
    nan_changed = {
        "rr": (t_s, np.array([12.0, float("nan"), 14.0])),
        "all_nan": (t_s, np.array([float("nan"), float("nan"), float("nan")])),
        "const_nan": (t_s, np.array([12.0, float("nan"), 12.0])),
    }
    monkeypatch.setattr(vitaldb_ventilation, "load_track", lambda tid, **kw: nan_changed[tid])
    assert vitaldb_ventilation.window_settings({"Primus/SET_RR_IPPV": "rr"}, ["Primus/SET_RR_IPPV"], 90.0, 130.0) is None
    assert vitaldb_ventilation.window_settings({"Primus/SET_RR_IPPV": "all_nan"}, ["Primus/SET_RR_IPPV"], 90.0, 130.0) is None
    ok_win = vitaldb_ventilation.window_settings({"Primus/SET_RR_IPPV": "const_nan"}, ["Primus/SET_RR_IPPV"], 90.0, 130.0)
    assert ok_win == {"SET_RR_IPPV": 12.0}

    # 2. Simultaneous compliance avoids Simpson-paradox mixing across ventilator setting changes.
    # 61 samples at 5-s grid over [600, 900]: EVERY sample has exact C = TV / ((PPLAT - PEEP)*CM) = 50.0,
    # while median(TV) / ((median(PPLAT) - median(PEEP))*CM) = 500 / (20 - 5) = 33.33.
    t_c = np.arange(600.0, 905.0, 5.0)
    tv_v = np.concatenate([np.full(21, 400.0), np.full(20, 500.0), np.full(20, 800.0)])
    peep_v = np.concatenate([np.full(21, 0.0), np.full(20, 10.0), np.full(20, 5.0)]) / CM_PER_MBAR
    pplat_v = np.concatenate([np.full(21, 8.0), np.full(20, 20.0), np.full(20, 21.0)]) / CM_PER_MBAR
    comp_tracks = {"tv": (t_c, tv_v), "pplat": (t_c, pplat_v), "peep": (t_c, peep_v)}
    comp_cases = [
        (
            {
                "caseid": str(i), "subjectid": str(i), "age": "50", "weight": "70", "height": "170",
                "sex": "M", "anestart": "0", "opstart": "900", "approach": "Open", "position": "Supine",
            },
            {"Primus/TV": "tv", "Primus/PPLAT_MBAR": "pplat", "Primus/PEEP_MBAR": "peep"},
        )
        for i in (1, 2)
    ]
    monkeypatch.setattr(vitaldb_ventilation, "domain_cases", lambda *a, **kw: comp_cases)
    monkeypatch.setattr(vitaldb_ventilation, "numeric_track", lambda tid, **kw: comp_tracks[tid])
    monkeypatch.setattr(vitaldb_ventilation, "_compliance_sim_task", lambda args: 50.0)
    monkeypatch.setattr(vitaldb_ventilation, "_aeration_mechanics_task", lambda args: (50.0, 10.0))
    comp_res = vitaldb_ventilation.compliance_by_patient(2, n_folds=2, seed=1, workers=1, executor=None)
    assert len(comp_res["by_peep"]["4-6"]) == 2
    assert comp_res["by_peep"]["4-6"][0] == pytest.approx(50.0, abs=1e-6)

    # 3. pcv_rise_time rejects VCV/AutoFlow windows with Primus/SET_TV_L > 0 while accepting true PCV.
    t_pcv_num = np.arange(540.0, 661.0, 5.0)
    t_pcv_wav = np.arange(540.0, 660.0, WAVE_DT)
    breath_t = t_pcv_wav % 5.0
    # Flat-topped PCV breath: PEEP=5, 0.25 s ramp to 20 cmH2O, held through Ti=1.6 s.
    p_cm = np.where(
        breath_t < 0.25,
        5.0 + 15.0 * (breath_t / 0.25),
        np.where(breath_t < 1.6, 20.0, 5.0),
    )
    p_mbar = p_cm / CM_PER_MBAR
    pcv_store = {
        "awp": (t_pcv_wav, p_mbar),
        "pinsp": (t_pcv_num, np.full_like(t_pcv_num, 15.0)),
        "rr": (t_pcv_num, np.full_like(t_pcv_num, 12.0)),
        "ti": (t_pcv_num, np.full_like(t_pcv_num, 1.6)),
        "tv_active": (t_pcv_num, np.full_like(t_pcv_num, 0.5)),
        "tv_zero": (t_pcv_num, np.zeros_like(t_pcv_num)),
    }
    pcv_cases = [
        (
            {"caseid": "10", "opstart": "0", "opend": "1200"},
            {"Primus/AWP": "awp", "Primus/SET_INSP_PRES": "pinsp", "Primus/SET_RR_IPPV": "rr", "Primus/SET_INSP_TM": "ti", "Primus/SET_TV_L": "tv_active"},
        ),
        (
            {"caseid": "11", "opstart": "0", "opend": "1200"},
            {"Primus/AWP": "awp", "Primus/SET_INSP_PRES": "pinsp", "Primus/SET_RR_IPPV": "rr", "Primus/SET_INSP_TM": "ti", "Primus/SET_TV_L": "tv_zero"},
        ),
    ]
    monkeypatch.setattr(vitaldb_ventilation, "domain_cases", lambda *a, **kw: pcv_cases)
    monkeypatch.setattr(vitaldb_ventilation, "load_track", lambda tid, **kw: pcv_store[tid])
    monkeypatch.setattr(vitaldb_ventilation, "_pool_map", lambda ex, fn, tasks, **kw: [(r, 0.2) for r in tasks])
    rec_rises, _ = vitaldb_ventilation.pcv_rise_time(max_cases=5, seed=1, executor=None)
    assert len(rec_rises) == 1  # VCV case 10 rejected, pure PCV case 11 accepted
    assert rec_rises[0] == pytest.approx(0.20, abs=0.04)

    # 4. rise_10_90 bounds safety on short/flat/non-crossing templates and accuracy on clean ramp.
    assert math.isnan(vitaldb_ventilation.rise_10_90(np.array([5.0, 6.0, 7.0]), 1.5))
    assert math.isnan(vitaldb_ventilation.rise_10_90(np.full(100, 5.0), 1.5))
    assert math.isnan(vitaldb_ventilation.rise_10_90(np.full(20, 10.0), 0.01))
    n_tpl = round(5.0 / WAVE_DT)
    t_ax = (np.arange(n_tpl) - vitaldb_ventilation.LEAD) * WAVE_DT
    ramp_tpl = np.where(t_ax <= 0.0, 5.0, np.where(t_ax < 0.25, 5.0 + 15.0 * t_ax / 0.25, np.where(t_ax < 1.6, 20.0, 5.0)))
    assert vitaldb_ventilation.rise_10_90(ramp_tpl, 1.6) == pytest.approx(0.20, abs=0.02)


@pytest.mark.parametrize(
    ("cohort", "case_overrides", "tracks", "expected"),
    [
        pytest.param(
            "vitaldb_sevo",
            {"weight": "115", "intraop_ppf": "180", "intraop_ftn": "100", "asa": "3", "preop_htn": "1"},
            {"Primus/INSP_SEVO": "1"},
            True,
            id="sevo_expanded",
        ),
        pytest.param(
            "vitaldb_tiva",
            {"weight": "115", "intraop_ppf": "0", "intraop_ftn": "0", "asa": "3", "preop_htn": "1"},
            {"Orchestra/RFTN20_RATE": "1"},
            True,
            id="tiva_expanded",
        ),
        pytest.param(
            "vitaldb_co",
            {},
            {
                "EV1000/CO": "1", "EV1000/SV": "2", "Solar8000/HR": "3", "Solar8000/NIBP_MBP": "4",
                "Primus/INSP_SEVO": "5", "Primus/EXP_SEVO": "6", "Primus/FIN2O": "7",
            },
            True,
            id="co_eligible",
        ),
        pytest.param(
            "vitaldb_co",
            {},
            {
                "EV1000/CO": "1", "EV1000/SV": "2", "Solar8000/HR": "3", "Solar8000/NIBP_MBP": "4",
                "Primus/INSP_SEVO": "5", "Primus/EXP_SEVO": "6", "Primus/FIN2O": "7",
                "Orchestra/NEPI_RATE": "8",
            },
            False,
            id="co_excludes_pressor",
        ),
        pytest.param(
            "vitaldb_tiva",
            {"lmasize": "4", "intraop_ppf": "0", "intraop_ftn": "0"},
            {"Orchestra/RFTN20_RATE": "1"},
            False,
            id="tiva_excludes_lma",
        ),
        pytest.param(
            "vitaldb_sevo",
            {"lmasize": "4"},
            {"Primus/INSP_SEVO": "1"},
            False,
            id="sevo_excludes_lma",
        ),
        pytest.param(
            "vitaldb_sevo_bis",
            {},
            {"Primus/EXP_SEVO": "1", "Primus/FIN2O": "2", "BIS/BIS": "3", "BIS/SQI": "4"},
            True,
            id="sevo_bis_eligible",
        ),
        pytest.param(
            "vitaldb_sevo_bis",
            {},
            {
                "Primus/EXP_SEVO": "1", "Primus/FIN2O": "2", "BIS/BIS": "3", "BIS/SQI": "4",
                "Orchestra/PPF20_RATE": "5",
            },
            False,
            id="sevo_bis_excludes_tiva",
        ),
    ],
)
def test_vitaldb_cohort_eligibility_screens(
    cohort: str, case_overrides: dict[str, str], tracks: dict[str, str], expected: bool
) -> None:
    mod = importlib.import_module(f"validation.vitaldb.{cohort}")
    base_case = {
        "weight": "70",
        "intraop_ppf": "120",
        "intraop_ftn": "100",
        "intraop_mdz": "0",
        "intraop_epi": "0",
        "intraop_rbc": "0",
        "intraop_ffp": "0",
        "intraop_ebl": "200",
        "asa": "2",
        "preop_htn": "0",
        **case_overrides,
    }
    assert bool(mod.eligible(base_case, tracks)) is expected


def test_recorded_sevo_updates_inspired_state_and_drives_uptake(engine_factory: Any, advance_time: Any) -> None:
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    engine.set_airway_mode("Mask")
    engine.set_fgf(6.0, 0.0)
    engine.give_drug_bolus("propofol", 150)
    engine.give_drug_bolus("roc", 60)
    advance_time(engine, 70, monitors=False)
    source = RecordedSevo(engine)
    source.fi_pct = 3.0
    engine.set_bag_mask_ventilation(True, rr=12, vt=0.30, p_max=20)
    advance_time(engine, 30, dt=0.5, monitors=False)
    s = engine.state
    lung = engine.pk_sevo.state.p_et * 100
    assert s.fi_sevo == 3.0
    assert 0 < s.et_sevo <= lung < s.fi_sevo
    assert s.et_mac == pytest.approx(s.et_sevo / engine.pk_sevo.mac_age_monitor)


@pytest.mark.invariant
def test_recorded_sevo_substep_guard_tracks_recorded_gradient(
    engine_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RecordedSevo substeps only when |recorded_fi - p_alv| > 0.015, not falsely when circuit fi_agent is 0."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    assert engine.pk_sevo._recorded_fi_agent is None
    engine.circuit.composition.fi_agent = 0.0
    engine.pk_sevo.state.p_alv = 0.020

    calls = 0
    orig_once = rt._step_simulation_once

    def _counting_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_once(*args, **kwargs)

    monkeypatch.setattr(rt, "_step_simulation_once", _counting_once)

    source = RecordedSevo(engine)
    # Steady state: recorded Fi=2.2% near p_alv=2.0% -> single 1-s step despite circuit fi_agent=0.
    source.fi_pct = 2.2
    step_headless(engine, 1.0)
    assert calls == 1

    # Steep wash-in jump: recorded Fi=5.0% vs p_alv~2.0% -> triggers 0.25-s substepping (4 calls).
    calls = 0
    source.fi_pct = 5.0
    step_headless(engine, 1.0)
    assert calls == 4


def test_vitaldb_tracks_zip_matches_loose_csvs_bit_for_bit(tmp_path: Path) -> None:
    """Packed tracks.zip matches loose gzipped CSVs bit-for-bit for numeric, waveform, and cache checks."""
    num_tid = "a" * 40
    wav_tid = "b" * 40
    num_csv = "Time,Value\n0.0,90.5\n5.0,88.0\n10.0,\n15.0,84.25\n"
    wav_csv = "Time,Value\n100.0,5.0\n,10.5\n,18.25\n,12.0\n105.0,6.0\n,14.0\n"
    (tmp_path / "cases.csv").write_text("caseid\n1\n", encoding="utf-8")
    (tmp_path / f"{num_tid}.csv").write_bytes(gzip.compress(num_csv.encode("utf-8")))
    (tmp_path / f"{wav_tid}.csv").write_bytes(gzip.compress(wav_csv.encode("utf-8")))

    ref_num = numeric_track(num_tid, cache=tmp_path)
    ref_wav = load_track(wav_tid, wave=True, cache=tmp_path)

    archive = pack_track_cache(cache=tmp_path, remove_csvs=True)
    assert archive == tmp_path / "tracks.zip"
    assert not (tmp_path / f"{num_tid}.csv").exists()
    assert not (tmp_path / f"{wav_tid}.csv").exists()

    assert is_cached_file("cases.csv", cache=tmp_path)
    assert is_cached_file(f"{num_tid}.csv", cache=tmp_path)
    assert is_track_cached(num_tid, cache=tmp_path)
    assert is_track_cached(wav_tid, cache=tmp_path)
    assert not is_track_cached("c" * 40, cache=tmp_path)

    got_num = numeric_track(num_tid, cache=tmp_path)
    got_wav = load_track(wav_tid, wave=True, cache=tmp_path)
    np.testing.assert_array_equal(got_num[0], ref_num[0])
    np.testing.assert_array_equal(got_num[1], ref_num[1])
    np.testing.assert_array_equal(got_wav[0], ref_wav[0])
    np.testing.assert_array_equal(got_wav[1], ref_wav[1])

    zstd_dir = tmp_path / "zstd_cache"
    zstd_dir.mkdir()
    (zstd_dir / f"{num_tid}.csv").write_bytes(gzip.compress(num_csv.encode("utf-8")))
    (zstd_dir / f"{wav_tid}.csv").write_bytes(gzip.compress(wav_csv.encode("utf-8")))
    if sys.version_info >= (3, 14) or importlib.util.find_spec("zstandard") is not None:
        pack_track_cache(cache=zstd_dir, remove_csvs=True, zstd_level=9, workers=1)
        z_num = numeric_track(num_tid, cache=zstd_dir)
        z_wav = load_track(wav_tid, wave=True, cache=zstd_dir)
        np.testing.assert_array_equal(z_num[0], ref_num[0])
        np.testing.assert_array_equal(z_num[1], ref_num[1])
        np.testing.assert_array_equal(z_wav[0], ref_wav[0])
        np.testing.assert_array_equal(z_wav[1], ref_wav[1])
    else:
        with pytest.raises(RuntimeError, match="zstandard"):
            pack_track_cache(cache=zstd_dir, remove_csvs=True, zstd_level=9, workers=1)


def test_hemodynamic_replay_injects_inspired_sevoflurane() -> None:
    case = dict(
        age="45", weight="70", height="170", sex="M",
        anestart="0", aneend="3600", intraop_crystalloid="0", intraop_colloid="0",
    )
    patient = patient_from_case(case)
    grid = np.arange(0.0, 301.0, 1.0)
    propofol_mg_s = np.where(grid[:-1] < 20.0, 7.0, 0.0)
    remi_ug_s = np.zeros(len(grid) - 1)
    inspired = np.where(grid >= 90.0, 2.5, 0.0)
    out = run_hemodynamic_replay(
        case, patient, grid, onset=0.0, events=[],
        propofol_mg_s=propofol_mg_s, remi_ug_s=remi_ug_s, inspired_sevo=inspired,
    )
    assert out[-1, 2] > 1.2  # et_sevo (%) rises cleanly under injected FiSevo 2.5%


@pytest.mark.invariant
def test_step_headless_matches_full_engine_step(engine_factory: Any) -> None:
    """Headless stepping matches full-monitor engine.step bit-for-bit on MAP, HR, EtSevo, and BIS."""
    eng_full = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=45, weight=70, height=170, sex="male",
    )
    eng_fast = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=45, weight=70, height=170, sex="male",
    )
    for eng in (eng_full, eng_fast):
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(6.0, 0.0)
        eng.set_vaporizer(4.0)
        eng.give_drug_bolus("propofol", 120.0)
        eng.give_drug_bolus("roc", 50.0)
    for _ in range(40):
        eng_full.step(1.0)
        step_headless(eng_fast, 1.0)
    assert eng_full.state.et_sevo > 0.5
    assert eng_fast.state.map == pytest.approx(eng_full.state.map, abs=1e-9)
    assert eng_fast.state.hr == pytest.approx(eng_full.state.hr, abs=1e-9)
    assert eng_fast.state.et_sevo == pytest.approx(eng_full.state.et_sevo, abs=1e-9)
    assert eng_fast.state.bis == pytest.approx(eng_full.state.bis, abs=1e-9)


def test_hemodynamic_replay_vasopressors_and_extra_outputs() -> None:
    case = dict(
        age="50", weight="70", height="170", sex="M",
        anestart="0", aneend="3600", intraop_crystalloid="0", intraop_colloid="0",
    )
    patient = patient_from_case(case)
    grid = np.arange(0.0, 241.0, 1.0)
    propofol_mg_s = np.where(grid[:-1] < 20.0, 7.0, 0.08)
    remi_ug_s = np.full(len(grid) - 1, 0.1)
    base = run_hemodynamic_replay(
        case, patient, grid, onset=0.0, events=[],
        propofol_mg_s=propofol_mg_s, remi_ug_s=remi_ug_s, extra_outputs=True,
    )
    with_pe = run_hemodynamic_replay(
        case, patient, grid, onset=0.0, events=[],
        propofol_mg_s=propofol_mg_s, remi_ug_s=remi_ug_s,
        vasopressor_ug_s={"phenyl": np.where(grid[:-1] >= 120.0, 0.8, 0.0)},
        extra_outputs=True,
    )
    assert base.shape == (len(grid), 7)
    assert with_pe[-1, 0] > base[-1, 0] + 5.0  # phenylephrine raises MAP
    assert with_pe[-1, 5] > base[-1, 5]        # and raises SVR (column 5)
    assert base[-1, 3] > 1.5 and base[-1, 4] > 20.0  # CO and SV populated


def test_vitaldb_replay_has_desflurane_exclusion() -> None:
    """has_desflurane flags Primus/INSP_DES or Primus/EXP_DES > 0.5% inside [start, end] or held <= 30 s prior."""
    t = np.array([0.0, 100.0, 200.0, 300.0])
    store = {
        "zero": (t, np.zeros_like(t)),
        "low": (t, np.array([0.0, 0.3, 0.5, 0.2])),
        "insp_hi": (t, np.array([0.0, 0.0, 4.0, 0.0])),
        "exp_hi": (t, np.array([0.0, 0.0, 0.0, 2.5])),
        "pre_held": (np.array([80.0, 400.0]), np.array([3.0, 0.0])),
    }
    assert not has_desflurane({"Primus/INSP_DES": "zero", "Primus/EXP_DES": "low"}, 50.0, 300.0, track_loader=store.__getitem__)
    assert has_desflurane({"Primus/INSP_DES": "insp_hi"}, 50.0, 300.0, track_loader=store.__getitem__)
    assert has_desflurane({"Primus/EXP_DES": "exp_hi"}, 50.0, 300.0, track_loader=store.__getitem__)
    assert has_desflurane({"Primus/INSP_DES": "pre_held"}, 100.0, 300.0, track_loader=store.__getitem__)
    assert not has_desflurane({"Primus/INSP_DES": "pre_held"}, 150.0, 300.0, track_loader=store.__getitem__)


def test_surgery_subgroup_table_lines() -> None:
    rows = [
        {"procedure": "Open, supine", "maintenance": {"map": 1.0, "hr": 0.5}},
        {"procedure": "Open, supine", "maintenance": {"map": 0.5, "hr": 0.0}},
        {"procedure": "Open, supine", "maintenance": {"map": -0.5, "hr": -0.5}},
        {"procedure": "Laparoscopic or robotic, supine", "maintenance": {"map": -6.0, "hr": -4.0}},
        {"procedure": "Laparoscopic or robotic, supine", "maintenance": {"map": -7.0, "hr": -3.0}},
        {"procedure": "Laparoscopic or robotic, supine", "maintenance": {"map": -5.0, "hr": -5.0}},
        {"procedure": "Other positions", "maintenance": {"map": 2.0, "hr": 1.0}},
        {"procedure": "Other positions", "maintenance": {"map": 1.5, "hr": 0.5}},
        {"procedure": "Other positions", "maintenance": {"map": 2.5, "hr": 1.5}},
    ]
    md = "\n".join(surgery_subgroup_table_lines(rows, np.random.default_rng(1)))
    assert "| All without vasoactive drugs | 9 | -1.2 (" in md
    assert "| Open, supine | 3 | 0.3 (" in md
    assert "| Laparoscopic or robotic, supine | 3 | -6.0 (" in md
    assert "| Other positions | 3 | 2.0 (" in md
    assert "| -4.0 (" in md and "| 1.0 (" in md


def test_vitaldb_temperature_curve_helper() -> None:
    patient = patient_from_case(dict(age="50", weight="70", height="170", sex="M"))
    unw_d30, unw_d60 = vitaldb_temperature._simulate_thermal_curve(
        patient, t0=36.6, elapsed_since_ind_s=900.0, fluid_ml_hr=500.0, active_warming=False,
    )
    _wrm38_d30, wrm38_d60 = vitaldb_temperature._simulate_thermal_curve(
        patient, t0=36.6, elapsed_since_ind_s=900.0, fluid_ml_hr=500.0, active_warming=True, warmer_target_c=38.0,
    )
    _wrm43_d30, wrm43_d60 = vitaldb_temperature._simulate_thermal_curve(
        patient, t0=36.6, elapsed_since_ind_s=900.0, fluid_ml_hr=500.0, active_warming=True, warmer_target_c=43.0,
    )
    assert unw_d60 < unw_d30 < 0.0
    assert wrm38_d60 > unw_d60 + 0.3
    assert wrm43_d60 > wrm38_d60 + 0.15


def test_vitaldb_pulse_pressure_pre_induction_bp_helper() -> None:
    bp_tracks = {
        "Solar8000/NIBP_SBP": (np.array([200.0, 550.0, 700.0]), np.array([120.0, 132.0, 140.0])),
        "Solar8000/NIBP_DBP": (np.array([200.0, 550.0, 700.0]), np.array([70.0, 76.0, 80.0])),
        "Solar8000/NIBP_MBP": (np.array([200.0, 550.0, 700.0]), np.array([86.0, 95.0, 100.0])),
        "Solar8000/HR": (np.array([500.0, 540.0, 580.0]), np.array([68.0, 72.0, 74.0])),
    }
    bp_map = {k: k for k in bp_tracks}
    assert vitaldb_pulse_pressure._pre_induction_bp(bp_map, 600.0, bp_tracks.__getitem__) == (
        132.0, 76.0, 95.0, 72.0,
    )
    narrow_tracks = {
        **bp_tracks,
        "Solar8000/NIBP_SBP": (np.array([550.0]), np.array([84.0])),
        "Solar8000/NIBP_DBP": (np.array([550.0]), np.array([76.0])),
    }
    assert vitaldb_pulse_pressure._pre_induction_bp(bp_map, 600.0, narrow_tracks.__getitem__) is None
    assert vitaldb_pulse_pressure._pre_induction_bp({"Solar8000/HR": "Solar8000/HR"}, 600.0, bp_tracks.__getitem__) is None


def test_vitaldb_labs_abg_panel_grouping_and_exclusions(tmp_path: Path) -> None:
    # Out-of-order labs.csv rows are sorted chronologically per case so the latest preop draw wins.
    order_dir = tmp_path / "order"
    order_dir.mkdir()
    (order_dir / "labs.csv").write_text(
        "caseid,dt,name,result\n"
        "101,-1000,gluc,95.0\n"
        "101,-500000,gluc,160.0\n"
        "101,1800,po2,210.0\n",
        encoding="utf-8",
    )
    loaded = vitaldb_labs.load_labs(order_dir, {101})
    preop_glus = [v for t, nm, v in loaded[101] if nm == "gluc" and t < 0.0]
    assert preop_glus[-1] == pytest.approx(95.0)

    sevo_case = dict(
        caseid="1", subjectid="1", age="55", weight="70", height="170", sex="M",
        asa="2", preop_htn="0", approach="Open", position="Supine",
        anestart="300", aneend="3900", opstart="600", opend="3600",
        intraop_ppf="120", intraop_ftn="100", intraop_mdz="0", intraop_epi="0",
        intraop_rbc="0", intraop_ffp="0", intraop_ebl="200",
    )
    labs_csv = tmp_path / "labs.csv"
    labs_csv.write_text(
        "caseid,dt,name,result\n"
        "1,100,po2,95\n"
        "1,1200,po2,220\n"
        "1,1200,pco2,38\n"
        "1,1200,ph,7.40\n"
        "1,1200,bad,not_a_number\n"
        "2,1200,po2,180\n",
        encoding="utf-8",
    )
    loaded = vitaldb_labs.load_labs(tmp_path, {1})
    assert set(loaded) == {1}
    panels = vitaldb_labs._group_abg_panels(loaded[1], opstart=600.0, opend=3600.0)
    assert panels == [(1200.0, {"po2": 220.0, "pco2": 38.0, "ph": 7.40})]

    no_abg = vitaldb_labs.evaluate((sevo_case, {}, [(100.0, "po2", 95.0)]), 1.0)
    assert no_abg["exclusion"] == "no intraoperative ABG panel"
    bad_abg = vitaldb_labs.evaluate(
        (sevo_case, {}, [(1200.0, "po2", 900.0), (1200.0, "pco2", 38.0), (1200.0, "ph", 7.40)]),
        1.0,
    )
    assert bad_abg["exclusion"] == "implausible ABG values"


@pytest.mark.invariant
def test_vitaldb_labs_vbg_screening_and_abg_cbc_exclusions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """VBG screening skips venous-like panels and advances to real ABG; compute_intraop_abg_cbc_bias honors exclusions."""
    t_arr = np.arange(0.0, 3601.0, 5.0)
    sample = np.arange(1020.0, 1201.0, 5.0)
    spo2_track = (t_arr, np.full_like(t_arr, 99.0))

    # 1. _is_suspected_vbg catches low SaO2 at FiO2 >= 50% and >= 5% SpO2-SaO2 discrepancy.
    assert vitaldb_labs._is_suspected_vbg({"sao2": 75.0}, 60.0, sample, None) is True
    assert vitaldb_labs._is_suspected_vbg({"sao2": 93.0}, 40.0, sample, spo2_track) is True
    assert vitaldb_labs._is_suspected_vbg({"sao2": 98.0}, 60.0, sample, spo2_track) is False

    # 2. evaluate() skips an early VBG panel at t=1200 s and evaluates the real ABG at t=1800 s.
    case_v = dict(
        caseid="5", subjectid="5", age="50", weight="70", height="170", sex="M",
        asa="2", preop_htn="0", approach="Open", position="Supine",
        anestart="300", aneend="3900", opstart="600", opend="3600",
        intraop_ppf="120", intraop_ftn="100", intraop_mdz="0", intraop_epi="0",
        intraop_rbc="0", intraop_ffp="0", intraop_ebl="0",
        intraop_crystalloid="500", intraop_colloid="0", preop_hb="13.5",
    )
    track_store = {
        "fio2": (t_arr, np.full_like(t_arr, 60.0)),
        "etco2": (t_arr, np.full_like(t_arr, 36.0)),
        "tv": (t_arr, np.full_like(t_arr, 500.0)),
        "rr": (t_arr, np.full_like(t_arr, 12.0)),
        "peep": (t_arr, np.full_like(t_arr, 5.0 / CM_PER_MBAR)),
        "spo2": spo2_track,
    }
    tracks = {
        "Primus/FIO2": "fio2", "Primus/ETCO2": "etco2", "Primus/TV": "tv",
        "Primus/RR_CO2": "rr", "Primus/PEEP_MBAR": "peep", "Solar8000/PLETH_SPO2": "spo2",
    }
    monkeypatch.setattr(vitaldb_labs, "numeric_track", track_store.__getitem__)

    vbg_only = [(1200.0, "po2", 45.0), (1200.0, "pco2", 44.0), (1200.0, "ph", 7.36), (1200.0, "sao2", 78.0)]
    r_vbg = vitaldb_labs.evaluate((case_v, tracks, vbg_only), 1.0)
    assert r_vbg["exclusion"] == "suspected venous blood gas"

    vbg_then_abg = [
        *vbg_only,
        (1800.0, "po2", 260.0), (1800.0, "pco2", 38.0), (1800.0, "ph", 7.40), (1800.0, "sao2", 99.0),
    ]
    r_abg = vitaldb_labs.evaluate((case_v, tracks, vbg_then_abg), 1.0)
    assert "exclusion" not in r_abg
    assert r_abg["obs_po2"] == pytest.approx(260.0)

    # 3. compute_intraop_abg_cbc_bias strictly excludes exclude_caseids and exclude_subjectids.
    (tmp_path / "cases.csv").write_text(
        "caseid,subjectid,anestart,aneend\n"
        "1,10,0,3600\n"
        "2,10,0,3600\n"
        "3,20,0,3600\n",
        encoding="utf-8",
    )
    (tmp_path / "labs.csv").write_text(
        "caseid,dt,name,result\n"
        "1,1000,po2,200\n1,1000,pco2,38\n1,1000,ph,7.40\n1,1000,hct,36.0\n1,1100,hb,11.0\n"
        "2,1000,po2,200\n2,1000,pco2,38\n2,1000,ph,7.40\n2,1000,hct,39.0\n2,1100,hb,12.5\n"
        "3,1000,po2,200\n3,1000,pco2,38\n3,1000,ph,7.40\n3,1000,hct,33.0\n3,1100,hb,11.0\n",
        encoding="utf-8",
    )
    all_b = vitaldb_labs.compute_intraop_abg_cbc_bias(tmp_path)
    assert all_b["n_cases"] == 3 and all_b["n_subjects"] == 2
    ex_cid = vitaldb_labs.compute_intraop_abg_cbc_bias(tmp_path, exclude_caseids={1})
    assert ex_cid["n_cases"] == 2 and ex_cid["n_subjects"] == 2
    ex_sid = vitaldb_labs.compute_intraop_abg_cbc_bias(tmp_path, exclude_subjectids={10})
    assert ex_sid["n_cases"] == 1 and ex_sid["n_subjects"] == 1
    assert ex_sid["pair_mean_g_dl"] == pytest.approx(0.0)


@pytest.mark.invariant
def test_vitaldb_peep_replay_step_positive_log_gain_both_directions() -> None:
    """replay_peep_step yields finite positive log_gain_per_cmh2o for both +5 and -5 cmH2O PEEP steps."""
    case = dict(age="52", weight="78", height="172", sex="M")
    low_peep = {"SET_INSP_TM": 1.6, "SET_RR_IPPV": 12.0, "TV": 500.0, "SET_INTER_PEEP": 0.0, "SET_INSP_PAUSE": 10.0}
    hi_peep = {**low_peep, "SET_INTER_PEEP": 5.0}

    up = vitaldb_peep.replay_peep_step(case, low_peep, hi_peep)
    down = vitaldb_peep.replay_peep_step(case, hi_peep, low_peep)
    for res in (up, down):
        assert math.isfinite(res["before_compliance"]) and res["before_compliance"] > 0.0
        assert math.isfinite(res["after_compliance"]) and res["after_compliance"] > 0.0
        assert math.isfinite(res["log_gain_per_cmh2o"]) and res["log_gain_per_cmh2o"] > 0.0
    assert up["after_compliance"] > up["before_compliance"]
    assert down["after_compliance"] < down["before_compliance"]


def tiva_recording() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    time = np.arange(2201, dtype=float)
    rate = np.where((time >= 60) & (time < 180), 500.0, np.where((time >= 180) & (time < 1500), 12.0, 0.0))
    volume = np.r_[0.0, np.cumsum(rate[:-1] / 3600.0)]
    series = {name: (time, np.zeros(len(time))) for name in TIVA_TRACKS}
    series["Orchestra/PPF20_RATE"] = time, rate
    series["Orchestra/PPF20_VOL"] = time, volume
    series["Orchestra/RFTN20_RATE"] = time, np.where(time >= 60, 10.0, 0.0)
    series["BIS/BIS"] = time, np.where(time < 60, 90.0, 40.0)
    series["BIS/SQI"] = time, np.where((time >= 800) & (time < 850), 0.0, 100.0)
    return series


def test_propofol_replay_preserves_delivered_dose_and_handles_syringe_reset(case: dict[str, str]) -> None:
    series = tiva_recording()
    tracks = {name: name for name in series}
    rate, volume, _remi, _rn, start, end, _onset, stop = delivery(
        tracks, max_gap_s=5.0, require_gas_before_onset=True, track_loader=series.__getitem__,
    )
    grid = time_grid(start, end, 1.0)
    deliv = delivered_volume(rate, grid)
    expected_mg = (500 * 120 + 12 * 1320) * 20 / 3600
    assert (deliv[-1] - deliv[0]) * 20.0 == pytest.approx(expected_mg)
    measured = np.interp(grid[-1], *volume) - np.interp(grid[0], *volume)
    assert abs((deliv[-1] - deliv[0]) - measured) == pytest.approx(0.0, abs=1e-9)

    # Simulate a syringe change at t=900 s resetting the cumulative volume counter to 0.
    time, vol = series["Orchestra/PPF20_VOL"]
    series["Orchestra/PPF20_VOL"] = time, np.where(time >= 900, vol - vol[900], vol)
    _rate2, vol2, *_ = delivery(tracks, max_gap_s=5.0, require_gas_before_onset=True, track_loader=series.__getitem__)
    measured2 = np.interp(grid[-1], *vol2) - np.interp(grid[0], *vol2)
    assert abs((deliv[-1] - deliv[0]) - measured2) == pytest.approx(12.0 / 3600.0, abs=1e-9)

    # Orchestra 65.280 mL counter-drop glitch (-47.36 mL plateau then recovery) bridges cleanly without double-counting.
    orch = np.array([64.0, 65.28, 17.92, 18.02, 65.54, 66.0])
    unwrapped = unwrap_syringe_volume(orch)
    assert unwrapped[-1] == pytest.approx(66.0, abs=1e-6)
    assert np.all(np.diff(unwrapped) >= -1e-9)

    predicted = replay_propofol(patient_from_case(case), grid, deliv)
    assert np.min(predicted) < 50.0
    assert predicted[-1] > predicted[np.searchsorted(grid, stop)]


def test_propofol_replay_rejects_unknown_history_and_early_integrity() -> None:
    series = tiva_recording()
    tracks = {name: name for name in series}
    time, volume = series["Orchestra/PPF20_VOL"]
    series["Orchestra/PPF20_VOL"] = time, volume + 1.0
    with pytest.raises(Excluded, match="began before recording"):
        delivery(tracks, max_gap_s=5.0, require_gas_before_onset=True, track_loader=series.__getitem__)

    late = time >= 90
    series["Orchestra/PPF20_VOL"] = time[late], volume[late] - volume[late][0]
    with pytest.raises(Excluded, match="history starts too late"):
        delivery(tracks, max_gap_s=5.0, require_gas_before_onset=True, track_loader=series.__getitem__)

    series["Orchestra/PPF20_VOL"] = time, volume
    rate_time, rate = series["Orchestra/PPF20_RATE"]
    keep = (rate_time < 800) | (rate_time > 820)
    series["Orchestra/PPF20_RATE"] = rate_time[keep], rate[keep]
    with pytest.raises(Excluded, match="incomplete input history"):
        delivery(tracks, max_gap_s=5.0, require_gas_before_onset=True, track_loader=series.__getitem__)

    t = np.arange(0.0, 500.0, 1.0)
    r_ok = np.where((t >= 60.0) & (t < 180.0), 300.0, 0.0)  # 10 mL
    v_bad = np.where(t >= 60.0, np.minimum(5.0, (t - 60.0) * 5.0 / 120.0), 0.0)
    with pytest.raises(Excluded, match="first 5 min"):
        check_induction_volume_integrity((t, r_ok), (t, v_bad), (t, unwrap_syringe_volume(v_bad)), 0.0, 60.0, 450.0)

    v_ramp_down = np.r_[np.zeros(60), np.linspace(0.0, 10.0, 120), np.linspace(10.0, 8.0, 120), np.full(200, 8.0)]
    r_match = np.where((t >= 60.0) & (t < 180.0), 240.0, 0.0)
    with pytest.raises(Excluded, match="ramp-down"):
        check_induction_volume_integrity(
            (t, r_match), (t, v_ramp_down), (t, unwrap_syringe_volume(v_ramp_down)), 0.0, 60.0, 450.0
        )


def test_pre_anesthetic_baseline_and_readings_sbp_dbp_cycles() -> None:
    t = np.arange(0.0, 400.0, 1.0)
    remi = (t, np.where(t >= 100.0, 60.0, 0.0))
    tracks = {
        "Solar8000/NIBP_MBP": (np.array([80.0, 180.0]), np.array([94.0, 82.0])),
        "Solar8000/NIBP_SBP": (np.array([80.0, 180.0]), np.array([130.0, 115.0])),
        "Solar8000/HR": (t, np.full_like(t, 72.0)),
    }
    bm, bh, timing, pre_ug = pre_anesthetic_baseline(
        {k: k for k in tracks}, onset=200.0, remi=remi, remi_name="Orchestra/RFTN20_RATE", track_loader=tracks.__getitem__,
    )
    assert bm == pytest.approx(94.0) and bh == pytest.approx(72.0) and timing == "pre_anesthetic" and pre_ug == 0.0

    tracks_late = {**tracks, "Solar8000/NIBP_MBP": (np.array([180.0]), np.array([82.0]))}
    with pytest.raises(Excluded, match="after remifentanil onset"):
        pre_anesthetic_baseline(
            {k: k for k in tracks_late}, onset=200.0, remi=remi, remi_name="Orchestra/RFTN20_RATE", track_loader=tracks_late.__getitem__,
        )

    t_bp = np.array([0.0, 100.0, 220.0, 340.0])
    bp_tracks = {
        "Solar8000/NIBP_MBP": (t_bp, np.array([90.0, 85.0, 85.0, 80.0])),
        "Solar8000/NIBP_SBP": (t_bp, np.array([125.0, 120.0, 116.0, 84.0])),
        "Solar8000/NIBP_DBP": (t_bp, np.array([72.0, 68.0, 70.0, 78.0])),  # last cycle PP = 6 < 12 mmHg
        "Solar8000/HR": (t_bp, np.array([70.0, 68.0, 66.0, 65.0])),
    }
    rt_v, rv, rs, _rh = readings({k: k for k in bp_tracks}, 50.0, 400.0, track_loader=bp_tracks.__getitem__)
    assert rt_v.tolist() == pytest.approx([100.0, 220.0])
    assert rv.tolist() == pytest.approx([85.0, 85.0])
    assert rs.tolist() == pytest.approx([120.0, 116.0])


def test_sevo_replay_washin_washout_and_missing_ventilation(
    comparison: Any, case: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    time = np.arange(2401, dtype=float)
    inspired = np.where((time >= 60) & (time < 1800), 2.0, 0.0)
    series = {name: (time, np.zeros(len(time))) for name in comparison.SEVO_TRACKS}
    series.update({
        "Primus/INSP_SEVO": (time, inspired),
        "Primus/EXP_SEVO": (time, inspired * 0.8),
        "Primus/TV": (time, np.full(len(time), 500.0)),
        "Primus/RR_CO2": (time, np.full(len(time), 12.0)),
        "Primus/ETCO2": (time, np.full(len(time), 35.0)),
    })
    monkeypatch.setattr(comparison, "numeric_track", series.__getitem__)
    tracks = {name: name for name in series}
    result = comparison.evaluate_sevo(case, tracks, 1.0)
    assert set(result["metrics"]) == {"all", "washin", "maintenance", "washout"}
    assert result["metrics"]["maintenance"]["mae"] < 0.5
    keep = (time < 800) | (time > 840)
    series["Primus/TV"] = time[keep], np.full(keep.sum(), 500.0)
    with pytest.raises(comparison.Excluded, match="incomplete input history"):
        comparison.evaluate_sevo(case, tracks, 1.0)


@pytest.mark.invariant
def test_vitaldb_sevo_bis_dropout_masking_etco2_remi_and_n2o(monkeypatch: pytest.MonkeyPatch) -> None:
    """vitaldb_sevo_bis masks EtSevo dropouts, enforces ETCO2 >= 10 emergence guard,
    integrates >100 mL/h remifentanil, and excludes N2O > 1.0%."""
    case = dict(
        caseid="77", subjectid="77", age="50", weight="70", height="170", sex="M",
        asa="2", preop_htn="0", anestart="0", opstart="300", opend="2400", aneend="3000",
    )
    t = np.arange(0.0, 3005.0, 5.0)
    base_exp = np.where(t <= 2400.0, 1.8, np.maximum(0.2, 1.8 - 0.004 * (t - 2400.0)))
    base_tracks_map = {
        "Primus/EXP_SEVO": "exp",
        "BIS/BIS": "bis",
        "BIS/SQI": "sqi",
        "Primus/FIN2O": "n2o",
        "Primus/ETCO2": "etco2",
    }

    def _run_eval(
        *,
        exp_t: np.ndarray = t,
        exp_v: np.ndarray = base_exp,
        n2o_v: np.ndarray | None = None,
        etco2_v: np.ndarray | None = None,
        remi_v: np.ndarray | None = None,
    ) -> dict[str, Any]:
        store: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "exp": (exp_t, exp_v),
            "bis": (t, np.full_like(t, 45.0)),
            "sqi": (t, np.full_like(t, 95.0)),
            "n2o": (t, np.zeros_like(t) if n2o_v is None else n2o_v),
            "etco2": (t, np.full_like(t, 35.0) if etco2_v is None else etco2_v),
        }
        trks = dict(base_tracks_map)
        if remi_v is not None:
            store["remi"] = (t, remi_v)
            trks["Orchestra/RFTN20_RATE"] = "remi"
        monkeypatch.setattr(vitaldb_sevo_bis, "numeric_track", store.__getitem__)
        return vitaldb_sevo_bis.evaluate((case, trks), 5.0)

    # Baseline clean case succeeds with emergence window populated.
    r_clean = _run_eval()
    assert "exclusion" not in r_clean and r_clean["emerge"] is not None

    # 1. N2O > 1.0% excludes the case.
    r_n2o = _run_eval(n2o_v=np.where(t >= 1000.0, 2.5, 0.0))
    assert r_n2o["exclusion"] == "nitrous oxide exposure"

    # 2. Brief 45-s EtSevo dropout (>30 s, <60 s) masks dropout + 60-s post-dropout recovery; >=60 s excludes.
    keep_45 = ~((t > 1500.0) & (t < 1545.0))
    r_drop45 = _run_eval(exp_t=t[keep_45], exp_v=base_exp[keep_45])
    assert "exclusion" not in r_drop45
    assert r_drop45["maint_minutes"] < r_clean["maint_minutes"] - 0.8

    keep_70 = ~((t > 1500.0) & (t < 1570.0))
    r_drop70 = _run_eval(exp_t=t[keep_70], exp_v=base_exp[keep_70])
    assert r_drop70["exclusion"] == "large EtSevo dropout during maintenance"

    # 3. ETCO2 < 10 mmHg after opend blocks extubated emergence scoring.
    r_low_co2 = _run_eval(etco2_v=np.where(t > 2400.0, 4.0, 35.0))
    assert "exclusion" not in r_low_co2 and r_low_co2["emerge"] is None

    # 4. High remifentanil rate (> 100 mL/h, e.g., 250 mL/h) is accepted without a 100 mL/h cap and lowers predicted BIS.
    r_remi = _run_eval(remi_v=np.where((t >= 300.0) & (t <= 2400.0), 250.0, 0.0))
    assert "exclusion" not in r_remi and r_remi["has_remi"] is True
    assert r_remi["pred_bis_median"] < r_clean["pred_bis_median"] - 1.0


@pytest.mark.invariant
def test_vitaldb_sevo_evaluate_anchored_induction_onset_and_etsevo_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit induction_onset handles absent/unusable BIS in vitaldb_sevo.evaluate; run_vitaldb_etsevo binds _ORIG_STEP."""
    syn_case = {
        "caseid": "999901", "subjectid": "999901", "age": "50", "sex": "M", "height": "175", "weight": "75",
        "asa": "2", "preop_htn": "0", "department": "General surgery", "approach": "Open", "position": "Supine",
        "opstart": "900", "opend": "1800", "anestart": "200", "aneend": "1900",
        "intraop_ppf": "120", "intraop_ftn": "100", "intraop_ebl": "0",
        "intraop_crystalloid": "0", "intraop_colloid": "0", "intraop_rbc": "0", "intraop_ffp": "0",
        "intraop_epi": "0", "intraop_phe": "0", "intraop_eph": "0",
    }
    t_grid = np.arange(0.0, 1000.0, 5.0)
    tracks_full = {
        "Solar8000/NIBP_MBP": "mbp", "Solar8000/NIBP_SBP": "sbp", "Solar8000/HR": "hr",
        "BIS/BIS": "bis", "Primus/INSP_SEVO": "sevo", "Primus/FIN2O": "n2o",
    }
    tracks_no_bis = {k: v for k, v in tracks_full.items() if k != "BIS/BIS"}
    bis_good = np.where(t_grid < 350.0, 92.0, 45.0)
    bis_bad = np.full_like(t_grid, 92.0)

    def _mk_loader(bis_vals: np.ndarray) -> Any:
        store = {
            "mbp": (np.array([100.0, 150.0, 360.0, 480.0, 600.0]), np.array([90.0, 90.0, 78.0, 82.0, 80.0])),
            "sbp": (np.array([100.0, 150.0, 360.0, 480.0, 600.0]), np.array([125.0, 125.0, 110.0, 115.0, 112.0])),
            "hr": (t_grid, np.full_like(t_grid, 72.0)),
            "bis": (t_grid, bis_vals),
            "sevo": (t_grid, np.where(t_grid >= 340.0, 2.0, 0.0)),
            "n2o": (t_grid, np.zeros_like(t_grid)),
        }
        return lambda tid: store[tid]

    monkeypatch.setattr(vitaldb_sevo, "induction_only_mode", lambda: True)
    r_absent_raw = vitaldb_sevo.evaluate((syn_case, tracks_no_bis), 5.0, track_loader=_mk_loader(bis_good))
    assert r_absent_raw.get("exclusion") == "no BIS track"
    r_unusable_raw = vitaldb_sevo.evaluate((syn_case, tracks_full), 5.0, track_loader=_mk_loader(bis_bad))
    assert r_unusable_raw.get("exclusion") == "no BIS fall from awake values"

    r_absent_anc = vitaldb_sevo.evaluate((syn_case, tracks_no_bis), 5.0, track_loader=_mk_loader(bis_good), induction_onset=300.0)
    assert "exclusion" not in r_absent_anc
    assert r_absent_anc["fentanyl_baseline_source"] == "pre_fentanyl"
    r_unusable_anc = vitaldb_sevo.evaluate((syn_case, tracks_full), 5.0, track_loader=_mk_loader(bis_bad), induction_onset=300.0)
    assert "exclusion" not in r_unusable_anc
    r_bis_ok = vitaldb_sevo.evaluate((syn_case, tracks_full), 5.0, track_loader=_mk_loader(bis_good))
    assert "exclusion" not in r_bis_ok

    etsevo_path = Path(__file__).resolve().parents[1] / "manuscript" / "scripts" / "run_vitaldb_etsevo.py"
    if etsevo_path.is_file():
        etsevo_mod = importlib.import_module("manuscript.scripts.run_vitaldb_etsevo")
        assert callable(etsevo_mod._ORIG_STEP)


@pytest.mark.invariant
def test_vitaldb_tiva_peak_elapsed_time_window_no_gap_bridging() -> None:
    """30-s rolling-median HR peak enforces <= 30 s elapsed span and never bridges recording gaps."""
    t_gap = np.concatenate([np.arange(0.0, 40.0, 2.0), np.arange(158.0, 178.0, 2.0)])
    hr_obs = np.concatenate([np.full(20, 70.0), np.full(10, 120.0)])
    hr_mod = np.concatenate([np.full(20, 72.0), np.full(10, 90.0)])
    assert vitaldb_tiva.peak(hr_obs) == pytest.approx(120.0)  # unconstrained (no max_span_s) bridges 120-s gap
    assert vitaldb_tiva.peak(hr_obs, times=t_gap, max_span_s=30.0) == pytest.approx(70.0)
    assert vitaldb_tiva.peak(hr_mod, times=t_gap, max_span_s=30.0) == pytest.approx(72.0)

    t_sparse = np.arange(0.0, 200.0, 5.0)
    assert math.isnan(vitaldb_tiva.peak(np.full(len(t_sparse), 80.0), times=t_sparse, max_span_s=30.0))


@pytest.mark.invariant
def test_prepare_tiva_case_maint_open_supine_and_treated_filtering() -> None:
    """prepare_tiva_case(..., maint_open_supine=True) replays maintenance only for untreated Open, supine cases."""
    t = np.arange(0.0, 3601.0, 1.0)
    rate = np.where((t >= 60.0) & (t < 180.0), 400.0, np.where((t >= 180.0) & (t < 3500.0), 14.0, 0.0))
    vol = np.r_[0.0, np.cumsum(rate[:-1] / 3600.0)]
    cuff_t = np.array([30.0, 180.0, 360.0, 600.0, 840.0])
    store = {
        "ppf_rate": (t, rate),
        "ppf_vol": (t, vol),
        "remi": (t, np.where(t >= 60.0, 12.0, 0.0)),
        "mac": (t, np.zeros_like(t)),
        "n2o": (t, np.zeros_like(t)),
        "mbp": (cuff_t, np.array([92.0, 82.0, 76.0, 78.0, 80.0])),
        "sbp": (cuff_t, np.array([128.0, 114.0, 108.0, 110.0, 112.0])),
        "hr": (t, np.full_like(t, 72.0)),
    }
    tracks = {
        "Orchestra/PPF20_RATE": "ppf_rate",
        "Orchestra/PPF20_VOL": "ppf_vol",
        "Orchestra/RFTN20_RATE": "remi",
        "Primus/MAC": "mac",
        "Primus/FIN2O": "n2o",
        "Solar8000/NIBP_MBP": "mbp",
        "Solar8000/NIBP_SBP": "sbp",
        "Solar8000/HR": "hr",
    }
    base_case = {
        "caseid": "501",
        "subjectid": "501",
        "age": "50",
        "sex": "M",
        "height": "175",
        "weight": "75",
        "asa": "2",
        "preop_htn": "0",
        "department": "General surgery",
        "approach": "Open",
        "position": "Supine",
        "anestart": "0",
        "aneend": "3600",
        "opstart": "900",
        "opend": "3000",
        "intraop_phe": "0",
        "intraop_eph": "0",
        "intraop_epi": "0",
    }
    open_untreated = dict(base_case)
    open_treated = {**base_case, "intraop_phe": "100"}
    lap_untreated = {**base_case, "approach": "Videoscopic"}
    lap_treated = {**base_case, "approach": "Videoscopic", "intraop_eph": "10"}

    p_open_u = vitaldb_tiva.prepare_tiva_case(open_untreated, tracks, maint_open_supine=True, track_loader=store.__getitem__)
    p_open_t = vitaldb_tiva.prepare_tiva_case(open_treated, tracks, maint_open_supine=True, track_loader=store.__getitem__)
    p_lap_u = vitaldb_tiva.prepare_tiva_case(lap_untreated, tracks, maint_open_supine=True, track_loader=store.__getitem__)
    p_lap_t = vitaldb_tiva.prepare_tiva_case(lap_treated, tracks, maint_open_supine=True, track_loader=store.__getitem__)

    assert p_open_u["has_maintenance"] is True and p_open_u["full_end"] == pytest.approx(3000.0)
    assert p_open_t["has_maintenance"] is False and p_open_t["full_end"] == pytest.approx(900.0)
    assert p_lap_u["has_maintenance"] is False and p_lap_u["full_end"] == pytest.approx(900.0)
    assert p_lap_t["has_maintenance"] is False and p_lap_t["full_end"] == pytest.approx(900.0)

    # With maint_open_supine=False: untreated laparoscopic retains maintenance, while treated cases always skip it.
    p_lap_u_full = vitaldb_tiva.prepare_tiva_case(lap_untreated, tracks, maint_open_supine=False, track_loader=store.__getitem__)
    p_open_t_full = vitaldb_tiva.prepare_tiva_case(open_treated, tracks, maint_open_supine=False, track_loader=store.__getitem__)
    assert p_lap_u_full["has_maintenance"] is True and p_lap_u_full["full_end"] == pytest.approx(3000.0)
    assert p_open_t_full["has_maintenance"] is False and p_open_t_full["full_end"] == pytest.approx(900.0)

    # Induction grids and delivery arrays on [replay_start, opstart] match identically with or without maintenance.
    n_ind = len(p_lap_u["grid"])
    np.testing.assert_array_equal(p_lap_u["grid"], p_lap_u_full["grid"][:n_ind])
    np.testing.assert_allclose(p_lap_u["propofol_mg_s"], p_lap_u_full["propofol_mg_s"][: n_ind - 1], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(p_lap_u["remi_ug_s"], p_lap_u_full["remi_ug_s"][: n_ind - 1], atol=1e-12, rtol=0.0)


def test_induction_ventilation_profile_and_two_stage_replay() -> None:
    grid = np.arange(0.0, 361.0, 1.0)
    t5 = np.arange(0.0, 361.0, 5.0)
    synthetic = {
        "Primus/PPLAT_MBAR": (t5, np.where(t5 >= 100.0, 14.0, 2.0)),
        "Primus/TV": (t5, np.where(t5 >= 210.0, 480.0, np.where(t5 >= 100.0, 300.0, 50.0))),
        "Primus/RR_CO2": (t5, np.where(t5 >= 210.0, 12.0, 10.0)),
        "Primus/SET_INTER_PEEP": (
            np.array([5.0, 210.0, 240.0, 300.0, 330.0]),
            np.array([5.0, 0.0, 0.0, 5.0, 5.0]),
        ),
    }
    tracks = {name: name for name in synthetic}
    prof = induction_ventilation_profile(
        tracks, onset=0.0, incision=600.0,
        default_vt_l=0.5, default_intubation_s=210.0, grid=grid,
        track_loader=synthetic.__getitem__, cached_only=False,
    )
    assert prof["ett_source"] == "primus_set"
    assert set(prof["vent_tracks_used"]) == set(synthetic)
    assert prof["ett_s"] == pytest.approx(210.0)
    assert prof["intub_s"] == pytest.approx(180.0)
    assert prof["bag_s"] == pytest.approx(100.0)
    assert prof["initial_peep"] == pytest.approx(0.0)
    assert prof["vent_peep"][240] == pytest.approx(0.0)
    assert prof["vent_peep"][320] == pytest.approx(5.0)

    no_peep = {k: v for k, v in synthetic.items() if k != "Primus/SET_INTER_PEEP"}
    late_peep = {**no_peep, "Primus/SET_INTER_PEEP": (np.array([240.0]), np.array([0.0]))}
    p_none = induction_ventilation_profile(
        {k: k for k in no_peep}, onset=0.0, incision=600.0,
        default_vt_l=0.5, default_intubation_s=210.0, grid=grid,
        track_loader=no_peep.__getitem__, cached_only=False,
    )
    p_late = induction_ventilation_profile(
        {k: k for k in late_peep}, onset=0.0, incision=600.0,
        default_vt_l=0.5, default_intubation_s=210.0, grid=grid,
        track_loader=late_peep.__getitem__, cached_only=False,
    )
    assert p_late["vent_peep"][210] == pytest.approx(p_none["vent_peep"][210])
    assert p_late["vent_peep"][240] == pytest.approx(0.0)

    case = dict(
        age="55", weight="70", height="170", sex="M",
        anestart="0", aneend="3600", intraop_crystalloid="0", intraop_colloid="0",
    )
    patient = patient_from_case(case)
    prop = np.where(grid[:-1] < 20.0, 7.0, 0.0)
    remi = np.zeros(len(grid) - 1)
    inspired = np.where(grid >= 100.0, 2.5, 0.0)
    out_zeep = run_hemodynamic_replay(
        case, patient, grid, onset=0.0, events=[],
        propofol_mg_s=prop, remi_ug_s=remi, inspired_sevo=inspired, vent_schedule=prof,
    )
    prof_peep5 = {**prof, "vent_peep": np.full(len(grid), 5.0)}
    out_peep5 = run_hemodynamic_replay(
        case, patient, grid, onset=0.0, events=[],
        propofol_mg_s=prop, remi_ug_s=remi, inspired_sevo=inspired, vent_schedule=prof_peep5,
    )
    assert out_zeep[175, 2] > 0.5
    assert out_zeep[175, 0] == pytest.approx(out_peep5[175, 0], abs=1e-9)
    assert out_zeep[270, 0] > out_peep5[270, 0] + 0.5

    paused = {
        **synthetic,
        "Primus/PPLAT_MBAR": (t5, np.where((t5 >= 100.0) & (t5 < 170.0), 14.0, np.where(t5 >= 210.0, 14.0, 2.0))),
        "Primus/TV": (t5, np.where(t5 >= 210.0, 480.0, np.where((t5 >= 100.0) & (t5 < 170.0), 360.0, 50.0))),
        "Primus/RR_CO2": (t5, np.where(t5 >= 210.0, 12.0, np.where(t5 >= 130.0, 18.0, 10.0))),
    }
    prof_pause = induction_ventilation_profile(
        {k: k for k in paused}, onset=0.0, incision=600.0,
        default_vt_l=0.5, default_intubation_s=210.0, grid=grid,
        track_loader=paused.__getitem__, cached_only=False,
    )
    assert prof_pause["bag_active"][110] and prof_pause["bag_rr_grid"][110] == pytest.approx(10.0)
    assert prof_pause["bag_active"][150] and prof_pause["bag_rr_grid"][150] == pytest.approx(18.0)
    assert not prof_pause["bag_active"][185]
    out_pause = run_hemodynamic_replay(
        case, patient, grid, onset=0.0, events=[],
        propofol_mg_s=prop, remi_ug_s=remi, inspired_sevo=inspired, vent_schedule=prof_pause,
    )
    assert out_pause[200, 0] >= out_pause[170, 0] - 2.0
    assert abs(out_pause[200, 0] - out_pause[170, 0]) < 3.0


@pytest.mark.invariant
def test_headless_replay_enforces_12h_clock_limit(engine_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless stepping stops at MAX_SIMULATION_TIME_S and run_hemodynamic_replay flags truncation."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    eng.state.time = MAX_SIMULATION_TIME_S - 0.5
    assert step_headless(eng, 1.0) is True
    assert eng.state.time == pytest.approx(MAX_SIMULATION_TIME_S)
    assert eng.running is False
    assert step_headless(eng, 1.0) is False

    monkeypatch.setattr(engine_mod, "MAX_SIMULATION_TIME_S", 3.0)
    case = dict(
        age="50", weight="70", height="170", sex="M",
        anestart="0", aneend="10",
        intraop_crystalloid="0", intraop_colloid="0",
    )
    patient = patient_from_case(case)
    over_grid = np.array([0.0, 1.0, 2.0, 2.5, 3.5])
    with pytest.raises(Excluded, match="12-hour"):
        run_hemodynamic_replay(
            case, patient, over_grid, onset=0.0, events=[],
            propofol_mg_s=np.zeros(4), remi_ug_s=np.zeros(4), inspired_sevo=None,
        )


@pytest.mark.invariant
def test_fit_vitaldb_bis_noise_ar1_dropout_recovery_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fit_vitaldb_bis_noise fails closed without caseids and recovers AR(1) phi across an SQI=0 dropout without bridging."""
    fbn = pytest.importorskip("manuscript.scripts.fit_vitaldb_bis_noise")

    # 1. Missing compare_bis.json or missing/empty 'caseids' raises RuntimeError.
    missing_json = tmp_path / "missing_compare_bis.json"
    monkeypatch.setattr(fbn, "COMPARE_BIS_JSON", missing_json)
    with pytest.raises(RuntimeError, match="compare_bis cohort manifest"):
        fbn.fit_vitaldb_bis_noise()

    no_ids_json = tmp_path / "no_caseids.json"
    no_ids_json.write_text(json.dumps({"models": {}}), encoding="utf-8")
    monkeypatch.setattr(fbn, "COMPARE_BIS_JSON", no_ids_json)
    with pytest.raises(RuntimeError, match="missing a non-empty 'caseids'"):
        fbn.fit_vitaldb_bis_noise()

    # 2. Synthetic AR(1) recovery across an SQI=0 dropout block (with large jump during dropout).
    cmp_json = tmp_path / "compare_bis.json"
    cmp_json.write_text(json.dumps({"caseids": [101]}), encoding="utf-8")
    monkeypatch.setattr(fbn, "COMPARE_BIS_JSON", cmp_json)

    case_row = dict(
        caseid="101", subjectid="101", age="45", weight="70", height="170", sex="M",
        opstart="660", opend="2400",
    )
    t = np.arange(0.0, 2601.0, 1.0)
    rate = np.where((t >= 60.0) & (t < 180.0), 400.0, np.where((t >= 180.0) & (t < 2450.0), 15.0, 0.0))
    vol = np.r_[0.0, np.cumsum(rate[:-1] / 3600.0)]

    # Precompute AnaSim BIS prediction on 5-s sample grid, then add a synthetic AR(1) residual (phi=0.80, sd=4.0).
    grid_2s = time_grid(0.0, 2600.0, 2.0)
    deliv = delivered_volume((t, rate), grid_2s)
    pred_2s = replay_propofol(patient_from_case(case_row), grid_2s, deliv)
    samp_5s = np.arange(60.0, 2600.0, 5.0)
    pred_5s = np.interp(samp_5s, grid_2s, pred_2s)

    rng = np.random.default_rng(12345)
    phi_true = 0.80
    sd_true = 4.0
    innov_sd = sd_true * math.sqrt(1.0 - phi_true**2)
    eps = np.empty(len(samp_5s), dtype=float)
    eps[0] = rng.normal(0.0, sd_true)
    for k in range(1, len(samp_5s)):
        eps[k] = phi_true * eps[k - 1] + rng.normal(0.0, innov_sd)

    obs_5s = np.clip(pred_5s + eps, 5.0, 98.0)
    sqi_5s = np.full(len(samp_5s), 98.0)
    # Corrupt a 2-min SQI=0 dropout block [1500, 1620] s with a huge spike; it must never bridge pairs!
    drop_mask = (samp_5s >= 1500.0) & (samp_5s <= 1620.0)
    sqi_5s[drop_mask] = 0.0
    obs_5s[drop_mask] = 95.0

    # Expand 5-s BIS/SQI onto 1-s track via ZOH so held(..., 2.0) samples exact 5-s values.
    bis_1s = np.interp(t, samp_5s, obs_5s)
    sqi_1s = sqi_5s[np.clip(np.searchsorted(samp_5s, t, side="right") - 1, 0, len(samp_5s) - 1)]
    series = {name: (t, np.zeros(len(t))) for name in TIVA_TRACKS}
    series["Orchestra/PPF20_RATE"] = (t, rate)
    series["Orchestra/PPF20_VOL"] = (t, vol)
    series["Orchestra/RFTN20_RATE"] = (t, np.where(t >= 60.0, 10.0, 0.0))
    series["BIS/BIS"] = (t, bis_1s)
    series["BIS/SQI"] = (t, sqi_1s)
    tracks = {name: name for name in series}

    monkeypatch.setattr(fbn, "domain_cases", lambda *a, **kw: [(case_row, tracks)])
    monkeypatch.setattr(fbn, "numeric_track", series.__getitem__)

    fit = fbn.fit_vitaldb_bis_noise(dt_s=2.0, min_samples=60)
    assert fit["n_maintenance_analyzed"] == 1
    assert fit["selected_ar1"]["phi_5s"] == pytest.approx(phi_true, abs=0.10)
    assert fit["selected_ar1"]["sd"] == pytest.approx(sd_true, abs=1.0)
