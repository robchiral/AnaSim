"""VitalDB cohort rules, preop-lab mapping, syringe resets, CV splits, and replay transitions."""

from collections import Counter

import numpy as np
import pytest

from anasim.monitors.capno import Capnograph
from validation.vitaldb import vitaldb_anesthetics


@pytest.fixture
def comparison():
    return vitaldb_anesthetics


@pytest.fixture
def case():
    return dict(age="40", weight="70", height="170", sex="M", opstart="600", opend="1500")


def test_patient_from_case_accepts_expanded_domain_and_wires_preop_labs(comparison, case):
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
    from validation.vitaldb.vitaldb_data import has_plausible_creatinine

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
def test_kfold_splits_preserve_subject_groups_and_stratification():
    from validation.vitaldb.vitaldb_data import kfold_splits

    items = [
        {"id": i, "subjectid": i // 2, "stratum": (i // 2) % 3}
        for i in range(60)
    ]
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


def test_cv_hemodynamic_grid_selects_best_override_out_of_fold():
    from validation.vitaldb.vitaldb_replay import (
        cv_grid_lines,
        cv_hemodynamic_grid,
        cv_stability_lines,
    )

    def make_rows(offset: float, *, spike_subjs: set[int] | None = None):
        rows = []
        for i in range(40):
            # 2 cases per subject (20 subjects total) to verify subject-grouped OOF evaluation.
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
            # Fold-asymmetric candidate: low error on most subjects, huge error on a held-out subset.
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
def test_ventilation_capnograph_helper_avoids_class_mutation():
    from validation.vitaldb.vitaldb_ventilation import _make_capnograph

    orig_tau = Capnograph.ANALYZER_TAU
    orig_vol = Capnograph.PHASE_II_VOLUME
    default_capno = Capnograph(0.15)
    calibrated = _make_capnograph(0.15, {"ANALYZER_TAU": 0.09, "PHASE_II_VOLUME": 0.20})
    assert calibrated.ANALYZER_TAU == pytest.approx(0.09)
    assert calibrated.PHASE_II_VOLUME == pytest.approx(0.20)
    assert Capnograph.ANALYZER_TAU == orig_tau
    assert Capnograph.PHASE_II_VOLUME == orig_vol

    # Wider phase-II spread with faster analyzer lag produces an earlier CO2 rise during dead-space washout.
    for capno in (default_capno, calibrated):
        capno.step(1.0, 0.50, 38.0)
        for _ in range(5):
            capno.step(0.05, -0.025, 38.0)
    assert calibrated.co2 > default_capno.co2 > 0.0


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
            "vitaldb_vasopressors",
            {},
            {
                "Orchestra/PHEN_RATE": "1", "Solar8000/ART_MBP": "2", "Solar8000/HR": "3",
                "Solar8000/NIBP_MBP": "4", "Primus/INSP_SEVO": "5", "Primus/FIN2O": "6",
            },
            True,
            id="vaso_single_pressor",
        ),
        pytest.param(
            "vitaldb_vasopressors",
            {"intraop_ppf": "0"},
            {
                "Orchestra/PHEN_RATE": "1", "Solar8000/ART_MBP": "2", "Solar8000/HR": "3",
                "Solar8000/NIBP_MBP": "4", "Primus/INSP_SEVO": "5", "Primus/FIN2O": "6",
            },
            True,
            id="vaso_no_ppf_bolus",
        ),
        pytest.param(
            "vitaldb_vasopressors",
            {},
            {
                "Orchestra/PHEN_RATE": "1", "Orchestra/NEPI_RATE": "7", "Solar8000/ART_MBP": "2",
                "Solar8000/HR": "3", "Solar8000/NIBP_MBP": "4", "Primus/INSP_SEVO": "5",
                "Primus/FIN2O": "6",
            },
            False,
            id="vaso_excludes_dual_pressor",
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
def test_vitaldb_cohort_eligibility_screens(cohort, case_overrides, tracks, expected):
    import importlib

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


def test_recorded_sevo_updates_inspired_state_and_drives_uptake(engine_factory, advance_time):
    from anasim.core.state import SimulationConfig
    from validation.vitaldb.vitaldb_replay import RecordedSevo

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
def test_recorded_sevo_substep_guard_tracks_recorded_gradient(engine_factory, monkeypatch):
    """RecordedSevo substeps only when |recorded_fi - p_alv| > 0.015, not falsely when circuit fi_agent is 0."""
    import anasim.core.runtime as rt
    from anasim.core.state import SimulationConfig
    from validation.vitaldb.vitaldb_replay import RecordedSevo, step_headless

    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    assert engine.pk_sevo._recorded_fi_agent is None
    engine.circuit.composition.fi_agent = 0.0
    engine.pk_sevo.state.p_alv = 0.020

    calls = 0
    orig_once = rt._step_simulation_once

    def _counting_once(*args, **kwargs):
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


def test_vitaldb_tracks_zip_matches_loose_csvs_bit_for_bit(tmp_path):
    """Packed tracks.zip matches loose gzipped CSVs bit-for-bit for numeric, waveform, and cache checks."""
    import gzip

    from validation.vitaldb.vitaldb_data import (
        is_cached_file,
        is_track_cached,
        load_track,
        numeric_track,
        pack_track_cache,
    )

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

    # Also verify zstd-recompressed tracks.zip round-trips bit-for-bit when zstd is available,
    # and raises a clear error on Python <3.14 without optional `zstandard`.
    import importlib.util
    import sys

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


def test_hemodynamic_replay_injects_inspired_sevoflurane():
    from validation.vitaldb.vitaldb_data import patient_from_case
    from validation.vitaldb.vitaldb_replay import run_hemodynamic_replay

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
def test_step_headless_matches_full_engine_step(engine_factory):
    """Headless stepping matches full-monitor engine.step bit-for-bit on MAP, HR, EtSevo, and BIS."""
    from anasim.core.state import SimulationConfig
    from validation.vitaldb.vitaldb_replay import step_headless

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


def test_hemodynamic_replay_vasopressors_and_extra_outputs():
    from validation.vitaldb.vitaldb_data import patient_from_case
    from validation.vitaldb.vitaldb_replay import run_hemodynamic_replay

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


def test_surgery_subgroup_table_lines():
    from validation.vitaldb.vitaldb_replay import surgery_subgroup_table_lines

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


def test_vitaldb_vasopressor_zero_reset_unwrapping():
    from validation.vitaldb import vitaldb_vasopressors

    # Syringe-swap unwrapping accumulates genuine resets to zero while ignoring 16-bit rollover glitches.
    unwrapped_swap = vitaldb_vasopressors._unwrap_zero_resets(np.array([0.0, 25.0, 50.0, 0.0, 10.0]))
    assert unwrapped_swap[-1] == pytest.approx(60.0)
    unwrapped_glitch = vitaldb_vasopressors._unwrap_zero_resets(np.array([64.0, 65.28, 17.92, 65.54]))
    assert unwrapped_glitch[-1] == pytest.approx(65.54)


def test_vitaldb_temperature_curve_helper():
    from validation.vitaldb import vitaldb_temperature
    from validation.vitaldb.vitaldb_data import patient_from_case

    # Thermal curve helper cools less under active forced-air warming than unwarmed.
    patient = patient_from_case(dict(age="50", weight="70", height="170", sex="M"))
    unw_d30, unw_d60 = vitaldb_temperature._simulate_thermal_curve(
        patient, t0=36.6, elapsed_since_ind_s=900.0, fluid_ml_hr=500.0, active_warming=False,
    )
    _wrm_d30, wrm_d60 = vitaldb_temperature._simulate_thermal_curve(
        patient, t0=36.6, elapsed_since_ind_s=900.0, fluid_ml_hr=500.0, active_warming=True,
    )
    assert unw_d60 < unw_d30 < 0.0
    assert wrm_d60 > unw_d60 + 0.3


def test_vitaldb_laparoscopy_window_stats_helper():
    from validation.vitaldb import vitaldb_laparoscopy

    # Laparoscopy window helper computes paired compliance and VCO2 proxy from synthetic tracks.
    t = np.arange(0.0, 4000.0, 5.0)
    lap_tracks = {
        "Primus/COMPLIANCE": (t, np.where(t < 600.0, 50.0, 38.0)),
        "Primus/ETCO2": (t, np.where(t < 600.0, 33.0, 37.0)),
        "Primus/TV": (t, np.full_like(t, 500.0)),
        "Primus/RR_CO2": (t, np.where(t < 600.0, 12.0, 14.0)),
        "Primus/PEEP_MBAR": (t, np.full_like(t, 5.0)),
        "Solar8000/NIBP_MBP": (t, np.where(t < 600.0, 72.0, 84.0)),
        "Solar8000/HR": (t, np.full_like(t, 68.0)),
    }
    pre = vitaldb_laparoscopy._window_stats(
        {k: k for k in lap_tracks}, 0.0, 600.0, 145.0, lap_tracks.__getitem__,
    )
    surg = vitaldb_laparoscopy._window_stats(
        {k: k for k in lap_tracks}, 1800.0, 3300.0, 145.0, lap_tracks.__getitem__,
    )
    assert pre is not None and surg is not None
    assert surg["comp"] < pre["comp"] * 0.80
    assert surg["vco2"] > pre["vco2"] * 1.25
    assert surg["etco2"] > pre["etco2"] + 3.0


def test_vitaldb_pulse_pressure_pre_induction_bp_helper():
    from validation.vitaldb import vitaldb_pulse_pressure

    # Pulse-pressure pre-induction helper picks last valid cuff BP, median HR, and rejects narrow/missing tracks.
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


def test_vitaldb_labs_abg_panel_grouping_and_exclusions(tmp_path):
    from validation.vitaldb import vitaldb_labs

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
        "2,1200,po2,180\n"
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


def tiva_recording(comparison):
    time = np.arange(2201, dtype=float)
    rate = np.where((time >= 60) & (time < 180), 500.0,
                    np.where((time >= 180) & (time < 1500), 12.0, 0.0))
    volume = np.r_[0.0, np.cumsum(rate[:-1] / 3600.0)]
    series = {name: (time, np.zeros(len(time))) for name in comparison.TIVA_TRACKS}
    series["Orchestra/PPF20_RATE"] = time, rate
    series["Orchestra/PPF20_VOL"] = time, volume
    series["Orchestra/RFTN20_RATE"] = time, np.full(len(time), 10.0)
    series["BIS/BIS"] = time, np.where(time < 60, 90.0, 40.0)
    series["BIS/SQI"] = time, np.where((time >= 800) & (time < 850), 0.0, 100.0)
    return series


def test_propofol_replay_preserves_delivered_dose_and_handles_syringe_reset(comparison, case, monkeypatch):
    series = tiva_recording(comparison)
    monkeypatch.setattr(comparison, "numeric_track", series.__getitem__)
    exact = comparison.evaluate_tiva(case, {name: name for name in series}, 1.0)
    assert exact["dose_mg"] == pytest.approx((500 * 120 + 12 * 1320) * 20 / 3600)
    assert exact["volume_disagreement_ml"] == pytest.approx(0.0, abs=1e-9)

    # Simulate a syringe change at t=900 s resetting the cumulative volume counter to 0.
    time, vol = series["Orchestra/PPF20_VOL"]
    reset_vol = np.where(time >= 900, vol - vol[900], vol)
    series["Orchestra/PPF20_VOL"] = time, reset_vol
    result = comparison.evaluate_tiva(case, {name: name for name in series}, 1.0)
    assert result["dose_mg"] == pytest.approx((500 * 120 + 12 * 1320) * 20 / 3600)
    assert result["volume_disagreement_ml"] == pytest.approx(12.0 / 3600.0, abs=1e-9)
    assert set(result["metrics"]) == {"all", "induction", "maintenance", "emergence"}
    time_out, _observed, predicted, valid, _onset = result["_trace"]
    assert not np.any(valid[(time_out >= 800) & (time_out < 850)])
    assert np.min(predicted) < 50
    assert predicted[-1] > predicted[np.searchsorted(time_out, 1500)]


def test_propofol_replay_rejects_unknown_history_and_dose_disagreement(comparison, case, monkeypatch):
    series = tiva_recording(comparison)
    tracks = {name: name for name in series}
    monkeypatch.setattr(comparison, "numeric_track", series.__getitem__)
    time, volume = series["Orchestra/PPF20_VOL"]
    series["Orchestra/PPF20_VOL"] = time, volume + 1.0
    with pytest.raises(comparison.Excluded, match="began before recording"):
        comparison.evaluate_tiva(case, tracks, 1.0)
    late = time >= 90
    series["Orchestra/PPF20_VOL"] = time[late], volume[late] - volume[late][0]
    with pytest.raises(comparison.Excluded, match="history starts too late"):
        comparison.evaluate_tiva(case, tracks, 1.0)
    series["Orchestra/PPF20_VOL"] = time, volume * 1.2
    with pytest.raises(comparison.Excluded, match="rate and volume disagree"):
        comparison.evaluate_tiva(case, tracks, 1.0)
    series["Orchestra/PPF20_VOL"] = time, volume
    rate_time, rate = series["Orchestra/PPF20_RATE"]
    keep = (rate_time < 800) | (rate_time > 820)
    series["Orchestra/PPF20_RATE"] = rate_time[keep], rate[keep]
    with pytest.raises(comparison.Excluded, match="incomplete input history"):
        comparison.evaluate_tiva(case, tracks, 1.0)


def test_sevo_replay_washin_washout_and_missing_ventilation(comparison, case, monkeypatch):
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
    assert set(result["cardiac_output_sensitivity"]) == {"3.0", "bsa", "5.0", "7.0"}
    sample, _observed, predicted, _valid, _onset = result["_trace"]
    assert 0.0 < predicted[-1] < predicted[np.searchsorted(sample, 1800)] < 2.0
    keep = (time < 800) | (time > 840)
    series["Primus/TV"] = time[keep], np.full(keep.sum(), 500.0)
    with pytest.raises(comparison.Excluded, match="incomplete input history"):
        comparison.evaluate_sevo(case, tracks, 1.0)


def test_induction_ventilation_profile_and_two_stage_replay():
    from validation.vitaldb.vitaldb_data import patient_from_case
    from validation.vitaldb.vitaldb_replay import (
        induction_ventilation_profile,
        run_hemodynamic_replay,
    )

    grid = np.arange(0.0, 361.0, 1.0)
    t5 = np.arange(0.0, 361.0, 5.0)
    synthetic = {
        "Primus/PPLAT_MBAR": (t5, np.where(t5 >= 100.0, 14.0, 2.0)),
        "Primus/TV": (t5, np.where(t5 >= 210.0, 480.0, np.where(t5 >= 100.0, 300.0, 50.0))),
        "Primus/RR_CO2": (t5, np.where(t5 >= 210.0, 12.0, 10.0)),
        # Pre-induction checkout packet at t=5 s followed by ventilator start at t=210 s (PEEP 0 -> 5 at 300 s).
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
    # Causal PEEP: 0 at 240 s (no lookahead from 300 s) and 5 at 320 s.
    assert prof["vent_peep"][240] == pytest.approx(0.0)
    assert prof["vent_peep"][320] == pytest.approx(5.0)

    # Adding a late PEEP sample at 240 s must not alter PEEP at intubation (210 s).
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

    # Two-stage bag-mask -> ETT replay delivers inspired sevoflurane before ETT and tracks recorded PEEP.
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
    # Bag-mask ventilation delivers inspired sevoflurane before laryngoscopy pause at 180 s.
    assert out_zeep[175, 2] > 0.5
    # Before ETT (at 175 s), both share PEEP-0 bag-mask; after ETT (at 270 s), ZEEP maintains higher MAP than PEEP 5.
    assert out_zeep[175, 0] == pytest.approx(out_peep5[175, 0], abs=1e-9)
    assert out_zeep[270, 0] > out_peep5[270, 0] + 0.5

    # Per-step pre-intubation bag schedule reflects recorded pauses without stuck-APL Valsalva.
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
    # During an open-APL laryngoscopy pause (170-210 s), MAP holds near the pre-pause baseline
    # at 170 s rather than dropping sharply from an inadvertent closed-APL Valsalva effect.
    out_pause = run_hemodynamic_replay(
        case, patient, grid, onset=0.0, events=[],
        propofol_mg_s=prop, remi_ug_s=remi, inspired_sevo=inspired, vent_schedule=prof_pause,
    )
    assert out_pause[200, 0] >= out_pause[170, 0] - 2.0
    assert abs(out_pause[200, 0] - out_pause[170, 0]) < 3.0


def test_vitaldb_vasopressor_step_anchor_and_patient_clustering():
    """Step-up detection anchors to the exact pump change, rejects gradual ramps, and clusters CIs by patient."""
    from validation.vitaldb.vitaldb_vasopressors import _find_step_ups, report

    # Acute step at 600 s anchors at 600 s (not 540 s); a 60 s linear ramp is rejected.
    grid = np.arange(0.0, 1201.0, 1.0)
    step_rate = np.where(grid[:-1] >= 600.0, 6.0, 0.0)
    step_events = _find_step_ups(grid, step_rate, min_step_ml_h=2.0, t_min=100.0, t_max=1100.0)
    assert len(step_events) == 1
    assert step_events[0][0] == pytest.approx(600.0)

    ramp_rate = np.clip((grid[:-1] - 540.0) / 60.0, 0.0, 1.0) * 6.0
    assert _find_step_ups(grid, ramp_rate, min_step_ml_h=2.0, t_min=100.0, t_max=1100.0) == []

    # Clustered bootstrap reports both event and patient counts and keeps event-weighted mean.
    md = report(
        {
            "eligible": 2,
            "rows": [
                {
                    "drug": "nore", "median_rate_ug_kg_min": 0.05,
                    "obs_map": 75.0, "obs_hr": 70.0,
                    "with_map": 76.0, "with_hr": 71.0,
                    "without_map": 70.0, "without_hr": 72.0,
                    "steps": [
                        {"delta_ug_kg_min": 0.05, "obs_dmap": 10.0, "mod_dmap": 8.0, "obs_dhr": -2.0, "mod_dhr": -1.0},
                        {"delta_ug_kg_min": 0.05, "obs_dmap": 12.0, "mod_dmap": 10.0, "obs_dhr": -4.0, "mod_dhr": -3.0},
                    ],
                },
                {
                    "drug": "nore", "median_rate_ug_kg_min": 0.05,
                    "obs_map": 75.0, "obs_hr": 70.0,
                    "with_map": 76.0, "with_hr": 71.0,
                    "without_map": 70.0, "without_hr": 72.0,
                    "steps": [
                        {"delta_ug_kg_min": 0.05, "obs_dmap": 4.0, "mod_dmap": 6.0, "obs_dhr": 0.0, "mod_dhr": 1.0},
                    ],
                },
            ],
            "exclusions": [],
        },
        {"generated": "2026-12-24", "dt": 1.0, "seed": 1, "override": {}},
    )
    assert "3 step-ups in 2 patients" in md


@pytest.mark.invariant
def test_headless_replay_enforces_12h_clock_limit(engine_factory, monkeypatch):
    """Headless stepping stops at MAX_SIMULATION_TIME_S and run_hemodynamic_replay flags truncation."""
    from anasim.core import engine as engine_mod
    from anasim.core.constants import MAX_SIMULATION_TIME_S
    from anasim.core.state import SimulationConfig
    from validation.vitaldb.vitaldb_data import Excluded, patient_from_case
    from validation.vitaldb.vitaldb_replay import run_hemodynamic_replay, step_headless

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
