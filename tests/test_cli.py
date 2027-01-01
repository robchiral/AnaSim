import copy
import csv
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from anasim.cli import (
    MAX_HEADLESS_DURATION_S,
    build_models_from_config,
    main,
    run_headless,
)
from anasim.core.constants import MAX_SIMULATION_TIME_S, MIN_DT_S
from anasim.core.engine import SimulationEngine
from anasim.core.recorder import DataRecorder, RecordingError
from anasim.core.state import SimulationConfig


def test_default_command_launches_the_local_browser_server(monkeypatch):
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return 0

    monkeypatch.setitem(sys.modules, "anasim.local", SimpleNamespace(run=run))
    monkeypatch.setattr("sys.argv", ["anasim", "--no-browser", "--port", "8765", "--record-dir", "output"])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    assert calls == [{"port": 8765, "open_browser": False, "recordings_dir": "output"}]


@pytest.mark.invariant
def test_config_builder_rejects_invalid_documents(tmp_path, capsys):
    invalid_documents: tuple[tuple[Any, str], ...] = (
        ([], "JSON object"),
        ({"weight": float("nan")}, "weight"),
        ({"pk_model_propofol": []}, "pk_model_propofol"),
        ({"renal_status": "Normal"}, "Unknown configuration"),
    )
    for config_data, error in invalid_documents:
        with pytest.raises(ValueError, match=error):
            build_models_from_config(config_data)

    config_path = tmp_path / "invalid.json"
    config_path.write_text('{"disturbance_profile": "unknown"}')
    args = SimpleNamespace(
        config=str(config_path),
        duration=1.0,
        record=False,
        record_dir="recordings",
        record_interval=1.0,
    )
    with pytest.raises(SystemExit, match="1"):
        run_headless(args)
    assert "Error loading config: disturbance_profile" in capsys.readouterr().err


def test_headless_prints_arterial_map_during_arrest_and_blanks_failed_nibp(tmp_path, capsys, monkeypatch):
    orig_start = SimulationEngine.start

    def _arrest_start(self):
        orig_start(self)
        self.set_rhythm("VFIB")
        self.measure_nibp()

    monkeypatch.setattr(SimulationEngine, "start", _arrest_start)

    def run_case(arterial_line: bool) -> str:
        cfg_path = tmp_path / f"cfg_{int(arterial_line)}.json"
        cfg_path.write_text(f'{{"dt": 0.2, "arterial_line_enabled": {str(arterial_line).lower()}}}')
        run_headless(
            SimpleNamespace(
                config=str(cfg_path), duration=20.4, record=False, record_dir="recordings", record_interval=1.0,
            )
        )
        return capsys.readouterr().out

    art_lines = [line for line in run_case(True).splitlines() if line.startswith("Time: 20.")]
    nibp_lines = [line for line in run_case(False).splitlines() if line.startswith("Time: 20.")]
    assert art_lines and "MAP: --" not in art_lines[-1]
    assert nibp_lines and "MAP: -- |" in nibp_lines[-1]
    assert "HR: -- |" in art_lines[-1]


def test_headless_zero_record_interval_records_every_step(tmp_path):
    """--record-interval 0 records every simulation step."""
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text('{"dt": 0.2}')
    out_dir = tmp_path / "rec"
    run_headless(
        SimpleNamespace(
            config=str(cfg_path),
            duration=1.0,
            record=True,
            record_dir=str(out_dir),
            record_interval=0.0,
        )
    )
    files = list(out_dir.glob("*.csv"))
    assert files
    lines = files[0].read_text().strip().splitlines()
    assert len(lines) >= 6


@pytest.mark.invariant
def test_headless_ignores_sub_min_dt_remainders(tmp_path, capsys):
    """Sub-MIN_DT_S remainders in CLI --duration do not raise ValueError."""
    cfg_path = tmp_path / "cfg_rem.json"
    cfg_path.write_text('{"dt": 0.5}')
    for dur, expected in ((5e-7, "Final (0.00s)"), (1.0000005, "Final (1.00s)")):
        run_headless(
            SimpleNamespace(
                config=str(cfg_path), duration=dur, record=False, record_dir="recordings", record_interval=1.0,
            )
        )
        assert expected in capsys.readouterr().out


class _FailingFile(io.StringIO):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure
        self.writes = 0
        self.close_attempted = False

    def write(self, text):
        self.writes += 1
        if (self.failure == "header" and self.writes == 1) or (
            self.failure == "write" and self.writes > 1
        ):
            raise OSError("injected write failure")
        return super().write(text)

    def close(self):
        self.close_attempted = True
        super().close()
        if self.failure == "close":
            raise OSError("injected close failure")


@pytest.fixture
def inject_file(monkeypatch):
    def inject(failure):
        file = _FailingFile(failure)
        monkeypatch.setattr("anasim.core.recorder.open", lambda *_args, **_kwargs: file, raising=False)
        return file
    return inject


def test_recording_keeps_its_schedule_and_restart_uses_new_file(awake_engine, tmp_path):
    engine = awake_engine
    engine.start_recording(str(tmp_path), sample_interval_sec=1.0)
    first = engine.recorder
    engine.start_recording(str(tmp_path))
    assert engine.recorder is first
    blood_gases = {}
    for _ in range(round(5.0 / 0.3)):
        engine.step(0.3)
        blood_gases[engine.state.time] = (
            engine.state.ph, engine.state.hco3, engine.state.lactate, engine.state.base_excess,
        )
    with open(first.file_path, newline="") as file:
        rows = list(csv.DictReader(file))
    # Steps that cross a deadline keep the 1 s schedule instead of drifting.
    assert [float(row["time"]) for row in rows] == pytest.approx([0.3, 1.5, 2.4, 3.3, 4.5])
    assert float(rows[-1]["hr"]) > 0
    assert tuple(float(rows[-1][field]) for field in ("ph", "hco3", "lactate", "base_excess")) == pytest.approx(
        blood_gases[float(rows[-1]["time"])],
    )
    engine.stop_recording()
    original = Path(first.file_path).read_bytes()
    engine.stop_recording()
    engine.start_recording(str(tmp_path))
    assert engine.recorder.file_path != first.file_path
    engine.step(0.25)
    engine.stop_recording()
    assert Path(first.file_path).read_bytes() == original


@pytest.mark.invariant
@pytest.mark.parametrize("failure", ["header", "write", "close"])
def test_engine_propagates_recording_failures_and_releases_file(
    awake_engine, tmp_path, inject_file, failure
):
    file = inject_file(failure)
    with pytest.raises(RecordingError, match="injected") as error:
        awake_engine.start_recording(str(tmp_path))
        awake_engine.step(0.1)
        awake_engine.stop_recording()
    assert str(tmp_path) in str(error.value)
    assert isinstance(error.value.__cause__, OSError)
    assert file.close_attempted
    assert file.closed
    assert not awake_engine.recorder.is_recording
    assert awake_engine.recorder.file is None
    awake_engine.stop_recording()
    awake_engine.step(0.1)  # A caller can continue without recording.


@pytest.mark.invariant
def test_headless_recording_failure_exits_unsuccessfully(tmp_path, inject_file, capsys):
    inject_file("write")
    args = SimpleNamespace(
        config=None, duration=0.1, record=True,
        record_dir=str(tmp_path), record_interval=1.0,
    )
    with pytest.raises(SystemExit) as error:
        run_headless(args)
    assert error.value.code == 1
    output = capsys.readouterr()
    assert "Recording failed:" in output.err
    assert "injected" in output.err
    assert "Simulation completed" not in output.out


@pytest.mark.invariant
def test_deepcopy_during_active_recording_and_json_alarm_serialization(awake_engine, tmp_path):
    """Deepcopying an active recording engine detaches the copy's recorder,
    and CSV alarm dictionaries serialize as valid JSON.
    """
    engine = awake_engine
    engine.state.temp_c = 39.2
    engine.step(0.5)
    assert engine.state.alarms.get("Temp") == {"low": False, "high": True}

    engine.start_recording(str(tmp_path), sample_interval_sec=1.0)
    cloned = copy.deepcopy(engine)
    assert engine.recorder.is_recording
    assert not cloned.recorder.is_recording and cloned.recorder.file is None

    engine.step(1.0)
    csv_path = Path(engine.recorder.file_path)
    engine.stop_recording()

    with open(csv_path, newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows
    parsed_alarms = json.loads(rows[-1]["alarms"])
    assert isinstance(parsed_alarms, dict) and parsed_alarms.get("Temp") == {"low": False, "high": True}


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("output_dir", "sample_interval_sec", "match"),
    [
        (None, float("nan"), "sample_interval_sec"),
        (None, -1.0, "sample_interval_sec"),
        ("", 1.0, "output_dir"),
        ("   ", 1.0, "output_dir"),
    ],
)
def test_data_recorder_rejects_invalid_configuration(tmp_path, output_dir, sample_interval_sec, match):
    with pytest.raises(ValueError, match=match):
        DataRecorder(
            output_dir=str(tmp_path) if output_dir is None else output_dir,
            sample_interval_sec=sample_interval_sec,
        )


@pytest.mark.invariant
def test_cli_headless_writes_final_arrest_row_on_irreversible_arrest(tmp_path, monkeypatch):
    """Headless CLI flushes the final irreversible-arrest row between intervals without duplicating boundary rows."""
    orig_start = SimulationEngine.start

    def _start_asystole(self):
        orig_start(self)
        self.set_rhythm("ASYSTOLE")
        self.hemo.coronary.injury = 1.0

    monkeypatch.setattr(SimulationEngine, "start", _start_asystole)

    cfg_path = tmp_path / "fast.json"
    cfg_path.write_text('{"dt": 1.0}')

    # Off-grid sample interval: final irreversible arrest row is flushed between 6 s intervals.
    dir_off = tmp_path / "off_grid"
    run_headless(SimpleNamespace(
        config=str(cfg_path), duration=120.0, record=True, record_dir=str(dir_off), record_interval=6.0,
    ))
    csv_files = list(dir_off.glob("*.csv"))
    assert len(csv_files) == 1
    with open(csv_files[0], newline="") as f:
        rows = list(csv.DictReader(f))
    times = [float(r["time"]) for r in rows]
    assert len(times) == len(set(times))
    assert rows[-1]["cardiac_arrest"] in ("True", "1")
    assert len(times) >= 3
    assert times[-1] < 120.0
    assert (times[-1] - times[-2]) < 6.0

    # On-grid sample interval (dt = 1.0, interval = 1.0): no duplicate final row.
    dir_on = tmp_path / "on_grid"
    run_headless(SimpleNamespace(
        config=str(cfg_path), duration=120.0, record=True, record_dir=str(dir_on), record_interval=1.0,
    ))
    csv_on = list(dir_on.glob("*.csv"))
    assert len(csv_on) == 1
    with open(csv_on[0], newline="") as f:
        rows_on = list(csv.DictReader(f))
    times_on = [float(r["time"]) for r in rows_on]
    assert len(times_on) == len(set(times_on))
    assert rows_on[-1]["cardiac_arrest"] in ("True", "1")
    assert times_on[-1] == pytest.approx(times[-1])


@pytest.mark.invariant
def test_cli_headless_flushes_csv_row_on_remainder_step_arrest(engine_factory, tmp_path, monkeypatch):
    """CLI run_headless flushes the final CSV row when irreversible arrest confirms on a remainder step."""
    import anasim.cli as cli_mod

    eng_cli = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=False)
    eng_cli.set_rhythm("ASYSTOLE")
    eng_cli.hemo.coronary.injury = 1.0
    # 0.6 s shy of the 15 s arrest confirmation threshold: step 1 (0.5 s) stays unconfirmed,
    # while the 0.3 s remainder step (t = 0.8 s) confirms irreversible arrest and must flush CSV.
    eng_cli._pulseless_s = 14.4
    monkeypatch.setattr(cli_mod, "SimulationEngine", lambda _p, _c: eng_cli)
    cfg_path = tmp_path / "rem.json"
    cfg_path.write_text('{"dt": 0.5}')
    run_headless(SimpleNamespace(
        duration=0.8, config=str(cfg_path), record=True, record_dir=str(tmp_path), record_interval=10.0,
    ))
    csvs = list(tmp_path.glob("*.csv"))
    assert len(csvs) == 1
    with open(csvs[0], newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert float(rows[0]["time"]) == pytest.approx(0.5, abs=1e-6)
    assert float(rows[-1]["time"]) == pytest.approx(0.8, abs=1e-6)
    assert rows[-1]["cardiac_arrest"] in ("True", "1")


@pytest.mark.invariant
def test_cli_blank_record_dir_exits_cleanly(capsys):
    """Blank --record-dir exits cleanly with status 1."""
    with pytest.raises(SystemExit) as err:
        run_headless(SimpleNamespace(
            config=None, duration=0.1, record=True, record_dir="   ", record_interval=1.0,
        ))
    assert err.value.code == 1
    assert "Recording failed:" in capsys.readouterr().err


@pytest.mark.invariant
def test_cli_nonfinite_vitals_render_dashes():
    """Non-finite HR, MAP, and SpO2 values format as '--' in CLI status output."""
    from anasim.cli import _format_status_vitals
    from anasim.core.state import SimulationState

    st = SimulationState()
    st.display_hr = float("nan")
    st.art_map = float("nan")
    st.display_spo2 = float("inf")
    st.spo2_signal_valid = True
    assert _format_status_vitals(st, True) == ("--", "--", "--")


@pytest.mark.invariant
def test_cli_zero_duration_record_logs_initial_row(tmp_path):
    """CLI --duration 0 --record logs the initial t=0 state row and enforces the 12-hour cap."""
    assert MAX_HEADLESS_DURATION_S == MAX_SIMULATION_TIME_S == 43200.0
    run_headless(SimpleNamespace(
        config=None, duration=0.0, record=True, record_dir=str(tmp_path), record_interval=1.0,
    ))
    csvs = list(tmp_path.glob("*.csv"))
    assert len(csvs) == 1
    with open(csvs[0], newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert float(rows[0]["time"]) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("argv", "expected_error"),
    [
        (["--port", "-1"], "error: --port must be between 0 and 65535"),
        (["--port", "65536"], "error: --port must be between 0 and 65535"),
        (["--mode", "headless", "--duration", "-1"], "error: --duration must be a non-negative finite number"),
        (["--mode", "headless", "--duration", "nan"], "error: --duration must be a non-negative finite number"),
        (["--mode", "headless", "--duration", "inf"], "error: --duration must be a non-negative finite number"),
        (
            ["--mode", "headless", "--duration", str(int(MAX_SIMULATION_TIME_S) + 1)],
            "error: --duration must be at most 43200 seconds",
        ),
        (["--mode", "headless", "--duration", str(MIN_DT_S / 10)], "error: --duration must be 0 or at least"),
        (
            ["--mode", "headless", "--record-interval", "-0.5"],
            "error: --record-interval must be a non-negative finite number",
        ),
        (
            ["--mode", "headless", "--record-interval", "nan"],
            "error: --record-interval must be a non-negative finite number",
        ),
        (
            ["--mode", "headless", "--record-interval", str(MIN_DT_S / 10)],
            "error: --record-interval must be 0 or at least",
        ),
        (
            ["--mode", "ui", "--config", "cfg.json"],
            "error: --config is only supported in --mode headless",
        ),
        (
            ["--mode", "ui", "--record"],
            "error: --record is only supported in --mode headless",
        ),
    ],
)
def test_cli_rejects_invalid_arguments(monkeypatch, capsys, argv, expected_error):
    """CLI main() enforces port, duration (including the 12-hour cap), record-interval, and mode-only flags."""
    monkeypatch.setattr(sys, "argv", ["anasim", *argv])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert expected_error in capsys.readouterr().err


@pytest.mark.invariant
def test_headless_max_time_reached_stops_cleanly_and_flushes_csv(tmp_path, monkeypatch):
    """run_headless stops cleanly when max_time_reached triggers and flushes the final CSV row."""
    orig_start = SimulationEngine.start

    def _near_cap_start(self):
        orig_start(self)
        self.state.time = MAX_SIMULATION_TIME_S - 0.5

    monkeypatch.setattr(SimulationEngine, "start", _near_cap_start)
    cfg_path = tmp_path / "cap.json"
    cfg_path.write_text('{"dt": 0.5, "rng_seed": 1}')
    out_dir = tmp_path / "rec"
    run_headless(
        SimpleNamespace(
            config=str(cfg_path),
            duration=10.0,
            record=True,
            record_dir=str(out_dir),
            record_interval=60.0,
        )
    )
    csvs = list(out_dir.glob("*.csv"))
    assert len(csvs) == 1
    with open(csvs[0], newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    assert float(rows[-1]["time"]) == pytest.approx(MAX_SIMULATION_TIME_S, abs=1e-6)
