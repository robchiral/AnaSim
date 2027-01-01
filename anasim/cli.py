import argparse
import contextlib
import json
import math
import sys
import time
from dataclasses import fields
from pathlib import Path

from anasim.core.constants import MAX_SIMULATION_TIME_S, MIN_DT_S
from anasim.core.engine import SimulationConfig, SimulationEngine
from anasim.core.enums import RhythmType
from anasim.core.recorder import RecordingError
from anasim.patient.patient import Patient

MAX_HEADLESS_DURATION_S = MAX_SIMULATION_TIME_S  # 12 simulated hours

PATIENT_CONFIG_FIELDS = {
    model_field.name for model_field in fields(Patient) if model_field.init
}
SIMULATION_CONFIG_FIELDS = {field.name for field in fields(SimulationConfig)}
CONFIG_FIELDS = PATIENT_CONFIG_FIELDS | SIMULATION_CONFIG_FIELDS


def build_models_from_config(config_data: dict) -> tuple[Patient, SimulationConfig]:
    """Build typed inputs, rejecting unknown keys."""
    if not isinstance(config_data, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(config_data) - CONFIG_FIELDS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown configuration key(s): {names}")

    patient_kwargs = {
        key: value for key, value in config_data.items()
        if key in PATIENT_CONFIG_FIELDS
    }
    simulation_kwargs = {
        key: value for key, value in config_data.items()
        if key in SIMULATION_CONFIG_FIELDS
    }
    return Patient(**patient_kwargs), SimulationConfig(**simulation_kwargs)


def _format_status_vitals(state, arterial_line_enabled: bool) -> tuple[str, str, str]:
    """Return formatted (HR, MAP, SpO2) strings for headless CLI output."""
    hr_text = (
        "--"
        if (state.rhythm_type == RhythmType.VFIB or not math.isfinite(state.display_hr))
        else f"{state.display_hr:.1f}"
    )
    _, _, map_val = state.monitored_blood_pressure(arterial_line_enabled)
    map_valid = (
        math.isfinite(map_val)
        if arterial_line_enabled
        else (
            state.nibp_timestamp is not None
            and not state.nibp_measurement_failed
            and math.isfinite(map_val)
        )
    )
    map_text = f"{map_val:.1f}" if map_valid else "--"
    spo2_text = (
        f"{state.display_spo2:.1f}"
        if (state.spo2_signal_valid and math.isfinite(state.display_spo2))
        else "--"
    )
    return hr_text, map_text, spo2_text


def run_headless(args):
    print(f"Starting headless simulation for {args.duration:g} seconds")

    try:
        config_data = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
        patient, sim_config = build_models_from_config(config_data)
        engine = SimulationEngine(patient, sim_config)
    except (OSError, TypeError, ValueError) as e:
        print(f"Error loading config: {e}", file=sys.stderr)
        raise SystemExit(1) from e

    start_real = time.perf_counter()
    raw_steps = args.duration / sim_config.dt
    if not math.isfinite(raw_steps):
        print("Error: simulation duration exceeds supported step count", file=sys.stderr)
        raise SystemExit(1)
    steps = int(raw_steps)

    try:
        try:
            if args.record:
                try:
                    engine.start_recording(output_dir=args.record_dir, sample_interval_sec=args.record_interval)
                except ValueError as error:
                    raise RecordingError(str(error)) from error
            engine.start()
            if steps == 0 and args.duration < MIN_DT_S and engine.recorder and engine.recorder.is_recording:
                engine.recorder.log(engine.state, engine=engine, force=True)
            for i in range(steps):
                engine.step(sim_config.dt)
                if engine.irreversible_arrest or engine.max_time_reached:
                    if engine.recorder and engine.recorder.is_recording:
                        engine.recorder.log(engine.state, engine=engine, force=True)
                    break
                if i % 100 == 0:
                    state = engine.state
                    hr_text, map_text, spo2_text = _format_status_vitals(
                        state, engine.config.arterial_line_enabled,
                    )
                    print(f"Time: {state.time:.2f}s | HR: {hr_text} | MAP: {map_text} | SpO2: {spo2_text}")
            else:
                remainder = args.duration - steps * sim_config.dt
                if remainder >= MIN_DT_S:
                    engine.step(remainder)
                    if (
                        (engine.irreversible_arrest or engine.max_time_reached)
                        and engine.recorder
                        and engine.recorder.is_recording
                    ):
                        engine.recorder.log(engine.state, engine=engine, force=True)
        except BaseException:
            # Report the original error even if closing the CSV also fails.
            engine.stop()
            with contextlib.suppress(RecordingError):
                engine.stop_recording()
            raise
        engine.stop()
        engine.stop_recording()
    except RecordingError as error:
        print(f"Recording failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    end_real = time.perf_counter()
    if engine.irreversible_arrest:
        print(f"Stopped at {engine.state.time:.1f}s: irreversible cardiac arrest ({engine.state.arrest_reason})")
    state = engine.state
    final_hr_text, final_map_text, final_spo2_text = _format_status_vitals(
        state, engine.config.arterial_line_enabled,
    )
    final_etco2_text = (
        f"{state.display_etco2:.1f}"
        if state.etco2_signal_valid and math.isfinite(state.display_etco2)
        else "--"
    )
    final_bis_text = f"{state.display_bis:.1f}" if math.isfinite(state.display_bis) else "--"
    print(
        f"Final ({state.time:.2f}s) | HR: {final_hr_text} | MAP: {final_map_text} "
        f"| SpO2: {final_spo2_text} | EtCO2: {final_etco2_text} | BIS: {final_bis_text}"
    )
    print(f"Simulation completed in {end_real - start_real:.2f} seconds of real time")


def run_ui(args) -> int:
    from anasim.local import run

    return run(port=args.port, open_browser=not args.no_browser, recordings_dir=args.record_dir)


def main():
    parser = argparse.ArgumentParser(description="AnaSim anesthesia simulator")
    parser.add_argument("--mode", choices=["ui", "headless"], default="ui", help="Run mode (default: ui)")
    parser.add_argument("--port", type=int, default=0, help="Local UI port (default: choose a free port)")
    parser.add_argument("--no-browser", action="store_true", help="Print the local URL without opening a browser")
    parser.add_argument("--duration", type=float, default=10.0, help="Duration for headless mode in seconds")
    parser.add_argument("--config", type=str, help="Path to JSON configuration file (headless only)")
    parser.add_argument("--record", action="store_true", help="Enable CSV recording (headless only)")
    parser.add_argument("--record-dir", type=str, default="recordings", help="Output directory for recordings")
    parser.add_argument("--record-interval", type=float, default=1.0, help="Sample interval in seconds for CSV")

    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    for flag, value in (("--duration", args.duration), ("--record-interval", args.record_interval)):
        if not (math.isfinite(value) and value >= 0):
            parser.error(f"{flag} must be a non-negative finite number")
    if args.duration > MAX_HEADLESS_DURATION_S:
        parser.error(f"--duration must be at most {MAX_HEADLESS_DURATION_S:g} seconds")
    if 0.0 < args.duration < MIN_DT_S:
        parser.error(f"--duration must be 0 or at least {MIN_DT_S:g} seconds")
    if 0.0 < args.record_interval < MIN_DT_S:
        parser.error(f"--record-interval must be 0 or at least {MIN_DT_S:g} seconds")
    if args.mode == "ui":
        if args.config is not None:
            parser.error("--config is only supported in --mode headless")
        if args.record:
            parser.error("--record is only supported in --mode headless")

    if args.mode == "headless":
        run_headless(args)
    else:
        raise SystemExit(run_ui(args))


if __name__ == "__main__":
    main()
