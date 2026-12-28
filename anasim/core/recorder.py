from __future__ import annotations

import csv
import json
import math
import operator
import os
import time
from dataclasses import fields
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from anasim.patient.domain import finite_number

from .constants import MIN_DT_S, RecordingError
from .state import SimulationState

if TYPE_CHECKING:
    from _csv import Writer

    from .action_log import ActionLog
    from .engine import SimulationEngine

STATE_FIELD_NAMES = tuple(field.name for field in fields(SimulationState))
_STATE_ROW_GETTER = operator.attrgetter(*STATE_FIELD_NAMES)
_DEFAULT_STATE = SimulationState()
_ENUM_COLUMN_INDICES = tuple(
    idx for idx, name in enumerate(STATE_FIELD_NAMES)
    if isinstance(getattr(_DEFAULT_STATE, name), Enum)
)
_DICT_COLUMN_INDICES = tuple(
    idx for idx, name in enumerate(STATE_FIELD_NAMES)
    if isinstance(getattr(_DEFAULT_STATE, name), dict)
)
del _DEFAULT_STATE

# Device, crisis, and intervention telemetry read selectively from engine subsystems
# during recording so SimulationState stays lean on the 20 ms simulation hot path.
EXTRA_ENGINE_FIELD_NAMES: tuple[str, ...] = (
    "shock_energy_j",
    "pacing_route",
    "pacing_rate",
    "pacing_output_ma",
    "pacing_threshold_ma",
    "acetate",
    "gluconate",
    "nibp_interval_sec",
    "air_cylinder_l",
    "n2o_cylinder_l",
    "o2_supply_source",
    "cpb_cardioplegia_protocol",
    "cpb_cardioplegia_route",
    "cpb_cardioplegia_active",
    "cpb_cardioplegia_redose_due_s",
    "ecmo_outlet_temp_c",
    "ecmo_venous_suction_alarm",
    "ecmo_rewarm_gradient_alarm",
    "pneumothorax_decompressed",
    "blocker_malposition",
    "tamponade_active",
    "tamponade_drained",
    "neuraxial_mode",
    "neuraxial_motor_label",
)
_EXTRA_ENGINE_DEFAULTS: tuple = (
    200.0,
    "transcutaneous",
    70.0,
    0.0,
    55.0,
    0.0,
    0.0,
    300.0,
    625.0,
    1590.0,
    "pipeline",
    "buckberg",
    "antegrade",
    False,
    0.0,
    37.0,
    False,
    False,
    False,
    0.0,
    False,
    False,
    "none",
    "None",
)
RECORDED_FIELD_NAMES: tuple[str, ...] = STATE_FIELD_NAMES + EXTRA_ENGINE_FIELD_NAMES


def _extra_engine_values(state: SimulationState, engine: SimulationEngine | None) -> tuple:
    if engine is None:
        return _EXTRA_ENGINE_DEFAULTS
    pacer = engine.pacemaker
    fluids = engine.hemo.fluids
    gs = engine.circuit.gas_supply
    ec = engine.extracorporeal
    ec_st = ec.state
    is_cpb = ec.is_cpb
    ec_active = ec.is_active
    outlet_temp = (
        ec_st.arterial_outlet_temp_c
        if (ec_active and ec_st.heater_cooler_on)
        else state.temp_c
    )
    tamp = engine.tamponade
    nx = engine.neuraxial
    return (
        float(engine.defibrillator.energy_j),
        str(pacer.route),
        float(pacer.rate_bpm),
        float(pacer.output_ma),
        float(pacer.status.threshold_ma),
        float(fluids.plasma_acetate),
        float(fluids.plasma_gluconate),
        float(engine.nibp.interval),
        float(gs.air.cylinder_volume_l),
        float(gs.n2o.cylinder_volume_l),
        str(gs.o2.active_source),
        str(ec_st.cardioplegia_protocol),
        str(ec_st.cardioplegia_route),
        bool(ec_st.cardioplegia_active_infusion if (ec_active and is_cpb) else False),
        float(ec_st.cardioplegia_redose_due_s if (ec_active and is_cpb) else 0.0),
        float(outlet_temp),
        bool(ec_st.venous_suction_alarm if ec_active else False),
        bool(ec_st.rewarming_gradient_alarm if ec_active else False),
        bool(engine.pneumothorax.decompressed),
        float(engine.one_lung.blocker_malposition),
        bool(tamp.active),
        bool(tamp.drained),
        str(nx.last_mode),
        str(nx.motor_label),
    )


def _format_row(state: SimulationState, engine: SimulationEngine | None = None) -> list:
    row = list(_STATE_ROW_GETTER(state))
    for idx in _ENUM_COLUMN_INDICES:
        value = row[idx]
        if isinstance(value, Enum):
            row[idx] = value.value
    for idx in _DICT_COLUMN_INDICES:
        value = row[idx]
        if isinstance(value, dict):
            row[idx] = "{}" if not value else json.dumps(value, separators=(",", ":"))
    row.extend(_extra_engine_values(state, engine))
    return row


class DataRecorder:
    """Write SimulationState rows to CSV at a fixed sample interval."""

    def __init__(self, output_dir: str | os.PathLike[str] = ".", sample_interval_sec: float = 1.0):
        if not isinstance(output_dir, (str, os.PathLike)):
            raise ValueError("output_dir must be a path string")
        output_dir_str = os.fspath(output_dir)
        if not isinstance(output_dir_str, str) or not output_dir_str.strip():
            raise ValueError("output_dir must be a non-empty path string")
        interval = finite_number("sample_interval_sec", sample_interval_sec)
        if interval < 0.0 or (0.0 < interval < MIN_DT_S):
            raise ValueError(f"sample_interval_sec must be 0 or at least {MIN_DT_S:g} s")
        self.output_dir = output_dir_str
        self.filename = f"anasim_log_{time.time_ns()}.csv"
        self.file_path = str(Path(output_dir_str) / self.filename)
        self.actions_file_path: str | None = None
        self.file: TextIO | None = None
        self.writer: Writer | None = None
        self.is_recording = False
        self.sample_interval_sec = interval
        self._next_sample_time: float | None = None
        self._last_logged_time: float | None = None
        self._actions_start_index: int = 0

    def __deepcopy__(self, memo):
        clone = DataRecorder(
            output_dir=self.output_dir,
            sample_interval_sec=self.sample_interval_sec,
        )
        memo[id(self)] = clone
        return clone

    @staticmethod
    def _path_occupied(path: Path) -> bool:
        return path.exists() or path.with_name(f"{path.stem}_actions.jsonl").exists()

    def _allocate_path(self) -> None:
        base_ns = time.time_ns()
        candidate = f"anasim_log_{base_ns}.csv"
        path = Path(self.output_dir) / candidate
        suffix = 1
        while self._path_occupied(path):
            candidate = f"anasim_log_{base_ns}_{suffix}.csv"
            path = Path(self.output_dir) / candidate
            suffix += 1
        self.filename = candidate
        self.file_path = str(path)

    def start(self, *, actions_start_index: int = 0):
        if self.is_recording:
            return
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            if self._path_occupied(Path(self.file_path)):
                self._allocate_path()
            self.file = file = open(self.file_path, 'x', newline='', encoding='utf-8')
            self.writer = writer = csv.writer(file)
            writer.writerow(RECORDED_FIELD_NAMES)
            file.flush()
            self.actions_file_path = None
            self._next_sample_time = None
            self._last_logged_time = None
            self._actions_start_index = max(0, int(actions_start_index))
            self.is_recording = True
        except (OSError, csv.Error, ValueError) as error:
            self._fail("start", error)

    def _fail(self, operation, error):
        message = f"Could not {operation} recording '{self.file_path}': {error}"
        try:
            self.stop()
        except RecordingError as cleanup_error:
            message += f". Cleanup also failed: {cleanup_error}"
        raise RecordingError(message) from error

    def log(
        self,
        state: SimulationState,
        *,
        engine: SimulationEngine | None = None,
        force: bool = False,
    ):
        if not self.is_recording or self.writer is None or self.file is None:
            return

        tolerance = 1e-9 * max(1.0, abs(state.time))
        if (
            force
            and self._last_logged_time is not None
            and abs(state.time - self._last_logged_time) <= tolerance
        ):
            return
        if (
            not force
            and self.sample_interval_sec > 0.0
            and self._next_sample_time is not None
            and state.time + tolerance < self._next_sample_time
        ):
            return

        try:
            self.writer.writerow(_format_row(state, engine))
        except (OSError, csv.Error, ValueError) as error:
            self._fail("write", error)
        try:
            self.file.flush()
        except (OSError, ValueError) as error:
            self._fail("flush", error)
        self._last_logged_time = state.time
        if self._next_sample_time is None or self.sample_interval_sec == 0.0:
            self._next_sample_time = state.time + self.sample_interval_sec
        else:
            # Keep the original schedule when a step crosses a sample deadline.
            # Skip missed deadlines rather than inventing historical state rows.
            ratio = (state.time + tolerance - self._next_sample_time) / self.sample_interval_sec
            if not math.isfinite(ratio):
                self._next_sample_time = state.time + self.sample_interval_sec
            else:
                intervals = math.floor(ratio) + 1
                if intervals > 0:
                    self._next_sample_time += intervals * self.sample_interval_sec

    def stop(self, *, actions: ActionLog | None = None):
        file = self.file
        start_idx = self._actions_start_index
        self.file = None
        self.writer = None
        self.is_recording = False
        self._next_sample_time = None
        self._last_logged_time = None
        self._actions_start_index = 0
        if file is None:
            return
        errors = []
        try:
            file.flush()
        except (OSError, ValueError) as error:
            errors.append(("flush", error))
        try:
            file.close()
        except (OSError, ValueError) as error:
            errors.append(("close", error))
        if errors:
            details = "; ".join(f"{operation}: {error}" for operation, error in errors)
            raise RecordingError(
                f"Could not finish recording '{self.file_path}' ({details})"
            ) from errors[0][1]
        scoped_records = actions.records_from(start_idx) if actions is not None else []
        if scoped_records:
            csv_p = Path(self.file_path)
            actions_path = csv_p.with_name(f"{csv_p.stem}_actions.jsonl")
            try:
                lines = [
                    json.dumps(
                        {
                            "time": rec.time,
                            "action": rec.action,
                            "label": rec.label,
                            "amount": rec.amount,
                        },
                        separators=(",", ":"),
                    )
                    for rec in scoped_records
                ]
                with open(actions_path, "w", encoding="utf-8") as afh:
                    afh.write("\n".join(lines) + "\n")
                self.actions_file_path = str(actions_path)
            except (OSError, ValueError) as error:
                raise RecordingError(
                    f"Could not write action log '{actions_path}': {error}"
                ) from error
