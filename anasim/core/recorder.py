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


def _format_row(state: SimulationState) -> list:
    row = list(_STATE_ROW_GETTER(state))
    for idx in _ENUM_COLUMN_INDICES:
        value = row[idx]
        if isinstance(value, Enum):
            row[idx] = value.value
    for idx in _DICT_COLUMN_INDICES:
        value = row[idx]
        if isinstance(value, dict):
            row[idx] = "{}" if not value else json.dumps(value, separators=(",", ":"))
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
        self.file: TextIO | None = None
        self.writer: Writer | None = None
        self.is_recording = False
        self.sample_interval_sec = interval
        self._next_sample_time: float | None = None
        self._last_logged_time: float | None = None

    def __deepcopy__(self, memo):
        clone = DataRecorder(
            output_dir=self.output_dir,
            sample_interval_sec=self.sample_interval_sec,
        )
        memo[id(self)] = clone
        return clone

    def _allocate_path(self) -> None:
        base_ns = time.time_ns()
        candidate = f"anasim_log_{base_ns}.csv"
        path = Path(self.output_dir) / candidate
        suffix = 1
        while path.exists():
            candidate = f"anasim_log_{base_ns}_{suffix}.csv"
            path = Path(self.output_dir) / candidate
            suffix += 1
        self.filename = candidate
        self.file_path = str(path)

    def start(self):
        if self.is_recording:
            return
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            if Path(self.file_path).exists():
                self._allocate_path()
            self.file = file = open(self.file_path, 'x', newline='', encoding='utf-8')
            self.writer = writer = csv.writer(file)
            writer.writerow(STATE_FIELD_NAMES)
            file.flush()
            self._next_sample_time = None
            self._last_logged_time = None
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

    def log(self, state: SimulationState, *, force: bool = False):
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
            self.writer.writerow(_format_row(state))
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

    def stop(self):
        file = self.file
        self.file = None
        self.writer = None
        self.is_recording = False
        self._last_logged_time = None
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
