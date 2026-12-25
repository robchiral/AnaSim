"""Ordered log of learner actions within a case.

Requirements and outcomes count actions from the case start, or from the
latest crisis onset. Record positions define both scopes because paused
actions share a timestamp.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from anasim.patient.domain import finite_number

ACTION_ACT = "act"
ACTION_AIRWAY = "airway"
ACTION_AIRWAY_TOOL = "airway_tool"
ACTION_BAG_MASK = "bag_mask"
ACTION_BLOOD_GAS = "blood_gas"
ACTION_CASE_ACTION = "case_action"
ACTION_CASE_START = "case_start"
ACTION_CHEST_DECOMPRESS = "chest_decompress"
ACTION_CIRCULATION_LOST = "circulation_lost"
ACTION_CIRCULATION_RESTORED = "circulation_restored"
ACTION_COAG_PANEL = "coag_panel"
ACTION_COMPRESSIONS = "compressions"
ACTION_COOLING = "cooling"
ACTION_DRUG_BOLUS = "drug_bolus"
ACTION_EMBOLISM_TREAT = "embolism_treat"
ACTION_ETT_DEPTH = "ett_depth"
ACTION_EVENT_START = "event_start"
ACTION_EVENT_STOP = "event_stop"
ACTION_EXAM = "exam"
ACTION_EXTRACORPOREAL = "extracorporeal"
ACTION_FGF = "fgf"
ACTION_FLUID = "fluid"
ACTION_FONA = "fona"
ACTION_GLUCOSE = "glucose"
ACTION_LINE = "line"
ACTION_LIPID_INFUSION = "lipid_infusion"
ACTION_LUNG_ISOLATION = "lung_isolation"
ACTION_MAGNESIUM_INFUSION = "magnesium_infusion"
ACTION_INFUSION_RATE = "infusion_rate"
ACTION_INTUBATION_ATTEMPT = "intubation_attempt"
ACTION_NEURAXIAL = "neuraxial"
ACTION_O2_FLUSH = "o2_flush"
ACTION_OXYGEN_SUPPLY = "oxygen_supply"
ACTION_PACING = "pacing"
ACTION_PERICARDIOCENTESIS = "pericardiocentesis"
ACTION_POSITION = "position"
ACTION_ROTEM = "rotem"
ACTION_SHOCK = "shock"
ACTION_TCI_TARGET = "tci_target"
ACTION_VAPORIZER = "vaporizer"
ACTION_VENTILATION = "ventilation"


@dataclass(frozen=True, slots=True)
class ActionRecord:
    """One control action and the simulation time at which it was taken."""

    time: float
    action: str
    label: str = ""
    amount: float = 0.0


class ActionLog:
    """Ordered control actions with queries scoped to the case or a crisis."""

    def __init__(self) -> None:
        self._records: list[ActionRecord] = []
        self._totals: dict[tuple[str, str], float] = {}
        self._case_start_index = 0

    @property
    def records(self) -> tuple[ActionRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def records_from(self, index: int) -> list[ActionRecord]:
        """Return the records logged after the first index records."""
        return self._records[index:]

    def record(
        self,
        time: float,
        action: str,
        label: str = "",
        amount: float = 0.0,
    ) -> None:
        t_val = finite_number("time", time)
        amt = finite_number("amount", amount)
        self._records.append(ActionRecord(t_val, action, label, amt))
        if amt != 0.0:
            key = (action, label)
            self._totals[key] = self._totals.get(key, 0.0) + amt

    def total(self, action: str, label: str) -> float:
        """Sum the amounts of all matching actions, including setup."""
        return self._totals.get((action, label), 0.0)

    def begin_case(self, case_id: str, time: float) -> None:
        """Exclude setup actions from later case queries."""
        self.record(time, ACTION_CASE_START, label=case_id)
        self._case_start_index = len(self._records)

    def since_case(self, *actions: str, labels: Iterable[str] | None = None) -> tuple[ActionRecord, ...]:
        """Return matching actions since the case began; no actions means all."""
        allowed = None if labels is None else set(labels)
        return tuple(
            record for record in self._records[self._case_start_index:]
            if (not actions or record.action in actions) and (allowed is None or record.label in allowed)
        )

    def since_event(
        self,
        event_name: str,
        *actions: str,
        labels: Iterable[str] | None = None,
    ) -> tuple[ActionRecord, ...]:
        """Return actions after the latest crisis start in this case."""
        allowed = None if labels is None else set(labels)
        for index in range(len(self._records) - 1, self._case_start_index - 1, -1):
            record = self._records[index]
            if record.action == ACTION_EVENT_START and record.label == event_name:
                return tuple(
                    item for item in self._records[index + 1:]
                    if (not actions or item.action in actions) and (allowed is None or item.label in allowed)
                )
        return ()
