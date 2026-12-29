"""Ordered log of learner actions within a case.

Requirements and outcomes count actions from the case start, or from the
latest crisis onset. Record positions define both scopes because paused
actions share a timestamp.
"""

from bisect import bisect_left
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
        self._by_action: dict[str, list[int]] = {}
        self._by_action_label: dict[tuple[str, str], list[int]] = {}
        self._last_event_start: dict[str, int] = {}
        self._case_start_index = 0

    @property
    def records(self) -> tuple[ActionRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def records_from(self, index: int) -> list[ActionRecord]:
        """Return the records logged after the first index records."""
        return self._records[index:]

    def indices_for(self, action: str, label: str | None = None) -> tuple[int, ...]:
        """Return ordered record indices matching action (and optional label)."""
        if label is None:
            return tuple(self._by_action.get(action, ()))
        return tuple(self._by_action_label.get((action, label), ()))

    def record(
        self,
        time: float,
        action: str,
        label: str = "",
        amount: float = 0.0,
    ) -> None:
        t_val = finite_number("time", time)
        amt = finite_number("amount", amount)
        idx = len(self._records)
        self._records.append(ActionRecord(t_val, action, label, amt))
        act_list = self._by_action.get(action)
        if act_list is None:
            self._by_action[action] = [idx]
        else:
            act_list.append(idx)
        key = (action, label)
        lbl_list = self._by_action_label.get(key)
        if lbl_list is None:
            self._by_action_label[key] = [idx]
        else:
            lbl_list.append(idx)
        if action == ACTION_EVENT_START:
            self._last_event_start[label] = idx
        if amt != 0.0:
            self._totals[key] = self._totals.get(key, 0.0) + amt

    def total(self, action: str, label: str) -> float:
        """Sum the amounts of all matching actions, including setup."""
        return self._totals.get((action, label), 0.0)

    def begin_case(self, case_id: str, time: float) -> None:
        """Exclude setup actions from later case queries."""
        self.record(time, ACTION_CASE_START, label=case_id)
        self._case_start_index = len(self._records)

    def _matching_indices_from(
        self,
        start: int,
        actions: tuple[str, ...],
        labels: Iterable[str] | None,
    ) -> list[int] | None:
        """Return sorted matching record indices >= start via indexes, or None to fall back to scan."""
        if not actions:
            return None
        allowed = None if labels is None else set(labels)
        if len(actions) == 1:
            act = actions[0]
            if allowed is not None and len(allowed) == 1:
                (lbl,) = allowed
                idx_list = self._by_action_label.get((act, lbl))
                if not idx_list:
                    return []
                pos = bisect_left(idx_list, start)
                return idx_list[pos:]
            idx_list = self._by_action.get(act)
            if not idx_list:
                return []
            pos = bisect_left(idx_list, start)
            if allowed is None:
                return idx_list[pos:]
            records = self._records
            return [idx for idx in idx_list[pos:] if records[idx].label in allowed]
        merged: list[int] = []
        records = self._records
        for act in dict.fromkeys(actions):
            idx_list = self._by_action.get(act)
            if not idx_list:
                continue
            pos = bisect_left(idx_list, start)
            if allowed is None:
                merged.extend(idx_list[pos:])
            else:
                merged.extend(idx for idx in idx_list[pos:] if records[idx].label in allowed)
        if len(merged) > 1:
            merged.sort()
        return merged

    def since_case(self, *actions: str, labels: Iterable[str] | None = None) -> tuple[ActionRecord, ...]:
        """Return matching actions since the case began; no actions means all."""
        start = self._case_start_index
        matched = self._matching_indices_from(start, actions, labels)
        if matched is not None:
            records = self._records
            return tuple(records[idx] for idx in matched)
        allowed = None if labels is None else set(labels)
        return tuple(
            record for record in self._records[start:]
            if allowed is None or record.label in allowed
        )

    def since_case_indexed(
        self, *actions: str, labels: Iterable[str] | None = None,
    ) -> tuple[tuple[int, ActionRecord], ...]:
        """Return (log_index, record) pairs for matching actions since the case began."""
        start = self._case_start_index
        matched = self._matching_indices_from(start, actions, labels)
        if matched is not None:
            records = self._records
            return tuple((idx, records[idx]) for idx in matched)
        allowed = None if labels is None else set(labels)
        return tuple(
            (idx, record)
            for idx, record in enumerate(self._records[start:], start=start)
            if allowed is None or record.label in allowed
        )

    def last_index(self, action: str, label: str | None = None) -> int:
        """Return the latest record index matching action (and optional label), or -1."""
        if label is None:
            idx_list = self._by_action.get(action)
        else:
            idx_list = self._by_action_label.get((action, label))
        return idx_list[-1] if idx_list else -1

    def since_event(
        self,
        event_name: str,
        *actions: str,
        labels: Iterable[str] | None = None,
    ) -> tuple[ActionRecord, ...]:
        """Return actions after the latest crisis start in this case."""
        event_idx = self._last_event_start.get(event_name)
        if event_idx is None or event_idx < self._case_start_index:
            return ()
        start = event_idx + 1
        matched = self._matching_indices_from(start, actions, labels)
        if matched is not None:
            records = self._records
            return tuple(records[idx] for idx in matched)
        allowed = None if labels is None else set(labels)
        return tuple(
            item for item in self._records[start:]
            if allowed is None or item.label in allowed
        )
