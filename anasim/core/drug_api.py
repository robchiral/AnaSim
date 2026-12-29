"""Drug infusion and TCI controls for SimulationEngine."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from anasim.patient.domain import bounded_number, finite_number
from anasim.patient.patient import Patient
from anasim.patient.pk_models import ANESTHETIZED_OUTPUT, MammillaryPK

from . import monitors as monitor_core
from .action_log import ACTION_INFUSION_RATE, ACTION_TCI_TARGET, ActionLog
from .constants import MAX_INFUSION_RATE_INTERNAL
from .drug_registry import (
    DRUG_REGISTRY,
    DrugSpec,
    MaxRatePolicy,
    TCIMode,
    get_drug_spec,
)
from .state import SimulationConfig, SimulationState
from .tci import TCIController
from .units import convert_rate

if TYPE_CHECKING:
    from .engine import SimulationEngine

# Clinical TCI pumps use a population model from age, weight, height, and sex
# alone, without variability, organ function, blood loss, cardiac output,
# interactions, or hand boluses.
POPULATION_TCI_DRUGS = tuple(spec.key for spec in DRUG_REGISTRY if spec.has_tci)
# Hannivoort 2015 dexmedetomidine PK was fitted in awake volunteers (CO = 1.0);
# the other population TCI models were fitted during anesthesia (ANESTHETIZED_OUTPUT).
AWAKE_POPULATION_TCI_DRUGS = frozenset({"dexmedetomidine"})


def population_tci_reference_co(key: str) -> float:
    """Return reference cardiac-output ratio for a population TCI pump model."""
    return 1.0 if key in AWAKE_POPULATION_TCI_DRUGS else ANESTHETIZED_OUTPUT


class DrugControllerMixin:
    """Infusion-rate and TCI methods shared by SimulationEngine."""

    # Provided by SimulationEngine.
    config: SimulationConfig
    patient: Patient
    state: SimulationState
    actions: ActionLog
    pk: dict[str, MammillaryPK]
    pump_pk: dict[str, MammillaryPK]
    infusion_rates: dict[str, float]
    tci: dict[str, TCIController]
    _pump_needs_reset: set[str]
    _tci_accumulators: dict[str, float]

    def _activate_pk_key(self, key: str) -> None:
        raise NotImplementedError

    def _note_last_propofol_exposure(
        self,
        *,
        bolus_mg: float | None = None,
        rate_mcg_kg_min: float | None = None,
        target_ug_ml: float | None = None,
    ) -> None:
        raise NotImplementedError

    def prediction_model(self, key: str) -> MammillaryPK:
        """Return the PK model used by TCI."""
        spec = get_drug_spec(key)
        if (
            not self.config.tci_enabled
            or spec.key not in self.pump_pk
            or (spec.key in self._pump_needs_reset and spec.key not in self.tci)
        ):
            return self.pk[spec.key]
        return self.pump_pk[spec.key]

    def _recompute_tci(self, key: str, sim_time: float | None = None) -> None:
        t = self.state.time if sim_time is None else sim_time
        self.infusion_rates[key] = self.tci[key].recompute(t)
        self._tci_accumulators[key] = 0.0

    def enable_tci(
        self,
        drug: str,
        target: float,
        mode: str = TCIMode.EFFECT_SITE.value,
    ):
        """Start or retarget TCI.

        After a manual rate, a population pump starts a new program that assumes
        no drug on board. After a stop, it resumes its program.
        """
        spec = get_drug_spec(drug)
        max_rate = _tci_max_rate(spec)
        if not self.config.tci_enabled:
            raise ValueError("TCI is disabled for this session")
        if not isinstance(mode, str):
            raise ValueError(f"Unsupported TCI mode: {mode!r}")
        target_compartment = TCIMode(mode).value
        upper = spec.tci_range[1] if spec.tci_range is not None else 1000.0
        target = bounded_number("target", target, 0.0, upper)
        if target < 1e-9:
            target = 0.0
        if target == 0.0:
            self.disable_tci(spec.key)
            return
        controller = self.tci.get(spec.key)
        if (
            controller is not None
            and controller.target_compartment == target_compartment
            and abs(controller.target - target) <= 1e-12
            and spec.key not in self._pump_needs_reset
        ):
            return
        if spec.key in self._pump_needs_reset:
            self._pump_needs_reset.discard(spec.key)
            self.pump_pk[spec.key].reset()
            self.pump_pk[spec.key].update_hemodynamics(1.0, population_tci_reference_co(spec.key))
        self._activate_pk_key(spec.key)
        pk_model = self.prediction_model(spec.key)
        was_manual = spec.key not in self.tci and self.infusion_rates.get(spec.key, 0.0) > 0.0
        if controller is None or controller.target_compartment != target_compartment:
            # Waveform-rate controller updates add cost without improving control.
            sampling_time = max(self.config.dt, 0.1)
            controller = TCIController(
                pk_model,
                target_compartment=target_compartment,
                sampling_time=sampling_time,
                control_time=max(10.0, sampling_time),
            )
            self.tci[spec.key] = controller
            self._tci_accumulators.pop(spec.key, None)

        controller.max_rate = max_rate.internal_rate(self.patient.weight)
        controller.sync_state_estimate(pk_model)
        controller.set_target(target)
        self._recompute_tci(spec.key)
        if was_manual:
            self.actions.record(self.state.time, ACTION_INFUSION_RATE, label=spec.key, amount=0.0)
        self.actions.record(self.state.time, ACTION_TCI_TARGET, label=spec.key, amount=target)
        if getattr(self, "_initialized", True):
            monitor_core.refresh_instant_alarms(cast("SimulationEngine", self))

    def sync_active_tci_from_pk(self, *drug_keys: str):
        """Resynchronize active TCI controllers, or the named drugs' controllers, with their prediction PK model."""
        keys = [get_drug_spec(key).key for key in drug_keys] if drug_keys else list(self.tci)
        for key in keys:
            controller = self.tci.get(key)
            if controller:
                model = self.prediction_model(key)
                controller.sync_from_pk_model(model)
                if model is self.pk.get(key):
                    self._recompute_tci(key)

    def disable_tci(self, drug: str):
        """Disable TCI for a drug and stop its infusion."""
        spec = get_drug_spec(drug)
        if not spec.has_tci:
            raise _unavailable(spec, "target-controlled infusion")
        if not self.config.tci_enabled and spec.key not in self.tci:
            raise ValueError("TCI is disabled for this session")
        was_tci = spec.key in self.tci
        if not was_tci and self.infusion_rates.get(spec.key, 0.0) == 0.0:
            return
        self.tci.pop(spec.key, None)
        self._tci_accumulators.pop(spec.key, None)
        self.infusion_rates[spec.key] = 0.0
        self.actions.record(
            self.state.time,
            ACTION_TCI_TARGET if was_tci else ACTION_INFUSION_RATE,
            label=spec.key,
            amount=0.0,
        )
        if getattr(self, "_initialized", True):
            monitor_core.refresh_instant_alarms(cast("SimulationEngine", self))

    def get_controllable_drugs(self) -> tuple[DrugSpec, ...]:
        """Return the typed registry in UI display order."""
        return DRUG_REGISTRY

    def set_drug_rate(self, key: str, rate_user_unit: float):
        """Switch to manual infusion at the rate in the registry's user unit."""
        spec = get_drug_spec(key)
        user_unit, model_unit = _rate_units(spec)
        rate = finite_number("rate", rate_user_unit)
        if rate < 0.0:
            raise ValueError("rate must not be negative")
        if rate < 1e-9:
            rate = 0.0
        internal_rate = convert_rate(rate, user_unit, model_unit, weight_kg=self.patient.weight)
        if not (0.0 <= internal_rate <= MAX_INFUSION_RATE_INTERNAL):
            raise ValueError(f"{spec.generic_name} infusion rate exceeds supported range")
        was_tci = spec.key in self.tci
        current_rate = self.infusion_rates.get(spec.key, 0.0)
        if (
            not was_tci
            and (current_rate == 0.0) == (internal_rate == 0.0)
            and abs(current_rate - internal_rate) <= 1e-12
        ):
            return
        if was_tci:
            self.disable_tci(spec.key)
        if rate > 0.0 and spec.key in self.pump_pk:
            self._pump_needs_reset.add(spec.key)
        self.infusion_rates[spec.key] = internal_rate
        if rate > 0.0 and spec.key in ("roc", "succinylcholine"):
            from .clinical_actions import note_nmba_administration

            note_nmba_administration(cast("SimulationEngine", self))
        if rate > 0.0 or not was_tci:
            self.actions.record(self.state.time, ACTION_INFUSION_RATE, label=spec.key, amount=rate)
        if getattr(self, "_initialized", True):
            monitor_core.refresh_instant_alarms(cast("SimulationEngine", self))

    def set_drug_target(self, key: str, target: float | None):
        """Set a TCI target; None or zero disables TCI."""
        spec = get_drug_spec(key)
        if not spec.has_tci:
            raise _unavailable(spec, "target-controlled infusion")
        if not self.config.tci_enabled:
            raise ValueError("TCI is disabled for this session")
        if target is None:
            self.disable_tci(spec.key)
            return
        val = finite_number("target", target)
        if val < 0.0:
            raise ValueError("target must not be negative")
        if val < 1e-9:
            val = 0.0
        if val == 0.0:
            self.disable_tci(spec.key)
        else:
            controller = self.tci.get(spec.key)
            mode = controller.target_compartment if controller is not None else TCIMode.EFFECT_SITE.value
            self.enable_tci(spec.key, val, mode=mode)

    def _drug_state_for_spec(self, spec: DrugSpec) -> dict:
        controller = self.tci.get(spec.key)
        rate = 0.0
        if spec.has_infusion:
            raw_rate = self.infusion_rates[spec.key]
            if raw_rate != 0.0:
                user_unit, model_unit = _rate_units(spec)
                rate = convert_rate(raw_rate, model_unit, user_unit, weight_kg=self.patient.weight)
        return {
            "rate": rate,
            "target": controller.target if controller else 0.0,
            "is_tci": controller is not None,
        }

    def get_drug_state(self, key: str) -> dict:
        """Return the current user-unit rate and TCI target; zero for bolus-only drugs."""
        return self._drug_state_for_spec(get_drug_spec(key))


def _unavailable(spec: DrugSpec, control: str) -> ValueError:
    return ValueError(f"{spec.generic_name} has no {control}")


def _rate_units(spec: DrugSpec) -> tuple[str, str]:
    """Return the (user, model) infusion rate units."""
    if spec.rate_unit is None or spec.internal_rate_unit is None:
        raise _unavailable(spec, "infusion")
    return spec.rate_unit, spec.internal_rate_unit


def _tci_max_rate(spec: DrugSpec) -> MaxRatePolicy:
    if not spec.has_tci or spec.max_rate is None:
        raise _unavailable(spec, "target-controlled infusion")
    return spec.max_rate
